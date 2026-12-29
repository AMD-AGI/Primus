###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the attention backend overrides and their shared registry.

WHAT THESE ARE DEFENDING:
  Both overrides rebind the same diffusers registry entries, and the original
  code checked only for its OWN marker before doing so. With both settings on,
  the second override would therefore wrap the first one's wrapper: one kernel
  running inside the other's fallback path, with nothing in the logs to say so
  and no error. The shared marker and the refusal are the fix, and
  ``test_a_second_different_override_is_refused`` is the test that would have
  caught it.

  The other silent failure is the fallback set. Each override serves only the
  plain call and defers the rest to the original kernel; if a condition were
  dropped from that list the wrong kernel would run and produce plausible
  numbers. Each condition is pinned individually.

The registry is faked rather than mocked out of diffusers, because what is being
tested is this module's walk over it, not diffusers' own behaviour. Nothing here
needs torch or a GPU; the kernels themselves need both and are exercised on
hardware.
"""

import sys
import types

import pytest

from primus.backends.automodel.attention import _backend_registry


class FakeBackendName:
    """Stands in for diffusers' AttentionBackendName enum members."""

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        return isinstance(other, FakeBackendName) and other.value == self.value


@pytest.fixture
def fake_diffusers(monkeypatch):
    """Install a fake ``diffusers.models.attention_dispatch`` for the walk to find.

    Returns the fake registry so a test can inspect what was rebound.
    """
    flash = FakeBackendName("flash")
    aiter = FakeBackendName("aiter")

    def original_flash(**kwargs):
        return ("original-flash", kwargs)

    def original_aiter(**kwargs):
        return ("original-aiter", kwargs)

    class FakeRegistry:
        _backends = {flash: original_flash, aiter: original_aiter}
        _supported_arg_names = {flash: {"query", "key", "value"}, aiter: {"query", "key", "value"}}
        _constraints = {flash: [], aiter: []}

    class FakeNames:
        FLASH = flash
        AITER = aiter

    module = types.ModuleType("diffusers.models.attention_dispatch")
    module.AttentionBackendName = FakeNames
    module._AttentionBackendRegistry = FakeRegistry

    parent = types.ModuleType("diffusers.models")
    root = types.ModuleType("diffusers")
    monkeypatch.setitem(sys.modules, "diffusers", root)
    monkeypatch.setitem(sys.modules, "diffusers.models", parent)
    monkeypatch.setitem(sys.modules, "diffusers.models.attention_dispatch", module)

    # The log-once sets are module state and would suppress lines across tests.
    monkeypatch.setattr(_backend_registry, "_warned", set())
    monkeypatch.setattr(_backend_registry, "_announced", set())

    FakeRegistry.originals = {flash: original_flash, aiter: original_aiter}
    return FakeRegistry


def spy_kernel(calls):
    def kernel(q, k, v, softmax_scale=None, causal=False):
        calls.append({"softmax_scale": softmax_scale, "causal": causal})
        return "kernel-output"

    return kernel


def install(
    name="test-override", kernel=None, log_prefix="[test]", configured_backend="flash", unsupported=None
):
    return _backend_registry.install_override(
        kernel=kernel or (lambda q, k, v, softmax_scale=None, causal=False: "kernel-output"),
        override_name=name,
        log_prefix=log_prefix,
        description="a test kernel",
        probe=lambda: None,
        configured_backend=configured_backend,
        unsupported=unsupported,
    )


class TestInstall:
    def test_it_rebinds_both_target_backends(self, fake_diffusers):
        assert install() is True
        for backend in fake_diffusers._backends:
            assert getattr(fake_diffusers._backends[backend], _backend_registry.MARKER) == ("test-override")

    def test_it_leaves_arg_names_and_constraints_alone(self, fake_diffusers):
        """Dispatch filters kwargs to the ORIGINAL supported set, and the wrapper
        accepts a superset, so touching these would only break things."""
        before_args = dict(fake_diffusers._supported_arg_names)
        before_constraints = dict(fake_diffusers._constraints)
        install()
        assert fake_diffusers._supported_arg_names == before_args
        assert fake_diffusers._constraints == before_constraints

    def test_it_keeps_the_original_reachable(self, fake_diffusers):
        install()
        for backend, original in fake_diffusers.originals.items():
            assert fake_diffusers._backends[backend]._primus_orig_fn is original

    def test_a_failing_probe_propagates(self, fake_diffusers):
        """A missing kernel library has to fail the patch, which the patch runner
        reports, before anything is rebound."""

        def probe():
            raise ImportError("no kernel library")

        with pytest.raises(ImportError):
            _backend_registry.install_override(
                kernel=lambda *a, **k: None,
                override_name="x",
                log_prefix="[x]",
                description="d",
                probe=probe,
            )

    def test_reinstalling_the_same_override_is_idempotent(self, fake_diffusers):
        assert install() is True
        wrappers = dict(fake_diffusers._backends)
        assert install() is True
        assert fake_diffusers._backends == wrappers

    def test_a_second_different_override_is_refused(self, fake_diffusers, caplog):
        """The regression test for the shared marker. Checking only one's own
        marker means the second override wraps the first one's wrapper: one kernel
        inside the other's fallback path, silently."""
        assert install(name="first") is True
        with caplog.at_level("WARNING"):
            assert install(name="second") is False
        for backend in fake_diffusers._backends:
            owner = getattr(fake_diffusers._backends[backend], _backend_registry.MARKER)
            assert owner == "first"
        assert any("NOT installed on any backend" in r.getMessage() for r in caplog.records)

    def test_a_conflict_on_one_backend_refuses_the_whole_install(self, fake_diffusers, caplog):
        """Splitting the backends between two overrides would make the numerics
        depend on which backend is configured."""
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        aiter = next(b for b in fake_diffusers._backends if b.value == "aiter")
        other = lambda **kwargs: None  # noqa: E731
        setattr(other, _backend_registry.MARKER, "other")
        fake_diffusers._backends[flash] = other
        with caplog.at_level("WARNING"):
            assert install(name="mine") is False
        assert fake_diffusers._backends[aiter] is fake_diffusers.originals[aiter], "AITER must stay untouched"
        messages = [r.getMessage() for r in caplog.records]
        assert any("the other override owns 'flash'" in m for m in messages)
        assert not any("will not run" in m for m in messages), "a refused install is not 'installed'"

    def test_the_refusal_names_the_owner(self, fake_diffusers, caplog):
        install(name="first")
        with caplog.at_level("WARNING"):
            install(name="second", log_prefix="[second]")
        # getMessage() interpolates args into msg. Reaching for `.message % .args`
        # instead double-formats, because caplog has already substituted them.
        joined = " ".join(r.getMessage() for r in caplog.records)
        assert "first" in joined and "[second]" in joined

    def test_an_unregistered_backend_is_skipped(self, fake_diffusers, caplog):
        fake_diffusers._backends.clear()
        with caplog.at_level("WARNING"):
            assert install() is False
        assert any("NOT active" in r.message for r in caplog.records)

    def test_uninstall_restores_the_originals(self, fake_diffusers):
        install(name="mine")
        assert _backend_registry.uninstall_override("mine") == 2
        for backend, original in fake_diffusers.originals.items():
            assert fake_diffusers._backends[backend] is original

    def test_uninstall_ignores_another_overrides_entries(self, fake_diffusers):
        install(name="mine")
        assert _backend_registry.uninstall_override("not-mine") == 0


class TestConfiguredBackend:
    """The override only runs behind FLASH and AITER. A run on any other backend
    installs it and never calls it, so that has to be said at install time."""

    @pytest.mark.parametrize("configured", ["flash", "aiter", "FLASH"])
    def test_a_target_backend_is_quiet(self, fake_diffusers, caplog, configured):
        with caplog.at_level("WARNING"):
            install(configured_backend=configured)
        assert not any("will not run" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "configured,shown", [(None, "unset"), ("native", "'native'"), ("sdpa", "'sdpa'")]
    )
    def test_any_other_backend_is_warned_about(self, fake_diffusers, caplog, configured, shown):
        with caplog.at_level("WARNING"):
            assert install(configured_backend=configured) is True
        messages = [r.getMessage() for r in caplog.records if "will not run" in r.getMessage()]
        assert len(messages) == 1 and shown in messages[0]


class TestDispatch:
    """The plain path reaches the kernel; everything else reaches the original."""

    def _wrapper(self, fake_diffusers, calls):
        install(kernel=spy_kernel(calls))
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        return fake_diffusers._backends[flash]

    def test_the_plain_call_reaches_the_kernel(self, fake_diffusers):
        calls = []
        wrapper = self._wrapper(fake_diffusers, calls)
        assert wrapper(query="q", key="k", value="v") == "kernel-output"
        assert len(calls) == 1

    def test_scale_and_causal_are_forwarded(self, fake_diffusers):
        """The kernel takes softmax_scale/causal while dispatch supplies
        scale/is_causal, so this rename is a real chance to drop a value."""
        calls = []
        wrapper = self._wrapper(fake_diffusers, calls)
        wrapper(query="q", key="k", value="v", scale=0.125, is_causal=True)
        assert calls[0] == {"softmax_scale": 0.125, "causal": True}

    @pytest.mark.parametrize(
        "kwargs,reason",
        [
            ({"_parallel_config": object()}, "context parallelism"),
            ({"return_lse": True}, "return_lse"),
            ({"attn_mask": "mask"}, "attn_mask"),
            ({"dropout_p": 0.1}, "dropout_p"),
            ({"window_size": (256, 256)}, "window_size"),
        ],
    )
    def test_unsupported_calls_reach_the_original(self, fake_diffusers, kwargs, reason):
        calls = []
        wrapper = self._wrapper(fake_diffusers, calls)
        result = wrapper(query="q", key="k", value="v", **kwargs)
        assert result[0] == "original-flash"
        assert calls == [], f"{reason} should not have reached the override kernel"

    def test_the_fallback_warns_once_per_reason(self, fake_diffusers, caplog):
        wrapper = self._wrapper(fake_diffusers, [])
        with caplog.at_level("WARNING"):
            wrapper(query="q", key="k", value="v", return_lse=True)
            wrapper(query="q", key="k", value="v", return_lse=True)
        assert sum("falling back" in r.message for r in caplog.records) == 1

    def test_distinct_reasons_each_warn(self, fake_diffusers, caplog):
        wrapper = self._wrapper(fake_diffusers, [])
        with caplog.at_level("WARNING"):
            wrapper(query="q", key="k", value="v", return_lse=True)
            wrapper(query="q", key="k", value="v", dropout_p=0.5)
        assert sum("falling back" in r.message for r in caplog.records) == 2

    def test_the_first_served_call_is_announced_once(self, fake_diffusers, caplog):
        """Installed is not the same as running; the log has to say which."""
        wrapper = self._wrapper(fake_diffusers, [])
        with caplog.at_level("INFO"):
            wrapper(query="q", key="k", value="v")
            wrapper(query="q", key="k", value="v")
        assert sum("first call served" in r.getMessage() for r in caplog.records) == 1

    def test_a_fallback_is_not_announced_as_served(self, fake_diffusers, caplog):
        wrapper = self._wrapper(fake_diffusers, [])
        with caplog.at_level("INFO"):
            wrapper(query="q", key="k", value="v", return_lse=True)
        assert not any("first call served" in r.getMessage() for r in caplog.records)

    def test_a_kernel_specific_reason_falls_back(self, fake_diffusers, caplog):
        calls = []
        install(kernel=spy_kernel(calls), unsupported=lambda q, k, v, is_causal: "the keys are odd")
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        with caplog.at_level("WARNING"):
            result = fake_diffusers._backends[flash](query="q", key="k", value="v")
        assert result[0] == "original-flash"
        assert calls == []
        assert any("the keys are odd" in r.getMessage() for r in caplog.records)

    def test_the_generic_reasons_are_checked_before_the_kernel_specific_one(self, fake_diffusers):
        """The kernel check may read tensor shapes; a call that is falling back
        anyway should not depend on it."""
        seen = []
        install(unsupported=lambda q, k, v, is_causal: seen.append(1))
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        fake_diffusers._backends[flash](query="q", key="k", value="v", return_lse=True)
        assert seen == []

    def test_the_kernel_specific_check_sees_is_causal(self, fake_diffusers):
        seen = []
        install(unsupported=lambda q, k, v, is_causal: seen.append(is_causal))
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        fake_diffusers._backends[flash](query="q", key="k", value="v", is_causal=True)
        assert seen == [True]

    def test_an_argument_the_kernel_does_not_know_falls_back_with_it(self, fake_diffusers, caplog):
        """A later diffusers may add an argument to a backend; dispatch would pass
        it, so it must reach the original kernel rather than raise a TypeError."""
        calls = []
        wrapper = self._wrapper(fake_diffusers, calls)
        with caplog.at_level("WARNING"):
            result = wrapper(query="q", key="k", value="v", new_option=3)
        assert result[0] == "original-flash" and result[1]["new_option"] == 3
        assert calls == []
        assert any("new_option" in r.getMessage() for r in caplog.records)

    def test_window_size_is_not_passed_to_a_backend_that_rejects_it(self, fake_diffusers):
        """AITER's original does not accept window_size; passing it would be a
        TypeError that only surfaces once a fallback actually fires."""
        install()
        aiter = next(b for b in fake_diffusers._backends if b.value == "aiter")
        result = fake_diffusers._backends[aiter](query="q", key="k", value="v", return_lse=True)
        assert result[0] == "original-aiter"
        assert "window_size" not in result[1]

    def test_window_size_is_passed_to_a_backend_that_accepts_it(self, fake_diffusers):
        install()
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        result = fake_diffusers._backends[flash](query="q", key="k", value="v", return_lse=True)
        assert result[1]["window_size"] == (-1, -1)


class TestUnsupportedReason:
    def test_the_plain_call_is_supported(self):
        assert _backend_registry.unsupported_reason(None, 0.0, (-1, -1), False, None) is None

    def test_a_none_window_size_is_supported(self):
        assert _backend_registry.unsupported_reason(None, 0.0, None, False, None) is None

    def test_each_condition_is_reported(self):
        assert "context parallelism" in _backend_registry.unsupported_reason(
            None, 0.0, (-1, -1), False, object()
        )
        assert "return_lse" in _backend_registry.unsupported_reason(None, 0.0, (-1, -1), True, None)
        assert "attn_mask" in _backend_registry.unsupported_reason("m", 0.0, (-1, -1), False, None)
        assert "dropout_p" in _backend_registry.unsupported_reason(None, 0.3, (-1, -1), False, None)
        assert "window_size" in _backend_registry.unsupported_reason(None, 0.0, (8, 8), False, None)

    def test_context_parallelism_is_checked_first(self):
        """A CP run with a mask should report CP, since that is the condition that
        makes the whole path inapplicable."""
        reason = _backend_registry.unsupported_reason("m", 0.5, (8, 8), True, object())
        assert "context parallelism" in reason

    def test_a_cp_capable_override_is_not_turned_away_for_cp(self):
        assert (
            _backend_registry.unsupported_reason(None, 0.0, (-1, -1), False, object(), cp_capable=True)
            is None
        )

    def test_a_cp_capable_override_still_checks_the_rest(self):
        reason = _backend_registry.unsupported_reason("m", 0.0, (-1, -1), False, object(), cp_capable=True)
        assert "attn_mask" in reason


def fake_parallel_config(ulysses_degree=2, ring_degree=1, meshes=True, **flags):
    cp = types.SimpleNamespace(
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        ulysses_anything=flags.get("ulysses_anything", False),
        ring_anything=flags.get("ring_anything", False),
        _ulysses_mesh=types.SimpleNamespace(get_group=lambda: "ulysses-group") if meshes else None,
        _ring_mesh=types.SimpleNamespace(get_group=lambda: "ring-group") if meshes else None,
    )
    return types.SimpleNamespace(context_parallel_config=cp)


class TestContextParallel:
    """An override with a CP kernel serves diffusers' plain ulysses/ring calls;
    everything a CP kernel cannot lay out the same way stays on the original."""

    query = types.SimpleNamespace(shape=(1, 18720, 40, 128))

    def _wrapper(self, fake_diffusers, calls, cp_calls):
        def cp_kernel(q, k, v, softmax_scale=None, causal=False, parallel_config=None):
            cp_calls.append({"softmax_scale": softmax_scale, "causal": causal, "pc": parallel_config})
            return "cp-output"

        _backend_registry.install_override(
            kernel=spy_kernel(calls),
            override_name="test-cp",
            log_prefix="[test]",
            description="a test kernel",
            probe=lambda: None,
            configured_backend="flash",
            cp_kernel=cp_kernel,
        )
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        return fake_diffusers._backends[flash]

    def test_a_cp_call_reaches_the_cp_kernel_with_its_config(self, fake_diffusers):
        calls, cp_calls = [], []
        wrapper = self._wrapper(fake_diffusers, calls, cp_calls)
        pc = fake_parallel_config()
        assert wrapper(query=self.query, key="k", value="v", scale=0.125, _parallel_config=pc) == "cp-output"
        assert cp_calls == [{"softmax_scale": 0.125, "causal": False, "pc": pc}]
        assert calls == []

    def test_a_plain_call_still_reaches_the_plain_kernel(self, fake_diffusers):
        calls, cp_calls = [], []
        wrapper = self._wrapper(fake_diffusers, calls, cp_calls)
        assert wrapper(query=self.query, key="k", value="v") == "kernel-output"
        assert len(calls) == 1 and cp_calls == []

    def test_an_override_without_a_cp_kernel_falls_back_under_cp(self, fake_diffusers):
        calls = []
        install(kernel=spy_kernel(calls))
        flash = next(b for b in fake_diffusers._backends if b.value == "flash")
        result = fake_diffusers._backends[flash](
            query=self.query, key="k", value="v", _parallel_config=fake_parallel_config()
        )
        assert result[0] == "original-flash" and calls == []

    @pytest.mark.parametrize(
        "pc,kwargs,reason",
        [
            (fake_parallel_config(ulysses_anything=True), {}, "ulysses_anything"),
            (fake_parallel_config(ulysses_degree=1, ring_degree=2, ring_anything=True), {}, "ring_anything"),
            (fake_parallel_config(meshes=False), {}, "meshes"),
            (fake_parallel_config(ulysses_degree=3), {}, "do not divide"),
            (fake_parallel_config(), {"is_causal": True}, "causal"),
            (fake_parallel_config(), {"return_lse": True}, "return_lse"),
            (fake_parallel_config(), {"attn_mask": "mask"}, "attn_mask"),
        ],
    )
    def test_what_a_cp_kernel_cannot_serve_reaches_the_original(
        self, fake_diffusers, caplog, pc, kwargs, reason
    ):
        calls, cp_calls = [], []
        wrapper = self._wrapper(fake_diffusers, calls, cp_calls)
        with caplog.at_level("WARNING"):
            result = wrapper(query=self.query, key="k", value="v", _parallel_config=pc, **kwargs)
        assert result[0] == "original-flash"
        assert calls == [] and cp_calls == []
        assert any(reason in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "key_shape,reason",
        [((1, 512, 40, 128), "keys of length 512"), ((1, 18720, 5, 128), "5 key heads do not divide")],
    )
    def test_cross_attention_and_indivisible_key_heads_reach_the_original(
        self, fake_diffusers, caplog, key_shape, reason
    ):
        """Turbo's head exchange sizes the keys from the queries and splits their heads too."""
        calls, cp_calls = [], []
        wrapper = self._wrapper(fake_diffusers, calls, cp_calls)
        key = types.SimpleNamespace(shape=key_shape)
        with caplog.at_level("WARNING"):
            result = wrapper(query=self.query, key=key, value=key, _parallel_config=fake_parallel_config())
        assert result[0] == "original-flash"
        assert calls == [] and cp_calls == []
        assert any(reason in r.getMessage() for r in caplog.records)

    def test_a_self_attention_key_is_served(self, fake_diffusers):
        calls, cp_calls = [], []
        wrapper = self._wrapper(fake_diffusers, calls, cp_calls)
        key = types.SimpleNamespace(shape=self.query.shape)
        out = wrapper(query=self.query, key=key, value=key, _parallel_config=fake_parallel_config())
        assert out == "cp-output" and len(cp_calls) == 1

    def test_cp_and_plain_service_are_announced_separately(self, fake_diffusers, caplog):
        wrapper = self._wrapper(fake_diffusers, [], [])
        with caplog.at_level("INFO"):
            wrapper(query=self.query, key="k", value="v")
            wrapper(query=self.query, key="k", value="v", _parallel_config=fake_parallel_config())
            wrapper(query=self.query, key="k", value="v", _parallel_config=fake_parallel_config())
        messages = [r.getMessage() for r in caplog.records]
        assert sum("first call served" in m for m in messages) == 1
        assert sum("first context-parallel call served" in m for m in messages) == 1

    def test_the_nondeterministic_cp_kernel_passes_both_groups(self, monkeypatch):
        """Turbo reads a missing ring group as the world group, so the size-1 ring
        group of a pure-ulysses config has to be passed explicitly."""
        from primus.backends.automodel.attention import nondeterministic

        seen = {}

        def flash_attn_usp_func(q, k, v, **kwargs):
            seen.update(kwargs)
            return "usp-output"

        ops = types.ModuleType("primus_turbo.pytorch.ops")
        ops.flash_attn_usp_func = flash_attn_usp_func
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", ops)

        out = nondeterministic.flash_attn_bf16_nondet_cp(
            "q", "k", "v", softmax_scale=0.1, causal=False, parallel_config=fake_parallel_config()
        )
        assert out == "usp-output"
        assert seen == {
            "softmax_scale": 0.1,
            "causal": False,
            "deterministic": False,
            "ulysses_group": "ulysses-group",
            "ring_group": "ring-group",
        }

    @pytest.mark.parametrize("with_usp", [True, False])
    def test_the_nondeterministic_install_brings_the_cp_kernel_turbo_has(self, monkeypatch, caplog, with_usp):
        """A Turbo without the sequence-parallel entry keeps the plain override."""
        from primus.backends.automodel.attention import nondeterministic

        ops = types.ModuleType("primus_turbo.pytorch.ops")
        ops.flash_attn_func = lambda *args, **kwargs: None
        if with_usp:
            ops.flash_attn_usp_func = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", ops)
        seen = {}

        def install_override(**kwargs):
            kwargs["probe"]()
            seen.update(kwargs)
            return True

        monkeypatch.setattr(nondeterministic._backend_registry, "install_override", install_override)
        with caplog.at_level("WARNING"):
            assert nondeterministic.install("flash") is True
        assert seen["cp_kernel"] is (nondeterministic.flash_attn_bf16_nondet_cp if with_usp else None)
        warned = any("no flash_attn_usp_func" in r.getMessage() for r in caplog.records)
        assert warned is not with_usp


class TestWarmBackendCache:
    """Primus-Turbo parses PRIMUS_TURBO_ATTN_BACKEND on the first attention call, which would otherwise
    happen inside torch.compile's trace and make it run every block eagerly; installing parses it first."""

    @pytest.fixture
    def turbo_backend(self, monkeypatch):
        """A fake ``primus_turbo.pytorch.core.backend`` that records what the override reads."""
        calls = []

        class PrecisionType:
            BF16_FP16_FP32 = "bf16"

        class GlobalBackendManager:
            @classmethod
            def get_attn_backend(cls, precision):
                calls.append(precision)

        module = types.ModuleType("primus_turbo.pytorch.core.backend")
        module.GlobalBackendManager = GlobalBackendManager
        module.PrecisionType = PrecisionType
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.core.backend", module)
        ops = types.ModuleType("primus_turbo.pytorch.ops")
        ops.flash_attn_func = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", ops)
        return module, calls

    @staticmethod
    def install_with_probe_only(monkeypatch):
        from primus.backends.automodel.attention import nondeterministic

        def install_override(**kwargs):
            kwargs["probe"]()
            return True

        monkeypatch.setattr(nondeterministic._backend_registry, "install_override", install_override)
        return nondeterministic

    def test_install_reads_the_bf16_attention_backend(self, monkeypatch, turbo_backend):
        _, calls = turbo_backend
        assert self.install_with_probe_only(monkeypatch).install("flash") is True
        assert calls == ["bf16"]

    def test_a_turbo_without_the_manager_logs_and_continues(self, monkeypatch, turbo_backend, caplog):
        module, calls = turbo_backend
        del module.GlobalBackendManager
        with caplog.at_level("INFO"):
            assert self.install_with_probe_only(monkeypatch).install("flash") is True
        assert calls == []
        assert any("could not warm" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "value, error",
        [
            ("NOPE", KeyError("NOPE")),
            ("fp16x:aiter", AssertionError("Precision FP16X not supported.")),
        ],
    )
    def test_an_unknown_backend_name_stops_the_run_and_names_the_value(
        self, monkeypatch, turbo_backend, value, error
    ):
        """SystemExit, not KeyError or AssertionError: AutoModel runs its patches without ``stop_on_error``,
        so only a ``BaseException`` reaches the run. It is raised before anything is rebound, and names the
        value. Primus-Turbo rejects an unknown backend with a KeyError and an unknown precision with an
        AssertionError."""
        module, _ = turbo_backend

        def get_attn_backend(precision):
            raise error

        module.GlobalBackendManager.get_attn_backend = staticmethod(get_attn_backend)
        monkeypatch.setenv("PRIMUS_TURBO_ATTN_BACKEND", value)
        with pytest.raises(SystemExit, match=f"PRIMUS_TURBO_ATTN_BACKEND='{value}'"):
            self.install_with_probe_only(monkeypatch).install("flash")

    def test_a_known_backend_name_does_not_stop_the_run(self, monkeypatch, turbo_backend):
        monkeypatch.setenv("PRIMUS_TURBO_ATTN_BACKEND", "AITER")
        assert self.install_with_probe_only(monkeypatch).install("flash") is True


class TestXAttention:
    """The xAttention override: what it turns away, and what has to hold before it rebinds anything."""

    @pytest.fixture
    def on_arch(self, monkeypatch):
        import primus.core.utils.gpu_arch as gpu_arch

        return lambda arch: monkeypatch.setattr(gpu_arch, "gfx_arch", lambda: arch)

    @pytest.fixture
    def core(self, monkeypatch, on_arch):
        """``xattention_attention`` on an MI455X (gfx1250) with an xAttention build that loads."""
        pytest.importorskip("torch")
        from primus.backends.megatron.core.extensions import (
            xattention_attention as core,
        )

        on_arch("gfx1250")
        monkeypatch.setattr(core, "load_xattention", lambda: None)
        return core

    @staticmethod
    def _qkv(heads=4, kv_heads=4, head_dim=64, dtype=None):
        import torch

        dtype = dtype or torch.bfloat16
        q = torch.zeros(2, 8, heads, head_dim, dtype=dtype)
        k = torch.zeros(2, 8, kv_heads, head_dim, dtype=dtype)
        return q, k, k

    def test_settings(self, set_option):
        from primus.backends.automodel.attention import (
            fp8,
            nondeterministic,
            xattention,
        )

        assert xattention.is_enabled() is False and xattention.precision() == "bf16"
        set_option("primus_turbo.attention_backend", "default")
        assert xattention.is_enabled() is False
        set_option("primus_turbo.attention_backend", " XAttention ")
        assert xattention.is_enabled() is True and xattention.precision() == "bf16"
        # the precision is the one Primus-Turbo's attention is asked for
        set_option("primus_turbo.fp8_attention", True)
        assert xattention.is_enabled() is True and xattention.precision() == "fp8"
        assert xattention.OVERRIDE_NAME not in (fp8.OVERRIDE_NAME, nondeterministic.OVERRIDE_NAME)

    def test_a_backend_it_does_not_know_is_refused(self, set_option):
        """Read as "not xattention", it would train on the default kernels without a word."""
        from primus.backends.automodel.attention import xattention

        set_option("primus_turbo.attention_backend", "flydsl")
        with pytest.raises(
            ValueError, match="attention_backend='flydsl' invalid; expected default or xattention"
        ):
            xattention.is_enabled()

    @staticmethod
    def _attention_patches():
        import primus.backends.automodel.patches  # noqa: F401
        from primus.core.patches.patch_registry import PatchRegistry

        by_id = {p.id: p for p in PatchRegistry.iter_patches(backend="automodel", phase="before_train")}
        return (
            by_id["automodel.attention.xattention"],
            by_id["automodel.attention.fp8"],
            by_id["automodel.attention.nondeterministic"],
        )

    def test_the_patch_runs_first_and_is_gated_by_its_setting(self, set_option):
        patch, turbo_fp8, nondet = self._attention_patches()
        # the first override in owns the registry entries: asking for xAttention decides the kernel
        assert patch.priority < turbo_fp8.priority
        assert patch.priority < nondet.priority
        assert patch.condition(None) is False
        set_option("primus_turbo.attention_backend", "xattention")
        assert patch.condition(None) is True

    def test_the_turbo_fp8_override_steps_aside(self, set_option):
        """fp8_attention picks the precision of whichever backend serves attention, not a second override."""
        patch, turbo_fp8, _ = self._attention_patches()

        set_option("primus_turbo.fp8_attention", True)
        assert (patch.condition(None), turbo_fp8.condition(None)) == (False, True)
        set_option("primus_turbo.attention_backend", "xattention")
        assert (patch.condition(None), turbo_fp8.condition(None)) == (True, False)

    @pytest.mark.parametrize("section", [{"enabled": True}, {"enabled": False}, {"precision": "fp8"}, {}])
    def test_the_removed_settings_stop_the_run(self, section):
        """They were this override's switch: ignored, the run would train without xAttention and exit 0."""
        from types import SimpleNamespace

        from primus.backends.automodel import options
        from primus.core.patches import run_patches

        options.load({"primus_xattention": section})
        args = SimpleNamespace()
        extra = {"module_config": SimpleNamespace(params=args), "backend_args": args}
        with pytest.raises(
            ValueError, match="primus_xattention.* has been removed; set primus_turbo.attention"
        ):
            run_patches(backend="automodel", phase="before_train", extra=extra)

    def test_what_the_kernels_cannot_serve_falls_back(self, core, on_arch, set_option):
        import torch

        from primus.backends.automodel.attention import xattention

        assert xattention.unsupported(*self._qkv()) is None
        assert xattention.unsupported(*self._qkv(heads=8, kv_heads=2)) is None
        assert "torch.float32" in xattention.unsupported(*self._qkv(dtype=torch.float32))
        assert "up to 128" in xattention.unsupported(*self._qkv(head_dim=160))
        assert "6 query heads do not divide by 4 key heads" in xattention.unsupported(
            *self._qkv(heads=6, kv_heads=4)
        )
        q, k, _ = self._qkv()
        assert "multi-latent" in xattention.unsupported(q, k, k[..., :32])

        # the limits are the precision's and the GPU's
        assert xattention.unsupported(*self._qkv(head_dim=100)) is None
        set_option("primus_turbo.fp8_attention", True)
        assert "multiple of 8" in xattention.unsupported(*self._qkv(head_dim=100))
        on_arch("gfx950")
        assert "on gfx950" in xattention.unsupported(*self._qkv(head_dim=96))

    @pytest.mark.parametrize("fp8_attention", [False, True])
    def test_install_rebinds_the_target_backends(
        self, core, fake_diffusers, set_option, monkeypatch, caplog, fp8_attention
    ):
        from primus.backends.automodel.attention import xattention

        monkeypatch.setattr(core, "check_fp8_quantizer", lambda: None)
        set_option("primus_turbo.fp8_attention", fp8_attention)
        with caplog.at_level("WARNING"):
            assert xattention.install("flash") is True
        for backend in fake_diffusers._backends:
            assert getattr(fake_diffusers._backends[backend], _backend_registry.MARKER) == "xattention"
        # bf16 is what a run gets by leaving fp8_attention off, and its backward is not reliable yet
        warned = any("runs bf16 attention" in r.getMessage() for r in caplog.records)
        assert warned is not fp8_attention

    def test_a_precision_without_kernels_is_refused_before_rebinding(self, core, on_arch, fake_diffusers):
        from primus.backends.automodel.attention import xattention

        on_arch("gfx950")  # fp8 kernels only, and the default precision is bf16
        with pytest.raises(NotImplementedError, match="no bf16 kernels for gfx950"):
            xattention.install("flash")
        assert fake_diffusers._backends == fake_diffusers.originals

    def test_fp8_on_an_older_primus_turbo_is_refused_before_rebinding(
        self, core, fake_diffusers, set_option, monkeypatch
    ):
        """The ops are built at the first attention call, where this would otherwise fail mid-run."""
        from primus.backends.automodel.attention import xattention

        def refuse():
            raise ImportError("quantize_fp8() takes no `scale`")

        monkeypatch.setattr(core, "check_fp8_quantizer", refuse)
        assert xattention.install("flash") is True  # bf16 does not need it
        _backend_registry.uninstall_override(xattention.OVERRIDE_NAME)

        set_option("primus_turbo.fp8_attention", True)
        with pytest.raises(ImportError, match="takes no `scale`"):
            xattention.install("flash")
        assert fake_diffusers._backends == fake_diffusers.originals

    def test_a_missing_build_is_refused_before_rebinding(self, core, fake_diffusers, monkeypatch):
        from primus.backends.automodel.attention import xattention

        def missing():
            raise ImportError("no xattention module")

        monkeypatch.setattr(core, "load_xattention", missing)
        with pytest.raises(ImportError, match="no xattention module"):
            xattention.install("flash")
        assert fake_diffusers._backends == fake_diffusers.originals

    def test_one_batch_first_sync_op_serves_each_shape(self, core, set_option, monkeypatch):
        from primus.backends.automodel.attention import xattention

        built = []

        class FakeOp:
            def __init__(self, **kwargs):
                built.append(kwargs)

            def __call__(self, q, k, v, softmax_scale=None, causal=False):
                return ("out", softmax_scale, causal)

        monkeypatch.setattr(core, "XAttentionOp", FakeOp)
        monkeypatch.setattr(xattention, "_ops", {})
        set_option("primus_turbo.fp8_attention", True)
        set_option("primus_turbo.xattention_fp8_ds_headroom", 4)

        q, k, v = self._qkv()
        assert xattention.xattention_bshd(q, k, v, softmax_scale=0.5, causal=True) == ("out", 0.5, True)
        xattention.xattention_bshd(q, k, v)
        xattention.xattention_bshd(*self._qkv(heads=8, kv_heads=2))
        assert len(built) == 2  # the two calls of one shape share an op
        assert built[0] == dict(
            precision="fp8",
            ds_guard="sync",
            ds_headroom=4.0,
            name="diffusers attention (2, 8, 4, 64)",
            layout="bshd",
        )


class TestSettings:
    def test_fp8_attn_is_off_by_default(self, set_option):
        from primus.backends.automodel.attention import fp8

        assert fp8.is_enabled() is False
        set_option("primus_turbo.fp8_attention", True)
        assert fp8.is_enabled() is True

    def test_nondeterministic_is_off_by_default(self, set_option):
        from primus.backends.automodel.attention import nondeterministic

        assert nondeterministic.is_enabled() is False
        set_option("primus_turbo.nondeterministic_attention", True)
        assert nondeterministic.is_enabled() is True

    def test_the_two_overrides_have_distinct_names(self):
        """They share a marker namespace, so a collision would make each look
        already-installed to the other."""
        from primus.backends.automodel.attention import fp8, nondeterministic

        assert fp8.OVERRIDE_NAME != nondeterministic.OVERRIDE_NAME


class TestPatchRegistration:
    def _patches(self):
        import primus.backends.automodel.patches  # noqa: F401
        from primus.core.patches.patch_registry import PatchRegistry

        return {p.id: p for p in PatchRegistry.iter_patches(backend="automodel", phase="before_train")}

    def test_both_overrides_are_registered(self):
        by_id = self._patches()
        assert "automodel.attention.fp8" in by_id
        assert "automodel.attention.nondeterministic" in by_id

    def test_fp8_attention_takes_precedence(self):
        """Whichever installs first owns the registry entries, so the priority is
        what decides the winner."""
        by_id = self._patches()
        assert (
            by_id["automodel.attention.fp8"].priority < by_id["automodel.attention.nondeterministic"].priority
        )

    @pytest.mark.parametrize(
        "patch_id,setting",
        [
            ("automodel.attention.fp8", "primus_turbo.fp8_attention"),
            ("automodel.attention.nondeterministic", "primus_turbo.nondeterministic_attention"),
        ],
    )
    def test_each_patch_is_gated_by_its_setting(self, set_option, patch_id, setting):
        patch = self._patches()[patch_id]
        assert patch.condition(None) is False
        set_option(setting, True)
        assert patch.condition(None) is True


class TestPadToBlock:
    """The pad-to-64 wrapper. Needs torch for the tensor path, so the arithmetic
    is checked separately from the padding itself."""

    def test_the_block_size_matches_the_kernel(self):
        from primus.backends.automodel.attention import fp8

        assert fp8.ATTN_BLOCK == 64

    @pytest.mark.parametrize(
        "seqlen,expected",
        [(64, 64), (128, 128), (1, 64), (63, 64), (65, 128), (4608, 4608), (256, 256)],
    )
    def test_the_padded_length_is_the_next_multiple(self, seqlen, expected):
        assert ((seqlen + 63) // 64) * 64 == expected

    @pytest.mark.parametrize("skv,aligned", [(64, True), (4096, True), (77, False), (300, False)])
    def test_only_aligned_keys_are_served(self, skv, aligned):
        """A zero-padded key adds exp(0) to every softmax denominator, which
        dilutes a short text context badly; unaligned keys fall back instead."""
        from primus.backends.automodel.attention import fp8

        q = types.SimpleNamespace(shape=(1, 100, 4, 64))
        kv = types.SimpleNamespace(shape=(1, skv, 4, 64))
        reason = fp8.unaligned_lengths(q, kv, kv)
        assert (reason is None) is aligned
        if not aligned:
            assert str(skv) in reason

    @pytest.mark.parametrize("sq,served", [(100, False), (128, True)])
    def test_a_causal_call_needs_aligned_queries(self, sq, served):
        """The causal mask is aligned bottom-right when the lengths differ, so
        padding the queries would move the diagonal."""
        from primus.backends.automodel.attention import fp8

        q = types.SimpleNamespace(shape=(1, sq, 4, 64))
        kv = types.SimpleNamespace(shape=(1, 256, 4, 64))
        reason = fp8.unaligned_lengths(q, kv, kv, is_causal=True)
        assert (reason is None) is served
        if not served:
            assert "causal" in reason

    def test_a_non_causal_call_pads_unaligned_queries(self):
        from primus.backends.automodel.attention import fp8

        q = types.SimpleNamespace(shape=(1, 100, 4, 64))
        kv = types.SimpleNamespace(shape=(1, 256, 4, 64))
        assert fp8.unaligned_lengths(q, kv, kv, is_causal=False) is None


try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@pytest.mark.skipif(torch is None, reason="the padding tests need torch")
class TestPadding:
    def test_a_conforming_sequence_is_returned_untouched(self):
        from primus.backends.automodel.attention import fp8

        t = torch.zeros(2, 128, 4, 64)
        padded, real = fp8.pad_to_block(t)
        assert padded is t, "the common case should allocate nothing"
        assert real == 128

    def test_a_nonconforming_sequence_is_padded(self):
        from primus.backends.automodel.attention import fp8

        t = torch.ones(2, 100, 4, 64)
        padded, real = fp8.pad_to_block(t)
        assert padded.shape[1] == 128
        assert real == 100

    def test_only_the_sequence_dim_is_padded(self):
        from primus.backends.automodel.attention import fp8

        t = torch.ones(2, 100, 4, 64)
        padded, _ = fp8.pad_to_block(t)
        assert padded.shape[0] == 2 and padded.shape[2] == 4 and padded.shape[3] == 64

    def test_the_padding_is_zeros_and_the_data_survives(self):
        from primus.backends.automodel.attention import fp8

        t = torch.ones(1, 100, 1, 8)
        padded, real = fp8.pad_to_block(t)
        assert torch.all(padded[:, :real] == 1)
        assert torch.all(padded[:, real:] == 0)

    def test_only_the_query_is_padded_and_sliced_back(self, monkeypatch):
        """Query rows are independent, so padding them is exact; the keys reach
        the kernel as they are."""
        from primus.backends.automodel.attention import fp8

        seen = {}

        def flash_attn_fp8_func(q, k, v, softmax_scale=None, causal=False):
            seen.update(q=tuple(q.shape), k=tuple(k.shape), v=tuple(v.shape))
            return q * 2

        ops = types.ModuleType("primus_turbo.pytorch.ops")
        ops.flash_attn_fp8_func = flash_attn_fp8_func
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", ops)

        q = torch.ones(1, 100, 2, 8)
        kv = torch.ones(1, 128, 2, 8)
        out = fp8.flash_attn_fp8_pad64(q, kv, kv)
        assert seen == {"q": (1, 128, 2, 8), "k": (1, 128, 2, 8), "v": (1, 128, 2, 8)}
        assert out.shape == q.shape and torch.all(out == 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
