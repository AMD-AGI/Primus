###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Turbo attention wiring on CPU: the override seam, fallbacks, processors, hooks, CP plumbing.

The kernels themselves need a GPU and Primus-Turbo; those checks are in
tests/integration_tests/backends/diffusion/diffusers/attention/. Where a test needs Primus-Turbo's import it installs a
fake ``primus_turbo.pytorch.ops`` (``fake_turbo``).
"""

import logging
import sys
import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.attention import turbo  # noqa: E402
from primus.backends.diffusion.diffusers.attention import base, cp  # noqa: E402
from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from primus.backends.diffusion.diffusers.interface import Capabilities  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


@pytest.fixture(autouse=True)
def _flash_attn_installed(flash_attn_present):
    """Every test here starts with the flash_attn flag set (conftest ``flash_attn_present``)."""


@pytest.fixture
def fake_turbo(monkeypatch):
    """An importable ``primus_turbo.pytorch.ops`` with flash attention kernels (plain SDPA math), so the probe passes
    and the override installs without a GPU."""
    import torch.nn.functional as F

    def flash(q, k, v, softmax_scale=None, causal=False, deterministic=False):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal, scale=softmax_scale
        )
        return out.transpose(1, 2)

    ops = types.ModuleType("primus_turbo.pytorch.ops")
    ops.flash_attn_func = flash
    ops.flash_attn_fp8_func = flash
    pkg, sub = types.ModuleType("primus_turbo"), types.ModuleType("primus_turbo.pytorch")
    pkg.__path__, sub.__path__ = [], []
    for name, mod in (
        ("primus_turbo", pkg),
        ("primus_turbo.pytorch", sub),
        ("primus_turbo.pytorch.ops", ops),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return ops


@pytest.fixture
def turbo_unusable(monkeypatch):
    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo here")

    monkeypatch.setattr(db, "check_turbo_attention", refuse)


def sdpa_orig(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, window_size=None,
              return_lse=False, _parallel_config=None, **kw):  # fmt: skip
    return "orig"


def make(kernel=None, **kw):
    calls = []

    def k(q, k_, v, softmax_scale=None, causal=False):
        calls.append((softmax_scale, causal))
        return "kernel"

    fn = db.make_override(
        sdpa_orig, "flash", True, kernel=kernel or k, override_name="t", log_prefix="[t]", **kw
    )
    return fn, calls


Q = torch.zeros(1, 4, 2, 8)


def test_plain_call_runs_kernel():
    fn, calls = make()
    assert fn(Q, Q, Q, scale=0.5, is_causal=True) == "kernel" and calls == [(0.5, True)]


@pytest.mark.parametrize("kwargs", [{"window_size": (4, 4)}, {"return_lse": True}])
def test_calls_sdpa_cannot_express_keep_the_original_kernel(kwargs):
    fn, calls = make()
    assert fn(Q, Q, Q, **kwargs) == "orig" and not calls


def test_a_refused_ring_context_parallel_call_keeps_the_original_kernel(monkeypatch):
    # diffusers' native backend cannot run a ring call (its ring loop asks the forward op for the log-sum-exp)
    monkeypatch.setattr(db, "_native_sdpa", lambda *a, **k: "sdpa")

    def config(ring_degree):
        return types.SimpleNamespace(context_parallel_config=types.SimpleNamespace(ring_degree=ring_degree))

    fn, calls = make()  # no CP kernel: every context-parallel call is refused
    assert fn(Q, Q, Q, _parallel_config=config(2)) == "orig"
    assert fn(Q, Q, Q, _parallel_config=config(1)) == "sdpa"  # Ulysses only: torch SDPA takes it
    assert not calls


def test_a_masked_call_falls_back_to_torch_sdpa_with_a_warning(caplog):
    import torch.nn.functional as F

    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 5, 3, 8) for _ in range(3))
    mask = torch.rand(2, 1, 5, 5) > 0.3
    fn, calls = make()
    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        out = fn(q, k, v, attn_mask=mask)
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
    ).transpose(1, 2)
    torch.testing.assert_close(out, ref)
    assert not calls and any("falling back to torch SDPA" in r.getMessage() for r in caplog.records)


def test_dropout_and_grouped_query_calls_reach_torch_sdpa_with_their_arguments(monkeypatch):
    seen = []
    monkeypatch.setattr(db, "_native_sdpa", lambda q, k, v, **kw: seen.append(kw) or "sdpa")
    fn, calls = make(
        unsupported=lambda q, k, v, causal: "grouped-query attention" if k.shape[2] != q.shape[2] else None
    )
    assert fn(Q, Q, Q, dropout_p=0.1, scale=0.5) == "sdpa"
    assert seen[-1]["dropout_p"] == 0.1 and seen[-1]["scale"] == 0.5 and seen[-1]["attn_mask"] is None
    kv = torch.zeros(1, 4, 1, 8)
    assert fn(Q, kv, kv) == "sdpa" and not calls


def test_a_2d_key_padding_mask_is_reshaped_like_the_native_backend():
    import torch.nn.functional as F

    q, k, v = (torch.randn(2, 5, 3, 8) for _ in range(3))
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    fn, _ = make()
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask[:, None, None, :]
    ).transpose(1, 2)
    torch.testing.assert_close(fn(q, k, v, attn_mask=mask), ref)


def test_masked_call_with_turbo_flash_installed_equals_torch_sdpa_and_does_not_raise(fake_turbo, monkeypatch):
    """diffusers 0.43's FLASH function raises on any mask: the installed override must not hand a masked call to it."""
    import torch.nn.functional as F
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    q, k, v = (torch.randn(2, 6, 2, 8, dtype=torch.bfloat16) for _ in range(3))
    mask = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    original = reg._backends[AttentionBackendName.FLASH]
    with pytest.raises(ValueError, match="attn_mask"):
        original(query=q, key=k, value=v, attn_mask=mask)  # the problem the fallback avoids
    ran = []
    # the fake kernel, recorded: its output equals torch SDPA's, so only a record tells the two paths apart
    flash = fake_turbo.flash_attn_func
    fake_turbo.flash_attn_func = lambda *a, **kw: ran.append(1) or flash(*a, **kw)
    assert db.install_turbo_attention("flash", configured_backend="flash")
    out = reg._backends[AttentionBackendName.FLASH](query=q, key=k, value=v, attn_mask=mask)
    assert not ran  # the masked call went to torch SDPA, not to the kernel
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask[:, None, None, :]
    ).transpose(1, 2)
    torch.testing.assert_close(out, ref)
    # the CPU tensors stand in for device tensors: the kernel takes the call
    monkeypatch.setattr(db, "_on_gpu", lambda t: True)
    served = reg._backends[AttentionBackendName.FLASH](
        query=q, key=k, value=v
    )  # the unmasked call runs the kernel
    assert served.shape == q.shape and len(ran) == 1


def test_cp_without_cp_kernel_falls_back_and_with_it_runs(monkeypatch):
    sdpa = []
    monkeypatch.setattr(db, "_native_sdpa", lambda *a, **k: sdpa.append(k["parallel_config"]) or "sdpa")
    fn, calls = make()
    pc = object()
    assert fn(Q, Q, Q, _parallel_config=pc) == "sdpa" and sdpa == [pc]  # no cp kernel -> torch SDPA
    seen = {}

    def cpk(q, k, v, softmax_scale=None, causal=False, parallel_config=None):
        seen["pc"] = parallel_config
        return "cp"

    cfg = type(
        "C",
        (),
        {
            "context_parallel_config": type(
                "X", (), {"_ulysses_mesh": 1, "_ring_mesh": 1, "ulysses_degree": 2}
            )()
        },
    )()
    fn2, _ = make(cp_kernel=cpk)
    assert fn2(Q, Q, Q, _parallel_config=cfg) == "cp" and seen["pc"] is cfg
    # uneven heads for the ulysses degree -> falls back
    odd = torch.zeros(1, 4, 3, 8)
    assert fn2(odd, odd, odd, _parallel_config=cfg) == "sdpa" and sdpa[-1] is cfg


def test_shape_dtype_guard(monkeypatch):
    monkeypatch.setattr(db, "_on_gpu", lambda t: True)  # CPU tensors stand in for device tensors
    assert (
        db._unsupported_shape(torch.zeros(1, 4, 2, 8), torch.zeros(1, 4, 2, 8), None, False) is not None
    )  # fp32
    bf = torch.zeros(1, 4, 2, 8, dtype=torch.bfloat16)
    assert db._unsupported_shape(bf, bf, bf, False) is None
    gqa = torch.zeros(1, 4, 1, 8, dtype=torch.bfloat16)
    assert "grouped" in db._unsupported_shape(bf, gqa, gqa, False)


def test_a_cpu_call_takes_torch_sdpa_and_the_kernel_is_not_called(monkeypatch, caplog):
    """A CPU-intended run on a machine where Primus-Turbo imports: tensors that are not on a GPU go to torch SDPA with the
    reason logged, not to a kernel that cannot read them."""
    import torch.nn.functional as F

    # the reason is logged once per process: this test must see its own
    monkeypatch.setattr(db, "_warned", set())
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 5, 3, 8, dtype=torch.bfloat16) for _ in range(3))
    fn, calls = make(unsupported=db._unsupported_shape)
    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        out = fn(q, k, v)
    ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(
        1, 2
    )
    torch.testing.assert_close(out, ref)
    assert not calls and any("the tensors are not on a GPU" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(db, "_on_gpu", lambda t: True)  # the same call on a device runs the kernel
    assert fn(q, k, v) == "kernel" and len(calls) == 1


def test_install_rebinds_and_uninstalls(monkeypatch):
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    name = AttentionBackendName.FLASH  # registered in the pinned diffusers; a KeyError here is a real break
    orig = reg._backends[name]
    monkeypatch.setattr(db, "_cp_kernel_if_available", lambda fp8, det: None)
    try:
        ok = db.install_override(
            kernel=lambda *a, **k: "k", override_name=db.OVERRIDE_FLASH, log_prefix="[t]", description="t", probe=lambda: None,
            configured_backend="flash",
        )  # fmt: skip
        assert ok and getattr(reg._backends[name], db.MARKER) == db.OVERRIDE_FLASH
        assert reg._backends[name]._primus_orig_fn is orig
        # a second, different override is refused as a whole
        assert not db.install_override(
            kernel=lambda *a, **k: "k", override_name=db.OVERRIDE_FP8, log_prefix="[t]", description="t", probe=lambda: None,
        )  # fmt: skip
        assert db.uninstall_turbo_attention() >= 1
        assert reg._backends[name] is orig
    finally:
        db.uninstall_turbo_attention()


def test_install_rejects_unknown_mode_and_missing_turbo():
    with pytest.raises(ValueError, match="unknown turbo attention mode"):
        db.install_turbo_attention("bogus")
    try:
        import primus_turbo.pytorch.ops  # noqa: F401

        pytest.skip("Primus-Turbo imports here")
    except (ImportError, RuntimeError):  # RuntimeError: Turbo initializes CUDA at import
        with pytest.raises((ImportError, RuntimeError)):
            db.install_turbo_attention("flash")  # probe fails before anything is rebound


def _ulysses_config(degree):
    """What diffusers' ``_parallel_config`` carries for Ulysses context parallelism of ``degree`` ranks."""

    class Mesh:
        def get_group(self):
            return self

    cp_config = types.SimpleNamespace(
        _ulysses_mesh=Mesh(),
        _ring_mesh=Mesh(),
        ulysses_degree=degree,
        ring_degree=1,
        ulysses_anything=False,
        ring_anything=False,
    )
    return types.SimpleNamespace(context_parallel_config=cp_config)


def test_fp8_guards(monkeypatch):
    monkeypatch.setattr(db, "_on_gpu", lambda t: True)  # CPU tensors stand in for device tensors
    bf = lambda s: torch.zeros(1, s, 2, 8, dtype=torch.bfloat16)  # noqa: E731
    assert db._unsupported_fp8(bf(128), bf(128), bf(128), False) is None
    assert db._unsupported_fp8(bf(100), bf(128), bf(128), False) is None  # unaligned queries are padded
    assert db._unsupported_fp8(bf(128), bf(100), bf(100), False) is None  # unaligned keys run the bf16 kernel
    assert "causal" in db._unsupported_fp8(bf(100), bf(128), bf(128), True)
    # a context-parallel call is judged by its local tensors here and by the gathered sequence in the kernel: an unaligned
    # local length is accepted (the Ulysses degree can make the gathered one aligned), the kernel picks the bf16 one
    cfg = _ulysses_config(2)
    assert db._unsupported_fp8(bf(100), bf(100), bf(100), False) is None
    assert db.cp_unsupported_reason(bf(100), False, cfg, key=bf(100)) is None
    half = lambda s: torch.zeros(1, s, 2, 8, dtype=torch.float16)  # noqa: E731
    assert db._unsupported_fp8(half(128), half(128), half(128), False) is not None  # fp8 backward needs bf16
    assert db._unsupported_shape(half(128), half(128), half(128), False) is None  # plain flash takes fp16


def test_fp8_attention_with_unaligned_keys_runs_the_bf16_kernel_not_torch_sdpa(fake_turbo, monkeypatch):
    """A Wan 2.1 self-attention at 480x832x81 has 21 * 30 * 52 = 32760 keys, not a multiple of 64: the FP8 kernel cannot
    take them. The call has to reach the bf16 Primus-Turbo kernel, not torch SDPA."""
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    ran = []
    bf16_kernel, fp8_kernel = fake_turbo.flash_attn_func, fake_turbo.flash_attn_fp8_func
    fake_turbo.flash_attn_func = lambda *a, **kw: ran.append("bf16") or bf16_kernel(*a, **kw)
    fake_turbo.flash_attn_fp8_func = lambda *a, **kw: ran.append("fp8") or fp8_kernel(*a, **kw)
    monkeypatch.setattr(db, "_native_sdpa", lambda *a, **kw: ran.append("sdpa") or "sdpa")
    monkeypatch.setattr(db, "_on_gpu", lambda t: True)  # CPU tensors stand in for device tensors
    monkeypatch.setattr(db, "_warned", set())
    assert db.install_turbo_attention("fp8", configured_backend="flash")
    try:
        call = reg._backends[AttentionBackendName.FLASH]
        bf = lambda s: torch.zeros(1, s, 2, 8, dtype=torch.bfloat16)  # noqa: E731
        call(query=bf(128), key=bf(128), value=bf(128))
        assert ran == ["fp8"]  # aligned keys: the FP8 kernel
        del ran[:]
        out = call(query=bf(100), key=bf(100), value=bf(100))
        assert ran == ["bf16"] and out.shape == (1, 100, 2, 8)  # unaligned keys: the bf16 kernel
    finally:
        db.uninstall_turbo_attention()


@pytest.mark.parametrize(
    "local,degree,kernel",
    [
        (64, 2, "fp8-usp"),  # gathered 128
        (96, 2, "fp8-usp"),  # gathered 192: aligned although the local length is not
        (32, 2, "fp8-usp"),  # gathered 64
        (100, 2, "bf16-usp"),  # gathered 200
        (100, 1, "bf16-usp"),  # gathered 100
        (21 * 30 * 52 // 2, 2, "bf16-usp"),  # Wan 2.1 at 480x832x81: 32760 tokens over two ranks
    ],
)
def test_fp8_context_parallel_call_runs_the_bf16_usp_kernel_for_an_unaligned_gathered_length(
    fake_turbo, monkeypatch, caplog, local, degree, kernel
):
    """Turbo's FP8 USP kernel block-scales the sequence the head exchange gathers (the local length times the Ulysses
    degree) and fails when it is not a multiple of 64. Such a call has to reach the bf16 USP kernel, not the FP8 one.
    """
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    ran = []
    fake_turbo.flash_attn_usp_func = lambda q, *a, **kw: ran.append("bf16-usp") or q
    fake_turbo.flash_attn_fp8_usp_func = lambda q, *a, **kw: ran.append("fp8-usp") or q
    monkeypatch.setattr(db, "_native_sdpa", lambda *a, **kw: ran.append("sdpa") or "sdpa")
    monkeypatch.setattr(db, "_on_gpu", lambda t: True)  # CPU tensors stand in for device tensors
    monkeypatch.setattr(db, "_warned", set())
    assert db.install_turbo_attention("fp8", configured_backend="flash")
    try:
        call = reg._backends[AttentionBackendName.FLASH]
        x = lambda: torch.zeros(1, local, 4, 8, dtype=torch.bfloat16)  # noqa: E731
        with caplog.at_level(logging.WARNING, logger=db.logger.name):
            call(query=x(), key=x(), value=x(), _parallel_config=_ulysses_config(degree))
            call(query=x(), key=x(), value=x(), _parallel_config=_ulysses_config(degree))
        assert ran == [kernel] * 2
        warned = [r.getMessage() for r in caplog.records if "gathered sequence length" in r.getMessage()]
        assert len(warned) == (
            1 if kernel == "bf16-usp" else 0
        )  # once per length, only when it is not the FP8 kernel
        if warned:
            assert f"{local * degree}" in warned[0] and f"Ulysses degree {degree}" in warned[0]
    finally:
        db.uninstall_turbo_attention()


def test_fp8_context_parallel_needs_the_bf16_usp_kernel_too(fake_turbo):
    """The FP8 mode runs the bf16 USP kernel for an unaligned gathered length, so a Turbo that has only the FP8 one
    has no CP kernel for it: CP calls fall back to torch SDPA as they do without either."""
    fake_turbo.flash_attn_fp8_usp_func = lambda q, *a, **kw: q
    assert db._cp_kernel_if_available(True, False) is None
    fake_turbo.flash_attn_usp_func = lambda q, *a, **kw: q
    assert db._cp_kernel_if_available(True, False) is not None
    del fake_turbo.flash_attn_fp8_usp_func
    assert db._cp_kernel_if_available(True, False) is None
    assert db._cp_kernel_if_available(False, False) is not None


@pytest.mark.parametrize("fp8", [False, True])
def test_the_usp_kernel_always_passes_both_groups_of_the_config(fake_turbo, fp8):
    """The call names the ring group of diffusers' config even when it has size 1 (pure Ulysses), next to the Ulysses
    group, so the result does not depend on how Turbo reads a missing ring group (the default group, or no ring).
    """
    seen = []
    fake_turbo.flash_attn_usp_func = lambda q, *a, **kw: seen.append(kw) or q
    fake_turbo.flash_attn_fp8_usp_func = lambda q, *a, **kw: seen.append(kw) or q
    config = _ulysses_config(2)
    cp_config = config.context_parallel_config
    x = torch.zeros(1, 64, 4, 8, dtype=torch.bfloat16)
    db._usp_kernel(fp8, False)(x, x, x, parallel_config=config)
    (kwargs,) = seen
    assert kwargs["ulysses_group"] is cp_config._ulysses_mesh.get_group()
    assert kwargs["ring_group"] is cp_config._ring_mesh.get_group()
    assert kwargs["ring_group"] is not kwargs["ulysses_group"]


def test_pad_to_block():
    t = torch.ones(1, 100, 2, 4)
    padded, real = db.pad_to_block(t)
    assert padded.shape[1] == 128 and real == 100 and padded[:, 100:].abs().sum() == 0
    same, real = db.pad_to_block(torch.ones(1, 128, 2, 4))
    assert same.shape[1] == 128 and real == 128


def test_override_names_do_not_collide_with_automodel():
    from primus.backends.automodel.attention import fp8 as am_fp8

    assert db.OVERRIDE_FP8 != am_fp8.OVERRIDE_NAME and db.MARKER == "_primus_attn_override"


def test_hook_raises_when_install_refused(clean_options, monkeypatch):
    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    clean_options.load({"primus_diffusion_attention": {"backend": "fp8"}})
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="could not be installed"):
        turbo.AttentionBuildHook().apply(object(), None)


def test_a_failed_attention_backend_switch_leaves_the_registry_as_it_was(
    clean_options, fake_turbo, monkeypatch
):
    """diffusers' ``set_attention_backend("flash")`` raises when flash-attn is missing, after the hook has rebound the
    FLASH entry. The failed build must not leave the entry rebound."""
    import diffusers.models.attention_dispatch as dispatch

    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    clean_options.load({"primus_diffusion_attention": {"backend": "flash"}})
    monkeypatch.setattr(
        dispatch, "_CAN_USE_FLASH_ATTN", False
    )  # the real diffusers check, as without the package
    registry, flash = dispatch._AttentionBackendRegistry, dispatch.AttentionBackendName.FLASH
    original = registry._backends[flash]
    turbo.reset_installed()
    try:
        with pytest.raises(RuntimeError, match="flash-attn"):
            turbo.AttentionBuildHook().apply(tm.tiny_wan(), None)
        assert registry._backends[flash] is original and not hasattr(original, db.MARKER)
        assert turbo._installed is None  # the failed build recorded nothing
    finally:
        db.uninstall_turbo_attention()
        turbo.reset_installed()


def test_a_failed_attention_backend_switch_puts_an_earlier_builds_install_back(
    clean_options, fake_turbo, monkeypatch
):
    """An earlier model build in the same process installed Turbo (``flash``); the next build asks for ``fp8``, which
    replaces that install, and ``set_attention_backend`` then raises. Restoring the stock entries would leave the
    registry with no Turbo while ``installed_backend()`` still says ``flash``: the earlier install comes back.
    """
    import diffusers.models.attention_dispatch as dispatch

    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    registry, flash = dispatch._AttentionBackendRegistry, dispatch.AttentionBackendName.FLASH
    original = registry._backends[flash]
    turbo.reset_installed()
    try:
        clean_options.load({"primus_diffusion_attention": {"backend": "flash"}})
        turbo.AttentionBuildHook().apply(
            object(), None
        )  # a model without set_attention_backend: nothing can fail
        assert (
            turbo._installed == "flash" and getattr(registry._backends[flash], db.MARKER) == db.OVERRIDE_FLASH
        )
        monkeypatch.setattr(
            dispatch, "_CAN_USE_FLASH_ATTN", False
        )  # the real diffusers check, as without the package
        clean_options.load({"primus_diffusion_attention": {"backend": "fp8"}})
        with pytest.raises(RuntimeError, match="flash-attn"):
            turbo.AttentionBuildHook().apply(tm.tiny_wan(), None)
        assert (
            getattr(registry._backends[flash], db.MARKER) == db.OVERRIDE_FLASH
        )  # the earlier install, not the stock one
        assert turbo._installed == "flash" and turbo.installed_backend() == "flash"
    finally:
        db.uninstall_turbo_attention()
        turbo.reset_installed()
    assert registry._backends[flash] is original


def _target_entries(dispatch):
    """The registry entries the hook rebinds (FLASH and AITER, where this diffusers registers them), by name."""
    registry = dispatch._AttentionBackendRegistry
    names = {n: getattr(dispatch.AttentionBackendName, n, None) for n, _ in db.TARGET_BACKENDS}
    return {n: registry._backends.get(name) for n, name in names.items() if name is not None}


def test_a_failed_attention_backend_switch_keeps_the_earlier_builds_settings(
    clean_options, fake_turbo, monkeypatch
):
    """The earlier build installed Turbo with ``deterministic: false``; the failing build asks for the other mode with
    ``deterministic: true``. Both entries come back as the very objects the earlier build left, not as a new install
    that takes the failing build's settings."""
    import diffusers.models.attention_dispatch as dispatch

    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    original = _target_entries(dispatch)
    turbo.reset_installed()
    try:
        clean_options.load({"primus_diffusion_attention": {"backend": "flash", "deterministic": False}})
        turbo.AttentionBuildHook().apply(
            object(), None
        )  # a model without set_attention_backend: nothing can fail
        earlier = _target_entries(dispatch)
        assert all(getattr(earlier[n], db.MARKER) == db.OVERRIDE_FLASH for n in earlier)
        monkeypatch.setattr(
            dispatch, "_CAN_USE_FLASH_ATTN", False
        )  # the real diffusers check, as without the package
        clean_options.load({"primus_diffusion_attention": {"backend": "fp8", "deterministic": True}})
        with pytest.raises(RuntimeError, match="flash-attn"):
            turbo.AttentionBuildHook().apply(tm.tiny_wan(), None)
        after = _target_entries(dispatch)
        assert all(after[n] is earlier[n] for n in earlier), (earlier, after)
        assert turbo._installed == "flash"
    finally:
        db.uninstall_turbo_attention()
        turbo.reset_installed()
    assert all(_target_entries(dispatch)[n] is original[n] for n in original)


def test_a_failed_attention_backend_switch_after_an_sdpa_build_keeps_the_registry_as_it_was(
    clean_options, fake_turbo, monkeypatch
):
    """A Turbo build, then an ``sdpa`` build (which leaves the Turbo entries in the registry and records ``sdpa``), then
    a build whose backend switch fails: the entries and the recorded backend are what the ``sdpa`` build left.
    """
    import diffusers.models.attention_dispatch as dispatch

    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    original = _target_entries(dispatch)
    turbo.reset_installed()
    try:
        clean_options.load({"primus_diffusion_attention": {"backend": "flash"}})
        turbo.AttentionBuildHook().apply(object(), None)
        clean_options.load({"primus_diffusion_attention": {"backend": "sdpa"}})
        turbo.AttentionBuildHook().apply(object(), None)
        before = _target_entries(dispatch)
        assert turbo._installed == "sdpa" and all(
            getattr(before[n], db.MARKER) == db.OVERRIDE_FLASH for n in before
        )
        monkeypatch.setattr(dispatch, "_CAN_USE_FLASH_ATTN", False)
        clean_options.load({"primus_diffusion_attention": {"backend": "fp8"}})
        with pytest.raises(RuntimeError, match="flash-attn"):
            turbo.AttentionBuildHook().apply(tm.tiny_wan(), None)
        after = _target_entries(dispatch)
        assert all(after[n] is before[n] for n in before), (before, after)
        assert turbo._installed == "sdpa"
    finally:
        db.uninstall_turbo_attention()
        turbo.reset_installed()
    assert all(_target_entries(dispatch)[n] is original[n] for n in original)


def test_hook_order_convention():
    LORA_ORDER = 250  # engine.engine.LORA_ORDER; the engine is not imported here
    assert turbo.ATTENTION_HOOK_ORDER < 200 < LORA_ORDER < cp.CP_HOOK_ORDER < 300


def test_turbo_processor_falls_back_to_sdpa_on_cpu():
    q, k, v = (torch.randn(2, 5, 3, 8) for _ in range(3))
    ref = base.SDPAProcessor()(q, k, v)
    for mode in db.MODES:
        torch.testing.assert_close(turbo.TurboProcessor(mode)(q, k, v), ref)
    with pytest.raises(ValueError):
        turbo.TurboProcessor("bogus")


def test_processors_registered():
    turbo.register_processors()
    assert {"flash", "fp8"} <= set(base.available_processors())
    assert isinstance(base.get_processor("flash"), turbo.TurboProcessor)


def test_attention_hook_defaults_to_flash_and_sdpa_is_explicit_off(clean_options, monkeypatch, fake_turbo):
    hook = turbo.AttentionBuildHook()
    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    assert turbo.DEFAULT_BACKEND == "flash"
    assert hook.capability_requests() == {"fp8": False}
    seen = {}
    monkeypatch.setattr(
        db, "install_turbo_attention", lambda mode, **kw: seen.update(mode=mode, **kw) or True
    )
    assert hook.applies(None, None)  # every build goes through apply, so the backend it leaves is recorded

    class M:
        def set_attention_backend(self, name):
            seen["set"] = name

    hook.apply(M(), None)  # key unset and Turbo usable: the default, Turbo flash, is installed
    assert seen == {"mode": "flash", "deterministic": False, "configured_backend": "flash", "set": "flash"}
    assert turbo.installed_backend() == "flash"
    seen.clear()
    turbo.reset_installed()
    clean_options.load({"primus_diffusion_attention": {"backend": "sdpa"}})
    hook.apply(M(), None)  # explicit sdpa: nothing installed, torch SDPA
    assert seen == {} and turbo.installed_backend() == "sdpa"
    clean_options.load({"primus_diffusion_attention": {"backend": "bogus"}})
    with pytest.raises(ValueError, match="must be one of"):
        hook.apply(M(), None)


def _turbo_missing(*a, **k):
    raise ModuleNotFoundError("No module named 'primus_turbo'")


def _turbo_no_gpu(*a, **k):
    raise RuntimeError("No CUDA GPUs are available")  # what importing primus_turbo raises on a CPU-only host


def _foreign_owner(monkeypatch, **_):
    """Another override (AutoModel's, say) owns diffusers' FLASH entry."""
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    def foreign(*a, **k):
        raise AssertionError("not called")

    setattr(foreign, db.MARKER, "automodel-turbo-fp8")
    monkeypatch.setitem(reg._backends, AttentionBackendName.FLASH, foreign)


def _flash_attn_missing(monkeypatch, **_):
    from diffusers.models import attention_dispatch as ad

    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", False)


def _turbo_import_fails(monkeypatch, **_):
    monkeypatch.setattr(db, "check_turbo_attention", _turbo_missing)


def _turbo_finds_no_gpu(monkeypatch, **_):
    monkeypatch.setattr(db, "check_turbo_attention", _turbo_no_gpu)


KEY_UNSET_FALLBACKS = [
    pytest.param(_turbo_import_fails, "primus_turbo", id="turbo-missing"),
    pytest.param(_turbo_finds_no_gpu, "No CUDA GPUs", id="turbo-no-gpu"),
    pytest.param(_foreign_owner, "automodel-turbo-fp8", id="another-override-owns-flash"),
    pytest.param(_flash_attn_missing, "flash_attn", id="flash-attn-missing"),
]


@pytest.mark.parametrize("make_blocker,reason", KEY_UNSET_FALLBACKS)
def test_key_unset_fallback_runs_sdpa_and_the_accessor_agrees_before_and_after_the_hook(
    make_blocker, reason, clean_options, monkeypatch, fake_turbo, caplog
):
    """Each condition that stops the default Turbo flash: setup readers (``configured_backend``, and
    ``installed_backend`` before the hook) say sdpa, the hook installs nothing and warns, and ``installed_backend``
    says sdpa afterwards, so no reader hears ``flash`` for a run that is on torch SDPA."""
    _declare(clean_options)
    make_blocker(monkeypatch)
    installs = []
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: installs.append(a) or True)
    assert turbo.configured_backend() == turbo.installed_backend() == "sdpa"
    assert turbo.AttentionBuildHook().capability_requests() == {"fp8": False}

    class M:
        def set_attention_backend(self, name):
            raise AssertionError("must not select a backend that was not installed")

    model = M()
    with caplog.at_level("WARNING"):
        assert turbo.AttentionBuildHook().apply(model, None) is model
    assert installs == []
    assert turbo._installed == "sdpa" and turbo.installed_backend() == "sdpa"
    assert "not set" in caplog.text and "torch SDPA" in caplog.text and reason in caplog.text


@pytest.mark.parametrize("make_blocker,reason", KEY_UNSET_FALLBACKS)
def test_explicit_flash_is_never_downgraded_by_those_conditions(
    make_blocker, reason, clean_options, monkeypatch, fake_turbo
):
    _declare(clean_options)
    clean_options.load({"primus_diffusion_attention": {"backend": "flash"}})
    make_blocker(monkeypatch)
    # the hook then fails loudly, or diffusers does at set_backend
    assert turbo.configured_backend() == "flash"
    if make_blocker in (_turbo_import_fails, _turbo_finds_no_gpu):
        with pytest.raises((ImportError, RuntimeError)):
            turbo.AttentionBuildHook().apply(object(), None)
    elif make_blocker is _foreign_owner:
        with pytest.raises(RuntimeError, match="could not be installed"):
            turbo.AttentionBuildHook().apply(object(), None)


def test_cp_plan_resolution():
    model = tm.tiny_wan()
    assert cp.resolve_plan(model)  # the stock _cp_plan through the hook

    class NoPlan(tm.TinyQwenImage):
        _cp_plan = None

        def cp_plan(self):
            return None

    with pytest.raises(cp.ContextParallelUnsupported, match="no context-parallel plan"):
        cp.resolve_plan(NoPlan(**tm.QWEN_CONFIG))


def test_model_without_stock_plan_supplies_its_own():
    class Mochi(tm.TinyQwenImage):
        _cp_plan = None

        def cp_plan(self):
            return {"blocks.0": {"hidden_states": object()}}

    assert "blocks.0" in cp.resolve_plan(Mochi(**tm.QWEN_CONFIG))


def test_cp_uses_the_main_mesh_only_and_has_no_private_cp_mesh():
    assert not hasattr(cp, "build_cp_mesh")
    assert (
        cp._parallel_root_mesh(2, 1) is None
    )  # no process group, no layout: diffusers builds its own (ring, ulysses)


@pytest.fixture
def no_parallel_mesh():
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    set_parallel_mesh(None)
    yield set_parallel_mesh
    set_parallel_mesh(None)


def test_parallel_root_mesh_returns_the_main_mesh_when_the_degrees_match(no_parallel_mesh):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )

    mesh = object()
    no_parallel_mesh(ParallelMesh(ParallelDims(2, 1, 4, cp_ring=2), mesh))
    assert cp._parallel_root_mesh(2, 2) is mesh  # ulysses 2, ring 2


@pytest.mark.parametrize("ulysses,ring", [(4, 1), (1, 4), (2, 1)])
def test_parallel_root_mesh_refuses_degrees_that_differ_from_the_layout(no_parallel_mesh, ulysses, ring):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )

    no_parallel_mesh(ParallelMesh(ParallelDims(1, 1, 4, cp_ring=2), object()))
    with pytest.raises(ValueError, match="differ from the parallel layout"):
        cp._parallel_root_mesh(ulysses, ring)


def test_parallel_root_mesh_refuses_a_world_that_differs_from_the_cp_group_without_the_main_mesh(
    no_parallel_mesh, monkeypatch
):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 8)
    with pytest.raises(ValueError, match="differs from the context-parallel size 2"):
        cp._parallel_root_mesh(2, 1)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 2)
    assert cp._parallel_root_mesh(2, 1) is None  # the world is the CP group: diffusers builds its own mesh


def test_ulysses_degree_must_divide_the_head_count():
    model = tm.tiny_wan()
    heads = model.config.num_attention_heads
    with pytest.raises(cp.ContextParallelUnsupported, match="must divide the number of attention heads"):
        cp.enable_context_parallel(model, heads + 1)  # refused before any process group or mesh is needed


@pytest.mark.parametrize(
    "degree,divides", [(2, True), (3, True), (6, True), (4, False), (5, False), (7, False)]
)
def test_ulysses_degree_against_a_six_head_model(monkeypatch, degree, divides):
    """6 heads: degrees 2, 3 and 6 divide; 4 and 5 (below the head count) and 7 (above it) do not."""
    model = tm.TinyWan(**{**tm.WAN_CONFIG, "num_attention_heads": 6, "num_layers": 1})

    def past_the_head_check(*args, **kwargs):
        raise RuntimeError("reached the mesh")

    monkeypatch.setattr(cp, "_parallel_root_mesh", past_the_head_check)
    if divides:
        with pytest.raises(RuntimeError, match="reached the mesh"):
            cp.enable_context_parallel(model, degree)
    else:
        with pytest.raises(cp.ContextParallelUnsupported, match="must divide the number of attention heads"):
            cp.enable_context_parallel(model, degree)


def test_enable_cp_degree_one_is_noop_and_capability_checked():
    model = tm.tiny_wan()
    assert cp.enable_context_parallel(model, 1) is model

    class NoCp(tm.TinyWan):
        capabilities = Capabilities()

    with pytest.raises(cp.ContextParallelUnsupported, match="does not declare"):
        cp.enable_context_parallel(NoCp(**tm.WAN_CONFIG), 2)


def test_cp_mean_without_dist_is_identity():
    v = torch.tensor(3.0)
    assert cp.cp_mean(v) is v


def test_cp_hook_applies_from_the_parallel_layout():
    """parallelism.sp_size / ring_degree is the one CP setting: the hook reads the layout, not attention options."""
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    hook = cp.ContextParallelBuildHook()
    assert not hook.applies(None, None) and cp.cp_degrees() == (1, 1)  # no layout
    set_parallel_mesh(ParallelMesh(ParallelDims(1, 1, 1), None))
    assert not hook.applies(None, None)
    set_parallel_mesh(ParallelMesh(ParallelDims(1, 1, 4, cp_ring=2), None))
    assert hook.applies(None, None) and cp.cp_degrees() == (2, 2)
    set_parallel_mesh(ParallelMesh(ParallelDims(1, 1, 2), None))
    assert cp.cp_degrees() == (2, 1)  # all Ulysses by default


def test_cp_degrees_are_not_attention_options(fresh_options):
    fresh_options.load({"primus_diffusion_attention": {"cp_ulysses_degree": 2}})
    with pytest.raises(ValueError, match=r"unknown primus_diffusion option.*cp_ulysses_degree"):
        fresh_options.validate()


def test_register_is_idempotent():
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()  # the snapshot below must hold the real hooks, or restoring it would drop them
    names = lambda: [h.name for h in extension_points.model_build_hooks]  # noqa: E731
    before = list(extension_points.model_build_hooks)
    try:
        import importlib

        from primus.backends.diffusion.diffusers.attention import register

        importlib.reload(register)
        importlib.reload(register)
        assert names().count("attention") == 1 and names().count("context_parallel") == 1
        orders = [h.order for h in extension_points.model_build_hooks]
        assert orders == sorted(orders)
    finally:
        extension_points.model_build_hooks[:] = before


def test_autocast_inputs_cast_fp32_qkv_to_the_autocast_dtype_on_gpu_only():
    import torch

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    q = torch.randn(1, 4, 2, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):  # CPU tensors are left alone
        assert db._autocast_inputs(q, q, q)[0] is q
    if torch.cuda.is_available():
        g = q.cuda()
        assert db._autocast_inputs(g, g, g)[0] is g  # no autocast active
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert all(t.dtype == torch.bfloat16 for t in db._autocast_inputs(g, g, g))
            b = g.bfloat16()
            assert db._autocast_inputs(b, b, b)[0] is b


# ---------------------------------------------------------------- the accessor: which backend runs
def _declare(opts):
    opts.declare("primus_diffusion_attention", "backend", "deterministic")


def _import_error(fp8=False):
    raise ImportError("no Primus-Turbo here")


def test_accessor_key_unset_follows_the_shipped_default(clean_options, monkeypatch, fake_turbo):
    _declare(clean_options)
    assert turbo.DEFAULT_BACKEND == "flash"
    assert turbo.configured_backend() == turbo.installed_backend() == "flash"  # Turbo usable: the default
    monkeypatch.setattr(db, "check_turbo_attention", _import_error)
    assert turbo.configured_backend() == turbo.installed_backend() == "sdpa"  # Turbo unusable: torch SDPA


def test_accessor_key_unset_turbo_unusable_gives_sdpa_and_fake_turbo_gives_the_default(
    clean_options, monkeypatch, request
):
    _declare(clean_options)
    for default in (
        "flash",
        "fp8",
    ):  # a default that needs Turbo: the answer depends on whether Turbo is usable
        monkeypatch.setattr(turbo, "DEFAULT_BACKEND", default)
        monkeypatch.setattr(
            db, "check_turbo_attention", lambda fp8=False: (_ for _ in ()).throw(ImportError("x"))
        )
        assert turbo.configured_backend() == turbo.installed_backend() == "sdpa"
        monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # fake Turbo imports
        assert turbo.configured_backend() == turbo.installed_backend() == default
    # no GPU: Turbo imports but initialising it raises RuntimeError
    monkeypatch.setattr(
        db, "check_turbo_attention", lambda fp8=False: (_ for _ in ()).throw(RuntimeError("no GPU"))
    )
    assert turbo.configured_backend() == "sdpa"


def test_accessor_explicit_value_stands_even_when_turbo_is_unusable(
    clean_options, monkeypatch, turbo_unusable
):
    _declare(clean_options)
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "flash")
    for value in ("sdpa", "flash", "fp8"):
        clean_options.load({"primus_diffusion_attention": {"backend": value}})
        assert turbo.configured_backend() == value  # an explicit flash then fails loudly in the hook
    clean_options.load({"primus_diffusion_attention": {"backend": "bogus"}})
    with pytest.raises(ValueError, match="must be one of"):  # the setup readers and the hook say so first
        turbo.configured_backend()


def test_accessor_empty_value_is_unset(clean_options, monkeypatch, turbo_unusable):
    _declare(clean_options)
    clean_options.load({"primus_diffusion_attention": {"backend": ""}})
    assert not clean_options.explicit("primus_diffusion_attention.backend")  # as string() reads it
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "flash")
    assert (
        turbo.configured_backend() == "sdpa"
    )  # unset: the default, which needs Turbo, which is unusable here


def test_accessor_injected_value_is_not_explicit(clean_options, monkeypatch, turbo_unusable):
    _declare(clean_options)
    clean_options.inject(
        "primus_diffusion_attention.backend", "flash"
    )  # a resolved default of the perf policy
    assert turbo.configured_backend() == "sdpa"
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)
    assert turbo.configured_backend() == "flash"


def test_hook_and_accessor_agree_with_the_key_unset(clean_options, monkeypatch, fake_turbo):
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    _declare(clean_options)
    hook = turbo.AttentionBuildHook()
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "flash")
    # Turbo usable: the hook installs, and the accessor says flash before and after
    assert turbo.installed_backend() == "flash"
    assert hook.capability_requests() == {"fp8": False}
    hook.apply(object(), None)
    assert turbo.installed_backend() == "flash"
    assert getattr(reg._backends[AttentionBackendName.FLASH], db.MARKER) == db.OVERRIDE_FLASH
    db.uninstall_turbo_attention()
    turbo.reset_installed()
    # Turbo unusable: the hook installs nothing and the accessor says sdpa before and after
    monkeypatch.setattr(
        db, "check_turbo_attention", lambda fp8=False: (_ for _ in ()).throw(ImportError("x"))
    )
    assert turbo.installed_backend() == "sdpa"
    assert hook.capability_requests() == {"fp8": False}
    hook.apply(object(), None)  # nothing to install: the registry keeps diffusers' own FLASH function
    assert turbo.installed_backend() == "sdpa"
    assert not hasattr(reg._backends[AttentionBackendName.FLASH], db.MARKER)


def test_installed_backend_is_what_the_hook_installed(clean_options, monkeypatch):
    _declare(clean_options)
    seen = []
    monkeypatch.setattr(db, "install_turbo_attention", lambda mode, **kw: seen.append(mode) or True)
    for value in ("flash", "fp8"):
        turbo.reset_installed()
        clean_options.load({"primus_diffusion_attention": {"backend": value}})
        turbo.AttentionBuildHook().apply(object(), None)
        assert turbo.installed_backend() == value
    assert seen == ["flash", "fp8"]
    # an explicit request the hook cannot install raises, and nothing is recorded as installed
    turbo.reset_installed()
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="could not be installed"):
        turbo.AttentionBuildHook().apply(object(), None)
    assert turbo._installed is None


def test_a_later_sdpa_build_is_recorded_as_sdpa(clean_options, monkeypatch, fake_turbo):
    """Through ``ExtensionPoints.build_model``, as the engine builds: a second build on sdpa replaces the first's
    answer, so a reader after it never hears ``flash`` from the earlier build."""
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints

    _declare(clean_options)
    points = ExtensionPoints()
    points.add_model_build_hook(turbo.AttentionBuildHook())
    for value in ("flash", "sdpa"):
        clean_options.load({"primus_diffusion_attention": {"backend": value}})
        points.build_model(object(), None)
        assert turbo.installed_backend() == value


# ---------------------------------------------------------------- processor, mode switching, static reasons
def test_processor_applies_autocast_inputs_first_and_logs_its_fallback_reason_once(monkeypatch, caplog):
    seen = []

    def cast(q, k, v):
        seen.append(q.dtype)
        return q.bfloat16(), k.bfloat16(), v.bfloat16()

    monkeypatch.setattr(db, "_autocast_inputs", cast)
    monkeypatch.setattr(db, "_warned", set())
    proc = turbo.TurboProcessor("flash")
    q, k, v = (torch.randn(1, 5, 2, 8) for _ in range(3))
    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        out = proc(q, k, v)
        proc(q, k, v)
        proc(q, k, v, attn_mask=torch.ones(1, 1, 5, 5, dtype=torch.bool))
    assert seen == [torch.float32] * 3 and out.dtype == torch.bfloat16  # cast first, then the SDPA fallback
    msgs = [r.getMessage() for r in caplog.records if "falling back to torch SDPA" in r.getMessage()]
    assert len(msgs) == 2 and "not on a GPU" in msgs[0] and "attn_mask" in msgs[1]


def test_installing_the_other_turbo_mode_replaces_the_first(fake_turbo):
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    name = AttentionBackendName.FLASH
    orig = reg._backends[name]
    assert (
        db.install_turbo_attention("flash") and getattr(reg._backends[name], db.MARKER) == db.OVERRIDE_FLASH
    )
    assert db.install_turbo_attention("fp8") and getattr(reg._backends[name], db.MARKER) == db.OVERRIDE_FP8
    assert reg._backends[name]._primus_orig_fn is orig  # the original, not the first override's wrapper
    assert (
        db.install_turbo_attention("flash") and getattr(reg._backends[name], db.MARKER) == db.OVERRIDE_FLASH
    )
    assert db.uninstall_turbo_attention() >= 1 and reg._backends[name] is orig


def test_static_fallback_reasons_are_read_at_build_time():
    import torch.nn as nn

    class Model(nn.Module):
        def __init__(self, dtype, gqa=False):
            super().__init__()
            self.attn = nn.Linear(2, 2).to(dtype)
            self.attn.inner_dim = 16
            self.attn.inner_kv_dim = 8 if gqa else 16

    assert db.static_fallback_reasons(Model(torch.bfloat16)) == []
    assert db.static_fallback_reasons(Model(torch.float16)) == []
    assert any("grouped-query" in r for r in db.static_fallback_reasons(Model(torch.bfloat16, gqa=True)))
    fp32 = db.static_fallback_reasons(Model(torch.float32))
    assert len(fp32) == 1 and "float32" in fp32[0] and "autocast" in fp32[0]
    assert any("float16" in r for r in db.static_fallback_reasons(Model(torch.float16), fp8=True))
    assert db.static_fallback_reasons(object()) == []  # not a torch module: nothing to read


def test_hook_logs_the_static_reasons_once_at_build_time(clean_options, monkeypatch, caplog):
    import torch.nn as nn

    _declare(clean_options)
    clean_options.load({"primus_diffusion_attention": {"backend": "flash"}})
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: True)
    model = nn.Linear(2, 2)  # float32
    with caplog.at_level(logging.INFO, logger=turbo.logger.name):
        turbo.AttentionBuildHook().apply(model, None)
    assert [r for r in caplog.records if "float32" in r.getMessage() and "autocast" in r.getMessage()]


def test_the_notice_callback_says_once_that_turbo_is_installed_and_nothing_announced_itself(
    monkeypatch, caplog
):
    monkeypatch.setattr(db, "_announced", set())
    monkeypatch.setattr(turbo, "_installed", "flash")
    callback = turbo.CompiledAttentionNoticeCallback()
    with caplog.at_level(logging.INFO, logger=turbo.logger.name):
        callback.on_step_end(None, 1, {})
        callback.on_step_end(None, 2, {})
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1
    assert "backend 'flash' is installed" in messages[0] and "compiled blocks" in messages[0]


@pytest.mark.parametrize(
    "installed, announced",
    [
        ("flash", {"hf-turbo-flash:FLASH:plain"}),
        ("fp8", {"hf-turbo-fp8:FLASH:plain"}),
        ("sdpa", set()),
        (None, set()),
    ],
)
def test_the_notice_callback_is_silent_when_a_call_announced_itself_or_turbo_is_not_installed(
    monkeypatch, caplog, installed, announced
):
    monkeypatch.setattr(db, "_announced", set(announced))
    monkeypatch.setattr(turbo, "_installed", installed)
    with caplog.at_level(logging.INFO, logger=turbo.logger.name):
        turbo.CompiledAttentionNoticeCallback().on_step_end(None, 1, {})
    assert not caplog.records


def test_the_notice_callback_is_registered_once():
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()
    assert (
        sum(isinstance(c, turbo.CompiledAttentionNoticeCallback) for c in extension_points.step_callbacks)
        == 1
    )
