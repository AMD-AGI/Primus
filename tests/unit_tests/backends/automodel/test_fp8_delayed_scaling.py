###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
CPU tests for the traceable FP8 linear's settings and delayed-scaling schedule
(``quantization/_fp8_delayed_scaling.py``, ``fp8_linear.resolve_impl`` / ``resolve_dgrad_layout`` /
``resolve_delayed_gradient_scale`` / ``replace_linears``), with stand-ins for the Primus-Turbo modules.

WHAT THESE ARE DEFENDING:
  - a dependent setting without what it needs raises instead of being ignored;
  - ``fp8_linear_impl: traceable`` builds TraceableFloat8Linear and installs the step counter;
  - the scale buffers stay fp32 through a model-wide dtype cast;
  - the schedule refreshes the warm-up forwards and then every n-th forward, once per training forward of the
    transformer, and never in eval mode;
  - shared-input discovery aliases the input scale of linears that read one tensor, and leaves out a linear
    called twice in one forward;
  - the scale log writes one line before each refresh, and a failed write stops the log, not the run.
"""

import enum
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.automodel.quantization import (  # noqa: E402
    _fp8_delayed_scaling,
    _fp8_linear_traceable,
    fp8_linear,
)


class TestSettings:
    def test_defaults_without_the_traceable_linear(self):
        settings = _fp8_delayed_scaling.read_settings(traceable=False)
        assert settings == _fp8_delayed_scaling.Settings(False, 2, 16, False, False, "hipblaslt")
        assert _fp8_delayed_scaling.resolve(traceable=False) is None

    @pytest.mark.parametrize(
        "key,value",
        [
            ("fp8_linear_delayed_scaling", True),
            ("fp8_linear_inductor_cast", True),
            ("fp8_linear_shared_input_scales", True),
            ("fp8_linear_gemm_backend", "flydsl"),
        ],
    )
    def test_each_setting_needs_the_traceable_linear(self, set_option, key, value):
        set_option(f"primus_turbo.{key}", value)
        with pytest.raises(ValueError, match="fp8_linear_impl: traceable"):
            _fp8_delayed_scaling.read_settings(traceable=False)

    @pytest.mark.parametrize(
        "key,value",
        [
            ("fp8_linear_inductor_cast", True),
            ("fp8_linear_shared_input_scales", True),
            ("fp8_linear_scale_log", "/tmp/scales"),
        ],
    )
    def test_cast_sharing_and_the_scale_log_need_delayed_scaling(self, set_option, key, value):
        set_option(f"primus_turbo.{key}", value)
        with pytest.raises(ValueError, match="fp8_linear_delayed_scaling"):
            _fp8_delayed_scaling.read_settings(traceable=True)

    def test_a_schedule_that_never_measures_is_rejected(self, set_option):
        set_option("primus_turbo.fp8_linear_delayed_scaling", True)
        set_option("primus_turbo.fp8_linear_amax_warmup_steps", 0)
        set_option("primus_turbo.fp8_linear_amax_refresh_interval", 0)
        with pytest.raises(ValueError, match="never be measured"):
            _fp8_delayed_scaling.read_settings(traceable=True)

    def test_negative_schedule_values_are_rejected(self, set_option):
        set_option("primus_turbo.fp8_linear_amax_refresh_interval", -1)
        with pytest.raises(ValueError, match="non-negative"):
            _fp8_delayed_scaling.read_settings(traceable=True)

    def test_an_unknown_gemm_backend_is_rejected(self, set_option):
        set_option("primus_turbo.fp8_linear_gemm_backend", "cublas")
        with pytest.raises(ValueError, match="fp8_linear_gemm_backend"):
            _fp8_delayed_scaling.read_settings(traceable=True)

    def test_the_full_set_is_accepted_with_the_traceable_linear(self, set_option):
        for key in ("delayed_scaling", "inductor_cast", "shared_input_scales"):
            set_option(f"primus_turbo.fp8_linear_{key}", True)
        settings = _fp8_delayed_scaling.read_settings(traceable=True)
        assert settings.delayed_scaling and settings.inductor_cast and settings.shared_input_scales


class TestImplOptions:
    TENSORWISE = SimpleNamespace(granularity=SimpleNamespace(name="TENSORWISE"))
    ROWWISE = SimpleNamespace(granularity=SimpleNamespace(name="ROWWISE"))

    def test_defaults(self):
        assert fp8_linear.resolve_impl(self.TENSORWISE) == "turbo"
        assert fp8_linear.resolve_dgrad_layout(traceable=False) == "nn"
        assert fp8_linear.resolve_delayed_gradient_scale(traceable=False, delayed_scaling=False) is False

    def test_traceable_needs_tensorwise_or_mx_blockwise(self, set_option):
        set_option("primus_turbo.fp8_linear_impl", "traceable")
        assert fp8_linear.resolve_impl(self.TENSORWISE) == "traceable"
        mx_blockwise = SimpleNamespace(granularity=SimpleNamespace(name="MX_BLOCKWISE"))
        assert fp8_linear.resolve_impl(mx_blockwise) == "traceable"
        with pytest.raises(ValueError, match="tensorwise"):
            fp8_linear.resolve_impl(self.ROWWISE)

    def test_unknown_values_are_rejected(self, set_option):
        set_option("primus_turbo.fp8_linear_impl", "te")
        with pytest.raises(ValueError, match="fp8_linear_impl"):
            fp8_linear.resolve_impl(self.TENSORWISE)
        set_option("primus_turbo.fp8_linear_dgrad_layout", "tn")
        with pytest.raises(ValueError, match="fp8_linear_dgrad_layout"):
            fp8_linear.resolve_dgrad_layout(traceable=True)

    def test_nt_dgrad_needs_the_traceable_linear(self, set_option):
        """Float8Linear picks its own layouts, so ``nt`` with ``fp8_linear_impl: turbo`` would be ignored."""
        set_option("primus_turbo.fp8_linear_dgrad_layout", "nt")
        assert fp8_linear.resolve_dgrad_layout(traceable=True) == "nt"
        with pytest.raises(ValueError, match="fp8_linear_impl: traceable"):
            fp8_linear.resolve_dgrad_layout(traceable=False)

    @pytest.mark.parametrize("traceable,delayed", [(False, False), (True, False)])
    def test_a_delayed_gradient_scale_needs_delayed_scaling(self, set_option, traceable, delayed):
        set_option("primus_turbo.fp8_linear_delayed_gradient_scale", True)
        with pytest.raises(ValueError, match="fp8_linear_delayed_gradient_scale: true"):
            fp8_linear.resolve_delayed_gradient_scale(traceable, delayed)
        assert fp8_linear.resolve_delayed_gradient_scale(traceable=True, delayed_scaling=True) is True

    def test_unused_settings_are_reported(self, set_option, caplog):
        set_option("primus_turbo.fp8_linear_impl", "traceable")
        set_option("primus_turbo.fp8_linear_delayed_scaling", True)
        with caplog.at_level("WARNING"):
            fp8_linear.warn_if_traceable_settings_unused()
        message = " ".join(r.getMessage() for r in caplog.records)
        assert "fp8_linear_impl" in message and "fp8_linear_delayed_scaling" in message

    def test_the_dgrad_layout_and_the_gradient_scale_are_reported_too(self, set_option, caplog):
        set_option("primus_turbo.fp8_linear_dgrad_layout", "nt")
        set_option("primus_turbo.fp8_linear_delayed_gradient_scale", True)
        with caplog.at_level("WARNING"):
            fp8_linear.warn_if_traceable_settings_unused()
        message = " ".join(r.getMessage() for r in caplog.records)
        assert "fp8_linear_dgrad_layout" in message and "fp8_linear_delayed_gradient_scale" in message

    def test_defaults_are_not_reported(self, caplog):
        with caplog.at_level("WARNING"):
            fp8_linear.warn_if_traceable_settings_unused()
        assert not caplog.records


@pytest.fixture
def schedule(monkeypatch):
    state = {"step": 0, "refresh": True}
    monkeypatch.setattr(_fp8_delayed_scaling, "DELAYED_SCALE_STATE", state)
    monkeypatch.setattr(_fp8_delayed_scaling, "_SCHEDULE", {"warmup": 2, "interval": 4})
    return state


class TestSchedule:
    def test_warmup_then_every_interval(self, schedule):
        refreshes = []
        for _ in range(10):
            _fp8_delayed_scaling.advance_step()
            refreshes.append(schedule["refresh"])
        assert refreshes == [True, True, False, False, True, False, False, False, True, False]

    def test_interval_zero_refreshes_only_the_warmup(self, schedule):
        _fp8_delayed_scaling._SCHEDULE.update(warmup=1, interval=0)
        refreshes = []
        for _ in range(5):
            _fp8_delayed_scaling.advance_step()
            refreshes.append(schedule["refresh"])
        assert refreshes == [True, False, False, False, False]

    def test_the_counter_advances_on_training_forwards_only(self, schedule):
        module = torch.nn.Linear(4, 4)
        _fp8_delayed_scaling.install_step_counter(module)
        _fp8_delayed_scaling.install_step_counter(module)  # idempotent
        x = torch.randn(2, 4)
        module.train()
        module(x)
        module(x)
        module.eval()
        module(x)
        assert schedule["step"] == 2


class _ThreeScaleLinear(torch.nn.Linear):
    """A linear with the three stored scales the scale log reads."""

    def __init__(self, scale):
        super().__init__(4, 4)
        for key in ("x", "w", "g"):
            self.register_buffer(f"_fp8_scale_{key}", torch.tensor(scale), persistent=False)


class TestScaleLog:
    """``primus_turbo.fp8_linear_scale_log``: one line per refresh with the scales the previous refresh stored, and a
    failed write stops the log, not the run."""

    def _model(self):
        model = torch.nn.Sequential(_ThreeScaleLinear(0.5), _ThreeScaleLinear(0.25))
        _fp8_delayed_scaling.install_step_counter(model)
        return model.train()

    def test_one_line_before_each_refresh_after_the_first(self, schedule, monkeypatch, tmp_path, set_option):
        import json

        set_option("primus_turbo.fp8_linear_scale_log", str(tmp_path))
        monkeypatch.setenv("RANK", "3")
        monkeypatch.setitem(_fp8_delayed_scaling._SCALE_LOG, "file", None)
        model = self._model()
        for _ in range(9):
            model(torch.randn(2, 4))
        lines = [json.loads(line) for line in (tmp_path / "scales_rank3.jsonl").read_text().splitlines()]
        assert lines[0] == {"names": ["0", "1"]}
        # warmup 2, interval 4: refreshes at forwards 0, 1, 4, 8; nothing is stored before forward 0
        assert [line["forward"] for line in lines[1:]] == [1, 4, 8]
        assert lines[1]["x"] == [0.5, 0.25] and lines[1]["g"] == [0.5, 0.25]

    def test_nothing_is_written_without_the_setting(self, schedule, monkeypatch, tmp_path, set_option):
        set_option("primus_turbo.fp8_linear_scale_log", None)
        monkeypatch.setitem(_fp8_delayed_scaling._SCALE_LOG, "file", None)
        model = self._model()
        for _ in range(5):
            model(torch.randn(2, 4))
        assert _fp8_delayed_scaling._SCALE_LOG["file"] is None

    def test_a_failed_write_stops_the_log_not_the_run(
        self, schedule, monkeypatch, tmp_path, caplog, set_option
    ):
        not_a_directory = tmp_path / "file"
        not_a_directory.write_text("")
        set_option("primus_turbo.fp8_linear_scale_log", str(not_a_directory))
        monkeypatch.setitem(_fp8_delayed_scaling._SCALE_LOG, "file", None)
        model = self._model()
        for _ in range(9):
            model(torch.randn(2, 4))
        assert _fp8_delayed_scaling._SCALE_LOG["file"] is False
        assert schedule["step"] == 9
        assert "fp8_linear_scale_log stopped" in caplog.text


class TestScaleLogAcrossJobs:
    """A later swap in the same process starts its own scale log instead of appending to the earlier job's file."""

    @pytest.mark.parametrize("earlier", ["open", "stopped"])
    def test_resolve_starts_a_new_log(self, set_option, monkeypatch, tmp_path, earlier):
        set_option("primus_turbo.fp8_linear_delayed_scaling", True)
        set_option("primus_turbo.fp8_linear_scale_log", str(tmp_path / "second"))
        state = str(tmp_path / "first" / "scales_rank0.jsonl") if earlier == "open" else False
        monkeypatch.setitem(_fp8_delayed_scaling._SCALE_LOG, "file", state)
        _fp8_delayed_scaling.resolve(traceable=True)
        assert _fp8_delayed_scaling._SCALE_LOG["file"] is None


class _ScaledLinear(torch.nn.Linear):
    """A linear with the scale buffer the discovery looks for."""

    def __init__(self):
        super().__init__(4, 4)
        self.register_buffer("_fp8_scale_x", torch.ones(()), persistent=False)
        self._fp8_scale_x_owner = True


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.out, self.twice = (_ScaledLinear() for _ in range(5))

    def forward(self, x):
        h = self.q(x) + self.k(x) + self.v(x)
        h = self.out(h)
        return self.twice(self.twice(h))


class _OwnerCalledTwice(torch.nn.Module):
    """``a(x), b(x), c(x), d(y), a(y)``: ``a`` owns ``x``'s group, then is called again on ``y``."""

    def __init__(self):
        super().__init__()
        self.a, self.b, self.c, self.d = (_ScaledLinear() for _ in range(4))

    def forward(self, x):
        h = self.a(x) + self.b(x) + self.c(x)
        y = h * 2
        return self.d(y) + self.a(y)


class TestSharedInputDiscovery:
    def test_linears_reading_one_tensor_share_the_first_ones_scale(self):
        block = _Block()
        with _fp8_delayed_scaling.discover_shared_inputs(block):
            block(torch.randn(2, 4))
        assert block.k._fp8_scale_x is block.q._fp8_scale_x
        assert block.v._fp8_scale_x is block.q._fp8_scale_x
        assert (
            block.q._fp8_scale_x_owner and not block.k._fp8_scale_x_owner and not block.v._fp8_scale_x_owner
        )

    def test_a_linear_called_twice_and_a_lone_linear_keep_their_own_scales(self):
        block = _Block()
        with _fp8_delayed_scaling.discover_shared_inputs(block):
            block(torch.randn(2, 4))
        assert block.out._fp8_scale_x_owner and block.twice._fp8_scale_x_owner
        assert block.out._fp8_scale_x is not block.q._fp8_scale_x

    def test_a_twice_called_owner_shares_with_nobody(self):
        block = _OwnerCalledTwice()
        with _fp8_delayed_scaling.discover_shared_inputs(block):
            block(torch.randn(2, 4))
        scales = [m._fp8_scale_x for m in (block.a, block.b, block.c, block.d)]
        assert len({id(s) for s in scales}) == 4, "no linear may reuse the scale of a linear called twice"
        assert all(m._fp8_scale_x_owner for m in (block.a, block.b, block.c, block.d))

    def test_the_hooks_are_removed(self):
        block = _Block()
        with _fp8_delayed_scaling.discover_shared_inputs(block):
            pass
        assert all(not m._forward_pre_hooks for m in block.modules())


# --------------------------------------------------------------------------- #
# The swap and the linear's CPU-side behaviour, with Primus-Turbo stand-ins    #
# --------------------------------------------------------------------------- #
class _Format(enum.Enum):
    E4M3 = 1
    E5M2 = 2
    HYBRID = 3


class _Granularity(enum.Enum):
    TENSORWISE = 1
    ROWWISE = 2
    BLOCKWISE = 3
    MX_BLOCKWISE = 4


class _BackendType(enum.Enum):
    CK = 1
    HIPBLASLT = 2
    TRITON = 4
    FLYDSL = 7


class _Float8Linear(torch.nn.Linear):
    """Stand-in for Turbo's Float8Linear; only its type is used here."""


@pytest.fixture
def fake_turbo(monkeypatch):
    """The Primus-Turbo and AutoModel symbols the swap and TraceableFloat8Linear import, in sys.modules.

    Nothing here runs an FP8 kernel; the forward is covered by the GPU tests.
    """
    low_precision = types.ModuleType("primus_turbo.pytorch.core.low_precision")
    low_precision.Format = _Format
    low_precision.ScalingGranularity = _Granularity
    low_precision.ScaleDtype = enum.Enum("ScaleDtype", "E8M0")
    low_precision.MXFP8_BLOCK_SIZE = 32
    low_precision.float8_e4m3 = torch.float8_e4m3fn
    low_precision.float8_e5m2 = torch.float8_e5m2
    low_precision.Float8QuantConfig = lambda **kw: SimpleNamespace(**kw)

    backend = types.ModuleType("primus_turbo.pytorch.core.backend")
    backend.BackendType = _BackendType
    backend.PrecisionType = enum.Enum("PrecisionType", "FP4 FP8 BF16_FP16_FP32")
    backend.GlobalBackendManager = SimpleNamespace(
        auto_tune_enabled=lambda: False, get_gemm_backend=lambda precision: None
    )

    modules = types.ModuleType("primus_turbo.pytorch.modules")
    modules.Float8Linear = _Float8Linear

    predicate = types.ModuleType("nemo_automodel._diffusers.auto_diffusion_pipeline")
    predicate._is_fp8_training_safe_linear = lambda name, linear: True

    fakes = {
        "primus_turbo": types.ModuleType("primus_turbo"),
        "primus_turbo.pytorch": types.ModuleType("primus_turbo.pytorch"),
        "primus_turbo.pytorch.core": types.ModuleType("primus_turbo.pytorch.core"),
        "primus_turbo.pytorch.core.low_precision": low_precision,
        "primus_turbo.pytorch.core.backend": backend,
        "primus_turbo.pytorch.ops": types.ModuleType("primus_turbo.pytorch.ops"),
        "primus_turbo.pytorch.modules": modules,
        "nemo_automodel": types.ModuleType("nemo_automodel"),
        "nemo_automodel._diffusers": types.ModuleType("nemo_automodel._diffusers"),
        predicate.__name__: predicate,
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    # resolve() binds the schedule process-wide; keep it from leaking into other tests.
    monkeypatch.setattr(_fp8_delayed_scaling, "DELAYED_SCALE_STATE", {"step": 0, "refresh": True})
    monkeypatch.setattr(_fp8_delayed_scaling, "_SCHEDULE", {"warmup": 2, "interval": 16})
    return SimpleNamespace(backend=backend)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 32)
        self.out = torch.nn.Linear(32, 16, bias=False)

    def forward(self, x):
        return self.out(self.proj(x))


class TestTraceableSwap:
    def _traceable(self, set_option, **extra):
        set_option("primus_turbo.fp8_linear_impl", "traceable")
        for key, value in extra.items():
            set_option(f"primus_turbo.fp8_linear_{key}", value)

    def test_the_factory_builds_the_traceable_linear_and_installs_the_step_counter(
        self, fake_turbo, set_option
    ):
        self._traceable(set_option, format="hybrid", dgrad_layout="nt", delayed_scaling=True)
        model = _Model()
        weight = model.proj.weight.detach().clone()
        assert fp8_linear.replace_linears(model, "m") == 2
        Traceable = _fp8_linear_traceable.TraceableFloat8Linear
        assert isinstance(model.proj, Traceable) and isinstance(model.out, Traceable)
        assert torch.equal(model.proj.weight, weight)
        assert model.out.bias is None
        assert model.proj.dgrad_nt and model.proj.delayed_scaling
        assert not model.proj.delayed_gradient_scale  # the default
        assert model.proj._backend == _BackendType.HIPBLASLT.value
        assert (model.proj._fwd_dtype, model.proj._bwd_dtype) == (torch.float8_e4m3fn, torch.float8_e5m2)
        assert getattr(model, "_primus_fp8_step_counter", False)

    def test_already_converted_modules_are_skipped(self, fake_turbo, set_option):
        self._traceable(set_option)
        model = _Model()
        model.out = _fp8_linear_traceable.TraceableFloat8Linear(32, 16, fp8_format=_Format.E4M3)
        kept = model.out
        assert fp8_linear.replace_linears(model, "m") == 1
        assert model.out is kept
        assert fp8_linear.replace_linears(model, "m") == 0

    def test_no_step_counter_without_delayed_scaling(self, fake_turbo, set_option):
        self._traceable(set_option)
        model = _Model()
        assert fp8_linear.replace_linears(model, "m") == 2
        assert not getattr(model, "_primus_fp8_step_counter", False)
        assert not hasattr(model.proj, "_fp8_scale_x")

    def test_the_gemm_backend_setting_reaches_the_linear(self, fake_turbo, set_option):
        self._traceable(set_option, gemm_backend="flydsl")
        model = _Model()
        fp8_linear.replace_linears(model, "m")
        assert model.proj._backend == _BackendType.FLYDSL.value

    def test_nt_dgrad_with_float8linear_raises(self, fake_turbo, set_option):
        set_option("primus_turbo.fp8_linear_dgrad_layout", "nt")
        with pytest.raises(ValueError, match="fp8_linear_dgrad_layout"):
            fp8_linear.replace_linears(_Model(), "m")


class TestTraceableLinear:
    @pytest.mark.parametrize(
        "fmt,expected",
        [
            (_Format.E4M3, (torch.float8_e4m3fn, torch.float8_e4m3fn)),
            (_Format.E5M2, (torch.float8_e5m2, torch.float8_e5m2)),
            (_Format.HYBRID, (torch.float8_e4m3fn, torch.float8_e5m2)),
        ],
    )
    def test_fp8_dtypes(self, fake_turbo, fmt, expected):
        assert _fp8_linear_traceable.fp8_dtypes(fmt) == expected

    def test_fp8_dtypes_rejects_an_unknown_format(self, fake_turbo):
        with pytest.raises(ValueError, match="unsupported FP8 format"):
            _fp8_linear_traceable.fp8_dtypes("E3M4")

    def test_the_scale_buffers_stay_fp32_through_a_model_cast(self, fake_turbo):
        linear = _fp8_linear_traceable.TraceableFloat8Linear(
            8, 8, fp8_format=_Format.HYBRID, delayed_scaling=True
        )
        with torch.no_grad():
            linear._fp8_scale_x.fill_(3.0)
        for cast in (lambda m: m.to(torch.bfloat16), lambda m: m.half(), lambda m: m.double()):
            cast(linear)
            assert linear.weight.dtype != torch.float32
            for name in _fp8_linear_traceable.SCALE_BUFFERS:
                assert getattr(linear, name).dtype == torch.float32
        assert linear._fp8_scale_x.item() == 3.0


class TestBackendOverrideWarning:
    def test_auto_tune_for_fp8_alone_is_reported(self, fake_turbo, caplog):
        """``PRIMUS_TURBO_GEMM_BACKEND=FP8:autotune`` comes back as a choice with auto_tune set."""
        fake_turbo.backend.GlobalBackendManager.get_gemm_backend = lambda precision: SimpleNamespace(
            backend=None, auto_tune=True
        )
        with caplog.at_level("WARNING"):
            _fp8_delayed_scaling._warn_if_backend_overridden("flydsl")
        messages = [r.getMessage() for r in caplog.records]
        assert len(messages) == 1 and "auto-tune" in messages[0]

    def test_a_pinned_backend_is_reported(self, fake_turbo, caplog):
        fake_turbo.backend.GlobalBackendManager.get_gemm_backend = lambda precision: SimpleNamespace(
            backend=_BackendType.CK, auto_tune=False
        )
        with caplog.at_level("WARNING"):
            _fp8_delayed_scaling._warn_if_backend_overridden("flydsl")
        messages = [r.getMessage() for r in caplog.records]
        assert len(messages) == 1 and "pins the FP8 GEMMs to CK" in messages[0]

    def test_nothing_is_reported_without_an_override(self, fake_turbo, caplog):
        with caplog.at_level("WARNING"):
            _fp8_delayed_scaling._warn_if_backend_overridden("flydsl")
        assert not caplog.records
