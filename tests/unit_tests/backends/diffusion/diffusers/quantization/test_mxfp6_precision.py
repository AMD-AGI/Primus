###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_precision.linear: mxfp6`` with ``mxfp6_backward`` / ``mxfp6_backend``: option rules, the
``Float6QuantConfig`` built for Turbo's public ``gemm_fp6``, swap selection, and the refusal when Turbo lacks the op.

Primus-Turbo is replaced by a fake ``primus_turbo`` package. Nothing here computes a GEMM: the wiring only has to
produce the right config, pick the right linears and call ``gemm_fp6`` with 256-aligned tokens.
"""

import dataclasses
import enum
import sys
import types
from typing import Optional

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers.interface import (  # noqa: E402
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    register,
    turbo,
)
from primus.backends.diffusion.diffusers.quantization.hook import (  # noqa: E402
    apply_precision,
    make_chooser,
)

SECTION = "primus_diffusion_precision"


class Format(enum.Enum):
    E2M3 = "e2m3"
    E2M1_X2 = "e2m1_x2"


class BackendType(enum.Enum):
    FLYDSL = 1
    AITER = 2
    FLYDSL_HYBRID = 3


def _float6_cls(with_backward_fields: bool, with_default_backend: bool, with_fprop_weight: bool = False):
    fields = [("format", Format, Format.E2M3)]
    if with_backward_fields:
        fields += [("dgrad_format", Format, Format.E2M3), ("wgrad_format", Format, Format.E2M3)]
    if with_default_backend:
        fields += [("default_backend", Optional[BackendType], None)]
    if with_fprop_weight:  # the field of the A6W4 forward (Float6QuantConfig.fprop_weight_format)
        fields += [("fprop_weight_format", Format, Format.E2M3)]
    return dataclasses.make_dataclass(
        "Float6QuantConfig", [(n, t, dataclasses.field(default=d)) for n, t, d in fields]
    )


calls = []


def install_fake_turbo(
    monkeypatch,
    with_backward_fields=True,
    with_default_backend=True,
    with_gemm=True,
    with_config=True,
    with_e2m1=True,
    supported=True,
    version="0.0.fake",
    with_fprop_weight=False,
):
    fmt = Format if with_e2m1 else enum.Enum("Format", {"E2M3": "e2m3"})
    lp = types.ModuleType("primus_turbo.pytorch.core.low_precision")
    if with_config:
        lp.Float6QuantConfig = _float6_cls(with_backward_fields, with_default_backend, with_fprop_weight)
    lp.Format = fmt
    lp.check_mxfp4_support = lambda: (supported, "" if supported else "no fp4 on this GPU")
    backend = types.ModuleType("primus_turbo.pytorch.core.backend")
    backend.BackendType = BackendType
    ops = types.ModuleType("primus_turbo.pytorch.ops")
    if with_gemm:

        def gemm_fp6(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None, **kw):
            calls.append((tuple(a.shape), tuple(b.shape), trans_a, trans_b, out_dtype, config))
            out = torch.zeros(a.shape[0], b.shape[0], dtype=out_dtype, device=a.device)
            return out + a.sum().to(out_dtype) * 0 if a.requires_grad else out  # a graph, so backward() works

        ops.gemm_fp6 = gemm_fp6
    root = types.ModuleType("primus_turbo")
    root.__version__ = version
    pytorch, core = types.ModuleType("primus_turbo.pytorch"), types.ModuleType("primus_turbo.pytorch.core")
    root.pytorch, pytorch.core, pytorch.ops = pytorch, core, ops
    core.low_precision, core.backend = lp, backend
    for name, mod in (
        ("primus_turbo", root),
        ("primus_turbo.pytorch", pytorch),
        ("primus_turbo.pytorch.core", core),
        ("primus_turbo.pytorch.core.low_precision", lp),
        ("primus_turbo.pytorch.core.backend", backend),
        ("primus_turbo.pytorch.ops", ops),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    calls.clear()
    return lp


def load(**opts):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: opts})


def precision(**opts):
    load(**opts)
    return prec.Precision.from_options()


# ---------------------------------------------------------------- option rules
def test_mxfp6_is_a_mode_with_the_mx_capability(fresh_options):
    p = precision(linear="mxfp6")
    assert p.enabled and p.required_capability() == "mx"
    assert p.capability_requests() == {
        "fp8": False,
        "mx": True,
        "mxfp8": False,
        "mxfp6": True,
        "mxfp4": False,
    }
    assert (p.mxfp6_backward, p.mxfp6_backend) == ("mxfp6", "default")


def test_an_mxfp6_linear_with_an_mxfp4_backward_requests_mxfp4_as_well(fresh_options):
    """The MXFP4 backward GEMMs are MX GEMMs in a second format: the recipe asks for it, in a group too."""
    assert precision(linear="mxfp6", mxfp6_backward="mxfp4").capability_requests() == {
        "fp8": False,
        "mx": True,
        "mxfp8": False,
        "mxfp6": True,
        "mxfp4": True,
    }
    assert precision(
        linear="mxfp8", groups={"text": "mxfp6"}, mxfp6_backward="mxfp4"
    ).capability_requests() == {"fp8": False, "mx": True, "mxfp8": True, "mxfp6": True, "mxfp4": True}
    assert precision(linear="mxfp8", groups={"text": "mxfp6"}).capability_requests() == {
        "fp8": False,
        "mx": True,
        "mxfp8": True,
        "mxfp6": True,
        "mxfp4": False,
    }
    # the backward key does nothing without an mxfp6 linear, and asks for nothing
    assert precision(linear="mxfp8").capability_requests() == {
        "fp8": False,
        "mx": True,
        "mxfp8": True,
        "mxfp6": False,
        "mxfp4": False,
    }


def test_explicit_defaults_equal_the_absent_keys(fresh_options):
    assert precision(linear="mxfp6", mxfp6_backward="mxfp6", mxfp6_backend="default") == precision(
        linear="mxfp6"
    )


@pytest.mark.parametrize("value", ["fp8", "bf16", "fp4", "MXFP8"])
def test_backward_values_not_offered(fresh_options, value):
    load(linear="mxfp6", mxfp6_backward=value)
    with pytest.raises(ValueError, match=f"{SECTION}.mxfp6_backward"):
        prec.Precision.from_options()


def test_backend_values(fresh_options):
    for b in ("flydsl", "aiter", "flydsl_hybrid"):
        assert precision(linear="mxfp6", mxfp6_backend=b).mxfp6_backend == b
    load(linear="mxfp6", mxfp6_backend="hipblaslt")
    with pytest.raises(ValueError, match=f"{SECTION}.mxfp6_backend"):
        prec.Precision.from_options()


@pytest.mark.parametrize(
    "opts, match",
    [
        ({"linear": "bf16", "mxfp6_backward": "mxfp4"}, "no linear runs mxfp6"),
        ({"linear": "mxfp8", "mxfp6_backward": "mxfp4"}, "no linear runs mxfp6"),
        ({"linear": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}, "no linear runs mxfp6"),
        ({"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp4_gradient_sr": True}, "mxfp4_gradient_sr"),
        ({"linear": "mxfp6", "mxfp6_backward": "mxfp6", "mxfp4_gradient_sr": True}, "mxfp4_gradient_sr"),
        ({"linear": "mxfp6", "mxfp4_gradient_sr": True}, "mxfp4_gradient_sr"),
    ],
)
def test_refusals(fresh_options, opts, match):
    load(**opts)
    with pytest.raises(ValueError, match=match):
        prec.Precision.from_options()


@pytest.mark.parametrize(
    "key, value",
    [
        ("mxfp4_sensitive_layers", True),
        ("mxfp4_sensitive_layers", False),
        ("mxfp4_sensitive_start", 3),
        ("mxfp4_sensitive_start", 0),
        ("mxfp4_sensitive_end", 0),
        ("mxfp4_sensitive_precision", "bf16"),
        ("mxfp4_preshuffle", False),
        ("mxfp4_preshuffle", True),
    ],
)
def test_mxfp4_only_keys_are_refused_next_to_mxfp6_only(fresh_options, key, value):
    load(linear="mxfp6", **{key: value})
    with pytest.raises(ValueError, match=key):
        prec.Precision.from_options()
    # accepted once an mxfp4 linear exists
    precision(linear="mxfp6", groups={"text": "mxfp4"}, **{key: value})


def test_groups_error_lists_mxfp6(fresh_options):
    load(linear="bf16", groups={"text": "mxfp6"})
    with pytest.raises(ValueError, match="mxfp8, mxfp6 or mxfp4"):
        prec.Precision.from_options()


def test_gradient_sr_needs_an_mxfp4_linear(fresh_options):
    p = precision(linear="mxfp4", groups={"text": "mxfp6"}, mxfp6_backward="mxfp4", mxfp4_gradient_sr=True)
    assert p.mxfp4_gradient_sr and p.mxfp6_backward == "mxfp4"
    # the key is inert next to an mxfp6 linear whatever its backward format, so it is refused there
    load(linear="mxfp6", mxfp6_backward="mxfp6", mxfp4_gradient_sr=True)
    with pytest.raises(ValueError, match="mxfp4_gradient_sr"):
        prec.Precision.from_options()


def test_keys_are_declared_so_a_typo_still_fails(fresh_options):
    from primus.backends.diffusion.diffusers import options

    load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl")
    options.validate()
    load(linear="mxfp6", mxfp6_backwrd="mxfp4")
    with pytest.raises(ValueError, match="mxfp6_backwrd"):
        options.validate()


def test_groups_accept_mxfp6(fresh_options):
    p = precision(linear="mxfp8", groups={"text": "mxfp6"}, mxfp6_backward="mxfp4")
    assert p.modes_in_use() == ("mxfp8", "mxfp6")


def test_fprop_switch_still_needs_an_mxfp4_linear(fresh_options):
    load(linear="mxfp6", fprop_switch_step=5)
    with pytest.raises(ValueError, match="no linear runs mxfp4"):
        prec.Precision.from_options()


def test_forward_only_switch_of_an_mxfp4_linear_is_still_refused(fresh_options):
    load(linear="mxfp4", fprop_switch_step=5, fprop_after_switch="fp8", mxfp4_backward="mxfp4")
    with pytest.raises(ValueError, match="tensorwise fp8 or bf16"):
        prec.Precision.from_options()


def test_checkpoint_provider_records_the_keys(fresh_options):
    load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl_hybrid")
    state = register.PrecisionStateProvider().state_dict()
    assert (state["mxfp6_backward"], state["mxfp6_backend"]) == ("mxfp4", "flydsl_hybrid")


def test_resume_from_a_checkpoint_without_the_keys(fresh_options, caplog):
    import logging

    prov = register.PrecisionStateProvider()
    load(linear="mxfp6")
    old = prov.state_dict()
    old.pop("mxfp6_backward"), old.pop("mxfp6_backend")  # saved before the keys existed
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(dict(old))
    assert "different precision" not in caplog.text
    load(linear="mxfp6", mxfp6_backward="mxfp4")
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(dict(old))
    assert "different precision" in caplog.text and "mxfp6_backward" in caplog.text


def test_backend_change_on_resume_does_not_warn(fresh_options, caplog):
    import logging

    prov = register.PrecisionStateProvider()
    load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl")
    saved = prov.state_dict()
    load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl_hybrid")
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(dict(saved))
    assert "different precision" not in caplog.text


@pytest.mark.parametrize("backward", ["mxfp6", "mxfp4"])
def test_alignment_is_256_whatever_the_backward(fresh_options, backward):
    p = precision(linear="mxfp6", mxfp6_backward=backward)
    assert p.feature_multiple() == prec.MXFP6_ALIGN == 256


def test_other_modes_alignment_unchanged(fresh_options):
    assert precision(linear="mxfp8").feature_multiple() == 32
    assert precision(linear="fp8").feature_multiple() == 16
    assert precision(linear="mxfp4").feature_multiple() == 256


def test_peak_dtype_counts_mxfp6_at_the_mxfp4_rate_on_gfx950():
    from primus.backends.diffusion.diffusers.metrics.flops import (
        PEAK_TFLOPS,
        device_peak_tflops,
        precision_peak_dtype,
    )

    assert precision_peak_dtype("mxfp6") == "fp6" and precision_peak_dtype("mxfp4") == "fp4"
    assert device_peak_tflops("gfx950:sramecc+", "fp6") == PEAK_TFLOPS["gfx950"]["fp4"] == 10066.4
    assert device_peak_tflops("gfx942", "fp6") is None  # no MXFP6 row elsewhere: MFU is not reported


# ---------------------------------------------------------------- the config handed to Turbo
def test_default_config_names_no_optional_field(fresh_options, monkeypatch):
    # a Turbo with Float6QuantConfig but without the backward formats or default_backend (gemm_fp6 on main)
    lp = install_fake_turbo(monkeypatch, with_backward_fields=False, with_default_backend=False)
    assert turbo.fp6_config(precision(linear="mxfp6")) == lp.Float6QuantConfig()


def test_mxfp4_backward_config(fresh_options, monkeypatch):
    lp = install_fake_turbo(monkeypatch)
    cfg = turbo.fp6_config(precision(linear="mxfp6", mxfp6_backward="mxfp4"))
    assert cfg == lp.Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)
    assert cfg.default_backend is None and cfg.format == Format.E2M3


@pytest.mark.parametrize(
    "name, member", [("flydsl", "FLYDSL"), ("aiter", "AITER"), ("flydsl_hybrid", "FLYDSL_HYBRID")]
)
def test_backend_config(fresh_options, monkeypatch, name, member):
    lp = install_fake_turbo(monkeypatch)
    cfg = turbo.fp6_config(precision(linear="mxfp6", mxfp6_backend=name, mxfp6_backward="mxfp4"))
    assert cfg == lp.Float6QuantConfig(
        dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, default_backend=BackendType[member]
    )


def test_converter_class_swaps_in_place(fresh_options, monkeypatch):
    lp = install_fake_turbo(monkeypatch)
    lin = nn.Linear(256, 512)
    w = lin.weight
    turbo.TurboBackend().fp6(precision(linear="mxfp6", mxfp6_backward="mxfp4"))(lin)
    assert type(lin) is turbo.Float6Linear and lin.weight is w
    assert lin.config == lp.Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)


# ---------------------------------------------------------------- forward wiring
def _converted(monkeypatch, in_f=256, out_f=512, bias=True, **opts):
    install_fake_turbo(monkeypatch)
    lin = nn.Linear(in_f, out_f, bias=bias)
    turbo.TurboBackend().fp6(precision(linear="mxfp6", **opts))(lin)
    return lin


def test_forward_pads_tokens_to_256_and_crops(fresh_options, monkeypatch):
    lin = _converted(monkeypatch, mxfp6_backward="mxfp4")
    out = lin(torch.zeros(3, 100, 256))  # 300 tokens -> 512
    assert out.shape == (3, 100, 512)
    ((a_shape, b_shape, trans_a, trans_b, out_dtype, config),) = calls
    assert a_shape == (512, 256) and b_shape == (512, 256) and (trans_a, trans_b) == (False, True)
    assert out_dtype == torch.float32 and config is lin.config


def test_forward_aligned_tokens_are_not_padded_and_bias_is_added_outside(fresh_options, monkeypatch):
    lin = _converted(monkeypatch)
    with torch.no_grad():
        lin.bias.fill_(2.0)
    out = lin(torch.zeros(256, 256))
    assert calls[0][0] == (256, 256) and torch.all(out == 2.0)


def test_single_token_guard_keeps_the_plain_linear(fresh_options, monkeypatch):
    lin = _converted(monkeypatch)
    lin(torch.zeros(1, 256))
    assert calls == []


def test_eval_bf16_runs_the_plain_linear(fresh_options, monkeypatch):
    lin = _converted(monkeypatch)
    lin.eval_bf16 = True
    lin.eval()
    lin(torch.zeros(256, 256))
    assert calls == []
    lin.train()
    lin(torch.zeros(256, 256))
    assert len(calls) == 1


def test_forward_uses_the_autocast_dtype(fresh_options, monkeypatch):
    lin = _converted(monkeypatch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lin(torch.zeros(256, 256))
    # the fake runs on CPU where autocast_enabled("cuda") is off: the compute dtype is the input's
    assert calls[0][4] == torch.float32


# ---------------------------------------------------------------- capability check
def test_check_passes_for_each_recipe(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    be = turbo.TurboBackend()
    be.check(precision(linear="mxfp6"))
    be.check(precision(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl_hybrid"))


@pytest.mark.parametrize(
    "kw, opts, key, missing",
    [
        (dict(with_gemm=False), {}, "linear=mxfp6", "ops.gemm_fp6"),
        (dict(with_config=False), {}, "linear=mxfp6", "Float6QuantConfig"),
        (
            dict(with_backward_fields=False),
            {"mxfp6_backward": "mxfp4"},
            "mxfp6_backward=mxfp4",
            "Float6QuantConfig.dgrad_format",
        ),
        (
            dict(with_backward_fields=False),
            {"mxfp6_backward": "mxfp4"},
            "mxfp6_backward=mxfp4",
            "Float6QuantConfig.wgrad_format",
        ),
        (dict(with_e2m1=False), {"mxfp6_backward": "mxfp4"}, "mxfp6_backward=mxfp4", "Format.E2M1_X2"),
        (
            dict(with_default_backend=False),
            {"mxfp6_backend": "flydsl_hybrid"},
            "mxfp6_backend=flydsl_hybrid",
            "Float6QuantConfig.default_backend",
        ),
    ],
)
def test_check_refuses_naming_key_and_version(fresh_options, monkeypatch, kw, opts, key, missing):
    install_fake_turbo(monkeypatch, version="9.9.9.dev1", **kw)
    with pytest.raises(RuntimeError) as exc:
        turbo.TurboBackend().check(precision(linear="mxfp6", **opts))
    msg = str(exc.value)
    assert key in msg and "9.9.9.dev1" in msg and missing in msg


def test_check_does_not_ask_for_the_optional_fields_of_the_default_recipe(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch, with_backward_fields=False, with_default_backend=False, with_e2m1=False)
    turbo.TurboBackend().check(precision(linear="mxfp6"))


def test_check_wraps_a_turbo_side_rejection(fresh_options, monkeypatch):
    lp = install_fake_turbo(monkeypatch)

    def reject(**kw):
        raise ValueError("default_backend must be None or one of [FLYDSL, AITER, FLYDSL_HYBRID]")

    lp.Float6QuantConfig = dataclasses.make_dataclass(
        "Float6QuantConfig",
        [
            ("dgrad_format", Format, dataclasses.field(default=Format.E2M3)),
            ("wgrad_format", Format, dataclasses.field(default=Format.E2M3)),
            ("default_backend", Optional[BackendType], dataclasses.field(default=None)),
        ],
    )
    monkeypatch.setattr(turbo, "fp6_config", reject)
    with pytest.raises(RuntimeError, match="Turbo rejects the config"):
        turbo.TurboBackend().check(precision(linear="mxfp6", mxfp6_backend="aiter"))


def test_check_probes_gpu_support(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch, supported=False)
    with pytest.raises(RuntimeError, match=r"linear=mxfp6: no fp4 on this GPU"):
        turbo.TurboBackend().check(precision(linear="mxfp6"))


def test_check_prefers_the_public_mxfp6_probe(fresh_options, monkeypatch):
    lp = install_fake_turbo(monkeypatch)  # the fp4 proxy says yes, the MXFP6 probe says no
    lp.check_mxfp6_support = lambda: (False, "no A6W6 GEMM in aiter")
    with pytest.raises(RuntimeError, match="no A6W6 GEMM in aiter"):
        turbo.TurboBackend().check(precision(linear="mxfp6"))
    lp.check_mxfp6_support = lambda: (True, "")
    lp.check_mxfp4_support = lambda: (False, "proxy must not be asked")
    turbo.TurboBackend().check(precision(linear="mxfp6"))


# ---------------------------------------------------------------- setup preflight (Turbo's lazy first-call work)
class _Once:
    """Wraps a fake GEMM to record whether it ran eagerly (Turbo's first-call logger call is illegal when compiling)."""

    def __init__(self, fail=None):
        self.fired, self.fail, self.events = 0, fail, []

    def __call__(self, real):
        def wrapped(a, b, **kw):
            self.events.append("compiling" if torch.compiler.is_compiling() else "eager")
            if self.fail:
                raise RuntimeError(self.fail)
            self.fired += 1
            return real(a, b, **kw)

        return wrapped


def test_check_runs_the_gemm_once_eagerly_with_grad(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    turbo.TurboBackend().check(precision(linear="mxfp6", mxfp6_backward="mxfp4"))
    assert len(calls) == 1
    shape_a, shape_b, trans_a, trans_b, out_dtype, config = calls[0]
    assert shape_a == shape_b == (256, 256) and (trans_a, trans_b) == (False, True)
    assert out_dtype == torch.bfloat16 and config.dgrad_format.value == "e2m1_x2"


def test_apply_precision_preflights_before_any_swap_and_any_compile(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    once = _Once()
    ops = sys.modules["primus_turbo.pytorch.ops"]
    ops.gemm_fp6 = once(ops.gemm_fp6)
    model = _Model([(256, 256)])
    apply_precision(model, precision(linear="mxfp6"), turbo.TurboBackend())
    assert once.fired == 1 and once.events == ["eager"]  # at conversion, once, outside a compiled region
    assert any(isinstance(m, turbo.Float6Linear) for m in model.modules())


def test_failing_probe_raises_at_setup_and_swaps_nothing(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    once = _Once(fail="MXFP6 requires gfx950, got cuda:0")
    ops = sys.modules["primus_turbo.pytorch.ops"]
    ops.gemm_fp6 = once(ops.gemm_fp6)
    model = _Model([(256, 256)])
    match = r"linear=mxfp6: the setup GEMM check failed: MXFP6 requires gfx950"
    with pytest.raises(RuntimeError, match=match):
        apply_precision(model, precision(linear="mxfp6"), turbo.TurboBackend())
    assert not any(isinstance(m, turbo.Float6Linear) for m in model.modules())


def test_mxfp4_is_not_preflighted(fresh_options, monkeypatch):
    """The setup GEMM check is for ``linear: mxfp6`` only: the setup of an existing ``linear: mxfp4`` run is as it was, so a
    Turbo or aiter without ``gemm_fp4`` is not refused at setup (``Float4Linear`` finds out at its first GEMM).
    """
    install_fake_turbo(monkeypatch)
    seen = []
    ops = sys.modules["primus_turbo.pytorch.ops"]
    ops.gemm_fp4 = lambda *a, **k: seen.append("gemm_fp4") or (_ for _ in ()).throw(
        RuntimeError("no FP4 GEMM in aiter")
    )
    turbo.TurboBackend().check(precision(linear="mxfp4"))  # the probe would have raised
    turbo.TurboBackend().check(precision(linear="mxfp4", mxfp4_backward="fp8"))
    assert seen == [] and len(calls) == 0


def test_preflight_does_not_touch_the_rng(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    torch.manual_seed(7)
    want = torch.rand(3)
    torch.manual_seed(7)
    turbo.TurboBackend().check(precision(linear="mxfp6"))
    assert torch.equal(torch.rand(3), want)


def test_check_refuses_fp16_autocast_at_setup(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    with torch.autocast("cpu", dtype=torch.float16):
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda device=None: True)
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda device=None: torch.float16)
        with pytest.raises(RuntimeError, match="float16"):
            turbo.TurboBackend().check(precision(linear="mxfp6"))


def test_swap_refuses_a_float16_model(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    model = _Model([(256, 256)]).half()
    with pytest.raises(ValueError, match="float16"):
        apply_precision(model, precision(linear="mxfp6"), turbo.TurboBackend())
    assert type(model.text.l0) is nn.Linear


def test_other_modes_do_not_probe_mxfp6(fresh_options, monkeypatch):
    lp = install_fake_turbo(monkeypatch, with_gemm=False, with_config=False)
    lp.check_mxfp8_support = lambda: (True, "")
    turbo.TurboBackend().check(precision(linear="mxfp8"))


# ---------------------------------------------------------------- swap selection
class _Model(PrimusDiffusionModel, nn.Module):
    capabilities = Capabilities(mx=True)

    def quant_filters(self):
        return QuantFilters()

    def __init__(self, shapes):
        super().__init__()
        self.text = nn.ModuleDict({f"l{i}": nn.Linear(*s) for i, s in enumerate(shapes)})
        self.image = nn.ModuleDict({f"l{i}": nn.Linear(*s) for i, s in enumerate(shapes)})

    def precision_groups(self):
        return {"text": ["text.*"]}


def test_swap_selects_256_aligned_linears_with_a_fake_turbo(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    model = _Model([(256, 512), (256, 288), (288, 256), (512, 256)])
    report = apply_precision(model, precision(linear="mxfp6", mxfp6_backward="mxfp4"), turbo.TurboBackend())
    assert sorted(report.converted["mxfp6"]) == ["image.l0", "image.l3", "text.l0", "text.l3"]
    assert report.kept == 4
    assert type(model.text.l0) is turbo.Float6Linear and type(model.text.l1) is nn.Linear


def test_swap_group_mixes_modes(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    lp = sys.modules["primus_turbo.pytorch.core.low_precision"]
    lp.check_mxfp4_support = lambda: (True, "")
    model = _Model([(256, 256)])
    p = precision(linear="mxfp4", groups={"text": "mxfp6"}, mxfp6_backward="mxfp4")
    # mxfp4 needs Float4 symbols the fake lacks: use a recording backend for it, the real one for mxfp6
    real = turbo.TurboBackend()

    class Mixed:
        check = staticmethod(lambda p: real.check(p) if p.linear == "mxfp6" else None)
        fp6 = staticmethod(real.fp6)
        fp4 = staticmethod(lambda p: (lambda lin: None))

    report = apply_precision(model, p, Mixed())
    assert report.converted["mxfp6"] == ["text.l0"] and report.converted["mxfp4"] == ["image.l0"]


def test_requires_mx_capability(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    model = _Model([(256, 256)])
    model.capabilities = Capabilities()
    with pytest.raises(ValueError, match="capabilities.mx"):
        apply_precision(model, precision(linear="mxfp6"), turbo.TurboBackend())


@pytest.mark.parametrize(
    "opts, declared, runs",
    [
        (dict(linear="mxfp6"), ("mxfp8",), "mxfp6"),
        (dict(linear="mxfp6", mxfp6_backward="mxfp4"), ("mxfp8",), "mxfp6, mxfp4"),
        (dict(linear="mxfp6", mxfp6_backward="mxfp4"), ("mxfp8", "mxfp6"), "mxfp4"),
        (dict(linear="mxfp8", groups={"text": "mxfp6"}), ("mxfp8",), "mxfp6"),
        (dict(linear="mxfp6"), ("mxfp4",), "mxfp6"),
    ],
)
def test_a_model_that_lists_its_mx_formats_is_refused_for_a_format_it_did_not_list(
    fresh_options, monkeypatch, opts, declared, runs
):
    """The stand-in for a model checked for MXFP8 only (``mx_formats=("mxfp8",)``, what FLUX.2 declares): MXFP6, and MXFP4
    inside an MXFP6 recipe (the backward GEMMs), are refused before any linear is swapped, naming the formats.
    """
    install_fake_turbo(monkeypatch)
    model = _Model([(256, 256)])
    model.capabilities = Capabilities(mx=True, mx_formats=declared)
    with pytest.raises(
        ValueError, match=rf"runs MX GEMMs in {runs}, and capabilities\.mx_formats of _Model declares"
    ):
        apply_precision(model, precision(**opts), turbo.TurboBackend())
    assert type(model.text.l0) is nn.Linear


def test_a_model_that_lists_the_formats_of_the_recipe_is_accepted(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    for declared in (("mxfp6", "mxfp4"), None):  # the formats the recipe runs, and no allow-list at all
        model = _Model([(256, 256)])
        model.capabilities = Capabilities(mx=True, mx_formats=declared)
        apply_precision(model, precision(linear="mxfp6", mxfp6_backward="mxfp4"), turbo.TurboBackend())
        assert type(model.text.l0) is turbo.Float6Linear
    model = _Model([(256, 256)])
    model.capabilities = Capabilities(mx=True, mx_formats=("mxfp6",))  # an A6W6 recipe runs MXFP6 only
    apply_precision(model, precision(linear="mxfp6"), turbo.TurboBackend())
    assert type(model.text.l0) is turbo.Float6Linear


def test_absent_op_refuses_before_any_swap(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch, with_gemm=False, version="1.2.3")
    model = _Model([(256, 256)])
    with pytest.raises(RuntimeError, match=r"linear=mxfp6.*1\.2\.3.*ops\.gemm_fp6"):
        apply_precision(model, precision(linear="mxfp6"), turbo.TurboBackend())
    assert type(model.text.l0) is nn.Linear


def test_chooser_refuses_128_aligned_features(fresh_options):
    class _B:
        fp6 = staticmethod(lambda p: (lambda lin: None))

    choose = make_chooser(precision(linear="mxfp6", mxfp6_backward="mxfp4"), _B(), [])
    assert choose("x", nn.Linear(128, 256)) is None and choose("x", nn.Linear(256, 128)) is None
    assert choose("x", nn.Linear(256, 256))[0] == "mxfp6"
