###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_precision.mxfp6_fprop_weight: mxfp6 | mxfp4``: ``mxfp4`` is the A6W4 forward, mapped to Turbo's
``Float6QuantConfig.fprop_weight_format = E2M1_X2``.

Covered: the option rules (default ``mxfp6``, the default recipe byte for byte unchanged), the mapping, each refusal
(no MXFP4 backward, a backend the A6W4 GEMMs do not run on, no mxfp6 linear, a Turbo without the field), that the Flux fused MLP
keys are accepted with the A6W4 forward (what they do with it is in ``models/flux/test_flux_fused_a6w4.py``), the pre-quantized
gather (accepted with the A6W4 forward on ``default`` / ``flydsl``; refused with bf16 eval), the pre-quantized weight the swap marks
(``weight_in`` passes it on as it is, and casts every other weight), the A6W4 forward on ``zero1_flat`` (refused once, naming both
keys), the swap selection of the Flux layouts, the setup check, and the checkpoint state.

Primus-Turbo is replaced by the fake ``primus_turbo`` package of ``test_mxfp6_precision``; nothing here computes a GEMM.
"""

import dataclasses
import sys
import types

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
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)

SECTION = "primus_diffusion_precision"
A6W4 = dict(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_fprop_weight="mxfp4")
Format = mx.Format


def _install(monkeypatch, **kw):
    return mx.install_fake_turbo(monkeypatch, with_fprop_weight=True, **kw)


def _load(precision_opts, **flux_opts):
    """Load the precision section and (``load`` replaces what was loaded before) a ``primus_diffusion_flux`` section."""
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(precision_opts), "primus_diffusion_flux": flux_opts})


# ---------------------------------------------------------------- option rules
def test_default_is_the_a6w6_forward(fresh_options):
    p = mx.precision(linear="mxfp6")
    assert p.mxfp6_fprop_weight == "mxfp6" == prec.Precision.mxfp6_fprop_weight
    assert prec.MXFP6_FPROP_WEIGHTS == ("mxfp6", "mxfp4")


def test_explicit_default_equals_the_absent_key(fresh_options):
    assert mx.precision(linear="mxfp6", mxfp6_fprop_weight="mxfp6") == mx.precision(linear="mxfp6")
    assert mx.precision(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_fprop_weight="mxfp6") == mx.precision(
        linear="mxfp6", mxfp6_backward="mxfp4"
    )


@pytest.mark.parametrize("value", ["fp4", "fp6", "mxfp8", "e2m1", "bf16"])
def test_values_not_offered(fresh_options, value):
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_fprop_weight=value)
    with pytest.raises(ValueError, match=f"{SECTION}.mxfp6_fprop_weight"):
        prec.Precision.from_options()


def test_the_key_is_declared_so_a_typo_still_fails(fresh_options):
    from primus.backends.diffusion.diffusers import options

    mx.load(**A6W4)
    options.validate()
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_fprop_weigth="mxfp4")
    with pytest.raises(ValueError, match="mxfp6_fprop_weigth"):
        options.validate()


def test_a6w4_recipe_is_accepted_with_the_default_and_the_flydsl_backend(fresh_options):
    for backend in ("default", "flydsl"):
        p = mx.precision(**A6W4, mxfp6_backend=backend)
        assert p.mxfp6_fprop_weight == "mxfp4" and p.mxfp6_backend == backend
    # a group of mxfp6 linears is enough: the key acts on every mxfp6 linear
    p = mx.precision(
        linear="mxfp8", groups={"text": "mxfp6"}, mxfp6_backward="mxfp4", mxfp6_fprop_weight="mxfp4"
    )
    assert p.modes_in_use() == ("mxfp8", "mxfp6")


# ---------------------------------------------------------------- refusals (each names the key)
@pytest.mark.parametrize(
    "opts, match",
    [
        # without the MXFP4 backward: the default (unset) and the explicit MXFP6 backward
        ({"linear": "mxfp6", "mxfp6_fprop_weight": "mxfp4"}, r"mxfp6_backward: mxfp4 \(got mxfp6\)"),
        (
            {"linear": "mxfp6", "mxfp6_backward": "mxfp6", "mxfp6_fprop_weight": "mxfp4"},
            r"mxfp6_backward: mxfp4 \(got mxfp6\)",
        ),
        # no mxfp6 linear for the key to act on
        (
            {"linear": "mxfp4", "mxfp6_backward": "mxfp4", "mxfp6_fprop_weight": "mxfp4"},
            "no linear runs mxfp6",
        ),
        ({"linear": "bf16", "mxfp6_fprop_weight": "mxfp4"}, "no linear runs mxfp6"),
        # the A6W4 GEMMs are FlyDSL kernels
        ({**A6W4, "mxfp6_backend": "aiter"}, r"mxfp6_backend must be default or flydsl \(got aiter\)"),
        (
            {**A6W4, "mxfp6_backend": "flydsl_hybrid"},
            r"mxfp6_backend must be default or flydsl \(got flydsl_hybrid\)",
        ),
    ],
)
def test_refusals(fresh_options, opts, match):
    mx.load(**opts)
    with pytest.raises(ValueError, match=match):
        prec.Precision.from_options()


@pytest.mark.parametrize(
    "opts",
    [
        {"linear": "mxfp6", "mxfp6_fprop_weight": "mxfp4"},
        {"linear": "bf16", "mxfp6_fprop_weight": "mxfp4"},
        {**A6W4, "mxfp6_backend": "aiter"},
    ],
)
def test_the_refusal_names_the_key(fresh_options, opts):
    mx.load(**opts)
    with pytest.raises(ValueError, match=f"{SECTION}.mxfp6_fprop_weight=mxfp4"):
        prec.Precision.from_options()


FUSED_MLP_KEYS = (
    "fused_mlp",
    "fused_single_mlp",
    "fused_single_act_pack",
    "joint_single_stream",
    "fused_gated_residual",
    "fused_bias_colsum",
)


@pytest.mark.parametrize("key", FUSED_MLP_KEYS)
def test_each_fused_mlp_key_is_accepted_with_the_a6w4_forward(fresh_options, key):
    """The refusal of the fused MLP keys is lifted: Turbo's ``mlp_fp6`` / ``mlp_proj_fp6`` have the A6W4 branches the keys call."""
    for value in (True, False):
        _load(A6W4, **{key: value})
        p = prec.Precision.from_options()
        assert p.mxfp6_fprop_weight == "mxfp4" and p.mxfp6_backend == "default"


def test_all_the_fused_mlp_keys_together_are_accepted_with_the_a6w4_forward(fresh_options):
    _load(A6W4, **{k: True for k in FUSED_MLP_KEYS})
    assert prec.Precision.from_options().mxfp6_fprop_weight == "mxfp4"
    # the recipe's other requirements are still refused with them on, each naming the key
    _load({**A6W4, "mxfp6_backend": "aiter"}, **{k: True for k in FUSED_MLP_KEYS})
    with pytest.raises(
        ValueError, match=rf"{SECTION}.mxfp6_fprop_weight=mxfp4.*mxfp6_backend must be default or flydsl"
    ):
        prec.Precision.from_options()
    _load(dict(linear="mxfp6", mxfp6_fprop_weight="mxfp4"), **{k: True for k in FUSED_MLP_KEYS})
    with pytest.raises(ValueError, match=r"mxfp6_backward: mxfp4"):
        prec.Precision.from_options()


@pytest.mark.parametrize("key", FUSED_MLP_KEYS + ("fused_linear1",))
def test_each_fused_mlp_key_is_accepted_with_the_fp8_forward_switch(fresh_options, key):
    """``fprop_switch_step`` does not refuse the fused keys: they are on up to the switch step and off from it (the MLP runs unfused, in
    FP8), what ``quantization/schedule.py`` logs and ``turbo.forward_switched`` makes the fused blocks do."""
    for step in (1, 3, 1000):
        _load(dict(A6W4, fprop_switch_step=step), **{key: True})
        p = prec.Precision.from_options()
        assert p.a6w4_fp8_switch and p.fprop_switch_step == step


def test_all_the_fused_keys_together_are_accepted_with_the_fp8_forward_switch(fresh_options):
    keys = FUSED_MLP_KEYS + ("fused_linear1",)
    _load(dict(A6W4, fprop_switch_step=3), **{k: True for k in keys})
    assert prec.Precision.from_options().a6w4_fp8_switch


def test_the_removed_refusal_constant_is_gone():
    # A tripwire for merges, not a behaviour test: it asserts that a symbol is absent. If a merge brings the fused-key refusal of
    # the A6W4 forward (``A6W4_REFUSED_FUSED_KEYS``) back in, this fails, so whether the fused keys are refused is decided on
    # purpose and not by whichever side wins a conflict.
    assert not hasattr(prec, "A6W4_REFUSED_FUSED_KEYS")
    assert not hasattr(prec, "FUSED_OP_KEYS")  # nor the one with ``fprop_switch_step``


@pytest.mark.parametrize("backend", ["default", "flydsl"])
def test_the_prequantized_gather_is_accepted_with_the_a6w4_forward(fresh_options, backend):
    """The key is not refused with ``mxfp6_fprop_weight: mxfp4`` (the FSDP2 gather carries A6W4 shard packs), and its FLYDSL_HYBRID
    rule (the tilescale layout of the A6W6 planes) does not apply, since the A6W4 GEMMs are FlyDSL kernels.
    """
    p = mx.precision(**A6W4, mxfp6_backend=backend, mxfp6_prequant_gather=True)
    assert p.mxfp6_prequant_gather and p.mxfp6_fprop_weight == "mxfp4" and p.mxfp6_backend == backend
    # the A6W6 recipe keeps its rules
    p = mx.precision(
        linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl_hybrid", mxfp6_prequant_gather=True
    )
    assert p.mxfp6_prequant_gather and p.mxfp6_fprop_weight == "mxfp6"
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl", mxfp6_prequant_gather=True)
    with pytest.raises(ValueError, match="flydsl_hybrid"):
        prec.Precision.from_options()


@pytest.mark.parametrize("gather", [False, True])
def test_the_a6w4_forward_is_refused_on_zero1_flat_naming_both_keys_and_what_is_missing(
    fresh_options, gather
):
    """One refusal, in the precision validation: A6W4 with ``sharding: zero1_flat`` (its buckets have no A6W4 weight kind and
    Turbo's A6W4 ops write no ``main_grad``), with or without the pre-quantized gather; every other sharding is accepted.
    """
    from primus.backends.diffusion.diffusers import options

    recipe = dict(A6W4, mxfp6_backend="flydsl", **({"mxfp6_prequant_gather": True} if gather else {}))
    options.load({SECTION: recipe, "primus_diffusion_parallel": {"sharding": "zero1_flat"}})
    with pytest.raises(ValueError) as err:
        prec.Precision.from_options()
    message = str(err.value)
    assert (
        "mxfp6_fprop_weight=mxfp4" in message and "primus_diffusion_parallel.sharding: zero1_flat" in message
    )
    assert "zero1_flat buckets have no A6W4 weight kind" in message
    assert "A6W4 ops write no weight gradient into main_grad" in message
    for sharding in (None, "zero3", "zero2", "zero1", "ddp"):
        options.load(
            {SECTION: recipe, "primus_diffusion_parallel": {} if sharding is None else {"sharding": sharding}}
        )
        assert prec.Precision.from_options().mxfp6_fprop_weight == "mxfp4"
    # the A6W6 forward on zero1_flat is the supported recipe
    options.load(
        {
            SECTION: dict(linear="mxfp6", mxfp6_backward="mxfp4"),
            "primus_diffusion_parallel": {"sharding": "zero1_flat"},
        }
    )
    assert prec.Precision.from_options().mxfp6_fprop_weight == "mxfp6"


def test_the_prequantized_gather_with_the_a6w4_forward_keeps_the_other_recipe_rules(fresh_options):
    # the weight has no bf16 copy: no bf16 eval
    mx.load(**A6W4, mxfp6_prequant_gather=True, eval_precision="bf16")
    with pytest.raises(ValueError, match="no bf16 copy"):
        prec.Precision.from_options()
    # the A6W4 rules themselves still apply with the key on: a backend the A6W4 GEMMs do not run on
    mx.load(**A6W4, mxfp6_prequant_gather=True, mxfp6_backend="flydsl_hybrid")
    with pytest.raises(ValueError, match=r"mxfp6_backend must be default or flydsl \(got flydsl_hybrid\)"):
        prec.Precision.from_options()


# ---------------------------------------------------------------- the config handed to Turbo
def _recording_config(monkeypatch):
    """The fake ``Float6QuantConfig`` with a record of the keyword arguments it was built with."""
    lp = _install(monkeypatch)
    real, built = lp.Float6QuantConfig, []

    def make(**kw):
        built.append(kw)
        return real(**kw)

    lp.Float6QuantConfig = make
    return real, built


def test_default_recipe_names_no_field_and_equals_the_plain_config(fresh_options, monkeypatch):
    real, built = _recording_config(monkeypatch)
    cfg = turbo.fp6_config(mx.precision(linear="mxfp6"))
    assert built == [{}] and cfg == real()
    built.clear()
    # the MXFP4-backward recipe of the A6W6 forward names the two backward fields and nothing else
    cfg = turbo.fp6_config(mx.precision(linear="mxfp6", mxfp6_backward="mxfp4"))
    assert built == [dict(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)]
    assert cfg.fprop_weight_format == Format.E2M3
    built.clear()
    # the key spelled with its default value is the same config
    turbo.fp6_config(mx.precision(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_fprop_weight="mxfp6"))
    assert built == [dict(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)]


def test_default_recipe_builds_on_a_turbo_without_the_field(fresh_options, monkeypatch):
    lp = mx.install_fake_turbo(monkeypatch)  # no fprop_weight_format on this Float6QuantConfig
    assert turbo.fp6_config(mx.precision(linear="mxfp6")) == lp.Float6QuantConfig()
    turbo.TurboBackend().check(mx.precision(linear="mxfp6", mxfp6_backward="mxfp4"))


def test_a6w4_maps_to_fprop_weight_format_e2m1_x2(fresh_options, monkeypatch):
    lp = _install(monkeypatch)
    cfg = turbo.fp6_config(mx.precision(**A6W4))
    assert cfg == lp.Float6QuantConfig(
        dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, fprop_weight_format=Format.E2M1_X2
    )
    # the activation stays E2M3 and the backend unset: H16 is implied by the recipe, no other field is named
    assert cfg.format == Format.E2M3 and cfg.default_backend is None
    cfg = turbo.fp6_config(mx.precision(**A6W4, mxfp6_backend="flydsl"))
    assert cfg.default_backend == mx.BackendType.FLYDSL and cfg.fprop_weight_format == Format.E2M1_X2


def test_converter_hands_every_linear_the_a6w4_config(fresh_options, monkeypatch):
    lp = _install(monkeypatch)
    lin = nn.Linear(1024, 256)
    w = lin.weight
    turbo.TurboBackend().fp6(mx.precision(**A6W4))(lin)
    assert type(lin) is turbo.Float6Linear and lin.weight is w
    assert lin.config.fprop_weight_format == Format.E2M1_X2 and lin.config == turbo.fp6_config(
        mx.precision(**A6W4)
    )
    assert isinstance(lin.config, lp.Float6QuantConfig)


class _NoCast(torch.Tensor):
    """A tensor subclass (the gathered packs, no bf16 copy) on which a cast is not defined. Every other op returns a plain tensor, so an
    activation computed from it is not one."""

    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data.detach(), False)

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        if func is torch.Tensor.to:
            raise NotImplementedError(
                "a pre-quantized A6W4 weight is only valid in the dtype and on the device it was gathered to"
            )
        with torch._C.DisableTorchFunctionSubclass():
            out = func(*args, **(kwargs or {}))
        return out.as_subclass(cls) if func is torch.Tensor.detach else out


class _Prequantized(_NoCast):
    """Stands in for Turbo's ``MXFP6A6W4PrequantizedWeight``."""


class _FP8Prequantized(_NoCast):
    """Stands in for Turbo's ``FP8H16PrequantizedWeight`` (the gather's weight from the switch step on)."""


def _fake_fp8_prequant_module(monkeypatch, with_class=True):
    """``primus_turbo.pytorch.ops.fp8_prequant`` of the fake Turbo, with (or without) the FP8 pre-quantized weight class."""
    ops = sys.modules["primus_turbo.pytorch.ops"]
    mod = types.ModuleType("primus_turbo.pytorch.ops.fp8_prequant")
    if with_class:
        mod.FP8H16PrequantizedWeight = _FP8Prequantized
    monkeypatch.setattr(ops, "fp8_prequant", mod, raising=False)


def _fake_prequant_module(monkeypatch, with_class=True):
    """``primus_turbo.pytorch.ops.mxfp6_prequant`` of the fake Turbo, with (or without) the A6W4 pre-quantized weight class."""
    ops = sys.modules["primus_turbo.pytorch.ops"]
    mod = types.ModuleType("primus_turbo.pytorch.ops.mxfp6_prequant")
    if with_class:
        mod.MXFP6A6W4PrequantizedWeight = _Prequantized
    monkeypatch.setattr(ops, "mxfp6_prequant", mod, raising=False)


@pytest.mark.parametrize(
    "opts, with_class, want",
    [
        (dict(A6W4, mxfp6_prequant_gather=True), True, (_Prequantized,)),
        (dict(A6W4, mxfp6_prequant_gather=True), False, ()),  # a Turbo without the class
        (dict(A6W4), True, ()),  # no gather: the weights are plain tensors
        (  # the A6W6 gather: not what the fused A6W4 ops serve
            dict(
                linear="mxfp6",
                mxfp6_backward="mxfp4",
                mxfp6_backend="flydsl_hybrid",
                mxfp6_prequant_gather=True,
            ),
            True,
            (),
        ),
    ],
    ids=["a6w4-gather", "a6w4-gather-old-turbo", "a6w4-no-gather", "a6w6-gather"],
)
def test_the_swap_marks_a_linear_with_the_prequantized_class_only_for_the_a6w4_gather(
    fresh_options, monkeypatch, opts, with_class, want
):
    _install(monkeypatch)
    _fake_prequant_module(monkeypatch, with_class)
    lin = nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**opts))(lin)
    assert type(lin) is turbo.Float6Linear and lin.prequantized_weights == want
    assert (
        turbo.Float6Linear.prequantized_weights == ()
    )  # the class default: no run without the key marks anything


@pytest.mark.parametrize(
    "switch_step, fp8_module, fp8_class, want",
    [
        (
            3,
            True,
            True,
            (_Prequantized, _FP8Prequantized),
        ),  # the switch on the gather: the FP8 weight of the flip is passed on too
        (
            3,
            True,
            False,
            (_Prequantized,),
        ),  # a Turbo whose FP8 module has no class (the switch's preflight refuses it)
        (3, False, False, (_Prequantized,)),  # a Turbo with no FP8 module
        (0, True, True, (_Prequantized,)),  # no switch: key-off, the A6W4 class alone as before
    ],
    ids=["switch", "switch-old-fp8-module", "switch-no-fp8-module", "no-switch"],
)
def test_the_swap_adds_the_fp8_prequantized_class_only_with_the_switch(
    fresh_options, monkeypatch, switch_step, fp8_module, fp8_class, want
):
    _install(monkeypatch)
    _fake_prequant_module(monkeypatch)
    if fp8_module:
        _fake_fp8_prequant_module(monkeypatch, fp8_class)
    else:
        monkeypatch.delattr(sys.modules["primus_turbo.pytorch.ops"], "fp8_prequant", raising=False)
        monkeypatch.setitem(
            sys.modules, "primus_turbo.pytorch.ops.fp8_prequant", None
        )  # an import finds nothing
    monkeypatch.setattr(
        turbo, "fp8_switch_config", lambda: object()
    )  # the config of the FP8 forward is not what is looked at here
    lin = nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**A6W4, mxfp6_prequant_gather=True, fprop_switch_step=switch_step))(
        lin
    )
    assert lin.prequantized_weights == want
    if len(want) == 2:  # and weight_in passes the FP8 weight on as it is, in any compute dtype
        lin.weight = nn.Parameter(_FP8Prequantized(torch.zeros(256, 1024)))
        for dtype in (torch.float32, torch.bfloat16):
            assert turbo.weight_in(lin, dtype) is lin.weight
    else:  # the control: without the class a cast is attempted, and the stand-in refuses it
        lin.weight = nn.Parameter(_FP8Prequantized(torch.zeros(256, 1024)))
        with pytest.raises(NotImplementedError):
            turbo.weight_in(lin, torch.float32)


def test_weight_in_passes_a_prequantized_weight_as_the_object_it_is(fresh_options, monkeypatch):
    _install(monkeypatch)
    _fake_prequant_module(monkeypatch)
    lin = nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**A6W4, mxfp6_prequant_gather=True))(lin)
    lin.weight = nn.Parameter(_Prequantized(torch.zeros(256, 1024)))
    assert type(lin.weight) is _Prequantized
    for dtype in (
        torch.float32,
        torch.bfloat16,
    ):  # a cast is not defined on the weight: the compute dtype does not matter
        assert turbo.weight_in(lin, dtype) is lin.weight
    x2d, w, dtype = turbo._compute(torch.zeros(3, 1024, dtype=torch.bfloat16), lin)
    assert w is lin.weight and dtype == torch.bfloat16


def test_weight_in_still_casts_every_weight_that_is_not_prequantized(fresh_options, monkeypatch):
    _install(monkeypatch)
    _fake_prequant_module(monkeypatch)
    # the gather is on, but this weight kept the bf16 gather (frozen, or a shape the packs do not split): a plain tensor, cast as before
    marked = nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**A6W4, mxfp6_prequant_gather=True))(marked)
    assert (
        turbo.weight_in(marked, torch.bfloat16).dtype == torch.bfloat16
        and marked.weight.dtype == torch.float32
    )
    assert turbo.weight_in(marked, torch.float32) is marked.weight
    # no gather: nothing is marked, and a plain linear of another mode has no attribute at all
    plain = nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**A6W4))(plain)
    assert turbo.weight_in(plain, torch.bfloat16).dtype == torch.bfloat16
    fp8 = nn.Linear(1024, 256)
    assert turbo.weight_in(fp8, torch.bfloat16).dtype == torch.bfloat16


def test_forward_calls_gemm_fp6_with_the_a6w4_config_and_256_padded_tokens(fresh_options, monkeypatch):
    _install(monkeypatch)
    lin = nn.Linear(1024, 512)
    turbo.TurboBackend().fp6(mx.precision(**A6W4))(lin)
    out = lin(torch.zeros(3, 100, 1024))  # 300 tokens -> 512
    assert out.shape == (3, 100, 512)
    ((a_shape, b_shape, trans_a, trans_b, _dtype, config),) = mx.calls
    assert a_shape == (512, 1024) and b_shape == (512, 1024) and (trans_a, trans_b) == (False, True)
    assert config is lin.config and config.fprop_weight_format == Format.E2M1_X2


# ---------------------------------------------------------------- Turbo without the field: a feature check
def test_check_refuses_a_turbo_without_the_field_naming_key_field_and_version(fresh_options, monkeypatch):
    mx.install_fake_turbo(
        monkeypatch, version="9.9.9.dev1"
    )  # a Float6QuantConfig with no fprop_weight_format
    with pytest.raises(RuntimeError) as exc:
        turbo.TurboBackend().check(mx.precision(**A6W4))
    msg = str(exc.value)
    assert f"{SECTION}.mxfp6_fprop_weight=mxfp4" in msg and "9.9.9.dev1" in msg
    assert "Float6QuantConfig.fprop_weight_format" in msg


def test_check_names_every_option_whose_turbo_piece_is_missing(fresh_options, monkeypatch):
    """A Turbo that lacks the A6W4 field and the backend field: both options are named, with their own pieces."""
    mx.install_fake_turbo(
        monkeypatch, with_default_backend=False
    )  # no fprop_weight_format, no default_backend
    with pytest.raises(RuntimeError) as exc:
        turbo.TurboBackend().check(mx.precision(**A6W4, mxfp6_backend="flydsl"))
    msg = str(exc.value)
    assert (
        f"{SECTION}.mxfp6_fprop_weight=mxfp4 needs" in msg and f"{SECTION}.mxfp6_backend=flydsl needs" in msg
    )
    cut = msg.index(f"{SECTION}.mxfp6_backend=flydsl")
    fprop, backend = msg[:cut], msg[cut:]
    assert "Float6QuantConfig.fprop_weight_format" in fprop and "default_backend" not in fprop
    assert "Float6QuantConfig.default_backend" in backend and "fprop_weight_format" not in backend


def test_the_check_is_on_the_field_not_on_the_version(fresh_options, monkeypatch):
    _install(monkeypatch, version="0.0.1")  # an old version number that has the field is accepted
    turbo.TurboBackend().check(mx.precision(**A6W4))
    mx.install_fake_turbo(monkeypatch, version="99.0.0")  # a new one without it is refused
    with pytest.raises(RuntimeError, match="Float6QuantConfig.fprop_weight_format"):
        turbo.TurboBackend().check(mx.precision(**A6W4))


def test_check_names_the_format_member_a_turbo_lacks(fresh_options, monkeypatch):
    _install(monkeypatch, with_e2m1=False)
    with pytest.raises(RuntimeError) as exc:
        turbo.TurboBackend().check(mx.precision(**A6W4))
    assert "Format.E2M1_X2" in str(exc.value)


def test_missing_field_refuses_before_any_swap(fresh_options, monkeypatch):
    mx.install_fake_turbo(monkeypatch)
    model = _Model([(1024, 256)])
    with pytest.raises(RuntimeError, match="fprop_weight_format"):
        apply_precision(model, mx.precision(**A6W4), turbo.TurboBackend())
    assert type(model.text.l0) is nn.Linear and mx.calls == []  # not even the setup check ran


def test_check_wraps_a_turbo_side_rejection(fresh_options, monkeypatch):
    _install(monkeypatch)

    def reject(**kw):
        raise ValueError("Float6QuantConfig dgrad_format must be E2M1_X2 for the A6W4 forward")

    monkeypatch.setattr(turbo, "fp6_config", reject)
    with pytest.raises(RuntimeError, match="Turbo rejects the config"):
        turbo.TurboBackend().check(mx.precision(**A6W4))


# ---------------------------------------------------------------- setup check
def test_setup_probe_runs_the_a6w4_gemm_at_k_1024(fresh_options, monkeypatch):
    _install(monkeypatch)
    turbo.TurboBackend().check(mx.precision(**A6W4))
    ((a_shape, b_shape, trans_a, trans_b, out_dtype, config),) = mx.calls
    assert a_shape == b_shape == (256, 1024) and (trans_a, trans_b) == (False, True)
    assert out_dtype == torch.bfloat16 and config.fprop_weight_format == Format.E2M1_X2


def test_setup_probe_of_the_default_recipe_is_unchanged(fresh_options, monkeypatch):
    _install(monkeypatch)
    turbo.TurboBackend().check(mx.precision(linear="mxfp6", mxfp6_backward="mxfp4"))
    ((a_shape, b_shape, *_rest, config),) = mx.calls
    assert a_shape == b_shape == (256, 256) and config.fprop_weight_format == Format.E2M3


# ---------------------------------------------------------------- swap selection
class _Model(PrimusDiffusionModel, nn.Module):
    capabilities = Capabilities(mx=True)

    def quant_filters(self):
        return QuantFilters()

    def __init__(self, shapes):
        super().__init__()
        self.text = nn.ModuleDict({f"l{i}": nn.Linear(*s) for i, s in enumerate(shapes)})
        self.image = nn.ModuleDict({f"l{i}": nn.Linear(*s) for i, s in enumerate(shapes)})


def test_alignment_of_the_a6w4_forward(fresh_options):
    p = mx.precision(**A6W4)
    assert p.feature_multiple() == prec.MXFP6_ALIGN == 256  # N, and every unchanged use of it
    assert p.in_feature_multiple() == prec.A6W4_IN_ALIGN == 1024
    # the A6W6 recipes contract over 256, as before
    assert mx.precision(linear="mxfp6", mxfp6_backward="mxfp4").in_feature_multiple() == 256
    assert mx.precision(linear="mxfp8").in_feature_multiple() == 32


def test_chooser_takes_flux_shapes_and_keeps_what_mxfp6_keeps(fresh_options):
    class _B:
        fp6 = staticmethod(lambda p: (lambda lin: None))

    choose = make_chooser(mx.precision(**A6W4), _B(), [])
    # (in_features, out_features) of the Flux linears: qkv, qkv fused, fc1, fc2, proj_out
    for shape in [(3072, 3072), (3072, 9216), (3072, 12288), (12288, 3072), (15360, 3072), (3072, 21504)]:
        assert choose("x", nn.Linear(*shape, device="meta"))[0] == "mxfp6", shape
    assert choose("x", nn.Linear(128, 256)) is None and choose("x", nn.Linear(1024, 128)) is None


def test_a_linear_a6w6_takes_but_a6w4_cannot_is_refused_not_left_in_a6w6(fresh_options, monkeypatch):
    _install(monkeypatch)
    shapes = [(1024, 512), (1280, 256)]  # in_features 1280 = 5 * 256: 256-aligned, not a multiple of 1024
    model = _Model(shapes)
    with pytest.raises(ValueError, match=r"mxfp6_fprop_weight=mxfp4: (text|image)\.l1 .*multiple of 1024"):
        apply_precision(model, mx.precision(**A6W4), turbo.TurboBackend())  # aborts the model build
    # the A6W6 forward takes the same model
    report = apply_precision(
        _Model(shapes),
        mx.precision(linear="mxfp6", mxfp6_backward="mxfp4"),
        turbo.TurboBackend(),
    )
    assert len(report.converted["mxfp6"]) == 4


def test_a_model_that_lists_its_mx_formats_is_refused_for_the_a6w4_forward(fresh_options, monkeypatch):
    """The A6W4 forward (an MXFP6 activation by an MXFP4 weight) is refused without the MXFP4 backward, so the recipe always
    runs MXFP4 GEMMs: it requests ``mxfp4`` along with ``mxfp6``, and a stand-in model that lists MXFP8 (and MXFP6) only is
    refused before any linear is swapped."""
    _install(monkeypatch)
    requests = mx.precision(**A6W4).capability_requests()
    assert (requests["mxfp6"], requests["mxfp4"], requests["mxfp8"]) == (True, True, False)
    for declared, runs in ((("mxfp8", "mxfp6"), "mxfp4"), (("mxfp8",), "mxfp6, mxfp4")):
        model = _Model([(1024, 512)])
        model.capabilities = Capabilities(mx=True, mx_formats=declared)
        with pytest.raises(
            ValueError, match=rf"runs MX GEMMs in {runs}, and capabilities\.mx_formats of _Model declares"
        ):
            apply_precision(model, mx.precision(**A6W4), turbo.TurboBackend())
        assert type(model.text.l0) is nn.Linear
    model = _Model([(1024, 512)])
    model.capabilities = Capabilities(mx=True, mx_formats=("mxfp6", "mxfp4"))
    assert len(apply_precision(model, mx.precision(**A6W4), turbo.TurboBackend()).converted["mxfp6"]) == 2


def _flux_names(fused_qkv: bool):
    """``(name, in_features, out_features)`` of the Flux.1 block linears (19 double, 38 single) and their adaLN modulation."""
    h, f = 3072, 12288
    out = []
    for i in range(19):
        d = f"transformer_blocks.{i}."
        out += [(d + "norm1.linear", h, 6 * h), (d + "norm1_context.linear", h, 6 * h)]
        if fused_qkv:
            out += [(d + "attn.to_qkv", h, 3 * h), (d + "attn.to_added_qkv", h, 3 * h)]
        else:
            out += [
                (d + f"attn.{n}", h, h)
                for n in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")
            ]
        out += [(d + "attn.to_out.0", h, h), (d + "attn.to_add_out", h, h)]
        out += [(d + "ff.net.0.proj", h, f), (d + "ff.net.2", f, h)]
        out += [(d + "ff_context.net.0.proj", h, f), (d + "ff_context.net.2", f, h)]
    for i in range(38):
        s = f"single_transformer_blocks.{i}."
        out += [(s + "norm.linear", h, 3 * h)]
        if fused_qkv:
            out += [(s + "attn.to_qkv", h, 3 * h)]
        else:
            out += [(s + f"attn.{n}", h, h) for n in ("to_q", "to_k", "to_v")]
        out += [(s + "proj_mlp", h, f), (s + "proj_out", h + f, h)]
    return out


class _FluxShaped(PrimusDiffusionModel, nn.Module):
    """The Flux block linears by name and shape (meta device: no weights), with Flux's own ``quant_filters``."""

    capabilities = Capabilities(mx=True)

    def __init__(self, fused_qkv: bool):
        super().__init__()
        for name, in_f, out_f in _flux_names(fused_qkv):
            node, *path, leaf = [self, *name.split(".")]
            for part in path:
                if part not in node._modules:
                    node.add_module(part, nn.Module())
                node = node._modules[part]
            node.add_module(leaf, nn.Linear(in_f, out_f, device="meta"))

    def quant_filters(self):
        from primus.backends.diffusion.diffusers.models.flux.model import (
            PrimusFluxTransformer,
        )

        return PrimusFluxTransformer.quant_filters(self)


@pytest.mark.parametrize("fused_qkv, linears", [(False, 418), (True, 266)])
def test_every_flux_block_linear_takes_a6w4(fresh_options, monkeypatch, fused_qkv, linears):
    _install(monkeypatch)
    model = _FluxShaped(fused_qkv)
    report = apply_precision(model, mx.precision(**A6W4), turbo.TurboBackend())
    names = report.converted["mxfp6"]
    assert len(names) == linears and report.kept == 0  # nothing misaligned, nothing left in another precision
    assert not any("norm" in n for n in names)  # the adaLN modulation linears stay out (quant_filters)
    converted = [m for m in model.modules() if isinstance(m, turbo.Float6Linear)]
    assert len(converted) == linears
    assert all(m.config.fprop_weight_format == Format.E2M1_X2 for m in converted)
    # the A6W4 operand rules, on every one of them
    assert all(m.in_features % 1024 == 0 and m.out_features % 256 == 0 for m in converted)


def test_a_bf16_group_keeps_its_linears_and_a6w4_acts_on_the_mxfp6_ones(fresh_options, monkeypatch):
    # the key only acts on the linears that run mxfp6; a group in another mode keeps its own (text MXFP4 is on hold)
    _install(monkeypatch)
    model = _Model([(1024, 256)])
    model.precision_groups = lambda: {"text": ["text.*"]}
    p = mx.precision(
        linear="mxfp6",
        groups={"text": "bf16"},
        mxfp6_backward="mxfp4",
        mxfp6_fprop_weight="mxfp4",
    )
    report = apply_precision(model, p, turbo.TurboBackend())
    assert report.converted["mxfp6"] == ["image.l0"] and type(model.text.l0) is nn.Linear


# ---------------------------------------------------------------- checkpoint state and the disclosure
def test_checkpoint_state_of_a_default_run_is_unchanged(fresh_options):
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4")
    state = register.PrecisionStateProvider().state_dict()
    assert "mxfp6_fprop_weight" not in state
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_fprop_weight="mxfp6")
    assert register.PrecisionStateProvider().state_dict() == state


def test_checkpoint_state_records_the_a6w4_forward(fresh_options):
    mx.load(**A6W4)
    assert register.PrecisionStateProvider().state_dict()["mxfp6_fprop_weight"] == "mxfp4"


def test_resume_warns_when_the_forward_weight_format_changes(fresh_options, caplog):
    import logging

    prov = register.PrecisionStateProvider()
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4")
    a6w6 = prov.state_dict()
    mx.load(**A6W4)
    a6w4 = prov.state_dict()
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(dict(a6w4))  # A6W4 resumed as A6W4: silent
    assert "different precision" not in caplog.text
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(
            dict(a6w6)
        )  # an A6W6 checkpoint resumed under A6W4: the continuation is not the run saved
    assert "different precision" in caplog.text and "mxfp6_fprop_weight" in caplog.text
    caplog.clear()
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4")
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(
            dict(a6w6)
        )  # a checkpoint saved before the key existed resumes silently under the default
    assert "different precision" not in caplog.text
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(dict(a6w4))
    assert "different precision" in caplog.text


def test_mlperf_disclosure_accounts_for_the_key_and_the_lowest_precision_is_mxfp4():
    from primus.backends.diffusion.diffusers.mlperf import logging as ml

    assert "mxfp6_fprop_weight" in ml.UNDERSTOOD_KEYS[SECTION]
    ml.check_understood(
        {SECTION: {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_fprop_weight": "mxfp4"}}
    )
    # the A6W4 forward alone makes it mxfp4: the disclosure does not depend on the MXFP4-backward requirement
    assert ml.derived_precisions("mxfp6", "flash", True, "float32", "mxfp6", "mxfp4")["linear"] == "mxfp4"
    assert ml.derived_precisions("mxfp6", "flash", True, "float32", "mxfp4", "mxfp4")["linear"] == "mxfp4"


# ---------------------------------------------------------------- the real Turbo, where it has the field
def test_real_turbo_accepts_the_mapped_config():
    """Runs only where an importable Primus-Turbo has ``Float6QuantConfig.fprop_weight_format`` (a Turbo with the A6W4 forward):
    its own validation accepts the config Primus builds and refuses the combinations Primus refuses first."""
    try:
        from primus_turbo.pytorch.core import low_precision as lp
    except Exception as exc:  # no Turbo, or one that needs a GPU to import
        pytest.skip(f"primus_turbo not importable here: {exc}")
    cfg_cls = getattr(lp, "Float6QuantConfig", None)
    if cfg_cls is None or "fprop_weight_format" not in {f.name for f in dataclasses.fields(cfg_cls)}:
        pytest.skip("this Primus-Turbo has no Float6QuantConfig.fprop_weight_format")
    from primus.backends.diffusion.diffusers import options

    options.reset_for_tests()
    try:
        options.load({SECTION: A6W4})
        cfg = turbo.fp6_config(prec.Precision.from_options())
        assert cfg.fprop_weight_format == lp.Format.E2M1_X2
        assert cfg.dgrad_format == cfg.wgrad_format == lp.Format.E2M1_X2
        with pytest.raises(ValueError):  # Turbo's own rule: A6W4 needs the MXFP4 backward
            cfg_cls(fprop_weight_format=lp.Format.E2M1_X2)
    finally:
        options.reset_for_tests()
