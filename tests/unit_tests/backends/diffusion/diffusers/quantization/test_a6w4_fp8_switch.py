###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``fprop_switch_step`` with the A6W4 forward: from step N the ``mxfp6`` linears run Turbo's tensorwise FP8 forward with the A6W4
MXFP4 backward (``gemm_fp8`` with ``Float8QuantConfig(TENSORWISE, strategy, E2M1_X2, E2M1_X2)``), with delayed scales held in one
Turbo ``DelayedScalingStateOnUse`` per linear.

Covered: the option rules and each refusal (naming the key), the config mapping, the swap (what a run without the switch
keeps unchanged), the forward routing and the ``gemm_fp8`` call, the schedule (step N, resume, rollback, state lifetime, reset
after a weight load), the sharding refusal at setup, the setup check, and the checkpoint state. A last test builds the config and
the state with the real Primus-Turbo when it imports (skipped otherwise).

Primus-Turbo is replaced by the fake ``primus_turbo`` package of ``test_mxfp6_precision`` plus ``Float8QuantConfig``,
``ScalingStrategy``, ``DelayedScalingStateOnUse``, ``preserve_scaling_states`` and ``ops.gemm_fp8``; nothing here computes a quantized GEMM
(that is for a GPU comparison of the op and of this wiring against the native recipe). Evaluation after the switch is in
``test_a6w4_fp8_eval_scope.py``.
"""

import contextlib
import dataclasses
import enum
import logging
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from primus.backends.diffusion.diffusers.quantization.hook import (  # noqa: E402
    apply_precision,
)
from primus.backends.diffusion.diffusers.quantization.schedule import (  # noqa: E402
    FpropSwitchSchedule,
)
from primus.backends.diffusion.diffusers.quantization.swap import MARK  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)

SECTION = "primus_diffusion_precision"
A6W4 = dict(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_fprop_weight="mxfp4")
SWITCH = dict(A6W4, fprop_switch_step=3)
Format = mx.Format


class ScalingGranularity(enum.Enum):
    TENSORWISE = 1
    MX_BLOCKWISE = 2


class ScalingStrategy(enum.Enum):
    DYNAMIC = 1
    DELAYED = 2


@dataclasses.dataclass
class Float8QuantConfig:
    granularity: ScalingGranularity = ScalingGranularity.TENSORWISE
    strategy: ScalingStrategy = ScalingStrategy.DYNAMIC
    dgrad_format: Format = Format.E2M3
    wgrad_format: Format = Format.E2M3


class DelayedScalingStateOnUse:
    """The surface of Turbo's state the wiring uses: the config and device it was made for, ``reset()``, the scale and ready flags a
    forward writes, and ``snapshot()`` / ``restore()`` (in place, like Turbo's)."""

    made = []

    def __init__(self, config, device):
        self.config, self.device, self.resets = config, torch.device(device), 0
        self.scale_inv = tuple(torch.ones((), device=self.device) for _ in range(3))
        self._ready = (False, False, True)
        DelayedScalingStateOnUse.made.append(self)

    @property
    def ready(self):
        return all(self._ready)

    def reset(self):
        self.resets += 1
        for t in self.scale_inv:
            t.fill_(1.0)
        self._ready = (False, False, True)

    def snapshot(self):
        return tuple(t.clone() for t in self.scale_inv), self._ready

    def restore(self, snapshot):
        for t, saved in zip(self.scale_inv, snapshot[0]):
            t.copy_(saved)
        self._ready = snapshot[1]


preserve_calls = []


@contextlib.contextmanager
def preserve_scaling_states(states):
    """Turbo's contract: run the block, then put every scale and flag back to what it was on entry, also on an exception."""
    held = [states] if isinstance(states, DelayedScalingStateOnUse) else list(states)
    preserve_calls.append(len(held))
    snapshots = [s.snapshot() for s in held]
    try:
        yield
    finally:
        for s, snap in zip(held, snapshots):
            s.restore(snap)


fp8_calls = []


def gemm_fp8(a, b, trans_a=False, trans_b=True, out_dtype=None, config=None, scaling_state=None):
    fp8_calls.append(
        dict(
            a=tuple(a.shape),
            b=tuple(b.shape),
            trans=(trans_a, trans_b),
            dtype=out_dtype,
            config=config,
            state=scaling_state,
        )
    )
    out = torch.zeros(a.shape[0], b.shape[0], dtype=out_dtype, device=a.device)
    return out + a.sum().to(out_dtype) * 0 if a.requires_grad else out


def gemm_fp8_without_state(a, b, trans_a=False, trans_b=True, out_dtype=None, config=None):
    """A Turbo whose ``gemm_fp8`` has no ``scaling_state`` kwarg: the same op, a signature without it."""
    return gemm_fp8(a, b, trans_a, trans_b, out_dtype, config)


def install(
    monkeypatch,
    with_state=True,
    with_gemm=True,
    with_strategy=True,
    state_kwarg=True,
    with_preserve=True,
    **kw,
):
    """The fake Turbo of ``test_mxfp6_precision`` (A6W4 field on) with the FP8 pieces of the switch."""
    lp = mx.install_fake_turbo(monkeypatch, with_fprop_weight=True, **kw)
    lp.Float8QuantConfig, lp.ScalingGranularity = Float8QuantConfig, ScalingGranularity
    if with_strategy:
        lp.ScalingStrategy = ScalingStrategy
    core, ops = sys.modules["primus_turbo.pytorch.core"], sys.modules["primus_turbo.pytorch.ops"]
    if with_state:
        core.DelayedScalingStateOnUse = DelayedScalingStateOnUse
    if with_preserve:
        core.preserve_scaling_states = preserve_scaling_states
    if with_gemm:
        ops.gemm_fp8 = gemm_fp8 if state_kwarg else gemm_fp8_without_state
    fp8_calls.clear()
    preserve_calls.clear()
    DelayedScalingStateOnUse.made.clear()
    return lp


class FlatModel(nn.Module):
    """Two A6W4-shaped linears and one that stays bf16, with the swap's own labels (``hook.apply_precision``)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(1024, 512)
        self.b = nn.Linear(1024, 256)
        self.small = nn.Linear(64, 64)


def swapped(monkeypatch, **opts):
    """``FlatModel`` converted by the real ``TurboBackend.fp6`` converter over the fake Turbo, wrapped for the schedule."""
    from primus.backends.diffusion.diffusers.interface import (
        Capabilities,
        PrimusDiffusionModel,
        QuantFilters,
    )
    from primus.backends.diffusion.diffusers.quantization.swap import (  # noqa: F401
        MARK as _m,
    )

    class _Model(PrimusDiffusionModel, FlatModel):
        capabilities = Capabilities(
            fp8=True, mx=True
        )  # the switched forward runs FP8 kernels: the model must declare fp8

        def quant_filters(self):
            return QuantFilters()

    install(monkeypatch)
    mx.load(**opts)
    model = _Model()
    p = prec.Precision.from_options()
    apply_precision(model, p, turbo.TurboBackend())
    return model


def labelled(model):
    return [n for n, m in model.named_modules() if getattr(m, MARK, None) == "mxfp6"]


def trainer_for(model, step=0):
    return SimpleNamespace(step=step, engine=SimpleNamespace(module=model))


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


# ---------------------------------------------------------------- option rules
def test_default_scaling_is_delayed_and_the_key_is_declared():
    from primus.backends.diffusion.diffusers import options

    assert prec.FPROP_SWITCH_SCALINGS == ("delayed", "dynamic")
    p = mx.precision(**SWITCH)
    assert p.fprop_switch_scaling == "delayed" and p.a6w4_fp8_switch and p.a6w4_forward
    assert (
        mx.precision(**SWITCH, fprop_switch_scaling="delayed") == p
    )  # the explicit default equals the absent key
    assert mx.precision(**SWITCH, fprop_switch_scaling="dynamic").fprop_switch_scaling == "dynamic"
    mx.load(**SWITCH, fprop_switch_scalin="dynamic")
    with pytest.raises(ValueError, match="fprop_switch_scalin"):
        options.validate()


def test_the_prequantized_gather_is_accepted_with_the_switch():
    """The gather follows the switch (A6W4 payloads before step N, FP8 ones after): the option is no longer refused, with the one-pass
    copy-out at its default or set to true."""
    p = mx.precision(**SWITCH, mxfp6_prequant_gather=True)
    assert p.a6w4_fp8_switch and p.mxfp6_prequant_gather and p.mxfp6_prequant_gather_one_pass_copy_out
    assert mx.precision(
        **SWITCH, mxfp6_prequant_gather=True, mxfp6_prequant_gather_one_pass_copy_out=True
    ).mxfp6_prequant_gather_one_pass_copy_out
    # without the switch the one-pass key stays a free choice of the gather
    assert not mx.precision(
        **A6W4, mxfp6_prequant_gather=True, mxfp6_prequant_gather_one_pass_copy_out=False
    ).mxfp6_prequant_gather_one_pass_copy_out


def test_switch_off_is_not_an_a6w4_switch():
    assert not mx.precision(**A6W4).a6w4_fp8_switch and mx.precision(**A6W4).a6w4_forward
    assert not mx.precision(linear="mxfp6", mxfp6_backward="mxfp4", fprop_switch_step=0).a6w4_fp8_switch
    # an A6W6 forward has nothing to switch: the step key alone is refused (no mxfp4 linear, no A6W4 forward)
    mx.load(linear="mxfp6", mxfp6_backward="mxfp4", fprop_switch_step=3)
    with pytest.raises(ValueError, match="no linear runs mxfp4"):
        prec.Precision.from_options()


@pytest.mark.parametrize(
    "opts, match",
    [
        # no bf16 forward with an MXFP4 backward
        (dict(SWITCH, fprop_after_switch="bf16"), r"fprop_after_switch: fp8 \(got bf16"),
        # the FP8 payloads of the gather exist only as the uint8 ones of Turbo's one-pass copy-out
        (
            dict(SWITCH, mxfp6_prequant_gather=True, mxfp6_prequant_gather_one_pass_copy_out=False),
            "uint8 ones of Turbo's one-pass copy-out",
        ),
        # a scaling without an A6W4 switch would be ignored
        (
            dict(
                linear="mxfp4",
                mxfp4_backward="fp8",
                fprop_switch_step=3,
                mxfp4_preshuffle=False,
                fprop_switch_scaling="delayed",
            ),
            "no linear runs the A6W4",
        ),
        (dict(A6W4, fprop_switch_scaling="delayed"), "fprop_switch_step is 0"),
        (dict(SWITCH, fprop_switch_scaling="static"), "invalid"),
    ],
)
def test_refusals_name_the_key(opts, match):
    mx.load(**opts)
    with pytest.raises(ValueError, match=match) as exc:
        prec.Precision.from_options()
    assert f"{SECTION}.fprop_" in str(exc.value) or f"{SECTION}.mxfp6" in str(exc.value)


def test_a6w4_forward_rules_still_apply_with_the_switch():
    mx.load(linear="mxfp6", mxfp6_fprop_weight="mxfp4", fprop_switch_step=3)  # no MXFP4 backward
    with pytest.raises(ValueError, match=r"mxfp6_backward: mxfp4 \(got mxfp6\)"):
        prec.Precision.from_options()


def test_the_mxfp4_linear_switch_rule_is_unchanged():
    mx.load(linear="mxfp4", fprop_switch_step=5)  # an MXFP4 linear keeps its backward: still refused
    with pytest.raises(ValueError, match="tensorwise fp8 or bf16"):
        prec.Precision.from_options()
    # with an MXFP4 linear next to the A6W4 ones the old rule still holds for it
    mx.load(
        linear="mxfp4",
        groups={"text": "mxfp6"},
        mxfp6_backward="mxfp4",
        mxfp6_fprop_weight="mxfp4",
        fprop_switch_step=3,
    )
    with pytest.raises(ValueError, match="tensorwise fp8 or bf16"):
        prec.Precision.from_options()


# ---------------------------------------------------------------- the config handed to Turbo
@pytest.mark.parametrize("scaling", ["delayed", "dynamic"])
def test_config_is_tensorwise_with_an_mxfp4_backward(monkeypatch, scaling):
    install(monkeypatch)
    cfg = turbo.fp8_switch_config(mx.precision(**SWITCH, fprop_switch_scaling=scaling))
    assert cfg == Float8QuantConfig(
        granularity=ScalingGranularity.TENSORWISE,
        strategy=getattr(ScalingStrategy, scaling.upper()),
        dgrad_format=Format.E2M1_X2,
        wgrad_format=Format.E2M1_X2,
    )


def test_converter_gives_every_linear_the_switch_config_and_a_run_without_it_nothing(monkeypatch):
    install(monkeypatch)
    lin, plain = nn.Linear(1024, 256), nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**SWITCH))(lin)
    turbo.TurboBackend().fp6(mx.precision(**A6W4))(plain)
    assert type(lin) is type(plain) is turbo.Float6Linear
    assert lin.fp8_config == turbo.fp8_switch_config(mx.precision(**SWITCH)) and lin.config == plain.config
    # the default path sets nothing new on the instance: the class defaults stand
    assert set(vars(plain)) == set(vars(nn.Linear(1024, 256))) | {"config"}
    assert plain.fp8_config is None and plain.fp8_state is None and plain.fprop_override is None


def test_switch_run_changes_no_forward_config(monkeypatch):
    """The config of steps 0 .. N-1 is the one the same run without the switch has."""
    install(monkeypatch)
    a, b = nn.Linear(1024, 256), nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**A6W4))(a)
    turbo.TurboBackend().fp6(mx.precision(**SWITCH))(b)
    assert a.config == b.config


# ---------------------------------------------------------------- forward routing
def _a6w4_linear(monkeypatch, scaling="delayed", bias=True):
    install(monkeypatch)
    lin = nn.Linear(1024, 512, bias=bias)
    turbo.TurboBackend().fp6(mx.precision(**SWITCH, fprop_switch_scaling=scaling))(lin)
    return lin


def test_forward_before_the_switch_is_gemm_fp6_only(monkeypatch):
    lin = _a6w4_linear(monkeypatch)
    lin(torch.zeros(2, 100, 1024))
    assert len(mx.calls) == 1 and not fp8_calls


def test_forward_after_the_switch_is_one_gemm_fp8_with_the_config_and_the_state(monkeypatch):
    lin = _a6w4_linear(monkeypatch)
    lin.fp8_state = DelayedScalingStateOnUse(lin.fp8_config, device="cpu")
    lin.fprop_override = "fp8"
    x = torch.ones(3, 100, 1024)
    out = lin(x)
    assert out.shape == (3, 100, 512) and not mx.calls  # no gemm_fp6 after the switch
    (call,) = fp8_calls
    # no token padding in Primus: Turbo's op pads to 256 and slices (a_shape is the 300 tokens)
    assert call["a"] == (300, 1024) and call["b"] == (512, 1024) and call["trans"] == (False, True)
    assert (
        call["config"] is lin.fp8_config and call["state"] is lin.fp8_state and call["dtype"] == torch.float32
    )
    assert torch.equal(out, torch.zeros(3, 100, 512) + lin.bias)  # the bias is added outside the GEMM
    # forward_without_bias (fused_qk_norm_rope): same op, no bias
    fp8_calls.clear()
    assert torch.equal(lin.forward_without_bias(x), torch.zeros(3, 100, 512)) and len(fp8_calls) == 1


def test_dynamic_scaling_passes_no_state(monkeypatch):
    lin = _a6w4_linear(monkeypatch, scaling="dynamic")
    lin.fprop_override = "fp8"
    lin(torch.zeros(4, 1024))
    ((call,),) = [fp8_calls]
    assert call["state"] is None and call["config"].strategy == ScalingStrategy.DYNAMIC


def test_delayed_without_a_state_raises_and_never_calls_turbo(monkeypatch):
    lin = _a6w4_linear(monkeypatch)
    lin.fprop_override = "fp8"
    with pytest.raises(RuntimeError, match="no scaling state"):
        lin(torch.zeros(4, 1024))
    assert not fp8_calls


def test_a_linear_with_no_switch_config_raises_when_switched(monkeypatch):
    install(monkeypatch)
    lin = nn.Linear(1024, 256)
    turbo.TurboBackend().fp6(mx.precision(**A6W4))(lin)  # converted without the switch
    lin.fprop_override = "fp8"
    with pytest.raises(RuntimeError, match="no fp8_config"):
        lin(torch.zeros(4, 1024))
    assert not fp8_calls


def test_single_token_guard_runs_f_linear_and_leaves_the_state_alone(monkeypatch):
    lin = _a6w4_linear(monkeypatch)
    lin.fp8_state = DelayedScalingStateOnUse(lin.fp8_config, device="cpu")
    lin.fprop_override = "fp8"
    x = torch.randn(1, 1024)
    assert torch.allclose(lin(x), torch.nn.functional.linear(x, lin.weight, lin.bias), atol=1e-6)
    assert not fp8_calls and not mx.calls


def test_eval_bf16_wins_over_the_switch(monkeypatch):
    lin = _a6w4_linear(monkeypatch)
    lin.fprop_override, lin.eval_bf16 = "fp8", True
    lin.eval()
    x = torch.randn(4, 1024)
    assert torch.equal(lin(x), nn.Linear.forward(lin, x)) and not fp8_calls and not mx.calls


def test_backward_runs_through_the_op(monkeypatch):
    lin = _a6w4_linear(monkeypatch)
    lin.fp8_state = DelayedScalingStateOnUse(lin.fp8_config, device="cpu")
    lin.fprop_override = "fp8"
    x = torch.randn(4, 1024, requires_grad=True)
    lin(x).sum().backward()
    assert x.grad is not None and len(fp8_calls) == 1


# ---------------------------------------------------------------- schedule: step N, states, reset
def test_the_swap_labels_the_a6w4_linears_and_gives_them_the_switch_config(monkeypatch):
    model = swapped(monkeypatch, **SWITCH)
    names = labelled(model)
    assert sorted(names) == ["a", "b"]
    assert all(model.get_submodule(n).fp8_config is not None for n in names)
    assert type(model.small) is nn.Linear  # not eligible: untouched


def test_switch_at_step_n_flips_only_the_a6w4_linears(monkeypatch):
    model = swapped(monkeypatch, **SWITCH)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)
    for step in range(3):  # steps 0 .. 2: the A6W4 forward
        sched.on_step_begin(trainer, step)
        assert model.a.fprop_override is None and model.b.fprop_override is None and not sched.switched, step
    sched.on_step_begin(trainer, 3)  # the fourth step is the first FP8 one
    assert (model.a.fprop_override, model.b.fprop_override) == ("fp8", "fp8") and sched.switched
    assert model.small.__dict__.get("fprop_override") is None
    sched.on_train_end(trainer)
    assert (
        model.a.fprop_override is None and model.a.fp8_state is None
    )  # the model leaves the run as it entered it


def test_a_linear_that_is_not_switched_holds_no_override_attribute(monkeypatch):
    """Before the switch step, after a rollback to it and after the run, a linear holds no ``fprop_override`` instance attribute (the
    class attribute is ``None``): Dynamo guards the compiled graphs of those steps on the absence, and a written ``None`` would fail the
    guards and recompile every block class (``precompile_scope`` restores it the same way). The recompile count under ``fullgraph``
    on a GPU is not run here."""
    model = swapped(monkeypatch, **SWITCH)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    linears = [model.a, model.b]

    def held():
        return ["fprop_override" in m.__dict__ for m in linears]

    sched.on_train_begin(trainer)
    assert held() == [False, False]
    sched.on_step_begin(trainer, 3)
    assert held() == [True, True] and sched.switched
    sched.on_step_begin(trainer, 2)  # a rollback to before the switch
    assert held() == [False, False] and not sched.switched
    assert [m.fprop_override for m in linears] == [None, None]
    sched.on_step_begin(trainer, 3)
    sched.on_train_end(trainer)
    assert held() == [False, False] and [m.fprop_override for m in linears] == [None, None]


def test_a_compiled_graph_of_the_steps_before_the_switch_survives_a_rollback_to_them(monkeypatch):
    """The guard of a compiled forward on the override holds again after the schedule clears it: one graph per forward (before and from
    the switch), not a third one after a rollback (an eager-backend graph count; the compiled Flux blocks on a GPU are not run here).
    """
    model = swapped(monkeypatch, **SWITCH)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    linear, graphs = model.a, []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    @torch.compile(backend=backend, fullgraph=True)
    def forward(x):
        return x * 2 if linear.fprop_override == "fp8" else x + 1

    torch._dynamo.reset()
    x = torch.zeros(2)
    sched.on_train_begin(trainer)
    for step in (0, 1, 3, 4, 2, 0, 3):  # the run, a rollback to before the switch, and forward again
        sched.on_step_begin(trainer, step)
        forward(x)
    assert len(graphs) == 2
    torch._dynamo.reset()


def test_one_state_per_site_on_the_weight_device_made_before_the_first_step(monkeypatch):
    model = swapped(monkeypatch, **SWITCH)
    DelayedScalingStateOnUse.made.clear()  # the swap's setup check made its own scratch state
    sched = FpropSwitchSchedule()
    sched.on_train_begin(trainer_for(model))
    sa, sb = model.a.fp8_state, model.b.fp8_state
    assert (
        isinstance(sa, DelayedScalingStateOnUse) and isinstance(sb, DelayedScalingStateOnUse) and sa is not sb
    )
    assert sa.config is model.a.fp8_config and sa.device == model.a.weight.device
    assert len(DelayedScalingStateOnUse.made) == 2  # one per site, not one per call
    # plain attributes: not buffers, not parameters, not in the state_dict
    assert "fp8_state" not in dict(model.a.named_buffers()) and "fp8_state" not in model.a.state_dict()
    assert set(model.state_dict()) == {
        "a.weight",
        "a.bias",
        "b.weight",
        "b.bias",
        "small.weight",
        "small.bias",
    }
    sched.on_step_begin(trainer_for(model), 3)
    assert model.a.fp8_state is sa  # the flip does not replace it


def test_dynamic_scaling_makes_no_state(monkeypatch):
    model = swapped(monkeypatch, **SWITCH, fprop_switch_scaling="dynamic")
    FpropSwitchSchedule().on_train_begin(trainer_for(model))
    assert model.a.fp8_state is None and not DelayedScalingStateOnUse.made


def test_reset_states_resets_every_state_in_place(monkeypatch):
    model = swapped(monkeypatch, **SWITCH)
    DelayedScalingStateOnUse.made.clear()  # the swap's setup check made its own scratch state
    sched = FpropSwitchSchedule()
    sched.on_train_begin(trainer_for(model))
    sa, sb = model.a.fp8_state, model.b.fp8_state
    sched.reset_states()
    assert (sa.resets, sb.resets) == (1, 1) and model.a.fp8_state is sa  # the same object, reset
    sched.on_train_end(trainer_for(model))
    sched.reset_states()  # no model any more: nothing to do
    assert (sa.resets, sb.resets) == (1, 1)


FLUX = "primus_diffusion_flux"


def _fused_options(**fused):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(SWITCH), FLUX: fused})


def test_the_fused_mlp_keys_are_logged_active_before_the_switch_and_inactive_from_it(monkeypatch):
    """The fused keys the run has on are named at train begin and at the flip: on up to the switch step, off from it (the MLP unfused, in FP8)."""
    from primus.backends.diffusion.diffusers.quantization import schedule as sched_mod

    logs = []
    monkeypatch.setattr(sched_mod, "_log", logs.append)
    model = swapped(monkeypatch, **SWITCH)
    _fused_options(fused_mlp=True, fused_single_mlp=True, fused_linear1=True, fused_gated_residual=True)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)
    active = [m for m in logs if "fused MLP keys" in m]
    assert active == [
        "[precision] step 0: fused MLP keys active (fused_mlp, fused_single_mlp, fused_linear1): they turn off at step 3, "
        "where the MLP runs unfused, in FP8"
    ]  # the riders are not listed: they stop with the fused MLP
    for step in (0, 1, 2):
        sched.on_step_begin(trainer, step)
    assert len([m for m in logs if "fused MLP keys" in m]) == 1  # nothing to say while nothing changes
    sched.on_step_begin(trainer, 3)
    assert [m for m in logs if "fused MLP keys" in m][-1] == (
        "[precision] step 3: fused MLP keys inactive (fused_mlp, fused_single_mlp, fused_linear1): the MLP runs unfused, in FP8"
    )
    sched.on_step_begin(trainer, 4)
    assert len([m for m in logs if "fused MLP keys" in m]) == 2
    sched.on_step_begin(trainer, 1)  # a rollback to before the switch: active again
    assert "fused MLP keys active" in [m for m in logs if "fused MLP keys" in m][-1]
    sched.on_train_end(trainer)


def test_a_run_that_starts_switched_logs_the_fused_keys_inactive(monkeypatch):
    from primus.backends.diffusion.diffusers.quantization import schedule as sched_mod

    logs = []
    monkeypatch.setattr(sched_mod, "_log", logs.append)
    model = swapped(monkeypatch, **SWITCH)
    _fused_options(fused_single_mlp=True)
    FpropSwitchSchedule().on_train_begin(trainer_for(model, 5))
    fused = [m for m in logs if "fused MLP keys" in m]
    assert fused == [
        "[precision] step 5: fused MLP keys inactive (fused_single_mlp): the MLP runs unfused, in FP8"
    ]


def test_no_fused_key_log_without_a_fused_key_or_without_the_a6w4_switch(monkeypatch):
    from primus.backends.diffusion.diffusers.quantization import schedule as sched_mod

    logs = []
    monkeypatch.setattr(sched_mod, "_log", logs.append)
    model = swapped(monkeypatch, **SWITCH)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)  # the key set has no fused MLP key
    sched.on_step_begin(trainer, 3)
    assert not [m for m in logs if "fused MLP keys" in m]
    sched.on_train_end(trainer)
    logs.clear()
    from primus.backends.diffusion.diffusers import options

    options.load(
        {SECTION: dict(A6W4), FLUX: {"fused_mlp": True}}
    )  # fused keys, no switch: they stay on for the whole run
    sched.on_train_begin(trainer)
    assert not [m for m in logs if "fused MLP keys" in m] and sched._fused_on == []


def test_precompile_scope_runs_the_switched_forward_and_puts_everything_back(monkeypatch):
    model = swapped(monkeypatch, **SWITCH)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)
    sa, sb = model.a.fp8_state, model.b.fp8_state
    fp8_calls.clear()  # the setup checks made their own
    with sched.precompile_scope(trainer) as active:
        assert active is True
        assert (model.a.fprop_override, model.b.fprop_override) == ("fp8", "fp8")
        assert model.small.__dict__.get("fprop_override") is None
        assert not sched.switched  # the step state of the schedule is not the scope's
        model.a(torch.zeros(4, 1024))
        assert len(fp8_calls) == 1 and fp8_calls[0]["state"] is sa
    assert (model.a.fprop_override, model.b.fprop_override) == (None, None)
    assert (sa.resets, sb.resets) == (1, 1) and model.a.fp8_state is sa and model.b.fp8_state is sb
    # the run goes on as if the scope had not been: the flip is at the switch step, as before
    for step in range(3):
        sched.on_step_begin(trainer, step)
        assert model.a.fprop_override is None
    sched.on_step_begin(trainer, 3)
    assert model.a.fprop_override == "fp8" and sched.switched
    sched.on_train_end(trainer)


def test_precompile_scope_puts_everything_back_when_the_pass_raises(monkeypatch):
    model = swapped(monkeypatch, **SWITCH)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)
    state = model.a.fp8_state
    with pytest.raises(ValueError, match="in the pass"):
        with sched.precompile_scope(trainer):
            raise ValueError("in the pass")
    assert model.a.fprop_override is None and model.b.fprop_override is None and state.resets == 1


def test_precompile_scope_does_nothing_without_the_switch_or_once_switched_or_before_the_run(monkeypatch):
    # no switch: the schedule holds no module
    model = swapped(monkeypatch, **A6W4)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)
    with sched.precompile_scope(trainer) as active:
        assert active is False
    # a run that is already switched (a resume at or after the step): its graphs are the switched ones already
    model = swapped(monkeypatch, **SWITCH)
    sched, trainer = FpropSwitchSchedule(), trainer_for(model, 4)
    sched.on_train_begin(trainer)
    state = model.a.fp8_state
    with sched.precompile_scope(trainer) as active:
        assert active is False and model.a.fprop_override == "fp8"
    assert model.a.fprop_override == "fp8" and state.resets == 0
    # before train begin there is no model
    with FpropSwitchSchedule().precompile_scope(None) as active:
        assert active is False


def test_a_dynamic_scaling_scope_has_no_state_to_reset(monkeypatch):
    model = swapped(monkeypatch, **SWITCH, fprop_switch_scaling="dynamic")
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)
    with sched.precompile_scope(trainer) as active:
        assert active is True and model.a.fprop_override == "fp8"
    assert model.a.fprop_override is None and model.a.fp8_state is None


def test_resume_and_rollback_apply_the_state_of_the_restored_step(monkeypatch):
    model = swapped(monkeypatch, **SWITCH)
    for step, switched in ((0, False), (2, False), (3, True), (9, True)):
        sched = FpropSwitchSchedule()  # a fresh process after a restart
        sched.on_train_begin(trainer_for(model, step))
        assert (model.a.fprop_override == "fp8") is switched and sched.switched is switched, step
        assert model.a.fp8_state is not None  # a state exists whenever the switch is configured
    sched, trainer = FpropSwitchSchedule(), trainer_for(model, 7)
    sched.on_train_begin(trainer)
    sched.on_step_begin(trainer, 2)  # a rollback to before the switch
    assert model.a.fprop_override is None


def test_provider_resets_the_states_after_a_weight_load_and_round_trips_the_key(monkeypatch, caplog):
    components.load_all()
    provider = extension_points.state_providers["precision"]
    sched = next(c for c in extension_points.step_callbacks if isinstance(c, FpropSwitchSchedule))
    model = swapped(monkeypatch, **SWITCH)
    trainer = trainer_for(model)
    sched.on_train_begin(trainer)
    sched.on_step_begin(trainer, 2)
    saved = provider.state_dict()
    assert saved["fprop_switched"] is True and saved["fprop_switch_step"] == 3
    assert (
        "fprop_switch_scaling" not in saved
    )  # recorded only off its default: a default run's state is what it was
    states = (model.a.fp8_state, model.b.fp8_state)
    caplog.clear()
    with caplog.at_level(logging.WARNING):  # a resume: weights were loaded, then the provider state
        provider.load_state_dict(saved)
    assert [s.resets for s in states] == [1, 1] and not caplog.records
    # a rollback loads again: reset again
    provider.load_state_dict(saved)
    assert [s.resets for s in states] == [2, 2]
    # a checkpoint of a run with the other scaling is a different recipe: warned, not refused
    mx.load(**SWITCH, fprop_switch_scaling="dynamic")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        provider.load_state_dict(saved)  # `saved` is a delayed run (the key is absent): loads, then warns
    assert any(
        "different precision" in r.getMessage() and "fprop_switch_scaling" in r.getMessage()
        for r in caplog.records
    )
    assert provider.state_dict()["fprop_switch_scaling"] == "dynamic"
    mx.load(**SWITCH)
    sched.on_train_end(trainer)


def test_provider_load_without_a_model_resets_nothing_and_does_not_fail(monkeypatch):
    components.load_all()
    provider = extension_points.state_providers["precision"]
    install(monkeypatch)
    mx.load(**A6W4)
    provider.load_state_dict(provider.state_dict())  # a run without the switch: the schedule holds no modules


# ---------------------------------------------------------------- setup: sharding
@pytest.mark.parametrize("sharding", ["zero3", "zero2"])
def test_fsdp2_shardings_are_accepted(sharding):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(SWITCH), "primus_diffusion_parallel": {"sharding": sharding}})
    FpropSwitchSchedule().on_setup(None)
    options.load({SECTION: dict(SWITCH)})  # unset sharding is zero3
    FpropSwitchSchedule().on_setup(None)


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_other_shardings_are_refused_at_setup_naming_the_key(sharding):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(SWITCH), "primus_diffusion_parallel": {"sharding": sharding}})
    with pytest.raises(ValueError, match=rf"fprop_switch_step.*zero3 or zero2.*got {sharding}"):
        FpropSwitchSchedule().on_setup(None)


def test_activation_checkpointing_is_refused_with_delayed_scales_only():
    from primus.backends.diffusion.diffusers import options

    ac = {"sharding": "zero3", "activation_checkpointing": True}
    options.load({SECTION: dict(SWITCH), "primus_diffusion_parallel": ac})
    with pytest.raises(
        ValueError, match=r"fprop_switch_scaling: delayed needs .*activation_checkpointing: false"
    ):
        FpropSwitchSchedule().on_setup(None)
    # dynamic scales hold no state to advance: the recompute is harmless; no checkpointing is the plain case
    options.load({SECTION: dict(SWITCH, fprop_switch_scaling="dynamic"), "primus_diffusion_parallel": ac})
    FpropSwitchSchedule().on_setup(None)
    options.load({SECTION: dict(SWITCH), "primus_diffusion_parallel": {"activation_checkpointing": False}})
    FpropSwitchSchedule().on_setup(None)


def test_dpo_is_refused_with_delayed_scales_only():
    """The DPO reference forward (adapter off) runs the FP8 forward a second time per step through the same states: delayed scales would
    advance twice per step. Dynamic scales hold no state, and another objective has no second forward."""
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(SWITCH), "primus_diffusion_objective": {"name": "dpo"}})
    with pytest.raises(
        ValueError,
        match=r"fprop_switch_scaling: delayed is refused with primus_diffusion_objective\.name: dpo.*use fprop_switch_scaling: dynamic",
    ):
        FpropSwitchSchedule().on_setup(None)
    options.load(
        {SECTION: dict(SWITCH, fprop_switch_scaling="dynamic"), "primus_diffusion_objective": {"name": "dpo"}}
    )
    FpropSwitchSchedule().on_setup(None)
    options.load({SECTION: dict(SWITCH), "primus_diffusion_objective": {"name": "flow_matching"}})
    FpropSwitchSchedule().on_setup(None)


def test_explicit_compile_is_accepted_with_the_switch_whatever_the_scaling():
    """A compiled run covers the switch (the flip is one more compiled entry per block class, made by the warm-up precompile): an
    explicit ``compile.enable: true`` passes the setup check next to ``false``, unset and the policy's own pin.
    """
    from primus.backends.diffusion.diffusers import options

    for scaling in ("delayed", "dynamic"):
        for compile_ in ({"enable": True}, {"enable": False}, {}):
            options.load(
                {
                    SECTION: dict(SWITCH, fprop_switch_scaling=scaling),
                    "primus_diffusion_compile": compile_,
                }
            )
            FpropSwitchSchedule().on_setup(None)
    options.load({SECTION: dict(SWITCH)})
    options.inject("primus_diffusion_compile.enable", True)  # what the policy writes
    FpropSwitchSchedule().on_setup(None)


def test_validation_sampling_is_accepted_with_delayed_scales_whatever_the_eval_precision():
    """Evaluation takes the scale updates back (``FpropSwitchSchedule.eval_scope``), so validation sampling with the FP8 forward is no setup
    refusal any more."""
    from primus.backends.diffusion.diffusers import options

    par = {"sharding": "zero3"}
    val = {"every_n_steps": 100}
    for opts in (dict(SWITCH), dict(SWITCH, eval_precision="same"), dict(SWITCH, eval_precision="bf16")):
        for scaling in ("delayed", "dynamic"):
            options.load(
                {
                    SECTION: dict(opts, fprop_switch_scaling=scaling),
                    "primus_diffusion_parallel": par,
                    "primus_diffusion_validation": val,
                }
            )
            FpropSwitchSchedule().on_setup(None)


def _trainer_with_sp_size(sp_size):
    """What ``on_setup`` reads of the trainer: the parallelism section of its backend args."""
    return SimpleNamespace(backend_args=SimpleNamespace(sections={"parallelism": {"sp_size": sp_size}}))


def test_context_parallelism_is_refused_at_setup_and_a_single_shard_is_accepted():
    """Each rank's delayed activation scale would come from its own sequence shard under context parallelism, and no run has checked
    that: ``sp_size > 1`` is refused with the switch, ``sp_size: 1`` (or no trainer) is the plain case."""
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(SWITCH), "primus_diffusion_parallel": {"sharding": "zero3"}})
    with pytest.raises(
        ValueError, match=r"fprop_switch_step.*refused with context parallelism.*sp_size 2 > 1"
    ):
        FpropSwitchSchedule().on_setup(_trainer_with_sp_size(2))
    FpropSwitchSchedule().on_setup(_trainer_with_sp_size(1))
    FpropSwitchSchedule().on_setup(None)
    # the same options without the switch run with context parallelism as before
    options.load({SECTION: dict(A6W4), "primus_diffusion_parallel": {"sharding": "zero3"}})
    FpropSwitchSchedule().on_setup(_trainer_with_sp_size(2))


@pytest.mark.parametrize("fp8_format", ["e5m2", "hybrid"])
def test_a_non_default_fp8_format_is_refused_with_the_switch_when_no_linear_runs_fp8(fp8_format):
    """The switched forward is always E4M3 tensorwise, so ``fp8_format`` would be ignored; it is refused unless a ``groups`` entry runs
    ``fp8`` (the format then belongs to that group). The default value is the plain case."""
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(SWITCH, fp8_format=fp8_format)})
    with pytest.raises(ValueError, match=rf"fp8_format: {fp8_format} would be ignored.*always runs E4M3"):
        FpropSwitchSchedule().on_setup(None)
    options.load({SECTION: dict(SWITCH, fp8_format="e4m3")})
    FpropSwitchSchedule().on_setup(None)
    options.load({SECTION: dict(SWITCH, groups={"attn": "fp8"}, fp8_format=fp8_format)})
    FpropSwitchSchedule().on_setup(None)


def test_setup_check_is_silent_without_the_a6w4_switch():
    from primus.backends.diffusion.diffusers import options

    for opts in (
        A6W4,
        dict(linear="mxfp4", mxfp4_backward="fp8", fprop_switch_step=5, mxfp4_preshuffle=False),
    ):
        options.load({SECTION: dict(opts), "primus_diffusion_parallel": {"sharding": "zero1"}})
        FpropSwitchSchedule().on_setup(None)


# ---------------------------------------------------------------- the setup check (TurboBackend.check)
def test_check_runs_the_fp8_op_twice_with_a_scratch_state(monkeypatch):
    install(monkeypatch)
    turbo.TurboBackend().check(mx.precision(**SWITCH))
    assert len(mx.calls) == 1  # the A6W4 gemm_fp6 setup call, as before
    assert len(fp8_calls) == 2
    first, second = fp8_calls
    assert (
        first["a"] == first["b"] == (256, 1024)
        and first["trans"] == (False, True)
        and first["dtype"] == torch.bfloat16
    )
    assert first["state"] is second["state"] and isinstance(first["state"], DelayedScalingStateOnUse)
    assert first["config"].dgrad_format == Format.E2M1_X2
    assert len(DelayedScalingStateOnUse.made) == 1  # a scratch state, not the model's


def test_check_without_the_switch_does_not_touch_the_fp8_op(monkeypatch):
    install(monkeypatch)
    turbo.TurboBackend().check(mx.precision(**A6W4))
    assert not fp8_calls and not DelayedScalingStateOnUse.made


def test_check_dynamic_passes_no_state(monkeypatch):
    install(monkeypatch)
    turbo.TurboBackend().check(mx.precision(**SWITCH, fprop_switch_scaling="dynamic"))
    assert len(fp8_calls) == 2 and all(c["state"] is None for c in fp8_calls)


@pytest.mark.parametrize(
    "kw, lacks",
    [
        (dict(with_state=False), "core.DelayedScalingStateOnUse"),
        (dict(with_gemm=False), "ops.gemm_fp8"),
        (dict(with_strategy=False), "ScalingStrategy.DELAYED"),
        (dict(state_kwarg=False), r"gemm_fp8\(scaling_state=\)"),
        (dict(with_preserve=False), "core.preserve_scaling_states"),
    ],
)
def test_check_refuses_a_turbo_without_a_piece_naming_key_piece_and_version(monkeypatch, kw, lacks):
    install(monkeypatch, version="9.9.9.dev1", **kw)
    with pytest.raises(RuntimeError, match=lacks) as exc:
        turbo.TurboBackend().check(mx.precision(**SWITCH))
    assert f"{SECTION}.fprop_switch_step" in str(exc.value) and "9.9.9.dev1" in str(exc.value)
    assert not fp8_calls


def test_check_refuses_a_float8_config_without_the_backward_formats(monkeypatch):
    lp = install(monkeypatch)
    lp.Float8QuantConfig = dataclasses.make_dataclass(
        "Float8QuantConfig", [("strategy", ScalingStrategy, ScalingStrategy.DYNAMIC)]
    )
    with pytest.raises(RuntimeError, match=r"Float8QuantConfig.dgrad_format, Float8QuantConfig.wgrad_format"):
        turbo.TurboBackend().check(mx.precision(**SWITCH))


def test_dynamic_scaling_needs_no_state_class_or_kwarg(monkeypatch):
    install(monkeypatch, with_state=False, state_kwarg=False, with_preserve=False)
    turbo.TurboBackend().check(mx.precision(**SWITCH, fprop_switch_scaling="dynamic"))


def test_check_wraps_a_failing_setup_call(monkeypatch):
    install(monkeypatch)

    def refuse(a, b, trans_a=False, trans_b=True, out_dtype=None, config=None, scaling_state=None):
        raise ValueError("DELAYED with an FP8 backward")

    sys.modules["primus_turbo.pytorch.ops"].gemm_fp8 = refuse
    with pytest.raises(RuntimeError, match=r"two setup calls of the FP8 forward failed: DELAYED"):
        turbo.TurboBackend().check(mx.precision(**SWITCH))


def test_a_wrapper_taking_kwargs_passes_the_feature_check_and_is_called_at_setup(monkeypatch):
    """A decorated ``gemm_fp8(*a, **kw)`` hides ``scaling_state`` from ``inspect``: the two setup calls hand it the state and decide."""
    install(monkeypatch)
    seen = []

    def wrapper(*a, **kw):
        seen.append(kw.get("scaling_state"))
        return gemm_fp8(*a, **kw)

    sys.modules["primus_turbo.pytorch.ops"].gemm_fp8 = wrapper
    turbo.TurboBackend().check(mx.precision(**SWITCH))
    assert len(seen) == 2 and seen[0] is seen[1] and isinstance(seen[0], DelayedScalingStateOnUse)


def test_a_model_without_the_fp8_capability_refuses_the_switch(monkeypatch):
    from primus.backends.diffusion.diffusers.interface import (
        Capabilities,
        PrimusDiffusionModel,
        QuantFilters,
    )

    class _MxOnly(PrimusDiffusionModel, FlatModel):
        capabilities = Capabilities(mx=True)

        def quant_filters(self):
            return QuantFilters()

    install(monkeypatch)
    mx.load(**SWITCH)
    with pytest.raises(ValueError, match="needs capabilities.fp8=True"):
        apply_precision(_MxOnly(), prec.Precision.from_options(), turbo.TurboBackend())


# ---------------------------------------------------------------- the real Primus-Turbo, when it imports
def test_real_turbo_config_and_state_round_trip():
    """The config and the state the wiring builds, with the real classes (no GEMM): skipped where Turbo does not import."""
    try:
        from primus_turbo.pytorch.core import DelayedScalingStateOnUse as Real
        from primus_turbo.pytorch.core.low_precision import Float8QuantConfig as RealCfg
        from primus_turbo.pytorch.core.low_precision import Format as RealFormat
        from primus_turbo.pytorch.core.low_precision import (
            ScalingGranularity as RealGran,
        )
        from primus_turbo.pytorch.core.low_precision import ScalingStrategy as RealStrat
    except (
        Exception
    ) as exc:  # noqa: BLE001 - not importable here (no GPU stack, or a Turbo without the state)
        pytest.skip(f"real primus_turbo not usable: {exc}")
    if getattr(sys.modules.get("primus_turbo"), "__file__", None) is None:
        pytest.skip("primus_turbo is a fake")
    p = mx.precision(**SWITCH)
    cfg = turbo.fp8_switch_config(p)
    assert cfg == RealCfg(
        granularity=RealGran.TENSORWISE,
        strategy=RealStrat.DELAYED,
        dgrad_format=RealFormat.E2M1_X2,
        wgrad_format=RealFormat.E2M1_X2,
    )
    lin = nn.Linear(1024, 256)
    if torch.cuda.is_available():
        lin = lin.cuda()  # the state is made on the device of the weight
    lin.fp8_config = cfg
    state = turbo.new_fp8_state(lin)
    assert isinstance(state, Real) and state.device == lin.weight.device
    state.reset()  # idempotent on a fresh state
