###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``fprop_switch_step`` schedule, resume, ``eval_precision`` and the option refusals, on CPU.

The schedule runs on a tiny model with a fake backend (the callback only needs the swap label and an ``fprop_override``
attribute); the Turbo linears' two runtime switches run through a fake ``primus_turbo.pytorch.ops.gemm_fp8`` so the
call the real class makes is checked. Real Turbo numerics are GPU only.
"""

import logging
import sys
import types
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
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

SECTION = "primus_diffusion_precision"


class FakeLinear(nn.Linear):
    fprop_override = None
    eval_bf16 = False


class FakeBackend:
    def check(self, p):
        pass

    def _convert(self, tag):
        def convert(lin):
            lin.__class__ = FakeLinear

        return convert

    def fp8(self, p):
        return self._convert(p.linear)

    def band_fp8(self):
        return self._convert("band")

    def fp4(self, p):
        return self._convert("mxfp4")


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


def load(**opts):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: opts})


def swapped_model(**opts):
    """A Flux model whose linears are swapped per ``opts`` by the fake backend: ``groups`` text=mxfp4, rest mxfp8."""
    from primus.backends.diffusion.diffusers.interface import Capabilities
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    model = PrimusFluxTransformer(**{**tm.FLUX_CONFIG, "attention_head_dim": 32, "num_attention_heads": 8})
    model.capabilities = Capabilities(fp8=True, mx=True)
    load(**opts)
    apply_precision(model, prec.Precision.from_options(), FakeBackend())
    return model


def labelled(model, label):
    return [n for n, m in model.named_modules() if getattr(m, MARK, None) == label]


def overridden(model):
    return {n for n, m in model.named_modules() if getattr(m, "fprop_override", None) is not None}


def trainer_for(model, step=0):
    return SimpleNamespace(step=step, engine=SimpleNamespace(module=model))


SWITCH = dict(linear="mxfp4", mxfp4_backward="fp8", fprop_switch_step=5, mxfp4_preshuffle=False)


# ---------------------------------------------------------------- schedule
def test_switch_at_the_exact_step_and_only_mxfp4_modules():
    model = swapped_model(**SWITCH, groups={"text": "mxfp8"})  # text runs mxfp8: not switchable
    fp4, fp8 = labelled(model, "mxfp4"), labelled(model, "mxfp8")
    assert fp4 and fp8
    sched, trainer = FpropSwitchSchedule(), trainer_for(model)
    sched.on_train_begin(trainer)
    for step in range(5):  # steps 0..4: MXFP4 forward
        sched.on_step_begin(trainer, step)
        assert overridden(model) == set() and not sched.switched, step
    sched.on_step_begin(trainer, 5)  # the 6th step is the first one after the switch
    assert overridden(model) == set(fp4) and sched.switched
    assert {model.get_submodule(n).fprop_override for n in fp4} == {"fp8"}
    for step in (6, 7, 100):
        sched.on_step_begin(trainer, step)
        assert overridden(model) == set(fp4)
    sched.on_train_end(trainer)
    assert overridden(model) == set()  # the model leaves the run as it entered it


def test_resume_applies_the_state_of_the_restored_step():
    model = swapped_model(**SWITCH)
    fp4 = set(labelled(model, "mxfp4"))
    for step, switched in ((0, False), (4, False), (5, True), (9, True)):
        sched = FpropSwitchSchedule()  # a fresh process after a restart
        sched.on_train_begin(trainer_for(model, step))
        assert overridden(model) == (fp4 if switched else set()) and sched.switched is switched, step
    # a rollback to a step before the switch undoes it
    sched = FpropSwitchSchedule()
    trainer = trainer_for(model, 7)
    sched.on_train_begin(trainer)
    assert overridden(model) == fp4
    sched.on_step_begin(trainer, 3)
    assert overridden(model) == set()


def test_provider_state_round_trip_through_a_checkpoint(caplog):
    components.load_all()
    provider = extension_points.state_providers["precision"]
    sched = next(c for c in extension_points.step_callbacks if isinstance(c, FpropSwitchSchedule))
    model = swapped_model(**SWITCH)
    trainer = trainer_for(model)
    sched.on_train_begin(trainer)
    sched.on_step_begin(trainer, 4)  # the checkpoint after step 4 continues with step 5: switched
    saved = provider.state_dict()
    assert saved["fprop_switched"] is True and saved["fprop_switch_step"] == 5
    assert (
        saved["fprop_after_switch"] == "fp8" and saved["groups"] == {} and saved["eval_precision"] == "same"
    )
    sched.on_step_begin(trainer, 3)
    assert provider.state_dict()["fprop_switched"] is False
    caplog.clear()  # the setup above logs at INFO; another test may have opened the root logger to NOTSET
    with caplog.at_level(logging.WARNING):  # resume at step 5 in a new process: consistent, silent
        provider.load_state_dict(saved)
        FpropSwitchSchedule.on_train_begin(sched, trainer_for(model, 5))
    assert not caplog.records
    caplog.clear()
    with caplog.at_level(
        logging.WARNING
    ):  # same checkpoint, resumed with the switch moved later: the step wins
        provider.load_state_dict(saved)
        load(**{**SWITCH, "fprop_switch_step": 50})
        sched.on_train_begin(trainer_for(model, 5))
    assert any("following the step" in r.message for r in caplog.records)
    assert overridden(model) == set()
    sched.on_train_end(trainer)


def test_nothing_to_switch_and_modules_that_cannot_switch_fail_loudly():
    model = swapped_model(linear="mxfp8")  # no MXFP4 module
    load(**SWITCH)  # but the run asks for the switch
    with pytest.raises(RuntimeError, match="no linear runs MXFP4"):
        FpropSwitchSchedule().on_train_begin(trainer_for(model))
    model = swapped_model(**SWITCH)
    for m in model.modules():
        if isinstance(m, FakeLinear):
            del m.__class__.fprop_override
            break
    with pytest.raises(RuntimeError, match="cannot switch"):
        FpropSwitchSchedule().on_train_begin(trainer_for(model))
    FakeLinear.fprop_override = None


def test_switch_off_touches_nothing():
    model = swapped_model(linear="mxfp4")
    sched, trainer = FpropSwitchSchedule(), trainer_for(model, 10**6)
    sched.on_train_begin(trainer)
    sched.on_step_begin(trainer, 10**6)
    assert overridden(model) == set() and not sched.switched and not sched.switched_next


# ---------------------------------------------------------------- option refusals
@pytest.mark.parametrize(
    "opts, match",
    [
        (dict(linear="mxfp4", fprop_switch_step=5), "tensorwise fp8 or bf16"),  # mxfp4 backward kept
        (
            dict(linear="mxfp4", fprop_switch_step=5, fprop_after_switch="bf16", mxfp4_backward="fp8"),
            "tensorwise fp8 or bf16",
        ),
        (dict(linear="fp8", fprop_switch_step=5), "no linear runs mxfp4"),
        (dict(linear="mxfp4", fprop_after_switch="fp8"), "fprop_switch_step is 0"),
        (dict(linear="mxfp4", fprop_switch_step=-1), "invalid"),
        (dict(linear="mxfp4", fprop_after_switch="mxfp8", fprop_switch_step=5), "invalid"),
        (dict(linear="mxfp4", eval_precision="fp8"), "invalid"),
    ],
)
def test_combinations_that_need_per_pass_precision_or_are_malformed_are_refused(opts, match):
    load(**opts)
    with pytest.raises(ValueError, match=match):
        prec.Precision.from_options()


def test_allowed_switch_pairs_and_capability_requests():
    load(**SWITCH)
    p = prec.Precision.from_options()
    assert p.capability_requests() == {
        "fp8": True,
        "mx": True,
        "mxfp8": False,
        "mxfp6": False,
        "mxfp4": True,
    }  # the switched forward runs FP8 kernels
    load(linear="mxfp4", mxfp4_backward="bf16", fprop_switch_step=3, fprop_after_switch="bf16")
    assert prec.Precision.from_options().capability_requests() == {
        "fp8": False,
        "mx": True,
        "mxfp8": False,
        "mxfp6": False,
        "mxfp4": True,
    }
    load(linear="mxfp8", groups={"text": "mxfp4"}, mxfp4_backward="fp8", fprop_switch_step=3)
    assert prec.Precision.from_options().modes_in_use() == ("mxfp8", "mxfp4")
    load(linear="fp8", groups={"single": "bf16"})
    assert prec.Precision.from_options().capability_requests() == {
        "fp8": True,
        "mx": False,
        "mxfp8": False,
        "mxfp6": False,
        "mxfp4": False,
    }


def test_new_keys_are_declared_so_a_typo_still_fails(fresh_options):
    components.load_all()
    fresh_options.load({SECTION: dict(linear="mxfp4", groups={"text": "mxfp4"}, eval_precision="bf16")})
    fresh_options.validate()
    fresh_options.load({SECTION: dict(linear="mxfp4", fprop_swich_step=5)})
    with pytest.raises(ValueError, match="fprop_swich_step"):
        fresh_options.validate()


# ---------------------------------------------------------------- Turbo linears: eval precision, override, baseline
class _FakeOps:
    def __init__(self):
        self.calls = []

    def gemm_fp8(self, a, b, trans_a=False, trans_b=False, out_dtype=None, config=None):
        self.calls.append(config)
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    def gemm_fp4(self, a, b, trans_a=False, trans_b=False, out_dtype=None, config=None):
        self.calls.append(("fp4", config))
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)


@pytest.fixture
def ops(monkeypatch):
    fake = _FakeOps()
    mod = types.ModuleType("primus_turbo.pytorch.ops")
    mod.gemm_fp8, mod.gemm_fp4 = fake.gemm_fp8, fake.gemm_fp4
    for name in ("primus_turbo", "primus_turbo.pytorch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", mod)
    return fake


def fp4_linear(bwd="fp8"):
    torch.manual_seed(0)
    lin = nn.Linear(256, 256)
    lin.__class__ = turbo.Float4Linear
    lin.fp4_config, lin.backward_precision, lin.fp8_backward_config = "FP4CFG", bwd, "FP8CFG"
    return lin


def test_eval_precision_bf16_runs_the_plain_linear_only_in_eval_mode(ops):
    lin = fp4_linear()
    x = torch.randn(4, 256)
    plain = nn.Linear.forward(lin, x)
    lin.eval_bf16 = True
    lin.train()
    lin(x)
    assert ops.calls  # training still runs the quantized forward
    ops.calls.clear()
    lin.eval()
    assert (
        torch.equal(lin(x), plain) and not ops.calls
    )  # eval: the baseline's own forward, bitwise, no Turbo call
    f8 = nn.Linear(256, 256)
    f8.__class__ = turbo.Float8Linear
    f8.config, f8.eval_bf16 = "CFG", True
    f8.eval()
    assert torch.equal(f8(x), nn.Linear.forward(f8, x)) and not ops.calls


def test_eval_bf16_wins_over_the_fp8_switch_override_in_eval_mode(ops):
    lin = fp4_linear()
    lin.eval_bf16, lin.fprop_override = True, "fp8"
    x = torch.randn(4, 256)
    lin.eval()
    assert torch.equal(lin(x), nn.Linear.forward(lin, x)) and not ops.calls  # eval: bf16, not the FP8 GEMM
    lin.train()
    lin(x)
    assert ops.calls  # training after the switch still runs FP8


def test_hook_marks_converted_modules_for_eval_precision():
    model = swapped_model(linear="mxfp4", eval_precision="bf16")
    mods = [m for m in model.modules() if isinstance(m, FakeLinear)]
    assert mods and all(m.eval_bf16 for m in mods)
    model = swapped_model(linear="mxfp4")
    assert not any(m.eval_bf16 for m in model.modules() if isinstance(m, FakeLinear))


def test_fprop_override_uses_only_todays_ops(ops):
    lin, x = fp4_linear("fp8"), torch.randn(4, 256)
    lin(x)
    assert ops.calls == [("fp4", "FP4CFG")] or ops.calls[0] == (
        "fp4",
        "FP4CFG",
    )  # MXFP4 forward (+ backward ops)
    ops.calls.clear()
    lin.fprop_override = "fp8"
    out = lin(x)
    assert ops.calls == ["FP8CFG"] and out.shape == (4, 256)  # gemm_fp8 with the backward's own config
    ops.calls.clear()
    lin.fprop_override = "bf16"
    assert torch.equal(lin(x), nn.Linear.forward(lin, x)) and not ops.calls
    lin.fprop_override = None
    lin(x)
    assert ops.calls[0] == ("fp4", "FP4CFG")  # switched back: the original path, nothing else changed


def test_unswitched_linears_are_unchanged_by_the_new_switches(ops):
    # Float8Linear refactor: same gemm_fp8 call, same result as before for any token count (padding, guard)
    f8 = nn.Linear(256, 128)
    f8.__class__ = turbo.Float8Linear
    f8.config, f8.token_align = "CFG", 32
    x = torch.randn(7, 256)
    out = f8(x)
    assert ops.calls == ["CFG"]
    assert torch.allclose(out, x @ f8.weight.t() + f8.bias, atol=1e-5)
    ops.calls.clear()
    f8(torch.randn(1, 256))  # single-token guard: no Turbo call
    assert not ops.calls


def test_bf16_baseline_swaps_nothing():
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    model = PrimusFluxTransformer(**tm.FLUX_CONFIG)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    classes = {n: type(m) for n, m in model.named_modules()}
    load(linear="bf16")
    report = apply_precision(model, prec.Precision.from_options(), FakeBackend())
    assert report.total == 0 and {n: type(m) for n, m in model.named_modules()} == classes
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
