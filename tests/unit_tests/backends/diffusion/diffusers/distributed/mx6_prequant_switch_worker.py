###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_mx6_prequant_switch_cpu.py`` (gloo, CPU, 2 ranks or an HSDP 2 x 2 mesh): the A6W4 -> FP8 gather switch on real FSDP2.

The weights are A6W4 pre-quantized shards (``MXFP6A6W4ShardWeight``) of linears that the real ``FpropSwitchSchedule`` drives: ``fprop_switch_step: 3``,
``mxfp6_prequant_gather: true``. With ``layout="k_major"`` (a torch with ``AllGatherInput``) the payloads are uint8 and the fake one-pass copy-out is
installed on the real param groups; with ``"rank_major"`` (a torch without the records: ``AllGatherInput`` is switched off in the shard module) the A6W4
payloads are bf16 views, the FP8 ones are flat bf16 views too, torch's own copy-out takes all of them and the gathered FP8 weight regroups its stacked
column slabs where it reads them. Primus-Turbo is
replaced by ``fixtures/fake_mxfp6_a6w4_prequant.py`` (the A6W4 payloads: the shard's bf16 bytes), ``fixtures/fake_fp8_h16_prequant.py`` (the FP8
packer, gathered weight, amax helper and gather reset: int8 codes scaled by the global amax, planes that are checked against the rows at every use)
and a reset of FSDP2's gather state that uses torch's own ``_init_extensions``. What is checked is the Primus wiring on real FSDP2:

* the class the module sees as its gathered weight, per step: A6W4 before the switch step, FP8 from it on, A6W4 again after a rollback;
* the amax each module hands to the packer equals the abs-max of the full bf16 weight (an independent gather of the shards) at every FP8 step,
  changes between steps, and is the same on every rank (HSDP replicas included);
* the masters after the run equal a single-process reference whose forward weight is the bf16 weight before the switch and the quantized one
  (``scale_inv`` from the current master abs-max) from it on: a stale ``scale_inv`` after a refill, or an amax one step late, breaks it
  (``no_refill`` runs the same with the refill disabled and requires the masters to differ);
* K-major: every gather went through the copy-out function, none fell back (rank-major: no function is installed); the gathered FP8 weight is built once per parameter after the flip and refilled in
  place on the rest; the reset ran at train begin (check), at the flip and at the end of the run (restore);
* a resume at or after the switch step starts in FP8 at once; a rollback below it gathers A6W4 again and flips again; an evaluation pass after the last
  optimizer step gathers the weights it has now (the pass refreshes the amax on entry);
* the scaling state of each linear is Turbo's activation-only one (the gathered weight carries its own scale), all four belong to the schedule's one
  recipe, which steps once per FP8 optimizer step on every rank (HSDP replicas included, each with its own amaxes), records nothing for the weight slot,
  and is put back by an evaluation pass.
"""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed import (
    mx6_prequant_gather as gather,
)
from primus.backends.diffusion.diffusers.distributed import (
    mx6_prequant_shard as shard_mod,
)
from primus.backends.diffusion.diffusers.distributed import (
    mx6_prequant_switch as switch_mod,
)
from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
    MXFP6A6W4ShardWeight,
    set_one_pass_copy_out,
)
from primus.backends.diffusion.diffusers.quantization import turbo
from primus.backends.diffusion.diffusers.quantization.schedule import (
    FpropSwitchSchedule,
)
from primus.backends.diffusion.diffusers.quantization.swap import MARK
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_delayed_scaling as fds,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_fp8_h16_prequant as fake8,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_mxfp6_a6w4_prequant as fake4,
)

SECTION = "primus_diffusion_precision"
SWITCH_STEP = 3
STEPS = 6
PRECISION = dict(
    linear="mxfp6",
    mxfp6_backward="mxfp4",
    mxfp6_fprop_weight="mxfp4",
    mxfp6_prequant_gather=True,
    fprop_switch_step=SWITCH_STEP,
)
A6W4, FP8 = "FakeA6W4GatheredWeight", "FakeFP8GatheredWeight"

SEEN = []  # the class name of the gathered weight each linear got, one entry per forward of a linear


class SwLinear(nn.Linear):
    """A linear the schedule can switch (the swap's label and an ``fp8_config``) that records the weight it computes with."""

    fprop_override = None
    fp8_config = SimpleNamespace(
        strategy=SimpleNamespace(name="DELAYED")
    )  # what the fake recipe's make_forward_state looks at
    fp8_state = None

    def forward(self, x):
        SEEN.append(type(self.weight).__name__)
        if self.fprop_override == "fp8":
            fds.cast(
                self.fp8_state, x.detach().float(), x.new_zeros(1)
            )  # what gemm_fp8 does to the state of a gathered weight
        return super().forward(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = SwLinear(256, 512, bias=False)
        self.lin2 = SwLinear(512, 256, bias=False)
        self.scale = nn.Parameter(torch.ones(256))  # not wrapped: gathered in bf16 next to the packed weights
        for lin in (self.lin1, self.lin2):
            setattr(lin, MARK, "mxfp6")

    def forward(self, x):
        return x + self.lin2(torch.tanh(self.lin1(x))) * self.scale


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x.float().pow(2).mean()

    def fsdp_wrap_units(self):
        return list(self.blocks)


def _build(wrap: bool):
    torch.manual_seed(0)
    net = Net()
    if wrap:
        for block in net.blocks:
            for lin in (block.lin1, block.lin2):
                lin.weight = nn.Parameter(MXFP6A6W4ShardWeight(lin.weight.detach()))
    return net


def _data(step):
    g = torch.Generator().manual_seed(100 + step)
    return torch.randn(4, 256, generator=g).to(torch.bfloat16)


KW = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=True)


def _dequant(w):
    """The weight the FP8 gather rebuilds from an fp32 master (the fake's arithmetic): bf16 codes scaled by the bf16-rounded abs-max."""
    amax = w.abs().max().to(torch.bfloat16).float().reshape(1)
    codes, scale_inv = fake8._codes(w.to(torch.bfloat16), amax)
    return (codes.float() * scale_inv).to(torch.bfloat16)


def _forward_params(net, kind):
    """The parameters of one forward, as FSDP2's bf16 gather hands them to the module: the linears' weights are bf16 (``a6w4``) or quantized
    (``fp8``); the gradient reaches the fp32 master as through the cast."""
    params = {}
    for name, p in net.named_parameters():
        b = p.to(torch.bfloat16)
        params[name] = _dequant(p.detach()) + (b - b.detach()) if kind == "fp8" and ".lin" in name else b
    return params


def _kind(step):
    return "fp8" if step >= SWITCH_STEP else "a6w4"


def _reference(start, steps):
    net = _build(False)
    opt = torch.optim.AdamW(net.parameters(), **KW)
    for step in range(start, steps):
        opt.zero_grad(set_to_none=True)
        torch.func.functional_call(net, _forward_params(net, _kind(step)), (_data(step),)).backward()
        opt.step()
    return {k: v.detach().clone() for k, v in net.named_parameters()}


def _reference_loss(full_params, kind, x):
    """The loss of ``x`` with the masters in ``full_params`` (name -> full fp32 tensor), forward weights of ``kind``."""
    net = _build(False)
    with torch.no_grad():
        for name, p in net.named_parameters():
            p.copy_(full_params[name])
        return torch.func.functional_call(net, _forward_params(net, kind), (x,))


def run(rank, world, port, reshard, hsdp=False, scenario="train", layout="k_major"):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run(reshard, hsdp, scenario, layout)
    finally:
        dist.destroy_process_group()


def _full(param):
    """The full fp32 master of a sharded weight, gathered by hand over its shard group (what an independent measurement would see)."""
    group = switch_mod.shard_group_of(param)
    local = param._local_tensor._tensor
    outs = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
    dist.all_gather(outs, local.contiguous(), group=group)
    return torch.cat(outs)


def _agree(value, what):
    """Every rank holds the same ``value`` (a picklable object)."""
    seen = [None] * dist.get_world_size()
    dist.all_gather_object(seen, value)
    assert all(v == seen[0] for v in seen), f"{what} differs between ranks: {seen}"


def _run(reshard, hsdp, scenario, layout="k_major"):
    # ---- Turbo and torch stand-ins
    shard_mod._TURBO = fake4.fake_ops()
    shard_mod._TURBO_FP8 = fake8.fake_ops()
    fake_dist = fake8.FakeDist()
    shard_mod._TURBO_DIST = fake_dist
    for cls in (fake4.FakeA6W4ShardPacker, fake8.FakeFP8H16ShardPacker, fake4.FakeCopyOut):
        cls.instances.clear()
    fake8.FakeFP8GatheredWeight.built = fake8.FakeFP8GatheredWeight.refilled = 0
    fake8.FakeFP8GatheredWeight.skip_refill = scenario == "no_refill"
    if layout == "rank_major":
        shard_mod.AllGatherInput = None  # a torch whose FSDP2 cannot gather along dim 1 (the worker is a spawned process: nothing to restore)
    else:
        assert shard_mod.AllGatherInput is not None, "this torch has no AllGatherInput records"
    assert shard_mod.fp8_gather_layout() == layout
    options.load({SECTION: PRECISION})
    # the Turbo recipe stand-in behind the schedule's recipe, state and preserve helpers (the real ones need a GPU stack)
    fds.reset_log()
    turbo.new_delayed_scaling = fds.DelayedScaling
    turbo.make_fp8_state = lambda recipe, lin, *, weight_prequantized=False: fds.make_forward_state(
        recipe, lin.fp8_config, "cpu", ("input",) if weight_prequantized else fds.FORWARD_OPERANDS
    )
    turbo.preserve_recipe = fds.preserve_delayed_scaling

    if hsdp:
        mesh = init_device_mesh(
            "cpu", (2, dist.get_world_size() // 2), mesh_dim_names=("dp_replicate", "dp_shard")
        )
    else:
        mesh = init_device_mesh("cpu", (dist.get_world_size(),))

    start = {"resume_at_switch": SWITCH_STEP, "resume_after_switch": SWITCH_STEP + 2}.get(scenario, 0)
    want = _reference(start, STEPS)
    SEEN.clear()

    # ---- the model: A6W4 shards under real FSDP2; K-major: uint8 payloads, the one-pass copy-out installed on its groups; rank-major: bf16 payloads
    net = _build(True)
    lins = [lin for block in net.blocks for lin in (block.lin1, block.lin2)]
    for lin in lins:
        set_one_pass_copy_out(lin, layout == "k_major")
    pmesh = SimpleNamespace(fsdp_mesh=mesh, dims=SimpleNamespace(cp=1), dp_size=dist.get_world_size())
    apply_fsdp(net, pmesh, autocast_dtype=torch.bfloat16, reshard_after_forward=reshard, bf16_all_gather=True)
    if layout == "k_major":
        gather.MXFP6A6W4CopyOutBuildHook().apply(net, None)
    sharded = {
        f"blocks.{i}.lin{j}.weight": getattr(block, f"lin{j}").weight
        for i, block in enumerate(net.blocks)
        for j in (1, 2)
    }
    assert all(type(p.to_local()) is MXFP6A6W4ShardWeight for p in sharded.values())

    # ---- the schedule drives the switch
    sched = FpropSwitchSchedule()
    trainer = SimpleNamespace(step=start, engine=SimpleNamespace(module=net))
    sched.on_train_begin(trainer)
    assert sched._gather is not None and len(sched._gather.modules) == 4
    # a gathered weight carries its own scale: the activation-only state, four of them in the schedule's one recipe (own amaxes per rank)
    (recipe,) = fds.DelayedScaling.instances
    assert sched.recipe is recipe and recipe.states == [lin.fp8_state for lin in lins]
    assert all(lin.fp8_state.operands == ("input",) for lin in lins)
    assert recipe.refresh_interval == 1 and recipe.amax_reduction_group is None
    opt = torch.optim.AdamW(net.parameters(), **KW)
    gpf = (
        2 if reshard else 1
    )  # gathers of a weight per step: the forward's, and the backward's when the unit was resharded
    amaxes = []  # the amax vector of each FP8 step (rank 0's view; every rank is checked against it)

    def forward_step(step, actions=()):
        sched.on_step_begin(trainer, step)
        SEEN.clear()
        got_amax = [shard_mod.fp8_gather_amax_of(lin) for lin in lins]
        if _kind(step) == "fp8":
            ref = [_full(p).abs().max().to(torch.bfloat16).float() for p in sharded.values()]
            assert all(a is not None and tuple(a.shape) == (1,) for a in got_amax), got_amax
            assert all(torch.equal(a.reshape(()), r) for a, r in zip(got_amax, ref)), (step, got_amax, ref)
            vector = [float(a) for a in got_amax]
            _agree(vector, f"step {step} amax")
            amaxes.append(vector)
        else:
            assert all(a is None for a in got_amax), (step, got_amax)
        opt.zero_grad(set_to_none=True)
        net(_data(step)).backward()
        assert set(SEEN) == {A6W4 if _kind(step) == "a6w4" else FP8} and len(SEEN) == 4, (step, SEEN)
        for p in sharded.values():
            assert (
                p.grad is not None and type(p.grad.to_local()) is torch.Tensor
            )  # a plain gradient for the wrapped shard
        opt.step()
        sched.on_step_end(
            trainer, step, {}
        )  # recipe.step(), once per optimizer step that ran the FP8 forward

    # ---- the scenarios
    if scenario == "rollback":
        for step in range(0, 5):  # 0 1 2 | 3 4 in FP8
            forward_step(step)
        for step in (1, 2, 3, 4):  # back to step 1: A6W4 again, then the flip again at 3
            forward_step(step)
        steps_run = 9
        want = _rollback_reference()
    else:
        for step in range(start, STEPS):
            forward_step(step)
        steps_run = STEPS - start

    # ---- the recipe stepped once per FP8 step on every rank; the input slot recorded and became a scale, the weight slot (the gather's) never did
    fp8_steps_run = {
        "train": 3,
        "no_refill": 3,
        "resume_at_switch": 3,
        "resume_after_switch": 1,
        "rollback": 4,
    }[scenario]
    assert recipe.steps == fp8_steps_run, (scenario, recipe.steps)
    _agree(recipe.steps, "recipe steps")
    for lin in lins:
        st = lin.fp8_state
        assert st.ready == [True, False] and st.amax[1].item() == 0.0 and st.scale[1].item() == 1.0, (
            st.ready,
            st.amax,
            st.scale,
        )
    _agree(
        [lin.fp8_state.scale[0].item() for lin in lins], "input scales"
    )  # the same data on every rank: the same scales, replicas included

    # ---- the masters equal the reference (a stale scale or a late amax would break it; no_refill breaks it on purpose)
    state = net.state_dict()
    diffs = {k: (state[k].full_tensor() - ref).abs().max().item() for k, ref in want.items()}
    if scenario == "no_refill":
        assert max(diffs.values()) > 0, "with the refill disabled the masters still equal the reference"
        return
    assert all(d == 0 for d in diffs.values()), diffs

    fp8_steps = sum(_kind(s) == "fp8" for s in range(start, STEPS)) if scenario != "rollback" else 4
    a6w4_steps = steps_run - fp8_steps
    # ---- census: payload formats, the copy-out on every gather, the gathered FP8 weight built once and refilled in place
    a6w4_calls = [p.calls for p in fake4.FakeA6W4ShardPacker.instances]
    fp8_calls = [p.calls for p in fake8.FakeFP8H16ShardPacker.instances]
    assert a6w4_calls == [a6w4_steps * gpf] * 4 if a6w4_steps else not a6w4_calls, a6w4_calls
    assert fp8_calls == [fp8_steps * gpf] * 4, fp8_calls
    if layout == "k_major":
        (copy_out,) = fake4.FakeCopyOut.instances
        assert (copy_out.calls, copy_out.fallback_calls, copy_out.layouts_distrusted) == (
            2 * steps_run * gpf,
            0,
            0,
        ), vars(copy_out)
    else:
        assert (
            not fake4.FakeCopyOut.instances
        )  # torch's own copy-out took every payload, bf16 views of the bytes
    assert {p.col_layout for p in fake8.FakeFP8H16ShardPacker.instances} == {layout}
    builds = 4 * (
        2 if scenario == "rollback" else 1
    )  # every reset drops the unsharded parameter: the next gather builds a new weight
    assert fake8.FakeFP8GatheredWeight.built == builds, fake8.FakeFP8GatheredWeight.built
    assert (
        fake8.FakeFP8GatheredWeight.refilled == 4 * fp8_steps * gpf - builds
    ), fake8.FakeFP8GatheredWeight.refilled
    if scenario != "rollback":
        # the amax moved with the weights: each FP8 step has a vector of its own (AdamW changes the largest weight of every matrix)
        assert len({tuple(v) for v in amaxes}) == len(amaxes), amaxes

    # ---- an evaluation pass after the last optimizer step gathers the weights it has now
    if _kind(STEPS - 1) == "fp8" and scenario != "rollback":
        x = _data(99)
        full = {k: _full(p) if k in sharded else None for k, p in net.named_parameters()}
        full = {k: (v if v is not None else state[k].full_tensor()) for k, v in full.items()}
        scales = [
            (lin.fp8_state.scale.tolist(), lin.fp8_state.amax.tolist(), list(lin.fp8_state.ready))
            for lin in lins
        ]
        with sched.eval_scope(trainer), torch.no_grad():
            SEEN.clear()
            loss = net(x)
            sched.on_eval_batch_end(
                trainer
            )  # the MLPerf evaluation's per-batch hook: steps the recipe inside the pass
            assert recipe.steps == fp8_steps_run + 1
        assert set(SEEN) == {FP8}
        assert torch.equal(loss, _reference_loss(full, "fp8", x)), (loss, _reference_loss(full, "fp8", x))
        # the pass put the recipe back: scales, maxima, ready flags and the step count
        assert recipe.steps == fp8_steps_run and fds.preserve_calls == [4]
        assert scales == [
            (l.fp8_state.scale.tolist(), l.fp8_state.amax.tolist(), list(l.fp8_state.ready)) for l in lins
        ]

    # ---- the end of the run puts the A6W4 format back: the next forward gathers what the linears expect
    calls_before_end = list(fake_dist.calls)
    sched.on_train_end(trainer)
    if scenario in ("resume_after_switch", "resume_at_switch", "train", "rollback"):
        assert all(shard_mod.fp8_gather_amax_of(lin) is None for lin in lins)
        assert len(fake_dist.calls) == len(calls_before_end) + 1 and fake_dist.calls[-1] == 4, fake_dist.calls
        full = {k: state[k].full_tensor() for k in want}
        x = _data(100)
        with torch.no_grad():
            SEEN.clear()
            loss = net(x)
        assert set(SEEN) == {A6W4}
        assert torch.equal(loss, _reference_loss(full, "a6w4", x))

    # ---- the resets: one per format change, plus the capability check at train begin when nothing changes
    expected = {
        "train": [4, 4, 4],  # check, flip at the switch step, restore at the end
        "no_refill": [4, 4, 4],
        "resume_at_switch": [4, 4],  # train begin at the switch step is the flip itself; restore
        "resume_after_switch": [4, 4],
        "rollback": [4, 4, 4, 4, 4],  # check, flip, back to A6W4, flip again, restore
    }[scenario]
    assert fake_dist.calls == expected, (scenario, fake_dist.calls)


def _rollback_reference():
    """Steps 0 .. 4, then the steps 1 .. 4 again from the weights of step 5 (a rollback that keeps the weights, as the test does)."""
    net = _build(False)
    opt = torch.optim.AdamW(net.parameters(), **KW)
    for step in (0, 1, 2, 3, 4, 1, 2, 3, 4):
        opt.zero_grad(set_to_none=True)
        torch.func.functional_call(net, _forward_params(net, _kind(step)), (_data(step),)).backward()
        opt.step()
    return {k: v.detach().clone() for k, v in net.named_parameters()}
