###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""2- and 4-process gloo (CPU) runs of ``primus_diffusion_flux.fused_linear1`` on ``sharding: zero1_flat`` with the pre-quantized weight
gather, a tiny 256-aligned Flux with the MXFP6 recipe, a fake Primus-Turbo (``fixtures/fake_fp6_turbo.py``: ``main_grad`` ops,
``linear_act_fp6`` and the pending ``mlp_proj_fp6``), the fake plane ops of ``fixtures/fake_flat_planes.py`` and the reference
``dit_qk_norm_rope``. Each single block's ``linear1`` is ONE parameter ``[3Ko + F, K]``: the planner places it like any weight, the
gather gives it one pre-quantized weight over its planes, and ``linear_act_fp6`` reads that as the one weight.

Cases (``run(case=...)``); rank 0 prints ``RES`` lines:

* ``pqlayout``: every ``linear1`` is a pre-quantized weight of its full shape with range-closed (256-row) cuts, and the model has no
  ``to_qkv`` and no ``proj_mlp`` parameter left in a single block.
* ``pqgrads``: the key on against the key off (the unfused ``fused_single_mlp`` model), both with the gather: the first-step gradients
  agree within the bf16 noise of one accumulation against two rounded sums (``linear1``'s rows against the stacked ``to_qkv`` and
  ``proj_mlp`` gradients), the masters stay within the Adam step of each other, every row block of every ``linear1`` gets a gradient.
* ``pqwgrad``: with ``flat_fused_wgrad`` the one store per ``linear1`` leaves buffers, masters, dense weights AND planes bit-equal to the
  copy-in path, and the op got the one pre-quantized weight (and the whole pre-quantized ``proj_out``).
* ``pqmutation``: a skipped store into ``linear1``'s ``main_grad`` raises before the reduce-scatter of its bucket.

Per-block compile of the key-on model is not a CPU case: the fake plane weight is not a faithful stand-in under Dynamo (the real
``MXFP6PrequantizedWeight`` is a traceable wrapper subclass with its own flatten contract), so the compiled model is checked on a GPU
(``torch.compile`` on, real Turbo).
"""

import os

import torch
import torch.distributed as dist

from primus.backends.diffusion.diffusers.distributed import flat_prequant
from tests.unit_tests.backends.diffusion.diffusers.distributed import (
    fused_worker as fwk,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import _loss
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_flat_planes as planes,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_fp6_turbo as fake,
)

STEPS = 3
SINGLE = fwk.CFG["num_single_layers"]
PREC = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}
BASE = {"fused_qkv": True, "fused_qk_norm_rope": True, "fused_single_mlp": True}


def run(rank, world, port, case, result_dir, arg=None):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    import pytest

    patch = pytest.MonkeyPatch()
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )
        from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_qk_norm_rope import (
            RefOp,
        )

        components.load_all()
        fake.install(patch)
        sys_ops = __import__("sys").modules["primus_turbo.pytorch.ops"]
        quiet = RefOp()
        quiet.calls = (
            _Sink()
        )  # a growing list in a traced op would be a guard failure (a recompile) every step
        sys_ops.dit_qk_norm_rope = quiet
        pm = build_mesh(resolve_dims(world), "cpu")
        patch.setattr(flat_prequant, "_OPS", planes.fake_ops())  # the gather's plane ops are the fake ones
        try:
            {
                "pqlayout": _layout,
                "pqgrads": _grads,
                "pqwgrad": _wgrad,
                "pqmutation": _mutation,
            }[
                case
            ](rank, world, pm, patch, arg)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        patch.undo()
        dist.destroy_process_group()


class _Sink:
    """Takes the reference op's call records and drops them."""

    def append(self, _item):
        pass


def say(rank, *parts):
    if rank == 0:
        print("RES", *parts, flush=True)


def engine(pm, linear1, fused_wgrad=False, compile_backend=None):
    """An engine on the tiny Flux with the q/k/v and single-block keys, ``fused_linear1`` as asked, the pre-quantized weight gather on."""
    fwk.SECTIONS = {
        "primus_diffusion_precision": {**PREC, "mxfp6_prequant_gather": True},
        "primus_diffusion_flux": {**BASE, **({"fused_linear1": True} if linear1 else {})},
    }
    return fwk._engine(pm, fused_wgrad, compile_backend)


def steps(eng, rank, world, n=STEPS):
    """``n`` training steps; per step ``{name: ...}`` snapshots of the gradient views, the reduce-scatter-independent masters and the
    resident weights, and the loss."""
    flat = eng._flat()
    snaps = []
    for step in range(n):
        eng.optimizer_zero_grad()
        stores = list(fake.STORES)
        out = eng.forward_backward_batch(fwk._sample(step * world + rank), _loss)
        flat.finish_grad_sync()
        snap = {
            "loss": float(out["loss"]) if isinstance(out, dict) and "loss" in out else None,
            "grads": {i.name: i.view.clone() for i in flat.params},
            "stores": fake.STORES[0] - stores[0],
            "shards": {b.index: b.shard_buf.clone() for b in flat.buckets},
        }
        eng.optimizer_step()
        eng.lr_scheduler_step()
        flat.wait_param_sync()
        snap["masters"] = {k: v.clone() for k, v in flat.full_masters().items()}
        # the dense value a weight computes with (a pre-quantized weight: what its planes stand for)
        snap["params"] = {i.name: i.param.data.clone() for i in flat.params}
        snap["planes"] = [
            {p: t.clone() for p, t in b.pq.planes.items()} for b in flat.buckets if b.pq is not None
        ]
        snaps.append(snap)
    return snaps


def linear1_infos(flat):
    """The flat parameters that are a single block's ``linear1`` weight, in layout order."""
    return [i for i in flat.params if i.name.endswith(".linear1.weight")]


def reference_of(name, table):
    """``table[name]`` of the key-off model: a ``linear1`` entry is the key-off ``to_qkv`` entry then ``proj_mlp``'s, flattened and joined
    (the rows are the same bytes in the same order)."""
    if ".linear1." in name:
        base, kind = name.rsplit(".linear1.", 1)
        return torch.cat(
            [table[f"{base}.attn.to_qkv.{kind}"].reshape(-1), table[f"{base}.proj_mlp.{kind}"].reshape(-1)]
        )
    return table[name].reshape(-1)


# ------------------------------------------------------------------------------------------------------ layout
def _layout(rank, world, pm, patch, arg):
    eng = engine(pm, linear1=True)
    flat = eng._flat()
    infos = linear1_infos(flat)
    assert len(infos) == SINGLE, [i.name for i in flat.params]
    names = {i.name for i in flat.params}
    assert not any(
        ".proj_mlp." in n or ".attn.to_qkv." in n for n in names if n.startswith("single_transformer_blocks.")
    )
    rows = (
        fwk.CFG["attention_head_dim"] * fwk.CFG["num_attention_heads"] * 3 + 1024
    )  # 3Ko + F of the tiny model
    for info in infos:
        w = info.param
        assert isinstance(w, planes.FakePlaneWeight) and tuple(w.shape) == (rows, info.shape[1]) == tuple(
            info.shape
        )
        assert w.cuts[0] == 0 and w.cuts[-1] == rows and all(c % 256 == 0 for c in w.cuts), w.cuts
        assert w.cuts == sorted(set(w.cuts))
    say(
        rank,
        f"linear1 layout world={world}: {len(infos)} fused first linears are pre-quantized weights of {rows} rows,",
        f"range cuts {[w.param.cuts for w in infos[:1]]} (256-row tiles); no to_qkv / proj_mlp parameter left in a single block",
    )
    dist.barrier()


# ------------------------------------------------------------------------------------------------------ grads
def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _split_in_the_reference(name):
    """A single block's ``proj_out`` parameter: the key off holds it as ``proj_out_attn`` / ``proj_out_mlp``."""
    return name.startswith("single_transformer_blocks.") and ".proj_out." in name


def _grads(rank, world, pm, patch, arg):
    off = engine(pm, linear1=False)
    ref = steps(off, rank, world)
    del off
    dist.barrier()
    fake.reset()
    on = engine(pm, linear1=True)
    flat = on._flat()
    got = steps(on, rank, world)
    worst_grad = worst_master = 0.0
    for step, (x, y) in enumerate(zip(ref, got)):
        for name, m in y["masters"].items():
            if _split_in_the_reference(name):
                continue
            worst_master = max(
                worst_master, (m.reshape(-1) - reference_of(name, x["masters"])).abs().max().item()
            )
        if (
            step == 0
        ):  # same weights: the gradients differ by the rounding of one accumulation against two sums
            for name, g in y["grads"].items():
                if _split_in_the_reference(name):
                    continue
                worst_grad = max(worst_grad, _rel(g.reshape(-1), reference_of(name, x["grads"])))
    assert worst_grad < 5e-2, worst_grad
    assert (
        worst_master < 3 * STEPS * fwk.LR
    ), worst_master  # Adam moves each element by at most about lr per step
    qkv = 3 * fwk.CFG["attention_head_dim"] * fwk.CFG["num_attention_heads"]
    for info in linear1_infos(
        flat
    ):  # both row blocks of every linear1 got a gradient (zero-init would hide it in steps 1-2)
        for lo, hi in ((0, qkv), (qkv, info.shape[0])):
            assert any(s["grads"][info.name].reshape(info.shape)[lo:hi].abs().sum() > 0 for s in got), (
                info.name,
                lo,
            )
    say(
        rank,
        f"fused linear1 world={world}: step-1 gradients within {worst_grad:.2e} (relative) of the unfused model,",
        f"masters within {worst_master:.2e} after {STEPS} steps; both row blocks of all {SINGLE} linear1 get gradients",
    )
    dist.barrier()


# ------------------------------------------------------------------------------------------------------ wgrad
def _wgrad(rank, world, pm, patch, arg):
    plain = engine(pm, linear1=True, fused_wgrad=False)
    ref = steps(plain, rank, world)
    del plain
    dist.barrier()
    fake.reset()
    eng = engine(pm, linear1=True, fused_wgrad=True)
    flat = eng._flat()
    assert flat.fused_wgrad
    infos = linear1_infos(flat)
    for (
        info
    ) in (
        infos
    ):  # ONE fused site per linear1, with its own main_grad: the whole [N, K] view of the gradient buffer
        assert info.fused and info.param.main_grad is info.view and info.param.grad_added_to_main_grad is True
        assert tuple(info.view.shape) == tuple(info.shape)
        key = (info.view.data_ptr(), info.view.numel(), info.view.dtype)
        assert key in flat._fused_all and key in flat._fused_by_bucket[info.bucket]
    fused = [i for i in flat.params if i.fused]
    got = steps(eng, rank, world)
    for step, (x, y) in enumerate(zip(ref, got)):
        for name in x["grads"]:
            assert torch.equal(x["grads"][name], y["grads"][name]), (step, "grad", name)
            assert torch.equal(x["masters"][name], y["masters"][name]), (step, "master", name)
            assert torch.equal(x["params"][name], y["params"][name]), (step, "param", name)
        for bx, by in zip(x["planes"], y["planes"]):
            assert bx.keys() == by.keys() and all(torch.equal(bx[n], by[n]) for n in bx), (step, "planes")
        assert (
            y["stores"] == len(fused) and len(fake.LINEAR_ACT_CALLS) >= SINGLE
        )  # one store per fused weight, linear1 once
    # what reached the op: the one pre-quantized weight and the activation's bias alone, then the whole pre-quantized proj_out
    rows, k = infos[0].shape
    act = rows - 3 * fwk.CFG["attention_head_dim"] * fwk.CFG["num_attention_heads"]
    assert len(fake.LINEAR_ACT_CALLS) == STEPS * SINGLE and len(fake.PROJ_PENDING_CALLS) == STEPS * SINGLE
    for call in fake.LINEAR_ACT_CALLS:
        assert call["weight"] == (rows, k) and call["w_type"] == "_Weight", call
        assert call["bias"] == (act,) and call["act_features"] == act
        assert call["wgrad_overwrite"] == (True, False)
    assert all(c["w_o_type"] == "_Weight" for c in fake.PROJ_PENDING_CALLS)
    say(
        rank,
        f"fused linear1 wgrad (pre-quantized) world={world}: {len(fused)} fused views (one view per linear1 claimed),",
        f"{got[0]['stores']} stores per step, buffers/masters/weights/planes bit-equal to the copy-in path over {STEPS} steps",
    )
    dist.barrier()


# --------------------------------------------------------------------------------------------------- mutation
def _mutation(rank, world, pm, patch, arg):
    eng = engine(pm, linear1=True, fused_wgrad=True)
    flat = eng._flat()
    victim = linear1_infos(flat)[0]
    eng.optimizer_zero_grad()
    eng.forward_backward_batch(fwk._sample(rank), _loss)
    flat.finish_grad_sync()
    eng.optimizer_step()
    flat.wait_param_sync()  # a healthy step first
    fake.SKIP_PTRS.add(victim.view.data_ptr())
    eng.optimizer_zero_grad()
    try:
        eng.forward_backward_batch(fwk._sample(2 + rank), _loss)
    except RuntimeError as exc:
        assert "no overwrite arrived" in str(exc), exc
    else:
        raise AssertionError(f"a skipped store into {victim.name} did not raise")
    fake.SKIP_PTRS.clear()
    flat.zero_grad()
    say(rank, f"mutation: the skipped store into {victim.name}'s main_grad raised before its reduce-scatter")
    dist.barrier()
