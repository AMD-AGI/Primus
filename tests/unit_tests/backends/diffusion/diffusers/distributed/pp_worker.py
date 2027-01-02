###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Runs of pipeline parallelism on the tiny Wan (4 blocks; 6 for the uneven-split case), against one-process gradient accumulation. Gloo / CPU / fp32
by default (the unit tests); ``--device cuda`` (``python -m ...pp_worker``) runs the same cases on nccl / RCCL with fp32
and TF32 off, which is the GPU smoke (2 and 4 GPUs on the tiny Wan model: its cases and ``pp4_uneven`` passed on MI355X; the other cases have not been run on a GPU, and real model sizes and the shipped example configs are not yet validated on GPU).

``run(rank, world, init_file, case, result_dir, device="cpu")``. The reference (``_reference``) is the plain ``DiffusersEngine`` on the whole
model in one process: for every data-parallel rank ``d`` it feeds the same micro-batches (distinct latents and text per
micro-batch and per ``d``) with the noise generator ``seed + d`` that the loop would use, accumulating
``loss / (dp * M)``. The pipeline run (``PipelineEngine``, FSDP2 per stage) must give the same loss of every step, the
same global gradient norm (with the clip active), every parameter gradient of step 0, the same noise-generator state and
the same final weights. Cases are ``CASES``; the others are the named functions below. FSDP2 collectives are counted per step (``_count_collectives``).
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

LAYERS = 4
LR = 1e-3
STEPS = 3
SEED = 7
RTOL = 1e-5
CLIP = 0.02  # below the global norm of every case (asserted), so the clip is active

CASES = {
    "pp2_gpipe": dict(world=2, pp=2, M=2, schedule="gpipe"),
    "pp2_1f1b": dict(world=2, pp=2, M=2, schedule="1f1b"),
    "pp2_1f1b_m4": dict(world=2, pp=2, M=4, schedule="1f1b"),
    "pp4": dict(world=4, pp=4, M=4, schedule="1f1b"),
    "pp2_dp2": dict(world=4, pp=2, dp_shard=2, M=2, schedule="1f1b", policy_defaults=True),
    "pp2_dp2_m4": dict(world=4, pp=2, dp_shard=2, M=4, schedule="1f1b", policy_defaults=True),
    "pp2_dp2_forcesum": dict(world=4, pp=2, dp_shard=2, M=2, schedule="gpipe", force_sum=True, impl="auto"),
    "pp2_hsdp": dict(world=4, pp=2, dp_replicate=2, M=2, schedule="1f1b", policy_defaults=True),
    "pp2_ac": dict(world=2, pp=2, M=2, schedule="1f1b", ac=True, skip_last=1),
    "pp2_dynamic": dict(world=2, pp=2, M=2, schedule="1f1b", metadata="dynamic"),
    "pp2_dp2_dynamic": dict(world=4, pp=2, dp_shard=2, M=2, schedule="gpipe", metadata="dynamic"),
    # an uneven explicit split of 6 blocks over 4 stages (the shipped 30-block pp4 config is 7/8/8/7)
    "pp4_uneven": dict(world=4, pp=4, M=4, schedule="1f1b", layers=6, split=[2, 1, 1, 2]),
    # less work on the first and last stage: 8 blocks over 3 stages with first_stage_blocks / last_stage_blocks = 2 (2/4/2);
    # the per-micro-batch losses of step 0 are bitwise the one-process run's, the gradients agree to 1e-6
    "pp3_first_last2": dict(
        world=3,
        pp=3,
        M=4,
        schedule="1f1b",
        layers=8,
        first=2,
        last=2,
        balance="cost",
        expect=[2, 4, 2],
        micro_losses=True,
        grad_rtol=1e-6,
    ),
}


# ------------------------------------------------------------------------------------------------ harness

_DEVICE = "cpu"  #: set per worker process by ``run`` ("cpu": gloo, "cuda": nccl / RCCL)
WORLDS = {  # processes of the cases that are not in CASES
    "mesh": 4, "replay": 2, "buffer": 2, "bf16": 2, "nonfinite": 2, "export": 4, "ckpt": 4, "exhaust": 2,
    "trainer": 2, "trainer_shapes": 2, "shapes": 4, "fsdp_guard": 2, "ckpt_layout": 4, "ckpt_rng": 4,
}  # fmt: skip
#: what the 4-GPU RCCL replay runs (the CPU equivalence cases, plus the collective counts; ``trainer`` is the one case that
#: builds the model through the attention hook, with the backend key unset, so on a GPU the pipeline runs the default backend)
GPU_SMOKE = [
    "pp2_gpipe", "pp2_1f1b_m4", "pp4", "pp2_dp2", "pp2_dp2_m4", "pp2_hsdp", "pp2_ac", "pp2_dynamic", "ckpt",
    "export", "nonfinite", "shapes", "fsdp_guard", "trainer",
]  # fmt: skip


def run(rank, world, init_file, case, result_dir, device="cpu"):
    global _DEVICE
    _DEVICE = device
    if device == "cuda":
        torch.cuda.set_device(rank)
        # fp32 means fp32: no TF32 in matmuls or convolutions (the CPU tolerances are the gates)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world,
            device_id=torch.device("cuda", rank),
            init_method=f"file://{init_file}",
        )
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        try:
            if case in CASES:
                _equivalence(rank, world, result_dir, CASES[case])
            else:
                {
                    "mesh": _mesh,
                    "replay": _replay,
                    "buffer": _buffer,
                    "bf16": _bf16,
                    "nonfinite": _nonfinite,
                    "export": _export,
                    "ckpt": _ckpt,
                    "exhaust": _exhaust,
                    "trainer": _trainer_case,
                    "trainer_shapes": _trainer_shapes,
                    "shapes": _shapes,
                    "fsdp_guard": _fsdp_guard,
                    "ckpt_layout": _ckpt_layout,
                    "ckpt_rng": _ckpt_rng,
                }[case](rank, world, result_dir)
        except BaseException:
            import traceback

            print(
                f"[pp_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            raise
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _mesh_for(world, pp, dp_shard=None, dp_replicate=1):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    return build_mesh(resolve_dims(world, dp_replicate=dp_replicate, dp_shard=dp_shard, pp=pp), _DEVICE)


def _load_options(spec, pp):
    """The options of a case; with ``policy_defaults`` the PP perf-policy defaults are resolved and applied (not
    hand-set), as the trainer does."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    parallel = {"sharding": "zero3"}
    if spec.get("ac"):
        parallel["activation_checkpointing"] = True
    if spec.get("skip_last"):
        parallel["activation_checkpointing_skip_last_blocks"] = spec["skip_last"]
    sections = {"primus_diffusion_parallel": parallel, "primus_diffusion_attention": {"backend": "sdpa"}}
    pp_opts = {"schedule": spec.get("schedule", "1f1b"), "stage_metadata": spec.get("metadata", "static")}
    if spec.get("split"):
        pp_opts["split"] = list(spec["split"])
    for key, opt in (("first", "first_stage_blocks"), ("last", "last_stage_blocks"), ("balance", "balance")):
        if spec.get(key) is not None:
            pp_opts[opt] = spec[key]
    if pp > 1:
        sections["primus_diffusion_pp"] = pp_opts
    options.load(sections)
    if pp > 1:
        res = policy.resolve(policy.Facts(fsdp=True, pp=pp, has_wrap_units=True), {})
        policy.apply(res)  # pp > 1: reshard_after_forward false unless the user set it, under either policy
        assert options.flag("primus_diffusion_parallel.reshard_after_forward", True) is False
        assert res.value(policy.K_FOLD) is False and res.value(policy.K_SYNC) is False


def _module(layers=LAYERS):
    torch.manual_seed(0)
    return tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=layers))  # the same weights on every rank


def _engine(pm, pp, spec, autocast=None, max_norm=CLIP, config=None):
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    set_parallel_mesh(pm)
    _load_options(spec, pp)
    cfg = EngineConfig(
        lr=LR, max_grad_norm=max_norm, device=_DEVICE, optimizer_impl=spec.get("impl", "torch")
    )
    cfg.autocast_dtype = autocast
    eng = (PipelineEngine if pp > 1 else DiffusersEngine)(_module(spec.get("layers", LAYERS)), cfg)
    eng.initialize()
    if spec.get(
        "force_sum"
    ):  # gloo has no PREMUL_SUM; the divide factor equals the group size, the gloo-safe reduce mode
        from torch.distributed.fsdp import FSDPModule

        for m in eng.module.modules():
            if isinstance(m, FSDPModule):
                m.set_force_sum_reduction_for_comms(True)
    return eng


def _batch(index):
    x0, _, cond = tm.wan_batch(batch_size=1, seed=index)
    return {"latents": x0, "conditioning": cond}


def _index(step, j, d, M, dp):
    return (step * M + j) * dp + d


def _name(n):
    return n.replace("_checkpoint_wrapped_module.", "")


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().clone()


def _own_params(eng):
    return {_name(n): _full(p) for n, p in eng.module.named_parameters()}


def _reference(dp, M, steps=STEPS, max_norm=CLIP, layers=LAYERS):
    """One process, the whole model: every dp rank's micro-batches with the generators the loop would hold."""
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    # a one-rank layout without a device mesh: the engine wants a layout on several ranks, and no hook wraps it
    set_parallel_mesh(ParallelMesh(ParallelDims(), None))
    eng = DiffusersEngine(_module(layers), EngineConfig(lr=LR, max_grad_norm=max_norm, device=_DEVICE))
    eng.initialize()
    obj = FlowMatchingObjective()
    gens = [torch.Generator().manual_seed(SEED + d) for d in range(dp)]
    ref = dict(losses=[], norms=[], metrics=[], grads0=None, micro=[])
    for step in range(steps):
        eng.optimizer_zero_grad()
        mean, metrics, micro = 0.0, {}, []
        for d in range(dp):
            for j in range(M):
                out = eng.forward_backward_batch(
                    _batch(_index(step, j, d, M, dp)),
                    objective_loss(obj, gens[d]),
                    loss_scale=1.0 / (dp * M),
                )
                mean += out["loss"] / (dp * M)
                micro.append(float(out["loss"]))
                metrics[d] = out["metrics"]  # the last micro-batch's, as the loop keeps them
        if step == 0:
            ref["grads0"] = {n: p.grad.detach().clone() for n, p in eng.module.named_parameters()}
        ref["norms"].append(eng.optimizer_step())
        eng.lr_scheduler_step()
        ref["losses"].append(mean)
        ref["micro"].append(micro)
        ref["metrics"].append(metrics)
    ref["params"] = {n: p.detach().clone() for n, p in eng.module.named_parameters()}
    ref["gen_states"] = [g.get_state() for g in gens]
    return ref


def _train_pp(eng, pm, M, steps=STEPS, grads_at=0):
    """The loop's micro-batch protocol on the pipeline engine, by hand. Returns per-step records (with the collective
    counts of each step)."""
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    recs = []
    for step in range(steps):
        counts: dict = {}
        with _count_collectives(counts):
            rec = _one_pp_step(eng, pm, M, step, grads_at, obj, gen)
        rec["counts"] = counts
        recs.append(rec)
    return recs, gen


def _one_pp_step(eng, pm, M, step, grads_at, obj, gen):
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss

    eng.optimizer_zero_grad()
    total, metrics, returned = 0.0, {}, []
    for j in range(M):
        out = eng.forward_backward_batch(
            _batch(_index(step, j, pm.dp_rank, M, pm.dp_size)),
            objective_loss(obj, gen),
            loss_scale=1.0 / M,
        )
        returned.append(out)
        total += out["loss"] / M
        metrics.update(out["metrics"])
    rec = dict(loss=total, metrics=metrics, returned=returned, loss_calls=eng.loss_calls)
    if pm.is_last_stage:  # each micro-batch's loss as the objective returned it (the closure's record)
        rec["micro"] = [float(eng._unscaled[i]) for i in range(M)]
    if step == grads_at:
        rec["grads"] = {
            _name(n): _full(p.grad) for n, p in eng.module.named_parameters() if p.grad is not None
        }
    rec["norm"] = eng.optimizer_step()
    eng.lr_scheduler_step()
    return rec


# torch 2.14's FSDP2 issues ``all_gather_single`` / ``reduce_scatter_single``; the older names are kept for other builds
_COUNTED = (
    "all_gather_single",
    "reduce_scatter_single",
    "all_gather_into_tensor",
    "reduce_scatter_tensor",
    "all_reduce",
)


@contextlib.contextmanager
def _count_collectives(counts):
    """Count the collectives the process issues (FSDP2's all-gathers and reduce-scatters, the HSDP and norm all-reduces)."""
    orig = {n: getattr(dist, n) for n in _COUNTED if hasattr(dist, n)}

    def wrap(name):
        def f(*a, **k):
            counts[name] = counts.get(name, 0) + 1
            return orig[name](*a, **k)

        return f

    for n in orig:
        setattr(dist, n, wrap(n))
    try:
        yield counts
    finally:
        for n, fn in orig.items():
            setattr(dist, n, fn)


def _fsdp_groups(eng):
    """The FSDP parameter groups of this stage (units and the root, when it owns parameters of its own) and whether each
    one keeps its parameters gathered after the forward (``post_forward_mesh_info is None``)."""
    from torch.distributed.fsdp import FSDPModule

    out = []
    for name, m in eng.module.named_modules():
        if isinstance(m, FSDPModule):
            group = m._get_fsdp_state()._fsdp_param_group
            if group is not None:
                out.append((name, group.post_forward_mesh_info is None))
    return out


def _close(a, b, what, rtol=RTOL, atol=0.0):
    err = float((a - b).abs().max())
    assert err <= rtol * float(b.abs().max()) + atol + 1e-12, (what, err, float(b.abs().max()))


# ------------------------------------------------------------------------------------------------ equivalence cases


def _equivalence(rank, world, result_dir, spec):
    from torch.distributed.fsdp import FSDPModule

    pp, M = spec["pp"], spec["M"]
    pm = _mesh_for(world, pp, spec.get("dp_shard"), spec.get("dp_replicate", 1))
    dp = pm.dp_size
    ref = _reference(dp, M, layers=spec.get("layers", LAYERS))
    assert ref["norms"][0] > CLIP and ref["norms"][-1] > CLIP, ref[
        "norms"
    ]  # the clip is active in every step

    eng = _engine(pm, pp, spec)
    assert isinstance(eng._base_model(), FSDPModule) and eng.module.pp_stage == (pm.pp_rank, pp)
    plan = spec.get("split") or spec.get("expect")
    if plan:  # the stage plan: this stage holds exactly its contiguous slice of the blocks
        starts = [sum(plan[:i]) for i in range(pp)]
        want = list(range(starts[pm.pp_rank], starts[pm.pp_rank] + plan[pm.pp_rank]))
        assert sorted(int(k) for k in eng.module.blocks) == want, (pm.pp_rank, list(eng.module.blocks), want)
    recs, gen = _train_pp(eng, pm, M)

    # every rank holds the same loss and the metrics of the last stage
    mine = [r["loss"] for r in recs]
    allv = [None] * world
    dist.all_gather_object(allv, mine)
    assert all(v == allv[0] for v in allv), allv  # bitwise: the step guards decide alike on every rank
    for step, rec in enumerate(recs):
        _close(torch.tensor(rec["loss"]), torch.tensor(ref["losses"][step]), ("loss", step))
        want = ref["metrics"][step][pm.dp_rank]
        for k in ("loss", "sigma_mean"):
            assert abs(rec["metrics"][k] - want[k]) <= RTOL * abs(want[k]) + 1e-12, (
                rank,
                step,
                k,
                rec["metrics"],
                want,
            )
        # the global clipped norm: the all-reduced squared norm, not one stage's
        _close(torch.tensor(rec["norm"]), torch.tensor(ref["norms"][step]), ("grad_norm", step))
    # buffering contract: M - 1 zero returns, then the sum of the micro-batch losses
    for rec in recs:
        assert [o["loss"] for o in rec["returned"][:-1]] == [0.0] * (M - 1) and rec["returned"][-1][
            "loss"
        ] > 0
        assert all(o["metrics"] == {} for o in rec["returned"][:-1])
    if spec.get("micro_losses") and pm.is_last_stage:
        # step 0 runs on the initial weights: the pipeline's per-micro-batch losses are the single process's, bit for bit
        assert recs[0]["micro"] == ref["micro"][0], (recs[0]["micro"], ref["micro"][0])
        for step in range(
            1, len(recs)
        ):  # later steps follow the optimizer update, which may differ in the last ulp
            for got, want in zip(recs[step]["micro"], ref["micro"][step]):
                assert abs(got - want) <= RTOL * abs(want) + 1e-12, (step, got, want)
    # every parameter's gradient of step 0 (incl. condition_embedder.*, patch_embedding.*, scale_shift_table)
    grads = recs[0]["grads"]
    assert set(grads) == {_name(n) for n, _ in eng.module.named_parameters()}, set(grads)
    for n, g in grads.items():
        _close(g, ref["grads0"][n], ("grad", n), rtol=spec.get("grad_rtol", RTOL))
    owned = list(grads)
    allowned = [None] * world
    dist.all_gather_object(allowned, owned)
    assert sorted({n for o in allowned for n in o}) == sorted(
        ref["grads0"]
    ), "the stages together hold every parameter"
    # final weights
    for n, p in _own_params(eng).items():
        assert torch.allclose(p, ref["params"][n], rtol=1e-4, atol=1e-5), (
            "weight",
            n,
            float((p - ref["params"][n]).abs().max()),
        )
    # the loop generator advanced exactly as the one-process run's
    assert torch.equal(gen.get_state(), ref["gen_states"][pm.dp_rank])
    # the closure saw exactly M real calls per step on the last stage (dynamic inference: one extra at step 1)
    calls = [r["loss_calls"] for r in recs]
    extra = 1 if spec.get("metadata") == "dynamic" else 0
    assert calls == ([0] * len(recs) if not pm.is_last_stage else [M + extra] + [M] * (len(recs) - 1)), (
        rank,
        calls,
    )
    if spec.get("ac"):
        _assert_ac_wrapping(eng, pm, pp, skip_last=spec["skip_last"])
    if spec.get(
        "policy_defaults"
    ):  # FSDP2 per stage: the policy default left the stage resident, not resharded
        assert not options_flag_reshard()
        _assert_fsdp_state_and_counts(eng, pm, spec, recs)


#: the all-reduces of a step that are not FSDP's: the squared-norm reduction over the stage mesh (grad_norm_sq_by_mesh), the
#: global-norm all-reduce over the PP group and the loss's data-parallel mean (``_dp_sum``)
_STEP_ALL_REDUCES = 3


def _assert_fsdp_state_and_counts(eng, pm, spec, recs):
    """The FSDP2 state and the collectives of a steady-state step. Every FSDP group (the units and the root) keeps its
    parameters gathered after the forward (``post_forward_mesh_info is None``: the ``reshard_after_forward: false`` pin
    reached FSDP, not only the option value), and a step issues one all-gather and one reduce-scatter per group (and, under
    HSDP, one all-reduce per group on top of the step's own), **not times M**. Step 0 is skipped: it also holds the
    metadata dry run's gathers."""
    groups = _fsdp_groups(eng)
    assert groups and all(pinned for _, pinned in groups), ("a group reshards after the forward", groups)
    n = len(groups)
    shard, rep = pm.fsdp_mesh.size() // spec.get("dp_replicate", 1), spec.get("dp_replicate", 1)
    for r in recs[1:]:
        c = r["counts"]
        want = dict(
            all_gather_single=n if shard > 1 else 0,
            reduce_scatter_single=n if shard > 1 else 0,
            all_reduce=_STEP_ALL_REDUCES + (n if rep > 1 else 0),
        )
        assert {k: c.get(k, 0) for k in want} == want, (spec["M"], n, c, want)
        assert not {k for k in c if k not in want}, c  # no other collective flavour was used


def options_flag_reshard():
    from primus.backends.diffusion.diffusers import options

    return options.flag("primus_diffusion_parallel.reshard_after_forward", True)


def _assert_ac_wrapping(eng, pm, pp, skip_last):
    """the AC hook ran before the split, so ``skip_last_blocks`` counts over all blocks: the last block of the
    model (on the last stage) is unwrapped, every other block is wrapped."""
    blocks = {int(k): b for k, b in eng.module.blocks.items()}
    for i, b in blocks.items():
        wrapped = hasattr(b, "_checkpoint_wrapped_module")
        assert wrapped == (i < LAYERS - skip_last), (pm.pp_rank, i, wrapped)


# ------------------------------------------------------------------------------------------------ on real groups


def _mesh(rank, world, result_dir):
    pm = _mesh_for(world, 2, dp_shard=2)
    assert pm.mesh.mesh_dim_names == ("pp", "dp_replicate", "dp_shard", "ring", "ulysses", "tp")
    stage = rank // 2
    assert pm.pp_rank == stage and pm.dims.pp == 2 and pm.is_first_stage == (stage == 0)
    assert pm.is_last_stage == (stage == 1)
    assert dist.get_process_group_ranks(pm.pp_group) == [
        rank % 2,
        rank % 2 + 2,
    ]  # one rank per stage, same dp coordinate
    assert dist.get_process_group_ranks(pm.dp_group) == [stage * 2, stage * 2 + 1]
    assert dist.get_process_group_ranks(pm.mesh["dp_shard_cp"].get_group()) == [stage * 2, stage * 2 + 1]
    assert pm.dp_rank == rank % 2 and pm.dp_size == 2  # PP peers share dp_rank
    assert pm.dims.is_mp_src(rank) == (stage == 0) and pm.dims.is_loss_holder(rank) == (stage == 1)
    assert pm.fsdp_mesh.size() == 2 and pm.pp_mesh.size() == 2
    assert pm.mesh["pp"]._get_root_mesh() is pm.mesh["dp_shard_cp"]._get_root_mesh()


# ------------------------------------------------------------------------------------------------ replay


def _replay(rank, world, result_dir):
    """the noise and sigma the first stage feeds and the ones the last stage's loss replays are bitwise equal
    (across ranks, over several steps), with the loop generator advancing exactly M times per step; also after a
    rollback-style reseed."""
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M = 2
    pm = _mesh_for(world, 2, dp_shard=1)
    seen = []

    class Recording(FlowMatchingObjective):
        def noise_batch(self, batch, generator=None):
            out = super().noise_batch(batch, generator)
            seen.append(tuple(t.clone() for t in out))
            return out

    eng = _engine(pm, 2, CASES["pp2_gpipe"])
    obj = Recording()
    gen = torch.Generator().manual_seed(SEED)
    eng.bind_pipeline(obj, gen, M)
    ref_gen = torch.Generator().manual_seed(SEED)
    for step in range(3):
        if (
            step == 2
        ):  # a rollback reseeds the loop generator in place (loop.py): the engine holds the same object
            gen.manual_seed(SEED + 1_000_003)
            ref_gen.manual_seed(SEED + 1_000_003)
        eng.optimizer_zero_grad()
        seen.clear()
        for j in range(M):
            eng.forward_backward_batch(_batch(step * M + j), objective_loss(obj, gen), loss_scale=1.0 / M)
        pre, replay = seen[:M], seen[M:]  # M pre-draws, then (last stage only) the replays
        if pm.is_last_stage:
            assert len(replay) == M
            for a, b in zip(pre, replay):
                assert all(
                    torch.equal(x, y) for x, y in zip(a, b)
                ), "the replayed noise is bitwise the pre-drawn noise"
        else:
            assert replay == []
        # the generator advanced exactly as a one-process run's draws (M noise_batch calls per step)
        ref_obj = FlowMatchingObjective()
        for j in range(M):
            ref_obj.noise_batch(_batch(step * M + j), ref_gen)
        assert torch.equal(gen.get_state(), ref_gen.get_state())
        # stage 0's xt/sigma equal the last stage's pre-draw (same dp_rank, same seed)
        flat = torch.cat([torch.cat([t.flatten().double() for t in m]) for m in pre]).to(_DEVICE)
        both = [torch.zeros_like(flat) for _ in range(world)]
        dist.all_gather(both, flat)
        assert torch.equal(both[0], both[1])
        eng.optimizer_step()


# ------------------------------------------------------------------------------------------------ buffering


def _buffer(rank, world, result_dir):
    """The ``PipelineEngine`` buffering contract: a half accumulation is dropped by ``optimizer_zero_grad``
    (a step that ends early or is dropped), runs no schedule, and leaves the next step exactly as a fresh one.
    """
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M = 2
    spec = CASES["pp2_gpipe"]
    pm = _mesh_for(world, 2, dp_shard=1)
    ref = _reference(1, M, steps=1)  # (clears the process-wide mesh: build the pipeline engine after it)
    eng = _engine(pm, 2, spec)
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED)
    eng.bind_pipeline(obj, gen, M)
    fn = objective_loss(obj, gen)
    out = eng.forward_backward_batch(_batch(0), fn, loss_scale=0.5)
    assert out == {"loss": 0.0, "metrics": {}} and len(eng._buffer) == 1
    assert eng._schedule is None and eng.loss_calls == 0  # nothing ran yet
    eng.optimizer_zero_grad()  # data exhausted / step dropped: the half accumulation is dropped
    assert eng._buffer == [] and eng._schedule is None
    # a fresh step after the drop equals a step that never saw the half accumulation: same gen state => compare to ref
    gen.manual_seed(SEED)
    for j in range(M):
        out = eng.forward_backward_batch(_batch(j), fn, loss_scale=0.5)
    assert abs(out["loss"] / M - ref["losses"][0]) <= RTOL * abs(ref["losses"][0])
    for n, p in eng.module.named_parameters():
        _close(_full(p.grad), ref["grads0"][_name(n)], ("grad", n))
    # a loss_scale other than 1 / M reaches the gradients (the loop always passes 1 / M, so the factor is otherwise 1)
    eng.optimizer_zero_grad()
    gen.manual_seed(SEED)
    for j in range(M):
        eng.forward_backward_batch(_batch(j), fn, loss_scale=0.25)
    for n, p in eng.module.named_parameters():
        _close(_full(p.grad), 0.5 * ref["grads0"][_name(n)], ("scaled grad", n))
    # the reported loss is the objective's, not scaled by the loss_scale (0.25 here, so the gradient factor is 0.5)
    eng.optimizer_zero_grad()
    gen.manual_seed(SEED)
    outs = [eng.forward_backward_batch(_batch(j), fn, loss_scale=0.25) for j in range(M)]
    assert abs(outs[-1]["loss"] / M - ref["losses"][0]) <= RTOL * abs(ref["losses"][0]), outs
    # a micro-batch with another latent shape is refused (the stage metadata is fixed at the first step); the
    # refusal comes with the M-th micro-batch, from every rank together (see ``_shapes``)
    eng.optimizer_zero_grad()
    x0, _, cond = tm.wan_batch(batch_size=1, seed=0)
    bad = {"latents": torch.randn(1, 4, 2, 8, 4), "conditioning": cond}
    assert eng.forward_backward_batch(bad, fn, loss_scale=0.5) == {"loss": 0.0, "metrics": {}}
    try:
        eng.forward_backward_batch(bad, fn, loss_scale=0.5)
        raise AssertionError("a second latent shape must be refused")
    except ValueError as exc:
        assert "one latent shape per run" in str(exc) and "single latent shape" in str(exc)
        assert "set data.bucketing" not in str(exc)
    assert eng._buffer == []


def _shapes(rank, world, result_dir):
    """Mismatched shapes: PP2 x dp2, one step fine, then data-parallel index 1 gets a micro-batch with another latent shape. Every one of
    the four ranks must raise the same ``ValueError`` at that step (no rank raises alone and leaves the others waiting in
    p2p or a collective; a deadlock would hit the join timeout of the test)."""
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M = 2
    pm = _mesh_for(world, 2, dp_shard=2)
    eng = _engine(pm, 2, CASES["pp2_dp2"])
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    fn = objective_loss(obj, gen)
    eng.optimizer_zero_grad()
    for j in range(M):
        eng.forward_backward_batch(_batch(j * pm.dp_size + pm.dp_rank), fn, loss_scale=1.0 / M)
    eng.optimizer_step()
    eng.optimizer_zero_grad()
    bad = {"latents": torch.randn(1, 4, 2, 8, 4), "conditioning": _batch(0)["conditioning"]}
    raised = None
    try:
        for j in range(M):
            b = bad if (pm.dp_rank == 1 and j == M - 1) else _batch(100 + j)
            eng.forward_backward_batch(b, fn, loss_scale=1.0 / M)
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None and "one latent shape per run" in raised, (rank, raised)
    seen = [None] * world
    dist.all_gather_object(seen, raised is not None)
    assert all(seen), seen  # every rank raised
    assert eng._buffer == [] and eng._shape_error is None


def _fsdp_guard(rank, world, result_dir):
    """FSDP-root guard: a stage module that is not an FSDP root is refused when the schedule is built (torch would otherwise take its
    plain path silently: FSDP's own hooks reduce after every micro-batch)."""
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    class Plain(torch.nn.Module):  # delegates everything, but is not an FSDPModule
        def __init__(self, inner):
            super().__init__()
            self.inner = inner  # registered: the parameters are still the stage's

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.inner, name)

    M = 2
    pm = _mesh_for(world, 2, dp_shard=1)
    eng = _engine(pm, 2, CASES["pp2_gpipe"])
    eng.module = Plain(eng.module)
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED)
    eng.bind_pipeline(obj, gen, M)
    eng.optimizer_zero_grad()
    try:
        for j in range(M):
            eng.forward_backward_batch(_batch(j), objective_loss(obj, gen), loss_scale=1.0 / M)
        raise AssertionError("a non-FSDP stage module must be refused")
    except RuntimeError as exc:
        assert "not an FSDPModule" in str(exc), exc


def _exhaust(rank, world, result_dir):
    """The buffering contract through the real loop: the data ends in the middle of an accumulation. The buffered micro-batch is dropped,
    no schedule runs for it, the run ends cleanly and the earlier steps are intact."""
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    M = 2
    pm = _mesh_for(world, 2, dp_shard=1)
    eng = _engine(pm, 2, CASES["pp2_gpipe"])
    obj = FlowMatchingObjective()
    loop = TrainerLoop(
        eng, obj, CallableSource(lambda i: _batch(i), length=2 * M + 1), steps=5, grad_accum=M, seed=SEED,
        extension_points=ExtensionPoints(),
    )  # fmt: skip
    eng.bind_pipeline(obj, loop.generator, M)
    loop.run(resume=False)
    assert (
        loop.step == 2 and len(loop.history) == 2
    )  # two full accumulations, then the third micro-batch is dropped
    assert eng._buffer == [] and eng.skipped_steps == 0
    assert all(h["loss"] == h["loss"] for h in loop.history)


# ------------------------------------------------------------------------------------------------ bf16


def _bf16(rank, world, result_dir):
    """CPU autocast bf16: the stage metadata comes from the real dry run under autocast (a dtype mismatch would
    raise in torch's runtime validation); the loss and gradients are finite and match a one-process bf16 run.
    """
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M = 2
    spec = CASES["pp2_1f1b"]
    set_parallel_mesh(ParallelMesh(ParallelDims(), None))  # the one-process reference: a one-rank layout
    ref = DiffusersEngine(_module(), EngineConfig(lr=LR, device=_DEVICE))
    ref.config.autocast_dtype = torch.bfloat16
    ref.initialize()
    obj, g0 = FlowMatchingObjective(), torch.Generator().manual_seed(SEED)
    ref.optimizer_zero_grad()
    rl = 0.0
    for j in range(M):
        out = ref.forward_backward_batch(_batch(j), objective_loss(obj, g0), loss_scale=1.0 / M)
        rl += out["loss"] / M
    rg = {n: p.grad.detach().clone() for n, p in ref.module.named_parameters()}

    pm = _mesh_for(world, 2, dp_shard=1)
    eng = _engine(pm, 2, spec, autocast=torch.bfloat16, max_norm=None)
    recs, _ = _train_pp(eng, pm, M, steps=1)
    loss = recs[0]["loss"]
    assert loss == loss and abs(loss - rl) <= 5e-2 * abs(rl), (loss, rl)
    for n, g in recs[0]["grads"].items():
        assert torch.isfinite(g).all(), n
        assert float((g - rg[n]).norm()) <= 0.1 * float(rg[n].norm()) + 1e-6, n  # bf16 tolerance
    # the dry run's metadata: hidden and context are bf16 (autocast), the carried tensors have the real dtypes
    stage = eng._schedule._stage
    metas = stage._stage_meta.outputs if pm.pp_rank == 0 else stage._stage_meta.inputs
    assert metas is not None and any(m.dtype == torch.bfloat16 for m in metas)


# ------------------------------------------------------------------------------------------------ non-finite


def _nonfinite(rank, world, result_dir):
    """an inf gradient on stage 1 only: the all-reduced norm is inf on every stage, so both take the same skip
    decision (no update on either, counted once); with ``skip_nonfinite_grad`` off both raise."""
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M = 2
    for strict in (False, True):
        pm = _mesh_for(world, 2, dp_shard=1)
        eng = _engine(pm, 2, CASES["pp2_gpipe"])
        eng.config.skip_nonfinite_grad = not strict
        obj = FlowMatchingObjective()
        gen = torch.Generator().manual_seed(SEED)
        eng.bind_pipeline(obj, gen, M)
        before = _own_params(eng)
        eng.optimizer_zero_grad()
        for j in range(M):
            eng.forward_backward_batch(_batch(j), objective_loss(obj, gen), loss_scale=1.0 / M)
        if pm.pp_rank == 1:
            next(iter(eng.module.parameters())).grad.to_local().fill_(float("inf"))
        if strict:
            try:
                eng.optimizer_step()
                raise AssertionError("both stages must raise")
            except FloatingPointError as exc:
                assert "non-finite" in str(exc)
            continue
        gn = eng.optimizer_step()
        assert gn == float("inf") and eng.skipped_steps == 1 and eng.global_step == 0
        after = _own_params(eng)
        assert all(torch.equal(after[n], before[n]) for n in before)  # no update on any stage
        eng.lr_scheduler_step()  # a skipped step does not advance the schedule
        dist.barrier()
        flags = [None] * world
        dist.all_gather_object(flags, (eng.skipped_steps, eng.global_step, gn))
        assert all(f == flags[0] for f in flags), flags


# ------------------------------------------------------------------------------------------------ export


def _export(rank, world, result_dir):
    """``get_per_tensor_param`` yields every stage's tensors on global rank 0 only (the rest drain); the unchanged
    ``write_export`` writes one file; ``save_pretrained`` loads with stock ``from_pretrained``; rank0_only=False refused.
    """
    from diffusers import WanTransformer3DModel
    from safetensors.torch import load_file

    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.export.writer import (
        FULL_FILE,
        write_export,
    )

    with contextlib.suppress(Exception):  # already registered in this process
        registry.register_model(WanTransformer3DModel, name="tiny-wan")(tm.TinyWan)
    M = 2
    pm = _mesh_for(world, 2, dp_shard=2)
    eng = _engine(pm, 2, CASES["pp2_dp2"])
    _train_pp(eng, pm, M, steps=2)
    mine = {n: p.cpu() for n, p in _own_params(eng).items()}
    union = [None] * world
    dist.all_gather_object(union, mine)
    want = {}
    for part in union:
        want.update(part)  # the stages' disjoint names together are the whole state
    assert len(want) == len(_module().state_dict())
    tensors, peft = eng.get_per_tensor_param(to_cpu=True, rank0_only=True, dtype=torch.float32)
    assert peft is None
    got = dict(tensors)  # every rank iterates (the gathers are collectives)
    if rank == 0:
        assert set(got) == set(want), set(got) ^ set(want)
        assert all(torch.equal(got[n], want[n]) for n in want)
    else:
        assert got == {}  # only global rank 0 receives
    try:
        eng.get_per_tensor_param(rank0_only=False)
        raise AssertionError("rank0_only=False must be refused under PP")
    except NotImplementedError as exc:
        assert "rank 0" in str(exc)
    path = write_export(eng, os.path.join(result_dir, "export"))
    eng.save_pretrained(os.path.join(result_dir, "final"))
    if rank == 0:
        assert path.endswith(FULL_FILE)
        state = load_file(path)
        assert set(state) == set(want) and all(torch.equal(state[n], want[n]) for n in want)
        loaded = WanTransformer3DModel.from_pretrained(os.path.join(result_dir, "final"))
        sd = loaded.state_dict()
        assert set(sd) == set(want) and all(torch.equal(sd[n], want[n]) for n in want)
        assert os.path.exists(os.path.join(result_dir, "final", "primus_wan.json"))
        # config.json names the stock class, not the Primus subclass
        with open(os.path.join(result_dir, "final", "config.json")) as f:
            assert json.load(f)["_class_name"] == "WanTransformer3DModel"
        from diffusers import AutoModel

        assert type(AutoModel.from_pretrained(os.path.join(result_dir, "final"))) is WanTransformer3DModel
    else:
        assert path is None
    dist.barrier()


# ------------------------------------------------------------------------------------------------ checkpoint


def _loop(eng, pm, M, steps, out, save_steps=0, final_save=False):
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    obj = FlowMatchingObjective()
    dp = pm.dp_size
    loop = TrainerLoop(
        eng, obj, CallableSource(lambda i: _batch(i * dp + pm.dp_rank)), steps=steps, grad_accum=M,
        save_steps=save_steps, output_dir=out, seed=SEED + pm.dp_rank, final_save=final_save,
        extension_points=ExtensionPoints(),
    )  # fmt: skip
    if hasattr(eng, "bind_pipeline"):
        eng.bind_pipeline(obj, loop.generator, M)
    return loop


def _ckpt(rank, world, result_dir):
    """save at step 2 from PP2 x DP2 (real loop, DCP of stage-local names, one provider file per data-parallel group
    and stage), resume PP2 x DP2: steps 3.. equal the uninterrupted run exactly."""
    M = 2
    spec = CASES["pp2_dp2"]
    pm = _mesh_for(world, 2, dp_shard=2)
    out = os.path.join(result_dir, "out")

    straight = _loop(_engine(pm, 2, spec), pm, M, 3, None)
    straight.run(resume=False)
    sp = dict(_export_full(straight.engine))

    first = _loop(_engine(pm, 2, spec), pm, M, 2, out, save_steps=2)
    first.run(resume=False)
    first.engine.wait_for_checkpoint()
    step_dir = os.path.join(out, "step_2")
    assert os.path.exists(os.path.join(step_dir, "COMPLETE"))
    dist.barrier()
    files = sorted(os.listdir(step_dir))
    # one provider file per data-parallel group and stage (stage 0 keeps the name without a stage suffix)
    assert [f for f in files if f.startswith("providers_dp")] == [
        "providers_dp0.pt",
        "providers_dp0_pp1.pt",
        "providers_dp1.pt",
        "providers_dp1_pp1.pt",
    ], files

    # The layout is recorded in trainer_state.pt
    meta = torch.load(os.path.join(step_dir, "trainer_state.pt"), weights_only=False)
    assert meta["extra"]["pp_layout"] == {
        "pp": 2, "split": [[0, 1], [2, 3]], "schedule": "1f1b", "stage_size": 2,
    }, meta["extra"]["pp_layout"]  # fmt: skip

    second = _loop(_engine(pm, 2, spec), pm, M, 3, out)
    with torch.no_grad():  # a different starting point: the load must restore everything
        for p in second.engine.module.parameters():
            p.to_local().add_(1.0)
    second.run(resume=True)
    assert [h["loss"] for h in second.history] == [h["loss"] for h in straight.history][2:]  # exact
    got = dict(_export_full(second.engine))
    if rank == 0:
        assert all(torch.equal(got[n], sp[n]) for n in sp)
        torch.save(
            {"params": sp, "losses": [h["loss"] for h in straight.history]},
            os.path.join(result_dir, "straight.pt"),
        )
    dist.barrier()


def _ckpt_layout(rank, world, result_dir):
    """Checkpoint layout: a checkpoint written under PP2 (split 2+2) is refused, with a readable error on every rank, by a PP2 run with
    another split (1+3), and a checkpoint without a layout record is refused by a PP run."""
    M = 2
    spec = CASES["pp2_dp2"]
    pm = _mesh_for(world, 2, dp_shard=2)
    out = os.path.join(result_dir, "out")
    first = _loop(_engine(pm, 2, spec), pm, M, 2, out, save_steps=2)
    first.run(resume=False)
    first.engine.wait_for_checkpoint()
    dist.barrier()
    other = dict(spec, split=[1, 3])
    second = _loop(_engine(pm, 2, other), pm, M, 3, out)
    try:
        second.run(resume=True)
        raise AssertionError("another block split must be refused on resume")
    except ValueError as exc:
        assert "another pipeline layout" in str(exc) and "split" in str(exc), exc
    # a checkpoint of a non-pipeline run has no layout record (every rank has read the file before rank 0 edits it)
    dist.barrier()
    if rank == 0:
        path = os.path.join(out, "step_2", "trainer_state.pt")
        meta = torch.load(path, weights_only=False)
        meta["extra"].pop("pp_layout")
        torch.save(meta, path)
    dist.barrier()
    third = _loop(_engine(pm, 2, spec), pm, M, 3, out)
    try:
        third.run(resume=True)
        raise AssertionError("a checkpoint without a layout record must be refused")
    except ValueError as exc:
        assert "not written by a pipeline run" in str(exc), exc


def _stage_draws(eng, pm):
    """Make every call of the engine's forward-backward draw ``1 + 2 * stage`` values from the process-wide generator,
    as a module with dropout on a stage would, so the stages draw different amounts. Returns the list the draws go to.
    """
    drawn = []
    run = eng.forward_backward_batch

    def forward_backward_batch(*args, **kwargs):
        drawn.append(torch.rand(1 + 2 * pm.pp_rank))
        return run(*args, **kwargs)

    eng.forward_backward_batch = forward_backward_batch
    return drawn


def _ckpt_rng(rank, world, result_dir):
    """Each pipeline stage resumes its own process-wide random stream. Stages draw different amounts per step, so a
    stage that loaded another stage's state would draw other values after the resume: the values drawn in step 3 of
    the resumed run equal those of the uninterrupted run on every rank, and so does the generator state at the end.
    A stage's file missing from such a checkpoint is refused, on the later stages. A checkpoint written before each stage
    kept its own (no record of it, stage 0's file only) still loads, with a warning on the later stages."""
    import logging

    M = 2
    spec = CASES["pp2_dp2"]
    pm = _mesh_for(world, 2, dp_shard=2)
    out = os.path.join(result_dir, "out")

    straight = _loop(_engine(pm, 2, spec), pm, M, 3, None)
    drawn_straight = _stage_draws(straight.engine, pm)
    straight.run(resume=False)
    end_straight = torch.get_rng_state()

    first = _loop(_engine(pm, 2, spec), pm, M, 2, out, save_steps=2)
    _stage_draws(first.engine, pm)
    first.run(resume=False)
    first.engine.wait_for_checkpoint()
    dist.barrier()
    step_dir = os.path.join(out, "step_2")
    # the stages do draw different amounts
    assert [len(d) for d in drawn_straight[:2]] == [1 + 2 * pm.pp_rank] * 2

    second = _loop(_engine(pm, 2, spec), pm, M, 3, out)
    drawn_second = _stage_draws(second.engine, pm)
    second.run(resume=True)
    assert len(drawn_second) == M  # step 3 only
    for got, want in zip(drawn_second, drawn_straight[2 * M :]):
        assert torch.equal(got, want), (pm.pp_rank, got, want)
    assert torch.equal(torch.get_rng_state(), end_straight), pm.pp_rank
    dist.barrier()
    assert [f for f in sorted(os.listdir(step_dir)) if f.startswith("providers_dp")] == [
        "providers_dp0.pt", "providers_dp0_pp1.pt", "providers_dp1.pt", "providers_dp1_pp1.pt",
    ], sorted(os.listdir(step_dir))  # fmt: skip

    # a checkpoint that lost its stage files is refused on the later stages, which have no file of their own
    assert (
        torch.load(os.path.join(step_dir, "trainer_state.pt"), weights_only=False)["providers_per_stage"]
        is True
    )
    dist.barrier()  # every rank has listed and read the directory before rank 0 takes files out of it
    if rank == 0:
        for name in os.listdir(step_dir):
            if "_pp" in name:
                os.remove(os.path.join(step_dir, name))
    dist.barrier()
    lost = _engine(pm, 2, spec)
    try:
        lost.load_checkpoint(step_dir)
        refused = False
    except FileNotFoundError as exc:
        refused = "providers_dp" in str(exc) and f"_pp{pm.pp_rank}.pt" in str(exc)
    assert refused == (pm.pp_rank > 0), pm.pp_rank
    dist.barrier()
    # an older checkpoint: no record of per-stage files, stage 0's state is all there is
    if rank == 0:
        state = torch.load(os.path.join(step_dir, "trainer_state.pt"), weights_only=False)
        del state["providers_per_stage"]
        torch.save(state, os.path.join(step_dir, "trainer_state.pt"))
    dist.barrier()
    records = []

    class _Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log = logging.getLogger("primus.backends.diffusion.diffusers.engine.engine")
    handler = _Keep(level=logging.WARNING)
    log.addHandler(handler)
    try:
        third = _loop(_engine(pm, 2, spec), pm, M, 3, out)
        third.run(resume=True)
    finally:
        log.removeHandler(handler)
    assert [h["loss"] for h in third.history] == [h["loss"] for h in straight.history][2:]
    warned = [m for m in records if "no provider state for pipeline stage" in m]
    assert bool(warned) == (pm.pp_rank > 0), (pm.pp_rank, records)


def _export_full(eng):
    tensors, _ = eng.get_per_tensor_param(to_cpu=True, rank0_only=True, dtype=torch.float32)
    return list(tensors)


# ------------------------------------------------------------------------------------------------ trainer end to end


def _trainer_shapes(rank, world, result_dir):
    _trainer_case(rank, world, result_dir, multi_shape=True)


def _trainer_case(rank, world, result_dir, multi_shape=False):
    """setup / init / train / final export of ``DiffusersTrainer`` with ``parallelism.pp_size: 2``: the engine is the pipeline
    engine, the policy pins hold, the loop runs ``M`` micro-batches per step, ``final/`` and the export are written.
    """
    from diffusers import WanTransformer3DModel

    from primus.backends.diffusion.diffusers import options, registry
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.perf import policy
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    with contextlib.suppress(Exception):  # already registered in this process
        registry.register_model(WanTransformer3DModel, name="tiny-wan")(tm.TinyWan)

    def factory(model, config):
        dp = int(config["dp_size"]), int(config["dp_rank"])
        return CallableSource(lambda i: _batch(i * dp[0] + dp[1]))

    register_data_source("tiny", factory)
    source_name = "tiny"
    if multi_shape:  # a source whose index lists two latent shapes (the shape table of the latents source)
        from types import SimpleNamespace

        def multi_factory(model, config):
            src = factory(model, config)
            src.index = SimpleNamespace(table=[(480, 832, 81), (720, 1280, 81)])
            return src

        register_data_source("tiny_multi", multi_factory)
        source_name = "tiny_multi"
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {
                "name": "tiny-wan",
                "impl": "diffusers",
                "config": {"load_from_pretrained_path": os.path.join(result_dir, "model")},
            },
            "training": {
                "steps": 3,
                "gradient_accumulation_steps": 2,
                "output_dir": os.path.join(result_dir, "out"),
                "save_steps": 0,
                "seed": SEED,
            },
            "data": {"source": source_name},
            "parallelism": {"pp_size": 2},
            "optimizer": {"lr": 1e-3, "max_grad_norm": CLIP},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
            "primus_diffusion_perf": {"policy": "performance"},
            "primus_diffusion_pp": {"schedule": "1f1b"},
            "primus_diffusion_export": {},
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    t.module_world_size = world
    try:
        t.setup()
        # the case sets no primus_diffusion_attention.backend: the default backend runs (Turbo flash where Turbo serves it,
        # as on a GPU; torch SDPA otherwise, as on the CPU)
        assert not options.explicit("primus_diffusion_attention.backend")
        assert t.pmesh.dims.pp == 2 and t.pmesh.dp_rank == 0 and t.pmesh.dp_size == 1
        pv = t.perf
        assert pv.value(policy.K_FOLD) is False and pv.value(policy.K_SYNC) is False
        assert (
            pv.value(policy.K_COMPILE) is True and pv.items[policy.K_COMPILE].source == "policy"
        )  # 1f1b: on by default
        assert pv.value(policy.K_RESHARD) is False
        assert options.flag("primus_diffusion_parallel.reshard_after_forward", True) is False
        if multi_shape:  # Mismatched shapes: refused at init on every rank alike, before any step
            try:
                t.init()
                raise AssertionError("a multi-shape data index must be refused under PP")
            except ValueError as exc:
                assert "exactly one latent shape" in str(exc), exc
            return
        t.init()
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )

        installed = attention_turbo.installed_backend()
        if rank == 0:
            print(f"[pp_worker] attention backend installed on {_DEVICE}: {installed}", flush=True)
        if (
            _DEVICE == "cuda"
        ):  # the key is unset: the default must put the Primus-Turbo flash kernel in, not torch SDPA
            assert (
                installed == "flash"
            ), f"rank {rank}: the attention hook installed {installed!r}, not 'flash'"
        from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

        assert isinstance(t.engine, PipelineEngine) and t.engine._microbatches == 2
        assert t.engine.fold_grad_clip is False and t.engine.config.sync_free is False
        t.train()
        assert t.loop.step == 3 and len(t.loop.history) == 3
        losses = [h["loss"] for h in t.loop.history]
        assert all(l == l and l > 0 for l in losses)
        # the loss the loop logs is the same on every rank (stage 0 logs the last stage's value)
        allv = [None] * world
        dist.all_gather_object(allv, losses)
        assert all(v == allv[0] for v in allv)
        assert all("grad_norm" in h and h["grad_norm"] > 0 for h in t.loop.history)
        dist.barrier()
        if rank == 0:
            final = WanTransformer3DModel.from_pretrained(os.path.join(result_dir, "out", "final"))
            assert set(final.state_dict()) == set(_module().state_dict())
            assert os.path.exists(
                os.path.join(result_dir, "out", "export", "diffusion_pytorch_model.safetensors")
            )
            assert os.path.exists(os.path.join(result_dir, "out", "step_3", "COMPLETE"))
        dist.barrier()
    finally:
        t.cleanup()


# ------------------------------------------------------------------------------------------------ spawning (tests and GPU smoke)

SPAWN_TIMEOUT_S = 420  # the slowest case runs in well under 100 s on the capped CPU container


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, world, root=None, device="cpu", timeout_s=SPAWN_TIMEOUT_S):
    """Run one case on ``world`` processes and join them with a deadline: a deadlocked pipeline (a wrong send / recv pair)
    fails with ``TimeoutError`` instead of hanging, and the processes are terminated."""
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, world, d, device, timeout_s)
    ctx = mp.spawn(run, args=(world, _rendezvous_file(), case, root, device), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"pipeline case {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


def case_world(case):
    return CASES[case]["world"] if case in CASES else WORLDS[case]


def main(argv=None):
    """``python -m tests.unit_tests...pp_worker --device cuda [--cases gpu-smoke|all|a,b]``: the GPU smoke (2 and 4 GPUs on the tiny Wan model; it and
    ``pp4_uneven`` passed on MI355X, the other cases have not been run on a GPU, and real sizes are not yet validated). The device is a worker argument, not an environment switch. Exit 0 when every selected case passed.
    """
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument(
        "--cases", default="gpu-smoke", help="gpu-smoke (default), all, or a comma list of case names"
    )
    ap.add_argument("--timeout-s", type=int, default=900, help="per case")
    args = ap.parse_args(argv)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    names = (
        GPU_SMOKE
        if args.cases == "gpu-smoke"
        else (list(CASES) + list(WORLDS) if args.cases == "all" else args.cases.split(","))
    )
    failed = []
    for case in names:
        world = case_world(case)
        if device == "cuda" and torch.cuda.device_count() < world:
            print(f"SKIP {case}: needs {world} GPUs, {torch.cuda.device_count()} visible", flush=True)
            continue
        t0 = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as d:
                if case in ("trainer", "trainer_shapes"):
                    tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=LAYERS)).save_pretrained(d + "/model")
                spawn_case(case, world, d, device, args.timeout_s)
            print(f"PASS {case} ({device}, {world} procs, {time.monotonic() - t0:.0f} s)", flush=True)
        except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
            failed.append(case)
            print(f"FAIL {case} ({device}): {type(exc).__name__}: {exc}", flush=True)
    print(f"GPU_SMOKE_RESULT device={device} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
