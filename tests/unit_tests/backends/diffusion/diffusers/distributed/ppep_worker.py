###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Runs of pipeline parallelism x expert parallelism on the tiny Nucleus-Image MoE (4 layers, block 0 dense, 8 experts),
against one-process gradient accumulation with replicated experts. Gloo / CPU / fp32 (the unit tests); ``--device cuda``
(``python -m ...ppep_worker``) runs the same cases on nccl / RCCL with TF32 off (the GPU smoke cases; not run yet).

It is ``pp_worker`` (the pipeline harness) and ``ep_worker`` (the expert harness) put together: the reference is the plain
``DiffusersEngine`` on the whole model in one process (``ep_worker._reference``: every data-parallel rank's micro-batches with
the generators the loop would hold, ``loss / (dp * M)``); the run is ``PipelineEngine`` with the expert mesh carved per stage.
It must give the same loss of every step, the same global gradient norm (clip active), every parameter gradient of step 0
(expert gradients gathered with ``full_tensor`` over the stage's expert mesh), the same noise-generator state and the same
final weights. ``pp4_dp2_ep2`` has a dense-only first stage (block 0 is dense, one block per stage): it holds no experts and no
expert FSDP unit.
"""

import argparse
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker as ew
from tests.unit_tests.backends.diffusion.diffusers.distributed import pp_worker as pw

LAYERS = ew.LAYERS
LR, STEPS, SEED, RTOL, CLIP = ew.LR, ew.STEPS, ew.SEED, ew.RTOL, ew.CLIP

CASES = {
    "pp2_dp2_ep2": dict(world=4, pp=2, ep=2, M=2, schedule="1f1b"),
    "pp2_dp2_ep2_gpipe": dict(world=4, pp=2, ep=2, M=2, schedule="gpipe"),
    "pp2_dp2_ep2_ac": dict(world=4, pp=2, ep=2, M=2, schedule="1f1b", ac=True),
    # ep_shard 2 on every stage: the expert gradient is reduced over ep_shard by FSDP2 (the gloo force-sum path) and the
    # divide factor is dp = 4
    "pp2_dp4_ep2": dict(world=8, pp=2, ep=2, M=2, schedule="1f1b"),
    "pp2_dp4_ep4": dict(world=8, pp=2, ep=4, M=2, schedule="1f1b"),
    # one block per stage: stage 0 holds the dense block 0 only
    "pp4_dp2_ep2": dict(world=8, pp=4, ep=2, M=4, schedule="1f1b"),
}
WORLDS = {"export": 4, "ckpt": 4, "trainer": 4, "trainer_shapes": 4}

#: what the GPU smoke cases run
GPU_SMOKE = [
    "pp2_dp2_ep2",
    "pp2_dp2_ep2_gpipe",
    "pp2_dp2_ep2_ac",
    "pp2_dp4_ep2",
    "pp2_dp4_ep4",
    "pp4_dp2_ep2",
]

_DEVICE = "cpu"


def run(rank, world, init_file, case, result_dir, device="cpu"):
    global _DEVICE
    _DEVICE = ew._DEVICE = pw._DEVICE = device
    if device == "cuda":
        torch.cuda.set_device(rank)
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
                    "export": _export,
                    "ckpt": _ckpt,
                    "trainer": _trainer_case,
                    "trainer_shapes": lambda r, w, d: _trainer_case(r, w, d, multi_shape=True),
                }[case](rank, world, result_dir)
        except BaseException:
            import traceback

            print(
                f"[ppep_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            # fail fast: a rank that raises must not leave its peers waiting in a collective until the case timeout
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


# ------------------------------------------------------------------------------------------------ fixtures


def _mesh_for(world, pp, ep):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    return build_mesh(resolve_dims(world, pp=pp, ep=ep), _DEVICE)


def _load_options(spec):
    """The options of a case; the perf policy for pp x ep is resolved and applied (not hand-set), as the trainer does."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    parallel = {"sharding": "zero3"}
    if spec.get("ac"):
        parallel["activation_checkpointing"] = True
    options.load(
        {
            "primus_diffusion_parallel": parallel,
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_moe": {"router_dtype": "float32"},
            "primus_diffusion_pp": {"schedule": spec.get("schedule", "1f1b"), "stage_metadata": "static"},
        }
    )
    res = policy.resolve(
        policy.Facts(fsdp=True, pp=spec["pp"], ep=spec["ep"], has_wrap_units=True, moe_router=True), {}
    )
    policy.apply(res)
    assert options.flag("primus_diffusion_parallel.reshard_after_forward", True) is False
    assert res.value(policy.K_FOLD) is False and res.value(policy.K_SYNC) is False


def _engine(pm, spec, max_norm=CLIP, autocast=None):
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig

    set_parallel_mesh(pm)
    _load_options(spec)
    cfg = EngineConfig(
        lr=LR, max_grad_norm=max_norm, device=_DEVICE, optimizer_impl="auto", autocast_dtype=autocast
    )
    eng = PipelineEngine(ew._module(), cfg)
    eng.initialize()
    return eng


def _train_pp(eng, pm, M, steps=STEPS):
    """The loop's micro-batch protocol on the pipeline engine, by hand; the records hold the loss, the global norm and the
    gradients of step 0 (every parameter this stage owns, gathered to full tensors)."""
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    recs = []
    for step in range(steps):
        eng.optimizer_zero_grad()
        total, returned = 0.0, []
        for j in range(M):
            out = eng.forward_backward_batch(
                ew._batch(ew._index(step, j, pm.dp_rank, M, pm.dp_size)),
                objective_loss(obj, gen),
                loss_scale=1.0 / M,
            )
            returned.append(out)
            total += out["loss"] / M
        rec = dict(loss=total, returned=returned, loss_calls=eng.loss_calls)
        if step == 0:
            rec["grads"] = {
                ew._name(n): ew._full(p.grad) for n, p in eng.module.named_parameters() if p.grad is not None
            }
        rec["norm"] = eng.optimizer_step()
        eng.lr_scheduler_step()
        recs.append(rec)
    return recs, gen


# ------------------------------------------------------------------------------------------------ equivalence cases


def _equivalence(rank, world, result_dir, spec):
    import torch.distributed as dist
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers.distributed.ep import PrimusEpExperts

    pp, ep, M = spec["pp"], spec["ep"], spec["M"]
    pm = _mesh_for(world, pp, ep)
    dp = pm.dp_size
    stage = world // pp
    assert dp == stage and pm.ep_mesh["ep"].size() == ep and pm.ep_mesh["ep_shard"].size() == dp // ep
    # the expert mesh is this rank's stage, nothing else
    assert sorted(pm.ep_mesh.mesh.flatten().tolist()) == list(
        range(pm.pp_rank * stage, (pm.pp_rank + 1) * stage)
    )
    ref = ew._reference(dp, M, spec)
    assert ref["norms"][0] > CLIP and ref["norms"][-1] > CLIP, ref[
        "norms"
    ]  # the clip is active in every step

    eng = _engine(pm, spec)
    assert isinstance(eng._base_model(), FSDPModule) and eng.module.pp_stage == (pm.pp_rank, pp)
    kept = sorted(int(k) for k in eng.module.transformer_blocks)
    # every block of the stage is its own FSDP unit (a wrap-unit list of ModuleDict keys would silently wrap none)
    assert all(isinstance(b, FSDPModule) for b in eng.module.transformer_blocks.values()), pm.pp_rank
    experts = [m for m in eng.module.modules() if isinstance(m, PrimusEpExperts)]
    moe_blocks = [k for k in kept if k >= 1]  # block 0 is dense (leave_first_block_dense)
    assert len(experts) == len(moe_blocks), (pm.pp_rank, kept, len(experts))
    assert all(isinstance(m.gate_up_proj, DTensor) and isinstance(m, FSDPModule) for m in experts)
    for m in experts:  # one expert unit per MoE block, over this stage's own expert mesh
        assert sorted(m.gate_up_proj.device_mesh.mesh.flatten().tolist()) == sorted(
            pm.ep_mesh.mesh.flatten().tolist()
        )
        assert (
            m._get_fsdp_state()._fsdp_param_group.post_forward_mesh_info is None
        )  # the PP default (no reshard)
    if spec["pp"] == LAYERS and pm.pp_rank == 0:
        assert kept == [0] and experts == []  # the dense-only stage
    recs, gen = _train_pp(eng, pm, M)

    mine = [r["loss"] for r in recs]
    allv = [None] * world
    dist.all_gather_object(allv, mine)
    assert all(
        v == allv[0] for v in allv
    ), allv  # the same loss on every rank (stage 0 logs the last stage's)
    for step, rec in enumerate(recs):
        ew._close(torch.tensor(rec["loss"]), torch.tensor(ref["losses"][step]), ("loss", step))
        ew._close(torch.tensor(rec["norm"]), torch.tensor(ref["norms"][step]), ("grad_norm", step))
    for rec in recs:  # buffering contract: M - 1 zero returns, then the sum of the micro-batch losses
        assert [o["loss"] for o in rec["returned"][:-1]] == [0.0] * (M - 1) and rec["returned"][-1][
            "loss"
        ] > 0
    grads = recs[0]["grads"]
    own = {ew._name(n) for n, _ in eng.module.named_parameters()}
    assert set(grads) == own - set(ref["no_grad"]), set(grads) ^ (own - set(ref["no_grad"]))
    for n, g in grads.items():
        ew._close(g, ref["grads0"][n], ("grad", n))
    owned = [None] * world
    dist.all_gather_object(owned, sorted(grads))
    assert sorted({n for o in owned for n in o}) == sorted(
        ref["grads0"]
    ), "the stages together hold every gradient"
    assert any("gate_up_proj" in n for o in owned for n in o)
    for n, p in ew._own_params(eng).items():
        want = ref["params"][n].to(p.device)
        assert torch.allclose(p, want, rtol=1e-4, atol=1e-5), ("weight", n, float((p - want).abs().max()))
    assert torch.equal(gen.get_state(), ref["gen_states"][pm.dp_rank])
    calls = [r["loss_calls"] for r in recs]
    assert calls == ([0] * len(recs) if not pm.is_last_stage else [M] * len(recs)), (rank, calls)
    # export: rank 0 receives every stage's tensors, experts as full [E, ...] tensors
    tensors, _ = eng.get_per_tensor_param(to_cpu=True, rank0_only=True, dtype=torch.float32)
    got = dict(tensors)
    if rank == 0:
        assert set(got) == set(ref["params"])
        for n, t in got.items():
            assert torch.allclose(t, ref["params"][n].to(t.device), rtol=1e-4, atol=1e-5), ("export", n)
        assert got["transformer_blocks.1.img_mlp.experts.gate_up_proj"].shape[0] == ew.EXPERTS
    else:
        assert got == {}
    dist.barrier()


# ------------------------------------------------------------------------------------------------ export, checkpoint


def _export(rank, world, result_dir):
    """The stages' tensors reach rank 0 with the experts at full ``[E, ...]``; the unchanged ``write_export`` and
    ``save_pretrained`` write them and stock ``from_pretrained`` loads the result."""
    from diffusers import NucleusMoEImageTransformer2DModel
    from safetensors.torch import load_file

    from primus.backends.diffusion.diffusers.export.writer import (
        FULL_FILE,
        write_export,
    )

    spec = CASES["pp2_dp2_ep2"]
    pm = _mesh_for(world, 2, 2)
    eng = _engine(pm, spec)
    _train_pp(eng, pm, 2, steps=2)
    mine = {n: p.cpu() for n, p in ew._own_params(eng).items()}
    union = [None] * world
    dist.all_gather_object(union, mine)
    want = {}
    for part in union:
        want.update(part)
    assert len(want) == len(ew._module().state_dict())
    tensors, _ = eng.get_per_tensor_param(to_cpu=True, rank0_only=True, dtype=torch.float32)
    got = dict(tensors)
    if rank == 0:
        assert set(got) == set(want), set(got) ^ set(want)
        assert all(torch.equal(got[n], want[n]) for n in want)
        assert got["transformer_blocks.2.img_mlp.experts.down_proj"].shape[0] == ew.EXPERTS
    else:
        assert got == {}
    path = write_export(eng, os.path.join(result_dir, "export"))
    eng.save_pretrained(os.path.join(result_dir, "final"))
    if rank == 0:
        assert path.endswith(FULL_FILE)
        state = load_file(path)
        assert set(state) == set(want) and all(torch.equal(state[n], want[n]) for n in want)
        loaded = NucleusMoEImageTransformer2DModel.from_pretrained(os.path.join(result_dir, "final"))
        sd = loaded.state_dict()
        assert set(sd) == set(want) and all(torch.equal(sd[n], want[n]) for n in want)
    dist.barrier()


def _loop(eng, pm, M, steps, out, save_steps=0):
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    obj = FlowMatchingObjective()
    dp = pm.dp_size
    loop = TrainerLoop(
        eng, obj, CallableSource(lambda i: ew._batch(i * dp + pm.dp_rank)), steps=steps, grad_accum=M,
        save_steps=save_steps, output_dir=out, seed=SEED + pm.dp_rank, final_save=False,
        extension_points=ExtensionPoints(),
    )  # fmt: skip
    eng.bind_pipeline(obj, loop.generator, M)
    return loop


def _export_full(eng):
    tensors, _ = eng.get_per_tensor_param(to_cpu=True, rank0_only=True, dtype=torch.float32)
    return list(tensors)


def _ckpt(rank, world, result_dir):
    """Save at step 2 from pp2 x dp2 ep2 (the real loop: DCP of the stage-local names, expert DTensors on each stage's expert
    mesh, optimizer state), resume under the same layout: steps 3.. equal the uninterrupted run exactly."""
    M = 2
    spec = CASES["pp2_dp2_ep2"]
    pm = _mesh_for(world, 2, 2)
    out = os.path.join(result_dir, "out")

    straight = _loop(_engine(pm, spec), pm, M, 3, None)
    straight.run(resume=False)
    sp = dict(_export_full(straight.engine))

    first = _loop(_engine(pm, spec), pm, M, 2, out, save_steps=2)
    first.run(resume=False)
    first.engine.wait_for_checkpoint()
    assert os.path.exists(os.path.join(out, "step_2", "COMPLETE"))
    dist.barrier()
    meta = torch.load(os.path.join(out, "step_2", "trainer_state.pt"), weights_only=False)
    assert meta["extra"]["pp_layout"]["pp"] == 2, meta["extra"]["pp_layout"]

    second = _loop(_engine(pm, spec), pm, M, 3, out)
    with torch.no_grad():  # a different starting point: the load must restore everything
        for p in second.engine.module.parameters():
            p.to_local().add_(1.0)
    second.run(resume=True)
    assert [h["loss"] for h in second.history] == [h["loss"] for h in straight.history][2:]  # exact
    got = dict(_export_full(second.engine))
    if rank == 0:
        assert set(got) == set(sp) and all(torch.equal(got[n], sp[n]) for n in sp)
    dist.barrier()


# ------------------------------------------------------------------------------------------------ trainer end to end


def _trainer_args(world, result_dir, source_name):
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder

    builder = DiffusersArgBuilder()
    cfg = {
        "model": {"name": "nucleus_moe", "impl": "diffusers", "config": {"arch": dict(ew.ARCH), "seed": 0}},
        "training": {
            "steps": 3,
            "gradient_accumulation_steps": 2,
            "output_dir": os.path.join(result_dir, "out"),
            "save_steps": 0,
            "seed": SEED,
        },
        "data": {"source": source_name},
        "parallelism": {"pp_size": 2, "ep_size": 2},
        "optimizer": {"lr": 1e-3, "max_grad_norm": CLIP},
        "primus_diffusion_objective": {"timestep_scheme": "uniform"},
        "primus_diffusion_perf": {"policy": "performance"},
        "primus_diffusion_pp": {"schedule": "1f1b"},
        "primus_diffusion_export": {},
    }
    builder.update(cfg)
    return builder.finalize()


def _trainer_case(rank, world, result_dir, multi_shape=False):
    """setup / init / train / final export of ``DiffusersTrainer`` with ``parallelism.pp_size: 2`` and ``ep_size: 2``: the engine
    is the pipeline engine, the expert mesh is per stage, the experts are DTensors on it, the policy pins hold, three steps
    run with finite losses, ``out/final`` loads with stock ``from_pretrained``; a multi-shape data index is refused at init.
    """
    from diffusers import NucleusMoEImageTransformer2DModel
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.perf import policy
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))

    def factory(model, config):
        dp = int(config["dp_size"]), int(config["dp_rank"])
        return CallableSource(lambda i: ew._batch(i * dp[0] + dp[1]))

    register_data_source("tiny_ppep", factory)
    source_name = "tiny_ppep"
    if multi_shape:
        from types import SimpleNamespace

        def multi_factory(model, config):
            src = factory(model, config)
            src.index = SimpleNamespace(table=[(64, 64), (64, 128)])
            return src

        register_data_source("tiny_ppep_multi", multi_factory)
        source_name = "tiny_ppep_multi"
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = _trainer_args(world, result_dir, source_name), None, None
    t.module_world_size = world
    try:
        t.setup()
        assert (
            t.pmesh.dims.pp == 2
            and t.pmesh.dims.ep == 2
            and t.pmesh.ep_mesh is not None
            and t.pmesh.dp_size == 2
        )
        pv = t.perf
        assert pv.value(policy.K_FOLD) is False and pv.value(policy.K_SYNC) is False
        assert pv.value(policy.K_COMPILE) is False and pv.value(policy.K_RESHARD) is False
        assert pv.value(policy.K_BF16) == "off"  # the fp32 router
        if multi_shape:
            try:
                t.init()
                raise AssertionError("a multi-shape data index must be refused under PP x EP")
            except ValueError as exc:
                assert "exactly one latent shape" in str(exc), exc
            return
        t.init()
        assert isinstance(t.engine, PipelineEngine) and t.engine._microbatches == 2
        layers = [m for m in t.engine.module.modules() if hasattr(m, "gate_up_proj")]
        assert layers and all(isinstance(m.gate_up_proj, DTensor) for m in layers)
        assert options.string("primus_diffusion_moe.router_dtype", "float32") == "float32"
        t.train()
        assert t.loop.step == 3 and len(t.loop.history) == 3
        losses = [h["loss"] for h in t.loop.history]
        assert all(v == v and v > 0 for v in losses)
        allv = [None] * world
        dist.all_gather_object(allv, losses)
        assert all(v == allv[0] for v in allv)
        assert all("grad_norm" in h and h["grad_norm"] > 0 for h in t.loop.history)
        dist.barrier()
        if rank == 0:
            final = NucleusMoEImageTransformer2DModel.from_pretrained(
                os.path.join(result_dir, "out", "final")
            )
            assert set(final.state_dict()) == set(ew._module().state_dict())
            assert os.path.exists(
                os.path.join(result_dir, "out", "export", "diffusion_pytorch_model.safetensors")
            )
        dist.barrier()
    finally:
        t.cleanup()


# ------------------------------------------------------------------------------------------------ spawning (tests and GPU smoke)

SPAWN_TIMEOUT_S = 600


def spawn_case(case, world, root=None, device="cpu", timeout_s=SPAWN_TIMEOUT_S):
    """Run one case on ``world`` processes and join them with a deadline: a deadlocked schedule or all-to-all fails with
    ``TimeoutError`` instead of hanging, and the processes are terminated."""
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, world, d, device, timeout_s)
    ctx = mp.spawn(run, args=(world, pw._rendezvous_file(), case, root, device), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"pp x ep case {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


def case_world(case):
    return CASES[case]["world"] if case in CASES else WORLDS[case]


def main(argv=None):
    """``python -m tests.unit_tests...ppep_worker --device cuda [--cases gpu-smoke|all|a,b]``: the GPU smoke cases of EP x PP
    (not run yet). Exit 0 when every selected case passed."""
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
            spawn_case(case, world, None, device, args.timeout_s)
            print(f"PASS {case} ({device}, {world} procs, {time.monotonic() - t0:.0f} s)", flush=True)
        except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
            failed.append(case)
            print(f"FAIL {case} ({device}): {type(exc).__name__}: {exc}", flush=True)
    print(f"PPEP_RESULT device={device} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
