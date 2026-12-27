###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Runs of expert parallelism (EP v1) on a tiny Nucleus-Image MoE (3 MoE blocks, 8 experts), against one-process gradient
accumulation. Gloo / CPU / fp32 (the unit tests); ``--device cuda`` (``python -m ...ep_worker``) runs the same cases on
nccl / RCCL with TF32 off, which is the EP smoke test of the GPU path (experimental; the guide lists what has run on a GPU).

``run(rank, world, init_file, case, result_dir, device="cpu")``. The reference (``_reference``) is the plain ``DiffusersEngine`` on
the whole model in one process (no expert parallelism, replicated experts = "EP1"): for every data-parallel rank ``d`` it feeds
the same micro-batches (distinct latents, text and batch content per micro-batch and per ``d``) with the noise generator
``SEED + d`` the loop would use, accumulating ``loss / (dp * M)``. The EP run (FSDP2 for the dense parameters over the dp group,
the experts as DTensors ``Shard(0)`` over ``ep`` and FSDP2-sharded over ``ep_shard``) must give the same loss of every step, the
same global gradient norm (with the clip active), every parameter gradient of step 0 (expert gradients gathered with
``full_tensor``), the same routing (the expert inputs of step 0), the same noise-generator state and the same final weights.
"""

import argparse
import contextlib
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

LAYERS = 4
LR = 1e-3
STEPS = 3
SEED = 7
RTOL = 1e-5
CLIP = 0.05  # below the measured global norm of every case (asserted), so the clip is active
EXPERTS = 8
N_TOKENS = 16  # a 4 x 4 grid of packed tokens

#: ``E`` experts, ``capacity_factors`` 2.0: capacity = ceil(2.0 * 16 / 8) = 4 tokens per expert per sample
ARCH = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=LAYERS,
    attention_head_dim=32,
    num_attention_heads=2,
    joint_attention_dim=48,
    axes_dims_rope=(8, 12, 12),
    moe_enabled=True,
    dense_moe_strategy="leave_first_block_dense",
    num_experts=EXPERTS,
    moe_intermediate_dim=32,
    capacity_factors=2.0,
    use_grouped_mm=False,
)

CASES = {
    "ep2": dict(world=2, ep=2, M=2),
    "ep4": dict(world=4, ep=4, M=1),
    "ep2_shard2": dict(
        world=4, ep=2, M=2, impl="auto"
    ),  # ep_shard 2: the divide-factor case; local_shard optimizer
    "ep2_shard2_torch": dict(world=4, ep=2, M=1, impl="torch"),
    "ep2_ac": dict(world=2, ep=2, M=1, ac=True),
    "ep2_zero2": dict(world=2, ep=2, M=1, sharding="zero2"),
    "ep2_model_router": dict(world=2, ep=2, M=1, router="model"),
    # the exact example layouts on 8 ranks: EP8 (ep_shard 1, one expert per rank of the 8) and EP4 x ep_shard 2 (the divide factor
    # is dp = 8, not ep_shard = 2, with two experts per EP rank); fp32, the same per-parameter checks and rtol as ep2
    "ep8": dict(world=8, ep=8, M=1),
    "ep4_shard2": dict(world=8, ep=4, M=1, impl="auto"),
}
WORLDS = {
    "trainer": 2,
    "trainer_shapes": 2,
    "dispatch": 4,
    "init": 4,
    "local_init_ep2": 4,
    "local_init_ep4": 4,
    "local_ckpt": 4,
    "shape": 2,
    "mesh": 4,
    "ckpt_a": 2,
    "ckpt_b": 4,
    "ckpt_c": 1,
    "bf16_routing": 2,
    "failfast": 2,
    "yaml_ep1": 1,
    "yaml_ep2": 2,
    "yaml_ep4": 4,
    "yaml_ep8": 8,
    "yaml_ep_vs_ref": 2,
    "yaml_full_ep1": 1,
    "yaml_full_ep2": 2,
}  # the cases that are not in CASES

_DEVICE = "cpu"


def run(rank, world, init_file, case, result_dir, device="cpu"):
    global _DEVICE
    _DEVICE = device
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
                    "trainer": _trainer_case,
                    "trainer_shapes": _trainer_shapes,
                    "dispatch": _dispatch,
                    "init": _init,
                    "local_init_ep2": lambda r, w, d: _local_init(r, w, d, 2),
                    "local_init_ep4": lambda r, w, d: _local_init(r, w, d, 4),
                    "local_ckpt": lambda r, w, d: _local_ckpt(r, w, d, 2),
                    "shape": _shape,
                    "mesh": _mesh,
                    "ckpt_a": _ckpt_a,
                    "ckpt_b": _ckpt_b,
                    "ckpt_c": _ckpt_c,
                    "bf16_routing": _bf16_routing,
                    "failfast": _failfast,
                    "yaml_ep1": lambda r, w, d: _yaml_run(r, w, d, 1),
                    "yaml_ep2": lambda r, w, d: _yaml_run(r, w, d, 2),
                    "yaml_ep4": lambda r, w, d: _yaml_run(r, w, d, 4),
                    "yaml_ep8": lambda r, w, d: _yaml_run(r, w, d, 8),
                    "yaml_ep_vs_ref": _yaml_ep_vs_ref,
                    "yaml_full_ep1": lambda r, w, d: _yaml_trainer(r, w, d, 1, 2, full=True),
                    "yaml_full_ep2": lambda r, w, d: _yaml_trainer(r, w, d, 2, 2, full=True),
                }[case](rank, world, result_dir)
        except BaseException:
            import traceback

            print(
                f"[ep_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            # fail fast: leave at once, without destroy_process_group (a collective that waits for peers) and without
            # unwinding through the ``finally`` below; ``mp.spawn`` then sees a non-zero exit and terminates the other ranks
            # instead of letting them wait in a collective until the case timeout
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


# ------------------------------------------------------------------------------------------------ fixtures


def _mesh_for(world, ep):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    return build_mesh(resolve_dims(world, ep=ep), _DEVICE)


def _load_options(spec):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    parallel = {"sharding": spec.get("sharding", "zero3")}
    if spec.get("ac"):
        parallel["activation_checkpointing"] = True
    sections = {
        "primus_diffusion_parallel": parallel,
        "primus_diffusion_attention": {"backend": "sdpa"},
        "primus_diffusion_moe": {"router_dtype": spec.get("router", "float32")},
    }
    options.load(sections)
    if spec.get("ep", 1) > 1:  # the policy pins under EP, resolved as the trainer does
        res = policy.resolve(policy.Facts(fsdp=True, ep=spec["ep"], has_wrap_units=True, moe_router=True), {})
        policy.apply(res)
        assert res.value(policy.K_FOLD) is False and res.value(policy.K_SYNC) is False


def _module():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    return PrimusNucleusMoEImageTransformer.load(
        {"arch": dict(ARCH), "seed": 0}
    )  # the same weights on every rank


def _batch(index, bsz=1):
    g = torch.Generator().manual_seed(1000 + index)
    return {
        "latents": torch.randn(bsz, N_TOKENS, 16, generator=g),
        "conditioning": {
            "encoder_hidden_states": torch.randn(bsz, 6, ARCH["joint_attention_dim"], generator=g),
            "img_shapes": [(1, 4, 4)] * bsz,
        },
    }


def _index(step, j, d, M, dp):
    return (step * M + j) * dp + d


def _name(n):
    return n.replace("_checkpoint_wrapped_module.", "")


def _blocks(module):
    return [getattr(b, "_checkpoint_wrapped_module", b) for b in module.transformer_blocks]


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().clone()


def _own_params(eng):
    return {_name(n): _full(p) for n, p in eng.module.named_parameters()}


def _close(a, b, what, rtol=RTOL, atol=0.0):
    err = float((a - b).abs().max())
    assert err <= rtol * float(b.abs().max()) + atol + 1e-12, (what, err, float(b.abs().max()))


def _engine(pm, spec, max_norm=CLIP, autocast=None):
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    set_parallel_mesh(pm)
    _load_options(spec)
    cfg = EngineConfig(
        lr=LR,
        max_grad_norm=max_norm,
        device=_DEVICE,
        optimizer_impl=spec.get("impl", "auto"),
        autocast_dtype=autocast,
    )
    eng = DiffusersEngine(_module(), cfg)
    eng.initialize()
    return eng


class _Capture:
    """Records the experts' inputs of the first step (the routing, observed from outside)."""

    def __init__(self, module):
        self.rows = []  # (layer, x, num_tokens_per_expert)
        self.on = True
        for i, m in enumerate(
            m for m in module.modules() if hasattr(m, "gate_up_proj")
        ):  # FSDP renames the class
            m.register_forward_pre_hook(lambda mod, args, i=i: self._rec(i, args))

    def _rec(self, i, args):
        if self.on:
            self.rows.append((i, args[0].detach().clone(), args[1].detach().clone()))


def _reference(dp, M, spec, steps=STEPS, max_norm=CLIP):
    """One process, the whole model with replicated experts: every dp rank's micro-batches with the generators the loop would
    hold."""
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
    _load_options(dict(spec, ep=1))
    eng = DiffusersEngine(_module(), EngineConfig(lr=LR, max_grad_norm=max_norm, device=_DEVICE))
    eng.initialize()
    cap = _Capture(eng.module)
    obj = FlowMatchingObjective()
    gens = [torch.Generator().manual_seed(SEED + d) for d in range(dp)]
    ref = dict(losses=[], norms=[], grads0=None, routing={})
    for step in range(steps):
        eng.optimizer_zero_grad()
        mean = 0.0
        for d in range(dp):
            for j in range(M):
                cap.rows.clear()
                out = eng.forward_backward_batch(
                    _batch(_index(step, j, d, M, dp)),
                    objective_loss(obj, gens[d]),
                    loss_scale=1.0 / (dp * M),
                )
                mean += out["loss"] / (dp * M)
                if step == 0:
                    ref["routing"][(d, j)] = list(cap.rows)[
                        : LAYERS - 1
                    ]  # the first forward (AC reruns follow)
        if step == 0:
            cap.on = False
            ref["grads0"] = {
                _name(n): p.grad.detach().clone()
                for n, p in eng.module.named_parameters()
                if p.grad is not None
            }
            ref["no_grad"] = sorted(_name(n) for n, p in eng.module.named_parameters() if p.grad is None)
        ref["norms"].append(eng.optimizer_step())
        eng.lr_scheduler_step()
        ref["losses"].append(mean)
    ref["params"] = {_name(n): p.detach().clone() for n, p in eng.module.named_parameters()}
    ref["gen_states"] = [g.get_state() for g in gens]
    return ref


def _train_ep(eng, pm, M, steps=STEPS):
    """The loop's micro-batch protocol (``no_sync`` for the first M - 1) on the EP engine, by hand."""
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    cap = _Capture(eng.module)
    recs, routing = [], {}
    for step in range(steps):
        eng.optimizer_zero_grad()
        total = 0.0
        for j in range(M):
            cap.rows.clear()
            ctx = eng.no_sync() if j < M - 1 else contextlib.nullcontext()
            with ctx:
                out = eng.forward_backward_batch(
                    _batch(_index(step, j, pm.dp_rank, M, pm.dp_size)),
                    objective_loss(obj, gen),
                    loss_scale=1.0 / M,
                )
            total += out["loss"] / M
            if step == 0:
                routing[j] = list(cap.rows)
        rec = dict(loss=total)
        if step == 0:
            cap.on = False
            rec["grads"] = {
                _name(n): _full(p.grad) for n, p in eng.module.named_parameters() if p.grad is not None
            }
        rec["norm"] = eng.optimizer_step()
        eng.lr_scheduler_step()
        recs.append(rec)
    return recs, gen, routing


# ------------------------------------------------------------------------------------------------ equivalence cases


def _equivalence(rank, world, result_dir, spec):
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers.distributed.ep import PrimusEpExperts

    ep, M = spec["ep"], spec["M"]
    pm = _mesh_for(world, ep)
    dp = pm.dp_size
    assert pm.ep_mesh["ep"].size() == ep and pm.ep_mesh["ep_shard"].size() == world // ep
    ref = _reference(dp, M, spec)
    assert ref["norms"][0] > CLIP and ref["norms"][-1] > CLIP, ref[
        "norms"
    ]  # the clip is active in every step

    eng = _engine(pm, spec)
    assert isinstance(eng._base_model(), FSDPModule)
    experts = [m for m in eng.module.modules() if isinstance(m, PrimusEpExperts)]
    assert len(experts) == LAYERS - 1 and all(isinstance(m.gate_up_proj, DTensor) for m in experts)
    assert all(isinstance(m, FSDPModule) for m in experts)  # each experts module is its own FSDP unit
    # zero2: no reshard after the forward, the experts follow the dense units; zero3 reshards
    for m in experts:
        pinned = m._get_fsdp_state()._fsdp_param_group.post_forward_mesh_info is None
        assert pinned == (spec.get("sharding") == "zero2"), (spec.get("sharding"), pinned)
    gate_types = {type(m.img_mlp.gate).__name__ for m in _blocks(eng.module) if hasattr(m.img_mlp, "gate")}
    assert gate_types == ({"Linear"} if spec.get("router") == "model" else {"Fp32Linear"}), gate_types
    recs, gen, routing = _train_ep(eng, pm, M)

    mine = [r["loss"] for r in recs]
    allv = [None] * world
    dist.all_gather_object(allv, mine)
    assert all(v == allv[0] for v in allv), allv  # the loss is the data-parallel mean: the same on every rank
    for step, rec in enumerate(recs):
        _close(torch.tensor(rec["loss"]), torch.tensor(ref["losses"][step]), ("loss", step))
    # every parameter's gradient of step 0 (the dense replicated ones and the experts through full_tensor)
    grads = recs[0]["grads"]
    assert set(grads) == set(ref["grads0"]), set(grads) ^ set(ref["grads0"])
    bad = []
    for n, g in grads.items():
        r = ref["grads0"][n]
        e = float((g - r).abs().max()) / (float(r.abs().max()) + 1e-30)
        if e > RTOL:
            bad.append((n, round(e, 4), round(float((g * r).sum() / (r * r).sum()), 4)))
    assert not bad, bad
    for n, g in grads.items():
        _close(g, ref["grads0"][n], ("grad", n))
    for step, rec in enumerate(recs):
        _close(torch.tensor(rec["norm"]), torch.tensor(ref["norms"][step]), ("grad_norm", step))
    assert any("gate_up_proj" in n for n in grads) and any("img_mlp.gate.weight" in n for n in grads)
    # routing: expert-choice routing is local to a sample and unchanged by EP (the expert inputs of step 0), every
    # expert receives the same number of tokens (B * capacity)
    for j, rows in routing.items():
        want = ref["routing"][(pm.dp_rank, j)]
        n_layers = LAYERS - 1
        if spec.get(
            "ac"
        ):  # the backward recompute re-runs every block's experts (last block first), identically
            assert len(rows) == 2 * n_layers, len(rows)
            first = {i: x for i, x, _ in rows[:n_layers]}
            assert {i for i, _, _ in rows[n_layers:]} == set(first)
            assert all(
                torch.equal(x, first[i]) for i, x, _ in rows[n_layers:]
            ), "recompute routes differently"
            rows = rows[:n_layers]
        assert len(rows) == len(want) == n_layers
        for (i, x, counts), (i2, x2, counts2) in zip(rows, want):
            assert i == i2 and torch.equal(counts, counts2), (i, counts, counts2)
            assert set(counts.tolist()) == {4}, counts  # capacity 4, one sample
            _close(x, x2, ("routing", i), rtol=1e-4)
    for n, p in _own_params(eng).items():
        want = ref["params"][n].to(
            p.device
        )  # the reference and the run may sit on different devices (cuda vs cpu)
        assert torch.allclose(p, want, rtol=1e-4, atol=1e-5), ("weight", n, float((p - want).abs().max()))
    assert torch.equal(gen.get_state(), ref["gen_states"][pm.dp_rank])
    # the unwrapped / wrapped modules under AC keep names (the names above matched through _name)
    if spec.get("ac"):
        assert any(hasattr(b, "_checkpoint_wrapped_module") for b in eng.module.transformer_blocks)
    # export: full tensors with diffusers names equal the reference weights (rank 0 receives)
    tensors, _ = eng.get_per_tensor_param(to_cpu=True, rank0_only=True, dtype=torch.float32)
    got = dict(tensors)
    if rank == 0:
        assert set(got) == set(ref["params"])
        for n, t in got.items():  # (the export is on the cpu, the reference on the run device)
            assert torch.allclose(t, ref["params"][n].to(t.device), rtol=1e-4, atol=1e-5), ("export", n)
    dist.barrier()


def _failfast(rank, world, result_dir):
    """Harness self-test: rank 1 fails while rank 0 waits in a collective; ``spawn_case`` must raise at once (not after the
    case timeout). Not part of ``smoke`` / ``all``."""
    if rank == 1:
        raise RuntimeError("deliberate failure of rank 1")
    dist.barrier()


# ------------------------------------------------------------------------------------------------ the example YAMLs, end to end


def _yaml_overrides(ep_size, steps, out_dir, lr=None, per_step=None, full=False):
    """The ``pre_trainer.overrides`` of ``nucleus_moe_reduced_diffusers-ep{ep_size}_dp8.yaml``, unchanged except for what a
    CPU run must shrink: the steps, the output directory, the model (tiny arch: 4 layers, 8 experts) and the synthetic
    shape (a 8 x 8 latent of 4 channels: 16 packed tokens of 16 = in_channels, text width = the arch's joint_attention_dim).
    Everything else (layout keys such as ``latent_t``, sharding, activation checkpointing, perf policy, router, metrics,
    checkpoint off) is the file's."""
    import re

    import yaml

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
    path = os.path.join(
        root, f"examples/diffusion/configs/MI355X/nucleus_moe_reduced_diffusers-ep{ep_size}_dp8.yaml"
    )

    def res(o):
        if isinstance(o, str):
            return re.sub(r"\$\{[A-Z_0-9]+:([^}]*)\}", r"\1", o)
        if isinstance(o, dict):
            return {k: res(v) for k, v in o.items()}
        return o

    ov = res(yaml.safe_load(open(path))["modules"]["pre_trainer"]["overrides"])
    ov["training"].update(steps=steps, output_dir=out_dir, gradient_accumulation_steps=1)
    for k in ("save_steps", "seed"):
        ov["training"][k] = int(ov["training"][k])
    syn = ov["primus_diffusion_data"]["synthetic"]
    if (
        not full
    ):  # full: the YAML's own 64 x 64 latent, 128 text tokens of 3584 (the preset model, see ``_yaml_full_arch``)
        syn.update(latent_c=4, latent_h=8, latent_w=8, text_len=6, text_dim=ARCH["joint_attention_dim"])
    if per_step is not None:
        syn["per_step"] = per_step
    if lr is not None:
        ov["optimizer"]["lr"] = lr
    return ov


def _yaml_full_arch():
    """The reduced preset's architecture with 5 layers (blocks 0-2 and the last dense, one MoE block): the preset's widths,
    experts and capacity at the YAML's data shape, small enough for a CPU run. Manual runs only (``yaml_full_*``).
    """
    import yaml

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
    path = os.path.join(root, "primus/configs/models/diffusion/nucleus_moe_reduced_diffusers.yaml")
    return dict(yaml.safe_load(open(path))["model"]["config"]["arch"], num_layers=5)


def _yaml_trainer(rank, world, result_dir, ep_size, steps, tag="", full=False, **kw):
    """Setup, init and train of ``DiffusersTrainer`` from the example YAML (tiny model), on the process group of this worker. Returns
    the per-step losses."""
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    ov = _yaml_overrides(ep_size, steps, os.path.join(result_dir, f"out{tag}"), full=full, **kw)
    arch = _yaml_full_arch() if full else dict(ARCH)
    builder = DiffusersArgBuilder()
    builder.update(
        {
            **ov,
            "model": {"name": "nucleus_moe", "impl": "diffusers", "config": {"arch": arch, "seed": 0}},
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    t.module_world_size = world
    try:
        t.setup()
        assert t.pmesh.dims.ep == ep_size and (ep_size == 1) == (t.pmesh.ep_mesh is None)
        t.init()
        t.train()
        assert t.loop.step == steps and len(t.loop.history) == steps, (t.loop.step, len(t.loop.history))
        losses = [h["loss"] for h in t.loop.history]
        assert all(v == v and v < float("inf") and v > 0 for v in losses), losses
        allv = [None] * world
        dist.all_gather_object(allv, losses)
        assert all(v == allv[0] for v in allv)  # the data-parallel mean: the same on every rank
        return losses
    finally:
        t.cleanup()


def _yaml_run(rank, world, result_dir, ep_size):
    """Each example YAML runs two real trainer steps (the same layout / options as on the GPU)."""
    _yaml_trainer(rank, world, result_dir, ep_size, steps=2)


def _yaml_ep_vs_ref(rank, world, result_dir):
    """World 2, the same data: the EP2 YAML against the same YAML with ep_size 1 (dp 2, no expert parallelism). Ten steps on one
    fixed batch with a larger learning rate: the first-step loss is equal, every step agrees, and the loss falls.
    """
    kw = dict(lr=1e-3, per_step=False)
    ep2 = _yaml_trainer(rank, world, result_dir, 2, steps=10, tag="a", **kw)
    ref = _yaml_trainer(rank, world, result_dir, 1, steps=10, tag="b", **kw)
    assert abs(ep2[0] - ref[0]) <= 1e-4 * abs(ref[0]), (ep2[0], ref[0])
    for i, (a, b) in enumerate(zip(ep2, ref)):
        assert abs(a - b) <= 1e-2 * abs(b), (i, a, b)
    assert sum(ep2[-3:]) < sum(ep2[:3]), ("the loss does not fall", ep2)
    assert sum(ref[-3:]) < sum(ref[:3]), ("the loss does not fall", ref)


# ------------------------------------------------------------------------------------------------ routing under bf16


def _first_routing(eng, rank_batch):
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    cap = _Capture(eng.module)
    eng.optimizer_zero_grad()
    eng.forward_backward_batch(
        rank_batch, objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(SEED))
    )
    return cap.rows[0][
        1
    ].float()  # the first MoE layer's expert input: its routing (the dense blocks before it are equal)


def _bf16_routing(rank, world, result_dir):
    """under bf16 autocast the first MoE layer routes the same tokens at EP1 (no expert mesh, the router hook alone) and
    EP2, for each rank's own sample. (The stock bf16 router would differ: the unit test measures that.)"""
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    batch = _batch(rank)
    pm = _mesh_for(world, 2)
    got = _first_routing(_engine(pm, dict(ep=2), autocast=torch.bfloat16), batch)
    # the EP1 reference: a one-rank layout without a device mesh
    set_parallel_mesh(ParallelMesh(ParallelDims(), None))
    _load_options(dict(ep=1))
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    ref_eng = DiffusersEngine(_module(), EngineConfig(lr=LR, device=_DEVICE, autocast_dtype=torch.bfloat16))
    ref_eng.initialize()
    want = _first_routing(ref_eng, batch)
    assert torch.equal(got, want), (
        "routing differs between EP1 and EP2 under bf16",
        float((got - want).abs().max()),
    )


# ------------------------------------------------------------------------------------------------ init


def _init(rank, world, result_dir):
    """The experts are initialised (diffusers leaves them as ``torch.empty``): finite, non-zero, identical on every rank before
    and after the EP distribution; the stock class with ``init_experts`` skipped differs from nothing we rely on.
    """
    from primus.backends.diffusion.diffusers.distributed.ep import apply_ep

    pm = _mesh_for(world, 2)
    m = _module()
    layers = m.ep_plan()
    assert len(layers) == LAYERS - 1
    full = [
        (layer.experts.gate_up_proj.detach().clone(), layer.experts.down_proj.detach().clone())
        for layer in layers
    ]
    for a, b in full:
        assert torch.isfinite(a).all() and torch.isfinite(b).all() and a.abs().max() > 0
        assert abs(float(a.std()) - 0.02) < 0.005
    gathered = [None] * world
    dist.all_gather_object(gathered, [(a.clone(), b.clone()) for a, b in full])
    for other in gathered:
        for (a, b), (a2, b2) in zip(full, other):
            assert torch.equal(a, a2) and torch.equal(b, b2)
    apply_ep(m, pm.ep_mesh)
    ep_rank = dist.get_rank(pm.ep_group)
    for layer, (a, b) in zip(layers, full):
        local = layer.experts.gate_up_proj.to_local()
        want = a.chunk(2, dim=0)[ep_rank].to(
            local.device
        )  # the full copy is on the host, the shard on the run device
        assert torch.equal(local, want)  # contiguous placement: rank r owns experts [r*E/ep, (r+1)*E/ep)
        down = layer.experts.down_proj.to_local()
        assert torch.equal(down, b.chunk(2, dim=0)[ep_rank].to(down.device))


def _is_expert(name):
    return name.endswith((".experts.gate_up_proj", ".experts.down_proj"))


def _local_init(rank, world, result_dir, ep):
    """a rank built with ``ep_slice`` holds only its ``[E/ep, ...]`` experts (asserted on parameter shapes, no meta tensor
    left, numel == 1/ep of the full set), those values equal the same rows of the full-model init (fp32 exact), the dense
    parameters equal the full model's, and after ``apply_ep`` the DTensors have the full global shape and gather to the full
    tensors."""
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers.distributed.ep import apply_ep
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    _load_options({"ep": ep})
    pm = _mesh_for(world, ep)
    ep_rank = dist.get_rank(pm.ep_group)
    full = M.load({"arch": dict(ARCH), "seed": 0})
    local = M.load({"arch": dict(ARCH), "seed": 0}, ep_slice=(ep_rank, ep))
    per = EXPERTS // ep
    full_sd, local_sd = dict(full.named_parameters()), dict(local.named_parameters())
    assert full_sd.keys() == local_sd.keys()
    full_experts = local_experts = 0
    for name, p in local_sd.items():
        assert not p.is_meta, name
        if _is_expert(name):
            assert p.shape[0] == per and p.shape[1:] == full_sd[name].shape[1:], (name, tuple(p.shape))
            assert torch.equal(p, full_sd[name][ep_rank * per : (ep_rank + 1) * per]), name
            local_experts += p.numel()
            full_experts += full_sd[name].numel()
        else:
            assert torch.equal(p, full_sd[name]), name
    assert full_experts > 0 and local_experts * ep == full_experts
    gathered = [None] * world
    dist.all_gather_object(gathered, ep_rank)  # the rows really differ between the ranks of a group
    assert len(set(gathered)) == ep
    apply_ep(local, pm.ep_mesh)
    for layer, ref in zip(local.ep_plan(), full.ep_plan()):
        for w in ("gate_up_proj", "down_proj"):
            dt = getattr(layer.experts, w)
            assert isinstance(dt, DTensor) and tuple(dt.shape) == tuple(getattr(ref.experts, w).shape)
            assert dt.to_local().shape[0] == per
            assert torch.equal(dt.full_tensor(), getattr(ref.experts, w))


def _local_ckpt(rank, world, result_dir, ep):
    """From a checkpoint: a diffusers safetensors directory with full-tensor keys; a rank reads only its expert rows
    (recorded), the model equals the full ``from_pretrained`` model sliced, and exports the full tensors unchanged.
    """
    from primus.backends.diffusion.diffusers.distributed.ep import apply_ep
    from primus.backends.diffusion.diffusers.models.nucleus_image import (
        model as model_mod,
    )
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    _load_options({"ep": ep})
    pm = _mesh_for(world, ep)
    ep_rank = dist.get_rank(pm.ep_group)
    path = os.path.join(result_dir, "pretrained")
    if rank == 0:
        _module().save_pretrained(path)
    dist.barrier()
    full = M.load({"load_from_pretrained_path": path, "subfolder": ""}, torch_dtype=torch.float32)
    reads = []
    original = model_mod._read_rows
    model_mod._read_rows = lambda handle, key, lo, hi: (
        reads.append((key, lo, hi)),
        original(handle, key, lo, hi),
    )[1]
    try:
        local = M.load(
            {"load_from_pretrained_path": path, "subfolder": ""},
            torch_dtype=torch.float32,
            ep_slice=(ep_rank, ep),
        )
    finally:
        model_mod._read_rows = original
    per = EXPERTS // ep
    assert len(reads) == 2 * (LAYERS - 1) and all(
        lo == ep_rank * per and hi == (ep_rank + 1) * per for _, lo, hi in reads
    )
    full_sd = dict(full.named_parameters())
    for name, p in local.named_parameters():
        want = full_sd[name][ep_rank * per : (ep_rank + 1) * per] if _is_expert(name) else full_sd[name]
        assert not p.is_meta and torch.equal(p, want), name
    apply_ep(local, pm.ep_mesh)
    for name, v in local.state_dict().items():
        got = v.full_tensor() if hasattr(v, "full_tensor") else v
        assert torch.equal(got, full.state_dict()[name]), name  # export-visible tensors are the non-EP ones


# ------------------------------------------------------------------------------------------------ trainer end to end


def _trainer_shapes(rank, world, result_dir):
    _trainer_case(rank, world, result_dir, multi_shape=True)


def _trainer_case(rank, world, result_dir, multi_shape=False):
    """setup / init / train of ``DiffusersTrainer`` with ``parallelism.ep_size: 2``: the expert mesh is built from the
    parallelism section, the policy pins hold (bf16 gather off for the fp32 router, no compile / fold / sync-free), the
    experts are expert-parallel DTensors, three steps run with finite losses; a multi-shape data index is refused at init.
    """
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.distributed.ep import Fp32Linear
    from primus.backends.diffusion.diffusers.perf import policy
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))

    def factory(model, config):
        dp = int(config["dp_size"]), int(config["dp_rank"])
        return CallableSource(lambda i: _batch(i * dp[0] + dp[1]))

    register_data_source("tiny_ep", factory)
    source_name = "tiny_ep"
    if multi_shape:
        from types import SimpleNamespace

        def multi_factory(model, config):
            src = factory(model, config)
            src.index = SimpleNamespace(table=[(64, 64), (64, 128)])
            return src

        register_data_source("tiny_ep_multi", multi_factory)
        source_name = "tiny_ep_multi"
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {"name": "nucleus_moe", "impl": "diffusers", "config": {"arch": dict(ARCH), "seed": 0}},
            "training": {
                "steps": 3,
                "gradient_accumulation_steps": 1,
                "output_dir": os.path.join(result_dir, "out"),
                "save_steps": 0,
                "seed": SEED,
            },
            "data": {"source": source_name},
            "parallelism": {"ep_size": 2},
            "optimizer": {"lr": 1e-3, "max_grad_norm": CLIP},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
            "primus_diffusion_perf": {"policy": "performance"},
            "primus_diffusion_export": {},
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    t.module_world_size = world
    try:
        t.setup()
        assert t.pmesh.dims.ep == 2 and t.pmesh.ep_mesh is not None and t.pmesh.dp_size == 2
        pv = t.perf
        assert pv.value(policy.K_BF16) == "off" and pv.items[policy.K_BF16].source == "pinned"
        assert pv.value(policy.K_FOLD) is False and pv.value(policy.K_SYNC) is False
        assert pv.value(policy.K_COMPILE) is False and pv.items[policy.K_COMPILE].source == "pinned"
        if multi_shape:  # refused at init on every rank alike, before any step
            try:
                t.init()
                raise AssertionError("a multi-shape data index must be refused under EP")
            except ValueError as exc:
                assert "exactly one latent shape" in str(exc), exc
            return
        t.init()
        layers = [m for m in t.engine.module.modules() if hasattr(m, "gate_up_proj")]
        assert layers and all(isinstance(m.gate_up_proj, DTensor) for m in layers)
        assert all(isinstance(m.gate_up_proj.device_mesh, object) for m in layers)
        gates = [m for m in t.engine.module.modules() if isinstance(m, Fp32Linear)]
        assert len(gates) == len(layers)
        assert options.string("primus_diffusion_moe.router_dtype", "float32") == "float32"
        t.train()
        assert t.loop.step == 3 and len(t.loop.history) == 3
        losses = [h["loss"] for h in t.loop.history]
        assert all(v == v and v > 0 for v in losses)
        allv = [None] * world
        dist.all_gather_object(allv, losses)
        assert all(v == allv[0] for v in allv)
        dist.barrier()
    finally:
        t.cleanup()


# ------------------------------------------------------------------------------------------------ dispatch


def _dispatch(rank, world, result_dir):
    """the all-to-all + bmm path equals the diffusers for-loop path on random expert-major input (forward and the
    input / weight gradients), every rank holding different tokens (a source-rank swap would show)."""
    from diffusers.models.transformers.transformer_nucleusmoe_image import SwiGLUExperts

    from primus.backends.diffusion.diffusers.distributed.ep import apply_ep

    pm = _mesh_for(world, 4)
    full = SwiGLUExperts(16, 8, EXPERTS)
    g = torch.Generator().manual_seed(5)
    for p in (full.gate_up_proj, full.down_proj):
        p.data.normal_(0, 0.3, generator=g)
    ref = SwiGLUExperts(16, 8, EXPERTS)
    ref.load_state_dict(full.state_dict())
    n = 3
    xs = [torch.randn(EXPERTS * n, 16, generator=torch.Generator().manual_seed(40 + r)) for r in range(world)]
    counts = torch.full((EXPERTS,), n)
    layer = type("L", (), {})()
    layer.experts, layer.gate = full, torch.nn.Linear(2, 2, bias=False)
    model = type("M", (), {"ep_plan": lambda self: [layer]})()
    apply_ep(model, pm.ep_mesh)
    try:  # a row count that is not a multiple of the experts is refused before any collective
        full(torch.randn(EXPERTS * n + 1, 16), counts)
        raise AssertionError("rows not divisible by the experts must be refused")
    except ValueError as exc:
        assert "equal tokens per expert" in str(exc), exc
    try:
        apply_ep(model, pm.ep_mesh)
        raise AssertionError("a second apply_ep must be refused")
    except RuntimeError as exc:
        assert "already applied" in str(exc), exc
    x = xs[rank].clone().requires_grad_(True)
    out = full(x, counts)
    w = torch.randn(out.shape, generator=torch.Generator().manual_seed(9 + rank))
    (out * w).sum().backward()
    xr = xs[rank].clone().requires_grad_(True)
    want = ref(xr, counts)
    (want * w).sum().backward()
    _close(out, want, "dispatch forward", rtol=1e-6)
    _close(x.grad, xr.grad, "dispatch input grad", rtol=1e-5)
    # the expert gradient of this rank's experts sums the contributions of every rank: all-reduce the reference's
    gref = ref.gate_up_proj.grad.clone()
    dist.all_reduce(gref)
    local = EXPERTS // world
    _close(
        full.gate_up_proj.grad.to_local(),
        gref[rank * local : (rank + 1) * local],
        "dispatch weight grad",
        rtol=1e-5,
    )


# ------------------------------------------------------------------------------------------------ equal-split contract


def _shape(rank, world, result_dir):
    """Rank 1 gets a different local batch: every rank raises the same ValueError at the first expert call (no deadlock)."""
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    pm = _mesh_for(world, 2)
    eng = _engine(pm, dict(ep=2))
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + rank)
    eng.optimizer_zero_grad()
    try:
        eng.forward_backward_batch(_batch(rank, bsz=1 + rank), objective_loss(obj, gen))
        raise AssertionError("a mixed local batch must be refused")
    except ValueError as exc:
        assert "same local batch shape" in str(exc), exc


# ------------------------------------------------------------------------------------------------ mesh


def _mesh(rank, world, result_dir):
    """ep 2 on 4 ranks: ep_shard = 2, ep innermost (an EP group is consecutive ranks); both axes slice ONE mesh."""
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    pm = _mesh_for(world, 2)
    assert pm.ep_mesh.mesh_dim_names == ("ep_shard", "ep") and pm.ep_mesh.shape == (2, 2)
    assert dist.get_process_group_ranks(pm.ep_group) == [rank - rank % 2, rank - rank % 2 + 1]
    assert dist.get_process_group_ranks(pm.ep_shard_mesh.get_group()) == [rank % 2, rank % 2 + 2]
    assert pm.ep_mesh["ep"]._get_root_mesh() is pm.ep_mesh["ep_shard"]._get_root_mesh()
    assert pm.dp_size == 4 and pm.dims.ep == 2
    # the expert mesh is carved from the dp x cp ranks, so cp > 1 builds (test_ep_cp.py checks the layout); an ep that does not divide dp x cp is refused
    folded = build_mesh(resolve_dims(4, cp=2, ep=4), _DEVICE)
    assert folded.ep_mesh.shape == (1, 4) and folded.dp_size == 2
    try:
        build_mesh(resolve_dims(4, cp=2, ep=3), _DEVICE)
        raise AssertionError("an ep that does not divide dp x cp must be refused")
    except ValueError as exc:
        assert "must divide" in str(exc), exc


# ------------------------------------------------------------------------------------------------ checkpoint


def _ckpt_train(eng, pm, steps, out, resume):
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    if resume:
        eng.load_checkpoint(out)
    for step in range(steps):
        eng.optimizer_zero_grad()
        eng.forward_backward_batch(_batch(100 + step * pm.dp_size + pm.dp_rank), objective_loss(obj, gen))
        eng.optimizer_step()
        eng.lr_scheduler_step()


def _own_opt_state(eng):
    """Adam ``exp_avg`` / ``exp_avg_sq`` / ``step`` by parameter name (full tensors; DTensors are gathered)."""
    out = {}
    for n, p in eng.module.named_parameters():
        state = eng.optimizer.state.get(p) or {}
        for k, v in state.items():
            if torch.is_tensor(v):
                out[(_name(n), k)] = _full(v)
    return out


def _uniform_step(eng, pm):
    """One more step on a batch and noise stream that are the same on EVERY rank: the data-parallel mean is then the gradient of
    that one sample whatever the dp size, so runs of different dp (EP2 on 2 ranks, EP4 on 4, no EP on 1) are comparable.
    """
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    eng.optimizer_zero_grad()
    eng.forward_backward_batch(
        _batch(777),
        objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(SEED + 99)),
        loss_scale=1.0,
    )
    return eng.optimizer_step()


def _ckpt_a(rank, world, result_dir):
    """Save under EP2 (world 2) after one step, then take the uninterrupted second (uniform) step and keep both states."""
    pm = _mesh_for(world, 2)
    eng = _engine(pm, dict(ep=2))
    _ckpt_train(eng, pm, 1, None, False)
    eng.save_checkpoint(os.path.join(result_dir, "ck"), step=1)
    params, opt = _own_params(eng), _own_opt_state(eng)
    assert any(
        k[1] == "exp_avg" and "gate_up_proj" in k[0] for k in opt
    ), "no expert optimizer state to compare"
    norm = _uniform_step(eng, pm)  # the uninterrupted run: step 2
    after = _own_params(eng)
    if rank == 0:
        torch.save(
            dict(params=params, opt=opt, after=after, norm=norm), os.path.join(result_dir, "params.pt")
        )
    dist.barrier()


def _load_and_compare(eng, pm, result_dir):
    """Resume: weights and optimizer state equal the saved ones exactly; one more step equals the uninterrupted run's
    step 2 (another expert placement: same math up to the reduction order)."""
    eng.load_checkpoint(os.path.join(result_dir, "ck"))
    # saved on rank 0's device: load on the host and compare on each tensor's own device (rank r runs on cuda:r)
    saved = torch.load(os.path.join(result_dir, "params.pt"), map_location="cpu")
    got = _own_params(eng)
    assert set(got) == set(saved["params"])
    for n, p in got.items():
        assert torch.equal(p, saved["params"][n].to(p.device)), ("resumed weight", n)
    opt = _own_opt_state(eng)
    assert set(opt) == set(saved["opt"]), set(opt) ^ set(saved["opt"])
    for k, v in opt.items():
        assert torch.equal(v, saved["opt"][k].to(v.device)), ("resumed optimizer state", k)
    norm = _uniform_step(eng, pm)
    _close(torch.tensor(norm), torch.tensor(saved["norm"]), "gradient norm after the resume", rtol=1e-4)
    for n, p in _own_params(eng).items():
        after = saved["after"][n].to(p.device)
        assert torch.allclose(p, after, rtol=1e-4, atol=1e-6), (
            "weight one step after the resume",
            n,
            float((p - after).abs().max()),
        )


def _ckpt_b(rank, world, result_dir):
    """Resume under EP4 (world 4): another expert placement, the same weights (resharded by name)."""
    pm = _mesh_for(world, 4)
    eng = _engine(pm, dict(ep=4))
    _load_and_compare(eng, pm, result_dir)


def _ckpt_c(rank, world, result_dir):
    """Resume in one process without EP (replicated experts): the same weights."""
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    set_parallel_mesh(ParallelMesh(ParallelDims(), None))  # no EP: a one-rank layout without a device mesh
    _load_options(dict(ep=1))
    eng = DiffusersEngine(_module(), EngineConfig(lr=LR, max_grad_norm=CLIP, device=_DEVICE))
    eng.initialize()
    _load_and_compare(eng, None, result_dir)


# ------------------------------------------------------------------------------------------------ spawning

SPAWN_TIMEOUT_S = 420


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, world, root=None, device="cpu", timeout_s=SPAWN_TIMEOUT_S):
    """Run one case on ``world`` processes and join them with a deadline: a deadlocked all-to-all fails with ``TimeoutError``
    instead of hanging, and the processes are terminated."""
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, world, d, device, timeout_s)
    ctx = mp.spawn(run, args=(world, _rendezvous_file(), case, root, device), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"expert-parallel case {case!r} did not finish in {timeout_s} s (deadlock?)"
                )
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


def case_world(case):
    return CASES[case]["world"] if case in CASES else WORLDS[case]


SMOKE_CASES = [
    "ep2",
    "ep4",
    "ep2_shard2",
    "ep2_ac",
    "ep2_zero2",
    "init",
    "shape",
    "mesh",
    "bf16_routing",
    "ep8",
    "ep4_shard2",
]
RESUME = ["ckpt_a", "ckpt_b", "ckpt_c"]  #: run in this order, in ONE directory (``main`` shares it)


def main(argv=None):
    """``python -m tests.unit_tests...ep_worker --device cuda [--cases smoke|all|a,b]``: the EP smoke test of the GPU path (the guide lists what has run on a GPU).
    The device is a worker argument, not an environment switch. Exit 0 when every selected case passed.
    """
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument(
        "--cases",
        default="smoke",
        help="smoke (default), resume (ckpt_a,b,c), all, or a comma list of case names",
    )
    ap.add_argument("--timeout-s", type=int, default=900, help="per case")
    args = ap.parse_args(argv)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    names = (
        SMOKE_CASES
        if args.cases == "smoke"
        else (
            RESUME
            if args.cases == "resume"
            else (
                list(CASES)
                + [
                    c
                    for c in WORLDS
                    if not c.startswith("ckpt") and c != "failfast" and not c.startswith("yaml")
                ]
                + RESUME
                if args.cases == "all"
                else args.cases.split(",")
            )
        )
    )
    failed = []
    # ONE directory for the whole run: ckpt_b / ckpt_c load the checkpoint ckpt_a wrote (a fresh directory per case made them
    # fail with "not a complete checkpoint"). A resume case run without ckpt_a before it fails, as it must.
    with tempfile.TemporaryDirectory() as shared:
        return _run_cases(names, device, args.timeout_s, shared, failed)


def _run_cases(names, device, timeout_s, shared, failed):
    for case in names:
        world = case_world(case)
        if device == "cuda" and torch.cuda.device_count() < world:
            print(f"SKIP {case}: needs {world} GPUs, {torch.cuda.device_count()} visible", flush=True)
            continue
        t0 = time.monotonic()
        try:
            spawn_case(case, world, shared, device, timeout_s)
            print(f"PASS {case} ({device}, {world} procs, {time.monotonic() - t0:.0f} s)", flush=True)
        except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
            failed.append(case)
            print(f"FAIL {case} ({device}): {type(exc).__name__}: {exc}", flush=True)
    print(f"EP_RESULT device={device} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
