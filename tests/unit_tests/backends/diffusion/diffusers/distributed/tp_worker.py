###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Gloo (CPU, fp32) runs of tensor parallelism (FFN plan and head-sharded Wan attention) on the tiny Wan (4 heads).

Cases (``run(rank, world, port, case, result_dir)``):

* ``mesh``: the 5-D device mesh of (dp_replicate, dp_shard, ring, ulysses, tp) = (2, 1, 1, 1, 2): TP groups are consecutive ranks,
  the data-parallel group of a rank is the ranks with its ``tp`` coordinate, and the FSDP mesh is ``dp_shard``.
* ``tp2`` (2 ranks, tp 2, dp 1) / ``dp2_tp2`` (4 ranks, dp_shard 2 x tp 2): 10 training steps of the engine
  (FSDP2 over TP DTensors) against the single-process run: the loss of every step (``rtol 1e-5``), every gradient of
  step 0 (``rtol 1e-5``), the final weights, and the export through ``full_tensor()`` against the unsharded state.
  Cases: plain, activation checkpointing (+ ``keep_self_attention_outputs``), ``optimizer.impl auto`` (local_shard).
* ``hsdp2_tp2`` (4 ranks, dp_replicate 2 x dp_shard 1 x tp 2) / ``tp4`` (4 ranks, tp 4, dp 1): the same equivalence on
  the 2-D data-parallel (HSDP) mesh, whose TP parameters live on a 3-D mesh, and on tp = 4.
* ``tp2_sp`` / ``dp2_tp2_sp`` / ``hsdp2_tp2_sp`` / ``tp4_sp``: the same equivalences with the opt-in sequence parallelism
  (``parallelism.tp_sequence_parallel``, Wan only; ``tp_sp_worker.py`` compares it with the run without it, with compile)
* ``resume_hsdp``: the resume case on the HSDP x TP mesh (DCP save/load of 3-D DTensors).
* ``replica``: the TP-replica check (``tp_replica_diffs``) reads 0.0 after training steps, lists the replicated
  parameters (attention, norms, the row-parallel bias) and not the TP-sharded ones, sees a perturbed copy on one TP
  peer, and the metrics callback publishes it.
* ``adam_fp32`` / ``adam_bf16``: lr 1e-5 (Adam step 1 is a sign step), 4 steps, bf16 autocast for the second: loss and global gradient norm of every step equal the single-process run (the norm is also asserted in ``tp2`` / ``dp2_tp2`` ...).
* ``tp_grad_sync``: replicated-parameter gradients are averaged over the TP group before the norm and clip; sharded ones untouched.
* ``tp2_qwen``: the same on the tiny Qwen-Image (both streams' FFNs sharded; the last block's text stream gets no
  gradient, which is expected).
* ``noise``: the trainer loop's noise and timesteps are keyed on ``dp_rank``: TP peers end with bitwise-equal
  generator state and the same loss history, other data-parallel ranks differ.
* ``resume`` / ``resume_async``: a TP checkpoint at step 5 restores exactly: steps 6-10 of a fresh engine (weights
  perturbed first) equal the uninterrupted run.
"""

import os

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

LR = 1e-3
STEPS = 10
RTOL = 1e-5


def run(rank, world, port, case, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        tp = 4 if case in ("tp4", "tp4_sp") else 2
        dp_replicate = 2 if case in ("mesh", "hsdp2_tp2", "hsdp2_tp2_sp", "resume_hsdp") else 1
        pm = build_mesh(
            resolve_dims(world, dp_replicate=dp_replicate, tp=tp, tp_sequence_parallel=case.endswith("_sp")),
            "cpu",
        )
        try:
            {
                "mesh": _mesh,
                "tp2": _equivalence,
                "dp2_tp2": _equivalence,
                "hsdp2_tp2": _equivalence,
                "tp4": _equivalence,
                "tp2_sp": _equivalence,
                "dp2_tp2_sp": _equivalence,
                "hsdp2_tp2_sp": _equivalence,
                "tp4_sp": _equivalence,
                "replica": _replica,
                "adam_fp32": lambda *a: _adam_equivalence(*a, autocast=False),
                "adam_bf16": lambda *a: _adam_equivalence(*a, autocast=True),
                "tp_grad_sync": _grad_sync,
                "grad_probe": _grad_probe,
                "tp2_qwen": lambda *a: _equivalence(*a, model="qwen"),
                "tp2_flux": lambda *a: _equivalence(*a, model="flux"),
                "noise": _noise,
                "resume": _resume,
                "resume_async": lambda *a: _resume(*a, async_save=True),
                "resume_hsdp": _resume,
            }[case](rank, world, pm, result_dir)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _engine(
    pm,
    tp_on=True,
    impl="torch",
    ac=False,
    keep_attention=False,
    fold=False,
    model="wan",
    lr=LR,
    max_norm=0.05,
    autocast=False,
    compile_cfg=None,
):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    parallel = {"sharding": "zero3"}
    if ac:
        parallel["activation_checkpointing"] = True
    if keep_attention:
        parallel["keep_self_attention_outputs"] = True
    sections = {"primus_diffusion_parallel": parallel, "primus_diffusion_attention": {"backend": "sdpa"}}
    if compile_cfg is not None:  # the compile hook's YAML keys (``test_tp_compile_cpu.py``)
        sections["primus_diffusion_compile"] = dict(compile_cfg)
    options.load(sections)
    # the reference has no device mesh, so no hook wraps; the engine still wants a layout when it runs on several ranks
    set_parallel_mesh(pm if tp_on else ParallelMesh(ParallelDims(), None))
    torch.manual_seed(0)
    if model == "qwen":
        module = tm.TinyQwenImage(**tm.QWEN_CONFIG)
    elif model == "flux":
        from primus.backends.diffusion.diffusers.models.flux.model import (
            PrimusFluxTransformer,
        )

        module = PrimusFluxTransformer(**tm.FLUX_CONFIG)
    else:
        module = tm.TinyWan(**dict(tm.WAN_CONFIG, num_attention_heads=4))
    cfg = EngineConfig(
        lr=lr,
        max_grad_norm=max_norm,
        device="cpu",
        optimizer_impl=impl,
        fold_grad_clip=fold,
        autocast_dtype=torch.bfloat16 if autocast else None,
    )
    engine = DiffusersEngine(module, cfg)
    engine.initialize()
    return engine


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().clone()


def _name(n):
    """The parameter name without the activation-checkpoint wrapper segment."""
    return n.replace("_checkpoint_wrapped_module.", "")


def _params(engine):
    return {_name(n): _full(p) for n, p in engine.module.named_parameters()}


def _mesh(rank, world, pm, result_dir):
    assert world == 4 and pm.dims.tp == 2 and pm.dims.dp_replicate == 2 and pm.dims.dp_shard == 1
    tp_ranks = dist.get_process_group_ranks(pm.tp_group)
    assert tp_ranks == [rank - rank % 2, rank - rank % 2 + 1], tp_ranks  # consecutive ranks
    assert pm.mesh["tp"].size() == 2 and pm.tp_mesh.size() == 2
    dp_ranks = dist.get_process_group_ranks(pm.dp_group)
    assert dp_ranks == [rank % 2, rank % 2 + 2], dp_ranks  # same tp coordinate
    assert pm.dp_rank == rank // 2 and pm.dp_size == 2
    assert pm.mesh.mesh_dim_names == ("dp_replicate", "dp_shard", "ring", "ulysses", "tp")
    assert pm.dims.coords(rank) == (rank // 2, 0, 0, rank % 2)
    assert pm.fsdp_mesh.mesh_dim_names == ("dp_replicate", "dp_shard_cp")
    # the TP sub-mesh and the FSDP mesh come from the same root mesh (2-D FSDP2 x TP requirement)
    assert pm.mesh["tp"]._get_root_mesh() is pm.mesh["dp_shard_cp"]._get_root_mesh()


def _equivalence(rank, world, pm, result_dir, model="wan"):
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    dp = pm.dp_size
    cases = [
        dict(),
        dict(ac=True, keep_attention=model == "wan", impl="auto", fold=True),
    ]
    ref = _engine(pm, tp_on=False, model=model)
    assert not ref._is_fsdp()
    ref_losses, ref_grads, ref_norms = [], None, []
    for step in range(STEPS):
        ref.optimizer_zero_grad()
        mean = 0.0
        for d in range(dp):  # the reference sees every data-parallel rank's sample
            out = ref.forward_backward_batch(_sample(step * dp + d, model=model), _loss, loss_scale=1.0 / dp)
            mean += out["loss"] / dp
        if step == 0:
            ref_grads = {
                n: p.grad.detach().clone() for n, p in ref.module.named_parameters() if p.grad is not None
            }
        ref_norms.append(ref.optimizer_step())
        ref_losses.append(mean)
    ref_params = _params(ref)

    for case in cases:
        engine = _engine(pm, model=model, **case)
        assert isinstance(engine._base_model(), FSDPModule)
        named = dict(engine.module.named_parameters())
        sharded = [
            n
            for n, p in named.items()
            if isinstance(p, DTensor) and "tp" in (p.device_mesh.mesh_dim_names or ())
        ]
        # every planned linear is a DTensor over the FSDP mesh (dp_shard_cp, or dp_replicate x dp_shard_cp) x tp
        if model == "qwen":
            assert any("img_mlp.net.0.proj.weight" in n for n in sharded), sharded
            assert any("txt_mlp.net.2.weight" in n for n in sharded), sharded
            assert any("attn.to_q.weight" in n for n in sharded) and any(
                "attn.to_add_out.weight" in n for n in sharded
            )
        elif (
            model == "flux"
        ):  # head-sharded attention, FFNs and the single blocks' proj_mlp; proj_out is the packed linear
            clean = [_name(n) for n in sharded]
            assert "transformer_blocks.0.attn.to_q.weight" in clean, clean
            assert "single_transformer_blocks.0.proj_mlp.weight" in clean, clean
            assert not any("single_transformer_blocks.0.proj_out" in n for n in clean), clean
        else:
            assert any("ffn.net.0.proj.weight" in n for n in sharded), sharded
            assert any("ffn.net.2.weight" in n for n in sharded), sharded
            # attention: placements over tp are Shard (q/k/v rows, out columns, norm weights), the row bias Replicate
            for n, p in named.items():
                if ".attn" not in _name(n) or not isinstance(p, DTensor):
                    continue
                tp_pl = p.placements[p.device_mesh.mesh_dim_names.index("tp")]
                want_shard = _is_tp_sharded_name(_name(n))
                assert tp_pl.is_shard() == want_shard, (n, tp_pl)
            # FFN only: the embedders and proj_out stay FSDP-only (1-D DTensors)
            assert not any(
                n.endswith("proj_out.weight") or "condition_embedder" in n for n in sharded
            ), sharded
        from primus.backends.diffusion.diffusers.distributed.tp import _tp_partial_names

        partial = _tp_partial_names(engine.module)
        # per-head norms (Qwen, Flux); Wan's norms are sharded, but with sequence parallelism the block modulation table and
        # the cross-attention norm see this rank's tokens only
        assert bool(partial) == (model != "wan" or pm.dims.tp_sequence_parallel), partial
        losses, norms = [], []
        for step in range(STEPS):
            engine.optimizer_zero_grad()
            out = engine.forward_backward_batch(_sample(step * dp + pm.dp_rank, model=model), _loss)
            if step == 0:  # every gradient equals the single-process gradient
                for n, p in ((_name(n), p) for n, p in engine.module.named_parameters()):
                    if n not in ref_grads:  # no gradient on either side (Qwen: the last block's text stream)
                        assert p.grad is None or float(_full(p.grad).abs().max()) == 0.0, n
                        continue
                    g = _full(p.grad)
                    if (
                        n in partial
                    ):  # a partial sum over the TP heads before the sync: the peers' sum is the gradient
                        dist.all_reduce(g, group=pm.tp_group)
                    # rtol 1e-5 against the tensor's own scale: fp32 reduction order moves near-zero entries by ~1e-8
                    err = float((g - ref_grads[n]).abs().max())
                    assert err <= RTOL * float(ref_grads[n].abs().max()) + 1e-12, (case, n, err)
            norms.append(engine.optimizer_step())
            losses.append(out["loss"])
        for step, (a, b) in enumerate(zip(losses, ref_losses)):
            assert abs(a - b) <= RTOL * abs(b), (case, step, a, b)
        # the global gradient norm (mesh-aware, before the clip) equals the single-process norm at every step
        for step, (a, b) in enumerate(zip(norms, ref_norms)):
            assert abs(a - b) <= RTOL * abs(b), ("grad norm", case, step, a, b)
        got = _params(engine)
        bad = [
            (n, float((got[n] - ref_params[n]).abs().max()))
            for n in got
            if not torch.allclose(got[n], ref_params[n], rtol=1e-4, atol=1e-5)
        ]
        assert not bad, (case, bad[:3])
        # export: the gathered per-tensor weights equal the unsharded state of the reference
        exported = dict(engine.get_per_tensor_param(to_cpu=True, rank0_only=False, dtype=torch.float32)[0])
        assert set(exported) == set(ref_params), set(exported) ^ set(ref_params)
        for n, t in exported.items():
            assert torch.allclose(t, ref_params[n], rtol=1e-4, atol=1e-5), (case, n)
        dist.barrier()


def _adam_equivalence(rank, world, pm, result_dir, autocast):
    """lr 1e-5 / max_grad_norm 1.0, 4 steps: the loss of every step (step 2 included) and the global gradient norm of
    every step equal the single-process run. Adam's first step is ``lr * sign(g)``, so a gradient with the right size
    and a wrong direction passes a norm check and fails the step-2 loss
    here; the norm check catches a wrong size. ``autocast``: bf16 autocast (rtol 5e-3 on the loss and the norm;
    per-element gradients are not compared: ``to_k.bias`` gradients are ~0 by softmax shift invariance)."""
    rtol = 5e-3 if autocast else RTOL
    kw = dict(lr=1e-5, max_norm=1.0, autocast=autocast)
    ref = _engine(pm, tp_on=False, **kw)
    ref_losses, ref_norms = [], []
    for step in range(4):
        ref.optimizer_zero_grad()
        ref_losses.append(ref.forward_backward_batch(_sample(step), _loss)["loss"])
        ref_norms.append(ref.optimizer_step())
    engine = _engine(pm, **kw)
    losses, norms = [], []
    for step in range(4):
        engine.optimizer_zero_grad()
        losses.append(engine.forward_backward_batch(_sample(step), _loss)["loss"])
        norms.append(engine.optimizer_step())
    for step in range(4):
        assert abs(losses[step] - ref_losses[step]) <= rtol * abs(ref_losses[step]), (
            "loss",
            step,
            losses,
            ref_losses,
        )
        assert abs(norms[step] - ref_norms[step]) <= rtol * abs(ref_norms[step]), (
            "norm",
            step,
            norms,
            ref_norms,
        )


def _is_tp_sharded_name(n):
    if (
        ".attn" in n
    ):  # head-sharded attention: q/k/v (weight, bias), out weight, QK norm weights (not the out bias)
        return n.endswith(("to_out.0.weight", "norm_q.weight", "norm_k.weight")) or (
            ".to_q." in n or ".to_k." in n or ".to_v." in n
        )
    return n.endswith(("ffn.net.0.proj.weight", "ffn.net.0.proj.bias", "ffn.net.2.weight"))


def _grad_sync(rank, world, pm, result_dir):
    """The replicated parameters' gradients are averaged over the TP group before the norm and the clip, so the peers
    stay equal by construction; TP-sharded gradients are untouched. The peers' gradients are made to differ first (the
    odd peer gets a deterministic offset on every replicated gradient), as floating-point nondeterminism does on GPU.
    """
    engine = _engine(pm)
    tp_group = pm.tp_group
    odd = pm.dims.coords(rank)[3] == 1
    for step in range(3):
        engine.optimizer_zero_grad()
        engine.forward_backward_batch(_sample(step * pm.dp_size + pm.dp_rank), _loss)
        before = {}
        for n, p in engine.module.named_parameters():
            n = _name(n)
            if p.grad is None:
                continue
            loc = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            if odd and not _is_tp_sharded_name(n):
                loc.add_(1e-3 * torch.arange(loc.numel(), dtype=loc.dtype).view_as(loc))
            before[n] = loc.detach().clone()
        assert any(not _is_tp_sharded_name(n) for n in before) and any(_is_tp_sharded_name(n) for n in before)
        n_sync = engine.sync_tp_replicated_grads()
        assert n_sync == sum(1 for n in before if not _is_tp_sharded_name(n)), n_sync
        for n, p in engine.module.named_parameters():
            n = _name(n)
            if n not in before:
                continue
            loc = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            if _is_tp_sharded_name(n):
                assert torch.equal(loc, before[n]), ("sharded gradient was touched", n)
                continue
            peers = [torch.zeros_like(before[n]) for _ in range(2)]
            dist.all_gather(peers, before[n], group=tp_group)
            assert torch.allclose(loc, (peers[0] + peers[1]) / 2, rtol=1e-6, atol=1e-12), (
                "not the average",
                n,
            )
            mine = [torch.zeros_like(loc) for _ in range(2)]
            dist.all_gather(mine, loc.contiguous(), group=tp_group)
            assert torch.equal(mine[0], mine[1]), ("peers differ after the sync", n)
        engine.optimizer_step()
        from primus.backends.diffusion.diffusers.distributed.tp import (
            tp_replica_max_diff,
        )

        assert tp_replica_max_diff(engine.module, tp_group) == 0.0, step
    # end to end: the step itself syncs (no explicit call): perturbed replicated gradients, then ``optimizer_step``
    for step in range(3, 5):
        engine.optimizer_zero_grad()
        engine.forward_backward_batch(_sample(step * pm.dp_size + pm.dp_rank), _loss)
        if odd:
            for n, p in engine.module.named_parameters():
                if p.grad is not None and not _is_tp_sharded_name(_name(n)):
                    loc = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                    loc.add_(1e-3 * torch.arange(loc.numel(), dtype=loc.dtype).view_as(loc))
        engine.optimizer_step()
        assert tp_replica_max_diff(engine.module, tp_group) == 0.0, ("optimizer_step did not sync", step)


def _grad_probe_module():
    """tools/diffusion/grad_probe.py (a diagnostic tool, outside the product package)."""
    import importlib.util

    path = os.path.join(os.path.dirname(__file__), *[".."] * 6, "tools", "diffusion", "grad_probe.py")
    spec = importlib.util.spec_from_file_location("diffusion_grad_probe_tool", os.path.normpath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _grad_probe(rank, world, pm, result_dir):
    """The gradient probe (tools/diffusion/grad_probe.py): TP-sharded weights (full_tensor), the total norm and the FFN input
    gradient equal the single-process run's; the FFN input gradient is bit-identical on the TP peers; a bad name raises.
    """
    import json
    from types import SimpleNamespace

    gp = _grad_probe_module()
    GradProbeCallback = gp.GradProbeCallback

    names = (
        "blocks.0.ffn.net.0.proj.weight",
        "blocks.1.ffn.net.2.weight",
        "blocks.0.ffn.net.2.bias",
        "blocks.0.attn1.to_q.weight",
        "patch_embedding.bias",
    )
    mods = ("blocks.0.ffn", "blocks.1.ffn")

    def one(tp_on, sub):
        engine = _engine(pm, tp_on=tp_on)
        out = os.path.join(result_dir, sub)
        cb = GradProbeCallback(names, mods, 1)
        trainer = SimpleNamespace(engine=engine, output_dir=out)
        cb.on_train_begin(trainer)
        engine.optimizer_zero_grad()
        engine.forward_backward_batch(_sample(0), _loss)
        engine.optimizer_step()
        cb.on_step_end(trainer, 1, {})
        cb.on_train_end(trainer)
        assert engine.grad_probe is None
        with open(os.path.join(out, f"grad_probe_rank{dist.get_rank()}.json")) as f:
            return json.load(f)

    ref = one(False, "ref")
    tp = one(True, "tp")
    for stage in ("pre_sync", "post_sync"):
        for n in names:
            a, b = ref["post_sync"]["params"][n], tp[stage]["params"][n]
            if n.endswith("ffn.net.2.bias") or "ffn.net." in n or stage == "post_sync":
                assert abs(a["norm"] - b["norm"]) <= 1e-5 * a["norm"], (stage, n, a, b)
    assert (
        abs(ref["post_sync"]["groups"]["total_norm"] - tp["post_sync"]["groups"]["total_norm"])
        <= 1e-5 * ref["post_sync"]["groups"]["total_norm"]
    )
    assert len(tp["post_sync"]["groups"]) == 3, tp["post_sync"]["groups"]  # two mesh groups and the total
    for m in mods:
        a, b = ref["input_grads"][m], tp["input_grads"][m]
        assert abs(a["norm"] - b["norm"]) <= 1e-5 * a["norm"], (m, a, b)
    gathered = [None] * world
    dist.all_gather_object(gathered, tp["input_grads"], group=pm.tp_group)
    assert (
        gathered[0] == gathered[1]
    ), gathered  # the all-reduced input gradient: bit-identical on the TP peers
    with pytest.raises(KeyError):
        engine = _engine(pm, tp_on=False)
        engine.optimizer_zero_grad()
        engine.forward_backward_batch(_sample(0), _loss)
        gp.param_grads(engine.module, ("no.such.param",))


def _replica(rank, world, pm, result_dir):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.distributed.tp import (
        _tp_replicated_locals,
        tp_replica_diffs,
        tp_replica_max_diff,
    )
    from primus.backends.diffusion.diffusers.metrics.tp_replica import (
        TpReplicaCheckCallback,
    )

    engine = _engine(pm)
    names = set(_tp_replicated_locals(engine.module))
    assert any("attn1.to_out.0.bias" in n for n in names) and any(
        "norm" in n or "scale_shift" in n for n in names
    )
    assert not any("attn1.to_q" in n or "attn1.norm_q" in n for n in names), names  # head-sharded
    assert any("ffn.net.2.bias" in n for n in names), names  # the row-parallel bias is replicated over tp
    assert not any(
        n.endswith("ffn.net.0.proj.weight") or n.endswith("ffn.net.2.weight") for n in names
    ), names
    _train(engine, pm, 0, 3)
    assert tp_replica_max_diff(engine.module, pm.tp_group) == 0.0  # fp32 gloo: peers stay bitwise equal
    # perturb one replicated parameter on the odd TP peer
    target = min(n for n in names if "attn1.to_out.0.bias" in n)  # the same name on every rank
    if pm.dims.coords(rank)[3] == 1:
        with torch.no_grad():
            for n, p in engine.module.named_parameters():
                if _name(n) == target:
                    p.to_local().add_(1e-3)
    diffs = tp_replica_diffs(engine.module, pm.tp_group)
    assert abs(diffs[target] - 1e-3) < 1e-6, diffs[target]
    assert all(v == 0.0 for n, v in diffs.items() if n != target)
    # the callback publishes the max over all ranks at the configured steps only
    cb = TpReplicaCheckCallback(steps=(2,))
    trainer = SimpleNamespace(engine=engine)
    metrics, other = {}, {}
    cb.on_step_end(trainer, 1, other)
    cb.on_step_end(trainer, 2, metrics)
    assert other == {} and abs(metrics["tp_replica_diff"] - 1e-3) < 1e-6, metrics
    assert cb.results[2][0] == metrics["tp_replica_diff"]


def _noise(rank, world, pm, result_dir):
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_loop,
        make_batch,
    )

    engine = _engine(pm)
    dp = pm.dp_size
    loop = build_loop(3, engine=engine, seed=7 + pm.dp_rank, make=lambda i: make_batch(i * dp + pm.dp_rank))
    loop.run(resume=False)
    state = loop.generator.get_state()
    mine = torch.cat(
        [state.to(torch.float64), torch.tensor([float(v["loss"]) for v in loop.history], dtype=torch.float64)]
    )
    everyone = [torch.zeros_like(mine) for _ in range(world)]
    dist.all_gather(everyone, mine)
    for r in range(world):
        same_dp = r // pm.dims.tp == rank // pm.dims.tp
        assert torch.equal(everyone[r][: state.numel()], mine[: state.numel()]) == same_dp, (
            rank,
            r,
        )  # bitwise
        if same_dp:
            assert torch.equal(everyone[r], mine), (rank, r)  # the TP peers also log the same losses


def _train(engine, pm, first, last):
    losses = []
    for step in range(first, last):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(_sample(step * pm.dp_size + pm.dp_rank), _loss)
        engine.optimizer_step()
        engine.lr_scheduler_step()
        losses.append(out["loss"])
    return losses


def _resume(rank, world, pm, result_dir, async_save=False):
    path = os.path.join(result_dir, "ckpt")
    straight = _engine(pm)
    straight_losses = _train(straight, pm, 0, STEPS)
    straight_params = _params(straight)

    first = _engine(pm)
    _train(first, pm, 0, 5)
    first.save_checkpoint(path, global_step=5, async_save=async_save)
    first.wait_for_checkpoint()
    assert os.path.exists(os.path.join(path, "COMPLETE"))

    second = _engine(pm)
    with torch.no_grad():  # a different starting point: the load must restore everything
        for p in second.module.parameters():
            p.to_local().add_(1.0)
    meta = second.load_checkpoint(path)
    assert meta["global_step"] == 5
    losses = _train(second, pm, 5, STEPS)
    assert losses == straight_losses[5:], (losses, straight_losses[5:])
    got = _params(second)
    assert all(torch.equal(got[n], straight_params[n]) for n in got)
