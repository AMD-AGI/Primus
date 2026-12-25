###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_tp_heads_models_cpu.py``: Qwen-Image and Flux head-sharded attention on gloo, fp32.

The plans come from diffusers 0.43.0's ``_tp_plan`` read as data. A tiny model (4 heads x 16) is built once, deep-copied
and the copy sharded with ``apply_tp`` over a ``tp`` mesh (world 2: tp 2; world 4: tp 4). Cases ``equiv_qwen`` /
``equiv_flux``: forward output, loss and every gradient (gathered, after ``sync_tp_replicated_grads``) equal the
single-process model at fp32 rtol 1e-5; ``state_dict`` bit-identical at init; placements; the per-head QK norm weight
gradient is PARTIAL before the sync (differs from the reference) and summed by it. Mutants (each must break the
equivalence): ``mut_avg_*`` (the average on the partial norm gradients), ``mut_nosync_*`` (no sync at all),
``mut_heads_qwen`` (``attn.heads`` rewritten to the local count: the processor then derives a wrong head dim),
``mut_noreduce_flux`` (packed ``proj_out`` without the output all-reduce), ``mut_packed_gradavg_flux`` (packed weight
gradient averaged).
"""

import copy
import os

import torch
import torch.distributed as dist

RTOL = 1e-5
H, D = 4, 16


def _cfg(kind):
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    if kind == "qwen":
        return dict(tm.QWEN_CONFIG, num_attention_heads=H)
    return dict(tm.FLUX_CONFIG, num_attention_heads=H, num_layers=2, num_single_layers=2)


def _make(kind):
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    if kind == "qwen":
        return tm.TinyQwenImage(**_cfg(kind))
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    return PrimusFluxTransformer(**_cfg(kind))


def _batch(kind):
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    return (tm.qwen_batch if kind == "qwen" else tm.flux_batch)(batch_size=2, seed=5)


def _fwd_bwd(model, kind):
    latents, t, cond = _batch(kind)
    for p in model.parameters():
        p.grad = None
    out = model.predict(latents, t, cond)
    loss = out.pow(2).mean()
    loss.backward()
    return out.detach(), loss.detach()


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().clone()


def _build(kind, tp_mesh):
    from primus.backends.diffusion.diffusers.distributed import tp

    torch.manual_seed(0)
    ref = _make(kind)
    model = copy.deepcopy(ref)
    init_sd = {k: v.clone() for k, v in ref.state_dict().items()}
    tp.apply_tp(model, tp_mesh)
    return ref, model, init_sd


def _check_equal(model, ref, ref_out, ref_loss, out, loss, what):
    err = float((out - ref_out).abs().max())
    assert err <= RTOL * float(ref_out.abs().max()), (what, "output", err)
    assert abs(float(loss) - float(ref_loss)) <= RTOL * abs(float(ref_loss)), (what, "loss")
    ref_params = dict(ref.named_parameters())
    for n, p in model.named_parameters():
        if ref_params[n].grad is None:
            assert p.grad is None or float(_full(p.grad).abs().max()) == 0.0, (what, n)
            continue
        g, r = _full(p.grad), ref_params[n].grad
        err = float((g - r).abs().max())
        assert err <= RTOL * float(r.abs().max()) + 1e-12, (what, n, err)


def run(rank, world, port, case, tp):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (world // tp, tp), mesh_dim_names=("dp", "tp"))
        name, kind = case.rsplit("_", 1)
        _CASES[name](rank, mesh["tp"], kind)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _equiv(rank, tp_mesh, kind):
    from torch.distributed.tensor import DTensor, Replicate, Shard

    from primus.backends.diffusion.diffusers.distributed import tp
    from primus.backends.diffusion.diffusers.distributed.tp_packed import (
        TpPackedRowLinear,
    )

    tpd = tp_mesh.size()
    ref, model, init_sd = _build(kind, tp_mesh)
    sd = model.state_dict()
    assert list(sd) == list(init_sd)
    for k, v in sd.items():
        assert torch.equal(_full(v), init_sd[k]), k  # export-identical at init (packed weight included)
    params = dict(model.named_parameters())
    hp = model.tp_head_plan()
    for a in hp.attention:
        for leaf in ("to_q", "to_k", "to_v"):
            assert params[f"{a}.{leaf}.weight"].placements == (Shard(0),), (a, leaf)
        attn = model.get_submodule(a)
        assert attn._tp_full_heads == H and attn.heads == H  # heads is not rewritten for these processors
    for a in hp.norms + tuple(hp.partial_grad_norms):
        assert not isinstance(params[f"{a}.weight"], DTensor), a  # per-head norm weights stay replicated
    assert len(hp.partial_grad_norms) > 0 and not hp.norms
    if kind == "qwen":
        for i in range(2):
            assert params[f"transformer_blocks.{i}.attn.to_out.0.weight"].placements == (Shard(1),)
            assert params[f"transformer_blocks.{i}.attn.to_out.0.bias"].placements == (Replicate(),)
            assert params[f"transformer_blocks.{i}.attn.add_q_proj.weight"].placements == (Shard(0),)
            assert params[f"transformer_blocks.{i}.attn.to_add_out.weight"].placements == (Shard(1),)
            assert params[f"transformer_blocks.{i}.img_mlp.net.2.weight"].placements == (Shard(1),)
    else:
        for i in range(2):
            assert params[f"single_transformer_blocks.{i}.proj_mlp.weight"].placements == (Shard(0),)
            packed = model.get_submodule(f"single_transformer_blocks.{i}.proj_out")
            assert isinstance(packed, TpPackedRowLinear) and not isinstance(packed.weight, DTensor)
            assert list(packed._tp_blocks) == [H * D, 4 * H * D]
            assert params[f"transformer_blocks.{i}.attn.to_out.0.weight"].placements == (Shard(1),)
            assert params[f"transformer_blocks.{i}.ff_context.net.2.weight"].placements == (Shard(1),)
    ref_out, ref_loss = _fwd_bwd(ref, kind)
    out, loss = _fwd_bwd(model, kind)
    # before the sync: every partial per-head norm weight gradient differs from the reference (it is a sum over local heads)
    ref_params = dict(ref.named_parameters())
    for a in hp.partial_grad_norms:
        g, r = params[f"{a}.weight"].grad, ref_params[f"{a}.weight"].grad
        if r is None or float(r.abs().max()) == 0.0:
            continue
        gathered = [torch.zeros_like(g) for _ in range(tpd)]
        dist.all_gather(gathered, g.contiguous(), group=tp_mesh.get_group())
        assert not torch.allclose(gathered[0], r, rtol=1e-3), (a, "the gradient was already complete")
        assert torch.allclose(sum(gathered), r, rtol=1e-4, atol=1e-6), (
            a,
            "the peers' sum is not the full gradient",
        )
    n = tp.sync_tp_replicated_grads(model, tp_mesh.get_group())
    assert n > 0
    _check_equal(model, ref, ref_out, ref_loss, out, loss, "after the sync")
    partial = tp._tp_partial_names(model)
    assert {f"{a}.weight" for a in hp.partial_grad_norms} <= partial
    if kind == "flux":
        assert {f"single_transformer_blocks.{i}.proj_out.weight" for i in range(2)} <= partial


def _expect_broken(ref, model, kind, sync=None, errors=(AssertionError,)):
    ref_out, ref_loss = _fwd_bwd(ref, kind)
    try:
        out, loss = _fwd_bwd(model, kind)
        if sync is not None:
            sync(model)
        _check_equal(model, ref, ref_out, ref_loss, out, loss, "mutant")
    except errors:  # a gradient mutant must fail the comparison itself, not crash for another reason
        return
    raise RuntimeError("the mutant was not detected by the equivalence check")


def _mut_avg(rank, tp_mesh, kind):
    """Averaging every replicated gradient (average, no partial list): the partial norm gradients end 1/tp small."""
    from primus.backends.diffusion.diffusers.distributed import tp

    ref, model, _ = _build(kind, tp_mesh)
    real = tp._tp_partial_names
    tp._tp_partial_names = lambda m: set()
    try:
        _expect_broken(ref, model, kind, sync=lambda m: tp.sync_tp_replicated_grads(m, tp_mesh.get_group()))
    finally:
        tp._tp_partial_names = real


def _mut_nosync(rank, tp_mesh, kind):
    ref, model, _ = _build(kind, tp_mesh)
    _expect_broken(ref, model, kind, sync=None)


def _mut_heads(rank, tp_mesh, kind):
    ref, model, _ = _build(kind, tp_mesh)
    for m in model.modules():
        if hasattr(m, "_tp_full_heads"):
            m.heads = m._tp_full_heads // tp_mesh.size()
    _expect_broken(
        ref, model, kind, errors=(AssertionError, RuntimeError)
    )  # a wrong head dim may not even reshape


def _mut_noreduce(rank, tp_mesh, kind):
    from primus.backends.diffusion.diffusers.distributed import tp_packed

    ref, model, _ = _build(kind, tp_mesh)
    real = tp_packed._ReduceFromTp.forward
    tp_packed._ReduceFromTp.forward = staticmethod(lambda ctx, x, group: x.clone())
    try:
        _expect_broken(ref, model, kind)
    finally:
        tp_packed._ReduceFromTp.forward = real


def _mut_gradavg(rank, tp_mesh, kind):
    """Average (not sum) on the packed weight only: it holds a partial gradient too."""
    from primus.backends.diffusion.diffusers.distributed import tp

    ref, model, _ = _build(kind, tp_mesh)
    real = tp._tp_partial_names
    tp._tp_partial_names = lambda m: {n for n in real(m) if "proj_out" not in n}
    try:
        _expect_broken(ref, model, kind, sync=lambda m: tp.sync_tp_replicated_grads(m, tp_mesh.get_group()))
    finally:
        tp._tp_partial_names = real


_CASES = {
    "equiv": _equiv,
    "mut_avg": _mut_avg,
    "mut_nosync": _mut_nosync,
    "mut_heads": _mut_heads,
    "mut_noreduce": _mut_noreduce,
    "mut_gradavg": _mut_gradavg,
}
