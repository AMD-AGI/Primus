###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_tp_wan_heads_cpu.py``: Wan self- and cross-attention head sharding on gloo, fp32.

The tiny Wan (4 heads x 16) is built once, deep-copied, and the copy is sharded with ``apply_tp`` over a ``tp`` mesh
(world 2: tp 2; world 4: tp 4). Cases: ``equiv`` (forward output, loss and every gradient, gathered, equal the
single-process model; the TP-replicated gradients after ``sync_tp_replicated_grads``; ``state_dict`` identical at
init; placements; ``attn.heads``), ``equiv_i2v`` (the same with the I2V ``add_k_proj`` / ``add_v_proj`` /
``norm_added_k``), and the mutants ``mut_norm`` (no all-reduce in the norm), ``mut_heads`` (``attn.heads`` not
rewritten) and ``mut_sync`` (sum instead of average on the replicated gradients): each must break the equivalence.

Sequence parallelism (``tp.apply_tp(..., sequence_parallel=True)``): ``equiv_sp`` / ``equiv_sp_i2v`` (the same equivalence
after the replicated-gradient sync; the blocks see ``S / tp`` tokens, the attention and the head see all ``S``;
one all-gather and one reduce-scatter per TP region replace the row-parallel all-reduce) and ``sp_refusals`` (per-token
timestep embeddings, a token count ``tp`` does not divide).
"""

import copy
import os

import torch
import torch.distributed as dist

RTOL = 1e-5
H, D = 4, 16
CFG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=H,
    attention_head_dim=D,
    in_channels=4,
    out_channels=4,
    text_dim=24,
    freq_dim=16,
    ffn_dim=48,
    num_layers=2,
)
I2V_CFG = dict(CFG, image_dim=20, added_kv_proj_dim=H * D)
I2V_CFG_EXTRA = dict(image_dim=20, added_kv_proj_dim=H * D)


def _inputs(i2v):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, 4, 2, 4, 4, generator=g)
    t = torch.tensor([300.0, 700.0])
    if i2v:  # the I2V processor splits the context at ``shape[1] - 512``: 512 text tokens, 3 image tokens
        text = torch.randn(2, 512, CFG["text_dim"], generator=g)
        image = torch.randn(2, 3, I2V_CFG["image_dim"], generator=g)
    else:
        text, image = torch.randn(2, 5, CFG["text_dim"], generator=g), None
    return x, t, text, image


def _fwd_bwd(model, i2v):
    x, t, text, image = _inputs(i2v)
    for p in model.parameters():
        p.grad = None
    out = model(x, t, text, encoder_hidden_states_image=image, return_dict=False)[0]
    loss = out.pow(2).mean()
    loss.backward()
    return out.detach(), loss.detach()


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().clone()


def _build(i2v, tp_mesh, sp=False):
    from primus.backends.diffusion.diffusers.distributed import tp
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    torch.manual_seed(0)
    ref = tm.TinyWan(**(I2V_CFG if i2v else CFG))
    model = copy.deepcopy(ref)
    init_sd = {k: v.clone() for k, v in ref.state_dict().items()}
    tp.apply_tp(model, tp_mesh, sequence_parallel=sp)
    return ref, model, init_sd


def _check_equal(model, ref, ref_out, ref_loss, out, loss, what):
    err = float(
        (out - ref_out).abs().max()
    )  # rtol 1e-5 against the output's own scale (fp32 reduction order)
    assert err <= RTOL * float(ref_out.abs().max()), (what, "output", err)
    assert abs(float(loss) - float(ref_loss)) <= RTOL * abs(float(ref_loss)), (what, "loss")
    ref_params = dict(ref.named_parameters())
    for n, p in model.named_parameters():
        if ref_params[n].grad is None:
            assert p.grad is None or float(_full(p.grad).abs().max()) == 0.0, (what, n)
            continue
        g, r = _full(p.grad), ref_params[n].grad
        err = float((g - r).abs().max())
        assert err <= RTOL * float(r.abs().max()) + 1e-12, (
            what,
            n,
            err,
        )  # relative to the tensor's own scale


def run(rank, world, port, case, tp):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (world // tp, tp), mesh_dim_names=("dp", "tp"))
        _CASES[case](rank, mesh["tp"], case.endswith("i2v"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _equiv(rank, tp_mesh, i2v):
    from torch.distributed.tensor import DTensor, Replicate, Shard

    from primus.backends.diffusion.diffusers.distributed import tp
    from primus.backends.diffusion.diffusers.distributed.tp_norm import (
        TpAcrossHeadsRMSNorm,
    )

    tpd = tp_mesh.size()
    ref, model, init_sd = _build(i2v, tp_mesh)
    # export / state_dict at init: same keys, same order, bit-identical after the gather
    sd = model.state_dict()
    assert list(sd) == list(init_sd)
    for k, v in sd.items():
        assert torch.equal(_full(v), init_sd[k]), k
    # placements and the local head count
    params = dict(model.named_parameters())
    for b in range(CFG["num_layers"]):
        for a in ("attn1", "attn2"):
            pre = f"blocks.{b}.{a}."
            leaves = ["to_q", "to_k", "to_v"] + (["add_k_proj", "add_v_proj"] if a == "attn2" and i2v else [])
            for leaf in leaves:
                assert params[pre + leaf + ".weight"].placements == (Shard(0),), leaf
                assert params[pre + leaf + ".bias"].placements == (Shard(0),), leaf
            assert params[pre + "to_out.0.weight"].placements == (Shard(1),)
            assert params[pre + "to_out.0.bias"].placements == (Replicate(),)
            norms = ["norm_q", "norm_k"] + (["norm_added_k"] if a == "attn2" and i2v else [])
            for leaf in norms:
                assert params[pre + leaf + ".weight"].placements == (Shard(0),), leaf
                assert isinstance(model.get_submodule(pre + leaf), TpAcrossHeadsRMSNorm)
            attn = model.get_submodule(pre[:-1])
            assert attn.heads == H // tpd and attn._tp_full_heads == H
        assert params[f"blocks.{b}.ffn.net.0.proj.weight"].placements == (Shard(0),)
        assert params[f"blocks.{b}.ffn.net.2.weight"].placements == (Shard(1),)
        assert not isinstance(params[f"blocks.{b}.norm2.weight"], DTensor)  # replicated stays a plain tensor
    assert not isinstance(params["patch_embedding.weight"], DTensor)
    assert ref.config.num_attention_heads == model.config.num_attention_heads == H  # the config is untouched
    ref_out, ref_loss = _fwd_bwd(ref, i2v)
    out, loss = _fwd_bwd(model, i2v)
    _check_equal(model, ref, ref_out, ref_loss, out, loss, "forward/backward")
    # the replicated gradients are full on every peer: the average (the identity here) keeps them equal to the reference
    n = tp.sync_tp_replicated_grads(model, tp_mesh.get_group())
    assert n > 0
    _check_equal(model, ref, ref_out, ref_loss, out, loss, "after the replicated-gradient average")
    # none of the attention parameters is in the average (sharded: Shard(0) norm weights need no extra sync)
    reps = tp._tp_replicated_params(model)
    assert not any(k.endswith(("to_q.weight", "norm_q.weight", "to_out.0.weight")) for k in reps), sorted(
        reps
    )
    assert any(k.endswith("to_out.0.bias") for k in reps) and any(k.endswith("norm2.weight") for k in reps)


def _forward_counts(model, i2v):
    """The functional collectives of one forward pass (no autograd), by op, counted with ``CommDebugMode``."""
    from torch.distributed.tensor.debug import CommDebugMode

    x, t, text, image = _inputs(i2v)
    with torch.no_grad(), CommDebugMode() as comm:
        model(x, t, text, encoder_hidden_states_image=image, return_dict=False)
    counts = (
        comm.get_comm_counts()
    )  # keyed by op ("c10d_functional.all_reduce", ...), plain and coalesced variants
    return {
        n: sum(v for k, v in counts.items() if n in str(k))
        for n in ("all_gather", "reduce_scatter", "all_reduce")
    }


def _equiv_sp(rank, tp_mesh, i2v):
    """Sequence parallelism: output, loss and every gradient (after the replicated-gradient sync) equal the single-process
    model; the blocks hold ``S / tp`` tokens while the attention and the head see all ``S``; each TP region costs one
    all-gather and one reduce-scatter (three per block) where the row-parallel all-reduce was."""
    from torch.distributed.tensor import Replicate

    from primus.backends.diffusion.diffusers.distributed import tp

    tpd, layers = tp_mesh.size(), CFG["num_layers"]
    tokens, dim = (
        2 * 2 * 2,
        H * D,
    )  # patched frames x height x width of the [2, 4, 2, 4, 4] input; the hidden width
    ref, model, _ = _build(i2v, tp_mesh, sp=True)
    _, plain, _ = _build(i2v, tp_mesh, sp=False)
    # the partial-gradient parameters: the block modulation table and the cross-attention norm affine
    partial = tp._tp_partial_names(model)
    want = {
        f"blocks.{b}.{leaf}"
        for b in range(layers)
        for leaf in ("scale_shift_table", "norm2.weight", "norm2.bias")
    }
    assert partial == want, sorted(partial ^ want)
    assert not tp._tp_partial_names(plain)

    seen = {"block": [], "attn_in": [], "head_in": []}
    for b in model.blocks:
        b.register_forward_pre_hook(lambda m, a: seen["block"].append(tuple(a[0].shape)))
        b.attn1.register_forward_pre_hook(  # after the plan's gather hook: the DTensor the projections receive
            lambda m, a: seen["attn_in"].append((tuple(a[0].shape), tuple(a[0].placements)))
        )
    model.norm_out.register_forward_pre_hook(lambda m, a: seen["head_in"].append(tuple(a[0].shape)))
    seen_plain = []
    for b in plain.blocks:
        b.register_forward_pre_hook(lambda m, a: seen_plain.append(tuple(a[0].shape)))

    ref_out, ref_loss = _fwd_bwd(ref, i2v)
    out, loss = _fwd_bwd(model, i2v)
    assert seen["block"] == [(2, tokens // tpd, dim)] * layers, seen[
        "block"
    ]  # SP is really on: S / tp tokens per rank
    assert seen["attn_in"] == [((2, tokens, dim), (Replicate(),))] * layers, seen["attn_in"]
    assert seen["head_in"] == [(2, tokens, dim)], seen["head_in"]
    _fwd_bwd(plain, i2v)
    assert (
        seen_plain == [(2, tokens, dim)] * layers
    ), seen_plain  # the control: without it every block holds all S tokens
    n = tp.sync_tp_replicated_grads(model, tp_mesh.get_group())
    assert n > 0
    _check_equal(
        model, ref, ref_out, ref_loss, out, loss, "sequence parallel after the replicated-gradient sync"
    )

    sp_counts, plain_counts = _forward_counts(model, i2v), _forward_counts(plain, i2v)
    assert plain_counts["all_gather"] == plain_counts["reduce_scatter"] == 0, plain_counts
    assert (
        sp_counts["all_gather"] == 3 * layers + 1
    ), sp_counts  # attn1, attn2 and ffn of every block, and the head
    assert sp_counts["reduce_scatter"] == 3 * layers, sp_counts  # to_out.0 of both attentions and ffn.net.2
    assert sp_counts["all_reduce"] == plain_counts["all_reduce"] - 3 * layers, (
        sp_counts,
        plain_counts,
    )  # the QK norms stay


def _sp_refusals(rank, tp_mesh, i2v):
    """Per-token timestep embeddings (Wan 2.2 TI2V) and a token count that ``tp`` does not divide are refused at the
    first forward, on every rank (before any collective)."""
    import pytest

    tpd = tp_mesh.size()
    _, model, _ = _build(False, tp_mesh, sp=True)
    x, t, text, _ = _inputs(False)
    per_token = t[:, None].expand(2, 8).contiguous()  # [B, S] timesteps
    with pytest.raises(ValueError, match="TI2V"):
        model(x, per_token, text, return_dict=False)
    odd = torch.randn(2, 4, 3, 4, 2)  # 3 x 2 x 1 = 6 tokens: not divisible by tp 4
    if tpd == 4:
        with pytest.raises(ValueError, match=f"not divisible by tp_size {tpd}"):
            model(odd, t, text, return_dict=False)


def _mut_norm(rank, tp_mesh, i2v):
    from primus.backends.diffusion.diffusers.distributed.tp_norm import (
        TpAcrossHeadsRMSNorm,
    )

    ref, model, _ = _build(i2v, tp_mesh)

    class _NoReduce(TpAcrossHeadsRMSNorm):
        def forward(self, x):
            x32 = x.float()
            ms = x32.pow(2).sum(-1, keepdim=True) / self._full_dim
            return (x32 * torch.rsqrt(ms + self.eps) * self.weight.to_local().float()).to(x.dtype)

    for m in model.modules():
        if isinstance(m, TpAcrossHeadsRMSNorm):
            m.__class__ = _NoReduce
    _expect_broken(ref, model, i2v)


def _mut_heads(rank, tp_mesh, i2v):
    ref, model, _ = _build(i2v, tp_mesh)
    for m in model.modules():
        if hasattr(m, "_tp_full_heads"):
            m.heads = m._tp_full_heads  # the stock processor then forms H heads of head_dim / tp
    _expect_broken(ref, model, i2v)


def _expect_broken(ref, model, i2v):
    ref_out, ref_loss = _fwd_bwd(ref, i2v)
    try:
        out, loss = _fwd_bwd(model, i2v)
        _check_equal(model, ref, ref_out, ref_loss, out, loss, "mutant")
    except (AssertionError, RuntimeError):
        return  # killed
    raise RuntimeError("the mutant was not detected by the equivalence check")


def _mut_sync(rank, tp_mesh, i2v):
    from primus.backends.diffusion.diffusers.distributed import tp

    ref, model, _ = _build(i2v, tp_mesh)
    ref_out, ref_loss = _fwd_bwd(ref, i2v)
    out, loss = _fwd_bwd(model, i2v)
    group = tp_mesh.get_group()
    for _, p in tp._tp_replicated_params(model).items():  # a sum instead of the average
        if p.grad is not None:
            loc = tp._local(p.grad)
            dist.all_reduce(loc, op=dist.ReduceOp.SUM, group=group)
    try:
        _check_equal(model, ref, ref_out, ref_loss, out, loss, "mutant")
    except AssertionError:
        return
    raise RuntimeError("the wrong-average mutant was not detected")


_CASES = {
    "equiv": _equiv,
    "equiv_i2v": _equiv,
    "equiv_sp": _equiv_sp,
    "equiv_sp_i2v": _equiv_sp,
    "sp_refusals": _sp_refusals,
    "mut_norm": _mut_norm,
    "mut_heads": _mut_heads,
    "mut_sync": _mut_sync,
}
