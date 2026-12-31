###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused sigmoid top-k routing (Triton): Megatron's ``topk_routing_with_score_function`` (sigmoid scores, the
expert bias for the choice only, the top-k scores normalized and scaled), the dense routing probs and map, the
expert-bias token counts (``_apply_expert_bias``) and the expert indices the dispatchers derive from the routing
map, in one launch per pass instead of about twenty forward and as many backward.

Bit for bit as the eager ops (checked by ``test_muse_spark_router_topk.py`` against them, forward and backward):
* ``sigmoid(x) = 1 / (1 + exp(-x))`` with OCML's ``exp`` (torch's kernel);
* the top-k: the k largest biased scores, ties to the lower expert index, in the order ``torch.topk(sorted=True)``
  returns them: its stable warp merge sort's order (descending, ties by index) permuted by the bitonic sort
  that follows it (``bitonicSortKVInPlace``: 32 slots, 16 threads), which reorders equal scores; the
  permutation depends only on which neighbours are equal, so it is a table over the 2^(k-1) tie patterns;
* ``scores.sum(-1)`` over the k selected scores in the reduce kernel's order for k = 8:
  ``((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))``;
* the experts as the dispatchers derive them from the routing map: ascending (DeepEP's stable sort) and the
  order ``torch.topk`` gives the k ones of a row of the map (Mega MoE): the all-tied entry of that table.

The backward is the eager autograd graph written out (the same roundings and the same reduction order), so the
router's weight gradient does not change either.
"""

import torch
import triton
import triton.language as tl

from primus.backends.megatron.core.extensions._triton.direct_launch import direct_launch
from primus.core.utils.gpu_arch import is_gfx1250


@triton.jit
def _pick(M, kk, j):
    """Column ``j`` of a [BLOCK_T, K] tensor (exact: one nonzero term)."""
    return tl.sum(tl.where(kk[None, :] == j, M, tl.zeros_like(M)), axis=1)


@direct_launch
@triton.jit
def _route_fwd_kernel(
    Z,
    BIAS,
    TIES,
    PERM,
    PROBS,
    RMAP,
    TOP,
    ASC,
    ASCW,
    ORD,
    W,
    TPE,
    n_tokens,
    mult,
    scale,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    COUNT: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    rmask = rows < n_tokens
    cols = tl.arange(0, E)
    kk = tl.arange(0, K)
    m2 = rmask[:, None]
    z = tl.load(Z + rows[:, None] * E + cols[None, :], mask=m2, other=0.0)
    logits = z * mult
    s = 1.0 / (1.0 + tl.extra.hip.libdevice.exp(-logits))
    b = s + tl.load(BIAS + cols)[None, :]
    top = tl.zeros([BLOCK_T, K], dtype=tl.int32)
    sk = tl.zeros([BLOCK_T, K], dtype=tl.float32)
    pattern = tl.zeros([BLOCK_T], dtype=tl.int32)
    prev = tl.zeros([BLOCK_T], dtype=tl.float32)
    for k in tl.static_range(K):
        mx = tl.max(b, axis=1)
        idx = tl.min(tl.where(b == mx[:, None], cols[None, :], E), axis=1)
        sel = cols[None, :] == idx[:, None]
        sv = tl.sum(tl.where(sel, s, tl.zeros_like(s)), axis=1)
        top = tl.where(kk[None, :] == k, idx[:, None], top)
        sk = tl.where(kk[None, :] == k, sv[:, None], sk)
        if k > 0:
            pattern = pattern | ((mx == prev).to(tl.int32) << (k - 1))
        prev = mx
        b = tl.where(sel, float("-inf"), b)
    # torch.topk's order: slot j takes the stable-sorted entry TIES[pattern, j]
    tie = tl.load(TIES + pattern[:, None] * K + kk[None, :])
    pick3 = tie[:, :, None] == kk[None, None, :]  # [t, j, i]
    top = tl.sum(tl.where(pick3, top[:, None, :], 0), axis=2)
    sk = tl.sum(tl.where(pick3, sk[:, None, :], 0.0), axis=2)
    # scores.sum(-1) in the reduce kernel's order (k = 8), + 1e-20, then s / t * scale
    tsum = ((_pick(sk, kk, 0) + _pick(sk, kk, 1)) + (_pick(sk, kk, 2) + _pick(sk, kk, 3))) + (
        (_pick(sk, kk, 4) + _pick(sk, kk, 5)) + (_pick(sk, kk, 6) + _pick(sk, kk, 7))
    )
    t = tsum + 1e-20
    p = (sk / t[:, None]) * scale
    # dense probs and map
    dense = tl.zeros([BLOCK_T, E], dtype=tl.float32)
    rmap = tl.zeros([BLOCK_T, E], dtype=tl.int1)
    for k in tl.static_range(K):
        ik = _pick(top, kk, k)
        sel = cols[None, :] == ik[:, None]
        dense = tl.where(sel, _pick(p, kk, k)[:, None], dense)
        rmap = rmap | sel
    off = rows[:, None] * E + cols[None, :]
    tl.store(PROBS + off, dense, mask=m2)
    tl.store(RMAP + off, rmap.to(tl.int8), mask=m2)
    offk = rows[:, None] * K + kk[None, :]
    tl.store(TOP + offk, top.to(tl.int64), mask=m2)
    # ascending experts: rank of each selected expert among the row's k
    top3 = top[:, :, None]
    rank = tl.sum((top[:, None, :] < top3).to(tl.int32), axis=2)  # [BLOCK_T, K]: rank of top[:, k]
    asc = tl.sum(tl.where(rank[:, :, None] == kk[None, None, :], top3, 0), axis=1)  # asc[:, r]
    pr = tl.sum(tl.where(rank[:, :, None] == kk[None, None, :], p[:, :, None], 0.0), axis=1)  # probs of asc
    tl.store(ASC + offk, asc.to(tl.int64), mask=m2)
    tl.store(ASCW + offk, pr, mask=m2)
    # the order torch.topk gives the ones of the map: ORD[:, j] = asc[:, PERM[j]]
    perm = tl.load(PERM + kk)
    sel3 = perm[None, :, None] == kk[None, None, :]  # [1, j, r]
    ordv = tl.sum(tl.where(sel3, asc[:, None, :], 0), axis=2)
    ordw = tl.sum(tl.where(sel3, pr[:, None, :], 0.0), axis=2)
    tl.store(ORD + offk, ordv.to(tl.int64), mask=m2)
    tl.store(W + offk, ordw, mask=m2)
    if COUNT:
        tl.atomic_add(TPE + top, tl.full([BLOCK_T, K], 1.0, tl.float32), mask=m2, sem="relaxed")


@direct_launch
@triton.jit
def _route_bwd_kernel(
    Z,
    TOP,
    GP,
    ORD,
    GW,
    ASC,
    GA,
    DZ,
    n_tokens,
    mult,
    scale,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_GP: tl.constexpr,
    HAS_GW: tl.constexpr,
    HAS_GA: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    rmask = rows < n_tokens
    cols = tl.arange(0, E)
    kk = tl.arange(0, K)
    m2 = rmask[:, None]
    off = rows[:, None] * E + cols[None, :]
    offk = rows[:, None] * K + kk[None, :]
    z = tl.load(Z + off, mask=m2, other=0.0)
    y = 1.0 / (1.0 + tl.extra.hip.libdevice.exp(-(z * mult)))
    top = tl.load(TOP + offk, mask=m2, other=0).to(tl.int32)
    # the dense gradient of the routing probs: the dense consumers' plus the scattered grad of W at ORD
    if HAS_GP:
        gp = tl.load(GP + off, mask=m2, other=0.0)
    else:
        gp = tl.zeros([BLOCK_T, E], dtype=tl.float32)
    if HAS_GW:
        ordv = tl.load(ORD + offk, mask=m2, other=0).to(tl.int32)
        gw = tl.load(GW + offk, mask=m2, other=0.0)
        sc = tl.zeros([BLOCK_T, E], dtype=tl.float32)
        for j in tl.static_range(K):
            sc = tl.where(cols[None, :] == _pick(ordv, kk, j)[:, None], _pick(gw, kk, j)[:, None], sc)
        gp = gp + sc
    if HAS_GA:
        ascv = tl.load(ASC + offk, mask=m2, other=0).to(tl.int32)
        ga = tl.load(GA + offk, mask=m2, other=0.0)
        sa = tl.zeros([BLOCK_T, E], dtype=tl.float32)
        for j in tl.static_range(K):
            sa = tl.where(cols[None, :] == _pick(ascv, kk, j)[:, None], _pick(ga, kk, j)[:, None], sa)
        gp = gp + sa
    sk = tl.zeros([BLOCK_T, K], dtype=tl.float32)
    dq = tl.zeros([BLOCK_T, K], dtype=tl.float32)
    for k in tl.static_range(K):
        sel = cols[None, :] == _pick(top, kk, k)[:, None]
        sk = tl.where(kk[None, :] == k, tl.sum(tl.where(sel, y, 0.0), axis=1)[:, None], sk)
        dq = tl.where(kk[None, :] == k, tl.sum(tl.where(sel, gp, 0.0), axis=1)[:, None], dq)
    dq = dq * scale
    t = (
        ((_pick(sk, kk, 0) + _pick(sk, kk, 1)) + (_pick(sk, kk, 2) + _pick(sk, kk, 3)))
        + ((_pick(sk, kk, 4) + _pick(sk, kk, 5)) + (_pick(sk, kk, 6) + _pick(sk, kk, 7)))
    ) + 1e-20
    da = dq / t[:, None]
    e = -dq * ((sk / t[:, None]) / t[:, None])
    dt = ((_pick(e, kk, 0) + _pick(e, kk, 1)) + (_pick(e, kk, 2) + _pick(e, kk, 3))) + (
        (_pick(e, kk, 4) + _pick(e, kk, 5)) + (_pick(e, kk, 6) + _pick(e, kk, 7))
    )
    g = da + dt[:, None]
    ds = tl.zeros([BLOCK_T, E], dtype=tl.float32)
    for k in tl.static_range(K):
        ds = tl.where(cols[None, :] == _pick(top, kk, k)[:, None], _pick(g, kk, k)[:, None], ds)
    dz = ((ds * (1.0 - y)) * y) * mult
    tl.store(DZ + off, dz, mask=m2)


@direct_launch
@triton.jit
def _count_finish_kernel(SCR, TPE, E: tl.constexpr):
    """``TPE += SCR`` rounded once to TPE's dtype (fp32 counts), then ``SCR = 0`` for the next call."""
    cols = tl.arange(0, E)
    c = tl.load(SCR + cols)
    b = tl.load(TPE + cols).to(tl.float32)
    tl.store(TPE + cols, (b + c).to(TPE.dtype.element_ty))
    tl.store(SCR + cols, tl.zeros_like(c))


_BLOCK_T = 8
# The backward's rows are independent and each of its sums over experts has one nonzero term, so its warp count
# changes no value. On gfx1250 two warps per _BLOCK_T rows are faster.
_BWD_WARPS_GFX1250 = 2
_TABLES = {}
_SCRATCH = {}


def _count_scratch(device, e):
    t = _SCRATCH.get((device, e))
    if t is None:
        t = _SCRATCH[(device, e)] = torch.zeros(e, dtype=torch.float32, device=device)
    return t


def _bitonic_sort_order(keys, sort_size=32):
    """The order PyTorch's ``bitonicSortKVInPlace`` (``SortUtils.cuh``: ``sort_size`` slots, half as many
    threads, GT comparator for a descending sort, invalid slots last) gives the entries ``keys`` (sorted
    descending, padded with invalid slots), as positions into ``keys``."""
    n = len(keys)
    k = list(keys) + [0.0] * (sort_size - n)
    v = list(range(sort_size))
    ok = [True] * n + [False] * (sort_size - n)

    def swap(a, b, flag):
        if ((k[a] > k[b] and ok[a]) or not ok[b]) == flag:
            k[a], k[b], v[a], v[b], ok[a], ok[b] = k[b], k[a], v[b], v[a], ok[b], ok[a]

    size = 2
    while size < sort_size:
        stride = size // 2
        while stride > 0:
            for t in range(sort_size // 2):
                pos = 2 * t - (t & (stride - 1))
                swap(pos, pos + stride, (t & (size // 2)) != 0)
            stride //= 2
        size *= 2
    stride = sort_size // 2
    while stride > 0:
        for t in range(sort_size // 2):
            pos = 2 * t - (t & (stride - 1))
            swap(pos, pos + stride, False)
        stride //= 2
    return v[:n]


def tie_orders(k):
    """[2^(k-1), k]: for each pattern of equal neighbours among k descending scores (bit j: score j == score
    j + 1), the order ``torch.topk(sorted=True)`` returns them in, as positions in the stable descending order.
    """
    rows = []
    for pattern in range(1 << (k - 1)):
        keys, v = [], float(k)
        for j in range(k):
            if j and not (pattern >> (j - 1)) & 1:
                v -= 1.0
            keys.append(v)
        rows.append(_bitonic_sort_order(keys))
    return rows


def _tables(device, k):
    t = _TABLES.get((device, k))
    if t is None:
        ties = tie_orders(k)
        ties_t = torch.tensor(ties, dtype=torch.int32, device=device)
        # Mega MoE: topk of a row of the map, k ones (all tied), as positions in the ascending list of the ones
        perm_t = torch.tensor(ties[-1], dtype=torch.int32, device=device)
        t = _TABLES[(device, k)] = (ties_t, perm_t)
    return t


def supported(z: torch.Tensor, topk: int) -> bool:
    """Whether the kernels take logits ``z`` [T, E] for top-``topk``: fp32 on an AMD GPU, k = 8 (the reduction order
    above), a power-of-two expert count from 16 to 512."""
    e = z.shape[-1]
    return (
        z.is_cuda
        and torch.version.hip is not None
        and z.dtype == torch.float32
        and z.dim() == 2
        and z.is_contiguous()
        and topk == 8
        and 16 <= e <= 512
        and e & (e - 1) == 0
        and z.numel() < 2**31
    )


class FusedSigmoidTopK(torch.autograd.Function):
    """(probs [T, E], routing_map [T, E] bool, experts ascending [T, K], experts in the map-topk order [T, K],
    their probs [T, K], the probs of the ascending experts [T, K]) from the raw router logits ``z`` [T, E] (fp32,
    before ``mult``)."""

    @staticmethod
    def forward(ctx, z, bias, mult, scale, topk, tokens_per_expert):
        n, e = z.shape
        dev = z.device
        probs = torch.empty(n, e, dtype=torch.float32, device=dev)
        rmap = torch.empty(n, e, dtype=torch.bool, device=dev)
        top = torch.empty(n, topk, dtype=torch.int64, device=dev)
        asc = torch.empty_like(top)
        ordv = torch.empty_like(top)
        w = torch.empty(n, topk, dtype=torch.float32, device=dev)
        aw = torch.empty_like(w)
        count = tokens_per_expert is not None
        # The counts go straight into an fp32 buffer (exact integers). Megatron's compiled _apply_expert_bias
        # adds the micro-batch's counts into the buffer rounding once to its dtype (a bf16 buffer under
        # Float16Module), so for any other dtype they are summed in an fp32 scratch and added by a second launch.
        direct = count and tokens_per_expert.dtype == torch.float32 and tokens_per_expert.is_contiguous()
        target = tokens_per_expert if direct else (_count_scratch(dev, e) if count else probs)
        ties_t, perm_t = _tables(dev, topk)
        _route_fwd_kernel[(triton.cdiv(n, _BLOCK_T),)](
            z,
            bias,
            ties_t,
            perm_t,
            probs,
            rmap,
            top,
            asc,
            aw,
            ordv,
            w,
            target,
            n,
            float(mult),
            float(scale),
            E=e,
            K=topk,
            BLOCK_T=_BLOCK_T,
            COUNT=count,
            num_warps=4,
            # no FMA contraction: every product rounds on its own, as in the eager ops
            enable_fp_fusion=False,
        )
        if count and not direct:
            _count_finish_kernel[(1,)](target, tokens_per_expert, E=e, num_warps=4)
        ctx.save_for_backward(z, top, ordv, asc)
        ctx.mult, ctx.scale = float(mult), float(scale)
        ctx.mark_non_differentiable(rmap, asc, ordv)
        ctx.set_materialize_grads(False)
        return probs, rmap, asc, ordv, w, aw

    @staticmethod
    def backward(ctx, gp, _gmap, _gasc, _gord, gw, ga):
        z, top, ordv, asc = ctx.saved_tensors
        n, e = z.shape
        gp = None if gp is None else gp.contiguous()
        gw = None if gw is None else gw.contiguous()
        ga = None if ga is None else ga.contiguous()
        dz = torch.empty_like(z)
        _route_bwd_kernel[(triton.cdiv(n, _BLOCK_T),)](
            z,
            top,
            gp if gp is not None else z,
            ordv,
            gw if gw is not None else z,
            asc,
            ga if ga is not None else z,
            dz,
            n,
            ctx.mult,
            ctx.scale,
            E=e,
            K=top.shape[1],
            BLOCK_T=_BLOCK_T,
            HAS_GP=gp is not None,
            HAS_GW=gw is not None,
            HAS_GA=ga is not None,
            num_warps=_BWD_WARPS_GFX1250 if is_gfx1250() else 4,
            # no FMA contraction: every product rounds on its own, as in the eager ops
            enable_fp_fusion=False,
        )
        return dz, None, None, None, None, None


def fused_sigmoid_topk(z, bias, mult, scale, topk, tokens_per_expert=None):
    return FusedSigmoidTopK.apply(z, bias, mult, scale, topk, tokens_per_expert)
