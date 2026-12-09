###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################
#
# PROVENANCE: this file was written by following
#   primus_turbo/flydsl/attention/flash_attn_bwd_stock.py
#   of Primus-Turbo at commit d7ae81a26d04fd6044be44cbd640e3a812e02f6b
#   (sha256 of that file: 09b7a40030b580bb9b980c4316386f27127ba72fca22667aa4d1fc5d24aec27a).
# The header above is that file's own, kept as it stands. THIS FILE WAS MODIFIED for the Mistral Large 4
# top-k sparse attention kernel (K2 v0); changed sites are marked "K2 v0" in the comments, and "the seed"
# there means the original Primus-Turbo code.
# What was changed: the kernel's body and LDS allocator are exported for the two-role kernel; the weights and the score gradients are packed as two bf16 terms each and dV's and dK's
#   products run on both (_k2_pack2, _k2_two, new); the query is staged as handed and the scale is applied to the f32 score products (the accumulator's
#   start divided by it; dK's fold the plain scale);
#   only the row-product kernel and the main backward kernel are kept (the fold kernels, the transpose kernel,
#   the sink kernel and the host schedules are dropped, and with them the import of the library's die remap);
#   in the main kernel: the dQ product, the hand-off of the score gradient through LDS and the scaled K tile
#   are removed; the bit mask replaces the position masks at every live element; the masked value is finite;
#   the query blocks are walked ascending.
#   Ported to Primus-Turbo badfdfae / FlyDSL 0.5: the second term's widening of the first is exact (an LLVM fpext with no fast-math flag, _k2_pack2):
#     FlyDSL 0.5 gives an unflagged conversion the module's fast-math hint, and the backend then folded the
#     second term away (and spilled the body's registers).
#   Checked against primus_turbo/flydsl/attention/flash_attn_bwd_stock.py at commit
#   badfdfaefd100a1644062734724c5a32013c287c (sha256 58fc3ca139fdd9d9f69159f84e67487bda2e521ad6a29ded1686ce3828671094):
#   its changes since d7ae81a add callers and head widths this file does not take (MLA, all-gather-KV, Ulysses).
# The licence the header names is the file LICENSE-APACHE in this directory.
###############################################################################

"""flash_attn backward kernel builders for FlyDSL (gfx950 / MI355X): odo, dkdv, dq.

Bitwise deterministic except the a16 dQ path (see _dq_a16_for), which accumulates dQ atomically.
"""

import math as host_math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.runtime.device import get_rocm_arch as get_hip_arch
from flydsl.utils.smem_allocator import SmemAllocator, SmemPtr

from primus_turbo.flydsl.utils import buffer_ops

_LOG2E = host_math.log2(host_math.e)
# q rows one dkdv work-group folds per q-loop step. A wider tile, and warp specialisation,
# are both register-walled: neither leaves room to co-reside two waves per SIMD.
_BWD_BLOCK_Q = 64
# K2 v0: filled by build_flash_attn_bwd_dkdv_module for the two-role kernel (k2v0_kvqo.py).
_K2_EXPORT = {}

_MFMA_TIE_CONS = ("=a,v,v,0", "=a,a,v,0")

# sched_barrier mask that lets MFMA -- and only MFMA -- be scheduled across the barrier.
_SB_MFMA_ONLY = 0x8

# dkdv MFMA-accumulator AGPR forcing (amdgpu-agpr-alloc): only pays off once the body
# is VGPR-lean, so it is disabled here. On the four-wave fused body it is not even a
# knob -- the compiler's own split is already byte-identical across the range tried.
_DKDV_AGPR = 0
_G3D_FULL_BAND = 8

# Pads dQ split-K band groups off a power-of-two stride so QDESC's same-row groups do not co-alias. D128 only.
_WSQ_BAND_PAD = 1 << 20
# Bands per interleaved dQ partial row: adjacent bands share a row so their same-row groups fill
# whole DRAM pages, bounded by what keeps a group slice inside a 32-bit num_records (see _wsq_ilv).
_WSQ_BAND_ILV = 8
# DPP quad_perm:[1,0,3,2], swaps a value between the two halves of every lane pair.
_QUAD_SWAP = 0xB1
# gfx950: 8 XCDs each with a private L2 slice, picked by block_id % _NUM_XCD.
_NUM_XCD = 8
# gfx950 compute units. Only used to ask whether a dispatch is narrower than the machine.
_NUM_CU = 256


def _wsq_ilv(nb, B, Sq, hd, elem_bytes=2):
    """Bands per interleaved dQ partial row: a power of two dividing nb (see _WSQ_BAND_ILV)."""
    ilv = 1
    while ilv * 2 <= _WSQ_BAND_ILV and nb % (ilv * 2) == 0 and B * Sq * hd * elem_bytes * ilv * 2 < (1 << 32):
        ilv *= 2
    return ilv


# Cap on the dQ split-K partial workspace. Its natural size is bands*|dQ|, which follows the
# SQUARE of the context length, so a long context asks for hundreds of GB where the split pair
# asks for none -- capacity, not speed, is what still needs the Q-outer dq kernel there. Past
# the cap the band axis is walked in groups (see _band_span_for) and the reduce carries the
# running fp32 sum from group to group, so the footprint follows the cap instead of the context.
_WSQ_BUDGET_BYTES = 16 << 30


def _band_span_for(n_bands, band_bytes, ilv, whole=True, axis_bytes=None):
    """Bands one dkdv pass owns; 0 when the whole band axis fits the workspace budget.

    A power-of-two multiple of the band interleave, so a pass boundary is also a band-group
    boundary and every pass sees the same slot layout the single-pass workspace has. As large
    as the cap allows: the carry the groups hand each other is re-read once per group, so the
    whole cost of walking the axis in groups falls as the group grows.

    ``whole`` also asks the span to TILE the band axis, which a dense pass needs because its
    launch addresses kv by the group's own extent -- a partial last group would reach past
    the axis and write dK/dV into the next slot. A ragged launch takes its kv extent from
    cu_seqlens instead, so a partial last group's tiles sit above every segment's kv length
    and retire without touching memory, so there the span is free of the band axis and only
    has to fit the cap -- but NOT free of the dispatch: the kv tile axis sits above the XCD
    term in the dkdv decode, so the grid is walked in runs of _NUM_XCD tiles and a span that
    is not a whole number of them puts the tail of one segment and the head of the next in
    the same run, whose makespan is the longest walk in it. Rounding the span down to a run
    beats every span between two runs by more than the extra pass it costs.
    """
    if (n_bands * band_bytes if axis_bytes is None else axis_bytes) <= _WSQ_BUDGET_BYTES:
        return 0
    if not whole:
        span = max(1, _WSQ_BUDGET_BYTES // band_bytes)
        return span - span % _NUM_XCD if span >= _NUM_XCD else span
    span = ilv
    while span * 2 < n_bands and n_bands % (span * 2) == 0 and span * 2 * band_bytes <= _WSQ_BUDGET_BYTES:
        span *= 2
    return span if span < n_bands else 0


def _wsq_ring_for(n_bands, block_kv, window_left, ilv, block_q=_BWD_BLOCK_Q):
    """Band groups the dQ partial workspace keeps live; 0 = one group per band.
    A finite window bounds how far a q block's dQ slot travels, so bands further apart write
    DISJOINT rows and may share a slot -- one writer per slot, which the fixed-order reduce needs.

    The bound is the band distance at which the q BLOCK ranges stop touching: a band takes the
    whole block_q run its kv rows plus the window reach into, so bands up to ``dmax`` apart can
    share a block and everything past that is slack the workspace pays for in whole dQ images.
    """
    if window_left < 0:
        return 0
    dmax = (block_kv + window_left + block_q - 2) // block_kv
    grp = (dmax + ilv - 1) // ilv + 1
    return 0 if grp * ilv >= n_bands else grp


def _wsq_pair_ok(n_bands, ilv, block_kv, Sq, Skv, window_left, sbhd, band_span, ring):
    """Band groups, when group g and group ng-g can share one slab; 0 = each keeps its own.
    Under full causal the slab prefix group g never writes is EXACTLY the rows group ng-g needs, so
    the two fold into one slab; a window, a ragged launch or a band-group pass has no such diagonal."""
    if not sbhd or window_left >= 0 or band_span or ring or Sq != Skv:
        return 0
    ng = n_bands // ilv
    return ng if ng % 2 == 0 and ng * ilv * block_kv == Skv else 0


# NOTE: nothing here keeps a device tensor across calls. Under torch.compile's cudagraph
# trees the allocator is pointed at the graph pool for the whole tree, so a tensor cached by
# a kernel launched in that window stays resident in the pool while being no output of any
# graph -- which is exactly what "live storage data ptrs are in the cudagraph pool but not
# accounted for" reports. Re-allocating instead costs nothing measurable (the caching
# allocator hands back the same block): the deployment table moves 874.05 -> 872.37 backward
# TFLOPS and the varlen table is flat, both inside this node's noise.


def _band_lo_table(n_bands, span, device):
    """First band of each pass, as a device scalar the kernels read.

    A pass base cannot ride a scalar argument: the launch cache keys on the scalar signature,
    so a per-pass value would recompile both kernels once per pass. A one-element SLICE of this
    table is a tensor argument instead, which that cache ignores.
    """
    return torch.arange(0, n_bands, span, device=device, dtype=torch.int32)


def _cu_band_rows(cu_kv, n_bands, span):
    """cu_seqlens_kv with each pass's first band appended, one row per pass.

    A ragged launch needs the real segment table in the argument slot a dense band group
    hands its first band in, so the band rides one entry PAST the table. Built per call
    because the table is the caller's, and read as a row rather than a scalar argument for
    the same reason the dense table is (see _band_lo_table).
    """
    lo = _band_lo_table(n_bands, span, cu_kv.device)
    return torch.cat(
        (cu_kv.to(torch.int32).unsqueeze(0).expand(lo.numel(), cu_kv.numel()), lo.unsqueeze(1)),
        dim=1,
    )


def _qsp_absolute(head_dim, block_kv, q_split, block_q=_BWD_BLOCK_Q):
    """Whether the dkdv body must key its q_split subsets on the ABSOLUTE q block index.
    The band-relative walk and the reduce's ``(q/BLOCK_Q) % q_split`` map coincide only when a
    band is a whole number of split strides; re-phasing restores it when they do not."""
    return head_dim == 128 and q_split > 1 and (block_kv // block_q) % q_split != 0


def _qsp_cuttable(Sq, q_split, block_q=_BWD_BLOCK_Q):
    """Whether a pipeline chunk may own a q_split SUBSET of the q blocks.

    Both the body and the reduce address a subset as the q blocks with ``(q/BLOCK_Q) %
    q_split == split``, which only partitions the rows when the splits tile the q blocks
    -- Sq=16384 over q_split=3 leaves a remainder block whose rows no chunk would reduce.
    """
    return Sq % (block_q * q_split) == 0


def _llvm_value(value):
    if hasattr(value, "ir_value") and not isinstance(value, ir.Value):
        return value.ir_value()
    return value


def _extract_aligned_pointer(tensor, address_space=None) -> ir.Value:
    from flydsl._mlir.dialects import fly as _fly

    ptr_type = ir.Type.parse("!llvm.ptr" if address_space is None else f"!llvm.ptr<{address_space}>")
    return _fly.extract_aligned_pointer_as_index(ptr_type, _llvm_value(tensor))


def _pointer_load(result_type: ir.Type, ptr: ir.Value) -> ir.Value:
    return llvm.LoadOp(result_type, _llvm_value(ptr)).result


def _cached_launch(cache, jit_fn, hints, args, kwargs):
    """Reuse the compiled artifact across calls that share a scalar signature."""
    if kwargs:
        if hints is None:
            return jit_fn(*args, **kwargs)
        with CompilationContext.compile_hints(hints):
            return jit_fn(*args, **kwargs)
    key = tuple(type(a) for a in args[:-1] if not isinstance(a, torch.Tensor))
    fn = cache.get(key)
    if fn is None:
        if len(cache) >= 64:
            cache.clear()
        if hints is None:
            fn = flyc.compile(jit_fn, *args)
        else:
            with CompilationContext.compile_hints(hints):
                fn = flyc.compile(jit_fn, *args)
        cache[key] = fn
    return fn(*args)


def _if_wave(cond, vals, then_fn, else_fn):
    """scf.if threading ``vals`` through both arms, for a wave-uniform ``cond``.
    Built directly rather than traced: the tracer only carries plain named variables across a
    dynamic branch, and these are lists."""
    from flydsl._mlir.dialects import scf

    _v = [_raw(v) for v in vals]
    op = scf.IfOp(_raw(cond), [x.type for x in _v], has_else=True)
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        scf.YieldOp([_raw(x) for x in then_fn()])
    if not op.regions[1].blocks:
        op.regions[1].blocks.append()
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        else_fn()
        scf.YieldOp(_v)
    return list(op.results)


def _mc_clear(mt, nt):
    """Mask class of a 16-tile on a wave whose kv rows all sit below the causal edge."""
    return 0


def _mc_diag(mt, nt):
    """Mask classes of the DIAGONAL wave: its kv 16-tile nt starts on q 16-tile mt = nt, so
    only the nt == mt tile of a row needs the compare/select set -- above it every element is
    past the causal edge, below it none is, whatever the causal offset (see MASK_ALIGN)."""
    _d = nt - mt
    return 0 if _d < 0 else (1 if _d == 0 else 2)


def dtype_to_elem_type(dtype_str):
    if dtype_str == "bf16":
        return fx.BFloat16
    if dtype_str == "f16":
        return fx.Float16
    raise ValueError(f"unsupported dtype: {dtype_str!r} (expected 'bf16' or 'f16')")


def build_flash_attn_bwd_odo_module(
    num_heads,
    head_dim,
    dtype_str="bf16",
    waves_per_eu=4,
    block=256,
    sbhd=False,  # SBHD [S,B,H,D] native O/dO layout (seq-step = B*H*D)
    token_major=False,  # True: DELTA is packed [S,Hq] (the ragged layout, see below)
    spw=8,  # q rows per work-group tile (the rest of the tile is q-heads)
    q_split=1,
    qsp_lo=0,
    n_qsp=None,  # None: every q block (no q-split sub-range)
    fill_img=False,
    bat_lo=0,
    bat_all=None,
):
    """Identity-delta ("odo") kernel: DELTA[b,hq,s] = -sum_d O[b,s,hq,d]*dO[b,s,hq,d].

    LPR lanes cooperate on one (b,s,hq) row -- one 16 B chunk of O and of dO each -- and
    fold their partials with an xor butterfly over the low lane bits (ds_bpermute is the
    LDS crossbar only: no allocation, no barrier), then one lane stores the negated scalar
    (the dkdv/dq fold convention) to the transposed [B,Hq,S] delta -- or, under
    ``token_major``, to the packed [S,Hq] one the ragged backward reads.

    A row is D*2 = 128 B, so one lane per row makes every load instruction touch 64
    separate lines and read 1.95x the bytes it needs (measured L1->L2 0.788 GB against
    0.405 GB of O/dO); with LPR lanes per row a load instruction covers 64/LPR whole rows
    instead, which took the kernel from 108 to 72 us (3.8 -> 5.7 TB/s) at B=3 S=8192 Hq64
    D64. The reduction is a tree rather than a linear chain, so DELTA is not bit-identical
    to the one-lane-per-row form (still fully deterministic). block=512 measured 78 us;
    waves_per_eu no longer matters (two loads per thread).

    Which (b, hq, s) a lane owns comes from an SPW x HPW tile of (q, q-head) rather than
    from a flat row index -- see SPW below -- which took it to 65 us / 6.26 TB/s and also
    removes the per-thread dynamic division by seq_len that the flat form needed.
    """
    assert dtype_str == "bf16", "odo kernel targets bf16"
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "odo kernel targets gfx950"
    elem_dtype = dtype_to_elem_type(dtype_str)
    HEAD_DIM = head_dim
    NUM_HEADS_Q = num_heads
    VEC = 8
    assert HEAD_DIM % VEC == 0
    NVEC = HEAD_DIM // VEC
    BLOCK = block
    LPR = NVEC  # lanes per row: the whole row in one 16 B load each
    ROWS_PER_WG = BLOCK // LPR
    assert BLOCK % LPR == 0 and LPR in (2, 4, 8, 16, 32, 64), f"bad lanes/row {LPR}"
    # A work-group owns SPW consecutive q of HPW consecutive q-heads. DELTA is transposed
    # [B,Hq,S], so the natural flat-row tiling (one q, ROWS_PER_WG heads) writes scalars a
    # full S floats apart -- one cache line touched per 4 B. Trading heads for q instead
    # makes each work-group write SPW*4 contiguous DELTA bytes per head while the O/dO
    # side keeps SPW runs of HPW*D*2 contiguous bytes; past SPW=8 the shrinking O/dO run
    # costs more than the extra DELTA coalescing pays for.
    HPW = ROWS_PER_WG // min(spw, ROWS_PER_WG)
    while HPW > 1 and NUM_HEADS_Q % HPW:
        HPW //= 2
    SPW = ROWS_PER_WG // HPW
    N_QSP = q_split if n_qsp is None else n_qsp
    assert 1 <= N_QSP <= q_split and 0 <= qsp_lo <= q_split - N_QSP
    assert N_QSP == q_split or (sbhd and _BWD_BLOCK_Q % SPW == 0)
    WG_PER_STILE = NUM_HEADS_Q // HPW
    STPB = _BWD_BLOCK_Q // SPW  # s-tiles per q block
    FILL_IMG = bool(fill_img)
    BAT_LO = int(bat_lo)
    assert bat_all is None or (sbhd and not token_major), "odo batch sub-range is SBHD-only"

    @flyc.kernel(name="flash_attn_bwd_odo_kernel", known_block_size=[BLOCK, 1, 1])
    def flash_attn_bwd_odo_kernel(
        O: fx.Tensor,
        DO: fx.Tensor,
        DELTA: fx.Tensor,
        IMG: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
    ):
        elem_dtype_l = elem_dtype
        fm = fx.arith.FastMathFlags.fast

        def _fadd(a, b):
            return arith.addf(_raw(a), _raw(b), fastmath=fm)

        def _fmul(a, b):
            return arith.mulf(_raw(a), _raw(b), fastmath=fm)

        c_zero_f = fx.Float32(0.0)

        bid = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        chunk = tid % fx.Index(LPR)
        sl = fx.Index(seq_len)
        ball = fx.Index(batch_size) if bat_all is None else fx.Index(bat_all)
        total = ball * sl * fx.Index(NUM_HEADS_Q)
        # (b, h-tile, s-tile) from the work-group id; only the s extent is dynamic, so
        # only that one division is a real (work-group uniform, hence SALU) divide.
        # The head tile is the fastest-varying axis so that NUM_HEADS_Q/HPW consecutive
        # work-groups sweep one contiguous SPW*Hq*D run of O/dO; making the s tile fastest
        # instead spreads the read stream over SPW*Hq*D-strided addresses (80 vs 68 us).
        if const_expr(N_QSP < q_split):
            _wg_qb = fx.Index(STPB * WG_PER_STILE) * fx.Index(batch_size)
            _qb, _in = bid // _wg_qb, bid % _wg_qb
            bid = ((_qb // fx.Index(N_QSP)) * fx.Index(q_split) + fx.Index(qsp_lo)) * _wg_qb + _in
            bid = bid + (_qb % fx.Index(N_QSP)) * _wg_qb
        ht = bid % fx.Index(WG_PER_STILE)
        _r = bid // fx.Index(WG_PER_STILE)
        if const_expr(sbhd):
            b = _r % fx.Index(batch_size)
            st = _r // fx.Index(batch_size)
            if const_expr(BAT_LO):
                b = b + fx.Index(BAT_LO)
        else:
            n_stile = (sl + fx.Index(SPW - 1)) // fx.Index(SPW)
            st = _r % n_stile
            b = _r // n_stile
        row_local = tid // fx.Index(LPR)
        hq = ht * fx.Index(HPW) + row_local % fx.Index(HPW)
        s = st * fx.Index(SPW) + row_local // fx.Index(HPW)
        in_range = ArithValue(s < sl)
        # O/dO ride an unbounded (max_size) descriptor, so a tail work-group's OOB rows are
        # clamped to q row 0 here rather than relying on num_records; their store is masked.
        s = fx.Index(in_range.select(s, fx.Index(0)))

        o_rsrc = buffer_ops.create_buffer_resource(O, max_size=True)
        do_rsrc = buffer_ops.create_buffer_resource(DO, max_size=True)
        # DELTA must carry its real bound: a masked-off buffer_store is lowered to an
        # offset of 0x7fffffff and dropped by num_records, so an unbounded descriptor
        # would let the LPR-1 non-storing lanes of every row write 2 GB past the tensor.
        delta_rsrc = buffer_ops.create_buffer_resource(
            DELTA, max_size=False, num_records_bytes=_raw(total * fx.Index(4))
        )

        # THD packs O/dO as [B,S,Hq,D] but SBHD is [S,B,Hq,D], so the seq step is B*Hq*D
        # there. DELTA stays batch-major [B,Hq,S] in both cases.
        if const_expr(sbhd):
            base = ((s * ball + b) * fx.Index(NUM_HEADS_Q) + hq) * fx.Index(HEAD_DIM)
        else:
            base = ((b * sl + s) * fx.Index(NUM_HEADS_Q) + hq) * fx.Index(HEAD_DIM)
        # This lane's 16 B slice of the row; both loads are in flight before either is used.
        # Both streams non-temporal: O/dO is touched once and the set outruns LLC (same for dQ reduce).
        off = base + chunk * fx.Index(VEC)
        ov = buffer_ops.buffer_load(o_rsrc, off, vec_width=VEC, dtype=elem_dtype_l, cache_modifier=2)
        dv = buffer_ops.buffer_load(do_rsrc, off, vec_width=VEC, dtype=elem_dtype_l, cache_modifier=2)
        if const_expr(FILL_IMG):
            img_rsrc = buffer_ops.create_buffer_resource(
                IMG, max_size=False, num_records_bytes=_raw(total * fx.Index(HEAD_DIM * 2))
            )
            img_off, img_mask = off, in_range
            buffer_ops.buffer_store(
                Vec.filled(VEC, 0.0, fx.Float32).to(elem_dtype_l).ir_value(),
                img_rsrc,
                img_off * fx.Index(2),
                mask=img_mask,
                offset_is_bytes=True,
            )
        prod = Vec(ov).to(fx.Float32) * Vec(dv).to(fx.Float32)
        acc = fx.Float32(0.0)
        for i in range_constexpr(VEC):
            acc = fx.Float32(_fadd(acc, Vec(prod)[i]))

        # Fold the LPR lanes of a row: they differ only in the low log2(LPR) lane bits.
        lane_i32 = fx.Int32(tid % fx.Index(64))
        for m in [1 << i for i in range_constexpr(LPR.bit_length() - 1)]:
            idx = _raw((lane_i32 ^ fx.Int32(m)) * fx.Int32(4))
            part = _raw(Vec.from_elements([acc], fx.Float32).bitcast(fx.Int32)[0])
            peer = rocdl.ds_bpermute(fx.Int32.ir_type, idx, part)
            peer_f = fx.Float32(_raw(Vec.from_elements([fx.Int32(peer)], fx.Int32).bitcast(fx.Float32)[0]))
            acc = fx.Float32(_fadd(acc, peer_f))

        # DELTA is transposed [B,Hq,S]: delta[b,hq,s] at (b*Hq + hq)*S + s. The ragged
        # backward instead keeps DELTA packed by token, the layout its LSE already has and
        # the fused body's per-segment gather reads (called with batch_size=1, s = token).
        if const_expr(token_major):
            delta_off = s * fx.Index(NUM_HEADS_Q) + hq
        else:
            delta_off = (b * fx.Index(NUM_HEADS_Q) + hq) * sl + s
        neg_acc = arith.subf(_raw(c_zero_f), _raw(acc), fastmath=fm)
        buffer_ops.buffer_store(
            fx.Float32(neg_acc),
            delta_rsrc,
            delta_off * fx.Index(4),
            mask=in_range & ArithValue(chunk == fx.Index(0)),
            offset_is_bytes=True,
        )

    @flyc.jit
    def launch_flash_attn_bwd_odo(
        O: fx.Tensor,
        DO: fx.Tensor,
        DELTA: fx.Tensor,
        IMG: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        stream: fx.Stream,
    ):
        n_stile = (fx.Index(seq_len) + fx.Index(SPW - 1)) // fx.Index(SPW)
        if const_expr(N_QSP < q_split):
            n_stile = n_stile // fx.Index(q_split) * fx.Index(N_QSP)
        grid_x = fx.Index(batch_size) * fx.Index(WG_PER_STILE) * n_stile
        flash_attn_bwd_odo_kernel(
            O,
            DO,
            DELTA,
            IMG,
            batch_size,
            seq_len,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": f"{int(BLOCK)},{int(BLOCK)}",
            },
        ).launch(grid=(grid_x, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    _compiled: dict = {}

    def _launch(O, DO, DELTA, batch_size, seq_len, stream, img=None):
        assert img is not None or not FILL_IMG, "fill_img build needs an img argument"
        args = (O, DO, DELTA, DELTA if img is None else img, batch_size, seq_len, stream)
        return _cached_launch(_compiled, launch_flash_attn_bwd_odo, None, args, {})

    def _compile(*args):
        return flyc.compile(launch_flash_attn_bwd_odo, *args)

    _launch.compile = _compile
    return _launch


def build_flash_attn_bwd_dkdv_module(
    num_heads,
    head_dim,
    causal=True,
    dtype_str="bf16",
    sm_scale=None,
    waves_per_eu=2,
    block_kv=128,
    # block_q: q rows staged per q-loop trip (None = _BWD_BLOCK_Q). Under a left window a
    # band's q extent is exactly BLOCK_KV + W rows, so a block_q that divides it walks the
    # SAME (kv,q) area in fewer staging trips -- 96 covers 64+128 in two instead of three.
    block_q=None,
    num_kv_heads=None,
    q_split=2,
    window_left=-1,
    batch_size=None,  # compile-time B; required for SBHD seq-step stride bake
    sbhd=False,  # SBHD [S,B,H,D] native layout (seq-step = B*H*D)
    agpr=_DKDV_AGPR,  # force N MFMA accumulators into AGPRs (0 disables); layout-agnostic
    # g2d: GEMM2 transpose-read prefetch depth (ring across dt). Depth-1 wins even once
    # deeper rings are register-free, because the read-ahead burst displaces MFMA issue
    # more than it saves in fences -- cutting fences is not this body's currency,
    # MFMA-run density is.
    g2d=1,
    mfma_tie=0,
    mfma_tie_cons=0,  # index into _MFMA_TIE_CONS
    dv_pin=None,
    # dma_grp: how many GQA heads stage their Q/dO tiles in one shot, see _q_body.
    dma_grp=1,
    # pf_ring: double the Q/dO slot ring (2*dma_grp deep) and stage one head-group ahead,
    # so the whole rendezvous collapses to ONE barrier parked inside a GEMM2 run instead
    # of a barrier pair at the head boundary. See _head_step_lds/_q_body.
    pf_ring=False,
    # g1_ks_outer: emit GEMM1's D-contraction outermost so its accumulator chains
    # interleave instead of running one dependent MFMA after another. See _gemm_qk.
    # On for D128 and for the fused body; forcing it off there is 881.6 / 877.6 (-1.1%).
    g1_ks_outer=None,  # None = on for D128
    varlen=False,  # ragged / block-causal: per-segment [tok_base,tok_end) from cu_seqlens
    square=True,  # caller guarantees Sq==Skv (causal_offset==0); gates the FQ_PAIR windowed
    # optimization, which is only correct for square shapes (see FQ_PAIR).
    kv_halves=1,
    wsq_pad=0,  # padding bytes between dQ partial band groups (see _WSQ_BAND_PAD)
    wsq_ilv=1,  # adjacent bands sharing one partial row (see _WSQ_BAND_ILV)
    wsq_ring=0,  # >0: band groups reuse this many workspace slots (see _wsq_ring_for)
    wsq_pair=0,  # >0: total band groups, folded in pairs g / ng-g (see _wsq_pair_ok)
    # wsq_a16: atomics into a band-less bf16 image instead of split-K partials; the caller
    # owes the zeroing and the un-permute (see _dq_a16_for, FILL_IMG).
    wsq_a16=False,
    # band_span: >0 = this launch owns ONE GROUP of that many kv bands (see _band_span_for).
    # K/V/DK/DV still span the whole kv axis; the group's first kv row arrives as a device
    # scalar in the CuSeqKv slot, and seq_len_k is the group's own extent, so the grid, the
    # band decode and the workspace all size themselves to the group.
    band_span=0,
    k_reg=True,  # feed GEMM1a's B from the K register packs, not the LDS tile (see K_REG)
    # g3_kreg: hold GEMM3's whole K^T fragment set live for the band instead of reading it
    # back per head-step. K^T is head-invariant, so this is pure read removal. See G3_KREG.
    g3_kreg=False,
    g3_dbat=None,
    # g1_pf: GEMM2 d-tiles of cover to give the next q-half's GEMM1 A reads (0 = off).
    # See G1_PF.
    g1_pf=0,
    g3d=None,  # GEMM3 kstep prefetch ring depth (None = 6, capped by G3_KSTEPS). See G3D.
    # iglp: LLVM IGroupLP strategy handed the head-step region (None = 2). See EXP_IGLP.
    iglp=None,
    # q_pref: stage the Q/dO tiles through VGPRs and issue head h+1's fetch at the top of
    # head-step h, so a whole head-step covers it. See Q_PREF.
    q_pref=False,
    # g3_defer: run GEMM3 one head-step late off a second dS slot. See G3_DEFER.
    g3_defer=True,
    g3_st_at=None,
    g3_st_n=None,
    # g3_st_hs: hand a head-step's dQ partial stores to the next head-step. See G3_ST_HS.
    g3_st_hs=False,
    # g3_st_g2: issue the handed-on stores one per GEMM2 d-tile. See G3_ST_G2.
    g3_st_g2=False,
    # g3_st_w: dQ rows per hand-off, 0 = a whole emission at a time. See G3_ST_W.
    g3_st_w=0,
    g3_sb=None,
    # g2_half: flush GEMM2 per q-half instead of once per q-loop trip (None = fused only).
    # It shortens the pack live ranges, which is what lets BLOCK_Q grow past 64. See G2_HALF.
    g2_half=None,
    # g2_fill: hand the dS pack and its LDS publish to GEMM2 so they land under its MFMA
    # run instead of in the bare window ahead of it. See G2_FILL.
    g2_fill=False,
    # g2_weave: interleave the dS blocks g2_fill parks with GEMM2's first d-tile instead of
    # emitting them as one block ahead of its MFMA run. See G2_WEAVE.
    g2_weave=False,
    # g2_hs: GEMM2 d-tiles handed across the dS fence, to cover GEMM3's read burst with
    # MFMAs that do not read it (0 = off). See G2_HS.
    g2_hs=0,
    # g2_kvfuse: emit the kv halves' GEMM2 d-tile loops as one, sharing the transpose
    # reads they both contract. See G2_KVFUSE.
    g2_kvfuse=False,
    # g1_kvfuse: the kv halves also share GEMM1a's A fragments, on top of the fused GEMM2
    # they need to be emitted as one chain per q-half. See G1_KVFUSE.
    g1_kvfuse=False,
    # qsp_lo/n_qsp: dispatch only the q_split sub-range [qsp_lo, qsp_lo+n_qsp) instead of
    # all q_split subsets. A split owns the q blocks with (q/BLOCK_Q) % q_split == split
    # in EVERY band, so a sub-range launch completes those q rows' dQ partials outright
    # and its reduce can start while the remaining splits still run. Grid, slot indices
    # and per-work-group work are otherwise untouched, so dQ/dK/dV stay bitwise identical.
    qsp_lo=0,
    n_qsp=None,  # None = all q_split subsets (single whole-band dispatch)
    bat_lo=0,
    # flat_wg: work-group size, and on this part it is really a REGISTER-FILE choice.
    # 512 (8 waves) puts two waves on every SIMD, capping each at 256 architected
    # registers; 256 (4 waves, one per SIMD) opens the whole 512-register file to a
    # single wave via AGPRs. The wide fused band needs the second form: its wider
    # accumulator set only fits spill-free there, and one wave per SIMD also doubles
    # ROWS_PER_WAVE_KV so each transpose-read feeds more MFMAs. The two forms trade
    # per-cycle efficiency against clock roughly evenly on their own; what makes the
    # four-wave form the right pick is the registers per SIMD it leaves free, which is
    # what lets the dQ reduce co-reside (see `_dq_partial_ws` / `_fused_pipelined`).
    flat_wg=256,
):
    """Build the dK/dV KV-outer backward launcher (clean mirror of the forward).

    One work-group owns BLOCK_KV rows of one kv-head and loops the GQA group's
    q-heads and causal q-blocks, accumulating dK/dV in registers. q_split splits
    the q-loop deterministically: cyclic subsets, reduced afterwards.
    """
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "bwd dkdv kernel targets gfx950"
    assert dtype_str == "bf16", "bwd dkdv kernel targets bf16"
    assert causal, "bwd dkdv kernel is causal-only for the GPT-OSS campaign"

    # Q arrives prescaled by sm*log2e (see _prescale_q) and -log2e*lse is folded into GEMM1a's
    # MFMA C-init, so the accumulator already IS the base-2 softmax exponent. Not combinable with Schraudolph:
    # its lse*2^23+bias addend loses the low mantissa bits through the f32 MFMA accumulator.
    # buffer_load_dwordx4 ... lds (16B DMA-to-LDS) needs gfx950+ (gfx94x has only
    # the 4B dword variant). DMA bypasses the VGPR staging of the Q/dO tile loads,
    # relieving register pressure on this VGPR-locked (236 VGPR, occ ~2) kernel.
    ENABLE_DMA = not gpu_arch.startswith("gfx942")

    if num_kv_heads is None:
        num_kv_heads = num_heads
    assert num_heads % num_kv_heads == 0

    BLOCK_Q = _BWD_BLOCK_Q if block_q is None else int(block_q)
    WARP_SIZE = 64
    NUM_XCD = _NUM_XCD
    BLOCK_KV = block_kv
    Q_SPLIT = q_split
    assert q_split >= 1
    N_QSP = Q_SPLIT if n_qsp is None else n_qsp
    QSP_LO = qsp_lo
    BAT_LO = int(bat_lo)
    assert 1 <= N_QSP <= Q_SPLIT and 0 <= QSP_LO <= Q_SPLIT - N_QSP
    assert BAT_LO == 0 or (batch_size is not None and 0 < BAT_LO < batch_size)
    flat_work_group_size = flat_wg
    NUM_WAVES = flat_work_group_size // WARP_SIZE
    BLOCK_SIZE = flat_work_group_size
    KV_HALVES = max(1, int(kv_halves))
    assert KV_HALVES == 1 or BLOCK_KV % (KV_HALVES * NUM_WAVES * 16) == 0
    BKV_H = BLOCK_KV // KV_HALVES
    ROWS_PER_WAVE_KV = BKV_H // NUM_WAVES

    # ---- 16x16x32 bf16 MFMA tiling (M=N=16, K=32): four independent 16x16 accumulator
    # chains at the same accumulator VGPR total (dkdv is MFMA dep-wait bound). Lane layout:
    # lane%16 = M/N index, lane//16 = K-subgroup (4 x 8 = K32) and, on the C output, the
    # M-block ((lane//16)*4 + t, t in 0..3 -> 4 f32/lane).
    # 32x32x16 buys nothing here: LDS traffic per carrier is the same either way, so the
    # wider MFMA only halves instruction count where issue is nowhere near a limit, and
    # GEMM2 cannot even take it -- P/dS sit in the GEMM1 C-layout, which is not
    # lane-uniform the way 32x32x16 needs without a cross-lane shuffle or a second LDS trip. ----
    M_TILE = 16
    N_TILE = 16
    D_TILE = 16
    K_STEP_QK = 32  # K=32 per GEMM1 MFMA (contract over D)
    K_STEPS_QK = head_dim // K_STEP_QK  # d64 -> 2
    NT = ROWS_PER_WAVE_KV // N_TILE  # kv 16-tiles per wave: 32/16 = 2
    MT = BLOCK_Q // M_TILE  # q 16-tiles: 64/16 = 4
    # The rotation granule must stay INSIDE the tile: too wide runs a wave's dS rows into the
    # next wave's, and only dQ goes wrong.
    G3S_SWZ = min(BLOCK_Q, 64) // 8 - 1
    DT = head_dim // D_TILE  # D 16-tiles: 64/16 = 4
    PV_K_STEP = 32  # K=32 per GEMM2 MFMA (contract over q)
    PV_K_STEPS = BLOCK_Q // PV_K_STEP  # 64/32 = 2
    assert PV_K_STEPS >= 1, "BLOCK_Q must cover one GEMM2 K-step (>= 2 * N_TILE q rows)"

    # ---- Fifth GEMM (dQ). dQ^T[m=D][n=q] = K^T @ dS^T contracts over the block's kv
    # rows, so both operands need the kv axis as the MFMA k axis: the prescaled K tile
    # ([kv][D]) and a dS staging tile ([kv][BLOCK_Q]) both live in LDS in the Q/dO tile
    # layout and are read transposed (ds_read_tr16). The two reads share one row->k
    # mapping, so the kv permutation the transpose imposes cancels out. Each wave owns a
    # G3_DT x G3_QT patch of the DT x MT output tiles and contracts the WHOLE band, so no
    # cross-wave reduction is needed (only the RAW barrier on the dS tile). ----
    WSQ_PAD = int(wsq_pad)
    WSQ_ILV = int(wsq_ilv)
    WSQ_RING = int(wsq_ring)
    WSQ_PAIR = int(wsq_pair)
    assert not WSQ_PAIR or (not WSQ_RING and window_left < 0 and WSQ_PAIR % 2 == 0)
    WSQ_A16 = bool(wsq_a16)
    A16_NATIVE = WSQ_A16 and head_dim == 64
    # A band group only shifts where this launch's kv rows sit; every other assumption of the
    # body has to still hold, so it rides the plain full-causal path only -- square SBHD, or
    # ragged (whose bands are per segment).
    BAND_SPAN = int(band_span)
    assert not BAND_SPAN or (window_left < 0 and (varlen or (sbhd and square)))
    # Where the group's kv rows are addressed FROM is what the two carriers differ in. A dense
    # launch is handed the group's own kv extent, so its rows are group-local and every causal
    # term is lifted back onto the axis. A ragged launch reads its extent from cu_seqlens and
    # addresses kv by the row's absolute position in the segment either way, so there the group
    # shifts the band INDEX alone and the rest of the body is already exact.
    BAND_LIFT = BAND_SPAN and not varlen
    # K has to be in LDS for GEMM3; V only ever feeds GEMM1b, so staging it too is purely
    # a register trade. It wins by a wide margin: leaving the V packs in registers costs
    # 16 VGPR for the whole kernel and measured 225 spill dwords (vs 36) and -6%.
    G3_KSTEPS = BLOCK_KV // PV_K_STEP  # kv 32-steps per band
    G3D = min(6 if g3d is None else int(g3d), G3_KSTEPS)
    MFMA_TIE = int(mfma_tie or 0)
    MFMA_TIE_CONS = _MFMA_TIE_CONS[int(mfma_tie_cons)]
    DV_PIN = (NT >= 3) if dv_pin is None else bool(dv_pin)
    G3_WAVES = min(NUM_WAVES, max(1, DT * MT // min(4, DT * MT)))  # waves carrying GEMM3
    G3_TILES = max(1, DT * MT // G3_WAVES)  # output tiles per carrier wave
    # Re-pricing GEMM3's patch shape once K^T is band-resident (G3_KRT) is bound by the
    # co-residency budget, not by LDS read count: growing G3_DT multiplies every wave's
    # resident set, not just its read count, so shrinking the patch only pays off if it
    # frees enough registers for the co-resident dQ-reduce wave (`_dq_partial_ws`) to fit.
    G3_QT = min(MT, 2 if G3_TILES >= 2 else 1)  # q 16-tiles per wave
    G3_DT = G3_TILES // G3_QT  # D 16-tiles per wave
    G3_DBAT = G3_DT if g3_dbat is None else int(g3_dbat)
    G3_QGRP = MT // G3_QT  # q-tile groups; wave -> (D group, q group)
    # G3_SPLIT: run GEMM3 as one pass per q-half instead of once at the head-step's end,
    # to fill this body's one bare-MFMA VALU window. Disabled: LLVM hoists the early
    # pass's MFMAs to the top of its emission region instead of leaving them where aimed,
    # so the bare run grows instead of shrinking.
    G3_SPLIT = False
    G3_SPL_STRIDE = G3_QGRP if G3_SPLIT else 1  # q-tile stride within a wave's patch
    G3_SPL_AT = 1  # q-half whose GEMM1 the early pass is emitted after
    G3D_E = 3  # kstep prefetch depth of the early split pass
    # window_left>=0 (SWA) rides the fused path too: the G3 q-loop takes the windowed
    # upper bound (_qhi) and the reduce clamps the band range with a lower edge (g_lo).
    # Ragged varlen rides it as well: every base, descriptor and loop bound below is
    # already shadowed to the segment, so only the dQ workspace has to move from a
    # per-batch slab to rows packed by q token (see _wsq_band).
    assert head_dim in (64, 128)
    assert DT * MT == G3_WAVES * G3_DT * G3_QT, "GEMM3 tiles must partition over carriers"
    # A wave's D-tiles must pair up (and start even) for the permuted partial layout
    # the store in _gemm3_tiles and the reduce in build_flash_attn_bwd_dqred_module
    # both assume; G3_DT even makes _g3d0 = (wave/G3_QGRP)*G3_DT even too.
    assert G3_DT % 2 == 0, "permuted dQ partial layout needs an even G3_DT"
    assert G3_DBAT % 2 == 0 and G3_DT % G3_DBAT == 0, "a D-tile group holds whole pairs"
    assert BLOCK_KV % PV_K_STEP == 0
    assert batch_size is not None, "fused dQ needs compile-time B for the workspace stride"
    # D128's occ-1 recipe (dma_grp=2 + pf_ring) does not port here even though the
    # fused body is now one wave per SIMD too: the dS ring has no fence of its own,
    # it rides the PER-HEAD Q/dO staging barrier pair, and both alternatives either
    # trip this assert (dma_grp=2, which pays that pair once per two heads instead)
    # or fail the bitwise-determinism gate (pf_ring). See QDO_TAIL for why giving the
    # ring its own fence loses on this body's fence-trading economics.
    assert dma_grp == 1 or (head_dim == 128 and not g3_defer), (
        "fused dQ rides the per-head Q/dO staging barriers as the dS WAR fence"
    )

    # EXP_IGLP: at one wave/SIMD there's no sibling wave to hide exp2 latency under, so
    # hand the head-step region to an IGroupLP exp-interleave strategy instead of
    # hand-placed barriers. Gated to NUM_WAVES == 4 (see _dq_partial_ws for the call count).
    EXP_IGLP = NUM_WAVES == 4
    # LLVM IGLPStrategyID: 2 = MFMAExpInterleave, 3 = MFMAExpSimpleInterleave -- two pipelines
    # out of one region, so the id is a scheduling choice, not a tuning constant. Id 1
    # (MFMASmallGemmSingleWave) asserts in the pass on this body and is not selectable.
    IGLP_EXP_INTERLEAVE = 2 if iglp is None else int(iglp)
    # G2_HALF: run GEMM2 once per q-half instead of once per head-step. Fused-only -- the
    # split bodies keep the single call so their ISA stays byte-identical; see the
    # emission point in _head_step_lds for what it buys.
    G2_HALF = True if g2_half is None else bool(g2_half)
    # G2_FILL: the dS pack and its LDS publish are the tail of a bare VALU window, and the
    # writes then stand alone before the head-step's drain. Emitted between the first d-tile's
    # dV and dK groups they gain that run as cover, still ahead of the dK MFMAs that read them.
    G2_FILL = bool(g2_fill) and G2_HALF and not G3_SPLIT
    # G2_WEAVE: as one block the parked dS scale-and-pack chain reaches the ISA with no MFMA in
    # flight, and it cannot be covered from outside (every value descends from this half's
    # GEMM1). It does split per kv tile: tile nt's block feeds only tile nt's dK MFMA.
    G2_WEAVE = bool(g2_weave) and G2_FILL
    # G2_HS: GEMM2's last d-tiles close the head-step as a bare MFMA run -- their operands
    # are long since read, so the run issues in a quarter of the time it occupies the matrix
    # pipe. Handed across the dS fence they instead cover GEMM3's transpose-read burst.
    G2_HS = int(g2_hs or 0) if (G2_HALF and not g3_defer and KV_HALVES == 1 and G3_WAVES == NUM_WAVES) else 0
    assert G2_HS < DT, "a handed-on GEMM2 tail must leave the d-tile ring a step to run"
    # G1_PF: GEMM2 and GEMM3 read a step ahead of their MFMAs; GEMM1's A fragments have no ring,
    # so their batch opens each q-half with the whole LDS latency and no matrix work in flight.
    # Issued from the previous half's GEMM2 that latency lands under the run, at equal dwords.
    G1_PF = (0 if g1_pf is None else int(g1_pf)) if G2_HALF else 0
    G1_PF_AT = DT - G1_PF  # GEMM2 d-tile the reads are issued from
    # G2_KVFUSE: the kv halves contract the SAME Q/dO fragments against different packs, so
    # one fused d-tile loop reads each fragment once and doubles the MFMA run between two
    # reads (see K_REG). The price is half one's packs living across half two.
    G2_KVFUSE = bool(g2_kvfuse) and KV_HALVES > 1 and G2_HALF and not G3_SPLIT and not G2_FILL and G2_HS == 0
    assert not (G2_KVFUSE and (DV_PIN or G1_PF)), "a fused-half GEMM2 has one pack set per half"
    # G1_KVFUSE: GEMM1's A fragments are q-half state, not kv-half state, so the second
    # half re-reads what the first already holds. Sharing GEMM1a's set deletes those reads
    # and the file absorbs it; GEMM1b's would have to cross a whole GEMM1a and does not fit.
    G1_KVFUSE = (int(g1_kvfuse) & 1) != 0 and G2_KVFUSE
    G1_IPRE = (int(g1_kvfuse) & 2) != 0 and G2_KVFUSE
    # FQ_PAIR: the fused body's four staggered waves attend q ranges one half-tile apart,
    # so a paired trip carries two of them in one tile (see _dma_bases's poff).
    FQ_PAIR = (
        window_left >= 0
        and square
        and head_dim == 64
        and NUM_WAVES == 4
        and Q_SPLIT == 1
        and ENABLE_DMA
        and not bool(pf_ring)
        and PV_K_STEPS == 2
        and BLOCK_Q // 2 == PV_K_STEP
        and ROWS_PER_WAVE_KV == BLOCK_Q // 2
        and BLOCK_KV == NUM_WAVES * (BLOCK_Q // 2)
        and window_left % BLOCK_Q == 0
        and window_left // (BLOCK_Q // 2) >= NUM_WAVES - 2
        and G3_QT * 2 == MT
    )
    FQ_HALF = BLOCK_Q // 2
    FQ_PAIR_POFF = ((window_left // FQ_HALF) + 1) * FQ_HALF if FQ_PAIR else 0
    FQ_PAIR_NX = (NUM_WAVES - 1) if FQ_PAIR else 0  # paired trips (one per stagger step)
    FQ_PAIR_NF = (((window_left // FQ_HALF) - NUM_WAVES + 2) // 2) if FQ_PAIR else 0
    # Q_BOUND: the windowed q-loop grid is BLOCK_KV-aligned, not BLOCK_Q-aligned, so when
    # BLOCK_Q doesn't divide BLOCK_KV (or FQ_PAIR fixes the trip count at NB) the band
    # nearest the sequence end walks past real rows and needs an explicit mask term.
    Q_BOUND = window_left >= 0 and (BLOCK_KV % BLOCK_Q != 0 or FQ_PAIR)
    # WIN_DIST: mask off one live band-relative distance instead of a live compare pair per element.
    WIN_DIST = window_left >= 0
    # WIN_KV_BELOW: a rectangle's low kv rows fall out of every q row's window, so give their K/V
    # a ZERO num_records to skip DRAM, and renumber kv_tile_idx among the live tiles so the
    # dispatch order stays dense over what is left. Both halves are priced by ONE rectangle:
    # the tile count they centre the renumbering on is the grid's, which on a ragged batch is
    # the PADDED count of the longest segment rather than this segment's own -- so a short
    # segment's live bands get renumbered towards the far end of its dispatch run, and the
    # machine walks that segment's empty tiles first. The ragged branch keeps the dense
    # ascending walk, where a band's neighbours are the ones re-reading its q rows.
    WIN_KV_BELOW = window_left >= 0 and not square and not varlen
    # WIN_XCD: give each XCD a contiguous dispatch run so its re-read bands stay in one L2 slice.
    WIN_XCD = window_left >= 0 and N_QSP == 1
    # s_waitcnt SIMM16 selecting lgkmcnt(0) alone: vmcnt/expcnt stay at their maxima, so the
    # wait retires the LDS traffic without also retiring in-flight global stores.
    WAIT_LGKM = 0xC07F

    assert BKV_H % NUM_WAVES == 0
    assert ROWS_PER_WAVE_KV % N_TILE == 0
    assert BLOCK_Q % M_TILE == 0
    assert head_dim % 32 == 0 and head_dim >= 64

    if sm_scale is None:
        sm_scale = 1.0 / host_math.sqrt(head_dim)

    NUM_HEADS_Q = num_heads
    NUM_HEADS_KV = num_kv_heads
    GQA_GROUP_SIZE = NUM_HEADS_Q // NUM_HEADS_KV
    HEAD_DIM = head_dim
    STRIDE_TOKEN_Q = NUM_HEADS_Q * HEAD_DIM
    STRIDE_TOKEN_KV = NUM_HEADS_KV * HEAD_DIM
    # SBHD [S,B,H,D]: per-token seq step is B*H*D (batch interleaved in the seq axis)
    # while the per-batch base is only H*D. THD/BSHD keep RD==STRIDE (dense). The
    # dk/dv workspace is reorganized to [q_split, Skv, B, Hkv, D] so the host's
    # slot reduction (sum over the leading q_split axis) yields SBHD contiguously.
    if sbhd:
        assert batch_size is not None, "SBHD dkdv needs compile-time batch_size"
    RD_STRIDE_Q = (batch_size * STRIDE_TOKEN_Q) if sbhd else STRIDE_TOKEN_Q
    RD_STRIDE_KV = (batch_size * STRIDE_TOKEN_KV) if sbhd else STRIDE_TOKEN_KV

    Q_STRIDE = HEAD_DIM
    LDS_TILE = BLOCK_Q * Q_STRIDE
    LDS_DO_BASE = LDS_TILE
    LDS_TOTAL = 2 * LDS_TILE
    # DMA_GRP heads share one Q/dO staging round-trip (see _q_body). One LDS slot per
    # head of the group; occ is register-bound at 1 for D128, so the extra LDS is free.
    DMA_GRP = max(1, int(dma_grp))
    assert GQA_GROUP_SIZE % DMA_GRP == 0, "dma_grp must divide the GQA group"
    # PF_RING doubles the ring so a group's tiles are staged one group-step before they
    # are read. The slots a refill overwrites were then last read a whole group earlier,
    # so ONE barrier both publishes the pending group and fences those slots -- the WAR
    # barrier of the pair disappears. That single barrier is parked on the last GEMM2
    # step of the group's last head rather than at the head boundary, which is what
    # actually pays: it leaves every head boundary fence-free, so head h+1's GEMM1 and
    # exp2 chain schedule into head h's GEMM2 shadow.
    PF_RING = bool(pf_ring) and ENABLE_DMA
    # Q_PREF: fetch the Q/dO tile into VGPRs and ds_write it, instead of buffer_load ... lds.
    # The DMA route cannot be given a shadow at all: a pending buffer_load ... lds forces
    # vmcnt(0) before every later ds_read of the same LDS allocation, so wherever the issue
    # point is moved the drain reappears at the next LDS read (see G3_SHADOW, q_dbuf,
    # dma_grp=2 -- all measured losses). Through VGPRs the fetch is an ordinary VMEM load
    # with no LDS dependence, so head h+1's tile is issued at the top of head-step h and
    # only waited on at its ds_write one head-step later. Runs at LDS_SLOTS == 1: a 2-slot
    # ring would retire the staging pair's WAR barrier too, but the register cost of a
    # second live slot outweighs that barrier's price on this body.
    Q_PREF = bool(q_pref) and ENABLE_DMA and not PF_RING and DMA_GRP == 1
    assert Q_PREF, "K2 v0 is built and read with the query staged through registers: build with q_pref=True"
    # gfx950 has one in-order vmcnt, so D128 issues this fetch at point 0 to keep the dQ partial
    # stores in flight. D64 issues it at the head-step top instead: the tile is waited on a whole
    # head-step later, three times the cover, and the extra live loads do not move the count.
    QPF_AT = 0 if HEAD_DIM == 128 else 1
    # PF_QB: the LAST head-step of a q-block has no next head to fetch for, so it issues
    # head 0's fetch of the NEXT q-block instead -- Q/dO and the group's (-delta, lse) --
    # riding the q-loop's iter_args. The fused body runs ONE work-group per CU, so nothing
    # else is resident to cover a q-block prologue; the last head-step is also where
    # register pressure is lowest, so the extra live values land in the cheapest spot.
    # A paired trip has no single next q block to prefetch, so FQ_PAIR opts out.
    PF_QB = Q_PREF and not FQ_PAIR
    # MASK_SKIP: let a wave sit out a diagonal q-block whose kv rows it cannot see. Its
    # P and dS are zero there, so this only removes work -- the output is bitwise equal.
    MASK_SKIP = window_left < 0
    # MASK_ALIGN: resolve the diagonal q-block's wave classes per wave instead of masking every
    # live wave's whole tile set. Every MFMA it drops had an exactly-zero B operand, so dK/dV/dQ
    # stay bitwise equal. Square-only: _kv_first_q's clamp, BAND_LIFT and FQ_PAIR re-base q.
    MASK_ALIGN = (
        MASK_SKIP
        and (square and not varlen and not BAND_SPAN and not FQ_PAIR)
        and ROWS_PER_WAVE_KV == BLOCK_Q
    )
    # K2 v0: the query blocks are walked ASCENDING (the seed walks its unmasked blocks descending);
    # every block carries the bit mask, and the order of the dv/dk reduction is ascending by position.
    QDESC = False
    QDESC_R = 2 if (WSQ_A16 and HEAD_DIM == 128) else max(1, GQA_GROUP_SIZE // 2)
    # GEMM1 emits ks-outer: the four kv tiles of one k-step first, so consecutive MFMAs
    # write different accumulators and the next one issues without waiting on the last
    # one's result. At D128 (one wave per SIMD) there is no sibling wave to cover that
    # latency at all; at D64 it still pays, together with PF_QB.
    G1_KS_OUTER = (HEAD_DIM == 128) if g1_ks_outer is None else bool(g1_ks_outer)
    # QSP_ABS: phase the q-split onto ABSOLUTE q blocks (split s owns (q/BLOCK_Q) % Q_SPLIT == s)
    QSP_ABS = _qsp_absolute(HEAD_DIM, BLOCK_KV, Q_SPLIT, BLOCK_Q)
    # QDO_TAIL: publish head h+1's Q/dO tile at the END of head-step h instead of at its
    # own start, so the drain + barrier that already fences dS publishes BOTH and the
    # head boundary's own pair disappears (2 rendezvous per head-step become 1). Needs a
    # second slot on each of the Q/dO and dS rings, since the writer is now a head ahead
    # of the reader. Disabled: even with the extra slot funded back out of GEMM3's
    # resident K^T set, a barrier is still cheaper here than any structure that removes
    # one -- the same conclusion G3_DEFER reaches independently below.
    QDO_RING = False
    QDO_TAIL = QDO_RING  # the merged publish the second slots exist for
    QDO_PP = False
    LDS_SLOTS = (2 * DMA_GRP) if PF_RING else DMA_GRP
    assert GQA_GROUP_SIZE % LDS_SLOTS == 0
    # Whole-window residency (the shape dq uses) does NOT port here: keeping a head's
    # Q/dO extent resident needs LDS this body doesn't have room for without dropping a
    # work-group per CU, so the occupancy loss outweighs the fence/code-size savings.
    DMA_SHARED_PTR = HEAD_DIM == 128

    VEC_WIDTH = 16
    THREADS_PER_ROW_LOAD = HEAD_DIM // VEC_WIDTH
    ROWS_PER_BATCH_LOAD = BLOCK_SIZE // THREADS_PER_ROW_LOAD
    if ENABLE_DMA:
        # DMA path tiles the Q/dO copy by NUM_DMA_Q batches (BLOCK_Q independent of
        # ROWS_PER_BATCH_LOAD); the VGPR-staged _coop_load fallback is unused.
        NUM_BATCHES_Q = 1
        Q_NEEDS_GUARD = False
    else:
        assert ROWS_PER_BATCH_LOAD >= BLOCK_Q and ROWS_PER_BATCH_LOAD % BLOCK_Q == 0
        NUM_BATCHES_Q = 1
        Q_NEEDS_GUARD = ROWS_PER_BATCH_LOAD > BLOCK_Q

    # LDS staging region for (-delta, lse) of the whole GQA group's q-block. One
    # cooperative vec fetch per array (LD_ARR/BLOCK_SIZE loads) replaces MT per-head
    # buffer_loads carried in registers, and each use point re-reads straight from
    # LDS -- removing the +MT*2 v4f32 register carry that pinned dkdv at spill.
    # Layout-agnostic (delta/lse are [B,Hq,S] batch-major in both THD and SBHD).
    LD_HEAD_ELEMS = BLOCK_Q
    LD_ARR_ELEMS = GQA_GROUP_SIZE * LD_HEAD_ELEMS
    LD_ELEMS = 2 * LD_ARR_ELEMS
    LD_THREADS_PER_HEAD = min(BLOCK_SIZE // GQA_GROUP_SIZE, LD_HEAD_ELEMS)
    LD_VEC = LD_HEAD_ELEMS // LD_THREADS_PER_HEAD
    LD_ACTIVE = GQA_GROUP_SIZE * LD_THREADS_PER_HEAD
    assert BLOCK_SIZE % GQA_GROUP_SIZE == 0 and LD_HEAD_ELEMS % LD_THREADS_PER_HEAD == 0
    # buffer_load takes power-of-two vectors up to dwordx4, so a per-thread run that is not
    # one (block_q=96 leaves 6 floats) is issued as its greedy power-of-two pieces.
    LD_CHUNKS = []
    _ld_rem = LD_VEC
    while _ld_rem:
        _ld_c = min(4, 1 << (_ld_rem.bit_length() - 1))
        LD_CHUNKS.append((LD_VEC - _ld_rem, _ld_c))
        _ld_rem -= _ld_c

    # The Q/dO slot ring, the K, V and dS tiles all share one element-indexed
    # view so every reader (_a_idx / _read_tr / _kv_lds_idx / _g3s_idx) addresses them the
    # same way.
    LDS_VIEW_ELEMS = LDS_TOTAL * LDS_SLOTS
    V_LDS = False
    # K_REG: GEMM3 transpose-reads the staged K tile, but GEMM1a's B operand can come
    # from the register packs that filled it instead of being re-read from LDS once per
    # q-half (the LDS copy stays -- this is a read-side choice, not a staging one). This
    # is the one asymmetry in this body's LDS accounting: deleting reads elsewhere is
    # free, but adding these back costs, because they would land inside GEMM1's MFMA run
    # as fresh SrcB dependencies and break its issue density. What this body pays for is
    # MFMA-run density, not LDS latency or read count.
    K_REG = bool(k_reg)
    G3_KREG = bool(g3_kreg)
    # D-tiles of the band-resident K^T set; the rest are re-read every head-step.
    G3_KRT = G3_DT if G3_KREG else 0
    G3K_BASE = LDS_VIEW_ELEMS  # prescaled K [BLOCK_KV][HEAD_DIM]
    G3V_BASE = G3K_BASE + BLOCK_KV * HEAD_DIM  # V [BLOCK_KV][HEAD_DIM]
    G3S_BASE = G3V_BASE + (BLOCK_KV * HEAD_DIM if V_LDS else 0)
    G3S_SLOT_ELEMS = BKV_H * BLOCK_Q
    G3S_GRP_ELEMS = KV_HALVES * G3S_SLOT_ELEMS
    # g3_defer: let GEMM3 lag one head-step behind the head that produced dS and read the
    # OTHER slot, so its RAW edge is covered by the head boundary's own staging barrier
    # pair (drain + publish) and its WAR edge by the pair one step later. Both dS fences
    # per head-step then disappear, for the price of a second dS slot. That trade paid
    # while the body ran eight waves per work-group and loses at four: the extra slot's
    # registers and LDS have no sibling MFMA run left to hide the retired fences under.
    G3_DEFER = bool(g3_defer)
    # G3_QCARRY: carry the deferral across the q-loop trip too, so the last head's dQ rides the
    # next trip's first head-step instead of a naked [drain, barrier, GEMM3] tail. Atomic image
    # only -- the split-K store side needs its own OOB argument for the unwritten priming slot.
    G3_QCARRY = G3_DEFER and WSQ_A16
    G3_AT = 0
    # The dQ partial stores are spread over the head-step's phase boundaries from G3_ST_AT
    # on, G3_ST_N at a time, instead of issuing as one burst out of GEMM3's epilogue.
    G3_ST_AT = -1 if g3_st_at is None else int(g3_st_at)
    G3_ST_N = G3_DT // 2 * G3_QT if g3_st_n is None else int(g3_st_n)
    assert G3_ST_AT < 0 or G3_WAVES == NUM_WAVES
    # G3_ST_HS: the spreading above only reaches a DEFERRED GEMM3. An undeferred one ends at the
    # head-step's tail with no matrix work to cover its atomic burst, so the stores go to the NEXT
    # head-step: only the packed 16 B lives across, and the requests themselves are unchanged.
    G3_ST_HS = bool(g3_st_hs) and not G3_DEFER
    # G3_ST_G2: GEMM2 beats the phase boundaries as a spreading site -- DT d-tiles per q-half is
    # exactly one position per store, each between two MFMA groups. Reaching it from a DEFERRED
    # GEMM3 instead costs spill: the payload would live across a whole GEMM1 and softmax.
    G3_ST_G2 = G3_ST_HS and bool(g3_st_g2)
    assert not G3_ST_HS or G3_ST_G2 or G3_ST_AT >= 0, "the handed-on stores need a site"
    # G3_ST_W: a whole emission is four dQ rows, so one hand-off per emission still issues four
    # atomics back to back. Pairs match the hand-off count to ONE q-half's d-tile sites; finer
    # reaches the second half and puts a vm op in every d-tile, costing more of GEMM1's cover.
    G3_ST_W = int(g3_st_w) if G3_ST_G2 else 0
    assert G3_ST_W in (0, 1, 2), "a hand-off carries one row, a pair, or the whole emission"
    G3_SB = 0 if g3_sb is None else int(g3_sb)
    G3S_SLOTS = 2 if (G3_DEFER or QDO_RING or DMA_GRP > 1) else 1
    # G3_SHADOW: emit the deferred GEMM3 INSIDE the rendezvous, between the Q/dO DMA issue
    # and its drain, since GEMM3 is the only work that reads neither the slot being filled
    # nor GEMM1's output. Disabled: a pending buffer_load ... lds forces vmcnt(0) before
    # every later ds_read of the same LDS allocation, and LLVM plants that wait at GEMM3's
    # first transpose-read, so the shadow never materialises -- the same blocker as
    # G3_SHADOW's DMA path applies even through the VGPR-staged Q_PREF route, because
    # publishing dS at the WAR barrier instead of at the drain needs its own retire there.
    G3_SHADOW = False
    # HS_WAR_BAR: whether the head-step still needs its own leading WAR barrier before
    # overwriting the Q/dO slot. With the undeferred GEMM3 the PREVIOUS head-step already
    # ends in [lgkmcnt(0) drain, barrier] to publish dS, and that drain retires every
    # wave's GEMM2 reads of the slot, so the WAR edge is discharged before this head-step
    # begins. Keeping the barrier anyway is then pure rendezvous cost plus a scheduling
    # wall between GEMM3's MFMAs and the ds_write pair that refills the slot.
    HS_WAR_BAR = G3_DEFER and not QDO_TAIL and not QDO_PP
    LDS_VIEW_ELEMS = max(
        G3S_BASE + G3S_SLOTS * G3S_GRP_ELEMS, G3V_BASE + (BLOCK_KV * HEAD_DIM if V_LDS else 0)
    )

    allocator = SmemAllocator(None, arch=gpu_arch, global_sym_name="flash_attn_bwd_smem_dkdv")
    lds_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = lds_off + LDS_VIEW_ELEMS * 2
    ld_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = ld_off + LD_ELEMS * 4

    @flyc.kernel(name="flash_attn_bwd_dkdv_kernel", known_block_size=[BLOCK_SIZE, 1, 1])
    def flash_attn_bwd_dkdv_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        DELTA: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        CuSeqQ: fx.Tensor,  # varlen: cu_seqlens_q [num_seg+1] i32; else unused placeholder slot
        CuSeqKv: fx.Tensor,  # varlen: cu_seqlens_kv [num_seg+1] i32; else unused placeholder slot
        MASK: fx.Tensor,  # K2 v0: the bit mask u32 [b, s, s/32] (the seed's dQ partial workspace is gone)
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
        total_kv: fx.Int32,  # whole kv axis: dk/dv slot stride when this launch owns a slice of it
    ):
        elem_dtype = dtype_to_elem_type(dtype_str)
        elem_type = elem_dtype.ir_type
        q_ptr = _extract_aligned_pointer(Q)
        do_ptr = _extract_aligned_pointer(DO)

        fm_fast = fx.arith.FastMathFlags.fast
        v4f16_type = Vec.make_type(4, elem_dtype)
        v8f16_type = Vec.make_type(8, elem_dtype)
        v4f32_type = Vec.make_type(4, fx.Float32)
        mfma_pack_type = v8f16_type
        MFMA_LANE_K = 8  # 8 bf16/lane; 4 lane-groups (lane//16) -> K=32

        def _mfma(mfma_fn, a, b, c):
            return mfma_fn(v4f32_type, [a, b, c])

        def _fmul(a, b):
            return arith.mulf(_raw(a), _raw(b), fastmath=fm_fast)

        def mfma_acc(a, b, c):
            return _mfma(rocdl.mfma_f32_16x16x32_bf16, a, b, c)

        # A GLOBAL tie is dead: v_cvt_pk_bf16_f32 cannot read AGPR, so a tied S/dP chain lands there.
        _tie_ty = ir.Type.parse("vector<4xf32>")

        def mfma_tied(a, b, c):
            return ArithValue(
                llvm.inline_asm(
                    _tie_ty,
                    [_raw(a), _raw(b), _raw(c)],
                    "v_mfma_f32_16x16x32_bf16 $0, $1, $2, $0",
                    MFMA_TIE_CONS,
                    has_side_effects=False,
                )
            )

        mfma_dv = mfma_tied if (MFMA_TIE & 1) else mfma_acc
        mfma_dk = mfma_tied if (MFMA_TIE & 2) else mfma_acc

        # K2 v0, written new: a weight or a score gradient rounded to ONE bf16 term stood unaveraged in
        # dV's and dK's largest values. Each pack now has a SECOND
        # term, what its rounding left (_k2_pack2), and each product runs once on each term into the same
        # accumulator (_k2_two). _k2_lo maps a first term to its second, by the pack value's identity.
        _k2_lo = {}

        def _k2_two(fn):
            def run(a, b, c):
                c = fn(a, b, c)
                lo = _k2_lo.get(id(b))
                return fn(a, lo[1], c) if const_expr(lo is not None) else c

            return run

        mfma_dv, mfma_dk = _k2_two(mfma_dv), _k2_two(mfma_dk)

        seq_len_q_v = fx.Index(seq_len_q)
        seq_len_k_v = fx.Index(seq_len_k)
        causal_off_i32 = fx.Int32(seq_len_k) - fx.Int32(seq_len_q)
        base_ptr = allocator.get_base()
        lds = SmemPtr(base_ptr, lds_off, elem_type, shape=(LDS_VIEW_ELEMS,)).get()

        block_id = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        wave_id = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        lane16 = lane % 16  # M/N index within a 16-tile
        kg = lane // 16  # 0..3: K-subgroup (inputs) / M-block (C output)

        def ds_read_tr_v4f16(lds_elem_idx, const_elem_off=0):
            # const_elem_off is a compile-time element offset that the backend folds into the
            # ds_read offset field, letting a family of reads share one address register.
            byte_offset = lds_elem_idx * 2 + lds_off
            ptr = buffer_ops.create_llvm_ptr(fx.Int64(byte_offset), address_space=3)
            if const_expr(const_elem_off != 0):
                ptr = buffer_ops.get_element_ptr(ptr, fx.Int64(const_elem_off), elem_type=elem_type)
            return rocdl.ds_read_tr16_b64(v4f16_type, ptr).result

        # block_id decode. The dispatcher round-robins work-groups over the XCDs and each XCD
        # owns a private L2 slice, so XCD-major decode gives each XCD a whole (batch, kv-head)
        # chunk: its L2 streams one kv-head's K/V and the GQA work-groups reading byte-identical
        # rows stay co-resident. Bijective when B*NUM_HEADS_KV % NUM_XCD == 0; WIN_XCD gets the
        # same locality via xcd_remap_pid when it doesn't, else falls back to the plain decode.
        num_kv_tiles = (seq_len_k_v + BLOCK_KV - 1) // BLOCK_KV
        if const_expr(NUM_HEADS_KV % NUM_XCD != 0 and WIN_XCD):
            _lin = fx.Index(xcd_remap_pid(block_id, fx.Index(gpu.grid_dim.x), NUM_XCD))
            split_idx = fx.Index(QSP_LO)
            kv_tile_idx = _lin % num_kv_tiles
            _u = _lin // num_kv_tiles
            kv_head_idx = _u % NUM_HEADS_KV
            batch_idx = _u // NUM_HEADS_KV
        elif const_expr(NUM_HEADS_KV % NUM_XCD == 0):
            _xcd = block_id % fx.Index(NUM_XCD)
            _slot = block_id // fx.Index(NUM_XCD)
            # The q_split axis is deliberately the FASTEST after the XCD term: all Q_SPLIT
            # work-groups of a band then walk interleaved q-blocks of the same band, so a
            # resident window covers every q-block of a whole band group with Q_SPLIT
            # readers each. Both alternative orderings (band slowest or band fastest)
            # measured worse -- whatever the dispatch order is worth here is spent on L2
            # sharing, not on makespan.
            if const_expr(N_QSP > 1):
                split_idx = _slot % fx.Index(N_QSP) + fx.Index(QSP_LO)
                _slot = _slot // fx.Index(N_QSP)
            else:
                split_idx = fx.Index(QSP_LO)
            kv_tile_idx = _slot % num_kv_tiles
            _u = _slot // num_kv_tiles
            _bkv = _u * fx.Index(NUM_XCD) + _xcd
            kv_head_idx = _bkv % NUM_HEADS_KV
            batch_idx = _bkv // NUM_HEADS_KV
        else:
            kv_head_idx = block_id % NUM_HEADS_KV
            _rest = block_id // NUM_HEADS_KV
            if const_expr(N_QSP > 1):
                split_idx = _rest % fx.Index(N_QSP) + fx.Index(QSP_LO)
                _rest = _rest // fx.Index(N_QSP)
            else:
                split_idx = fx.Index(QSP_LO)
            kv_tile_idx = _rest % num_kv_tiles
            batch_idx = _rest // num_kv_tiles
        if const_expr(BAT_LO):
            batch_idx = batch_idx + fx.Index(BAT_LO)
        # SHADOW seq_len_q_v/k_v to the per-segment length so downstream base/SRD/loop-bounds follow the segment (byte-identical when uniform; grid tiles were fixed from max above).
        if const_expr(varlen):
            _seg = batch_idx
            _cuq_rsrc = buffer_ops.create_buffer_resource(CuSeqQ, max_size=True)
            _cukv_rsrc = buffer_ops.create_buffer_resource(CuSeqKv, max_size=True)
            _qb_i = fx.Int32(buffer_ops.buffer_load(_cuq_rsrc, _seg, vec_width=1, dtype=fx.Int32))
            _qe_i = fx.Int32(
                buffer_ops.buffer_load(_cuq_rsrc, _seg + fx.Index(1), vec_width=1, dtype=fx.Int32)
            )
            _kb_i = fx.Int32(buffer_ops.buffer_load(_cukv_rsrc, _seg, vec_width=1, dtype=fx.Int32))
            _ke_i = fx.Int32(
                buffer_ops.buffer_load(_cukv_rsrc, _seg + fx.Index(1), vec_width=1, dtype=fx.Int32)
            )
            q_tok_base = fx.Index(_qb_i)
            kv_tok_base = fx.Index(_kb_i)
            seq_len_q_v = fx.Index(_qe_i) - q_tok_base
            seq_len_k_v = fx.Index(_ke_i) - kv_tok_base
            causal_off_i32 = (_ke_i - _kb_i) - (_qe_i - _qb_i)
            # Packed dQ partials stride by the WHOLE q token axis, whose length is the
            # last cu_seqlens entry -- one more wave-uniform scalar load, rather than an
            # argument slot every non-fused body would have to carry as well.
            total_q_v = fx.Index(
                fx.Int32(buffer_ops.buffer_load(_cuq_rsrc, fx.Index(batch_size), vec_width=1, dtype=fx.Int32))
            )
            if const_expr(BAND_SPAN):
                # This pass's first band, one entry past the segment table (see _cu_band_rows).
                band_lo_v = fx.Index(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            _cukv_rsrc, fx.Index(batch_size + 1), vec_width=1, dtype=fx.Int32
                        )
                    )
                )
        else:
            q_tok_base = batch_idx * seq_len_q_v
            kv_tok_base = batch_idx * seq_len_k_v
        causal_offset = seq_len_k_v - seq_len_q_v
        if const_expr(BAND_LIFT):
            # Band group: seq_len_k is the GROUP's kv extent, so every kv row this body sees
            # is group-local and sits _kv_lift rows further down the real kv axis. The causal
            # edge follows: a local row attends q >= local + lift. causal_offset (group extent
            # minus Sq) is negative here and unusable as an unsigned index, so the shift is
            # kept positive and added on the kv side instead, and the signed mask offset --
            # the only causal term the body evaluates per element -- is just its negation.
            _kv_lift = (
                fx.Index(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            buffer_ops.create_buffer_resource(CuSeqKv, max_size=True),
                            fx.Index(0),
                            vec_width=1,
                            dtype=fx.Int32,
                        )
                    )
                )
                * BLOCK_KV
            )
            causal_off_i32 = fx.Int32(0) - fx.Int32(_kv_lift)
        seq_len_q_i32 = fx.Int32(seq_len_q_v)
        if const_expr(WIN_KV_BELOW):
            _dead = fx.Index(
                ArithValue(causal_offset > fx.Index(window_left)).select(
                    causal_offset - fx.Index(window_left), fx.Index(0)
                )
            ) // fx.Index(BLOCK_KV)
            _live = ArithValue(kv_tile_idx >= _dead)
            _lpt_i = fx.Index(_live.select(kv_tile_idx - _dead, fx.Index(0)))
            _lpt_mid = (num_kv_tiles - _dead) // fx.Index(2)
            _lpt_h = _lpt_i // fx.Index(2)
            _lpt_j = fx.Index(
                ArithValue((_lpt_i & fx.Index(1)) == fx.Index(0)).select(
                    _lpt_mid + _lpt_h, _lpt_mid - fx.Index(1) - _lpt_h
                )
            )
            kv_tile_idx = fx.Index(_live.select(_dead + _lpt_j, kv_tile_idx))
        if const_expr(BAND_SPAN and varlen):
            # The group owns the segment's bands [lo, lo+span): only the tile index is
            # group-local, the kv rows it names are the segment's own. Its dQ partial slot
            # stays the group-local one (see the WSQ descriptor), which is what bounds the
            # workspace to the group, while anything keyed on WHICH band this is (the q-loop
            # rotation below) has to stay keyed on the band's place in the whole axis.
            kv_band_idx = kv_tile_idx + band_lo_v
        else:
            kv_band_idx = kv_tile_idx
        kv_start = kv_band_idx * BLOCK_KV
        # This wave owns ROWS_PER_WAVE_KV kv rows, split into NT 16-wide N-tiles.
        # In the 16x16 layout the owned kv row for a lane is nt*16 + lane16.
        kv_row_wave = kv_start + wave_id * ROWS_PER_WAVE_KV

        def global_idx_kv(token_idx, col):
            return token_idx * RD_STRIDE_KV + kv_head_idx * HEAD_DIM + col

        def kv_row_of(nt, h=0):
            return kv_row_wave + fx.Index(h * BKV_H + nt * N_TILE) + lane16

        def kv_row_i32_of(nt, h=0):
            return fx.Int32(kv_row_of(nt, h))

        # Per-batch base (elements). SBHD: batch inside the seq axis -> base is only
        # H*D. THD: dense per-batch block -> base is seq*H*D.
        if const_expr(sbhd):
            _q_ptr_batch_off = batch_idx * fx.Index(STRIDE_TOKEN_Q)
        else:
            _q_ptr_batch_off = q_tok_base * fx.Index(STRIDE_TOKEN_Q)
        q_ptr = buffer_ops.get_element_ptr(q_ptr, _q_ptr_batch_off, elem_type=elem_type)
        do_ptr = buffer_ops.get_element_ptr(do_ptr, _q_ptr_batch_off, elem_type=elem_type)

        load_row_in_batch = tid // THREADS_PER_ROW_LOAD
        load_lane_in_row = tid % THREADS_PER_ROW_LOAD
        load_col_base = load_lane_in_row * VEC_WIDTH

        def global_idx_q(token_idx, col, q_head):
            return token_idx * RD_STRIDE_Q + q_head * HEAD_DIM + col

        def _q_row_clamp(row_idx):
            last = seq_len_q_v - fx.Index(1)
            return fx.Index(ArithValue(row_idx < seq_len_q_v).select(row_idx, last))

        def _load_global_vec(ptr, base_idx, vec_elems):
            gep = buffer_ops.get_element_ptr(ptr, fx.Int64(base_idx), elem_type=elem_type)
            return _pointer_load(Vec.make_type(vec_elems, elem_dtype), gep)

        # A vector fptrunc selects the same v_cvt_pk_bf16_f32 pairs as the inline-asm
        # intrinsic, but as a scored op: the backend sees the VGPR def and places the
        # pack-to-MFMA wait states itself, so the GEMM2 consumers need no hand fence.
        # The asm form hides the def from GCNHazardRecognizer, which is why the D64 path
        # (kept bit-identical) still pays for one. Same rounding -> identical bits.
        # The fused body needs the scored form for a second reason: the pack feeds GEMM2's
        # SrcB, so with the def hidden the ONLY thing satisfying that hazard is the
        # incidental instruction distance the default schedule happens to leave. Any
        # reschedule of the head-step then loses bitwise determinism.
        SCORED_PACK = True
        # A ds_read offset immediate is 16-bit unsigned, so once the top slot of the ring
        # reaches 65536 bytes the backend can no longer carry a tile base in the offset
        # field and materialises a separate live address per A-fragment family, which on
        # this register-full body spills badly. Pinning one address per tile removes that.
        # Below the limit the compile-time form is cheaper, and pinning only the
        # overflowing slots is worse than pinning all of them (mixed addressing modes
        # give the allocator two live-range shapes to juggle).
        A_PIN = HEAD_DIM == 128 and (
            lds_off + ((LDS_SLOTS - 1) * LDS_TOTAL + LDS_DO_BASE + LDS_TILE) * 2 > 65536
        )

        def bf16_trunc_pack_v8(f32_vals):
            if const_expr(SCORED_PACK):
                f32_vec = Vec.from_elements([_raw(v) for v in f32_vals], fx.Float32)
                trunc = llvm.FPTruncOp(Vec.make_type(8, elem_dtype), _raw(f32_vec))
                trunc.operation.attributes["fastmathFlags"] = ir.Attribute.parse("#llvm.fastmath<fast>")
                return trunc.result
            pairs = [
                rocdl.cvt_pk_bf16_f32(_raw(f32_vals[j * 2]), _raw(f32_vals[j * 2 + 1]))
                for j in range_constexpr(4)
            ]
            return (
                Vec.from_elements([fx.Int32(_raw(p)) for p in pairs], fx.Int32).bitcast(elem_dtype).ir_value()
            )

        def _k2_pack2(f32_vals):
            """K2 v0, written new: the pack of eight f32 values as bf16, and beside it the pack of what
            that rounding left (value - widened first term); returns the first, remembers the second."""
            hi = bf16_trunc_pack_v8(f32_vals)
            # K2 v0 (FlyDSL 0.5): the widening is EXACT, with no fast-math flag. FlyDSL 0.5 gives an unflagged
            # conversion the module's fast-math hint (FlyDSL 0.3 did not); with it on, the backend may treat
            # widen(round(value)) as the value itself, and the second term is exactly that difference.
            wide = Vec(llvm.FPExtOp(Vec.make_type(8, fx.Float32), _raw(hi)).result)
            lo = bf16_trunc_pack_v8(
                [arith.subf(_raw(f32_vals[e]), _raw(wide[e]), fastmath=fm_fast) for e in range_constexpr(8)]
            )
            _k2_lo[id(hi)] = (hi, lo)
            return hi

        def bf16_trunc_scored_v4(f32_vec4):
            """Scored f32x4 -> bf16x4 pack, returned as the 2 dwords a dwordx2 store wants.

            GEMM3 reads its MFMA accumulator in the same instruction group that produced
            it, so the pack MUST be a scored op: the inline-asm form hides the read from
            GCNHazardRecognizer, which then emits no wait states and lets src0 (t=0,2)
            latch the pre-MFMA value while src1 (t=1,3) latches the new one.
            """
            trunc = llvm.FPTruncOp(Vec.make_type(4, elem_dtype), _raw(Vec(f32_vec4)))
            trunc.operation.attributes["fastmathFlags"] = ir.Attribute.parse("#llvm.fastmath<fast>")
            return Vec(trunc.result).bitcast(fx.Int32)

        # D64 packs 2 real rows into one 128-wide LDS block (low r&4=0 -> [0,64),
        # high -> [64,128)); D128 is already 128-wide, so one row == one block.
        PACK_2ROW = HEAD_DIM == 64  # host bool; gate tracer branches with const_expr()
        PBLK = 128 if PACK_2ROW else HEAD_DIM

        def _pblk(row_idx):
            if const_expr(PACK_2ROW):
                return ((row_idx >> fx.Index(3)) << fx.Index(2)) | (row_idx & fx.Index(3))
            return row_idx

        # Row-blocks one N_TILE row step advances the LDS image by. A tile step is a
        # multiple of 8 rows, so _pblk splits into a tile term and a lane term --
        # _pblk(t*N_TILE + lane16) == t*ROW_BLK + _pblk(lane16) -- which is what lets a
        # pinned base reach its whole tile family by a compile-time offset.
        ROW_BLK = (N_TILE // 2) if PACK_2ROW else N_TILE
        # LDS element delta of one half-tile of q rows (FQ_PAIR): whole 8-row groups, so the
        # packed image steps by ROW_BLK blocks per N_TILE rows.
        FQ_PAIR_HALF = (BLOCK_Q // 2 // N_TILE) * ROW_BLK * PBLK
        # _g3_tr steps the packed image by ROW_BLK*PBLK per N_TILE rows: PBLK//2 at D64 (2 rows
        # per 128 block) but full PBLK at D128 (one row per block); a literal PBLK//2 halves the D128 read.
        G3_KROW_STRIDE = ROW_BLK * PBLK // N_TILE

        def _swizzle(row_idx, col_idx):
            mask = (row_idx & fx.Index(7)) << fx.Index(4)
            return col_idx ^ mask

        def _kv_lds_idx(base, nt, ks, col=None):
            """Owned-K/V LDS slot of B[k=D=ks*32+kg*8][n=kv=nt*16+lane16], one v8 per lane.

            Same [row][col] Q/dO tile layout as the Q/dO DMA, so the fragment round-trips
            bit-exactly; ``col`` overrides the lane's D column for the native-dQ K copy.
            """
            _r = wave_id * ROWS_PER_WAVE_KV + fx.Index(nt * N_TILE) + lane16
            _c = fx.Index(ks * K_STEP_QK) + kg * fx.Index(MFMA_LANE_K) if col is None else col
            return fx.Index(base) + _pblk(_r) * fx.Index(PBLK) + _swizzle(_r, _c)

        def _coop_load(src_ptr, base, tile_start, q_head):
            """Cooperative row-major XOR-swizzled load of a BLOCK_Q x head_dim tile."""
            for batch in range_constexpr(NUM_BATCHES_Q):
                row_offset = batch * ROWS_PER_BATCH_LOAD
                row_idx = _q_row_clamp(tile_start + load_row_in_batch + row_offset)
                lds_row = load_row_in_batch + row_offset
                if const_expr(Q_NEEDS_GUARD):
                    if load_row_in_batch < fx.Index(BLOCK_Q):
                        g_idx = global_idx_q(row_idx, load_col_base, q_head)
                        swz_col = _swizzle(lds_row, load_col_base)
                        vec = _load_global_vec(src_ptr, g_idx, VEC_WIDTH)
                        Vec(vec).store(lds, [base + lds_row * Q_STRIDE + swz_col])
                else:
                    g_idx = global_idx_q(row_idx, load_col_base, q_head)
                    swz_col = _swizzle(lds_row, load_col_base)
                    vec = _load_global_vec(src_ptr, g_idx, VEC_WIDTH)
                    Vec(vec).store(lds, [base + lds_row * Q_STRIDE + swz_col])

        # ---- Per-batch descriptors (batch base folded into SRD base). ----
        _q_nrec_bytes = _raw(seq_len_q_v * fx.Index(RD_STRIDE_Q * 2))
        _q_batch_byte_off = _raw(_q_ptr_batch_off * fx.Index(2))
        _kv_nrec_bytes = _raw(seq_len_k_v * fx.Index(RD_STRIDE_KV * 2))
        if const_expr(sbhd and BAND_LIFT):
            # The group enters K/V at its own first kv row; num_records then covers exactly
            # the group, so the loads of a band that the causal edge leaves empty fall out.
            _kv_batch_byte_off = _raw(
                (batch_idx * fx.Index(STRIDE_TOKEN_KV) + _kv_lift * fx.Index(RD_STRIDE_KV)) * fx.Index(2)
            )
        elif const_expr(sbhd):
            _kv_batch_byte_off = _raw(batch_idx * fx.Index(STRIDE_TOKEN_KV * 2))
        else:
            _kv_batch_byte_off = _raw(kv_tok_base * fx.Index(STRIDE_TOKEN_KV * 2))
        _kv_rd_nrec = _kv_nrec_bytes
        if const_expr(WIN_KV_BELOW):
            _win_dead_end = ArithValue(causal_offset > fx.Index(window_left)).select(
                causal_offset - fx.Index(window_left), fx.Index(0)
            )
            _kv_rd_nrec = _raw(
                fx.Index(
                    ArithValue(kv_start + fx.Index(BLOCK_KV) > _win_dead_end).select(
                        seq_len_k_v * fx.Index(RD_STRIDE_KV * 2), fx.Index(0)
                    )
                )
            )
        k_rsrc = buffer_ops.create_buffer_resource(
            K, max_size=False, num_records_bytes=_kv_rd_nrec, base_byte_offset=_kv_batch_byte_off
        )
        v_rsrc = buffer_ops.create_buffer_resource(
            V, max_size=False, num_records_bytes=_kv_rd_nrec, base_byte_offset=_kv_batch_byte_off
        )
        # DK/DV point at this split's slot of the [B, q_split, S, Hkv, D] workspace
        # (slot index = batch*q_split + split_idx); one WG writes it exactly once.
        if const_expr(sbhd and BAND_LIFT):
            # Same slot, but a band group's launch only knows its OWN kv extent, while the
            # slot stride is the whole axis -- which is what total_kv carries here.
            _dkv_ws_byte_off = _raw(
                (
                    (split_idx * fx.Index(total_kv) + _kv_lift) * fx.Index(RD_STRIDE_KV)
                    + batch_idx * fx.Index(STRIDE_TOKEN_KV)
                )
                * fx.Index(2)
            )
        elif const_expr(sbhd):
            # [q_split, Skv, B, Hkv, D]: slot base = split*Skv*(B*Hkv*D) + batch*(Hkv*D).
            # Token stride inside a slot is RD_STRIDE_KV (B*Hkv*D) == global_idx_kv step.
            _dkv_ws_byte_off = _raw(
                (split_idx * seq_len_k_v * fx.Index(RD_STRIDE_KV) + batch_idx * fx.Index(STRIDE_TOKEN_KV))
                * fx.Index(2)
            )
        elif const_expr(varlen):
            # Packed [q_split,total_kv,Hkv,D]: slot base = (split*total_kv + kv_tok_base); host sum(dim=0) -> packed dk/dv.
            _dkv_ws_byte_off = _raw(
                (split_idx * fx.Index(total_kv) + kv_tok_base) * fx.Index(STRIDE_TOKEN_KV * 2)
            )
        else:
            _ws_slot = batch_idx * fx.Index(Q_SPLIT) + split_idx
            _dkv_ws_byte_off = _raw(_ws_slot * seq_len_k_v * fx.Index(STRIDE_TOKEN_KV * 2))
        dk_rsrc = buffer_ops.create_buffer_resource(
            DK, max_size=False, num_records_bytes=_kv_nrec_bytes, base_byte_offset=_dkv_ws_byte_off
        )
        dv_rsrc = buffer_ops.create_buffer_resource(
            DV, max_size=False, num_records_bytes=_kv_nrec_bytes, base_byte_offset=_dkv_ws_byte_off
        )
        # This band's slot for THIS q slice, whose num_records also clips the store of
        # the tail q-block when the slice is not a whole number of BLOCK_Q.
        # Dense: a band holds one slab per batch. Ragged: rows are packed by q token, so
        # a band spans total_q rows and the segment enters at its own token base --
        # exactly the shift dk/dv take above, and the same one-writer-per-slot property.
        _wsq_row = fx.Index(NUM_HEADS_Q * HEAD_DIM * 2 * WSQ_ILV)
        _wsq_slice = seq_len_q_v * _wsq_row
        if const_expr(varlen):
            _wsq_band = total_q_v * _wsq_row + fx.Index(WSQ_PAD)
            _wsq_off = q_tok_base * _wsq_row
        else:
            _wsq_band = _wsq_slice * fx.Index(batch_size or 1) + fx.Index(WSQ_PAD)
            _wsq_off = batch_idx * _wsq_slice
        _wsq_grp = kv_tile_idx // fx.Index(WSQ_ILV) if WSQ_ILV > 1 else kv_tile_idx
        if const_expr(WSQ_RING):
            _wsq_grp = _wsq_grp % fx.Index(WSQ_RING)
        if const_expr(WSQ_PAIR):
            _hi = ArithValue(_wsq_grp * fx.Index(2) > fx.Index(WSQ_PAIR))
            _wsq_shift = fx.Index(_hi.select(_wsq_grp * fx.Index(WSQ_ILV * BLOCK_KV) * _wsq_row, fx.Index(0)))
            _wsq_grp = fx.Index(_hi.select(fx.Index(WSQ_PAIR) - _wsq_grp, _wsq_grp))
            _wsq_base = _wsq_grp * _wsq_band + _wsq_off - _wsq_shift
        else:
            _wsq_base = _wsq_grp * _wsq_band + _wsq_off
        # K2 v0: no dQ partial workspace; the bit mask's descriptor (default cache policy).
        mask_rsrc = buffer_ops.create_buffer_resource(MASK, max_size=True)
        mask_words_per_row = seq_len_k_v // fx.Index(32)
        if const_expr(WSQ_A16):
            _wsq16_slice = seq_len_q_v * fx.Index(NUM_HEADS_Q * HEAD_DIM * 2)
            if const_expr(A16_NATIVE):
                # WSQ *is* dQ: its SBHD rows span every batch, so the batch is an address term.
                wsq16_rsrc = buffer_ops.create_buffer_resource(WSQ, max_size=True)
            else:
                wsq16_rsrc = buffer_ops.create_buffer_resource(
                    WSQ,
                    max_size=False,
                    num_records_bytes=_raw(_wsq16_slice),
                    base_byte_offset=_raw(batch_idx * _wsq16_slice),
                )
        _lse_per_batch = seq_len_q_v * fx.Index(NUM_HEADS_Q)
        _lse_nrec_bytes = _raw(_lse_per_batch * fx.Index(4))
        if const_expr(varlen):
            _lse_batch_byte_off = _raw(q_tok_base * fx.Index(NUM_HEADS_Q) * fx.Index(4))
        else:
            _lse_batch_byte_off = _raw(batch_idx * _lse_per_batch * fx.Index(4))
        lse_rsrc = buffer_ops.create_buffer_resource(
            LSE, max_size=False, num_records_bytes=_lse_nrec_bytes, base_byte_offset=_lse_batch_byte_off
        )
        delta_rsrc = buffer_ops.create_buffer_resource(
            DELTA, max_size=False, num_records_bytes=_lse_nrec_bytes, base_byte_offset=_lse_batch_byte_off
        )

        # ---- DMA-to-LDS for the Q/dO tiles (buffer_load_dwordx4 ... lds). ----
        # Q_STRIDE == head_dim, so the swizzled LDS layout matches the forward's K
        # DMA path verbatim (LDS[row][c] = Global[row][c ^ ((row&3)<<4)]); both the
        # normal read (_a_idx) and the transpose read (_read_tr) expect that layout.
        if const_expr(ENABLE_DMA):
            q_rsrc = buffer_ops.create_buffer_resource(
                Q, max_size=False, num_records_bytes=_q_nrec_bytes, base_byte_offset=_q_batch_byte_off
            )
            do_rsrc = buffer_ops.create_buffer_resource(
                DO, max_size=False, num_records_bytes=_q_nrec_bytes, base_byte_offset=_q_batch_byte_off
            )
            lds_base_idx = buffer_ops.extract_base_index(lds, address_space=3)
            DMA_BYTES = 16
            DMA_BATCH_BYTES = BLOCK_SIZE * DMA_BYTES
            # D64: (BLOCK_Q/2) blocks, 2 rows each. D128: BLOCK_Q blocks, 1 row each.
            # BLOCK_Q*HEAD_DIM*2 covers both (D64: 64*64*2 == 32*128*2).
            Q_TILE_BYTES = BLOCK_Q * HEAD_DIM * 2
            NUM_DMA_Q = Q_TILE_BYTES // DMA_BATCH_BYTES
            ROWS_PER_DMA_BATCH = DMA_BATCH_BYTES // (128 * 2)  # 128-wide blocks per batch
            _dma_size = fx.Int32(DMA_BYTES)
            _dma_soff = fx.Int32(0)
            _dma_off = fx.Int32(0)
            _dma_aux = 1  # an i32 attribute (immediate), so a Python int: a DSL value is silently dropped

            def _dma_lds_ptrs(lds_byte_base):
                # LDS write pointer is loop/head-invariant, but readfirstlane is not
                # LICM-hoistable -> precompute the per-d SGPR pointers once.
                ptrs = []
                for d in range_constexpr(NUM_DMA_Q):
                    lds_addr = (
                        lds_byte_base
                        + wave_id * fx.Index(WARP_SIZE * DMA_BYTES)
                        + fx.Index(d * DMA_BATCH_BYTES)
                    )
                    lds_lane0 = rocdl.readfirstlane(fx.Int64.ir_type, fx.Int64(lds_addr))
                    ptrs.append(buffer_ops.create_llvm_ptr(lds_lane0, address_space=3))
                return ptrs

            # Every Q/dO DMA destination is this wave's LDS write base plus a compile-time
            # byte offset (batch, Q vs dO, slot), and the destination reaches the hardware
            # through m0. Materialising one uniform pointer per destination pins an SGPR
            # pair each; folding the offsets into the SALU add that feeds m0 keeps a single
            # pair live, which is what lets the slot count grow past two.
            if const_expr(DMA_SHARED_PTR):
                _dma_lds_base = buffer_ops.create_llvm_ptr(
                    rocdl.readfirstlane(
                        fx.Int64.ir_type,
                        fx.Int64(lds_base_idx + wave_id * fx.Index(WARP_SIZE * DMA_BYTES)),
                    ),
                    address_space=3,
                )

            def _dma_bases(tile_start, poff=None):
                """Head-independent part of the Q/dO DMA byte offset, one per batch.

                Only the q_head term differs between GQA heads sharing a q-block, so hoisting
                the row/swizzle/column derivation collapses each head's DMA to a single add
                and takes the kernel's scratch spill to zero.

                poff (FQ_PAIR) sources the tile's second half-tile poff rows further on
                instead of BLOCK_Q/2, pairing two non-adjacent halves in one tile.
                """
                bases = []
                for d in range_constexpr(NUM_DMA_Q):
                    block = tid // fx.Index(16) + fx.Index(d * ROWS_PER_DMA_BATCH)
                    lane_in_block = tid % fx.Index(16)
                    position = lane_in_block * fx.Index(8)  # swiz col within 128-block
                    if const_expr(PACK_2ROW):
                        # D64: block holds 2 rows; 8 lanes/half, real col in [0,64).
                        half = lane_in_block // fx.Index(8)
                        row_in_tile = (
                            fx.Index(8) * (block >> fx.Index(2)) + (block & fx.Index(3)) + half * fx.Index(4)
                        )
                    else:
                        # D128: block == row; 16 lanes span the full 128-wide row.
                        row_in_tile = block
                    xor_mask = (row_in_tile & fx.Index(7)) << fx.Index(4)
                    unsw_col_f16 = position ^ xor_mask  # real col (1x HBM)
                    col_byte = unsw_col_f16 * 2
                    _src_row = tile_start + row_in_tile
                    if const_expr(poff is not None and d >= NUM_DMA_Q // 2):
                        _src_row = _src_row + poff - fx.Index(BLOCK_Q // 2)
                    bases.append(_src_row * fx.Index(RD_STRIDE_Q * 2) + col_byte)
                return bases

            if const_expr(not DMA_SHARED_PTR):
                q_lds_ptrs = [
                    _dma_lds_ptrs(lds_base_idx + fx.Index(sl * LDS_TOTAL * 2))
                    for sl in range_constexpr(LDS_SLOTS)
                ]
                do_lds_ptrs = [
                    _dma_lds_ptrs(lds_base_idx + fx.Index((sl * LDS_TOTAL + LDS_DO_BASE) * 2))
                    for sl in range_constexpr(LDS_SLOTS)
                ]

            def coop_dma_tile(src_rsrc, lds_dst, bases, q_head):
                """DMA a BLOCK_Q x head_dim Q/dO tile into the swizzled LDS layout.

                lds_dst is either the per-batch pointer list or, on the shared-pointer
                path, the tile's compile-time byte offset off _dma_lds_base.

                Address math is recomputed per tile on purpose: keeping the offsets live
                across the k_tr peak pushes VGPRs past the occ-2 boundary.
                """
                _qoff = q_head * fx.Index(HEAD_DIM * 2)
                for d in range_constexpr(NUM_DMA_Q):
                    if const_expr(DMA_SHARED_PTR):
                        _dst = buffer_ops.get_element_ptr(_dma_lds_base, lds_dst + d * DMA_BATCH_BYTES)
                    else:
                        _dst = lds_dst[d]
                    rocdl.raw_ptr_buffer_load_lds(
                        src_rsrc,
                        _dst,
                        _dma_size,
                        fx.Int32(bases[d] + _qoff),
                        _dma_soff,
                        _dma_off,
                        _dma_aux,
                    )

        # ---- Owned K,V B-operand packs: B[k=D][n=kv], n=lane16, k=kg*8+s. Per wave
        # NT kv 16-tiles x K_STEPS_QK D-steps; k_b_packs[nt][ks] is a v8 bf16. ----
        k_b_packs = [[[None] * K_STEPS_QK for _ in range_constexpr(NT)] for _ in range_constexpr(KV_HALVES)]
        v_b_packs = [[[None] * K_STEPS_QK for _ in range_constexpr(NT)] for _ in range_constexpr(KV_HALVES)]
        for h in range_constexpr(KV_HALVES):
            for nt in range_constexpr(NT):
                _kvr = kv_row_of(nt, h)
                for ks in range_constexpr(K_STEPS_QK):
                    kv_col = fx.Index(ks * K_STEP_QK) + kg * MFMA_LANE_K
                    k_b_packs[h][nt][ks] = buffer_ops.buffer_load(
                        k_rsrc, global_idx_kv(_kvr, kv_col), vec_width=MFMA_LANE_K, dtype=elem_dtype
                    )
                    v_b_packs[h][nt][ks] = buffer_ops.buffer_load(
                        v_rsrc, global_idx_kv(_kvr, kv_col), vec_width=MFMA_LANE_K, dtype=elem_dtype
                    )

        # GEMM3 contracts over kv, so its A operand is K^T: stage the owned K (and, for
        # GEMM1b, V) into LDS as [kv][D] in the Q/dO tile layout and transpose-read it
        # back, once per kv-block -- a pure register->LDS repack that takes both B
        # operands off the register file for the whole kernel, avoiding the spill
        # cliff. The sm*log2e fold lands HERE rather than on the shared k_b_packs, so the
        # score GEMM contracts against K exactly as the forward saw it (the scale rides in
        # on Q instead -- see _prescale_q) -- but only while this tile is GEMM3's alone.
        # Without K_REG the score GEMM's B operand IS this tile, so it goes in raw and the
        # fold moves to the dQ reduce, which reads `dkdv_l.dq_scale` instead of assuming.
        if const_expr(not K_REG):
            # Native dQ cannot land here: it only builds at D=64, whose band never pairs.
            assert not A16_NATIVE, "native dQ needs a scaled LDS K tile, which GEMM1a cannot share"
            _g3ks_v8 = None
        elif const_expr(A16_NATIVE):
            # Native dQ wants k*sm, which it used to reach by scaling an ALREADY-rounded
            # k*sm*log2e back down by 1/log2e -- two roundings where one will do.
            _g3ks_v8 = Vec.filled(MFMA_LANE_K, sm_scale, fx.Float32)
        else:
            _g3ks_v8 = Vec.filled(MFMA_LANE_K, sm_scale * _LOG2E, fx.Float32)
        for h in range_constexpr(KV_HALVES):
            _kb_h, _vb_h = G3K_BASE + h * BKV_H * HEAD_DIM, G3V_BASE + h * BKV_H * HEAD_DIM
            for nt in range_constexpr(NT):
                for ks in range_constexpr(K_STEPS_QK):
                    if const_expr(A16_NATIVE):
                        # Native dQ runs GEMM3's n index d EVEN-then-ODD, so the v8 splits.
                        _kv8 = Vec(
                            (Vec(k_b_packs[h][nt][ks]).to(fx.Float32) * _g3ks_v8).to(elem_dtype).ir_value()
                        )
                        for hf in range_constexpr(2):
                            Vec(_kv8.shuffle(_kv8, [hf, hf + 2, hf + 4, hf + 6]).ir_value()).store(
                                lds,
                                [
                                    _kv_lds_idx(
                                        _kb_h,
                                        nt,
                                        ks,
                                        fx.Index(ks * K_STEP_QK + hf * D_TILE)
                                        + kg * fx.Index(MFMA_LANE_K // 2),
                                    )
                                ],
                            )
                        continue
                    _kst = k_b_packs[h][nt][ks]
                    if const_expr(_g3ks_v8 is not None):
                        _kst = (Vec(_kst).to(fx.Float32) * _g3ks_v8).to(elem_dtype).ir_value()
                    if const_expr(not K_REG):  # K2 v0: with K in registers this LDS tile was the dQ product's alone
                        Vec(_kst).store(lds, [_kv_lds_idx(_kb_h, nt, ks)])
                    if const_expr(V_LDS):
                        Vec(v_b_packs[h][nt][ks]).store(lds, [_kv_lds_idx(_vb_h, nt, ks)])
        if const_expr(not K_REG):
            k_b_packs = [G3K_BASE + h * BKV_H * HEAD_DIM for h in range_constexpr(KV_HALVES)]
        if const_expr(V_LDS):
            v_b_packs = [G3V_BASE + h * BKV_H * HEAD_DIM for h in range_constexpr(KV_HALVES)]

        # ---- Constants ----
        # K2 v0: no infinity constant: the value a score that does not exist holds (finite, below -3.0e38).
        c_neg_inf = fx.Float32(-3.4e38)
        # K2 v0: the scale the score products are multiplied by, in f32, where they are read.
        c_k2_scale = fx.Float32(sm_scale * _LOG2E)
        c_zero_f = fx.Float32(0.0)
        c_zero_v4f32 = Vec.filled(4, 0.0, fx.Float32)

        def _vexp_intrin(x):
            # Backend-visible 2^x: a compiler-visible read of the MFMA accumulator, so unlike
            # opaque inline asm it carries the MFMA->VALU hazard itself.
            return fx.Float32(
                llvm.call_intrinsic(ir.F32Type.get(), "llvm.amdgcn.exp2.f32", [_raw(x)], [], [])
            )

        # A-operand read (Q/dO from LDS): A[m=q=lane16][k=D=kg*8+s]. mt selects the
        # 16-q tile (row = mt*16 + lane16), ks the D 32-step (D = ks*32 + kg*8).
        a_swz_mask = (lane16 & fx.Index(7)) << fx.Index(4)

        def _a_pin(a_base):
            """The (mt=0, ks=0) A-fragment address of one LDS tile (D128 only).

            Every other fragment of the tile is this address XOR a compile-time column
            term and PLUS a compile-time row term: ks*K_STEP_QK occupies bits 5-6, the
            swizzle mask occupies bits 4-6 and nothing else in the address reaches that
            field, so the XOR reproduces (col ^ mask) exactly. Holding the tile base in
            the register rather than in the ds_read offset immediate is what lets the
            slot ring grow past the 16-bit offset field (a base >= 64 KB otherwise forces
            a separate live address per slot, which this kernel has no registers for).
            """
            return _opaque_idx(a_base + lane16 * fx.Index(PBLK) + (kg * MFMA_LANE_K ^ a_swz_mask))

        def _a_idx(a_base, mt, ks, pin=None):
            if const_expr(pin is not None):
                base = pin if const_expr(ks == 0) else pin ^ fx.Index(ks * K_STEP_QK)
                return base + fx.Index(mt * M_TILE * PBLK)
            row = fx.Index(mt * M_TILE) + lane16
            col = fx.Index(ks * K_STEP_QK) + kg * MFMA_LANE_K
            return a_base + _pblk(row) * fx.Index(PBLK) + (col ^ a_swz_mask)

        def _keepalive_v4(v4list):
            """Pin the -lse C-init registers live past GEMM1a.

            Without a later use the RA may reuse them as a later nt's MFMA output D while
            an earlier nt still reads them as C -- a WAR the hardware cannot guard. Empty
            side-effecting asm: no instruction emitted, liveness constraint only.

            The operands are "v"-constrained, so on the accumulator path each one costs a
            v_accvgpr_read. Naming one element instead of four already pins the whole
            4-aligned tuple against reuse, but only trims 55 of 1534 v_accvgpr moves and
            measures -0.2%, so all four are named.
            """
            for v4 in v4list:
                llvm.inline_asm(
                    ir.IntegerType.get_signless(32),
                    [_raw(fx.Float32(Vec(v4)[t])) for t in range_constexpr(4)],
                    "",
                    "=v,v,v,v,v",
                    has_side_effects=True,
                )

        def _read_a(a_base, mts, pin=None):
            """One q-half's A fragments of an LDS tile, keyed by q-tile (see G1_PF)."""
            return {
                mt: [
                    Vec.load(mfma_pack_type, lds, [_a_idx(a_base, mt, ks, pin)])
                    for ks in range_constexpr(K_STEPS_QK)
                ]
                for mt in mts
            }

        def _gemm_qk(a_base, b_packs, inits=None, mts=None, pin=None, drop=None, a_pre=None):
            """S[mt][nt] (v4f32) = A(Q/dO)[mt] @ B(owned K/V)[nt]^T over D. inits[mt]
            optionally pre-loads the accumulator (folds -delta into the dP GEMM for free).
            mts restricts work to a subset of the MT q-tiles (per-half GEMM1); the
            output is keyed by mt so [2,3] halves index correctly.

            b_packs is either a register list or, for a tile staged in LDS, its base: the
            fragments are then re-read per head-step so they are live only across this GEMM
            rather than across the whole kernel.

            A(Q) arrives already scaled by sm*log2e (see _prescale_q), so the score GEMM's
            accumulator is the base-2 exponent with nothing left to apply per fragment."""
            _mts = list(range_constexpr(MT)) if mts is None else list(mts)
            _nts = {mt: [nt for nt in range_constexpr(NT) if drop is None or not drop(mt, nt)] for mt in _mts}
            if const_expr(isinstance(b_packs, int)):
                b_packs = [
                    [
                        Vec.load(mfma_pack_type, lds, [_kv_lds_idx(b_packs, nt, ks)])
                        for ks in range_constexpr(K_STEPS_QK)
                    ]
                    for nt in range_constexpr(NT)
                ]
            a = _read_a(a_base, _mts, pin) if const_expr(a_pre is None) else a_pre
            out = {mt: [None] * NT for mt in _mts}
            if const_expr(G1_KS_OUTER):
                # Emit the D-contraction outermost so the len(_mts)*NT accumulator chains
                # interleave: consecutive MFMAs are independent instead of being the next
                # link of the same chain. At one wave per SIMD there is no sibling wave to
                # cover an MFMA's result latency, so the chains have to cover each other.
                # Each accumulator still sees ks in order -> bit-identical.
                for mt in _mts:
                    for nt in _nts[mt]:
                        out[mt][nt] = c_zero_v4f32 if inits is None else inits[mt]
                for ks in range_constexpr(K_STEPS_QK):
                    for mt in _mts:
                        for nt in _nts[mt]:
                            out[mt][nt] = mfma_acc(a[mt][ks], b_packs[nt][ks], out[mt][nt])
            else:
                for mt in _mts:
                    for nt in _nts[mt]:
                        acc = c_zero_v4f32 if inits is None else inits[mt]
                        for ks in range_constexpr(K_STEPS_QK):
                            acc = mfma_acc(a[mt][ks], b_packs[nt][ks], acc)
                        out[mt][nt] = acc
            return out

        def _opaque_idx(v):
            """Identity that LICM cannot hoist (empty asm, output tied to input).

            The transpose-read addresses are q-loop invariant, so the whole (dt, pks, side)
            set -- 64 values -- is hoisted into the preheader and kept live for the entire
            loop; the allocator parks it in the AGPR file and reads it back per use. Pinning
            the four bases inside the loop makes every address a short-lived XOR off a live
            base instead. Only worth it from NT=2 up, where the dK/dV accumulators leave no
            room for the hoisted set (at NT=2: 512 VGPR / 1305 AGPR moves -> 331 / 111, and
            it is what lets NT=3 fit at all); at NT=1 the set fits and the recompute is a
            pure cost (measured -1.7% on the short-Skv tile).
            """
            if const_expr(NT < 2):
                return v
            r = llvm.inline_asm(
                ir.IntegerType.get_signless(32),
                [_raw(fx.Int32(v))],
                "",
                "=v,0",
                has_side_effects=True,
            )
            return fx.Index(r)

        # A transpose read is keyed by (dt, pks, row-half); with PV_K_STEP == 2*N_TILE its
        # row is i*N_TILE for i = 2*pks + row-half, so the four (pks, row-half) variants sit
        # a compile-time row stride apart. N_TILE is a multiple of 8, hence row&7 -- the
        # swizzle mask -- is the same for all four and the stride survives as a pure element
        # offset that the backend folds into the ds_read offset field.
        assert PV_K_STEP == 2 * N_TILE

        # TR_PIN: reach GEMM2's transpose reads from one pinned base per tile instead of a
        # separate loop-invariant address per (dt, pks, row-half). D128 needs it because its
        # slot ring overflows the ds_read offset field; the fused D64 body wants it for the
        # registers -- it runs at NT=2 with a full file, which is exactly the regime
        # _opaque_idx describes.
        TR_PIN = True
        # See _pin_bases: hoist the pinned bases themselves out of the q-loop. Needs a
        # single Q/dO slot, so the base is not a function of the head.
        HOIST_PIN = LDS_SLOTS == 1 or QDO_RING or QDO_PP

        def _tr_off(i):
            return i * ROW_BLK * PBLK

        def _tr_base(a_base):
            """The (dt=0, pks=0, row-half=0) transpose-read address.

            Every other dt is this base XOR (dt*D_TILE): the swizzle mask (row&7)<<4 and
            the column term dt*16 occupy the same bit field, while the row stride (128),
            the tile base (multiple of BLOCK_Q*128) and the lane column (bits 2-3) all
            avoid it -- so bits 4-6 of the base are exactly row&7 and XORing dt in
            reproduces col ^ mask. The other (pks, row-half) reads ride _tr_off as ds_read
            offset immediates, so one XOR per (tile, dt) feeds all four reads and a single
            loop-invariant address per tile stays live instead of one per (dt, pks).

            pks only shifts the row by PV_K_STEP, and _pblk is affine in whole 8-row groups
            (32*pks rows -> 16*pks blocks), so the D64 packed layout rides the same offsets.
            """
            row = kg * fx.Index(4) + (lane16 // fx.Index(4))
            return _opaque_idx(
                a_base
                + _pblk(row) * fx.Index(PBLK)
                + ((row & fx.Index(7)) << fx.Index(4))
                + (lane % fx.Index(4)) * fx.Index(4)
            )

        def _read_tr(a_base, dt, pks, base=None):
            """Transpose-read Q/dO -> GEMM2 A-operand [m=D=dt*16+lane16][k=q=kg*8+s].
            Two ds_read_tr16 (4 q each): read0->s0..3 (q=pks*32+kg*4+j), read1->s4..7
            (q=pks*32+16+kg*4+j)."""
            if const_expr(base is not None):
                b_dt = base ^ fx.Index(dt * D_TILE)
                v0 = ds_read_tr_v4f16(b_dt, _tr_off(2 * pks))
                v1 = ds_read_tr_v4f16(b_dt, _tr_off(2 * pks + 1))
                return Vec(v0).shuffle(Vec(v1), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()
            col = fx.Index(dt * D_TILE) + (lane % fx.Index(4)) * fx.Index(4)
            row0 = fx.Index(pks * PV_K_STEP) + kg * fx.Index(4) + (lane16 // fx.Index(4))
            row1 = row0 + fx.Index(N_TILE)
            v0 = ds_read_tr_v4f16(a_base + _pblk(row0) * fx.Index(PBLK) + _swizzle(row0, col))
            v1 = ds_read_tr_v4f16(a_base + _pblk(row1) * fx.Index(PBLK) + _swizzle(row1, col))
            return Vec(v0).shuffle(Vec(v1), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()

        # ---- GEMM3 (dQ) operands. Both are transpose-reads over the kv axis, so the kv
        # permutation ds_read_tr16 imposes is identical on the two sides and cancels in the
        # contraction. Wave w owns a G3_DT x G3_QT patch of the DT x MT output and contracts
        # the whole band -> no cross-wave reduction. ----
        def _g3_wave_tiles():
            # Under G3_SPLIT the wave's q-tiles are strided by G3_QGRP so it owns one tile
            # per q-half; otherwise they are the contiguous G3_QT run. Either way the
            # (D group, q group) product is a partition of the DT x MT output tiles.
            return (
                (wave_id // fx.Index(G3_QGRP)) * fx.Index(G3_DT),
                (wave_id % fx.Index(G3_QGRP)) * fx.Index(1 if G3_SPLIT else G3_QT),
            )

        # Every GEMM3 transpose-read address is q-loop invariant, so left alone LICM would
        # hoist the whole address set into the preheader and keep it all live across the
        # loop body. Instead one base per operand family is pinned inside the body (see
        # `_opaque_idx`), and every read reaches it by a compile-time element offset plus,
        # for the tile index, one XOR (the tile index lands in bits 4-5 of the swizzled
        # column, disjoint from the lane column's bits 2-3, so `column + tile == column
        # XOR tile`).
        def _g3_row0():
            return kg * fx.Index(4) + (lane16 // fx.Index(4))

        def _g3_kbase(tile0):
            """Pinned (kk=0, row-half=0, tile=tile0) K/V transpose-read address."""
            _r = _g3_row0()
            return _opaque_idx(
                fx.Index(G3K_BASE)
                + _pblk(_r) * fx.Index(PBLK)
                + (
                    (tile0 * fx.Index(D_TILE))
                    ^ ((lane % fx.Index(4)) * fx.Index(4))
                    ^ ((_r & fx.Index(7)) << fx.Index(4))
                )
            )

        def _g3_tr(base, tile, kk, row_stride, off=0):
            """Transpose-read a [kv][col] LDS tile -> operand [m/n=col=tile*16+lane16][k=kv].

            base is a pinned family base, tile the compile-time index within the family.
            """
            _b = base ^ fx.Index(tile * D_TILE) if const_expr(tile) else base
            _o = off + kk * PV_K_STEP * row_stride
            _v0 = ds_read_tr_v4f16(_b, _o)
            _v1 = ds_read_tr_v4f16(_b, _o + N_TILE * row_stride)
            return Vec(_v0).shuffle(Vec(_v1), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()

        # dS staging layout [kv][qp] with a qp ^= 8*(kv&7) swizzle to avoid the bank
        # conflict the raw MFMA C-layout would hit under the Q/dO tiles' mask. qp permutes
        # q so the eight dS values a lane packs become contiguous, turning a ds_write_b64
        # pair into one ds_write_b128:
        #   q  = [a c b1 b0 d1 d0]  (mt = 2a+c, kg = b, t = d)
        #   qp = [a b1 b0 c d1 d0]  -> qp = 32*(mt//2) + 8*kg + 4*(mt%2) + t
        # GEMM3 contracts over kv, so the permuted n axis only permutes dQ output rows;
        # `_g3_qrow` inverts it at the partial store and every value stays bit-identical.
        def _g3s_addr(r, qp):
            """dS element offset of (kv row ``r``, already-swizzled q column ``qp``)."""
            return r * fx.Index(BLOCK_Q) + qp

        def _g3s_wbase():
            """Pinned (nt=0, q-run=0, slot=0) dS write address for this lane's kv row.

            The C-layout write is the same family as the reads above: the kv row's swizzle
            mask is 8*(lane16&7), the q run occupies bit 5 of the column and the lane's kg
            bits 3-4, so the run index is one XOR off the base and (nt, slot) are element
            offsets folded into the ds_write offset field.
            """
            _r = wave_id * fx.Index(ROWS_PER_WAVE_KV) + lane16
            return _opaque_idx(
                fx.Index(G3S_BASE)
                + _g3s_addr(_r, (kg * fx.Index(8)) ^ ((lane16 & fx.Index(G3S_SWZ)) * fx.Index(8)))
            )

        def _g3_qrow(tile):
            """q row of GEMM3's n index ``tile*16 + lane16`` -- the inverse of the qp
            permutation the dS staging applies (see _g3s_wbase)."""
            return (
                ((tile >> fx.Index(1)) << fx.Index(5))
                + ((tile & fx.Index(1)) << fx.Index(3))
                + (((lane16 >> fx.Index(2)) & fx.Index(1)) << fx.Index(4))
                + ((lane16 >> fx.Index(3)) << fx.Index(2))
                + (lane16 & fx.Index(3))
            )

        def _ds_write_vec(lds_elem_idx, const_elem_off, val):
            """K2 v0: a NO-OP. Its only callers publish the score gradient to LDS for the dQ product, which is
            removed; nothing reads that LDS image any more, so nothing is written."""
            return
            ptr = buffer_ops.create_llvm_ptr(fx.Int64(lds_elem_idx * 2 + lds_off), address_space=3)
            if const_expr(const_elem_off != 0):
                ptr = buffer_ops.get_element_ptr(ptr, fx.Int64(const_elem_off), elem_type=elem_type)
            llvm.StoreOp(_raw(val), ptr)

        def _g3_sbase(tile0):
            """Pinned (kk=0, row-half=0, slot=0, tile=tile0) dS transpose-read address."""
            _r = _g3_row0()
            return _opaque_idx(
                fx.Index(G3S_BASE)
                + _g3s_addr(
                    _r,
                    (tile0 * fx.Index(D_TILE))
                    ^ ((lane % fx.Index(4)) * fx.Index(4))
                    ^ ((_r & fx.Index(G3S_SWZ)) * fx.Index(8)),
                )
            )

        def _gemm3(
            q_start,
            head_local,
            slot,
            drain=None,
            qsel=None,
            depth=None,
            st_sink=None,
            poff=None,
            pre=None,
        ):
            """K2 v0: THE dQ PRODUCT IS REMOVED from this kernel (a query-outer kernel of its own carries dq).
            Every call site of the seed's dQ pass lands here; the only thing kept is the enclosing
            rendezvous' wait, where a caller hands one over."""
            assert not pre, "a handed-on GEMM2 d-tile would never be emitted"
            if const_expr(drain is not None):
                drain()

        def _gemm3_tiles(
            q_start,
            head_local,
            slot,
            drain=None,
            qsel=None,
            depth=None,
            st_sink=None,
            poff=None,
            pre=None,
        ):
            """dQ^T[m=D][n=q] += K^T . dS^T over this band's kv rows, for ONE head.

            Both operands are transpose-reads over kv, so the kv permutation ds_read_tr16
            imposes is identical on the two sides and cancels in the contraction. K^T stays
            in LDS: hoisting it into registers measured neutral at BLOCK_KV=64 and +0.44 ms
            / 413 spill at 128. The caller owns the fence -- see G3S_SLOTS.
            """
            _g3d0, _g3q0 = _g3_wave_tiles()
            if const_expr(HOIST_PIN):
                _kb, _sb = _pins["g3k"], _pins["g3s"]
            else:
                _kb, _sb = _g3_kbase(_g3d0), _g3_sbase(_g3q0)
            _soff = slot * G3S_GRP_ELEMS
            # qsel picks ONE of the wave's q-tiles (its dS columns come from that q-half
            # alone), so the pass can run as soon as that half's softmax has published.
            _qs = list(range_constexpr(G3_QT)) if qsel is None else [qsel]

            def _g3_frags(kk, dsel, qp):
                # GEMM3's transpose reads are free, like GEMM1's and GEMM2's: a probe that
                # pairs the ksteps so the odd one's reads CSE onto the even one's (wrong dQ,
                # but 1536 -> 1024 tr at an untouched MFMA count) measures 6/11 -- the last
                # read family this body had not priced. Do not spend a round on read count.
                # K^T is head-INVARIANT, so G3_KREG holds all G3_DT*G3_KSTEPS fragments live
                # for the band and reads them once instead of once per head-step.
                _ka = [
                    _g3kt[kk][i] if const_expr(G3_KREG and i < G3_KRT) else _g3_tr(_kb, i, kk, G3_KROW_STRIDE)
                    for i in dsel
                ]
                return _ka, [_g3_tr(_sb, j * G3_SPL_STRIDE, kk, BLOCK_Q, _soff) for j in qp]

            # kstep prefetch ring, depth G3D: kk+G3D's transpose-reads are issued before
            # kk's MFMAs so the ds_read_tr16 latency lands in the MFMA shadow instead of at
            # every kstep's first MFMA -- the same trade GEMM2's g2d ring makes, paid for by
            # the registers the pinned bases above freed. Unlike GEMM2's ring, this one
            # wants no sched_group_barrier or s_setprio around it: both cost more in spill
            # or scheduling freedom than they save, since the scheduler's own default burst
            # already keeps the run's lgkmcnt deep. An early split pass carries its ring
            # across the softmax it covers, so its depth is priced against that live range.
            _gd = const_expr(G3D if depth is None else min(depth, G3_KSTEPS))
            _dgs = [list(range_constexpr(_g, _g + G3_DBAT)) for _g in range_constexpr(0, G3_DT, G3_DBAT)]
            # Store the partial out of the dQ^T C-layout, a PAIR of D-tiles per store.
            # The C-layout alone hands a lane only 32 B of a q row per instruction -- half
            # of a 64 B request slot, doubling fabric traffic. A wave's G3_DT tiles are
            # adjacent and even-aligned, so the workspace's D axis is instead PERMUTED to
            # dperm = I*16 + kg*8 + p*4 + t for tile I+p (see `_dq_partial_ws`): a lane's 8
            # bf16 become contiguous and the 4 kg lanes of a row cover a full 64 B in ONE
            # dwordx4, with no LDS trip or barrier needed to get there.
            # The store stays CACHED: the partials are read back by the reduce, and a
            # non-temporal policy would lose the L2 write-combining the 64 B pairing sets up.

            _g3qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)

            def _g3_elem(i, j):
                """This store's element offset into the partial slot (see the D permutation)."""
                _g3t = _g3q0 + fx.Index(j * G3_SPL_STRIDE)
                _g3row = q_start + _g3_qrow(_g3t)
                if const_expr(poff is not None):
                    _g3row = _g3row + (_g3t >> fx.Index(1)) * (poff - fx.Index(BLOCK_Q // 2))
                _g3col = (_g3d0 + fx.Index(i)) * fx.Index(D_TILE) + kg * fx.Index(8)
                _g3qrow = _g3row * fx.Index(NUM_HEADS_Q) + _g3qh
                if const_expr(WSQ_ILV > 1):
                    _g3qrow = _g3qrow * fx.Index(WSQ_ILV) + kv_tile_idx % fx.Index(WSQ_ILV)
                return _g3qrow * fx.Index(HEAD_DIM) + _g3col

            def _g3_store(_g3p, i, j):
                buffer_ops.buffer_store(
                    _g3p.ir_value(),
                    wsq_rsrc,
                    _g3_elem(i, j) * fx.Index(2),
                    offset_is_bytes=True,
                )

            def _g3_a16(_g3p, i, j):
                """The store's own 16 B, added in as four packed-bf16 atomics. A store's lanes
                coalesce into one line write, but an atomic is a line RMW per lane group."""
                # Coalesced image: byte = blk*1024 + w*256 + lane*4 with blk = (qtile_g*Hq
                # + qh)*NPAIR + dpair. build_flash_attn_bwd_dqa16_module inverts exactly this.
                _qt = (q_start >> fx.Index(4)) + _g3q0 + fx.Index(j * G3_SPL_STRIDE)
                _blk = (_qt * fx.Index(NUM_HEADS_Q) + _g3qh) * fx.Index(DT // 2) + (
                    (_g3d0 + fx.Index(i)) >> fx.Index(1)
                )
                _a16 = ArithValue(_raw(_blk * fx.Index(1024) + lane * fx.Index(4))).index_cast(
                    fx.Int32.ir_type
                )
                _step = 256
                _pk = Vec(_g3p)
                # An sc0 bit here would silently drop most of the atomic updates.
                for _w in range_constexpr(4):
                    rocdl.raw_ptr_buffer_atomic_fadd(
                        _pk.shuffle(_pk, [_w]).bitcast(elem_dtype).ir_value(),
                        wsq16_rsrc,
                        _a16,
                        _step * _w,
                        0,
                    )

            def _g3_nat(_tv, i, j, lo=0, n=4):
                """Add this emission's 16 B into dQ at its own native SBHD address.

                C is [m=q][n=d] and SBHD puts consecutive q a whole B*Hq*D apart, so the
                dword index is a uniform soffset and every lane term folds into a voffset.
                lo/n restrict the call to a run of the four dQ rows (see G3_ST_W).
                """
                _t = _g3q0 + fx.Index(j * G3_SPL_STRIDE)
                _row = (
                    q_start
                    + ((_t >> fx.Index(1)) << fx.Index(5))
                    + ((_t & fx.Index(1)) << fx.Index(3))
                    + ((kg & fx.Index(1)) << fx.Index(4))
                    + ((kg >> fx.Index(1)) << fx.Index(2))
                )
                _e0 = (
                    ((_row * fx.Index(batch_size) + batch_idx) * fx.Index(NUM_HEADS_Q) + _g3qh)
                    * fx.Index(HEAD_DIM)
                    + ((_g3d0 + fx.Index(i)) >> fx.Index(1)) * fx.Index(32)
                    + lane16 * fx.Index(2)
                )
                _adr = ArithValue(_raw(_e0 * fx.Index(2))).index_cast(fx.Int32.ir_type)
                _rstep = batch_size * NUM_HEADS_Q * HEAD_DIM * 2
                for _w in range_constexpr(lo, lo + n):
                    rocdl.raw_ptr_buffer_atomic_fadd(
                        _tv.shuffle(_tv, [_w]).bitcast(elem_dtype).ir_value(),
                        wsq16_rsrc,
                        _adr,
                        _rstep * _w,
                        0,
                    )

            for _pi in range_constexpr(len(_dgs)):
                _dg = _dgs[_pi]
                _g3 = [[c_zero_v4f32 for _ in _qs] for _ in range_constexpr(len(_dg))]
                _ring = [_g3_frags(kk, _dg, _qs) for kk in range_constexpr(_gd)]
                if const_expr(pre is not None and _pi == 0):
                    # The handed-on GEMM2 d-tiles (see G2_HS): they read neither operand of
                    # this pass, so the ring's read burst retires under their MFMAs instead
                    # of at this pass's first one.
                    for _fn in pre:
                        _fn()
                    del pre[:]
                for _kk in range_constexpr(G3_KSTEPS):
                    _g3k, _g3s = _ring[_kk % _gd]
                    if const_expr(_kk + _gd < G3_KSTEPS):
                        _ring[_kk % _gd] = _g3_frags(_kk + _gd, _dg, _qs)
                    for i in range_constexpr(len(_dg)):
                        for jj in range_constexpr(len(_qs)):
                            if const_expr(A16_NATIVE):
                                # Same atom/shape/accumulation, A and B swapped: C is [m=q][n=d].
                                _g3[i][jj] = mfma_acc(_g3s[jj], _g3k[i], _g3[i][jj])
                            else:
                                _g3[i][jj] = mfma_acc(_g3k[i], _g3s[jj], _g3[i][jj])
                if const_expr(drain is not None and _pi == 0):
                    drain()
                for i2 in range_constexpr(len(_dg) // 2):
                    i = 2 * i2
                    for jj in range_constexpr(len(_qs)):
                        j = _qs[jj]
                        _gd0 = _dg[i]
                        if const_expr(A16_NATIVE):
                            # The pair holds the even and the odd d of one q row's 32-d group.
                            _ev, _od = Vec(_g3[i][jj]), Vec(_g3[i + 1][jj])
                            _tv = Vec(
                                bf16_trunc_pack_v8(
                                    [
                                        fx.Float32((_ev if w % 2 == 0 else _od)[w // 2])
                                        for w in range_constexpr(8)
                                    ]
                                )
                            ).bitcast(fx.Int32)
                            if const_expr(st_sink is None):
                                _g3_nat(_tv, _gd0, j)
                            elif const_expr(G3_ST_W):
                                for _w in range_constexpr(0, 4, G3_ST_W):
                                    st_sink.append(
                                        lambda p=_tv, _i=_gd0, _j=j, _l=_w: _g3_nat(p, _i, _j, _l, G3_ST_W)
                                    )
                            else:
                                st_sink.append(lambda p=_tv, _i=_gd0, _j=j: _g3_nat(p, _i, _j))
                            continue
                        _g3p = bf16_trunc_scored_v4(_g3[i][jj]).shuffle(
                            bf16_trunc_scored_v4(_g3[i + 1][jj]), [0, 1, 2, 3]
                        )
                        # Bound as a default below so a deferred store keeps its own emitter.
                        _st_fn = _g3_a16 if const_expr(WSQ_A16) else _g3_store
                        if const_expr(st_sink is None):
                            _st_fn(_g3p, _gd0, j)
                        else:
                            st_sink.append(lambda p=_g3p, _i=_gd0, _j=j, _f=_st_fn: _f(p, _i, _j))

        # HOIST_PIN: the pinned bases are functions of wave_id and lane only, invariant
        # over the whole q-loop. `_opaque_idx` stops LICM from hoisting the individual
        # read addresses, but it also re-emits the bases every head-step; emitting them
        # once ahead of the q-loop deletes those instructions at zero register cost.
        _pins = {}

        def _pin_bases():
            # One base per Q/dO ring slot: the slot offset is a whole-tile stride, far
            # above the swizzle's bit field, so each slot is just another pinned base.
            _pins["q"] = [_tr_base(fx.Index(s * LDS_TOTAL)) for s in range_constexpr(LDS_SLOTS)]
            _pins["do"] = [
                _tr_base(fx.Index(s * LDS_TOTAL + LDS_DO_BASE)) for s in range_constexpr(LDS_SLOTS)
            ]
            _g3d0, _g3q0 = _g3_wave_tiles()
            _pins["g3w"] = _g3s_wbase()
            _pins["g3k"] = _g3_kbase(_g3d0)
            _pins["g3s"] = _g3_sbase(_g3q0)

        if const_expr(HOIST_PIN):
            _pin_bases()

        # G3_KREG: GEMM3's A operand is the band's prescaled K tile, which no head-step
        # writes, so its whole fragment set can be read ONCE per band and kept live over
        # the q-loop. The extra live registers this costs are only affordable while the
        # dQ reduce still co-resides in what is left of the 512-dword pool (see
        # `_reduce_dq_partials`). The band prologue's LDS store of the tile needs its own
        # publish barrier here -- every other read of it sits behind a head-step's fence.
        _g3kt = None
        if const_expr(G3_KREG):
            rocdl.s_waitcnt(WAIT_LGKM)
            gpu.barrier()
            _g3kb = _pins["g3k"] if const_expr(HOIST_PIN) else _g3_kbase(_g3_wave_tiles()[0])
            _g3kt = [
                [_g3_tr(_g3kb, i, kk, G3_KROW_STRIDE) for i in range_constexpr(G3_KRT)]
                for kk in range_constexpr(G3_KSTEPS)
            ]

        H_ACCS = KV_HALVES * DT * NT
        dv_accs = [c_zero_v4f32 for _ in range_constexpr(H_ACCS)]
        dk_accs = [c_zero_v4f32 for _ in range_constexpr(H_ACCS)]

        # Bottom-right causal: first query attending this kv-tile = max(0, kv_start-offset).
        # A band group's rows are square-causal against q = local row + lift (see _kv_lift).
        if const_expr(BAND_LIFT):
            _kv_first_q = kv_start + _kv_lift
        else:
            _kv_first_q = ArithValue(kv_start >= causal_offset).select(kv_start - causal_offset, fx.Index(0))
        if const_expr(QSP_ABS):
            _qsp_ph = (_kv_first_q // fx.Index(BLOCK_Q)) % fx.Index(Q_SPLIT)
            _q_loop_start = _kv_first_q + (
                (split_idx + fx.Index(Q_SPLIT) - _qsp_ph) % fx.Index(Q_SPLIT)
            ) * fx.Index(BLOCK_Q)
        else:
            _q_loop_start = _kv_first_q + split_idx * fx.Index(BLOCK_Q)
        _kv_end = kv_start + fx.Index(BLOCK_KV)
        _kv_end_c = ArithValue(_kv_end < seq_len_k_v).select(_kv_end, seq_len_k_v)
        _step = Q_SPLIT * BLOCK_Q
        if const_expr(BAND_LIFT):
            _masked_upper = _kv_end_c + _kv_lift
        else:
            _masked_upper = ArithValue(_kv_end_c >= causal_offset).select(
                _kv_end_c - causal_offset, fx.Index(0)
            )
        # Masked q-blocks this split visits = ceil((_masked_upper - _q_loop_start)/_step): the
        # masked band is BLOCK_KV wide, so for q_split=1 (_step=BLOCK_Q < band) it spans more
        # than one q-block and a plain "+_step" would reprocess a diagonal block unmasked.
        # for every q_split and reduces to the old value when the band is one block wide.
        _masked_span = ArithValue(_masked_upper > _q_loop_start).select(
            _masked_upper - _q_loop_start, fx.Index(0)
        )
        _unmask_start = _q_loop_start + ((_masked_span + fx.Index(_step - 1)) // fx.Index(_step)) * fx.Index(
            _step
        )
        if const_expr(QDESC):
            _u_span = ArithValue(seq_len_q_v > _unmask_start).select(seq_len_q_v - _unmask_start, fx.Index(0))
            _u_trips = (_u_span + fx.Index(_step - 1)) // fx.Index(_step)
            _u_nb = fx.Index(ArithValue(_u_trips > fx.Index(0)).select(_u_trips, fx.Index(1)))
            _u_top = _unmask_start + (_u_nb - fx.Index(1)) * fx.Index(_step)
            _rot = kv_band_idx % fx.Index(QDESC_R)

            def _desc_q(trip):
                return _u_top - ((trip + _rot) % _u_nb) * fx.Index(_step)

        # The GQA head axis is unrolled INSIDE each q_start body so head h+1's GEMM1/exp2 is
        # emitted in the same straight-line block as head h's GEMM2 and schedules into its
        # MFMA shadow; accumulating dv/dk across heads is a pure reassociation (det-neutral).
        ld_lds = SmemPtr(base_ptr, ld_off, fx.Float32.ir_type, shape=(LD_ELEMS,)).get()
        # Thread t owns LD_VEC consecutive q of one GQA head.
        _ld_tid = tid if const_expr(LD_ACTIVE == BLOCK_SIZE) else (tid % fx.Index(LD_ACTIVE))
        _ld_head = _ld_tid // fx.Index(LD_THREADS_PER_HEAD)
        _ld_q = (tid % fx.Index(LD_THREADS_PER_HEAD)) * fx.Index(LD_VEC)

        def _stage_ld_issue(q_start, poff=None):
            # Issued BEFORE the Q/dO DMA so both HBM streams are in flight together;
            # the LDS commit lands after the DMA, so its vmcnt wait does not serialise
            # them (gfx950 has no vmcnt subset wait, but the counter is in-order).
            if const_expr(poff is not None):
                # Second half-tile: same source shift as the Q/dO DMA (see _dma_bases).
                q_start = q_start + ArithValue(_ld_q >= fx.Index(BLOCK_Q // 2)).select(
                    poff - fx.Index(BLOCK_Q // 2), fx.Index(0)
                )
            if const_expr(varlen):
                # Packed [total_q,Hq]: consecutive q for a fixed head are stride-NUM_HEADS_Q apart, so gather scalars (uniform head-major loads a single vec below).
                _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + _ld_head
                _q0 = q_start + _ld_q
                return [
                    Vec.from_elements(
                        [
                            fx.Float32(
                                buffer_ops.buffer_load(
                                    rsrc,
                                    (_q0 + fx.Index(j)) * fx.Index(NUM_HEADS_Q) + _qh,
                                    vec_width=1,
                                    dtype=fx.Float32,
                                )
                            )
                            for j in range_constexpr(_o, _o + _c)
                        ],
                        fx.Float32,
                    ).ir_value()
                    for rsrc in (delta_rsrc, lse_rsrc)
                    for _o, _c in LD_CHUNKS
                ]
            _g = (kv_head_idx * fx.Index(GQA_GROUP_SIZE) + _ld_head) * seq_len_q_v + q_start + _ld_q
            _v = [
                buffer_ops.buffer_load(rsrc, _g + fx.Index(_o), vec_width=_c, dtype=fx.Float32)
                for rsrc in (delta_rsrc, lse_rsrc)
                for _o, _c in LD_CHUNKS
            ]
            if const_expr(LD_VEC == 1):
                # An 8-wave group leaves one element per thread; vec_width=1 lowers to a
                # scalar, and the LDS commit below stores vectors.
                _v = [Vec.from_elements([fx.Float32(x)], fx.Float32).ir_value() for x in _v]
            return _v

        def _stage_ld_commit(vals):
            _lds_i = _ld_head * fx.Index(LD_HEAD_ELEMS) + _ld_q
            for arr in range_constexpr(2):
                for i, (_o, _c) in enumerate(LD_CHUNKS):
                    _ldv = Vec(vals[arr * len(LD_CHUNKS) + i])
                    if const_expr(arr == 1):
                        # K2 v0: the score accumulator starts from the kept -(m + log2 l) DIVIDED by
                        # the scale, so that (init + q . k) * scale is the score minus the log-sum-exp.
                        _ldv = _ldv * Vec.filled(_c, 1.0 / (sm_scale * _LOG2E), fx.Float32)
                    _ldv.store(
                        ld_lds, [fx.Index(arr * LD_ARR_ELEMS + _o) + _lds_i]
                    )

        def _ld_read(head_local, mt, arr, qoff=None):
            # v4f32 at q = head's q-block + mt*M_TILE + kg*4 (+t), matching the GEMM1
            # accumulator C layout; lane16 is absent -> a 16-way LDS broadcast.
            # arr=0 -> -delta (GEMM1b init), arr=1 -> prescaled lse (GEMM1a init/masked add).
            # qoff (FQ_PAIR half-step) selects the tile half this wave is running.
            _i = fx.Index(arr * LD_ARR_ELEMS + head_local * LD_HEAD_ELEMS + mt * M_TILE) + kg * fx.Index(4)
            if const_expr(qoff is not None):
                _i = _i + qoff
            return Vec.load(v4f32_type, ld_lds, [_i]).ir_value()

        def _dma_head(head_local, bases):
            """Issue (no wait) the Q/dO DMA for head_local into its LDS slot."""
            sl = head_local % LDS_SLOTS
            _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)
            if const_expr(DMA_SHARED_PTR):
                coop_dma_tile(q_rsrc, sl * LDS_TOTAL * 2, bases, _qh)
                coop_dma_tile(do_rsrc, (sl * LDS_TOTAL + LDS_DO_BASE) * 2, bases, _qh)
            else:
                coop_dma_tile(q_rsrc, q_lds_ptrs[sl], bases, _qh)
                coop_dma_tile(do_rsrc, do_lds_ptrs[sl], bases, _qh)

        def _qdo_src_elem(q_start, head_local, d, poff=None):
            """Element index of this thread's 16 B slice of copy batch d, DMA lane mapping.

            Mirrors _dma_bases exactly, so the LDS image -- and therefore every reader and
            the kernel's output -- is unchanged; only the transport differs. poff pairs the
            tile's two half-tiles from non-adjacent q offsets, as _dma_bases does.
            """
            if const_expr(poff is not None and d >= NUM_DMA_Q // 2):
                q_start = q_start + poff - fx.Index(BLOCK_Q // 2)
            _blk = tid // fx.Index(16) + fx.Index(d * ROWS_PER_DMA_BATCH)
            if const_expr(PACK_2ROW):
                _row = (
                    fx.Index(8) * (_blk >> fx.Index(2))
                    + (_blk & fx.Index(3))
                    + ((tid % fx.Index(16)) // fx.Index(8)) * fx.Index(4)
                )
            else:
                _row = _blk
            _col = ((tid % fx.Index(16)) * fx.Index(8)) ^ ((_row & fx.Index(7)) << fx.Index(4))
            _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)
            return global_idx_q(q_start + _row, _col, _qh)

        def _qdo_issue(q_start, head_local, poff=None):
            """Issue (no wait) head_local's Q/dO tile pair into VGPRs."""
            return [
                buffer_ops.buffer_load(
                    rsrc, _qdo_src_elem(q_start, head_local, d, poff), vec_width=8, dtype=elem_dtype
                )
                for d in range_constexpr(NUM_DMA_Q)
                for rsrc in (q_rsrc, do_rsrc)
            ]

        def _qdo_commit(vals, slot):
            """Publish a prefetched Q/dO tile pair into the LDS slot."""
            for d in range_constexpr(NUM_DMA_Q):
                _i = slot + fx.Index(d * (DMA_BATCH_BYTES // 2)) + tid * fx.Index(8)
                # K2 v0: the query is staged AS HANDED (the seed's host scales it and rounds it to bf16):
                # the scale is applied to the f32 score products (c_k2_scale).
                Vec(vals[2 * d]).store(lds, [_i])
                Vec(vals[2 * d + 1]).store(lds, [fx.Index(LDS_DO_BASE) + _i])

        def _vgpr_load_head(head_local, q_start):
            """VGPR-staged fallback for _dma_head (ENABLE_DMA off)."""
            sl = fx.Index((head_local % LDS_SLOTS) * LDS_TOTAL)
            _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)
            _coop_load(q_ptr, sl, q_start, _qh)
            _coop_load(do_ptr, sl + fx.Index(LDS_DO_BASE), q_start, _qh)

        def _head_step_lds(
            q_start,
            apply_mask,
            head_local,
            dv_cur,
            dk_cur,
            bases=None,
            stage_heads=None,
            mid_pf=None,
            qdo=None,
            ldv=None,
            poff=None,
            half=False,
            hsel=None,
            nq=None,
            st_io=None,
            g3_prev=None,
        ):
            # The next head's Q/dO fetch: the earlier it is issued the more of this step
            # covers it, and the longer its 16 B per tensor stay live over the body's
            # register peak (GEMM2's accumulators). QPF_AT picks that trade.
            # [0] = Q/dO for the next head-step, [1] = (-delta, lse) for the next q-block.
            _qdo_next = [None, None]

            def _qdo_pf(at=0):
                if const_expr(not Q_PREF or at != QPF_AT):
                    return
                if const_expr(head_local + 1 < GQA_GROUP_SIZE):
                    _qdo_next[0] = _qdo_issue(q_start, head_local + 1, poff)
                elif const_expr(PF_QB):
                    # Same issue point, next q-block's head 0. Rows past the sequence end
                    # are clamped by the slice's num_records (they read 0 and the block
                    # they belong to never runs), so the tail iteration needs no guard.
                    _nq = q_start + fx.Index(_step) if nq is None else nq
                    _qdo_next[0] = _qdo_issue(_nq, 0)
                    _qdo_next[1] = _stage_ld_issue(_nq)

            q_start_i32 = fx.Int32(q_start)
            kg_off_i32 = fx.Int32(kg) * fx.Int32(4)
            _slot_lds = fx.Index((head_local % LDS_SLOTS) * LDS_TOTAL)
            q_lds = _slot_lds
            # FQ_PAIR: the paired trip's second half-tile holds rows q_start + poff instead
            # of the contiguous q_start + BLOCK_Q/2, and each wave runs only its own half,
            # so the LDS base, (-delta, lse) rows and mask q index all shift accordingly.
            _pk_list = [0] if const_expr(half) else list(range_constexpr(PV_K_STEPS))
            _hq = None
            _hs = None
            if const_expr(half):
                _hs = wave_id if const_expr(hsel is None) else hsel
                _hq = _hs * fx.Index(BLOCK_Q // 2)
                q_lds = q_lds + _hs * fx.Index(FQ_PAIR_HALF)
            do_lds = q_lds + fx.Index(LDS_DO_BASE)

            def _ld_rd(mt, arr):
                return _ld_read(head_local, mt, arr, _hq)

            def _q_slot_i32(mt):
                if const_expr(half):
                    return q_start_i32 + fx.Int32(_hs * poff) + fx.Int32(mt * M_TILE)
                _o = fx.Int32(mt * M_TILE)
                if const_expr(poff is not None and mt >= MT // 2):
                    _o = _o + fx.Int32(poff) - fx.Int32(BLOCK_Q // 2)
                return q_start_i32 + _o

            if const_expr(Q_PREF):
                # qdo already holds this head's tile, fetched one head-step ago. The
                # ds_write is the only point that waits on it, and the next head's fetch
                # is issued right after so it gets this whole step as its shadow.
                _ldv = None
                if const_expr(head_local == 0):
                    _ldv = ldv if const_expr(PF_QB) else _stage_ld_issue(q_start, poff)
                if const_expr(HS_WAR_BAR):
                    gpu.barrier()  # WAR: the previous head's GEMM2 still read this slot
                # Under QDO_TAIL only head 0 publishes here; every later head's tile was
                # committed at the end of the previous head-step and published by that
                # step's dS barrier.
                if const_expr(not QDO_TAIL or head_local == 0):
                    _qdo_commit(qdo, _slot_lds)
                    qdo = None
                    _qdo_pf(0)
                    if const_expr(head_local == 0):
                        _stage_ld_commit(_ldv)
                    rocdl.s_waitcnt(WAIT_LGKM)  # retire ds_writes; the loads stay in flight
                    gpu.barrier()  # Q/dO + ld_lds commit visible before GEMM1 reads
                else:
                    _qdo_pf(0)
            elif const_expr(PF_RING):
                pass  # the rendezvous sits inside the GEMM2 loop below
            elif const_expr(stage_heads is not None):
                # Group leader: stage this group's whole set of Q/dO tiles in one shot.
                # The rendezvous (WAR barrier + drain + publish barrier) is then paid once
                # per DMA_GRP heads instead of per head, and the group's tiles are in flight
                # together so their HBM latencies overlap instead of serialising. Followers
                # read an already-published slot and need no fence at all.
                # (-delta, lse) for the whole GQA group rides head 0's barrier pair;
                # heads 1..7 re-read straight from LDS.
                _ldv = None
                if const_expr(head_local == 0):
                    _ldv = _stage_ld_issue(q_start, poff)
                _shadow = G3_SHADOW and head_local > 0
                if const_expr(_shadow):
                    # The barrier below now publishes the dS tile GEMM3 is about to read,
                    # so the write side has to retire first; the same wait also fences the
                    # slot's last GEMM2 reads against the DMA that overwrites it.
                    rocdl.s_waitcnt(WAIT_LGKM)
                gpu.barrier()  # WAR: the slots this group overwrites were read last group
                if const_expr(ENABLE_DMA):
                    for _sh in stage_heads:
                        _dma_head(_sh, bases)
                    if const_expr(head_local == 0):
                        _stage_ld_commit(_ldv)

                    def _rdv_drain():
                        rocdl.s_waitcnt(0)

                    if const_expr(_shadow):
                        _gemm3(
                            q_start,
                            head_local - 1,
                            (head_local - 1) % G3S_SLOTS,
                            _rdv_drain,
                            poff=poff,
                        )
                    else:
                        _rdv_drain()
                else:
                    for _sh in stage_heads:
                        _vgpr_load_head(_sh, q_start)
                    if const_expr(head_local == 0):
                        _stage_ld_commit(_ldv)
                gpu.barrier()  # DMA + ld_lds commit visible before GEMM1 reads

            # The previous head-step's dQ stores, if it handed them over (see G3_ST_HS).
            _g3_pend = list(st_io) if const_expr(G3_ST_HS and st_io is not None) else []
            if const_expr(G3_ST_HS and st_io is not None):
                del st_io[:]
            _g3_call = []

            def _hs_hook(pos):
                """A phase boundary of this head-step, numbered in program order."""
                if const_expr(G3_AT == pos and len(_g3_call) > 0):
                    _g3_call.pop()()
                if const_expr(G3_ST_AT >= 0 and pos >= G3_ST_AT):
                    _hs_flush(G3_ST_N)

            def _hs_flush(n=None):
                """Issue up to n of the handed-on dQ stores, or all of them."""
                _n = len(_g3_pend) if n is None else min(n, len(_g3_pend))
                for _i in range_constexpr(_n):
                    _g3_pend[_i]()
                del _g3_pend[:_n]

            def _hs_drain():
                # Whatever the hooks did not take still has to issue in this head-step.
                if const_expr(len(_g3_call) > 0):
                    _g3_call.pop()()
                _hs_flush()

            # At head 0 the predecessor is the LAST head of the PREVIOUS trip (see G3_QCARRY);
            # its slot is the other one, so the same two-slot argument holds across the trip.
            _g3_h = const_expr((head_local - 1) % GQA_GROUP_SIZE)
            _g3_q = g3_prev if const_expr(head_local == 0) else q_start
            if const_expr(G3_DEFER and not G3_SHADOW and (head_local > 0 or g3_prev is not None)):
                # The PREVIOUS head's dQ, emitted at the TOP of this head-step. Its dS tile
                # was published by the staging pair above, so GEMM3 needs no fence of its
                # own, and the same pair one step later fences the read against the head
                # that reuses the slot. Positioned here for two reasons: the dQ partial
                # stores get a whole GEMM1+GEMM2 of slack before the next drain retires
                # them (gfx950 shares one vmcnt between loads and stores), and GEMM3's ring
                # and accumulators die before GEMM1a's fragments go live, so the two
                # register peaks no longer add -- which is what pays for the ring depth.
                _g3_call.append(
                    lambda _q=_g3_q, _h=_g3_h: _gemm3(
                        _q,
                        _h,
                        const_expr(_h % G3S_SLOTS),
                        st_sink=_g3_pend if const_expr(G3_ST_AT >= 0) else None,
                    )
                )
                if const_expr(G3_SB & 1):
                    rocdl.sched_barrier(0)
                _hs_hook(0)
                if const_expr(G3_SB & 2):
                    rocdl.sched_barrier(0)

            _qdo_pf(1)

            # GEMM1a/exp2/GEMM1b/dS/pack per q-HALF (one pks = two mt packing into one
            # GEMM2 K=32 step): processing 2 of the MT q-tiles at a time halves the live
            # S/dP/P/dS transient that pinned dkdv at spill, so the kernel fits spill-free.
            # lse/-delta are pulled from LDS at their use points (only the 2 v4f32 this
            # half consumes are ever live). Pure re-ordering -> bit-identical, det-neutral.
            p_pack = [[[None] * NT for _ in range_constexpr(PV_K_STEPS)] for _ in range_constexpr(KV_HALVES)]
            ds_pack = [[[None] * NT for _ in range_constexpr(PV_K_STEPS)] for _ in range_constexpr(KV_HALVES)]
            _g2_fill_q = []  # dS pack + publish blocks parked for GEMM2 (see G2_FILL)
            _g2_hs_q = []  # GEMM2 d-tiles parked for the dQ pass (see G2_HS)
            _H = [0]
            if const_expr(HOIST_PIN):
                _g3wb = _pins["g3w"]
            else:
                _g3wb = _g3s_wbase()

            def _flat_accs():
                _h = _H[0]
                return [dv_cur[_h][dt][nt] for dt in range_constexpr(DT) for nt in range_constexpr(NT)] + [
                    dk_cur[_h][dt][nt] for dt in range_constexpr(DT) for nt in range_constexpr(NT)
                ]

            def _set_accs(vals):
                _h = _H[0]
                for dt in range_constexpr(DT):
                    for nt in range_constexpr(NT):
                        dv_cur[_h][dt][nt] = vals[dt * NT + nt]
                        dk_cur[_h][dt][nt] = vals[DT * NT + dt * NT + nt]

            def _gemm2(pk_list, do_ring, q_ring, carry_rdv, a_pf=None, tail_sink=None, hs=None):
                """GEMM2a dV^T += dO_tr @ P ; GEMM2b dK^T += Q_tr @ dS over the DT d-tiles.

                pk_list selects which q-halves this pass consumes; a depth-g2d dt prefetch
                ring issues dt+g2d's transpose-reads before dt's MFMAs so the ds_read_tr16
                LDS latency hides in the MFMA shadow. g2d=1 -> depth-1 baseline.

                hs selects the kv halves whose packs this pass consumes, each against its
                own accumulator set and in ascending order -> bit-identical (see G2_KVFUSE).
                The parked dS blocks land on the first d-tile, as one run or woven through
                its MFMAs (see G2_FILL, G2_WEAVE); tail_sink takes the last d-tiles' MFMA
                groups instead of emitting them here (see G2_HS).
                """
                _nk = len(pk_list)
                _hl = [_H[0]] if const_expr(hs is None) else list(hs)
                # PF_RING rendezvous, parked on the LAST GEMM2 step rather than at the head
                # boundary: by here the head has issued every read of its own slot (the
                # transpose-read ring runs g2d ahead and stops at DT-1-g2d), so the drain
                # retires them and the slot it refills is free. An earlier dt is not legal
                # (its reads are still to come) and hoisting the last dt's reads instead to
                # move the rendezvous off DT-1 loses, since their live range then crosses
                # it on an already-full register file.
                _dvh, _dkh = dv_cur[_hl[0]], dk_cur[_hl[0]]
                _mid_dt = (DT - 1) if const_expr(carry_rdv) else -1
                _n_out = 2  # sched-hint scale: 1 op-stream per output (dV + dK)

                def _rendezvous():
                    rocdl.s_setprio(0)
                    rocdl.s_waitcnt(0)
                    gpu.barrier()
                    for _sh in mid_pf:
                        _dma_head(_sh, bases)
                    rocdl.s_setprio(1)

                def _mfma_grp(dt, tr, accs, packs, mfma_fn, tail=None):
                    """One d-tile's MFMA group for one output, over the kv halves in hs."""
                    for _h in _hl:
                        _ah, _ph = accs[_h], packs[_h]
                        for i in range_constexpr(_nk):
                            for nt in range_constexpr(NT):
                                if const_expr(_ph[pk_list[i]][nt] is None):
                                    continue  # zero pack (see MASK_ALIGN)
                                _ah[dt][nt] = mfma_fn(tr[i], _ph[pk_list[i]][nt], _ah[dt][nt])
                    if const_expr(tail is not None):
                        tail()

                def _rd_hints():
                    # Grouping the whole read set ahead of the run loses (the burst blocks MFMA issue) and
                    # dropping the hints is worse still, so the pair is load-bearing. One group per read keeps
                    # the fused halves' shared read as the drip granularity.
                    _hn = sum(
                        1
                        for _i in range_constexpr(_nk)
                        for _n in range_constexpr(NT)
                        if p_pack[_hl[0]][pk_list[_i]][_n] is not None
                    )
                    for _ in range_constexpr(_n_out * _hn):
                        rocdl.sched_mfma(2 * len(_hl))  # K2 v0: two matrix instructions a pack
                        rocdl.sched_dsrd(1)

                # The priority pair de-phases a SIMD's two waves so the sibling's exp chain drifts into this
                # MFMA run instead of contending with it, and it bounds a scheduling region: dropping it
                # merges GEMM2 into its neighbours and doubles the head-step's full LDS drains.
                rocdl.s_setprio(1)
                for dt in range_constexpr(DT):
                    if const_expr(dt == _mid_dt):
                        _rendezvous()
                    if const_expr(dt == 1 and pk_list[-1] == _pk_list[-1]):
                        _qdo_pf(3)
                    if const_expr(dt == G1_PF_AT and a_pf is not None):
                        a_pf()
                    _slot = dt % g2d
                    do_tr = do_ring[_slot]
                    q_tr = q_ring[_slot]
                    _rd_next = dt + g2d < DT
                    if const_expr(_rd_next):
                        do_tr_n = [
                            _read_tr(do_lds, dt + g2d, pk_list[i], _do_trb) for i in range_constexpr(_nk)
                        ]

                    if const_expr(DV_PIN):
                        # NT>=3 pins the packs' liveness hard enough that the RA sinks the
                        # pack next to the MFMA that reads it as SrcB. Pinning the dV group
                        # live past its MFMAs blocks that sinking, which reduces spill even
                        # now that the scored pack makes the sink itself legal. Naming fewer
                        # than all four elements of each tuple saves v_accvgpr reads but
                        # measures neutral, so all four stay; the pin is dV-only (dK regresses).
                        def _dv_pin(dt=dt):
                            _keepalive_v4([_dvh[dt][nt] for nt in range_constexpr(NT)])
                    else:
                        _dv_pin = None

                    def _read_q_next(dt=dt):
                        return [_read_tr(q_lds, dt + g2d, pk_list[i], _q_trb) for i in range_constexpr(_nk)]

                    # The parked dS blocks (see G2_FILL) belong to the first d-tile: they
                    # must precede the dK group that reads their packs, and everything
                    # after this step is cover for their LDS writes.
                    _fill = _g2_fill_q if const_expr(dt == 0) else []

                    def _dt_mfma(dt=dt, do_tr=do_tr, q_tr=q_tr, _dv_pin=_dv_pin):
                        """This d-tile's two MFMA groups, for a caller that re-times them."""
                        _mfma_grp(dt, do_tr, dv_cur, p_pack, mfma_dv, _dv_pin)
                        _mfma_grp(dt, q_tr, dk_cur, ds_pack, mfma_dk)

                    if const_expr(tail_sink is not None and dt >= DT - G2_HS):
                        if const_expr(_rd_next):
                            q_tr_n = _read_q_next()
                        tail_sink.append(_dt_mfma)
                    elif const_expr(G2_WEAVE and len(_fill) > 0):
                        if const_expr(_rd_next):
                            q_tr_n = _read_q_next()
                        _pk, _pw, _dw = pk_list[0], p_pack[_hl[0]], ds_pack[_hl[0]]
                        for nt in range_constexpr(NT):
                            if const_expr(nt):
                                # Emission order alone does not survive: the scheduler pulls every dS block into one run
                                # whatever order they are written in. Fencing the tiles off each other pins the split;
                                # letting MFMA cross keeps the run free to close ranks.
                                rocdl.sched_barrier(_SB_MFMA_ONLY)
                            if const_expr(_pw[_pk][nt] is not None):
                                _dvh[dt][nt] = mfma_dv(do_tr[0], _pw[_pk][nt], _dvh[dt][nt])
                            _fill[nt]()
                            if const_expr(_dw[_pk][nt] is not None):
                                _dkh[dt][nt] = mfma_dk(q_tr[0], _dw[_pk][nt], _dkh[dt][nt])
                        if const_expr(_dv_pin is not None):
                            _dv_pin()
                    else:
                        _mfma_grp(dt, do_tr, dv_cur, p_pack, mfma_dv, _dv_pin)
                        for _fb in _fill:
                            _fb()
                        if const_expr(_rd_next):
                            q_tr_n = _read_q_next()
                        _mfma_grp(dt, q_tr, dk_cur, ds_pack, mfma_dk)
                    del _fill[:]
                    if const_expr(G3_ST_G2):
                        # One handed-on dQ store per d-tile (see G3_ST_G2): it issues
                        # between this step's dK group and the next step's dV group.
                        _hs_flush(1)
                    if const_expr(_rd_next):
                        _rd_hints()
                        do_ring[_slot] = do_tr_n
                        q_ring[_slot] = q_tr_n
                rocdl.s_setprio(0)

            if const_expr(HOIST_PIN):
                _slot_pin = const_expr(head_local % LDS_SLOTS)
                _q_trb, _do_trb = _pins["q"][_slot_pin], _pins["do"][_slot_pin]
                if const_expr(half):
                    _q_trb = _q_trb + _hs * fx.Index(FQ_PAIR_HALF)
                    _do_trb = _do_trb + _hs * fx.Index(FQ_PAIR_HALF)
            else:
                _q_trb = _tr_base(q_lds) if const_expr(TR_PIN) else None
                _do_trb = _tr_base(do_lds) if const_expr(TR_PIN) else None
            _q_apin = _a_pin(q_lds) if const_expr(A_PIN) else None
            _do_apin = _a_pin(do_lds) if const_expr(A_PIN) else None

            def _gemm_dp(half, drop=None, a_pre=None, inits=None):
                return _gemm_qk(
                    do_lds,
                    v_b_packs[_H[0]],
                    inits={mt: _ld_rd(mt, 0) for mt in half} if const_expr(inits is None) else inits,
                    mts=half,
                    pin=_do_apin,
                    drop=drop,
                    a_pre=a_pre,
                )

            def _read_a_half(half):
                """A q-half's Q and dO A fragments, read ahead of its GEMM1 (see G1_PF)."""
                return (_read_a(q_lds, half, _q_apin), _read_a(do_lds, half, _do_apin))

            def _half_gemm1(half, cls, a_pre=None, i_pre=None):
                """The MFMA-only front of a q-half: S = Q@K^T and, fused, dP = dO@V^T.

                dP does not depend on P, so at D128 it is issued FIRST: its MFMA run then
                covers the quarter-rate exp2 chain that GEMM1a's accumulators feed, instead
                of trailing it. D128 is occ=1 (no sibling wave to hide the exps) and PMC puts
                it at MFMA 51% / VALU 29%, so that overlap is worth having. The split D64
                body runs at occ=2 and keeps the legacy order -> byte-identical. The FUSED
                body is occ=2 as well but all 8 waves are barrier-locked into the same
                head-step, so the siblings reach their exp chain together and cover nothing
                for each other -- it takes the D128 order (arithmetic unchanged either way).
                Pipelining the dS/pack block that follows against MFMA is a measured loss in
                both directions: splitting dP per kv 16-tile so each tile's VALU trails the
                next tile's MFMAs costs 4.0% (two accumulator chains cannot cover an MFMA's
                result latency), and deferring a whole half's block into the next half's
                GEMM1a costs 0.9% (its P/dP stay live across those 24 MFMAs).
                """
                if const_expr(EXP_IGLP):
                    # One call per q-half: the region's MFMA -> exp chain is per half, and
                    # two calls is where the register outcome lands right (see EXP_IGLP).
                    rocdl.iglp_opt(IGLP_EXP_INTERLEAVE)

                def _drop(mt, nt):
                    return cls(mt, nt) == 2

                _st = _gemm_qk(
                    q_lds,
                    k_b_packs[_H[0]],
                    inits={mt: _ld_rd(mt, 1) for mt in half} if const_expr(i_pre is None) else i_pre[0],
                    mts=half,
                    pin=_q_apin,
                    drop=_drop,
                    a_pre=None if const_expr(a_pre is None) else a_pre[0],
                )
                _dpt = _gemm_dp(
                    half,
                    _drop,
                    None if const_expr(a_pre is None) else a_pre[1],
                    None if const_expr(i_pre is None) else i_pre[1],
                )
                # Extending the GEMM2 s_setprio(1) pair over this run too (so a SIMD's two
                # waves also de-phase across GEMM1) is 7/11 then 6/11 = noise, even though it
                # halves the hazard nops (198 -> 102): the pair only pays where one wave has
                # an MFMA run its sibling does not, which is GEMM2 and the carriers' GEMM3.
                return _st, _dpt

            # Only the masked tiles consult it (see _mask_lanes), so an interior q block does
            # not pay for the chain.
            if const_expr(WIN_DIST and apply_mask):
                _wdist = [
                    kv_row_i32_of(0, _h)
                    - _q_slot_i32(0)
                    - kg_off_i32
                    - causal_off_i32
                    + fx.Int32(window_left)
                    for _h in range_constexpr(KV_HALVES)
                ]

            def _mask_lanes(mt, nt, t, words):
                """K2 v0, written new: the top-k sparsity mask, replacing the seed's position (causal, window) compares.

                Lanes of one score accumulator element that must NOT contribute: element (query row q, key j)
                exists iff bit (j mod 32) of word (j div 32) of row q of the bit mask is set. A wave owns 32
                consecutive keys starting at a multiple of 32, so ONE mask word per query row covers both of
                its key tiles; a lane's key is nt * 16 + lane16 within that word. The lane loads the word of
                each of its query rows (q = the q tile's first row + kg * 4 + t) once per half, into `words`.
                The mask is causal by construction (the mask build sets no bit above the diagonal)."""
                assert KV_HALVES == 1 and ROWS_PER_WAVE_KV == 32 and BLOCK_KV % 32 == 0
                key = (mt, t)
                if const_expr(key not in words):
                    q_slot = _q_slot_i32(mt) + kg_off_i32 + fx.Int32(t)
                    w_idx = q_slot * fx.Int32(mask_words_per_row) + fx.Int32(kv_row_wave // fx.Index(32))
                    words[key] = fx.Int32(buffer_ops.buffer_load(mask_rsrc, w_idx, vec_width=1, dtype=fx.Int32))
                bit = fx.Int32(arith.shli(_raw(fx.Int32(1 << (nt * N_TILE))), _raw(fx.Int32(lane16))))
                return ArithValue((words[key] & bit) == fx.Int32(0))

            def _half_soft(pks, half, s_tiles, dp_tiles, cls, prime=True):
                """softmax -> dS -> bf16 pack (-> dS publish) for one q-half.

                Returns the GEMM2 transpose-read ring this half primed, or None; under
                G2_KVFUSE only the last kv half primes it, since both read the same tiles.
                """
                ma, mb = half
                _h0 = const_expr(_H[0])
                _pw, _dw = p_pack[_h0], ds_pack[_h0]
                P = [[None] * NT for _ in range_constexpr(MT)]
                _mw = {}  # K2 v0: this half's mask words, one per (q tile, t); local to this region
                for mt in half:
                    for nt in range_constexpr(NT):
                        if const_expr(cls(mt, nt) == 2):
                            continue  # P == 0: no exp2, no dS, no pack (see MASK_ALIGN)
                        s_v = Vec(s_tiles[mt][nt])
                        if const_expr(True):  # K2 v0: the bit mask stands at EVERY live element (class 0 too)
                            P[mt][nt] = [
                                _vexp_intrin(
                                    _mask_lanes(mt, nt, t, _mw).select(c_neg_inf, _fmul(fx.Float32(s_v[t]), c_k2_scale))
                                )
                                for t in range_constexpr(4)
                            ]
                        else:
                            P[mt][nt] = [_vexp_intrin(_fmul(fx.Float32(s_v[t]), c_k2_scale)) for t in range_constexpr(4)]

                # Hoist the first g2d dt's GEMM2 transpose-reads into the LAST half's
                # dS/pack shadow: the ds_read_tr16 LDS latency overlaps that VALU block
                # instead of exposing at GEMM2's first MFMA. dV reads dO_tr, dK reads Q_tr.
                _pk_seg = [pks] if const_expr(G2_HALF) else list(_pk_list)
                _rings = None
                if const_expr(prime and (G2_HALF or pks == _pk_list[-1])):
                    _rings = (
                        [
                            [_read_tr(do_lds, _d, _p, _do_trb) for _p in _pk_seg]
                            for _d in range_constexpr(g2d)
                        ],
                        [[_read_tr(q_lds, _d, _p, _q_trb) for _p in _pk_seg] for _d in range_constexpr(g2d)],
                    )

                for nt in range_constexpr(NT):
                    if const_expr(P[ma][nt] is None and P[mb][nt] is None):
                        # GEMM3 contracts the WHOLE band: a skipped zero pack still publishes zeros.
                        _pw[pks][nt] = None
                        _dw[pks][nt] = None
                        _scale, _ds = None, None
                    else:
                        _z4 = [c_zero_f for _ in range_constexpr(4)]

                        def _scale(nt=nt, _z4=_z4):
                            """dS = P * dP for kv tile nt."""
                            return [
                                [_fmul(P[mt][nt][t], Vec(dp_tiles[mt][nt])[t]) for t in range_constexpr(4)]
                                if const_expr(P[mt][nt] is not None)
                                else _z4
                                for mt in half
                            ]

                        # Woven, the product issues next to the pack that consumes it, one
                        # kv tile at a time (see G2_WEAVE); left here the allocator sinks it
                        # to the same place on its own, but as one undivided block.
                        _ds = None if const_expr(G2_WEAVE) else _scale()
                        _pw[pks][nt] = _k2_pack2(  # K2 v0: two terms
                            (P[ma][nt] if const_expr(P[ma][nt] is not None) else _z4)
                            + (P[mb][nt] if const_expr(P[mb][nt] is not None) else _z4)
                        )

                    def _publish(nt=nt, _scale=_scale, _ds=_ds):
                        """Scale, pack and publish kv tile nt's dS as [kv][qp] for GEMM3.

                        The v8 pack is q = {ma,mb}*16 + kg*4 + t of ONE kv row, which the qp
                        permutation lays out as ONE 8-wide run -> a single ds_write_b128 (see
                        _g3s_wbase). The run index is bit 5 of the column, hence pks*32.
                        """
                        if const_expr(_scale is None):
                            _dsv = Vec.from_elements(
                                [fx.Int32(0) for _ in range_constexpr(4)], fx.Int32
                            ).bitcast(elem_dtype)
                        else:
                            if const_expr(_ds is None):
                                _ds = _scale()
                            _dw[pks][nt] = _k2_pack2(_ds[0] + _ds[1])  # K2 v0: two terms
                            _dsv = _dw[pks][nt]
                        _g3wo = (
                            nt * N_TILE * BLOCK_Q
                            + (head_local % G3S_SLOTS) * G3S_GRP_ELEMS
                            + _h0 * G3S_SLOT_ELEMS
                        )
                        if const_expr(FQ_PAIR and _hs is not None):
                            _qx = _hs * fx.Index(2 * M_TILE)
                            _ds_write_vec(_g3wb ^ _qx, _g3wo, _dsv)
                            _ds_write_vec(
                                (_g3wb ^ _qx) ^ fx.Index(2 * M_TILE),
                                _g3wo,
                                Vec.from_elements(
                                    [fx.Int32(0) for _ in range_constexpr(4)], fx.Int32
                                ).bitcast(elem_dtype),
                            )
                        else:
                            _ds_write_vec(_g3wb ^ fx.Index(pks * 2 * M_TILE), _g3wo, _dsv)

                    # G2_FILL parks the dS block for GEMM2 to emit under its MFMA run;
                    # without it it stays in the bare window that precedes GEMM2.
                    if const_expr(G2_FILL):
                        _g2_fill_q.append(_publish)
                    else:
                        _publish()

                return _rings

            # GEMM2 per q-half, consuming a half's packs as soon as they exist. The
            # per-accumulator half order stays pks-ascending -> bit-identical, and the read
            # and MFMA counts are untouched. Two things move: the packs die a half earlier,
            # relieving the next half's GEMM1 register peak, and a half's GEMM2 MFMAs land
            # next to the NEXT half's GEMM1a and exp chain, filling what the ISA otherwise
            # shows as a bare VALU window. Flushing GEMM2 later still -- once that next
            # half's MFMA pipe is already full -- loses outright, so it is adjacency plus
            # the register relief that pays here, not interleaving for its own sake.
            def _pks_chain(pf=True, g3_split=False, hooks=False, mcls=None, tail=None):
                cls = mcls
                if const_expr(cls is None):

                    def cls(mt, nt):
                        return 1 if const_expr(apply_mask) else 0

                _rings = None
                _apf = [None]  # the next half's A fragments, read under this half's GEMM2
                for pks in _pk_list:
                    half = [2 * pks, 2 * pks + 1]
                    _at = 3 * pks
                    # Half pks-1's dQ pass, emitted one q-half after its dS was published:
                    # its 16 MFMAs are the only independent matrix work available to the
                    # last half's softmax tail. AT=0 puts it ahead of this half's GEMM1,
                    # AT=1 between GEMM1 and the softmax it is meant to cover.
                    if const_expr(g3_split and pks > 0 and G3_SPL_AT == 0):
                        _gemm3(q_start, head_local, 0, qsel=pks - 1, depth=G3D_E)
                    _st, _dpt = _half_gemm1(half, cls, _apf[0])
                    # K2 v0: 20 wait states between this half's score-side MFMAs and the first instruction
                    # that reads or overwrites their results or their source C (the bit-mask select, the
                    # exponential, the score-gradient product). The select is NEW in this adaptation, so
                    # these uses stand at distances the seed's object does not have: they take the wait
                    # table's 16-pass column (20 for a read, 15 for an overwritten source C), not the
                    # stated pass count's row.
                    rocdl.sched_barrier(0)
                    rocdl.s_nop(15)
                    rocdl.s_nop(3)
                    rocdl.sched_barrier(0)
                    _apf[0] = None
                    if const_expr(g3_split and pks > 0 and G3_SPL_AT == 1):
                        _gemm3(q_start, head_local, 0, qsel=pks - 1, depth=G3D_E)
                    if const_expr(hooks):
                        _hs_hook(_at + 1)
                    _rings = _half_soft(pks, half, _st, _dpt, cls)
                    if const_expr(hooks):
                        _hs_hook(_at + 2)
                    if const_expr(g3_split and pks < PV_K_STEPS - 1):
                        rocdl.s_waitcnt(WAIT_LGKM)
                        gpu.barrier()  # RAW: this half's dS columns feed every wave
                    if const_expr(G2_HALF):
                        _last = const_expr(pks == _pk_list[-1])
                        if const_expr(_last and pf):
                            _qdo_pf(2)

                        def _a_pf(n0=2 * pks + 2):
                            _apf[0] = _read_a_half([n0, n0 + 1])

                        _gemm2(
                            [pks],
                            _rings[0],
                            _rings[1],
                            const_expr(PF_RING and mid_pf is not None and _last),
                            a_pf=_a_pf if const_expr(G1_PF > 0 and not _last) else None,
                            tail_sink=tail if const_expr(G2_HS > 0 and _last) else None,
                        )
                        if const_expr(hooks):
                            _hs_hook(_at + 3)

                if const_expr(not G2_HALF):
                    if const_expr(pf):
                        _qdo_pf(2)
                    _gemm2(
                        list(_pk_list),
                        _rings[0],
                        _rings[1],
                        const_expr(PF_RING and mid_pf is not None),
                    )

            def _kvf_chain():
                """The same chain with the kv halves' GEMM2 emitted as one (see G2_KVFUSE).

                Every half runs its own GEMM1 and softmax, then one d-tile loop contracts
                the shared Q/dO fragments against both halves' packs. Unmasked blocks only.
                """

                def cls(mt, nt):
                    return 0

                _hl = list(range_constexpr(KV_HALVES))
                _rings = None
                for pks in _pk_list:
                    half = [2 * pks, 2 * pks + 1]
                    _at = 3 * pks
                    _apre = (_read_a(q_lds, half, _q_apin), None) if const_expr(G1_KVFUSE) else None
                    _ipre = (
                        ({mt: _ld_rd(mt, 1) for mt in half}, {mt: _ld_rd(mt, 0) for mt in half})
                        if const_expr(G1_IPRE)
                        else None
                    )
                    for _h in _hl:
                        if const_expr(_h):
                            rocdl.sched_barrier(0)
                        _H[0] = _h
                        _st, _dpt = _half_gemm1(half, cls, _apre, _ipre)
                        if const_expr(_h == 0):
                            _hs_hook(_at + 1)
                        _r = _half_soft(pks, half, _st, _dpt, cls, prime=const_expr(_h == _hl[-1]))
                        if const_expr(_r is not None):
                            _rings = _r
                        if const_expr(_h == 0):
                            _hs_hook(_at + 2)
                    if const_expr(pks == _pk_list[-1]):
                        _qdo_pf(2)
                    _gemm2([pks], _rings[0], _rings[1], False, hs=_hl)
                    _hs_hook(_at + 3)

            def _split_chain():
                """One chain per kv half, each with its own GEMM2 (the default)."""
                for _h in range_constexpr(KV_HALVES):
                    if const_expr(_h):
                        rocdl.sched_barrier(0)
                    _H[0] = _h
                    _last_pass = const_expr(_h == KV_HALVES - 1)
                    if const_expr(MASK_SKIP and apply_mask):
                        _hs_drain()
                        if const_expr(_last_pass):
                            _qdo_pf(2)

                        _base = [_flat_accs()]

                        def _live():
                            _pks_chain(pf=False)
                            return _flat_accs()

                        def _arm(mcls, _base=_base):
                            """One wave class's chain, accumulating onto the class before it."""

                            def _run():
                                _set_accs(_base[0])
                                _pks_chain(pf=False, mcls=mcls)
                                return _flat_accs()

                            return _run

                        def _keep(_base=_base):
                            return _base[0]

                        def _dead():
                            _z = Vec.from_elements(
                                [fx.Int32(0) for _ in range_constexpr(4)], fx.Int32
                            ).bitcast(elem_dtype)
                            for nt in range_constexpr(NT):
                                _zo = (
                                    nt * N_TILE * BLOCK_Q
                                    + (head_local % G3S_SLOTS) * G3S_GRP_ELEMS
                                    + _H[0] * G3S_SLOT_ELEMS
                                )
                                for pks in range_constexpr(PV_K_STEPS):
                                    _ds_write_vec(_g3wb ^ fx.Index(pks * 2 * M_TILE), _zo, _z)

                        if const_expr(BAND_LIFT):
                            # q_start >= _kv_first_q >= _kv_lift, so this stays non-negative.
                            _q_first = q_start - _kv_lift
                        else:
                            _q_first = q_start + causal_offset
                        _q_last = _q_first + fx.Index(BLOCK_Q - 1)
                        _kvw = kv_row_wave if const_expr(_h == 0) else kv_row_wave + fx.Index(_h * BKV_H)
                        _cond = ArithValue(_kvw <= _q_last)
                        if const_expr(MASK_ALIGN):
                            _bcond = ArithValue(_kvw + fx.Index(ROWS_PER_WAVE_KV - 1) <= _q_first)
                            _base[0] = _if_wave(_bcond, _base[0], _arm(_mc_clear), _keep)
                            _dcond = ArithValue(_kvw == _q_first)
                            _base[0] = _if_wave(_dcond, _base[0], _arm(_mc_diag), _keep)
                            _set_accs(_if_wave(_cond, _base[0], _keep, _dead))
                        else:
                            _set_accs(_if_wave(_cond, _base[0], _live, _dead))
                    else:
                        _pks_chain(
                            pf=const_expr(_last_pass),
                            g3_split=const_expr(G3_SPLIT),
                            hooks=const_expr(_h == 0),
                            tail=_g2_hs_q,
                        )

            if const_expr(G2_KVFUSE and not apply_mask):
                _kvf_chain()
            else:
                _split_chain()
            _hs_drain()
            if const_expr(not G3_DEFER):
                # Undeferred: dS is read in the head-step that wrote it, so this head-step
                # pays its own RAW fence. gpu.barrier() alone is not a fence -- retire the
                # ds_writes first with lgkmcnt only (a full drain would also wait on the
                # previous head-step's dQ partial stores, which nothing here reads).
                # Emitting GEMM3 here rather than before GEMM2 keeps its transpose-reads'
                # live ranges off GEMM2's, which loses on a full register file.
                if const_expr(QDO_TAIL and head_local + 1 < GQA_GROUP_SIZE and _qdo_next[0] is not None):
                    # Head h+1's tile rides this fence. Its ring slot was last read by
                    # head h-1, whose reads all precede the previous head-step's barrier.
                    _qdo_commit(_qdo_next[0], fx.Index(((head_local + 1) % LDS_SLOTS) * LDS_TOTAL))
                    _qdo_next[0] = None
                rocdl.s_waitcnt(WAIT_LGKM)
                gpu.barrier()  # RAW: every wave's dS rows feed every wave's GEMM3
                _gemm3(
                    q_start,
                    head_local,
                    const_expr(head_local % G3S_SLOTS),
                    qsel=const_expr(
                        PV_K_STEPS - 1 if (G3_SPLIT and not (MASK_SKIP and apply_mask)) else None
                    ),
                    poff=poff,
                    # The last head-step of a q-block has no successor to hand them to.
                    st_sink=(
                        st_io
                        if const_expr(G3_ST_HS and st_io is not None and head_local + 1 < GQA_GROUP_SIZE)
                        else None
                    ),
                    pre=_g2_hs_q if const_expr(G2_HS > 0) else None,
                )
                assert not _g2_hs_q, "a handed-on GEMM2 d-tile was never emitted"
            return dv_cur, dk_cur, (_qdo_next if const_expr(Q_PREF) else [qdo, None])

        def _q_body(q_start, inner, apply_mask, poff=None, half=False, hsel=None, nq=None):
            # inner (loop-carried) = [dv accs][dk accs] (+ [prev q under G3_QCARRY])
            # (+ [Q/dO][-delta, lse] under PF_QB).
            _dk_base = H_ACCS
            dv_cur = [
                [[inner[(h * DT + dt) * NT + nt] for nt in range_constexpr(NT)] for dt in range_constexpr(DT)]
                for h in range_constexpr(KV_HALVES)
            ]
            dk_cur = [
                [
                    [inner[_dk_base + (h * DT + dt) * NT + nt] for nt in range_constexpr(NT)]
                    for dt in range_constexpr(DT)
                ]
                for h in range_constexpr(KV_HALVES)
            ]
            # Head-invariant DMA offsets: computed once per q-block, reused by all heads.
            _bases = _dma_bases(q_start, poff) if const_expr(ENABLE_DMA and not Q_PREF) else None
            _ldv = None
            _g3_prev = inner[2 * H_ACCS] if const_expr(G3_QCARRY) else None
            if const_expr(PF_QB):
                _pfb = 2 * H_ACCS + (1 if G3_QCARRY else 0)
                _qdo = list(inner[_pfb : _pfb + 2 * NUM_DMA_Q])
                _ldv = list(inner[_pfb + 2 * NUM_DMA_Q :])
            else:
                _qdo = _qdo_issue(q_start, 0, poff) if const_expr(Q_PREF) else None
            if const_expr(PF_RING):
                # Prime the whole ring up front; every later refill rides a rendezvous
                # parked inside a GEMM2 run (see _head_step_lds).
                _ldv = _stage_ld_issue(q_start)
                gpu.barrier()  # WAR: the previous q-block read these slots and the lse staging
                for _sh in range_constexpr(LDS_SLOTS):
                    _dma_head(_sh, _bases)
                _stage_ld_commit(_ldv)
                rocdl.s_waitcnt(0)
                gpu.barrier()
            # dQ stores a head-step hands to the next one (see G3_ST_HS); the last head-step
            # of the q-block has no successor to hand them to and emits its own.
            _st_carry = []
            for head_local in range_constexpr(GQA_GROUP_SIZE):
                # Only the leader of each DMA_GRP-sized head group stages tiles; the rest
                # consume slots this group already published.
                _sh = None
                if const_expr(head_local % DMA_GRP == 0 and not PF_RING):
                    _sh = list(range_constexpr(head_local, head_local + DMA_GRP))
                _mid = None
                if const_expr(PF_RING and head_local % DMA_GRP == DMA_GRP - 1):
                    # The last head of a group carries the rendezvous: it publishes the
                    # NEXT group (already in flight) and refills the slots the group before
                    # this one vacated, which is one full group of slack on each edge.
                    _first = head_local + 1 + (LDS_SLOTS - DMA_GRP)
                    if const_expr(head_local + 1 < GQA_GROUP_SIZE):
                        # The tail groups have nothing left to refill, but their barrier is
                        # still what publishes the previous group's tiles (empty mid_pf).
                        _mid = list(
                            range_constexpr(
                                min(_first, GQA_GROUP_SIZE), min(_first + DMA_GRP, GQA_GROUP_SIZE)
                            )
                        )
                dv_cur, dk_cur, _pf = _head_step_lds(
                    q_start,
                    apply_mask,
                    head_local,
                    dv_cur,
                    dk_cur,
                    bases=_bases,
                    stage_heads=_sh,
                    mid_pf=_mid,
                    qdo=_qdo,
                    ldv=_ldv,
                    poff=poff,
                    half=half,
                    hsel=hsel,
                    nq=nq,
                    st_io=_st_carry,
                    g3_prev=_g3_prev,
                )
                _qdo = _pf[0]
                if const_expr(_pf[1] is not None):
                    _ldv = _pf[1]
            if const_expr(G3_DEFER and not G3_QCARRY):
                # The last head has no successor head-step to ride, so it pays the only
                # explicit dS fence left in the kernel: one per q-block instead of one per
                # head-step. gpu.barrier() alone is not a fence -- retire the ds_writes.
                rocdl.s_waitcnt(WAIT_LGKM)
                gpu.barrier()  # RAW: every wave's dS rows feed every wave's GEMM3
                _gemm3(q_start, GQA_GROUP_SIZE - 1, (GQA_GROUP_SIZE - 1) % G3S_SLOTS)
            out = [
                dv_cur[h][dt][nt]
                for h in range_constexpr(KV_HALVES)
                for dt in range_constexpr(DT)
                for nt in range_constexpr(NT)
            ]
            out += [
                dk_cur[h][dt][nt]
                for h in range_constexpr(KV_HALVES)
                for dt in range_constexpr(DT)
                for nt in range_constexpr(NT)
            ]
            if const_expr(G3_QCARRY):
                out += [q_start]
            if const_expr(PF_QB):
                out += list(_qdo) + list(_ldv)
            return out

        # The q loop walks UP from the band's own first query, which staggers band b by
        # 4b q-blocks and causes repeated cross-band re-reads of the same Q/dO tiles.
        # Walking DOWN instead (every band's range ends at seq_len, so descending puts
        # concurrent work-groups on the same q-block) does cut DRAM traffic, but loses on
        # the wall: the added cross-work-group sharing is itself a contention hotspot. Not
        # worth re-walking for bytes alone -- this kernel is nowhere near DRAM-bandwidth
        # bound; only revisit for latency, and then the access phase must be spread first
        # (e.g. rotate the GQA head order by band) to avoid a same-cycle hotspot.
        _carry = dv_accs + dk_accs
        if const_expr(G3_QCARRY):
            # Priming trip: one q row past the sequence end, so the dQ atomics of the
            # not-yet-written dS slot every first head-step reads all clip on num_records.
            _carry = _carry + [seq_len_q_v]
        if const_expr(PF_QB):
            # Prologue fetch for the first q-block; every later one is issued a head-step
            # early inside the body. The masked loop hands its pending fetch to the
            # unmasked loop: _unmask_start is exactly the last masked q_start + _step (and
            # _q_loop_start itself when the masked loop is empty), so the carry stays valid.
            _pf0 = _q_loop_start
            if const_expr(QDESC):
                _pf0 = fx.Index(
                    ArithValue(_q_loop_start < _masked_upper).select(_q_loop_start, _desc_q(fx.Index(0)))
                )
            _carry = _carry + _qdo_issue(_pf0, 0) + _stage_ld_issue(_pf0)
        loop_results = _carry

        if const_expr(FQ_PAIR):
            _fp = fx.Index(FQ_PAIR_POFF)
            # A band's FAR half-tile and the next band's NEAR half-tile one trip later are the
            # same q rows, so phasing each band's paired walk by its own index puts the two on
            # that tile at once and the second read is an L2 hit (band-relative order only).
            _prot = kv_band_idx % fx.Index(FQ_PAIR_NX)
            for _t, inner in range(fx.Index(0), fx.Index(FQ_PAIR_NX), 1, init=_carry):
                _tp = (_t + _prot) % fx.Index(FQ_PAIR_NX)
                loop_results = yield _q_body(
                    _q_loop_start + _tp * fx.Index(FQ_HALF),
                    inner,
                    True,
                    poff=_fp,
                    half=True,
                    hsel=fx.Index(ArithValue(wave_id > _tp).select(fx.Index(1), fx.Index(0))),
                )
            _fq0 = _q_loop_start + fx.Index((NUM_WAVES - 1) * FQ_HALF)
            for q_start, inner in range(
                _fq0, _fq0 + fx.Index(FQ_PAIR_NF * BLOCK_Q), _step, init=loop_results
            ):
                loop_results = yield _q_body(q_start, inner, True)
        elif const_expr(window_left >= 0):
            # Fused SWA: three regions per band, mirroring the full-causal masked/unmask split
            # but bounded by BOTH window edges -- upper-causal-masked | interior UNMASKED |
            # lower-window-masked. A q-block is masked only where the band straddles a window
            # boundary; the interior runs the fast apply_mask=False path. (Running every block
            # apply_mask=True -- the scalar per-element exp path -- was the 15x fused-SWA
            # regression: 85% of time sat in the dkdv body's masked path while full-causal ran
            # its bulk unmasked.) Coverage is byte-identical to a single [_q_loop_start,_qhi)
            # masked walk -- only interior blocks flip to unmasked -- so the reduce's g_lo/g
            # coupling (which q wrote which band) is unchanged.
            # _qhi = min(seq_len_q, _kv_end + W - off): last q whose window still reaches this
            # band's top key. A rectangular LOW band has _kv_end + W < off (window too far
            # below), so NO q attends it; clamp the unsigned underflow to 0 (empty loop).
            _qtop = _kv_end_c + fx.Index(window_left)
            _qhi = ArithValue(_qtop >= causal_offset).select(_qtop - causal_offset, fx.Index(0))
            _qhi = fx.Index(ArithValue(_qhi < seq_len_q_v).select(_qhi, seq_len_q_v))
            # Lower window edge: q needs the lower mask once the band's first key drops out of
            # its window -- kv_start < q + off - W  <=>  q > kv_start + W - off (= _lo_edge). A
            # q-block [qs,qs+step) is lower-safe iff qs+step-1 <= _lo_edge; num_safe counts the
            # lower-safe blocks from _q_loop_start (floor((_lo_span+1)/_step) folds the +step-1
            # rounding), and _lo_masked_start is the block where masking resumes. Same unsigned
            # underflow guard as _qhi: if _lo_edge < _q_loop_start no block is lower-safe.
            _lo_top = kv_start + fx.Index(window_left)
            _lo_edge = fx.Index(
                ArithValue(_lo_top >= causal_offset).select(_lo_top - causal_offset, fx.Index(0))
            )
            _num_safe = fx.Index(
                ArithValue(_lo_edge >= _q_loop_start).select(
                    (_lo_edge - _q_loop_start + fx.Index(1)) // fx.Index(_step), fx.Index(0)
                )
            )
            _lo_masked_start = _q_loop_start + _num_safe * fx.Index(_step)
            # interior end = _lo_masked_start clamped into [_unmask_start, _qhi]: interior may
            # be empty (narrow W: the two masked edges meet) or full (wide W past seq end).
            _int_end = fx.Index(ArithValue(_lo_masked_start < _qhi).select(_lo_masked_start, _qhi))
            _int_end = fx.Index(ArithValue(_int_end > _unmask_start).select(_int_end, _unmask_start))
            for q_start, inner in range(_q_loop_start, _masked_upper, _step, init=_carry):
                loop_results = yield _q_body(q_start, inner, True)
            for q_start, inner in range(_unmask_start, _int_end, _step, init=loop_results):
                loop_results = yield _q_body(q_start, inner, False)
            for q_start, inner in range(_int_end, _qhi, _step, init=loop_results):
                loop_results = yield _q_body(q_start, inner, True)
        elif const_expr(QDESC):
            for q_start, inner in range(_q_loop_start, _masked_upper, _step, init=_carry):
                _m_nxt = q_start + fx.Index(_step)
                loop_results = yield _q_body(
                    q_start,
                    inner,
                    True,
                    nq=fx.Index(ArithValue(_m_nxt < _masked_upper).select(_m_nxt, _desc_q(fx.Index(0)))),
                )
            for q_start, inner in range(_unmask_start, seq_len_q_v, _step, init=loop_results):
                _t = (q_start - _unmask_start) // fx.Index(_step)
                loop_results = yield _q_body(_desc_q(_t), inner, False, nq=_desc_q(_t + fx.Index(1)))
        else:
            for q_start, inner in range(_q_loop_start, _masked_upper, _step, init=_carry):
                loop_results = yield _q_body(q_start, inner, True)
            for q_start, inner in range(_unmask_start, seq_len_q_v, _step, init=loop_results):
                loop_results = yield _q_body(q_start, inner, False)
        if const_expr(G3_QCARRY):
            # The last trip has no successor to ride, so the band pays the tail fence ONCE
            # instead of once per q-block -- which is the whole point of carrying it.
            rocdl.s_waitcnt(WAIT_LGKM)
            gpu.barrier()  # RAW: every wave's dS rows feed every wave's GEMM3
            _gemm3(
                loop_results[2 * H_ACCS],
                GQA_GROUP_SIZE - 1,
                (GQA_GROUP_SIZE - 1) % G3S_SLOTS,
            )
        _dk_base = H_ACCS
        dv_accs = [loop_results[i] for i in range_constexpr(H_ACCS)]
        dk_accs = [loop_results[_dk_base + i] for i in range_constexpr(H_ACCS)]

        # ---- Store dV[kv,D], dK[kv,D]. The 16x16 C-layout gives each lane 4
        # CONTIGUOUS D values (D = dt*16 + kg*4 + t) at kv = nt*16 + lane16, so the
        # store is direct (no permlane32 transpose needed, unlike the 32x32 path). ----
        # Q came in prescaled by sm*log2e (see _prescale_q), so dK's fold is 1/log2e.
        # K2 v0: the query is staged as handed, so dK's fold is the plain scale.
        dk_fold_v4 = Vec.from_elements([fx.Float32(sm_scale)], fx.Float32).broadcast_to(4)

        def _store(accs, rsrc, scale):
            for h in range_constexpr(KV_HALVES):
                for dt in range_constexpr(DT):
                    for nt in range_constexpr(NT):
                        v = Vec(accs[(h * DT + dt) * NT + nt])
                        if const_expr(scale):
                            v = v * dk_fold_v4
                        lo = rocdl.cvt_pk_bf16_f32(v[0], v[1])
                        hi = rocdl.cvt_pk_bf16_f32(v[2], v[3])
                        o_pack = Vec.from_elements([fx.Int32(_raw(lo)), fx.Int32(_raw(hi))], fx.Int32)
                        d_col = fx.Index(dt * D_TILE) + kg * fx.Index(4)
                        g_idx = global_idx_kv(kv_row_of(nt, h), d_col)
                        buffer_ops.buffer_store(o_pack, rsrc, g_idx * fx.Index(2), offset_is_bytes=True)

        if const_expr(MFMA_TIE):
            # An inline-asm MFMA is invisible to GCNHazardRecognizer, so nothing else inserts these waits.
            rocdl.sched_barrier(0)
            rocdl.s_nop(15)
            rocdl.s_nop(15)
        _store(dv_accs, dv_rsrc, False)
        _store(dk_accs, dk_rsrc, True)

    # K2 v0: the kernel's body, its LDS allocator and its sizes, for the two-role kernel.
    _K2_EXPORT.update(
        kernel=flash_attn_bwd_dkdv_kernel, allocator=allocator, block_size=BLOCK_SIZE, block_kv=BLOCK_KV,
        heads=NUM_HEADS_KV, nqsp=N_QSP,
    )

    @flyc.jit
    def launch_flash_attn_bwd_dkdv(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        DELTA: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        MASK: fx.Tensor,
        batch_size: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
        total_kv: fx.Int32,
        stream: fx.Stream,
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()

        _wpe_dkdv = waves_per_eu
        bs_idx = fx.Index(batch_size)
        sl_idx = fx.Index(seq_len_k)
        num_kv_tiles = (sl_idx + BLOCK_KV - 1) // BLOCK_KV
        grid_x = bs_idx * num_kv_tiles * NUM_HEADS_KV * N_QSP

        passthrough_entries = (
            [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(True)
            else []
        )
        if const_expr(agpr != 0):
            passthrough_entries = passthrough_entries + [
                ["amdgpu-agpr-alloc", f"{int(agpr)},{int(agpr)}"],
                ["amdgpu-mfma-vgpr-form", "false"],
            ]
        # amdgpu-mfma-vgpr-form on its own (agpr=0, i.e. the deployed 4-wave body) is inert:
        # forced true and forced false both emit BYTE-IDENTICAL ISA to the default, because
        # the accumulators are already past the 256 arch-VGPR line, so the 343 accvgpr moves
        # are the register file's shape, not this flag's choice.
        flash_attn_bwd_dkdv_kernel(
            Q,
            K,
            V,
            DO,
            LSE,
            DELTA,
            DK,
            DV,
            CuSeqQ,
            CuSeqKv,
            MASK,
            seq_len_q,
            seq_len_k,
            total_kv,
            value_attrs={
                "rocdl.waves_per_eu": _wpe_dkdv,
                "rocdl.flat_work_group_size": f"{int(flat_work_group_size)},{int(flat_work_group_size)}",
                "llvm.passthrough": passthrough_entries,
            },
        ).launch(
            grid=(grid_x, 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        # Backward is VALU/exp2-issue-bound with the MFMA pipe mostly idle; post-RA
        # misched hides the gradient-GEMM MFMAs in the exp2/reduce VALU shadow.
        # post-misched is load-bearing on the four-wave fused body: dropping it measures
        # 892.5 against 918.9, and every amdgpu-sched-strategy override is worse still
        # (max-memory-clause 863.0, max-ilp 888.4) -- the hand-placed sched_mfma/sched_dsrd
        # structure is what the default scheduler is being asked to preserve.
        "llvm_options": {"enable-post-misched": True, "lsr-drop-solution": True},
    }
    _compiled: dict = {}

    def _launch(*args, **kwargs):
        return _cached_launch(_compiled, launch_flash_attn_bwd_dkdv, _hints, args, kwargs)

    def _compile(*args):
        with CompilationContext.compile_hints(_hints):
            return flyc.compile(launch_flash_attn_bwd_dkdv, *args)

    _launch.compile = _compile
    return _launch


