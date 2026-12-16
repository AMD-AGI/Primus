###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MiniMax-M3 indexer block scores without the S x S score matrix.

The indexer scores every query against every causal key (``q . k``, unscaled,
fp32) and max-pools each ``block_size``-key block. Done as a matmul followed
by a mask and an ``amax``, that is a ``[b, n_index, S, S]`` fp32 tensor -- and
``amax``'s backward keeps it alive until the backward pass (16 GB at 32k).

This kernel folds the max-pool into the matmul: it walks each query's causal
key blocks, scores a 16-key tile at a time on the MFMAs and keeps a running
per-block max, so only ``[b, n_index, S, n_blocks]`` is ever written. It also
writes which key won each block, so the backward can send the gradient of a
block score straight to that one key, which is all ``amax``'s gradient does.

Work split: the index heads share one key projection (MQA), so a work-group
takes 64 queries x all index heads, stages each 128-key block of K in LDS
once, and its 4 waves -- 16 queries each, the MFMA's 16 columns -- score it
against every head. S^T = K Q^T puts keys on the lane's 4 rows and the query
on its column, so the max over a block is 4 in-lane values, 8 tiles, then a
cross-lane reduction over the 4 lane groups, carrying the key index along.

Layouts: q ``[S, B, n_index, D]`` and k ``[S, B, D]`` bf16 (the indexer's own
``[sq, b, heads, dim]`` after norm and rope); outputs ``[B, n_index, S,
n_blocks]``: fp32 block max (-inf where no key is visible) and int32 argmax
key (-1 there).
"""

from __future__ import annotations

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

from primus.backends.megatron.core.transformer.minimax_m3.flydsl.msa_token_bwd import (
    _tr16,
)
from primus.backends.megatron.core.transformer.minimax_m3.flydsl.msa_token_fwd import (
    MAX_BUFFER_BYTES,
    check_buffer_bytes,
    kernel_name,
)
from primus.backends.megatron.core.transformer.minimax_m3.flydsl.msa_w32 import (
    cat_bf16_16,
    pack_low16_bf16,
    permlane16_halves,
    wmma_f32_16x16x32_bf16,
)

WAVES = 4
THREADS = 64 * WAVES
QPW = 16  # queries per wave == MFMA columns
QPG = WAVES * QPW  # queries per work-group
TKEYS = 16  # keys per MFMA tile
# Elements per thread in the row-sum backward kernels: a 2-wide bf16 access,
# so any even index dim works (a 1-wide vector does not lower).
_ROW_EPT = 2


def _slice_rsrc(T_, b, h, H, S, NB):
    """Buffer descriptor of the (batch ``b``, head ``h``) slice of a ``[B, H, S, NB]`` 4-byte table,
    based at its first record (64-bit address) and ``S * NB`` records long: the stores' 32-bit
    offsets stay inside the slice, and a masked lane's parked offset (``0x7FFFFFFF``) falls off it
    whatever the size of the whole table. :func:`index_block_max` keeps a slice under 2 GiB."""
    slice_bytes = S * NB * fx.Index(4)
    return buffer_ops.create_buffer_resource(
        T_,
        max_size=False,
        num_records_bytes=_raw(slice_bytes),
        base_byte_offset=(b * fx.Index(H) + fx.Index(h)) * slice_bytes,
    )


def _build_index_block_max_w32(
    num_heads: int, index_dim: int, block_size: int, mask_skip: bool = False, tile_major: bool = False
):
    """Same contract as ``build_index_block_max``, on the wave32 WMMA layout.

    Four waves still cover 64 queries. Each wave is 32 lanes: lanes 0..15 and
    16..31 share a query column and split K, and the 16 keys of a tile sit in
    the 8 accumulator rows of the two halves. One ``permlane16`` finishes the
    block max. Only the low half writes.

    Grid ``(S / 64, B * ceil(NB / KBW))``: a work-group handles ``KBW`` key blocks of its 64
    queries (blocks past the causal limit are skipped and keep the caller's -inf / -1 fill). The
    blocks' outputs are independent, so this is bitwise a walk over all blocks by one work-group
    per query group, with more work-groups in flight.

    ``mask_skip`` (``msa_lean_masks``): a key block whose last key is at or before the
    work-group's first query is fully visible to all its queries, so its scores skip the causal
    compare and select (which would keep them): a work-group-uniform scalar branch inside the
    existing loop, outside its two barriers; the trip count and the barriers are unchanged.

    ``tile_major`` (``msa_index_tile_major``): a block's scores are formed tile by tile (16 keys)
    for all index heads, instead of head by head over all tiles. The K operands of a tile do not
    depend on the head; in head-major order the compiler loads each once and keeps all of a
    block's ``block_size / 16 * index_dim / 32`` operands (256 VGPRs at block 128, dim 128) live
    across the heads next to the Q operands: 496 VGPRs, which on gfx1250 means a
    ``s_set_vgpr_msb`` mode switch around most instructions (over 800 in the block loop) and two
    instead of four waves per SIMD. Tile-major, a tile's operands die after its heads: the kernel
    is compiled with ``waves_per_eu`` 4 and fits 256 VGPRs without mode switches. Compiled and
    checked (device-less ISA) at index dim 128, block 128: one and two heads take 178 / 215 VGPRs
    and no scratch; four heads take all 256 and 52 bytes of scratch (ten scratch instructions
    per block iteration of 128 WMMAs, in the unmasked arm). Other head counts or dims may meet
    the budget with more scratch (correct, possibly slower); the first-call check does not time.
    Per head the same WMMAs accumulate in the same order and the running max /
    argmax sees the same scores in the same order (tiles ascending, keys ascending), so both
    outputs keep every bit. The loop, its trip count and its two barriers are unchanged; only the
    order of the arithmetic inside an iteration and the place of the output stores (after the
    block's last tile) change.
    """
    elem = fx.BFloat16
    H, DI = num_heads, index_dim
    assert DI % 32 == 0 and block_size % TKEYS == 0
    KSI = DI // 32
    KT = block_size // TKEYS
    STR = DI + 16
    threads = 32 * WAVES
    CPL = block_size * DI // threads
    assert CPL % 8 == 0 and DI % CPL == 0
    LPR = DI // CPL
    KBW = 2  # key blocks per work-group

    allocator = SmemAllocator(None, arch=get_hip_arch(), global_sym_name="msa_index_block_max_w32_smem")
    k_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = allocator._align(k_off + block_size * STR * 2, 16)

    @flyc.kernel(
        known_block_size=[threads, 1, 1],
        name=kernel_name("msa_index_block_max_w32", "lean" if mask_skip else "", "tm" if tile_major else ""),
    )
    def k_fn(
        Q: fx.Tensor,
        K: fx.Tensor,
        BMAX: fx.Tensor,
        ARG: fx.Tensor,
        S: fx.Int32,
        B: fx.Int32,
        NB: fx.Int32,
    ):
        v8 = Vec.make_type(8, elem)
        lds_k = SmemPtr(allocator.get_base(), k_off, elem.ir_type, shape=(block_size * STR,)).get()

        tid = fx.Index(gpu.thread_idx.x)
        wave = tid // fx.Index(32)
        lane = tid % fx.Index(32)
        lo = lane % fx.Index(16)
        half = lane // fx.Index(16)
        Sn = fx.Index(S)
        Bn = fx.Index(B)
        NBn = fx.Index(NB)
        qg = fx.Index(gpu.block_idx.x)
        # grid.y = (batch, chunk of KBW key blocks): the key blocks of one query group are
        # independent outputs, so they are spread over work-groups (64 groups alone fill a
        # quarter of the GPU's CUs with one wave each)
        nch = (NBn + fx.Index(KBW - 1)) // fx.Index(KBW)
        b = fx.Index(gpu.block_idx.y) // nch
        kb_lo = fx.Index(gpu.block_idx.y) % nch * fx.Index(KBW)

        q_rsrc = buffer_ops.create_buffer_resource(
            Q, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(H * DI * 2))
        )
        k_rsrc = buffer_ops.create_buffer_resource(
            K, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(DI * 2))
        )

        def out_rsrc(T_, b_, h_):
            return _slice_rsrc(T_, b_, h_, H, Sn, NBn)

        c_neg_inf = fx.Float32(float("-inf"))
        t = qg * fx.Index(QPG) + wave * fx.Index(QPW) + lo
        t_i32 = fx.Int32(t)
        q_packs = []
        for h in range_constexpr(H):
            packs = []
            for ks in range_constexpr(KSI):
                base = ((t * Bn + b) * fx.Index(H) + fx.Index(h)) * fx.Index(DI) + fx.Index(ks * 32)
                base = base + half * fx.Index(16)
                packs.append(
                    cat_bf16_16(
                        buffer_ops.buffer_load(q_rsrc, base, vec_width=8, dtype=elem),
                        buffer_ops.buffer_load(q_rsrc, base + fx.Index(8), vec_width=8, dtype=elem),
                    )
                )
            q_packs.append(packs)

        last_q = fx.Int32(qg * fx.Index(QPG) + fx.Index(QPG - 1))
        last_q = fx.Int32(
            ArithValue(last_q < fx.Int32(S)).select(_raw(last_q), _raw(fx.Int32(S) - fx.Int32(1)))
        )
        n_kb = fx.Index(last_q // fx.Int32(block_size) + fx.Int32(1))
        kb_hi = kb_lo + fx.Index(KBW)
        kb_hi = fx.Index(
            fx.Int32(ArithValue(kb_hi < n_kb).select(_raw(fx.Int32(kb_hi)), _raw(fx.Int32(n_kb))))
        )
        st_row = tid // fx.Index(LPR)
        st_col = (tid % fx.Index(LPR)) * fx.Index(CPL)
        write_ok = ArithValue(
            arith.AndIOp(_raw(ArithValue(half == fx.Index(0))), _raw(ArithValue(t_i32 < fx.Int32(S)))).result
        )

        def as_f32_bits(x):
            return fx.Float32(_raw(ArithValue(_raw(x)).bitcast(fx.Float32.ir_type)))

        def as_i32_bits(x):
            return fx.Int32(_raw(ArithValue(_raw(x)).bitcast(fx.Int32.ir_type)))

        def pick(v1, a1, v2, a2):
            better = ArithValue(
                arith.OrIOp(
                    _raw(ArithValue(v2 > v1)),
                    _raw(
                        ArithValue(arith.AndIOp(_raw(ArithValue(v2 == v1)), _raw(ArithValue(a2 < a1))).result)
                    ),
                ).result
            )
            return fx.Float32(better.select(_raw(v2), _raw(v1))), fx.Int32(better.select(_raw(a2), _raw(a1)))

        def crossgrp_argmax(v, a):
            v0, v1 = permlane16_halves(v)
            a0, a1 = permlane16_halves(as_f32_bits(a))
            return pick(v0, as_i32_bits(a0), v1, as_i32_bits(a1))

        for kb, _ in range(kb_lo, kb_hi, fx.Index(1), init=[]):
            key0 = kb * fx.Index(block_size)
            gpu.barrier()
            src = ((key0 + st_row) * Bn + b) * fx.Index(DI) + st_col
            for c in range_constexpr(CPL // 8):
                val = buffer_ops.buffer_load(k_rsrc, src + fx.Index(c * 8), vec_width=8, dtype=elem)
                Vec(val).store(lds_k, [st_row * fx.Index(STR) + st_col + fx.Index(c * 8)])
            gpu.barrier()

            key0_i32 = fx.Int32(key0)

            def k_operand(kt, ks):
                row = (fx.Index(kt * TKEYS) + lo) * fx.Index(STR) + fx.Index(ks * 32)
                row = row + half * fx.Index(16)
                return cat_bf16_16(
                    Vec.load(v8, lds_k, [row]),
                    Vec.load(v8, lds_k, [row + fx.Index(8)]),
                )

            def fold_tile(masked, kt, acc, mx, am):
                # the tile's 8 scores of this lane into the head's running max / argmax
                for i in range_constexpr(8):
                    key = key0_i32 + fx.Int32(half) * fx.Int32(8) + fx.Int32(kt * TKEYS + i)
                    v = fx.Float32(_raw(Vec(acc)[i]))
                    if const_expr(masked):
                        ok = ArithValue(
                            arith.AndIOp(
                                _raw(ArithValue(key <= t_i32)), _raw(ArithValue(key < fx.Int32(S)))
                            ).result
                        )
                        v = fx.Float32(ok.select(_raw(v), _raw(c_neg_inf)))
                    gt = ArithValue(v > mx)
                    mx = fx.Float32(gt.select(_raw(v), _raw(mx)))
                    am = fx.Int32(gt.select(_raw(key), _raw(am)))
                return mx, am

            def score_block(masked):
                best = [(c_neg_inf, fx.Int32(-1)) for _ in range_constexpr(H)]
                if const_expr(tile_major):
                    # tile by tile: the tile's K operands serve every head, then die
                    for kt in range_constexpr(KT):
                        a_ks = [k_operand(kt, ks) for ks in range_constexpr(KSI)]
                        for h in range_constexpr(H):
                            acc = Vec.filled(8, 0.0, fx.Float32)
                            for ks in range_constexpr(KSI):
                                acc = wmma_f32_16x16x32_bf16(a_ks[ks], q_packs[h][ks], acc)
                            best[h] = fold_tile(masked, kt, acc, best[h][0], best[h][1])
                for h in range_constexpr(H):
                    mx, am = best[h]
                    for kt in range_constexpr(0 if tile_major else KT):
                        acc = Vec.filled(8, 0.0, fx.Float32)
                        for ks in range_constexpr(KSI):
                            acc = wmma_f32_16x16x32_bf16(k_operand(kt, ks), q_packs[h][ks], acc)
                        mx, am = fold_tile(masked, kt, acc, mx, am)
                    mx, am = crossgrp_argmax(mx, am)
                    out = t * NBn + kb
                    buffer_ops.buffer_store(
                        mx, out_rsrc(BMAX, b, h), out * fx.Index(4), mask=_raw(write_ok), offset_is_bytes=True
                    )
                    buffer_ops.buffer_store(
                        am, out_rsrc(ARG, b, h), out * fx.Index(4), mask=_raw(write_ok), offset_is_bytes=True
                    )

            if const_expr(mask_skip):
                # Every key of the block is visible to every query of the work-group (its last
                # key is at or before the group's first query, hence also below S): the causal
                # compare and select of each score would keep the score. Work-group-uniform, so
                # a scalar branch; the scores, the max and the argmax are the same bits.
                last_key = key0_i32 + fx.Int32(block_size - 1)
                first_q = fx.Int32(qg * fx.Index(QPG))
                if last_key <= first_q:
                    score_block(False)
                else:
                    score_block(True)
            else:
                score_block(True)
            yield []

    @flyc.jit
    def launch(Q, K, BMAX, ARG, S, B, NB, stream):
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        k_fn(Q, K, BMAX, ARG, S, B, NB).launch(
            grid=(
                (fx.Index(S) + fx.Index(QPG - 1)) // fx.Index(QPG),
                fx.Index(B) * ((fx.Index(NB) + fx.Index(KBW - 1)) // fx.Index(KBW)),
                1,
            ),
            block=(threads, 1, 1),
            stream=stream,
        )

    def _compile(*a):
        if not tile_major:
            return flyc.compile(launch, *a)
        with CompilationContext.compile_hints({"waves_per_eu": 4}):
            return flyc.compile(launch, *a)

    launch.compile = _compile
    return launch


def build_index_block_max(num_heads: int, index_dim: int, block_size: int):
    if "gfx1250" in get_hip_arch():
        return _build_index_block_max_w32(num_heads, index_dim, block_size)
    elem = fx.BFloat16
    H, DI = num_heads, index_dim
    assert DI % 32 == 0 and block_size % TKEYS == 0
    KSI = DI // 32  # MFMA K-steps
    KT = block_size // TKEYS  # key tiles per block
    STR = DI + 16  # LDS row stride (elements)
    CPL = block_size * DI // THREADS  # elements each thread stages per block
    assert CPL % 8 == 0 and DI % CPL == 0
    LPR = DI // CPL  # staging lanes per key row

    allocator = SmemAllocator(None, arch=get_hip_arch(), global_sym_name="msa_index_block_max_smem")
    k_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = allocator._align(k_off + block_size * STR * 2, 16)

    @flyc.kernel(known_block_size=[THREADS, 1, 1], name=kernel_name("msa_index_block_max"))
    def k_fn(
        Q: fx.Tensor,
        K: fx.Tensor,
        BMAX: fx.Tensor,
        ARG: fx.Tensor,
        S: fx.Int32,
        B: fx.Int32,
        NB: fx.Int32,
    ):
        v8 = Vec.make_type(8, elem)
        v4f = Vec.make_type(4, fx.Float32)
        lds_k = SmemPtr(allocator.get_base(), k_off, elem.ir_type, shape=(block_size * STR,)).get()

        tid = fx.Index(gpu.thread_idx.x)
        wave = tid // fx.Index(64)
        lane = tid % fx.Index(64)
        lo = lane % fx.Index(16)
        grp = lane // fx.Index(16)
        Sn = fx.Index(S)
        Bn = fx.Index(B)
        NBn = fx.Index(NB)
        qg = fx.Index(gpu.block_idx.x)
        b = fx.Index(gpu.block_idx.y)

        q_rsrc = buffer_ops.create_buffer_resource(
            Q, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(H * DI * 2))
        )
        k_rsrc = buffer_ops.create_buffer_resource(
            K, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(DI * 2))
        )

        def out_rsrc(T_, b_, h_):
            return _slice_rsrc(T_, b_, h_, H, Sn, NBn)

        c_neg_inf = fx.Float32(float("-inf"))
        pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")

        # ---- this lane's query (MFMA column lo), all heads' q as B operands ----
        t = qg * fx.Index(QPG) + wave * fx.Index(QPW) + lo
        t_i32 = fx.Int32(t)
        q_packs = [
            [
                buffer_ops.buffer_load(
                    q_rsrc,
                    ((t * Bn + b) * fx.Index(H) + fx.Index(h)) * fx.Index(DI)
                    + fx.Index(ks * 32)
                    + grp * fx.Index(8),
                    vec_width=8,
                    dtype=elem,
                )
                for ks in range_constexpr(KSI)
            ]
            for h in range_constexpr(H)
        ]

        # every block that holds a key some query of this work-group can see
        last_q = fx.Int32(qg * fx.Index(QPG) + fx.Index(QPG - 1))
        last_q = fx.Int32(
            ArithValue(last_q < fx.Int32(S)).select(_raw(last_q), _raw(fx.Int32(S) - fx.Int32(1)))
        )
        n_kb = fx.Index(last_q // fx.Int32(block_size) + fx.Int32(1))

        st_row = tid // fx.Index(LPR)
        st_col = (tid % fx.Index(LPR)) * fx.Index(CPL)
        write_ok = ArithValue(
            arith.AndIOp(_raw(ArithValue(grp == fx.Index(0))), _raw(ArithValue(t_i32 < fx.Int32(S)))).result
        )

        def swap(x_i32, op):
            sw = op(pair_ty, x_i32, x_i32, False, True)
            return llvm.extractvalue(fx.Int32.ir_type, sw, [0]), llvm.extractvalue(fx.Int32.ir_type, sw, [1])

        def as_i32(x):
            return _raw(ArithValue(_raw(x)).bitcast(fx.Int32.ir_type))

        def as_f32(x):
            return fx.Float32(_raw(ArithValue(x).bitcast(fx.Float32.ir_type)))

        def pick(v1, a1, v2, a2):
            # larger score wins; on a tie the earlier key, like torch.argmax
            better = ArithValue(
                arith.OrIOp(
                    _raw(ArithValue(v2 > v1)),
                    _raw(
                        ArithValue(arith.AndIOp(_raw(ArithValue(v2 == v1)), _raw(ArithValue(a2 < a1))).result)
                    ),
                ).result
            )
            return fx.Float32(better.select(_raw(v2), _raw(v1))), fx.Int32(better.select(_raw(a2), _raw(a1)))

        def crossgrp_argmax(v, a):
            for op in (rocdl.permlane16_swap, rocdl.permlane32_swap):
                va, vb = swap(as_i32(v), op)
                aa, ab = swap(_raw(a), op)
                v, a = pick(as_f32(va), fx.Int32(aa), as_f32(vb), fx.Int32(ab))
            return v, a

        for kb, _ in range(fx.Index(0), n_kb, fx.Index(1), init=[]):
            key0 = kb * fx.Index(block_size)

            # ---- stage the block's keys in LDS, shared by the 4 waves ----
            gpu.barrier()  # WAR: every wave is done with the previous block
            src = ((key0 + st_row) * Bn + b) * fx.Index(DI) + st_col
            for c in range_constexpr(CPL // 8):
                val = buffer_ops.buffer_load(k_rsrc, src + fx.Index(c * 8), vec_width=8, dtype=elem)
                Vec(val).store(lds_k, [st_row * fx.Index(STR) + st_col + fx.Index(c * 8)])
            gpu.barrier()

            key0_i32 = fx.Int32(key0)
            for h in range_constexpr(H):
                mx = c_neg_inf
                am = fx.Int32(-1)
                for kt in range_constexpr(KT):
                    acc = Vec.filled(4, 0.0, fx.Float32)
                    for ks in range_constexpr(KSI):
                        a_k = Vec.load(
                            v8,
                            lds_k,
                            [
                                (fx.Index(kt * TKEYS) + lo) * fx.Index(STR)
                                + fx.Index(ks * 32)
                                + grp * fx.Index(8)
                            ],
                        )
                        acc = rocdl.mfma_f32_16x16x32_bf16(v4f, [_raw(a_k), q_packs[h][ks], acc])
                    # lane holds S[key = kt*16 + grp*4 + i, query = t]
                    for i in range_constexpr(4):
                        key = key0_i32 + fx.Int32(grp) * fx.Int32(4) + fx.Int32(kt * TKEYS + i)
                        ok = ArithValue(
                            arith.AndIOp(
                                _raw(ArithValue(key <= t_i32)), _raw(ArithValue(key < fx.Int32(S)))
                            ).result
                        )
                        v = fx.Float32(ok.select(_raw(fx.Float32(_raw(Vec(acc)[i]))), _raw(c_neg_inf)))
                        # strictly greater: within a lane the earlier key already holds a tie
                        gt = ArithValue(v > mx)
                        mx = fx.Float32(gt.select(_raw(v), _raw(mx)))
                        am = fx.Int32(gt.select(_raw(key), _raw(am)))
                mx, am = crossgrp_argmax(mx, am)
                out = t * NBn + kb
                buffer_ops.buffer_store(
                    mx, out_rsrc(BMAX, b, h), out * fx.Index(4), mask=_raw(write_ok), offset_is_bytes=True
                )
                buffer_ops.buffer_store(
                    am, out_rsrc(ARG, b, h), out * fx.Index(4), mask=_raw(write_ok), offset_is_bytes=True
                )
            yield []

    @flyc.jit
    def launch(Q, K, BMAX, ARG, S, B, NB, stream):
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        k_fn(Q, K, BMAX, ARG, S, B, NB).launch(
            grid=((fx.Index(S) + fx.Index(QPG - 1)) // fx.Index(QPG), fx.Index(B), 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    launch.compile = lambda *a: flyc.compile(launch, *a)
    return launch


def _build_index_dk_w32(num_heads: int, index_dim: int, topk: int, block_size: int, zero_pad: bool = False):
    """Wave32 ``build_index_dk``. One wave owns 16 keys; the two halves split the
    16 entries of a K-tile and the 8 d-rows of each output tile.

    Q is staged transposed in LDS so a WMMA A operand (16 entries of one d column) is two
    16-byte loads instead of 16 single-element loads, and the next tile's Q rows are loaded
    after the staging barrier (gfx1250 drains loads at s_barrier). The operands and the
    summation order are unchanged by the staging, so the result is too.

    ``zero_pad`` (``msa_lean_masks``): the WMMA's K is 32 and a tile has 16 entries, so the lanes
    of the upper K half must feed zeros as the A operand. Instead of selecting zero into each of
    the 16 elements they loaded (128 selects per 16 entries), those lanes load 16 zeros from a pad
    behind the staged Q: one address select per load. The operand is the same exact zeros, for
    any Q (finite or not), so the result has the same bits. The pad is written before the loop
    by every lane (the same value) and read only after the loop's first barrier.
    """
    elem = fx.BFloat16
    H, DI = num_heads, index_dim
    waves = block_size // TKEYS
    threads = 32 * waves
    tk = 16
    nsub = 4
    tt = tk * nsub
    dti = DI // 16
    vec = 8
    np = tt * DI // (threads * vec)
    assert DI % 16 == 0 and block_size % TKEYS == 0 and tt * DI % (threads * vec) == 0

    # Q transposed, [DI, tt]: a lane's 16 entries of one d column are two 16-byte loads
    stride_t = tt + 8
    allocator = SmemAllocator(None, arch=get_hip_arch(), global_sym_name="msa_index_dk_w32_smem")
    q_off = allocator._align(allocator.ptr, 16)
    # zero_pad: 16 zero elements behind the staged Q
    allocator.ptr = allocator._align(q_off + (DI * stride_t + (16 if zero_pad else 0)) * 2, 16)

    @flyc.kernel(
        known_block_size=[threads, 1, 1], name=kernel_name("msa_index_dk_w32", "lean" if zero_pad else "")
    )
    def k_fn(
        ENT: fx.Tensor,
        CHUNKS: fx.Tensor,
        GS: fx.Tensor,
        KEYS: fx.Tensor,
        Q: fx.Tensor,
        WS: fx.Tensor,
        S: fx.Int32,
        B: fx.Int32,
        NB: fx.Int32,
        NCH: fx.Int32,
    ):
        v8 = Vec.make_type(8, elem)
        lds_qt = SmemPtr(
            allocator.get_base(), q_off, elem.ir_type, shape=(DI * stride_t + (16 if zero_pad else 0),)
        ).get()
        tid = fx.Index(gpu.thread_idx.x)
        wave = tid // fx.Index(32)
        lane = tid % fx.Index(32)
        lo = lane % fx.Index(16)
        half = lane // fx.Index(16)
        grp0 = ArithValue(half == fx.Index(0))
        Sn = fx.Index(S)
        Bn = fx.Index(B)
        NBn = fx.Index(NB)
        chunk = fx.Index(gpu.block_idx.x)
        c_zero = fx.Float32(0.0)
        c_bf0 = fx.BFloat16(0.0)
        if const_expr(zero_pad):
            zero_at = fx.Index(DI * stride_t)
            Vec.filled(8, 0.0, elem).store(lds_qt, [zero_at])
            Vec.filled(8, 0.0, elem).store(lds_qt, [zero_at + fx.Index(8)])

        n_entries = Bn * fx.Index(H) * Sn * fx.Index(topk)
        entry_bytes = _raw(n_entries * fx.Index(4))
        ent_rsrc = buffer_ops.create_buffer_resource(ENT, max_size=False, num_records_bytes=entry_bytes)
        gs_rsrc = buffer_ops.create_buffer_resource(GS, max_size=False, num_records_bytes=entry_bytes)
        key_rsrc = buffer_ops.create_buffer_resource(KEYS, max_size=False, num_records_bytes=entry_bytes)
        q_rsrc = buffer_ops.create_buffer_resource(
            Q, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(H * DI * 2))
        )
        ch_rsrc = buffer_ops.create_buffer_resource(
            CHUNKS, max_size=False, num_records_bytes=_raw(fx.Index(NCH) * fx.Index(3 * 4))
        )
        ws_rsrc = buffer_ops.create_buffer_resource(
            WS, max_size=False, num_records_bytes=_raw(fx.Index(NCH) * fx.Index(block_size * DI * 4))
        )

        def load_i32(rsrc, idx):
            return fx.Int32(buffer_ops.buffer_load(rsrc, idx, vec_width=1, dtype=fx.Int32))

        row = fx.Index(load_i32(ch_rsrc, chunk * fx.Index(3)))
        e_begin = load_i32(ch_rsrc, chunk * fx.Index(3) + fx.Index(1))
        e_end = load_i32(ch_rsrc, chunk * fx.Index(3) + fx.Index(2))
        bh = row // NBn
        blk = row % NBn
        b = bh // fx.Index(H)
        h = bh % fx.Index(H)
        my_key = fx.Int32(blk * fx.Index(block_size) + wave * fx.Index(tk) + lo)

        st_flat = [(fx.Index(p * threads) + tid) * fx.Index(vec) for p in range_constexpr(np)]
        st_rows = [f // fx.Index(DI) for f in st_flat]
        st_cols = [f % fx.Index(DI) for f in st_flat]

        def entry_at(r):
            r = ArithValue(r < e_end).select(_raw(r), _raw(e_end - fx.Int32(1)))
            return fx.Index(load_i32(ent_rsrc, fx.Index(fx.Int32(r))))

        def bf16_round(x):
            """``x`` rounded to bf16, kept in fp32 for the cross-lane gather."""
            return fx.Float32(arith.ExtFOp(fx.Float32.ir_type, _raw(fx.BFloat16(_raw(x)))).result)

        def load_q(r0_i32):
            q_st = []
            for p in range_constexpr(np):
                t_st = (entry_at(r0_i32 + fx.Int32(st_rows[p])) // fx.Index(topk)) % Sn
                q_st.append(
                    buffer_ops.buffer_load(
                        q_rsrc,
                        ((t_st * Bn + b) * fx.Index(H) + h) * fx.Index(DI) + st_cols[p],
                        vec_width=vec,
                        dtype=elem,
                    )
                )
            return q_st

        c_zero_v8 = Vec.filled(8, 0.0, fx.Float32)
        init = [c_zero_v8 for _ in range_constexpr(dti)] + load_q(e_begin)
        results = init
        for r0, it in range(fx.Index(e_begin), fx.Index(e_end), fx.Index(tt), init=init):
            r0_i32 = fx.Int32(r0)
            q_st = [it[dti + p] for p in range_constexpr(np)]
            gpu.barrier()
            for p in range_constexpr(np):
                for e in range_constexpr(vec):
                    Vec.from_elements([fx.BFloat16(_raw(Vec(q_st[p])[e]))], elem).store(
                        lds_qt, [(st_cols[p] + fx.Index(e)) * fx.Index(stride_t) + st_rows[p]]
                    )
            gpu.barrier()
            # next tile's Q rows, issued after the barrier (gfx1250 drains loads at s_barrier)
            q_next = load_q(r0_i32 + fx.Int32(tt))
            acc = [it[dt] for dt in range_constexpr(dti)]
            for sub in range_constexpr(nsub):
                hi_v, lo_v = [], []
                for i in range_constexpr(8):
                    r = r0_i32 + fx.Int32(sub * tk + half * fx.Index(8) + fx.Index(i))
                    e = entry_at(r)
                    gv = fx.Float32(buffer_ops.buffer_load(gs_rsrc, e, vec_width=1, dtype=fx.Float32))
                    kv = load_i32(key_rsrc, e)
                    hit = ArithValue(
                        arith.AndIOp(_raw(ArithValue(r < e_end)), _raw(ArithValue(kv == my_key))).result
                    )
                    val = fx.Float32(hit.select(_raw(gv), _raw(c_zero)))
                    hi = bf16_round(val)
                    hi_v.append(hi)
                    lo_v.append(bf16_round(val - hi))
                b_hi = pack_low16_bf16(hi_v, grp0)
                b_lo = pack_low16_bf16(lo_v, grp0)
                new_acc = []
                for dt in range_constexpr(dti):
                    d_col = fx.Index(dt * 16) + lo
                    at = d_col * fx.Index(stride_t) + fx.Index(sub * tk)
                    if const_expr(zero_pad):
                        # upper-K lanes read the zero pad: the same zeros the select below makes
                        at = fx.Index(fx.Int32(grp0.select(_raw(fx.Int32(at)), _raw(fx.Int32(zero_at)))))
                    lo8 = Vec.load(v8, lds_qt, [at])
                    hi8 = Vec.load(v8, lds_qt, [at + fx.Index(8)])
                    a_elems = [fx.BFloat16(_raw(Vec(lo8)[i])) for i in range_constexpr(8)] + [
                        fx.BFloat16(_raw(Vec(hi8)[i])) for i in range_constexpr(8)
                    ]
                    if const_expr(not zero_pad):
                        a_elems = [fx.BFloat16(grp0.select(_raw(x), _raw(c_bf0))) for x in a_elems]
                    a_q = Vec.from_elements(a_elems, elem)
                    step = wmma_f32_16x16x32_bf16(a_q, b_hi, acc[dt])
                    new_acc.append(wmma_f32_16x16x32_bf16(a_q, b_lo, step))
                acc = new_acc
            results = yield acc + q_next

        ws_row = (chunk * fx.Index(block_size) + wave * fx.Index(tk) + lo) * fx.Index(DI)
        for dt in range_constexpr(dti):
            values = Vec(results[dt])
            off = ws_row + fx.Index(dt * 16) + half * fx.Index(8)
            for part in range_constexpr(2):
                chunk4 = Vec.from_elements([values[part * 4 + i] for i in range_constexpr(4)], fx.Float32)
                buffer_ops.buffer_store(
                    _raw(chunk4),
                    ws_rsrc,
                    (off + fx.Index(part * 4)) * fx.Index(4),
                    offset_is_bytes=True,
                )

    @flyc.jit
    def launch(ENT, CHUNKS, GS, KEYS, Q, WS, S, B, NB, NCH, stream):
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        k_fn(ENT, CHUNKS, GS, KEYS, Q, WS, S, B, NB, NCH).launch(
            grid=(fx.Index(NCH), 1, 1), block=(threads, 1, 1), stream=stream
        )

    launch.compile = lambda *a: flyc.compile(launch, *a)
    return launch


SCATTER_UNROLL = 8  # plan entries per loop step: their loads are in flight together


def index_dk_scatter_supported(index_dim: int, block_size: int) -> bool:
    """Shapes ``_build_index_dk_scatter_w32`` serves: one wave32 covers a key row with 4 elements
    per lane (index dim 128, the only width that was compiled and tested on the device; 2 or 8 per
    lane would lower too but have never run), and the fp32 accumulator of a block fits in LDS."""
    return index_dim == 128 and 0 < block_size * index_dim * 4 <= 160 * 1024


def _build_index_dk_scatter_w32(
    num_heads: int,
    index_dim: int,
    topk: int,
    block_size: int,
    unroll: int = SCATTER_UNROLL,
):
    """``msa_index_dk_scatter`` (gfx1250): pass 1 of ``index_dk`` as a scatter.

    Same interface, plan and workspace as :func:`build_index_dk`: one workgroup per plan chunk
    writes that chunk's fp32 ``[block_size, D]`` partial, :func:`build_index_dk_reduce` sums the
    partials in its fixed order. The partial itself is formed differently. ``build_index_dk``
    multiplies a one-hot ``[entries, block keys]`` matrix of gradients with the entries' Q rows
    on the WMMAs: every entry is multiplied into all ``block_size`` key rows although it has one
    winning key. Here the workgroup is ONE wave (32 lanes = the D columns, ``D / 32`` per lane)
    with an fp32 ``[block_size, D]`` accumulator in LDS, and each entry does

        acc[key - block * block_size, :] += g * q[token, b, h, :]          (fp32)

    in plan order, ``unroll`` entries per loop step (their entry, gradient, key and Q-row loads are
    issued together, the LDS updates follow in entry order). An entry that carries no
    gradient into this block (past the chunk's end, or a key outside the block: the dead slots'
    ``-1``) leaves the accumulator untouched (a select, not ``+ 0 * q``: a non-finite Q row of a
    dead entry cannot reach the result).

    Numerics: the same terms as the reference kernel, but ``g`` enters in full fp32
    (the reference feeds it to the bf16 WMMA as a high and a low half, 16 mantissa bits) and the
    terms of a key row are added one by one in entry order instead of in the WMMA's order.
    Deterministic: one wave owns a chunk and adds in program order; no other wave reads or writes
    its LDS or its workspace rows; no atomics.

    Cannot deadlock: there is no barrier, no wait on another wave and no flag or counter shared
    between waves anywhere in the kernel (the workgroup is a single wave, so nothing needs one).
    The only loop walks the chunk's own entries, ``ceil((end - begin) / unroll)`` trips
    from the read-only chunk table; a wave with more entries simply finishes later. The LDS row
    index is clamped to the block by the same select that masks the entry, and every buffer
    access goes through a bounds-checked descriptor (an out-of-range load reads 0).
    """
    elem = fx.BFloat16
    H, DI = num_heads, index_dim
    assert index_dk_scatter_supported(DI, block_size)
    EPT = DI // 32  # fp32 elements of a key row per lane
    U = unroll
    NACC = block_size * DI

    allocator = SmemAllocator(None, arch=get_hip_arch(), global_sym_name="msa_index_dk_scatter_smem")
    acc_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = allocator._align(acc_off + NACC * 4, 16)

    @flyc.kernel(known_block_size=[32, 1, 1], name=kernel_name("msa_index_dk_scatter_w32"))
    def k_fn(
        ENT: fx.Tensor,
        CHUNKS: fx.Tensor,
        GS: fx.Tensor,
        KEYS: fx.Tensor,
        Q: fx.Tensor,
        WS: fx.Tensor,
        S: fx.Int32,
        B: fx.Int32,
        NB: fx.Int32,
        NCH: fx.Int32,
    ):
        vf = Vec.make_type(EPT, fx.Float32)
        lds_acc = SmemPtr(allocator.get_base(), acc_off, fx.Float32.ir_type, shape=(NACC,)).get()
        lane = fx.Index(gpu.thread_idx.x)
        col = lane * fx.Index(EPT)
        Sn = fx.Index(S)
        Bn = fx.Index(B)
        NBn = fx.Index(NB)
        chunk = fx.Index(gpu.block_idx.x)

        n_entries = Bn * fx.Index(H) * Sn * fx.Index(topk)
        entry_bytes = _raw(n_entries * fx.Index(4))
        ent_rsrc = buffer_ops.create_buffer_resource(ENT, max_size=False, num_records_bytes=entry_bytes)
        gs_rsrc = buffer_ops.create_buffer_resource(GS, max_size=False, num_records_bytes=entry_bytes)
        key_rsrc = buffer_ops.create_buffer_resource(KEYS, max_size=False, num_records_bytes=entry_bytes)
        q_rsrc = buffer_ops.create_buffer_resource(
            Q, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(H * DI * 2))
        )
        ch_rsrc = buffer_ops.create_buffer_resource(
            CHUNKS, max_size=False, num_records_bytes=_raw(fx.Index(NCH) * fx.Index(3 * 4))
        )
        ws_rsrc = buffer_ops.create_buffer_resource(
            WS, max_size=False, num_records_bytes=_raw(fx.Index(NCH) * fx.Index(block_size * DI * 4))
        )

        def load_i32(rsrc, idx):
            return fx.Int32(buffer_ops.buffer_load(rsrc, idx, vec_width=1, dtype=fx.Int32))

        row = fx.Index(load_i32(ch_rsrc, chunk * fx.Index(3)))
        e_begin = load_i32(ch_rsrc, chunk * fx.Index(3) + fx.Index(1))
        e_end = load_i32(ch_rsrc, chunk * fx.Index(3) + fx.Index(2))
        bh = row // NBn
        blk = row % NBn
        b = bh // fx.Index(H)
        h = bh % fx.Index(H)
        key0 = fx.Int32(blk * fx.Index(block_size))  # first key of the block
        bh_s = fx.Int32(bh * Sn)
        b_i32 = fx.Int32(b)
        h_i32 = fx.Int32(h)
        key_lo = key0 - fx.Int32(1)
        key_hi = key0 + fx.Int32(block_size)

        # the accumulator starts at zero: each lane clears its columns of every key row
        zeros = Vec.filled(EPT, 0.0, fx.Float32)
        for r in range_constexpr(block_size):
            zeros.store(lds_acc, [fx.Index(r * DI) + col])

        def load_entries(r0_i32):
            """Entry ids of the step starting at plan position ``r0_i32`` (clamped into the chunk)."""
            out = []
            for i in range_constexpr(U):
                r = r0_i32 + fx.Int32(i)
                rc = ArithValue(r < e_end).select(_raw(r), _raw(e_end - fx.Int32(1)))
                out.append(load_i32(ent_rsrc, fx.Index(fx.Int32(rc))))
            return out

        # a loop carrying one value hands it back unwrapped, so it carries two counters
        init = [fx.Int32(0), fx.Int32(0)]
        for r0, it in range(fx.Index(e_begin), fx.Index(e_end), fx.Index(U), init=init):
            r0_i32 = fx.Int32(r0)
            # the step's U entry ids first, then every load that depends on them, so that each
            # group is in flight together (two load latencies per step, not two per entry)
            ents = [fx.Index(x) for x in load_entries(r0_i32)]
            lives = [ArithValue(r0_i32 + fx.Int32(i) < e_end) for i in range_constexpr(U)]
            hits, rows, gvs, qfs = [], [], [], []
            # every load that depends on the entry ids, in flight together
            for i in range_constexpr(U):
                e = ents[i]
                gv = fx.Float32(buffer_ops.buffer_load(gs_rsrc, e, vec_width=1, dtype=fx.Float32))
                kv = load_i32(key_rsrc, e)
                # the entry's Q row. e = ((b * H + h) * S + t) * topk + slot and (b, h) is the chunk's,
                # so t needs no division by S; 32-bit arithmetic (the entry ids are int32).
                t = fx.Int32(e) // fx.Int32(topk) - bh_s
                q_at = ((t * B + b_i32) * fx.Int32(H) + h_i32) * fx.Int32(DI)
                qv = buffer_ops.buffer_load(q_rsrc, fx.Index(q_at) + col, vec_width=EPT, dtype=elem)
                in_block = arith.AndIOp(_raw(ArithValue(key_lo < kv)), _raw(ArithValue(kv < key_hi))).result
                hit = ArithValue(arith.AndIOp(_raw(lives[i]), in_block).result)
                hits.append(hit)
                rows.append(fx.Int32(hit.select(_raw(kv - key0), _raw(fx.Int32(0)))))
                gvs.append(gv)
                qfs.append(Vec(arith.ExtFOp(vf, _raw(qv)).result))
            state = [fx.Int32(it[0]) + fx.Int32(1), fx.Int32(it[1])]
            # the updates, strictly in entry order (two entries of a step may win the same key)
            for i in range_constexpr(U):
                at = fx.Index(rows[i]) * fx.Index(DI) + col
                cur = Vec(Vec.load(vf, lds_acc, [at]))
                new = []
                for j in range_constexpr(EPT):
                    c_j = fx.Float32(_raw(cur[j]))
                    s_j = c_j + gvs[i] * fx.Float32(_raw(qfs[i][j]))
                    new.append(fx.Float32(hits[i].select(_raw(s_j), _raw(c_j))))
                Vec.from_elements(new, fx.Float32).store(lds_acc, [at])
            yield state

        # the chunk's fp32 partial, [chunk][key in block][d], as build_index_dk writes it
        for r in range_constexpr(block_size):
            vals = Vec.load(vf, lds_acc, [fx.Index(r * DI) + col])
            buffer_ops.buffer_store(
                _raw(vals),
                ws_rsrc,
                ((chunk * fx.Index(block_size) + fx.Index(r)) * fx.Index(DI) + col) * fx.Index(4),
                offset_is_bytes=True,
            )

    @flyc.jit
    def launch(ENT, CHUNKS, GS, KEYS, Q, WS, S, B, NB, NCH, stream):
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        k_fn(ENT, CHUNKS, GS, KEYS, Q, WS, S, B, NB, NCH).launch(
            grid=(fx.Index(NCH), 1, 1), block=(32, 1, 1), stream=stream
        )

    launch.compile = lambda *a: flyc.compile(launch, *a)
    return launch


def build_index_dk(num_heads: int, index_dim: int, topk: int, block_size: int):
    """dK for the fused selection, pass 1: one work-group per chunk of the block plan.

    A block score's gradient ``g`` lands on the key that won the block, so over
    one KV block ``dK[block keys] = A^T Q`` with ``A[slot, key] = g`` where
    ``key`` won that slot's block, 0 elsewhere -- the attention's ``dS^T Q``
    with a one-hot ``dS``. The work therefore follows the attention's own
    :class:`BlockPlan`: a chunk is a run of the table entries that picked one
    (batch, index head, block), and no sort by winning key is needed.

    8 waves, each owning 16 of the block's keys, take 64 entries per step --
    all their loads in flight together -- as four 16-entry MFMA sub-steps: the
    entries' index-q rows are staged in LDS and read back transposed as the A
    operand of ``dK^T += Q^T A``, and each lane builds its column of ``A``
    from the entries' gradients and winning keys. ``g`` is fp32; it goes into
    the bf16 MFMA as a high and a low half, 16 mantissa bits in all, so its
    rounding stays far below that of the bf16 dK the pass returns. Each chunk
    writes an fp32 ``[block_size, D]`` partial;
    :func:`build_index_dk_reduce` sums them in order, so the result is
    deterministic.

    ``ENT`` holds flat ``[B, n_index, S, topk]`` entry ids; ``GS`` and ``KEYS``
    are indexed by them (``GS`` is 0 on slots that carry no gradient).
    """
    if "gfx1250" in get_hip_arch():
        return _build_index_dk_w32(num_heads, index_dim, topk, block_size)
    elem = fx.BFloat16
    H, DI = num_heads, index_dim
    KW = block_size // TKEYS  # waves, one per 16 keys
    NTH = 64 * KW
    TK = 16  # entries per MFMA: its K
    NSUB = 4  # MFMA sub-steps per step: every load of 64 entries is in flight at once
    TT = TK * NSUB
    DTI = DI // 16
    STR = DI + 16  # LDS row stride (elements)
    VEC = 8  # elements per staging load
    NP = TT * DI // (NTH * VEC)  # staging loads per thread per step
    assert DI % 16 == 0 and block_size % TKEYS == 0 and TT * DI % (NTH * VEC) == 0 and DI % VEC == 0

    allocator = SmemAllocator(None, arch=get_hip_arch(), global_sym_name="msa_index_dk_smem")
    q_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = allocator._align(q_off + TT * STR * 2, 16)

    @flyc.kernel(known_block_size=[NTH, 1, 1], name=kernel_name("msa_index_dk"))
    def k_fn(
        ENT: fx.Tensor,
        CHUNKS: fx.Tensor,
        GS: fx.Tensor,
        KEYS: fx.Tensor,
        Q: fx.Tensor,
        WS: fx.Tensor,
        S: fx.Int32,
        B: fx.Int32,
        NB: fx.Int32,
        NCH: fx.Int32,
    ):
        v4 = Vec.make_type(4, elem)
        v4f = Vec.make_type(4, fx.Float32)
        lds_q = SmemPtr(allocator.get_base(), q_off, elem.ir_type, shape=(TT * STR,)).get()

        tid = fx.Index(gpu.thread_idx.x)
        wave = tid // fx.Index(64)
        lane = tid % fx.Index(64)
        lo = lane % fx.Index(16)
        grp = lane // fx.Index(16)
        Sn = fx.Index(S)
        Bn = fx.Index(B)
        NBn = fx.Index(NB)
        chunk = fx.Index(gpu.block_idx.x)

        n_entries = Bn * fx.Index(H) * Sn * fx.Index(topk)
        entry_bytes = _raw(n_entries * fx.Index(4))
        ent_rsrc = buffer_ops.create_buffer_resource(ENT, max_size=False, num_records_bytes=entry_bytes)
        gs_rsrc = buffer_ops.create_buffer_resource(GS, max_size=False, num_records_bytes=entry_bytes)
        key_rsrc = buffer_ops.create_buffer_resource(KEYS, max_size=False, num_records_bytes=entry_bytes)
        q_rsrc = buffer_ops.create_buffer_resource(
            Q, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(H * DI * 2))
        )
        ch_rsrc = buffer_ops.create_buffer_resource(
            CHUNKS, max_size=False, num_records_bytes=_raw(fx.Index(NCH) * fx.Index(3 * 4))
        )
        ws_rsrc = buffer_ops.create_buffer_resource(
            WS, max_size=False, num_records_bytes=_raw(fx.Index(NCH) * fx.Index(block_size * DI * 4))
        )

        def load_i32(rsrc, idx):
            return fx.Int32(buffer_ops.buffer_load(rsrc, idx, vec_width=1, dtype=fx.Int32))

        # ---- this chunk: (plan row, first entry, end entry); row -> (batch, index head, block) ----
        row = fx.Index(load_i32(ch_rsrc, chunk * fx.Index(3)))
        e_begin = load_i32(ch_rsrc, chunk * fx.Index(3) + fx.Index(1))
        e_end = load_i32(ch_rsrc, chunk * fx.Index(3) + fx.Index(2))
        bh = row // NBn
        blk = row % NBn
        b = bh // fx.Index(H)
        h = bh % fx.Index(H)
        my_key = blk * fx.Index(block_size) + wave * fx.Index(TKEYS) + lo  # this lane's column of A
        my_key_i32 = fx.Int32(my_key)
        c_zero = fx.Float32(0.0)

        st_flat = [(fx.Index(p * NTH) + tid) * fx.Index(VEC) for p in range_constexpr(NP)]
        st_rows = [f // fx.Index(DI) for f in st_flat]
        st_cols = [f % fx.Index(DI) for f in st_flat]
        # transposed read of a 16-row tile: lane gets Q^T[d = lo, entry = grp*4 .. grp*4+3]
        q_tr = fx.Int64(
            ((grp * fx.Index(4) + lo // fx.Index(4)) * fx.Index(STR) + (lo % fx.Index(4)) * fx.Index(4))
            * fx.Index(2)
            + fx.Index(q_off)
        )

        def entry_at(r):  # clamped into the chunk, so every load stays in bounds
            r = ArithValue(r < e_end).select(_raw(r), _raw(e_end - fx.Int32(1)))
            return fx.Index(load_i32(ent_rsrc, fx.Index(fx.Int32(r))))

        c_zero_v4 = Vec.filled(4, 0.0, fx.Float32)
        init = [c_zero_v4 for _ in range_constexpr(DTI)]
        results = init
        for r0, it in range(fx.Index(e_begin), fx.Index(e_end), fx.Index(TT), init=init):
            r0_i32 = fx.Int32(r0)
            # ---- every load of the step first: the 64 index-q rows, and this lane's
            # 16 (gradient, winning key) pairs -- entries sub*16 + grp*4 + i ----
            q_st = []
            for p in range_constexpr(NP):
                t_st = (entry_at(r0_i32 + fx.Int32(st_rows[p])) // fx.Index(topk)) % Sn
                q_st.append(
                    buffer_ops.buffer_load(
                        q_rsrc,
                        ((t_st * Bn + b) * fx.Index(H) + h) * fx.Index(DI) + st_cols[p],
                        vec_width=VEC,
                        dtype=elem,
                    )
                )
            meta = []
            for sub in range_constexpr(NSUB):
                for i in range_constexpr(4):
                    r = r0_i32 + fx.Int32(grp * fx.Index(4) + fx.Index(sub * TK + i))
                    e = entry_at(r)
                    meta.append(
                        (
                            r,
                            fx.Float32(buffer_ops.buffer_load(gs_rsrc, e, vec_width=1, dtype=fx.Float32)),
                            load_i32(key_rsrc, e),
                        )
                    )
            gpu.barrier()  # WAR: every wave is done with the previous step's tile
            for p in range_constexpr(NP):
                Vec(q_st[p]).store(lds_q, [st_rows[p] * fx.Index(STR) + st_cols[p]])
            gpu.barrier()
            acc = [it[dt] for dt in range_constexpr(DTI)]
            for sub in range_constexpr(NSUB):
                # this lane's column of A for the sub-step, as a high and a low bf16 half
                hi_v, lo_v = [], []
                for i in range_constexpr(4):
                    r, gv, kv = meta[sub * 4 + i]
                    hit = ArithValue(
                        arith.AndIOp(_raw(ArithValue(r < e_end)), _raw(ArithValue(kv == my_key_i32))).result
                    )
                    val = fx.Float32(hit.select(_raw(gv), _raw(c_zero)))
                    hb = fx.BFloat16(_raw(val))
                    hi_v.append(hb)
                    lo_v.append(
                        fx.BFloat16(_raw(val - fx.Float32(arith.ExtFOp(fx.Float32.ir_type, _raw(hb)).result)))
                    )
                a_hi = _raw(Vec.from_elements(hi_v, elem).bitcast(fx.Int16))
                a_lo = _raw(Vec.from_elements(lo_v, elem).bitcast(fx.Int16))
                for dt in range_constexpr(DTI):
                    q_t = _tr16(v4, q_tr + fx.Int64((sub * TK * STR + dt * 16) * 2))
                    acc[dt] = rocdl.mfma_f32_16x16x16bf16_1k(v4f, [q_t, a_hi, acc[dt]])
                    acc[dt] = rocdl.mfma_f32_16x16x16bf16_1k(v4f, [q_t, a_lo, acc[dt]])
            results = yield acc

        # fp32 partial [chunk][key in block][d]: lane holds dK^T[d = dt*16 + grp*4 + i, key = wave*16 + lo]
        ws_row = (chunk * fx.Index(block_size) + wave * fx.Index(TKEYS) + lo) * fx.Index(DI)
        for dt in range_constexpr(DTI):
            off = ws_row + fx.Index(dt * 16) + grp * fx.Index(4)
            buffer_ops.buffer_store(results[dt], ws_rsrc, off * fx.Index(4), offset_is_bytes=True)

    @flyc.jit
    def launch(ENT, CHUNKS, GS, KEYS, Q, WS, S, B, NB, NCH, stream):
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        k_fn(ENT, CHUNKS, GS, KEYS, Q, WS, S, B, NB, NCH).launch(
            grid=(fx.Index(NCH), 1, 1), block=(NTH, 1, 1), stream=stream
        )

    launch.compile = lambda *a: flyc.compile(launch, *a)
    return launch


def build_index_dk_reduce(num_heads: int, index_dim: int, block_size: int):
    """dK for the fused selection, pass 2: one work-group per (batch, KV block,
    1024-element slice of the block's dK).

    The index keys are shared by every index head (MQA), so a block's dK sums
    the chunk partials of all its heads' plan rows, head by head and chunk by
    chunk -- a fixed order. Every plan row has at least one chunk, so a block
    nobody picked still gets its zeros written. The slices keep the GPU busy
    at short sequences, where there are only a few dozen blocks.
    """
    H, DI = num_heads, index_dim
    NTH = 256
    NE = block_size * DI  # elements per partial
    PER = 1  # v4 groups per thread
    SLICE = NTH * 4 * PER
    SPLIT = NE // SLICE
    assert NE % SLICE == 0

    @flyc.kernel(known_block_size=[NTH, 1, 1], name=kernel_name("msa_index_dk_reduce"))
    def k_fn(
        WS: fx.Tensor, CHPTR: fx.Tensor, DK: fx.Tensor, S: fx.Int32, B: fx.Int32, NB: fx.Int32, NCH: fx.Int32
    ):
        tid = fx.Index(gpu.thread_idx.x)
        Sn = fx.Index(S)
        Bn = fx.Index(B)
        NBn = fx.Index(NB)
        wg = fx.Index(gpu.block_idx.x)
        bb = wg // fx.Index(SPLIT)  # b * NB + block
        part = wg % fx.Index(SPLIT)
        b = bb // NBn
        blk = bb % NBn
        ws_rsrc = buffer_ops.create_buffer_resource(
            WS, max_size=False, num_records_bytes=_raw(fx.Index(NCH) * fx.Index(NE * 4))
        )
        cp_rsrc = buffer_ops.create_buffer_resource(
            CHPTR,
            max_size=False,
            num_records_bytes=_raw((Bn * fx.Index(H) * NBn + fx.Index(1)) * fx.Index(4)),
        )
        dk_rsrc = buffer_ops.create_buffer_resource(
            DK, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(DI * 2))
        )
        elems = [
            part * fx.Index(SLICE) + tid * fx.Index(4) + fx.Index(j * NTH * 4) for j in range_constexpr(PER)
        ]
        c_zero_v4 = Vec.filled(4, 0.0, fx.Float32)
        acc = [c_zero_v4 for _ in range_constexpr(PER)]
        for h in range_constexpr(H):
            row = (b * fx.Index(H) + fx.Index(h)) * NBn + blk
            c_begin = fx.Index(fx.Int32(buffer_ops.buffer_load(cp_rsrc, row, vec_width=1, dtype=fx.Int32)))
            c_end = fx.Index(
                fx.Int32(buffer_ops.buffer_load(cp_rsrc, row + fx.Index(1), vec_width=1, dtype=fx.Int32))
            )
            # plus a counter: a loop carrying one value hands it back unwrapped
            init = acc + [fx.Int32(0)]
            results = init
            for c, it in range(c_begin, c_end, fx.Index(2), init=init):
                # two chunks per step, so their loads overlap; still summed in chunk order
                has2 = ArithValue(c + fx.Index(1) < c_end)
                new = []
                for j in range_constexpr(PER):
                    w0 = buffer_ops.buffer_load(
                        ws_rsrc, c * fx.Index(NE) + elems[j], vec_width=4, dtype=fx.Float32
                    )
                    w1 = buffer_ops.buffer_load(
                        ws_rsrc, (c + fx.Index(1)) * fx.Index(NE) + elems[j], vec_width=4, dtype=fx.Float32
                    )
                    s = Vec(it[j]) + Vec(w0)
                    new.append(_raw(has2.select(_raw(s + Vec(w1)), _raw(s))))
                results = yield new + [fx.Int32(it[PER]) + fx.Int32(1)]
            acc = [results[j] for j in range_constexpr(PER)]

        for j in range_constexpr(PER):
            key = blk * fx.Index(block_size) + elems[j] // fx.Index(DI)
            off = (key * Bn + b) * fx.Index(DI) + elems[j] % fx.Index(DI)
            ov = Vec(acc[j])
            pk0 = rocdl.cvt_pk_bf16_f32(_raw(ov[0]), _raw(ov[1]))
            pk1 = rocdl.cvt_pk_bf16_f32(_raw(ov[2]), _raw(ov[3]))
            # keys past S fall off the end of the buffer
            buffer_ops.buffer_store(
                _raw(Vec.from_elements([fx.Int32(_raw(pk0)), fx.Int32(_raw(pk1))], fx.Int32)),
                dk_rsrc,
                off * fx.Index(2),
                offset_is_bytes=True,
            )

    @flyc.jit
    def launch(WS, CHPTR, DK, S, B, NB, NCH, stream):
        k_fn(WS, CHPTR, DK, S, B, NB, NCH).launch(
            grid=(fx.Index(B) * fx.Index(NB) * fx.Index(SPLIT), 1, 1), block=(NTH, 1, 1), stream=stream
        )

    launch.compile = lambda *a: flyc.compile(launch, *a)
    return launch


def build_index_dq(num_heads: int, index_dim: int, topk: int):
    """dQ for the fused selection: one wave per (batch, head, token) sums its slots.

    ``dq[t, h] = sum_s g[h, t, s] * k[key[h, t, s]]`` over the token's selected
    slots, straight from the key rows -- no ``[.., topk, D]`` gather in memory.
    """
    elem = fx.BFloat16
    H, DI = num_heads, index_dim
    EPT = _ROW_EPT
    THR = DI // EPT
    assert DI % EPT == 0

    @flyc.kernel(known_block_size=[THR, 1, 1], name=kernel_name("msa_index_dq"))
    def k_fn(G: fx.Tensor, KEYS: fx.Tensor, K: fx.Tensor, DQ: fx.Tensor, S: fx.Int32, B: fx.Int32):
        tid = fx.Index(gpu.thread_idx.x)
        Sn = fx.Index(S)
        Bn = fx.Index(B)
        row = fx.Index(gpu.block_idx.x)  # (b * H + h) * S + t
        t = row % Sn
        h = (row // Sn) % fx.Index(H)
        b = row // (Sn * fx.Index(H))
        n_entries = Bn * fx.Index(H) * Sn * fx.Index(topk)
        g_rsrc = buffer_ops.create_buffer_resource(
            G, max_size=False, num_records_bytes=_raw(n_entries * fx.Index(4))
        )
        key_rsrc = buffer_ops.create_buffer_resource(
            KEYS, max_size=False, num_records_bytes=_raw(n_entries * fx.Index(4))
        )
        k_rsrc = buffer_ops.create_buffer_resource(
            K, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(DI * 2))
        )
        dq_rsrc = buffer_ops.create_buffer_resource(
            DQ, max_size=False, num_records_bytes=_raw(Sn * Bn * fx.Index(H * DI * 2))
        )
        col = tid * fx.Index(EPT)
        vf = Vec.make_type(EPT, fx.Float32)
        acc = [fx.Float32(0.0) for _ in range_constexpr(EPT)]
        for s in range_constexpr(topk):
            e = row * fx.Index(topk) + fx.Index(s)
            g = fx.Float32(buffer_ops.buffer_load(g_rsrc, e, vec_width=1, dtype=fx.Float32))
            key = fx.Index(fx.Int32(buffer_ops.buffer_load(key_rsrc, e, vec_width=1, dtype=fx.Int32)))
            kv = buffer_ops.buffer_load(
                k_rsrc, (key * Bn + b) * fx.Index(DI) + col, vec_width=EPT, dtype=elem
            )
            kf = Vec(arith.ExtFOp(vf, _raw(kv)).result)
            acc = [acc[i] + g * fx.Float32(_raw(kf[i])) for i in range_constexpr(EPT)]
        packed = [fx.BFloat16(_raw(acc[i])) for i in range_constexpr(EPT)]
        buffer_ops.buffer_store(
            _raw(Vec.from_elements(packed, elem)),
            dq_rsrc,
            (((t * Bn + b) * fx.Index(H) + h) * fx.Index(DI) + col) * fx.Index(2),
            offset_is_bytes=True,
        )

    @flyc.jit
    def launch(G, KEYS, K, DQ, S, B, stream):
        k_fn(G, KEYS, K, DQ, S, B).launch(
            grid=(fx.Index(B) * fx.Index(H) * fx.Index(S), 1, 1), block=(THR, 1, 1), stream=stream
        )

    launch.compile = lambda *a: flyc.compile(launch, *a)
    return launch


_CACHE: dict = {}
_DK_CACHE: dict = {}
_DQ_CACHE: dict = {}


def index_dq(g, keys, k, num_heads):
    """dQ of the index queries; see :func:`build_index_dq`.

    Args:
        g: ``[B, n_index, S, topk]`` fp32; keys: same shape, int32 winning keys (>= 0).
        k: ``[S, B, D]`` bf16 index keys.

    Returns:
        ``dq`` ``[S, B, n_index, D]`` bf16.
    """
    S, B, DI = k.shape
    topk = g.shape[-1]
    dq = torch.empty((S, B, num_heads, DI), dtype=torch.bfloat16, device=k.device)
    args = (
        g.contiguous(),
        keys.contiguous(),
        k.contiguous(),
        dq,
        int(S),
        int(B),
        torch.cuda.current_stream(),
    )
    key = (num_heads, DI, topk)
    fn = _DQ_CACHE.get(key)
    if fn is None:
        fn = build_index_dq(num_heads, DI, topk).compile(*args)
        _DQ_CACHE[key] = fn
    fn(*args)
    return dq


_DK_SCATTER_OK: dict = {}
# first-call comparison of msa_index_dk_scatter: largest partial difference allowed, as a fraction
# of the reference kernel's largest partial (the reference rounds g to 16 mantissa bits: 8e-6)
_DK_SCATTER_TOL = 1e-4


def _index_dk_partials(plan, g, keys, q, block_size, kernel, ws_out):
    """The chunk partials of :func:`index_dk` written to ``ws_out`` by ``kernel``: ``"reference"``
    (:func:`build_index_dk`, gfx1250's own form there), ``"lean"`` (``_build_index_dk_w32`` with
    ``zero_pad``) or ``"scatter"`` (``_build_index_dk_scatter_w32``)."""
    S, B, H, DI = q.shape
    topk = g.shape[-1]
    args = (
        plan.entries,
        plan.chunks,
        g.contiguous(),
        keys.contiguous(),
        q.contiguous(),
        ws_out,
        int(S),
        int(B),
        int(plan.n_blocks),
        int(plan.n_chunks),
        torch.cuda.current_stream(),
    )
    key = (H, DI, topk, block_size) + (() if kernel == "reference" else (kernel,))
    fn = _DK_CACHE.get(key)
    if fn is None:
        if kernel == "lean":
            fn = _build_index_dk_w32(H, DI, topk, block_size, zero_pad=True).compile(*args)
        elif kernel == "scatter":
            fn = _build_index_dk_scatter_w32(H, DI, topk, block_size).compile(*args)
        else:
            fn = build_index_dk(H, DI, topk, block_size).compile(*args)
        _DK_CACHE[key] = fn
    fn(*args)
    return (ws_out,)


def _dk_scatter_probe(S, B, H, DI, topk, block_size, device, seed=0):
    """Probe inputs of one :func:`index_dk` call's shape: ``(plan, g, keys, q)``. A
    ``probe_block_table`` and its plan (the selection's chunk rule); each valid slot's winning key
    drawn inside its block (at or before the token in the token's own block) and an N(0, 1)
    gradient, ``-1`` / 0 on the dead slots; N(0, 1) bf16 index queries; all from a private
    generator."""
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl.index_select import (
        bounded_plan_chunks_enabled,
    )
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl.msa_token_bwd import (
        build_block_plan,
        probe_block_table,
    )

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    table = probe_block_table(B, H, S, topk, block_size, device, seed)
    plan = build_block_plan(table, block_size, bounded_plan_chunks_enabled())
    valid = table >= 0
    offset = torch.randint(0, block_size, table.shape, generator=gen, device=device, dtype=torch.int32)
    token = torch.arange(S, device=device, dtype=torch.int32).view(1, 1, S, 1)
    keys = torch.minimum(table * block_size + offset, token).masked_fill(~valid, -1)
    g = torch.randn(table.shape, generator=gen, device=device).masked_fill(~valid, 0.0)
    q = torch.randn((S, B, H, DI), generator=gen, device=device, dtype=torch.bfloat16)
    return plan, g, keys.contiguous(), q


def _dk_scatter_checked(key, reference_kernel, device) -> bool:
    """Whether the scatter chunk kernel may replace ``reference_kernel`` (see
    :func:`_index_dk_partials`) for the shape of ``key``: decided once, on :func:`_dk_scatter_probe`
    inputs of that shape, so that every rank and a resumed run decide alike. Two runs must give the
    same bits (determinism) and every partial must be within ``_DK_SCATTER_TOL`` of the reference
    kernel's largest partial (finite and not zero). Nothing is decided (False, not cached) under
    inference mode or graph capture. A GPU fault or running out of memory is raised; any other
    error keeps the reference kernel."""
    if key in _DK_SCATTER_OK:
        return _DK_SCATTER_OK[key]
    if torch.is_inference_mode_enabled() or torch.cuda.is_current_stream_capturing():
        return False
    from primus.backends.megatron.core.fusions import bitwise_check
    from primus.core.utils.module_utils import log_rank_0, warning_rank_all

    S, B, H, DI, topk, block_size = key
    try:
        plan, g, keys, q = _dk_scatter_probe(S, B, H, DI, topk, block_size, device)
        ws = torch.empty((plan.n_chunks, block_size, DI), dtype=torch.float32, device=device)

        def run(kernel):
            return _index_dk_partials(plan, g, keys, q, block_size, kernel, torch.empty_like(ws))[0]

        want = run(reference_kernel)
        top = want.abs().max()
        got, again = run("scatter"), run("scatter")
        same = bitwise_check.same_bits(got, again)
        err = float((got - want).abs().max() / top)
        # a NaN err compares False
        ok = bool(same) and bool(torch.isfinite(top)) and float(top) > 0.0 and err <= _DK_SCATTER_TOL
        reason = (
            f"on probe inputs, two runs identical: {bool(same)}; largest partial difference {err:.3e} "
            "of the largest partial"
        )
    except Exception as e:  # noqa: BLE001 - any failure but a GPU fault or OOM keeps the reference kernel
        if bitwise_check._device_error(e) or isinstance(e, torch.cuda.OutOfMemoryError):
            raise
        ok, reason = False, f"{type(e).__name__}: {e}"
    _DK_SCATTER_OK[key] = ok
    if ok:
        log_rank_0(f"[msa_index_dk_scatter {key}] deterministic, sums in another order ({reason}); in use")
    else:
        warning_rank_all(f"[msa_index_dk_scatter {key}] keeping the reference kernel ({reason})")
    return ok


def index_dk(plan, g, keys, q, block_size=128, lean=False, scatter=False):
    """Deterministic dK of the index keys; see :func:`build_index_dk`.

    ``lean`` (gfx1250, ``msa_lean_masks``): the chunk kernel takes the zeros of the WMMA's unused
    K half from an LDS pad instead of selecting them per element (``_build_index_dk_w32``). The
    first call for a shape compares every bit of the chunk partials with the kernel without it
    and keeps that kernel on a mismatch.

    ``scatter`` (gfx1250, ``msa_index_dk_scatter``, sums in another order): the chunk partials come
    from :func:`_build_index_dk_scatter_w32` (each entry added to its winning key row) when the
    shape is supported and the comparison with the kernel above on probe inputs of the shape
    passes (:func:`_dk_scatter_checked`, once per shape); the reduce is unchanged.

    Args:
        plan: the selection's :class:`BlockPlan` (``msa_token_bwd``'s, shared).
        g: ``[B, n_index, S, topk]`` fp32 gradients of the selected block
            scores, 0 on slots that carry none.
        keys: same shape, int32 key that won each slot's block.
        q: ``[S, B, n_index, D]`` bf16 index queries.

    Returns:
        ``dk`` ``[S, B, D]`` bf16.
    """
    S, B, H, DI = q.shape
    topk = g.shape[-1]
    # eligibility of the scatter kernel, before any work
    want_scatter = (
        bool(scatter)
        and "gfx1250" in get_hip_arch()
        and index_dk_scatter_supported(DI, block_size)
        # the kernel divides entry ids by topk; only power-of-two topk (a shift) was compiled and tested
        and topk > 0
        and topk & (topk - 1) == 0
    )
    dk = torch.empty((S, B, DI), dtype=torch.bfloat16, device=q.device)
    ws = torch.empty((plan.n_chunks, block_size, DI), dtype=torch.float32, device=q.device)
    stream = torch.cuda.current_stream()
    nb, nch = int(plan.n_blocks), int(plan.n_chunks)
    red_args = (ws, plan.chunk_ptr, dk, int(S), int(B), nb, nch, stream)

    def run(kernel, ws_out):
        return _index_dk_partials(plan, g, keys, q, block_size, kernel, ws_out)

    use_lean = False
    if lean and "gfx1250" in get_hip_arch():
        from primus.backends.megatron.core.fusions import bitwise_check

        use_lean = bitwise_check.passed(
            "msa_lean_masks index_dk",
            lambda: run("lean", torch.empty_like(ws)),
            lambda: run("reference", torch.empty_like(ws)),
            key=(S, B, H, DI, topk, block_size, nch),
        )
    chunk_kernel = "lean" if use_lean else "reference"
    if want_scatter and _dk_scatter_checked((S, B, H, DI, topk, block_size), chunk_kernel, q.device):
        chunk_kernel = "scatter"
    run(chunk_kernel, ws)
    red_key = (H, DI, block_size, "reduce")
    red = _DK_CACHE.get(red_key)
    if red is None:
        red = build_index_dk_reduce(H, DI, block_size).compile(*red_args)
        _DK_CACHE[red_key] = red
    red(*red_args)
    return dk


# index_block_max(fill="poison"): what the outputs hold where the kernel does not write, for the
# self-check and the tests of msa_select_skip_fill (a reader of those elements would show)
FILL_POISON_SCORE = float("nan")
FILL_POISON_KEY = -2


def index_tile_major_eligible(mask_skip: bool) -> bool:
    """``msa_index_tile_major``: whether the scoring kernel that walks a block tile by tile may
    stand in for the head-major one. It is offered for the kernel variant it was compiled, tested
    and timed for (the gfx1250 kernel with ``msa_lean_masks`` in use): a rule on the kernel
    variant alone, the same at every S, B and input, decided before any buffer or kernel is
    made."""
    return bool(mask_skip)


def index_block_max(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int = 128,
    mask_skip: bool = False,
    fill=True,
    tile_major: bool = True,
):
    """Per-block max of ``q . k`` over each query's causal keys.

    Args:
        q: ``[S, B, n_index, D]`` bf16; k: ``[S, B, D]`` (or ``[S, B, 1, D]``) bf16.
        mask_skip: gfx1250 only (``msa_lean_masks``): a key block that every query of a
            work-group sees in full skips the per-key causal compare and select
            (``_build_index_block_max_w32``). The first call for a shape compares every bit of
            both outputs with the kernel without it and keeps that kernel on a mismatch.
        tile_major: with ``mask_skip`` in use (``msa_index_tile_major``; on unless a caller, such
            as a test's reference run, turns it off): that kernel forms a block's scores tile by
            tile for all heads (``_build_index_block_max_w32``, 256 instead of 496 VGPRs). Same
            scores, same max / argmax order per head; the first call for a shape compares every
            bit of both outputs with the kernel without it and keeps that kernel on a mismatch.

        fill: True writes -inf / -1 into both outputs before the kernel, which itself writes
            every (query, block) with ``block <= query // block_size`` and, depending on the
            kernel, some of the later blocks of its query group. False (``msa_select_skip_fill``,
            gfx1250 kernel) leaves the blocks after the query's own unspecified: the caller must
            not read them (``select_plan.boost_forced(causal_block=...)`` restores -inf there).
            ``"poison"`` fills with NaN / -2 instead, for checks of such callers.

    Returns:
        ``block_max`` fp32 and ``argmax`` int32, both ``[B, n_index, S, n_blocks]``;
        -inf / -1 on blocks with no visible key (with ``fill=True``).
    """
    S, B, H, DI = q.shape
    k = k.reshape(S, B, DI)
    assert q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16
    q, k = q.contiguous(), k.contiguous()
    n_blocks = -(-S // block_size)
    check_buffer_bytes(q=q, k=k)
    slice_bytes = S * n_blocks * 4
    assert slice_bytes < MAX_BUFFER_BYTES, (
        f"index_block_max: one (batch, head) slice of the block tables is {slice_bytes} bytes "
        f"(S={S}, block_size={block_size}); the kernels address a slice with 32-bit offsets, "
        f"so it must stay under {MAX_BUFFER_BYTES}"
    )

    def run(skip, fill=True, tm=False):
        shape = (B, H, S, n_blocks)
        if fill is True:
            block_max = torch.full(shape, float("-inf"), dtype=torch.float32, device=q.device)
            argmax = torch.full(shape, -1, dtype=torch.int32, device=q.device)
        elif fill == "poison":
            block_max = torch.full(shape, FILL_POISON_SCORE, dtype=torch.float32, device=q.device)
            argmax = torch.full(shape, FILL_POISON_KEY, dtype=torch.int32, device=q.device)
        else:
            block_max = torch.empty(shape, dtype=torch.float32, device=q.device)
            argmax = torch.empty(shape, dtype=torch.int32, device=q.device)
        args = (q, k, block_max, argmax, int(S), int(B), int(n_blocks), torch.cuda.current_stream())
        key = (H, DI, block_size, "mask_skip") if skip else (H, DI, block_size)
        if tm:
            key = key + ("tile_major",)
        fn = _CACHE.get(key)
        if fn is None:
            if tm:
                fn = _build_index_block_max_w32(H, DI, block_size, mask_skip=True, tile_major=True).compile(
                    *args
                )
            elif skip:
                fn = _build_index_block_max_w32(H, DI, block_size, mask_skip=True).compile(*args)
            else:
                fn = build_index_block_max(H, DI, block_size).compile(*args)
            _CACHE[key] = fn
        fn(*args)
        return block_max, argmax

    skip = False
    if mask_skip and "gfx1250" in get_hip_arch():
        from primus.backends.megatron.core.fusions import bitwise_check

        skip = bitwise_check.passed(
            "msa_lean_masks index_block_max",
            lambda: run(True),
            lambda: run(False),
            key=(S, B, H, DI, block_size),
        )
    tm = False
    # msa_index_tile_major: for the lean kernel in use, compared with that kernel
    if tile_major and index_tile_major_eligible(skip):
        from primus.backends.megatron.core.fusions import bitwise_check

        tm = bitwise_check.passed(
            "msa_index_tile_major index_block_max",
            lambda: run(True, True, True),
            lambda: run(True, True, False),
            key=(S, B, H, DI, block_size),
        )
    return run(skip, fill, tm)
