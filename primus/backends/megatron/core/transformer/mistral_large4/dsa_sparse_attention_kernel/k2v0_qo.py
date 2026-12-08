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
#   primus_turbo/flydsl/attention/flash_attn_fwd_stock.py
#   of Primus-Turbo at commit d7ae81a26d04fd6044be44cbd640e3a812e02f6b
#   (sha256 of that file: b353f583ba2d8a476e8eaa780f1933537f7fcc7db7df97387263a4a1f87ef19f).
# The header above is that file's own, kept as it stands. THIS FILE WAS MODIFIED for the Mistral Large 4
# top-k sparse attention kernel (K2 v0); changed sites are marked "K2 v0" in the comments, and "the seed"
# there means the original Primus-Turbo code.
# What was changed: this file holds NONE of that file's kernel text: it is a NEW kernel (the query-outer dQ kernel) written by
#   following that file's module builder and tile loop (a query block in registers, key tiles streaming through
#   LDS, one barrier-delimited step per tile) and calling the adapted tile-pieces file. See the docstring.
#   Ported to Primus-Turbo badfdfae / FlyDSL 0.5: the second term's widening of the first is exact (an LLVM fpext with no fast-math flag, _left), as in
#     k2v0_bwd.py.
#   Checked against primus_turbo/flydsl/attention/flash_attn_fwd_stock.py at commit
#   badfdfaefd100a1644062734724c5a32013c287c (sha256 bfa5fcaf13a67abc1932e57f3aaafd361a689524a86a09dfca6b40cf7dd3449b):
#   its changes since d7ae81a add callers and head widths this file does not take (MLA, all-gather-KV, Ulysses).
# The licence the header names is the file LICENSE-APACHE in this directory.
###############################################################################

"""K2 v0, kernel Qo: the query-outer backward. It carries dq in f32 registers over the key tiles and writes it
once; no workspace, no fold, no atomic.

Written for this work BY FOLLOWING the seed's forward kernel file (its module builder, its launch function, and
its loop shape: a query block resident in registers, 64-key tiles streaming through LDS by direct loads, the
products through the tile-pieces file's methods) and the seed's backward kernel's score-gradient form (weights
recomputed from the kept log-sum-exp through the product's initial accumulator; the output-gradient product
started from minus the row product; the score gradient the weight times that). The kernel body below is new text;
the pieces it calls are the adapted tile-pieces file's (k2v0_attn_helper.py).

Per workgroup (one head, 128 query rows, four waves of 32 rows; a lane holds one query row), per key tile j of
64 keys, in ASCENDING j from 0 to the block's causal bound:
  1. three direct loads into LDS: the K tile in the score product's form (buffer 0), the V tile in that same
     form (buffer 1), and the K tile in the second product's transposed-read form (buffer 0 of the other pair);
     a full wait of both counters; a barrier (every wave reads what every wave loaded);
  2. S   = (q . k) * (scale * log2 e) + nl2[row]   (q AS HANDED into the product, which starts from
     nl2[row] as before; the scale is then applied to the f32 product alone: (acc - nl2) * scale + nl2; so S
     is score - lse, in the log2 domain);
     dP  = do . v                     started from delta[row]    (delta is MINUS the row product of o and do);
  3. the top-k bit mask on S (topk_mask), before any exponential; a score that does not exist is MASKED_SCORE;
  4. P = exp2(S);  dS = P * dP  (f32);  dS packed to bf16 as the seed packs its weights, AS TWO TERMS:
     hi = bf16(dS), lo = bf16(dS - hi): a single bf16 term's rounding stood unaveraged in dq's largest values;
  5. dq accumulators += hi . k + lo . k  (the seed's second product, with K where the forward has V, twice);
  6. a full wait of the LDS counter and a barrier, BEFORE the next tile's loads overwrite the buffers.
Epilogue: dq = accumulators * scale, packed to bf16, stored by the forward's 16-byte register store.

This is the plain, unpipelined form of the forward's loop: one tile in flight, every wait a full wait. It is
slower than the seed's two-tile pipeline and has none of its hand-counted partial waits.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from k2v0_attn_helper import (
    DualwaveKernelContext,
    _dualwave_sync_barrier,
    _fmul,
    _fsub,
    _make_dualwave_swp_traits,
    _s_nop,
    _s_waitcnt,
    _sched_barrier,
    dtype_to_elem_type,
)
from primus_turbo.flydsl.utils import buffer_ops


# The two-role kernel (k2v0_kvqo.py) takes this kernel's body from _K2_EXPORT and hands it its role
# (the head, the block index, the shared LDS base) through _K2_ROLE; both stay empty for a build of this file alone.
_K2_ROLE = {}
_K2_EXPORT = {}


def build_k2v0_qo_module(num_heads, head_dim, block_m=128):
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "k2v0 query-outer backward targets gfx950"
    assert head_dim == 128

    # The forward's traits, so that every tile piece (LDS layout, loads, MFMA shapes) is the forward's.
    traits = _make_dualwave_swp_traits(
        num_heads,
        num_heads,
        head_dim,
        causal=True,
        dtype_str="bf16",
        waves_per_eu=2,
        daz=True,
        dualwave_swp_setprio=True,
        dualwave_swp_enable_stagger=False,
        varlen=False,
        cross_seqlen=False,
        emit_lse=False,
        window_left=-1,
        block_m=block_m,
        gqa_merge=None,
        sbhd=True,
        has_sink=False,
    )
    assert traits.Q_HEADS_PER_WG == 1 and traits.BLOCK_N == 64
    _lds_elem_dtype = dtype_to_elem_type(traits.DTYPE_STR)
    sm_scale = float(head_dim) ** -0.5

    @fx.struct
    class SharedStorage:
        kv: fx.Array[_lds_elem_dtype, traits.LDS_KV_TOTAL_SIZE, 16]

    @flyc.kernel(name="k2v0_qo_kernel", known_block_size=[traits.BLOCK_SIZE, 1, 1])
    def k2v0_qo_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        DQ: fx.Tensor,
        NL2: fx.Tensor,
        DELTA: fx.Tensor,
        Mask: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        head_dim_runtime: fx.Int32,
    ):
        ctx = DualwaveKernelContext(
            traits,
            Q,
            K,
            V,
            DQ,  # the context's output view: the 16-byte register store writes dq through it
            None,
            None,
            None,
            None,
            seq_len,
            seq_len_kv,
            stride_q_n,
            stride_kv_n,
            head_dim_runtime,
            None,
            SINK=None,
            ScoreBound=None,
            Mask=Mask,
            NL2=NL2,
            DO=DO,
        )
        ctx.k2_role = _K2_ROLE.get("role")  # None unless called as a role
        ctx._setup(SharedStorage)
        fm = ctx.fm_fast

        # The query block and the output-gradient block, resident in registers for the whole key loop.
        q_all_scaled = ctx.scale_all(ctx.load_all())
        _q_div = ctx.q_div
        ctx.q_div = ctx.do_div
        do_all = ctx.load_all()
        ctx.q_div = _q_div

        # Per row (a lane holds one query row): the kept nl2 = -(m + log2 l) and delta = -(o . do).
        row_idx = (
            ctx.batch_idx * fx.Index(traits.NUM_HEADS_Q) + ctx.q_head_idx
        ) * ctx.seqlen_q_v + ctx.q_row
        delta_rsrc = buffer_ops.create_buffer_resource(DELTA, max_size=True)
        nl2_row = fx.Float32(buffer_ops.buffer_load(ctx.nl2_rsrc, fx.Int32(row_idx), vec_width=1, dtype=fx.Float32))
        delta_row = fx.Float32(buffer_ops.buffer_load(delta_rsrc, fx.Int32(row_idx), vec_width=1, dtype=fx.Float32))
        s_seed = Vec.from_elements([as_mlir_value(nl2_row)], fx.Float32).broadcast_to(16)
        dp_seed = Vec.from_elements([as_mlir_value(delta_row)], fx.Float32).broadcast_to(16)

        # The block's causal bound in key tiles: its last row is q_start + BLOCK_M - 1, a multiple of 64 minus one.
        n_tiles = (ctx.q_start + fx.Index(traits.BLOCK_M)) // fx.Index(traits.BLOCK_N)
        init_args = [ctx.c_zero_v16f32 for _ in range_constexpr(traits.D_CHUNKS)]
        loop_results = init_args
        for j, loop_args in range(fx.Index(0), n_tiles, fx.Index(1), init=init_args):
            v_o = [loop_args[i] for i in range_constexpr(traits.D_CHUNKS)]
            _start = ctx.tile_start(j)
            # 1. K (score form) -> buffer 0; V (score form) -> buffer 1; K (transposed-read form) -> buffer 0
            ctx._load_kv(_start, 0, ctx.k_dma_m0, ctx.k_div, ctx.NUM_DMA_K)
            ctx._load_kv(_start, 1, ctx.k_dma_m0, ctx.v_div, ctx.NUM_DMA_K)
            ctx._load_kv(_start, 0, ctx.v_dma_m0, ctx.k_div, ctx.NUM_DMA_V)
            _s_waitcnt(0)
            _sched_barrier(0)
            _dualwave_sync_barrier()
            # 2. the two products of the score side
            v_s = ctx.qk(ctx.lds_load_k(0), q_all_scaled, v_s=(s_seed, s_seed))  # q as handed
            v_dp = ctx.qk(ctx.lds_load_k(1), do_all, v_s=(dp_seed, dp_seed))
            # This kernel is new, so no seed object carries its MFMA-to-use distances: 20 wait states (the wait
            # table's 16-pass column for a read of an MFMA's result) stand between the two products and the
            # first instruction that reads them.
            _sched_barrier(0)
            _s_nop(15)
            _s_nop(3)
            _sched_barrier(0)
            # the scale in f32 and the row's kept -(m + log2 l), behind the wait above
            v_s = ctx.scale_scores(v_s, seed=s_seed)
            # 3. the top-k bit mask, before any exponential
            v_s = ctx.topk_mask(v_s, j)
            # 4. the score gradient, packed
            s_lo, s_hi = ctx.v_s_vec_to_lists(v_s)
            d_lo, d_hi = ctx.v_s_vec_to_lists(v_dp)
            ds_lo = [_fmul(rocdl.exp2(T.f32, as_mlir_value(s_lo[r])), d_lo[r], fm) for r in range_constexpr(16)]
            ds_hi = [_fmul(rocdl.exp2(T.f32, as_mlir_value(s_hi[r])), d_hi[r], fm) for r in range_constexpr(16)]
            v_ds = ctx.cast_p((ds_lo, ds_hi))

            # the second term: what the first pack's rounding left, dS - hi, packed in its turn
            def _left(vals, packs):
                out = []
                for pks in range_constexpr(traits.PV_K_STEPS):
                    # an EXACT widening, with no fast-math flag (FlyDSL 0.5 would give an unflagged conversion
                    # the module's fast-math hint, and the backend could then take widen(round(dS)) for dS)
                    wide = Vec(llvm.FPExtOp(Vec.make_type(8, fx.Float32), as_mlir_value(packs[pks])).result)
                    for e in range_constexpr(8):
                        out.append(_fsub(vals[pks * 8 + e], wide[e], fm))
                return out

            v_ds2 = ctx.cast_p((_left(ds_lo, v_ds[0]), _left(ds_hi, v_ds[1])))
            # 5. dq accumulators += hi . k + lo . k
            v_k2 = ctx.lds_load_v(0)
            v_o = ctx.pv(v_ds, v_k2, v_o)
            v_o = ctx.pv(v_ds2, v_k2, v_o)
            # 6. every wave's LDS reads retire before any wave's next loads overwrite the buffers
            _s_waitcnt(traits.LGKMCNT_0_ONLY)
            _sched_barrier(0)
            _dualwave_sync_barrier()
            # The same conservative wait for the epilogue's read of the accumulators after the LAST tile: the
            # wait stands here, in the loop's tail behind the barrier (placed after the loop the compiler put
            # it behind the read), so that at least 20 wait states lie between a tile's last product and
            # whatever follows the loop.
            _s_nop(7)
            loop_results = yield v_o

        v_o = [loop_results[i] for i in range_constexpr(traits.D_CHUNKS)]
        ctx.scale_o(v_o, fx.Float32(sm_scale))
        ctx.store_final_o(v_o, ctx.q_row)

    _K2_EXPORT.update(kernel=k2v0_qo_kernel, traits=traits)

    @flyc.jit
    def launch_k2v0_qo(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        DQ: fx.Tensor,
        NL2: fx.Tensor,
        DELTA: fx.Tensor,
        Mask: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        head_dim_runtime: fx.Int32,
        stream: fx.Stream,
    ):
        # Not used by the wrapper (kernel.py launches the built object itself); the build compiles this.
        num_q_blocks = (fx.Index(seq_len) + traits.BLOCK_M - 1) // traits.BLOCK_M
        passthrough_entries = [
            ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
            ["no-nans-fp-math", "true"],
            ["unsafe-fp-math", "true"],
        ]
        k2v0_qo_kernel(
            Q,
            K,
            V,
            DO,
            DQ,
            NL2,
            DELTA,
            Mask,
            seq_len,
            seq_len_kv,
            stride_q_n,
            stride_kv_n,
            head_dim_runtime,
            value_attrs={
                # One wave per SIMD: this kernel holds TWO blocks (the query and the output gradient) in
                # registers beside three accumulator sets, which does not fit the 256 registers a wave has
                # when two share a SIMD (the build then spills to scratch memory); alone it has 512.
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{traits.BLOCK_SIZE},{traits.BLOCK_SIZE}",
                "llvm.passthrough": passthrough_entries,
            },
        ).launch(
            grid=(traits.NUM_HEADS_Q, num_q_blocks, fx.Index(1)),
            block=(traits.BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": {"enable-post-misched": True, "lsr-drop-solution": True},
    }

    def _compile(*args):
        from flydsl.compiler.kernel_function import CompilationContext

        with CompilationContext.compile_hints(_hints):
            return flyc.compile(launch_k2v0_qo, *args)

    return _compile
