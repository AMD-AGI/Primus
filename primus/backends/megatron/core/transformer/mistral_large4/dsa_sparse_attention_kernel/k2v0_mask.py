###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""K2 v0, kernel B: the mask build. Written for this work; no third party's text.
It is written in the seed's kernel language and uses two functions of the
staged byte-equal helper files (the buffer load/store helper and the LDS-counter wait), imported, not copied.

From idx (i32 [b, s, 2048], -1 padded) to the bit mask (u32 [b, s, s/32]): key j of query row i is bit
(j mod 32), bit 0 least significant, of word (j div 32) of row i. THE ONLY data-dependent access of v0.

One wave owns one row at a time and a region of the workgroup's LDS that no other wave touches:
  1. clear : zero to every dword of the region's key map (ALL S_MAX of them, whatever s is), then a full wait
             of the wave's LDS counter;
  2. set   : the row's 2,048 indices, 64 a step, one per lane; a lane whose index x has 0 <= x <= i writes the
             dword 1 at map dword x; every other lane writes to its OWN trash dword past the map (so no lane is
             switched off and no two lanes ever write one dword unless they hold the same valid index, in which
             case they write the same value); then a full wait of the LDS counter;
  3. pack  : one lane per mask word reads that word's 32 map dwords and forms the u32 in its own registers;
             then a full wait of the LDS counter;
  4. store : each lane stores its own word; a lane whose word lies past the row's s/32 words is switched off by
             the execution mask at the store, so it issues no store at all.
             The row's store stands before the next row's clear in program order.
So the OR is formed in ONE lane's registers, every mask word has exactly one writing lane, every word of every
row is written by every build, a -1 sets no bit, and an index later than its query sets no bit.

s is a launch argument. Nothing here depends on s at compile time: the LDS is allocated at the maximum
(S_MAX dwords and 64 trash dwords per wave, four waves), the clear and the pack run at the maximum, and words
past s/32 are not stored. Admitted s: multiples of 256 up to S_MAX (the wrapper refuses anything else).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.runtime.device import get_rocm_arch as get_hip_arch
from flydsl.utils.smem_allocator import SmemAllocator, SmemPtr

from primus_turbo.flydsl.utils import buffer_ops
from primus_turbo.flydsl.utils.prims import wait_lgkmcnt

TOPK = 2048  # index columns per row (the indexer's top-k)
S_MAX = 8192  # the largest admitted sequence length
BLOCK = 256  # threads per workgroup: 4 waves
WAVES = BLOCK // 64
ROWS_PER_WAVE = 4
ROWS_PER_WG = WAVES * ROWS_PER_WAVE  # 16
TRASH = 64  # one dword per lane, past the key map
REGION = S_MAX + TRASH  # dwords of LDS per wave
LDS_BYTES = WAVES * REGION * 4  # 132,096


def build_k2v0_mask_module():
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "k2v0 mask build targets gfx950"
    allocator = SmemAllocator(None, arch=gpu_arch, global_sym_name="k2v0_mask_smem")
    lds_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = lds_off + LDS_BYTES

    @flyc.kernel(name="k2v0_mask_kernel", known_block_size=[BLOCK, 1, 1])
    def k2v0_mask_kernel(IDX: fx.Tensor, MASK: fx.Tensor, seq_len: fx.Int32):
        lds = SmemPtr(allocator.get_base(), lds_off, fx.Int32.ir_type, shape=(WAVES * REGION,)).get()
        bid = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        wave = tid // fx.Index(64)
        lane = tid % fx.Index(64)
        base = wave * fx.Index(REGION)
        words_per_row = fx.Index(seq_len) // fx.Index(32)
        idx_rsrc = buffer_ops.create_buffer_resource(IDX, max_size=True)
        # The mask's descriptor carries its REAL bound (b = 1: s rows of s/32 words of 4 bytes). No store below
        # relies on it: every store that is issued lies inside the mask (lanes with nothing to store
        # are switched off by the execution mask). The bound stays as a second fence, not as the mechanism.
        mask_rsrc = buffer_ops.create_buffer_resource(
            MASK, max_size=False, num_records_bytes=_raw(fx.Index(seq_len) * words_per_row * fx.Index(4))
        )
        zero4 = Vec.filled(4, 0, fx.Int32)
        one1 = Vec.filled(1, 1, fx.Int32)
        v4i32 = Vec.make_type(4, fx.Int32)
        trash = fx.Int32(S_MAX) + fx.Int32(lane)

        @flyc.jit
        def _store_word(word, byte_offset, live):
            # The conditional is on a per-lane value: the compiler lowers it to the execution mask around the store.
            # Every value the store uses comes in as an argument, in this order (a conditional that captured them
            # from the enclosing code gave objects that differed from build to build).
            if live:
                buffer_ops.buffer_store(word, mask_rsrc, byte_offset, offset_is_bytes=True)

        for k in range_constexpr(ROWS_PER_WAVE):
            row = bid * fx.Index(ROWS_PER_WG) + wave * fx.Index(ROWS_PER_WAVE) + fx.Index(k)
            row_i32 = fx.Int32(row)

            # 1. clear the whole key map of this wave's region
            for c in range_constexpr(S_MAX // 256):
                zero4.store(lds, [base + fx.Index(c * 256) + lane * fx.Index(4)])
            wait_lgkmcnt(0, memory=True)

            # 2. set: one dword per valid index
            for c in range_constexpr(TOPK // 64):
                x = fx.Int32(
                    buffer_ops.buffer_load(
                        idx_rsrc, row * fx.Index(TOPK) + fx.Index(c * 64) + lane, vec_width=1, dtype=fx.Int32
                    )
                )
                valid = ArithValue(x >= fx.Int32(0)) & ArithValue(x <= row_i32)
                target = fx.Index(valid.select(x, trash))
                one1.store(lds, [base + target])
            wait_lgkmcnt(0, memory=True)

            # 3. pack: the lane's own word from its 32 map dwords (each 0 or 1), OR-ed bit by bit. (Written as a
            # sum of the same terms, this kernel's object differed from build to build under this compiler:
            # the LLVM IR was identical, the backend's choice of add grouping was not. The OR form builds the
            # same bytes every time; the build command file stops if two builds differ.)
            words = []
            for c in range_constexpr(S_MAX // 32 // 64):
                w = fx.Index(c * 64) + lane
                acc = fx.Int32(0)
                for g in range_constexpr(8):
                    d = Vec.load(v4i32, lds, [base + w * fx.Index(32) + fx.Index(g * 4)])
                    for t in range_constexpr(4):
                        bit = g * 4 + t
                        weight = (1 << bit) if bit < 31 else -(1 << 31)
                        acc = acc | (fx.Int32(d[t]) * fx.Int32(weight))
                words.append((w, acc))
            wait_lgkmcnt(0, memory=True)

            # 4. store: one word per lane, only words inside the row
            # A lane whose word lies past the row's s/32 words is SWITCHED OFF at the store by the execution mask:
            # no store of it exists. (A masked store would move an off lane's store to a far offset and rely on
            # the descriptor's range check dropping it; this form relies on nothing there.)
            for w, acc in words:
                _store_word(acc, (row * words_per_row + w) * fx.Index(4), ArithValue(w < words_per_row))

    @flyc.jit
    def launch_k2v0_mask(IDX: fx.Tensor, MASK: fx.Tensor, seq_len: fx.Int32, stream: fx.Stream):
        # Not used by the wrapper (kernel.py launches the built object itself); this is the entry the
        # build compiles. The grid: one workgroup per 16 rows.
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        k2v0_mask_kernel(
            IDX,
            MASK,
            seq_len,
            value_attrs={"rocdl.flat_work_group_size": f"{int(BLOCK)},{int(BLOCK)}"},
        ).launch(grid=(fx.Index(seq_len) // fx.Index(ROWS_PER_WG), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    def _compile(*args):
        return flyc.compile(launch_k2v0_mask, *args)

    return _compile
