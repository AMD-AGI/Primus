#!/usr/bin/env python3
"""Emit k1v0.s: the DSA indexer's fused score kernel for gfx950 (K1 v0).

Usage: python3 gen_k1v0.py > k1v0.s
Deterministic: the output depends on this file only. kernel.py never imports or runs it.

Provenance (kept in the emitted text's header too): the tile's mechanics are adapted from the schedule of
AITER's kernel bf16gemm_bf16_tn_256x256 (MIT licence; its notice is in the emitted text's header).
"""

NAME = "k1v0_score"
HEADS = 32
LDS_BYTES = 131840  # 103 x 1280; 4 waves x 32768 used
WAVE_LDS = 32768  # per wave: key region [0, 16384), query region [16384, 32768)
QREG = 16384

# ---- SGPRs
S_KARG = "s[0:1]"
S_X, S_Y = "s2", "s3"
D_OUT, D_Q, D_K, D_W = "s[4:7]", "s[8:11]", "s[12:15]", "s[16:19]"
S_S, S_FULL, S_WAVE, S_U, S_I0, S_J0, S_HEAD, S_T, S_LDS, S_QSTEP, S_T2, S_T3, S_WSTEP = (
    "s20",
    "s21",
    "s22",
    "s23",
    "s24",
    "s25",
    "s26",
    "s27",
    "s28",
    "s29",
    "s30",
    "s31",
    "s32",
)
S_MASK = "s[34:35]"
NEXT_FREE_SGPR = 36

# ---- VGPRs
V_LANE, V_L16, V_LDIV, V_T, V_NEG = 0, 1, 2, 3, 4
V_OUT = 5  # 5..8   store address, one per query block; written once
V_LDSB = 9  # LDS base vector: 32768 * wave + 16 * lane
V_D = 10  # (i0 - j0) + (l mod 16) - 4 * (l div 16)
V_Q = 11  # 11..14 query global offsets, one per query block; written once
V_WOFF = 15  # 15..18 weight global offsets, one per query block; written once
V_W = 19  # 19..22 weights of the current head
V_WN = 23  # 23..26 weights of the next head (loaded early, copied after the wait)
V_TMP = 27  # 27..30: key global offsets in the entry (before any other use), then M1/M2 temporaries
V_KEY = 32  # 32..95   key fragments (kb, f): 4 registers each; stationary for the 32 heads
V_QRY = 96  # 96..159  query fragments (qb, f) of the current head
V_ST = 160  # 160..223 R1's state, block (kb, qb), register r
NEXT_FREE_VGPR_ARCH = 224
N_ACC = 64


def key(kb, f):
    return V_KEY + 4 * (4 * kb + f)


def qry(qb, f):
    return V_QRY + 4 * (4 * qb + f)


def blk(kb, qb):
    return 4 * kb + qb


def st(kb, qb, r):
    return V_ST + 4 * blk(kb, qb) + r


def acc(kb, qb):
    return 4 * blk(kb, qb)


def vr(a):
    return "v[%d:%d]" % (a, a + 3)


def ar(a):
    return "a[%d:%d]" % (a, a + 3)


out = []


def e(s):
    out.append("  " + s)


def lab(s):
    out.append(s + ":")


def c(s):
    out.append("  // " + s)


HEADER = """\
// k1v0.s: the DSA indexer's fused score kernel (the 32 heads' scores, ReLU, head weights and causal mask in one
// code object). gfx950.
// Emitted by gen_k1v0.py; edit the generator, not this text.
//
// PROVENANCE. The tile's mechanics (the entry's argument loads and work-item split, the buffer
// descriptors and their advance, the M0 write and LDS-DMA load, the ds_read_b128 fragment read, the
// MFMA instruction and its register groups, the final wait, the kernel descriptor block) are adapted
// from the schedule of AITER's kernel bf16gemm_bf16_tn_256x256. That kernel's licence notice:
//
//   Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
//   MIT License
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// Kernel arguments (40 bytes): q, k, w, out (four 8-byte device addresses), s (u32), full_write (u32).
// Workgroup (x, y), 256 threads = 4 waves; wave b owns the unit of query rows 64y .. 64y+63 and keys
// 64U .. 64U+63, U = 4x + b. Waves share nothing: no s_barrier, wave b's LDS bytes are
// [32768 b, 32768 b + 32768). EXEC is never written. The workgroup decides: 4x <= y: its four waves
// compute (a wave with U > y stores -inf everywhere by its own select); 4x > y: its four waves are
// absent (full_write = 0: they end; else they store -inf).
"""


def emit():
    out.append(HEADER.rstrip("\n"))
    out.append('.amdgcn_target "amdgcn-amd-amdhsa--gfx950"')
    out.append(".text")
    out.append(".globl %s" % NAME)
    out.append(".p2align 8")
    out.append(".type %s,@function" % NAME)
    lab(NAME)
    c("ENTRY (adapted from the AITER tile). Kernel arguments, wave and lane.")
    e("s_load_dwordx2 s[8:9], %s, 0" % S_KARG)  # q
    e("s_load_dwordx2 s[12:13], %s, 8" % S_KARG)  # k
    e("s_load_dwordx2 s[16:17], %s, 16" % S_KARG)  # w
    e("s_load_dwordx2 s[4:5], %s, 24" % S_KARG)  # out
    e("s_load_dword %s, %s, 32" % (S_S, S_KARG))
    e("s_load_dword %s, %s, 36" % (S_FULL, S_KARG))
    e("v_lshrrev_b32_e32 v%d, 6, v%d" % (V_L16, V_LANE))
    e("v_and_b32_e32 v%d, 63, v%d" % (V_LANE, V_LANE))
    e("v_readfirstlane_b32 %s, v%d" % (S_WAVE, V_L16))
    e("s_waitcnt lgkmcnt(0)")
    c("the unit: U = 4x + wave; i0 = 64y; j0 = 64U")
    e("s_lshl_b32 %s, %s, 2" % (S_U, S_X))
    e("s_add_u32 %s, %s, %s" % (S_U, S_U, S_WAVE))
    e("s_lshl_b32 %s, %s, 6" % (S_I0, S_Y))
    e("s_lshl_b32 %s, %s, 6" % (S_J0, S_U))
    c("the output's descriptor (adapted from the AITER tile); num_records = 4 s s bytes")
    e("s_mov_b32 s7, 0x20000")
    e("s_and_b32 s5, s5, 0xffff")
    e("s_or_b32 s5, s5, 0x40000")
    e("s_mul_i32 s6, %s, %s" % (S_S, S_S))
    e("s_lshl_b32 s6, s6, 2")
    c("lane pieces: l mod 16, l div 16")
    e("v_and_b32_e32 v%d, 15, v%d" % (V_L16, V_LANE))
    e("v_lshrrev_b32_e32 v%d, 4, v%d" % (V_LDIV, V_LANE))
    c("store addresses, one register per query block, written once and never again:")
    c("  (i0 + 16 qb + l mod 16) * 4s + 4 j0 + 16 (l div 16); the key block goes in the store's offset field")
    e("s_lshl_b32 %s, %s, 2" % (S_T, S_S))  # 4s
    e("v_add_u32_e32 v%d, %s, v%d" % (V_T, S_I0, V_L16))
    e("v_mul_lo_u32 v%d, v%d, %s" % (V_T, V_T, S_T))
    e("v_lshlrev_b32_e32 v%d, 4, v%d" % (V_NEG, V_LDIV))
    e("s_lshl_b32 %s, %s, 2" % (S_T2, S_J0))  # 4 j0
    e("v_add_u32_e32 v%d, %s, v%d" % (V_NEG, S_T2, V_NEG))
    e("v_add_u32_e32 v%d, v%d, v%d" % (V_OUT, V_T, V_NEG))
    e("s_lshl_b32 %s, %s, 6" % (S_T3, S_S))  # 16 rows = 64 s bytes
    for qb in range(1, 4):
        e("v_add_u32_e32 v%d, %s, v%d" % (V_OUT + qb, S_T3, V_OUT + qb - 1))
    c(
        "THE DECISION, PER WORKGROUP (the same in its four waves): 4x <= y computes; 4x > y: all four units are absent"
    )
    e("s_lshl_b32 %s, %s, 2" % (S_T, S_X))
    e("s_cmp_le_u32 %s, %s" % (S_T, S_Y))
    e("s_cbranch_scc0 label_absent")

    c("COMPUTE PATH. Descriptors of q, k, w (adapted from the AITER tile); num_records in bytes")
    for w3, w1 in (("s11", "s9"), ("s15", "s13"), ("s19", "s17")):
        e("s_mov_b32 %s, 0x20000" % w3)
        e("s_and_b32 %s, %s, 0xffff" % (w1, w1))
        e("s_or_b32 %s, %s, 0x40000" % (w1, w1))
    e("s_lshl_b32 s10, %s, 13" % S_S)  # q: 8192 s
    e("s_lshl_b32 s14, %s, 8" % S_S)  # k: 256 s
    e("s_lshl_b32 s18, %s, 7" % S_S)  # w: 128 s
    e("s_mov_b32 %s, 0x100" % S_QSTEP)  # one head of q: 256 bytes
    e("s_mov_b32 %s, 4" % S_WSTEP)  # one head of w: 4 bytes
    c("LDS base vector: 32768 wave + 16 lane")
    e("s_lshl_b32 %s, %s, 15" % (S_LDS, S_WAVE))
    e("v_lshlrev_b32_e32 v%d, 4, v%d" % (V_LDSB, V_LANE))
    e("v_add_u32_e32 v%d, %s, v%d" % (V_LDSB, S_LDS, V_LDSB))
    c("D = (i0 - j0) + (l mod 16) - 4 (l div 16): i - j of register 0 of block (0, 0)")
    e("s_sub_u32 %s, %s, %s" % (S_T, S_I0, S_J0))
    e("v_lshlrev_b32_e32 v%d, 2, v%d" % (V_T, V_LDIV))
    e("v_sub_u32_e32 v%d, v%d, v%d" % (V_D, V_L16, V_T))
    e("v_add_u32_e32 v%d, %s, v%d" % (V_D, S_T, V_D))
    c("query offsets: (i0 + 16 qb + l mod 16) * 8192 + 16 (l div 16)")
    e("v_add_u32_e32 v%d, %s, v%d" % (V_T, S_I0, V_L16))
    e("v_lshlrev_b32_e32 v%d, 13, v%d" % (V_Q, V_T))
    e("v_lshlrev_b32_e32 v%d, 4, v%d" % (V_NEG, V_LDIV))
    e("v_add_u32_e32 v%d, v%d, v%d" % (V_Q, V_Q, V_NEG))
    e("s_mov_b32 %s, 0x20000" % S_T)
    for qb in range(1, 4):
        e("v_add_u32_e32 v%d, %s, v%d" % (V_Q + qb, S_T, V_Q + qb - 1))
    c("weight offsets: (i0 + 16 qb + l mod 16) * 128")
    e("v_lshlrev_b32_e32 v%d, 7, v%d" % (V_WOFF, V_T))
    e("s_mov_b32 %s, 0x800" % S_T)
    for qb in range(1, 4):
        e("v_add_u32_e32 v%d, %s, v%d" % (V_WOFF + qb, S_T, V_WOFF + qb - 1))
    c("key offsets: (j0 + 16 kb + l mod 16) * 256 + 16 (l div 16)")
    e("v_add_u32_e32 v%d, %s, v%d" % (V_T, S_J0, V_L16))
    e("v_lshlrev_b32_e32 v%d, 8, v%d" % (V_TMP, V_T))
    e("v_add_u32_e32 v%d, v%d, v%d" % (V_TMP, V_TMP, V_NEG))
    e("s_mov_b32 %s, 0x1000" % S_T)
    for kb in range(1, 4):
        e("v_add_u32_e32 v%d, %s, v%d" % (V_TMP + kb, S_T, V_TMP + kb - 1))

    c("FIRST LOADS. Keys: 16 LDS-DMA loads, one fragment each, into the wave's key region (once per unit).")
    c(
        "  (adapted from the AITER tile.) The offset field is added to the LDS address too, so M0 is lowered by it."
    )
    for kb in range(4):
        for f in range(4):
            t = 4 * kb + f
            e("s_add_u32 m0, 0x%x, %s" % (1024 * t - 64 * f, S_LDS))
            e("buffer_load_dwordx4 v%d, %s, 0 offen offset:%d lds" % (V_TMP + kb, D_K, 64 * f))
    c("queries of head 0 into the wave's query region; weights of head 0")
    qloads()
    wloads()
    c("R1's state: +0.0, written once")
    for i in range(64):
        e("v_mov_b32_e32 v%d, 0" % (V_ST + i))
    e("s_waitcnt vmcnt(0)")
    c("the 16 key fragments, read ONCE into registers (adapted from the AITER tile)")
    for kb in range(4):
        for f in range(4):
            e("ds_read_b128 %s, v%d offset:%d" % (vr(key(kb, f)), V_LDSB, 1024 * (4 * kb + f)))
    e("s_waitcnt lgkmcnt(0)")
    e("s_mov_b32 %s, 0" % S_HEAD)

    lab("label_head")
    c(
        "HEAD LOOP, h = 0 .. 31. This head's queries are in the query region, its weights in v%d..v%d."
        % (V_WN, V_WN + 3)
    )
    e("s_waitcnt vmcnt(0)")
    for qb in range(4):
        for f in range(4):
            e("ds_read_b128 %s, v%d offset:%d" % (vr(qry(qb, f)), V_LDSB, QREG + 1024 * (4 * qb + f)))
    for qb in range(4):
        e("v_mov_b32_e32 v%d, v%d" % (V_W + qb, V_WN + qb))
    e("s_waitcnt lgkmcnt(0)")
    e("s_cmp_lt_u32 %s, %d" % (S_HEAD, HEADS - 1))
    e("s_cbranch_scc0 label_noload")
    c("h < 31: advance the q and w descriptors by one head (adapted from the AITER tile); 31 times in all")
    e("s_add_u32 s8, %s, s8" % S_QSTEP)
    e("s_addc_u32 s9, 0, s9")
    e("s_sub_u32 s10, s10, %s" % S_QSTEP)
    e("s_add_u32 s16, %s, s16" % S_WSTEP)
    e("s_addc_u32 s17, 0, s17")
    e("s_sub_u32 s18, s18, %s" % S_WSTEP)
    c("head h + 1's queries (the reads above have returned: lgkmcnt(0)) and weights")
    qloads()
    wloads()
    lab("label_mfma")
    c(
        "G: 64 MFMAs, K slices ascending; SrcA = key fragment, SrcB = query fragment; slice 0 starts from the constant 0"
    )
    for f in range(4):
        for kb in range(4):
            for qb in range(4):
                a = ar(acc(kb, qb))
                e(
                    "v_mfma_f32_16x16x32_bf16 %s, %s, %s, %s"
                    % (a, vr(key(kb, f)), vr(qry(qb, f)), "0" if f == 0 else a)
                )
    c(
        "20 wait states before the accumulator reads (the CDNA ISA guide's required wait states for MFMA results)"
    )
    for _ in range(20):
        e("s_nop 0")
    c(
        "M1, M2, R1 per accumulator register: read; max with 0; times the weight of the lane's query row; add into the state"
    )
    for kb in range(4):
        for qb in range(4):
            for r in range(4):
                t = V_TMP + r
                e("v_accvgpr_read_b32 v%d, a%d" % (t, acc(kb, qb) + r))
                e("v_max_f32_e32 v%d, 0, v%d" % (t, t))
                e("v_mul_f32_e32 v%d, v%d, v%d" % (t, t, V_W + qb))
                e("v_add_f32_e32 v%d, v%d, v%d" % (st(kb, qb, r), st(kb, qb, r), t))
    e("s_add_u32 %s, %s, 1" % (S_HEAD, S_HEAD))
    e("s_cmp_lt_u32 %s, %d" % (S_HEAD, HEADS))
    e("s_cbranch_scc1 label_head")

    c("V and W: per register, keep the score where i - j >= 0, else -inf; then the block's store.")
    c("  (in a unit with U > y, i - j <= -1 in every lane: all -inf)")
    e("v_mov_b32_e32 v%d, 0xff800000" % V_NEG)
    for kb in range(4):
        for qb in range(4):
            d = 16 * (qb - kb)
            e("v_add_u32_e32 v%d, 0x%x, v%d" % (V_T, d & 0xFFFFFFFF, V_D))
            for r in range(4):
                e("v_cmp_ge_i32_e64 %s, v%d, %d" % (S_MASK, V_T, r))
                e("v_cndmask_b32_e64 v%d, v%d, v%d, %s" % (st(kb, qb, r), V_NEG, st(kb, qb, r), S_MASK))
            e(
                "buffer_store_dwordx4 %s, v%d, %s, 0 offen offset:%d"
                % (vr(st(kb, qb, 0)), V_OUT + qb, D_OUT, 64 * kb)
            )
    lab("label_end")
    c("(adapted from the AITER tile)")
    e("s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)")
    e("s_endpgm")

    lab("label_noload")
    c(
        "the last head issues no load: 11 wait states between the query reads and the first MFMA on this path too"
    )
    for _ in range(11):
        e("s_nop 0")
    e("s_branch label_mfma")

    lab("label_absent")
    c(
        "ABSENT WORKGROUP (4x > y): no load, no compute. full_write = 0: end. full_write != 0: 16 stores of -inf, end."
    )
    e("s_cmp_eq_u32 %s, 0" % S_FULL)
    e("s_cbranch_scc1 label_end")
    for i in range(4):
        e("v_mov_b32_e32 v%d, 0xff800000" % (V_KEY + i))
    for kb in range(4):
        for qb in range(4):
            e("buffer_store_dwordx4 %s, v%d, %s, 0 offen offset:%d" % (vr(V_KEY), V_OUT + qb, D_OUT, 64 * kb))
    e("s_branch label_end")
    out.append(".Lfunc_end_%s:" % NAME)
    out.append(".size %s, .Lfunc_end_%s-%s" % (NAME, NAME, NAME))
    out.append("")
    desc()


def qloads():
    for qb in range(4):
        for f in range(4):
            t = 4 * qb + f
            e("s_add_u32 m0, 0x%x, %s" % (QREG + 1024 * t - 64 * f, S_LDS))
            e("buffer_load_dwordx4 v%d, %s, 0 offen offset:%d lds" % (V_Q + qb, D_Q, 64 * f))


def wloads():
    for qb in range(4):
        e("buffer_load_dword v%d, v%d, %s, 0 offen" % (V_WN + qb, V_WOFF + qb, D_W))


def desc():
    total = NEXT_FREE_VGPR_ARCH + N_ACC
    out.append(".rodata")
    out.append(".p2align 6")
    out.append(".amdhsa_kernel %s" % NAME)
    for k, v in (
        ("group_segment_fixed_size", LDS_BYTES),
        ("private_segment_fixed_size", 0),
        ("kernarg_size", 40),
        ("user_sgpr_count", 2),
        ("user_sgpr_kernarg_segment_ptr", 1),
        ("system_sgpr_workgroup_id_x", 1),
        ("system_sgpr_workgroup_id_y", 1),
        ("system_sgpr_workgroup_id_z", 0),
        ("system_vgpr_workitem_id", 0),
        ("next_free_vgpr", total),
        ("next_free_sgpr", NEXT_FREE_SGPR),
        ("accum_offset", NEXT_FREE_VGPR_ARCH),
        ("reserve_vcc", 1),
        ("float_denorm_mode_32", 3),
        ("float_denorm_mode_16_64", 3),
        ("dx10_clamp", 0),
        ("ieee_mode", 0),
    ):
        out.append("  .amdhsa_%s %d" % (k, v))
    out.append(".end_amdhsa_kernel")
    out.append("")
    out.append(".amdgpu_metadata")
    out.append("---")
    out.append("amdhsa.version: [ 1, 2 ]")
    out.append("amdhsa.kernels:")
    out.append("  - .name:            %s" % NAME)
    out.append("    .symbol:          %s.kd" % NAME)
    out.append("    .kernarg_segment_size: 40")
    out.append("    .kernarg_segment_align: 8")
    out.append("    .group_segment_fixed_size: %d" % LDS_BYTES)
    out.append("    .private_segment_fixed_size: 0")
    out.append("    .wavefront_size:  64")
    out.append("    .sgpr_count:      %d" % NEXT_FREE_SGPR)
    out.append("    .vgpr_count:      %d" % total)
    out.append("    .agpr_count:      %d" % N_ACC)
    out.append("    .max_flat_workgroup_size: 256")
    out.append("    .reqd_workgroup_size: [ 256, 1, 1 ]")
    out.append("    .args:")
    off = 0
    for n, acc_ in (("q", "read_only"), ("k", "read_only"), ("w", "read_only"), ("out", "read_write")):
        out.append("      - .name:           %s" % n)
        out.append("        .offset:         %d" % off)
        out.append("        .size:           8")
        out.append("        .value_kind:     global_buffer")
        out.append("        .address_space:  global")
        out.append("        .actual_access:  %s" % acc_)
        off += 8
    for n in ("s", "full_write"):
        out.append("      - .name:           %s" % n)
        out.append("        .offset:         %d" % off)
        out.append("        .size:           4")
        out.append("        .value_kind:     by_value")
        out.append("        .value_type:     i32")
        off += 4
    out.append("...")
    out.append(".end_amdgpu_metadata")


if __name__ == "__main__":
    emit()
    open(1, "w", encoding="utf-8", newline="\n", closefd=False).write(
        "\n".join(out) + "\n"
    )  # UTF-8 bytes whatever the locale
