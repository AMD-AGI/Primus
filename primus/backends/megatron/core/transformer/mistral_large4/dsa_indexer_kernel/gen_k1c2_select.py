#!/usr/bin/env python3
"""The generator of the DSA indexer's select kernel text (k1c2_select.s): each row's top 2048 of the score matrix.

Written for this work from the ISA's text and the assembler's public guide; it takes no line from any other
kernel's text. It imports only sys, reads no file and no environment, and is never imported or run by the
wrapper (kernel.py).

    python3 gen_k1c2_select.py > k1c2_select.s

NOP_FORM below sets how every run of n wait states is written: n times "s_nop 0" (used; the form whose wait-state
count was measured on MI355X), or one "s_nop n-1" (kept as code, not used). Changing it changes the emitted text
and the code object.
"""
import sys

NOP_FORM = "nop0"  # "nop0": n times s_nop 0 (used); "nopk": one s_nop n-1 (not used)

# ---- sizes and wait states -----------------------------------------------------------
TOPK = 2048
GROUPS = 8  # groups of 16 key registers (1,024 elements each)
VEC_PER_GROUP = 16
E_BATCH = 8  # key registers per emit batch
E_BATCHES = GROUPS * VEC_PER_GROUP // E_BATCH
W_VS = 5  # chosen; no stated count for this pair
W_SV = 2  # chosen; no stated count for this pair
W_MASK = 2  # the ISA guide's VALU write of an SGPR read by a VALU (measured 0 for these forms; kept)
W_DATA = 2  # the ISA guide's store data write-after-read (stated for wider stores; kept)
W_DESC = 5  # before the first memory instruction that reads a descriptor written by scalar instructions
DROPPED = 8192  # the offset of an unselected lane: the first byte past the output row's bound

# ---- registers ----------------------------------------------------------------------
V_L, V_LLO, V_LHI = 0, 1, 2
V_A0 = 3  # A_g = v(3 + g), g = 0 .. 7
V_JC, V_JD, V_T0, V_T1, V_DROP = 11, 12, 13, 14, 15
V_K0 = 16  # K_v = v(16 + v), v = 0 .. 127
NEXT_FREE_VGPR = V_K0 + GROUPS * VEC_PER_GROUP  # 144

S_I, S_S = 2, 3  # s[0:1] the kernel-argument pointer; s2 the work-group id x
S_RD, S_WR = 4, 8  # the read descriptor s[4:7], the output descriptor s[8:11]
S_WADDR, S_OADDR = 12, 14
S_TRIAL, S_T, S_CNT, S_BIT, S_NEED, S_REQ, S_NBEF, S_NG, S_LEN, S_TMP = 16, 17, 18, 19, 20, 21, 22, 23, 24, 25
S_TP, S_SEL = 26, 28  # working pairs
S_P0 = 32  # the batch pairs s[32:79]
NEXT_FREE_SGPR = 80

out = []


def emit(line=""):
    out.append(line)


def ins(text):
    emit("  " + text)


def key(v):
    return "v%d" % (V_K0 + v)


def pair(n):
    return "s[%d:%d]" % (S_P0 + 2 * n, S_P0 + 2 * n + 1)


def lo(n):
    return "s%d" % (S_P0 + 2 * n)


def hi(n):
    return "s%d" % (S_P0 + 2 * n + 1)


def nops(n, what):
    """n wait states of no-ops alone, in the one form NOP_FORM names."""
    emit("  // %s: %d wait states, no-ops alone" % (what, n))
    if NOP_FORM == "nop0":
        for _ in range(n):
            ins("s_nop 0")
    elif NOP_FORM == "nopk":
        ins("s_nop %d" % (n - 1))
    else:
        raise ValueError("NOP_FORM")


def run_wvs():
    nops(W_VS, "W_VS: the last compare of the batch to the first scalar read of a pair")


def exit_on_ng(g, label):
    """leave the chain after group g if the row has no later group (tests the row index only)."""
    if 2 <= g <= GROUPS - 2:
        ins("s_cmp_le_u32 s%d, %d" % (S_NG, g + 1))
        ins("s_cbranch_scc1 %s" % label)


def generate():
    emit(
        "// k1c2_select.s: the DSA indexer's select kernel (each row's top 2048 of the score matrix). gfx950."
    )
    emit("// Emitted by gen_k1c2_select.py; edit the generator, not this text.")
    emit("// Written for this work: no line taken from another kernel's text.")
    emit("// The entry and the descriptor block follow the assembler's public guide.")
    emit("//")
    emit(
        "// Kernel arguments (24 bytes): the score matrix's address (8), the output's address (8), s (u32), padding."
    )
    emit("// One workgroup of 64 threads = one wave = one row i (the work-group id x). No LDS, no barrier;")
    emit("// the execution mask is never written. Rows i <= 2047: the short path, no load. Rows i >= 2048:")
    emit("// groups 0 .. ng-1 of 16 key registers, ng = i / 1024 + 1.")
    emit('.amdgcn_target "amdgcn-amd-amdhsa--gfx950"')
    emit(".text")
    emit(".globl k1c2_select")
    emit(".p2align 8")
    emit(".type k1c2_select,@function")
    emit("k1c2_select:")
    emit("  // ENTRY: the kernel arguments; the lane; the row's length; the output descriptor")
    ins("s_load_dwordx2 s[%d:%d], s[0:1], 0" % (S_WADDR, S_WADDR + 1))
    ins("s_load_dwordx2 s[%d:%d], s[0:1], 8" % (S_OADDR, S_OADDR + 1))
    ins("s_load_dword s%d, s[0:1], 16" % S_S)
    emit("  // the lane: register 0 holds the packed work-item ids; x is bits 0:9")
    ins("v_and_b32_e32 v%d, 0x3ff, v%d" % (V_L, V_L))
    ins("s_waitcnt lgkmcnt(0)")
    ins("s_add_u32 s%d, s%d, 1" % (S_LEN, S_I))
    emit("  // the output descriptor: base O + 8192 i, num_records 8192 bytes, stride field 0")
    ins("s_lshl_b32 s%d, s%d, 13" % (S_TMP, S_I))
    ins("s_add_u32 s%d, s%d, s%d" % (S_WR, S_OADDR, S_TMP))
    ins("s_addc_u32 s%d, s%d, 0" % (S_WR + 1, S_OADDR + 1))
    ins("s_and_b32 s%d, s%d, 0xffff" % (S_WR + 1, S_WR + 1))
    ins("s_mov_b32 s%d, 0x2000" % (S_WR + 2))
    ins("s_mov_b32 s%d, 0x20000" % (S_WR + 3))
    emit("  // the address registers A_g = 4 l + 4096 g, written once; the dropped offset")
    ins("v_lshlrev_b32_e32 v%d, 2, v%d" % (V_A0, V_L))
    for g in range(1, GROUPS):
        ins("v_add_u32_e32 v%d, 0x%x, v%d" % (V_A0 + g, 4096 * g, V_A0))
    ins("v_mov_b32_e32 v%d, 0x%x" % (V_DROP, DROPPED))
    ins("v_mov_b32_e32 v%d, v%d" % (V_JC, V_L))
    emit("  // B1: the row class (tests the row index)")
    ins("s_cmp_gt_u32 s%d, %d" % (S_I, TOPK - 1))
    ins("s_cbranch_scc1 label_full")

    # ---------------- the short path ----------------
    emit("label_short:")
    nops(W_DESC, "the output descriptor's last scalar write to the first store")
    for v in range(32):
        emit("label_S_%d:" % v)
        ins("v_cmp_ge_i32_e64 %s, v%d, s%d" % (pair(0), V_JC, S_LEN))
        nops(W_MASK, "the position compare to the conditional move")
        ins("v_cndmask_b32_e64 v%d, v%d, -1, %s" % (V_T0, V_JC, pair(0)))
        ins(
            "buffer_store_dword v%d, v%d, s[%d:%d], 0 offen offset:%d"
            % (V_T0, V_A0 + v // 16, S_WR, S_WR + 3, 256 * (v % 16))
        )
        nops(W_DATA, "the store to the next write of its data register")
        ins("v_add_u32_e32 v%d, 64, v%d" % (V_JC, V_JC))
    ins("s_waitcnt vmcnt(0)")
    ins("s_endpgm")

    # ---------------- the full path ----------------
    emit("label_full:")
    emit(
        "  // ng = i / 1024 + 1; the read descriptor: base W + 4 s i, num_records 4 (i + 1) bytes, stride field 0"
    )
    ins("s_lshr_b32 s%d, s%d, 10" % (S_NG, S_I))
    ins("s_add_u32 s%d, s%d, 1" % (S_NG, S_NG))
    ins("s_mul_i32 s%d, s%d, s%d" % (S_TMP, S_S, S_I))
    ins("s_lshl_b32 s%d, s%d, 2" % (S_TMP, S_TMP))
    ins("s_add_u32 s%d, s%d, s%d" % (S_RD, S_WADDR, S_TMP))
    ins("s_addc_u32 s%d, s%d, 0" % (S_RD + 1, S_WADDR + 1))
    ins("s_and_b32 s%d, s%d, 0xffff" % (S_RD + 1, S_RD + 1))
    ins("s_lshl_b32 s%d, s%d, 2" % (S_RD + 2, S_LEN))
    ins("s_mov_b32 s%d, 0x20000" % (S_RD + 3))
    nops(W_DESC, "the descriptors' last scalar write to the first load")
    for g in range(GROUPS):
        emit("label_L_%d:" % g)
        for k in range(VEC_PER_GROUP):
            ins(
                "buffer_load_dword %s, v%d, s[%d:%d], 0 offen offset:%d"
                % (key(16 * g + k), V_A0 + g, S_RD, S_RD + 3, 256 * k)
            )
        if g >= 2:
            ins("s_waitcnt vmcnt(32)")
        exit_on_ng(g, "label_loaded")
    emit("label_loaded:")
    emit("  // the prefix masks: L_lo, L_hi hold the bits of the lanes below l")
    ins("v_mov_b32_e32 v%d, 1" % V_T1)
    ins("v_lshlrev_b32_e32 v%d, v%d, v%d" % (V_T1, V_L, V_T1))
    ins("v_add_u32_e32 v%d, -1, v%d" % (V_T1, V_T1))
    ins("v_cmp_ge_i32_e64 %s, v%d, 32" % (pair(0), V_L))
    nops(W_MASK, "the compare to the conditional moves")
    ins("v_cndmask_b32_e64 v%d, v%d, -1, %s" % (V_LLO, V_T1, pair(0)))
    ins("v_cndmask_b32_e64 v%d, 0, v%d, %s" % (V_LHI, V_T1, pair(0)))
    emit("  // no key register is read before this wait")
    ins("s_waitcnt vmcnt(0)")
    for g in range(GROUPS):
        emit("label_K_%d:" % g)
        for k in range(VEC_PER_GROUP):
            kv = key(16 * g + k)
            ins("v_ashrrev_i32_e32 v%d, 31, %s" % (V_T0, kv))
            ins("v_or_b32_e32 v%d, 0x80000000, v%d" % (V_T0, V_T0))
            ins("v_xor_b32_e32 %s, %s, v%d" % (kv, kv, V_T0))
            ins("v_cmp_ge_i32_e64 %s, v%d, s%d" % (pair(k), V_JC, S_LEN))
            ins("v_add_u32_e32 v%d, 64, v%d" % (V_JC, V_JC))
        nops(W_MASK, "the position compares to the conditional moves")
        for k in range(VEC_PER_GROUP):
            kv = key(16 * g + k)
            ins("v_cndmask_b32_e64 %s, %s, 0, %s" % (kv, kv, pair(k)))
        exit_on_ng(g, "label_keyed")
    emit("label_keyed:")
    emit("  // T: 32 steps, most significant bit first")
    ins("s_mov_b32 s%d, 0" % S_T)
    ins("s_mov_b32 s%d, 0x80000000" % S_BIT)
    emit("label_step:")
    ins("s_or_b32 s%d, s%d, s%d" % (S_TRIAL, S_T, S_BIT))
    ins("s_mov_b32 s%d, 0" % S_CNT)
    nops(W_SV, "W_SV: the trial's scalar write to the first compare")
    for g in range(GROUPS):
        emit("label_T_%d:" % g)
        for k in range(VEC_PER_GROUP):
            ins("v_cmp_ge_u32_e64 %s, %s, s%d" % (pair(k), key(16 * g + k), S_TRIAL))
        run_wvs()
        for k in range(VEC_PER_GROUP):
            ins("s_bcnt1_i32_b64 s%d, %s" % (S_TMP, pair(k)))
            ins("s_add_u32 s%d, s%d, s%d" % (S_CNT, S_CNT, S_TMP))
        exit_on_ng(g, "label_step_tail")
    emit("label_step_tail:")
    ins("s_cmp_ge_u32 s%d, %d" % (S_CNT, TOPK))
    ins("s_cselect_b32 s%d, s%d, s%d" % (S_T, S_TRIAL, S_T))
    ins("s_lshr_b32 s%d, s%d, 1" % (S_BIT, S_BIT))
    ins("s_cbranch_scc1 label_step")
    emit("  // C: n_gt, the count of keys above t")
    ins("s_mov_b32 s%d, 0" % S_NEED)
    nops(W_SV, "W_SV: t's scalar write to the first compare")
    for g in range(GROUPS):
        emit("label_C_%d:" % g)
        for k in range(VEC_PER_GROUP):
            ins("v_cmp_gt_u32_e64 %s, %s, s%d" % (pair(k), key(16 * g + k), S_T))
        run_wvs()
        for k in range(VEC_PER_GROUP):
            ins("s_bcnt1_i32_b64 s%d, %s" % (S_TMP, pair(k)))
            ins("s_add_u32 s%d, s%d, s%d" % (S_NEED, S_NEED, S_TMP))
        exit_on_ng(g, "label_counted")
    emit("label_counted:")
    emit("  // need = 2048 - n_gt; the running counts; the lanes' j for the compares and for the stores")
    ins("s_sub_u32 s%d, %d, s%d" % (S_NEED, TOPK, S_NEED))
    ins("s_mov_b32 s%d, 0" % S_REQ)
    ins("s_mov_b32 s%d, 0" % S_NBEF)
    ins("v_mov_b32_e32 v%d, v%d" % (V_JC, V_L))
    ins("v_mov_b32_e32 v%d, v%d" % (V_JD, V_L))
    for b in range(E_BATCHES):
        emit("label_E_%d:" % b)
        for k in range(E_BATCH):
            kv = key(E_BATCH * b + k)
            ins("v_cmp_gt_u32_e64 %s, %s, s%d" % (pair(k), kv, S_T))
            ins("v_cmp_eq_u32_e64 %s, %s, s%d" % (pair(E_BATCH + k), kv, S_T))
            ins("v_cmp_ge_i32_e64 %s, v%d, s%d" % (pair(2 * E_BATCH + k), V_JC, S_LEN))
            ins("v_add_u32_e32 v%d, 64, v%d" % (V_JC, V_JC))
        run_wvs()
        for k in range(E_BATCH):
            kv = key(E_BATCH * b + k)
            gt, eq, ab = k, E_BATCH + k, 2 * E_BATCH + k
            emit(
                "  // register %d of the row: remove the absent lanes; the tie rank; the select mask"
                % (E_BATCH * b + k)
            )
            ins("s_andn2_b64 %s, %s, %s" % (pair(eq), pair(eq), pair(ab)))
            ins("s_andn2_b64 %s, %s, %s" % (pair(gt), pair(gt), pair(ab)))
            nops(W_SV, "W_SV: the masks and the running counts to the vector instructions")
            ins("v_and_b32_e64 v%d, %s, v%d" % (V_T0, lo(eq), V_LLO))
            ins("v_bcnt_u32_b32_e64 v%d, v%d, s%d" % (V_T1, V_T0, S_REQ))
            ins("v_and_b32_e64 v%d, %s, v%d" % (V_T0, hi(eq), V_LHI))
            ins("v_bcnt_u32_b32_e64 v%d, v%d, v%d" % (V_T1, V_T0, V_T1))
            ins("v_cmp_lt_u32_e64 s[%d:%d], v%d, s%d" % (S_TP, S_TP + 1, V_T1, S_NEED))
            run_wvs()
            ins("s_and_b64 s[%d:%d], s[%d:%d], %s" % (S_TP, S_TP + 1, S_TP, S_TP + 1, pair(eq)))
            ins("s_or_b64 s[%d:%d], s[%d:%d], %s" % (S_SEL, S_SEL + 1, S_TP, S_TP + 1, pair(gt)))
            ins("s_bcnt1_i32_b64 s%d, %s" % (S_TMP, pair(eq)))
            ins("s_add_u32 s%d, s%d, s%d" % (S_REQ, S_REQ, S_TMP))
            nops(W_SV, "W_SV: the select mask to the vector instructions")
            emit(
                "  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset"
            )
            ins("v_and_b32_e64 v%d, s%d, v%d" % (V_T0, S_SEL, V_LLO))
            ins("v_bcnt_u32_b32_e64 v%d, v%d, s%d" % (V_T1, V_T0, S_NBEF))
            ins("v_and_b32_e64 v%d, s%d, v%d" % (V_T0, S_SEL + 1, V_LHI))
            ins("v_bcnt_u32_b32_e64 v%d, v%d, v%d" % (V_T1, V_T0, V_T1))
            ins("v_lshlrev_b32_e32 v%d, 2, v%d" % (V_T1, V_T1))
            ins("v_cndmask_b32_e64 %s, v%d, v%d, s[%d:%d]" % (kv, V_DROP, V_T1, S_SEL, S_SEL + 1))
            ins("buffer_store_dword v%d, %s, s[%d:%d], 0 offen" % (V_JD, kv, S_WR, S_WR + 3))
            nops(W_DATA, "the store to the next write of its data register")
            ins("v_add_u32_e32 v%d, 64, v%d" % (V_JD, V_JD))
            ins("s_bcnt1_i32_b64 s%d, s[%d:%d]" % (S_TMP, S_SEL, S_SEL + 1))
            ins("s_add_u32 s%d, s%d, s%d" % (S_NBEF, S_NBEF, S_TMP))
        if b % 4 == 3:
            ins("s_waitcnt vmcnt(0)")
        if b % 2 == 1:
            exit_on_ng(b // 2, "label_done")
    emit("label_done:")
    ins("s_waitcnt vmcnt(0)")
    ins("s_endpgm")
    emit(".Lk1c2_select_end:")
    emit("  .size k1c2_select, .Lk1c2_select_end-k1c2_select")
    emit("")
    emit(".rodata")
    emit(".p2align 6")
    emit(".amdhsa_kernel k1c2_select")
    emit("  .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    emit("  .amdhsa_user_sgpr_count 2")
    emit("  .amdhsa_kernarg_size 24")
    emit("  .amdhsa_next_free_vgpr %d" % NEXT_FREE_VGPR)
    emit("  .amdhsa_next_free_sgpr %d" % NEXT_FREE_SGPR)
    emit("  .amdhsa_accum_offset %d" % NEXT_FREE_VGPR)
    emit(".end_amdhsa_kernel")
    emit("")
    emit(".amdgpu_metadata")
    emit("---")
    emit("amdhsa.version:")
    emit("  - 1")
    emit("  - 2")
    emit("amdhsa.target: amdgcn-amd-amdhsa--gfx950")
    emit("amdhsa.kernels:")
    emit("  - .name: k1c2_select")
    emit("    .symbol: k1c2_select.kd")
    emit("    .kernarg_segment_size: 24")
    emit("    .group_segment_fixed_size: 0")
    emit("    .private_segment_fixed_size: 0")
    emit("    .kernarg_segment_align: 8")
    emit("    .wavefront_size: 64")
    emit("    .sgpr_count: %d" % NEXT_FREE_SGPR)
    emit("    .vgpr_count: %d" % NEXT_FREE_VGPR)
    emit("    .max_flat_workgroup_size: 64")
    emit("    .args:")
    emit("      - .size: 8")
    emit("        .offset: 0")
    emit("        .value_kind: global_buffer")
    emit("      - .size: 8")
    emit("        .offset: 8")
    emit("        .value_kind: global_buffer")
    emit("      - .size: 4")
    emit("        .offset: 16")
    emit("        .value_kind: by_value")
    emit("...")
    emit(".end_amdgpu_metadata")


def main(argv):
    if len(argv) > 1:
        sys.stderr.write("usage: gen_k1c2_select.py > k1c2_select.s\n")
        return 2
    generate()
    sys.stdout.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
