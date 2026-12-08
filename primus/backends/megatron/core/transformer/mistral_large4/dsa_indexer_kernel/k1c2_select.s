// k1c2_select.s: the DSA indexer's select kernel (each row's top 2048 of the score matrix). gfx950.
// Emitted by gen_k1c2_select.py; edit the generator, not this text.
// Written for this work: no line taken from another kernel's text.
// The entry and the descriptor block follow the assembler's public guide.
//
// Kernel arguments (24 bytes): the score matrix's address (8), the output's address (8), s (u32), padding.
// One workgroup of 64 threads = one wave = one row i (the work-group id x). No LDS, no barrier;
// the execution mask is never written. Rows i <= 2047: the short path, no load. Rows i >= 2048:
// groups 0 .. ng-1 of 16 key registers, ng = i / 1024 + 1.
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl k1c2_select
.p2align 8
.type k1c2_select,@function
k1c2_select:
  // ENTRY: the kernel arguments; the lane; the row's length; the output descriptor
  s_load_dwordx2 s[12:13], s[0:1], 0
  s_load_dwordx2 s[14:15], s[0:1], 8
  s_load_dword s3, s[0:1], 16
  // the lane: register 0 holds the packed work-item ids; x is bits 0:9
  v_and_b32_e32 v0, 0x3ff, v0
  s_waitcnt lgkmcnt(0)
  s_add_u32 s24, s2, 1
  // the output descriptor: base O + 8192 i, num_records 8192 bytes, stride field 0
  s_lshl_b32 s25, s2, 13
  s_add_u32 s8, s14, s25
  s_addc_u32 s9, s15, 0
  s_and_b32 s9, s9, 0xffff
  s_mov_b32 s10, 0x2000
  s_mov_b32 s11, 0x20000
  // the address registers A_g = 4 l + 4096 g, written once; the dropped offset
  v_lshlrev_b32_e32 v3, 2, v0
  v_add_u32_e32 v4, 0x1000, v3
  v_add_u32_e32 v5, 0x2000, v3
  v_add_u32_e32 v6, 0x3000, v3
  v_add_u32_e32 v7, 0x4000, v3
  v_add_u32_e32 v8, 0x5000, v3
  v_add_u32_e32 v9, 0x6000, v3
  v_add_u32_e32 v10, 0x7000, v3
  v_mov_b32_e32 v15, 0x2000
  v_mov_b32_e32 v11, v0
  // B1: the row class (tests the row index)
  s_cmp_gt_u32 s2, 2047
  s_cbranch_scc1 label_full
label_short:
  // the output descriptor's last scalar write to the first store: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
label_S_0:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:0
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_1:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:256
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_2:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:512
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_3:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:768
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_4:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:1024
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_5:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:1280
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_6:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:1536
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_7:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:1792
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_8:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:2048
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_9:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:2304
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_10:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:2560
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_11:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:2816
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_12:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:3072
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_13:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:3328
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_14:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:3584
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_15:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v3, s[8:11], 0 offen offset:3840
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_16:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:0
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_17:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:256
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_18:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:512
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_19:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:768
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_20:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:1024
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_21:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:1280
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_22:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:1536
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_23:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:1792
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_24:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:2048
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_25:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:2304
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_26:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:2560
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_27:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:2816
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_28:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:3072
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_29:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:3328
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_30:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:3584
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
label_S_31:
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  // the position compare to the conditional move: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v13, v11, -1, s[32:33]
  buffer_store_dword v13, v4, s[8:11], 0 offen offset:3840
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v11, 64, v11
  s_waitcnt vmcnt(0)
  s_endpgm
label_full:
  // ng = i / 1024 + 1; the read descriptor: base W + 4 s i, num_records 4 (i + 1) bytes, stride field 0
  s_lshr_b32 s23, s2, 10
  s_add_u32 s23, s23, 1
  s_mul_i32 s25, s3, s2
  s_lshl_b32 s25, s25, 2
  s_add_u32 s4, s12, s25
  s_addc_u32 s5, s13, 0
  s_and_b32 s5, s5, 0xffff
  s_lshl_b32 s6, s24, 2
  s_mov_b32 s7, 0x20000
  // the descriptors' last scalar write to the first load: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
label_L_0:
  buffer_load_dword v16, v3, s[4:7], 0 offen offset:0
  buffer_load_dword v17, v3, s[4:7], 0 offen offset:256
  buffer_load_dword v18, v3, s[4:7], 0 offen offset:512
  buffer_load_dword v19, v3, s[4:7], 0 offen offset:768
  buffer_load_dword v20, v3, s[4:7], 0 offen offset:1024
  buffer_load_dword v21, v3, s[4:7], 0 offen offset:1280
  buffer_load_dword v22, v3, s[4:7], 0 offen offset:1536
  buffer_load_dword v23, v3, s[4:7], 0 offen offset:1792
  buffer_load_dword v24, v3, s[4:7], 0 offen offset:2048
  buffer_load_dword v25, v3, s[4:7], 0 offen offset:2304
  buffer_load_dword v26, v3, s[4:7], 0 offen offset:2560
  buffer_load_dword v27, v3, s[4:7], 0 offen offset:2816
  buffer_load_dword v28, v3, s[4:7], 0 offen offset:3072
  buffer_load_dword v29, v3, s[4:7], 0 offen offset:3328
  buffer_load_dword v30, v3, s[4:7], 0 offen offset:3584
  buffer_load_dword v31, v3, s[4:7], 0 offen offset:3840
label_L_1:
  buffer_load_dword v32, v4, s[4:7], 0 offen offset:0
  buffer_load_dword v33, v4, s[4:7], 0 offen offset:256
  buffer_load_dword v34, v4, s[4:7], 0 offen offset:512
  buffer_load_dword v35, v4, s[4:7], 0 offen offset:768
  buffer_load_dword v36, v4, s[4:7], 0 offen offset:1024
  buffer_load_dword v37, v4, s[4:7], 0 offen offset:1280
  buffer_load_dword v38, v4, s[4:7], 0 offen offset:1536
  buffer_load_dword v39, v4, s[4:7], 0 offen offset:1792
  buffer_load_dword v40, v4, s[4:7], 0 offen offset:2048
  buffer_load_dword v41, v4, s[4:7], 0 offen offset:2304
  buffer_load_dword v42, v4, s[4:7], 0 offen offset:2560
  buffer_load_dword v43, v4, s[4:7], 0 offen offset:2816
  buffer_load_dword v44, v4, s[4:7], 0 offen offset:3072
  buffer_load_dword v45, v4, s[4:7], 0 offen offset:3328
  buffer_load_dword v46, v4, s[4:7], 0 offen offset:3584
  buffer_load_dword v47, v4, s[4:7], 0 offen offset:3840
label_L_2:
  buffer_load_dword v48, v5, s[4:7], 0 offen offset:0
  buffer_load_dword v49, v5, s[4:7], 0 offen offset:256
  buffer_load_dword v50, v5, s[4:7], 0 offen offset:512
  buffer_load_dword v51, v5, s[4:7], 0 offen offset:768
  buffer_load_dword v52, v5, s[4:7], 0 offen offset:1024
  buffer_load_dword v53, v5, s[4:7], 0 offen offset:1280
  buffer_load_dword v54, v5, s[4:7], 0 offen offset:1536
  buffer_load_dword v55, v5, s[4:7], 0 offen offset:1792
  buffer_load_dword v56, v5, s[4:7], 0 offen offset:2048
  buffer_load_dword v57, v5, s[4:7], 0 offen offset:2304
  buffer_load_dword v58, v5, s[4:7], 0 offen offset:2560
  buffer_load_dword v59, v5, s[4:7], 0 offen offset:2816
  buffer_load_dword v60, v5, s[4:7], 0 offen offset:3072
  buffer_load_dword v61, v5, s[4:7], 0 offen offset:3328
  buffer_load_dword v62, v5, s[4:7], 0 offen offset:3584
  buffer_load_dword v63, v5, s[4:7], 0 offen offset:3840
  s_waitcnt vmcnt(32)
  s_cmp_le_u32 s23, 3
  s_cbranch_scc1 label_loaded
label_L_3:
  buffer_load_dword v64, v6, s[4:7], 0 offen offset:0
  buffer_load_dword v65, v6, s[4:7], 0 offen offset:256
  buffer_load_dword v66, v6, s[4:7], 0 offen offset:512
  buffer_load_dword v67, v6, s[4:7], 0 offen offset:768
  buffer_load_dword v68, v6, s[4:7], 0 offen offset:1024
  buffer_load_dword v69, v6, s[4:7], 0 offen offset:1280
  buffer_load_dword v70, v6, s[4:7], 0 offen offset:1536
  buffer_load_dword v71, v6, s[4:7], 0 offen offset:1792
  buffer_load_dword v72, v6, s[4:7], 0 offen offset:2048
  buffer_load_dword v73, v6, s[4:7], 0 offen offset:2304
  buffer_load_dword v74, v6, s[4:7], 0 offen offset:2560
  buffer_load_dword v75, v6, s[4:7], 0 offen offset:2816
  buffer_load_dword v76, v6, s[4:7], 0 offen offset:3072
  buffer_load_dword v77, v6, s[4:7], 0 offen offset:3328
  buffer_load_dword v78, v6, s[4:7], 0 offen offset:3584
  buffer_load_dword v79, v6, s[4:7], 0 offen offset:3840
  s_waitcnt vmcnt(32)
  s_cmp_le_u32 s23, 4
  s_cbranch_scc1 label_loaded
label_L_4:
  buffer_load_dword v80, v7, s[4:7], 0 offen offset:0
  buffer_load_dword v81, v7, s[4:7], 0 offen offset:256
  buffer_load_dword v82, v7, s[4:7], 0 offen offset:512
  buffer_load_dword v83, v7, s[4:7], 0 offen offset:768
  buffer_load_dword v84, v7, s[4:7], 0 offen offset:1024
  buffer_load_dword v85, v7, s[4:7], 0 offen offset:1280
  buffer_load_dword v86, v7, s[4:7], 0 offen offset:1536
  buffer_load_dword v87, v7, s[4:7], 0 offen offset:1792
  buffer_load_dword v88, v7, s[4:7], 0 offen offset:2048
  buffer_load_dword v89, v7, s[4:7], 0 offen offset:2304
  buffer_load_dword v90, v7, s[4:7], 0 offen offset:2560
  buffer_load_dword v91, v7, s[4:7], 0 offen offset:2816
  buffer_load_dword v92, v7, s[4:7], 0 offen offset:3072
  buffer_load_dword v93, v7, s[4:7], 0 offen offset:3328
  buffer_load_dword v94, v7, s[4:7], 0 offen offset:3584
  buffer_load_dword v95, v7, s[4:7], 0 offen offset:3840
  s_waitcnt vmcnt(32)
  s_cmp_le_u32 s23, 5
  s_cbranch_scc1 label_loaded
label_L_5:
  buffer_load_dword v96, v8, s[4:7], 0 offen offset:0
  buffer_load_dword v97, v8, s[4:7], 0 offen offset:256
  buffer_load_dword v98, v8, s[4:7], 0 offen offset:512
  buffer_load_dword v99, v8, s[4:7], 0 offen offset:768
  buffer_load_dword v100, v8, s[4:7], 0 offen offset:1024
  buffer_load_dword v101, v8, s[4:7], 0 offen offset:1280
  buffer_load_dword v102, v8, s[4:7], 0 offen offset:1536
  buffer_load_dword v103, v8, s[4:7], 0 offen offset:1792
  buffer_load_dword v104, v8, s[4:7], 0 offen offset:2048
  buffer_load_dword v105, v8, s[4:7], 0 offen offset:2304
  buffer_load_dword v106, v8, s[4:7], 0 offen offset:2560
  buffer_load_dword v107, v8, s[4:7], 0 offen offset:2816
  buffer_load_dword v108, v8, s[4:7], 0 offen offset:3072
  buffer_load_dword v109, v8, s[4:7], 0 offen offset:3328
  buffer_load_dword v110, v8, s[4:7], 0 offen offset:3584
  buffer_load_dword v111, v8, s[4:7], 0 offen offset:3840
  s_waitcnt vmcnt(32)
  s_cmp_le_u32 s23, 6
  s_cbranch_scc1 label_loaded
label_L_6:
  buffer_load_dword v112, v9, s[4:7], 0 offen offset:0
  buffer_load_dword v113, v9, s[4:7], 0 offen offset:256
  buffer_load_dword v114, v9, s[4:7], 0 offen offset:512
  buffer_load_dword v115, v9, s[4:7], 0 offen offset:768
  buffer_load_dword v116, v9, s[4:7], 0 offen offset:1024
  buffer_load_dword v117, v9, s[4:7], 0 offen offset:1280
  buffer_load_dword v118, v9, s[4:7], 0 offen offset:1536
  buffer_load_dword v119, v9, s[4:7], 0 offen offset:1792
  buffer_load_dword v120, v9, s[4:7], 0 offen offset:2048
  buffer_load_dword v121, v9, s[4:7], 0 offen offset:2304
  buffer_load_dword v122, v9, s[4:7], 0 offen offset:2560
  buffer_load_dword v123, v9, s[4:7], 0 offen offset:2816
  buffer_load_dword v124, v9, s[4:7], 0 offen offset:3072
  buffer_load_dword v125, v9, s[4:7], 0 offen offset:3328
  buffer_load_dword v126, v9, s[4:7], 0 offen offset:3584
  buffer_load_dword v127, v9, s[4:7], 0 offen offset:3840
  s_waitcnt vmcnt(32)
  s_cmp_le_u32 s23, 7
  s_cbranch_scc1 label_loaded
label_L_7:
  buffer_load_dword v128, v10, s[4:7], 0 offen offset:0
  buffer_load_dword v129, v10, s[4:7], 0 offen offset:256
  buffer_load_dword v130, v10, s[4:7], 0 offen offset:512
  buffer_load_dword v131, v10, s[4:7], 0 offen offset:768
  buffer_load_dword v132, v10, s[4:7], 0 offen offset:1024
  buffer_load_dword v133, v10, s[4:7], 0 offen offset:1280
  buffer_load_dword v134, v10, s[4:7], 0 offen offset:1536
  buffer_load_dword v135, v10, s[4:7], 0 offen offset:1792
  buffer_load_dword v136, v10, s[4:7], 0 offen offset:2048
  buffer_load_dword v137, v10, s[4:7], 0 offen offset:2304
  buffer_load_dword v138, v10, s[4:7], 0 offen offset:2560
  buffer_load_dword v139, v10, s[4:7], 0 offen offset:2816
  buffer_load_dword v140, v10, s[4:7], 0 offen offset:3072
  buffer_load_dword v141, v10, s[4:7], 0 offen offset:3328
  buffer_load_dword v142, v10, s[4:7], 0 offen offset:3584
  buffer_load_dword v143, v10, s[4:7], 0 offen offset:3840
  s_waitcnt vmcnt(32)
label_loaded:
  // the prefix masks: L_lo, L_hi hold the bits of the lanes below l
  v_mov_b32_e32 v14, 1
  v_lshlrev_b32_e32 v14, v0, v14
  v_add_u32_e32 v14, -1, v14
  v_cmp_ge_i32_e64 s[32:33], v0, 32
  // the compare to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v1, v14, -1, s[32:33]
  v_cndmask_b32_e64 v2, 0, v14, s[32:33]
  // no key register is read before this wait
  s_waitcnt vmcnt(0)
label_K_0:
  v_ashrrev_i32_e32 v13, 31, v16
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v16, v16, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v17
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v17, v17, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v18
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v18, v18, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v19
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v19, v19, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v20
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v20, v20, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v21
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v21, v21, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v22
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v22, v22, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v23
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v23, v23, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v24
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v24, v24, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v25
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v25, v25, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v26
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v26, v26, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v27
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v27, v27, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v28
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v28, v28, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v29
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v29, v29, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v30
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v30, v30, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v31
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v31, v31, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v16, v16, 0, s[32:33]
  v_cndmask_b32_e64 v17, v17, 0, s[34:35]
  v_cndmask_b32_e64 v18, v18, 0, s[36:37]
  v_cndmask_b32_e64 v19, v19, 0, s[38:39]
  v_cndmask_b32_e64 v20, v20, 0, s[40:41]
  v_cndmask_b32_e64 v21, v21, 0, s[42:43]
  v_cndmask_b32_e64 v22, v22, 0, s[44:45]
  v_cndmask_b32_e64 v23, v23, 0, s[46:47]
  v_cndmask_b32_e64 v24, v24, 0, s[48:49]
  v_cndmask_b32_e64 v25, v25, 0, s[50:51]
  v_cndmask_b32_e64 v26, v26, 0, s[52:53]
  v_cndmask_b32_e64 v27, v27, 0, s[54:55]
  v_cndmask_b32_e64 v28, v28, 0, s[56:57]
  v_cndmask_b32_e64 v29, v29, 0, s[58:59]
  v_cndmask_b32_e64 v30, v30, 0, s[60:61]
  v_cndmask_b32_e64 v31, v31, 0, s[62:63]
label_K_1:
  v_ashrrev_i32_e32 v13, 31, v32
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v32, v32, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v33
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v33, v33, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v34
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v34, v34, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v35
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v35, v35, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v36
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v36, v36, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v37
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v37, v37, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v38
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v38, v38, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v39
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v39, v39, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v40
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v40, v40, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v41
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v41, v41, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v42
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v42, v42, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v43
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v43, v43, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v44
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v44, v44, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v45
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v45, v45, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v46
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v46, v46, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v47
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v47, v47, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v32, v32, 0, s[32:33]
  v_cndmask_b32_e64 v33, v33, 0, s[34:35]
  v_cndmask_b32_e64 v34, v34, 0, s[36:37]
  v_cndmask_b32_e64 v35, v35, 0, s[38:39]
  v_cndmask_b32_e64 v36, v36, 0, s[40:41]
  v_cndmask_b32_e64 v37, v37, 0, s[42:43]
  v_cndmask_b32_e64 v38, v38, 0, s[44:45]
  v_cndmask_b32_e64 v39, v39, 0, s[46:47]
  v_cndmask_b32_e64 v40, v40, 0, s[48:49]
  v_cndmask_b32_e64 v41, v41, 0, s[50:51]
  v_cndmask_b32_e64 v42, v42, 0, s[52:53]
  v_cndmask_b32_e64 v43, v43, 0, s[54:55]
  v_cndmask_b32_e64 v44, v44, 0, s[56:57]
  v_cndmask_b32_e64 v45, v45, 0, s[58:59]
  v_cndmask_b32_e64 v46, v46, 0, s[60:61]
  v_cndmask_b32_e64 v47, v47, 0, s[62:63]
label_K_2:
  v_ashrrev_i32_e32 v13, 31, v48
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v48, v48, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v49
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v49, v49, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v50
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v50, v50, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v51
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v51, v51, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v52
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v52, v52, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v53
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v53, v53, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v54
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v54, v54, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v55
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v55, v55, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v56
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v56, v56, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v57
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v57, v57, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v58
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v58, v58, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v59
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v59, v59, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v60
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v60, v60, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v61
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v61, v61, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v62
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v62, v62, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v63
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v63, v63, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v48, v48, 0, s[32:33]
  v_cndmask_b32_e64 v49, v49, 0, s[34:35]
  v_cndmask_b32_e64 v50, v50, 0, s[36:37]
  v_cndmask_b32_e64 v51, v51, 0, s[38:39]
  v_cndmask_b32_e64 v52, v52, 0, s[40:41]
  v_cndmask_b32_e64 v53, v53, 0, s[42:43]
  v_cndmask_b32_e64 v54, v54, 0, s[44:45]
  v_cndmask_b32_e64 v55, v55, 0, s[46:47]
  v_cndmask_b32_e64 v56, v56, 0, s[48:49]
  v_cndmask_b32_e64 v57, v57, 0, s[50:51]
  v_cndmask_b32_e64 v58, v58, 0, s[52:53]
  v_cndmask_b32_e64 v59, v59, 0, s[54:55]
  v_cndmask_b32_e64 v60, v60, 0, s[56:57]
  v_cndmask_b32_e64 v61, v61, 0, s[58:59]
  v_cndmask_b32_e64 v62, v62, 0, s[60:61]
  v_cndmask_b32_e64 v63, v63, 0, s[62:63]
  s_cmp_le_u32 s23, 3
  s_cbranch_scc1 label_keyed
label_K_3:
  v_ashrrev_i32_e32 v13, 31, v64
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v64, v64, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v65
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v65, v65, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v66
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v66, v66, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v67
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v67, v67, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v68
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v68, v68, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v69
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v69, v69, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v70
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v70, v70, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v71
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v71, v71, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v72
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v72, v72, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v73
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v73, v73, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v74
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v74, v74, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v75
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v75, v75, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v76
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v76, v76, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v77
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v77, v77, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v78
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v78, v78, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v79
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v79, v79, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v64, v64, 0, s[32:33]
  v_cndmask_b32_e64 v65, v65, 0, s[34:35]
  v_cndmask_b32_e64 v66, v66, 0, s[36:37]
  v_cndmask_b32_e64 v67, v67, 0, s[38:39]
  v_cndmask_b32_e64 v68, v68, 0, s[40:41]
  v_cndmask_b32_e64 v69, v69, 0, s[42:43]
  v_cndmask_b32_e64 v70, v70, 0, s[44:45]
  v_cndmask_b32_e64 v71, v71, 0, s[46:47]
  v_cndmask_b32_e64 v72, v72, 0, s[48:49]
  v_cndmask_b32_e64 v73, v73, 0, s[50:51]
  v_cndmask_b32_e64 v74, v74, 0, s[52:53]
  v_cndmask_b32_e64 v75, v75, 0, s[54:55]
  v_cndmask_b32_e64 v76, v76, 0, s[56:57]
  v_cndmask_b32_e64 v77, v77, 0, s[58:59]
  v_cndmask_b32_e64 v78, v78, 0, s[60:61]
  v_cndmask_b32_e64 v79, v79, 0, s[62:63]
  s_cmp_le_u32 s23, 4
  s_cbranch_scc1 label_keyed
label_K_4:
  v_ashrrev_i32_e32 v13, 31, v80
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v80, v80, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v81
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v81, v81, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v82
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v82, v82, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v83
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v83, v83, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v84
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v84, v84, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v85
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v85, v85, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v86
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v86, v86, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v87
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v87, v87, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v88
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v88, v88, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v89
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v89, v89, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v90
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v90, v90, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v91
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v91, v91, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v92
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v92, v92, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v93
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v93, v93, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v94
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v94, v94, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v95
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v95, v95, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v80, v80, 0, s[32:33]
  v_cndmask_b32_e64 v81, v81, 0, s[34:35]
  v_cndmask_b32_e64 v82, v82, 0, s[36:37]
  v_cndmask_b32_e64 v83, v83, 0, s[38:39]
  v_cndmask_b32_e64 v84, v84, 0, s[40:41]
  v_cndmask_b32_e64 v85, v85, 0, s[42:43]
  v_cndmask_b32_e64 v86, v86, 0, s[44:45]
  v_cndmask_b32_e64 v87, v87, 0, s[46:47]
  v_cndmask_b32_e64 v88, v88, 0, s[48:49]
  v_cndmask_b32_e64 v89, v89, 0, s[50:51]
  v_cndmask_b32_e64 v90, v90, 0, s[52:53]
  v_cndmask_b32_e64 v91, v91, 0, s[54:55]
  v_cndmask_b32_e64 v92, v92, 0, s[56:57]
  v_cndmask_b32_e64 v93, v93, 0, s[58:59]
  v_cndmask_b32_e64 v94, v94, 0, s[60:61]
  v_cndmask_b32_e64 v95, v95, 0, s[62:63]
  s_cmp_le_u32 s23, 5
  s_cbranch_scc1 label_keyed
label_K_5:
  v_ashrrev_i32_e32 v13, 31, v96
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v96, v96, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v97
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v97, v97, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v98
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v98, v98, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v99
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v99, v99, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v100
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v100, v100, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v101
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v101, v101, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v102
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v102, v102, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v103
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v103, v103, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v104
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v104, v104, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v105
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v105, v105, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v106
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v106, v106, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v107
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v107, v107, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v108
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v108, v108, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v109
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v109, v109, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v110
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v110, v110, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v111
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v111, v111, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v96, v96, 0, s[32:33]
  v_cndmask_b32_e64 v97, v97, 0, s[34:35]
  v_cndmask_b32_e64 v98, v98, 0, s[36:37]
  v_cndmask_b32_e64 v99, v99, 0, s[38:39]
  v_cndmask_b32_e64 v100, v100, 0, s[40:41]
  v_cndmask_b32_e64 v101, v101, 0, s[42:43]
  v_cndmask_b32_e64 v102, v102, 0, s[44:45]
  v_cndmask_b32_e64 v103, v103, 0, s[46:47]
  v_cndmask_b32_e64 v104, v104, 0, s[48:49]
  v_cndmask_b32_e64 v105, v105, 0, s[50:51]
  v_cndmask_b32_e64 v106, v106, 0, s[52:53]
  v_cndmask_b32_e64 v107, v107, 0, s[54:55]
  v_cndmask_b32_e64 v108, v108, 0, s[56:57]
  v_cndmask_b32_e64 v109, v109, 0, s[58:59]
  v_cndmask_b32_e64 v110, v110, 0, s[60:61]
  v_cndmask_b32_e64 v111, v111, 0, s[62:63]
  s_cmp_le_u32 s23, 6
  s_cbranch_scc1 label_keyed
label_K_6:
  v_ashrrev_i32_e32 v13, 31, v112
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v112, v112, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v113
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v113, v113, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v114
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v114, v114, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v115
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v115, v115, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v116
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v116, v116, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v117
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v117, v117, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v118
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v118, v118, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v119
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v119, v119, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v120
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v120, v120, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v121
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v121, v121, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v122
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v122, v122, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v123
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v123, v123, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v124
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v124, v124, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v125
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v125, v125, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v126
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v126, v126, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v127
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v127, v127, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v112, v112, 0, s[32:33]
  v_cndmask_b32_e64 v113, v113, 0, s[34:35]
  v_cndmask_b32_e64 v114, v114, 0, s[36:37]
  v_cndmask_b32_e64 v115, v115, 0, s[38:39]
  v_cndmask_b32_e64 v116, v116, 0, s[40:41]
  v_cndmask_b32_e64 v117, v117, 0, s[42:43]
  v_cndmask_b32_e64 v118, v118, 0, s[44:45]
  v_cndmask_b32_e64 v119, v119, 0, s[46:47]
  v_cndmask_b32_e64 v120, v120, 0, s[48:49]
  v_cndmask_b32_e64 v121, v121, 0, s[50:51]
  v_cndmask_b32_e64 v122, v122, 0, s[52:53]
  v_cndmask_b32_e64 v123, v123, 0, s[54:55]
  v_cndmask_b32_e64 v124, v124, 0, s[56:57]
  v_cndmask_b32_e64 v125, v125, 0, s[58:59]
  v_cndmask_b32_e64 v126, v126, 0, s[60:61]
  v_cndmask_b32_e64 v127, v127, 0, s[62:63]
  s_cmp_le_u32 s23, 7
  s_cbranch_scc1 label_keyed
label_K_7:
  v_ashrrev_i32_e32 v13, 31, v128
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v128, v128, v13
  v_cmp_ge_i32_e64 s[32:33], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v129
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v129, v129, v13
  v_cmp_ge_i32_e64 s[34:35], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v130
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v130, v130, v13
  v_cmp_ge_i32_e64 s[36:37], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v131
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v131, v131, v13
  v_cmp_ge_i32_e64 s[38:39], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v132
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v132, v132, v13
  v_cmp_ge_i32_e64 s[40:41], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v133
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v133, v133, v13
  v_cmp_ge_i32_e64 s[42:43], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v134
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v134, v134, v13
  v_cmp_ge_i32_e64 s[44:45], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v135
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v135, v135, v13
  v_cmp_ge_i32_e64 s[46:47], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v136
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v136, v136, v13
  v_cmp_ge_i32_e64 s[48:49], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v137
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v137, v137, v13
  v_cmp_ge_i32_e64 s[50:51], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v138
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v138, v138, v13
  v_cmp_ge_i32_e64 s[52:53], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v139
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v139, v139, v13
  v_cmp_ge_i32_e64 s[54:55], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v140
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v140, v140, v13
  v_cmp_ge_i32_e64 s[56:57], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v141
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v141, v141, v13
  v_cmp_ge_i32_e64 s[58:59], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v142
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v142, v142, v13
  v_cmp_ge_i32_e64 s[60:61], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_ashrrev_i32_e32 v13, 31, v143
  v_or_b32_e32 v13, 0x80000000, v13
  v_xor_b32_e32 v143, v143, v13
  v_cmp_ge_i32_e64 s[62:63], v11, s24
  v_add_u32_e32 v11, 64, v11
  // the position compares to the conditional moves: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_cndmask_b32_e64 v128, v128, 0, s[32:33]
  v_cndmask_b32_e64 v129, v129, 0, s[34:35]
  v_cndmask_b32_e64 v130, v130, 0, s[36:37]
  v_cndmask_b32_e64 v131, v131, 0, s[38:39]
  v_cndmask_b32_e64 v132, v132, 0, s[40:41]
  v_cndmask_b32_e64 v133, v133, 0, s[42:43]
  v_cndmask_b32_e64 v134, v134, 0, s[44:45]
  v_cndmask_b32_e64 v135, v135, 0, s[46:47]
  v_cndmask_b32_e64 v136, v136, 0, s[48:49]
  v_cndmask_b32_e64 v137, v137, 0, s[50:51]
  v_cndmask_b32_e64 v138, v138, 0, s[52:53]
  v_cndmask_b32_e64 v139, v139, 0, s[54:55]
  v_cndmask_b32_e64 v140, v140, 0, s[56:57]
  v_cndmask_b32_e64 v141, v141, 0, s[58:59]
  v_cndmask_b32_e64 v142, v142, 0, s[60:61]
  v_cndmask_b32_e64 v143, v143, 0, s[62:63]
label_keyed:
  // T: 32 steps, most significant bit first
  s_mov_b32 s17, 0
  s_mov_b32 s19, 0x80000000
label_step:
  s_or_b32 s16, s17, s19
  s_mov_b32 s18, 0
  // W_SV: the trial's scalar write to the first compare: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
label_T_0:
  v_cmp_ge_u32_e64 s[32:33], v16, s16
  v_cmp_ge_u32_e64 s[34:35], v17, s16
  v_cmp_ge_u32_e64 s[36:37], v18, s16
  v_cmp_ge_u32_e64 s[38:39], v19, s16
  v_cmp_ge_u32_e64 s[40:41], v20, s16
  v_cmp_ge_u32_e64 s[42:43], v21, s16
  v_cmp_ge_u32_e64 s[44:45], v22, s16
  v_cmp_ge_u32_e64 s[46:47], v23, s16
  v_cmp_ge_u32_e64 s[48:49], v24, s16
  v_cmp_ge_u32_e64 s[50:51], v25, s16
  v_cmp_ge_u32_e64 s[52:53], v26, s16
  v_cmp_ge_u32_e64 s[54:55], v27, s16
  v_cmp_ge_u32_e64 s[56:57], v28, s16
  v_cmp_ge_u32_e64 s[58:59], v29, s16
  v_cmp_ge_u32_e64 s[60:61], v30, s16
  v_cmp_ge_u32_e64 s[62:63], v31, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
label_T_1:
  v_cmp_ge_u32_e64 s[32:33], v32, s16
  v_cmp_ge_u32_e64 s[34:35], v33, s16
  v_cmp_ge_u32_e64 s[36:37], v34, s16
  v_cmp_ge_u32_e64 s[38:39], v35, s16
  v_cmp_ge_u32_e64 s[40:41], v36, s16
  v_cmp_ge_u32_e64 s[42:43], v37, s16
  v_cmp_ge_u32_e64 s[44:45], v38, s16
  v_cmp_ge_u32_e64 s[46:47], v39, s16
  v_cmp_ge_u32_e64 s[48:49], v40, s16
  v_cmp_ge_u32_e64 s[50:51], v41, s16
  v_cmp_ge_u32_e64 s[52:53], v42, s16
  v_cmp_ge_u32_e64 s[54:55], v43, s16
  v_cmp_ge_u32_e64 s[56:57], v44, s16
  v_cmp_ge_u32_e64 s[58:59], v45, s16
  v_cmp_ge_u32_e64 s[60:61], v46, s16
  v_cmp_ge_u32_e64 s[62:63], v47, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
label_T_2:
  v_cmp_ge_u32_e64 s[32:33], v48, s16
  v_cmp_ge_u32_e64 s[34:35], v49, s16
  v_cmp_ge_u32_e64 s[36:37], v50, s16
  v_cmp_ge_u32_e64 s[38:39], v51, s16
  v_cmp_ge_u32_e64 s[40:41], v52, s16
  v_cmp_ge_u32_e64 s[42:43], v53, s16
  v_cmp_ge_u32_e64 s[44:45], v54, s16
  v_cmp_ge_u32_e64 s[46:47], v55, s16
  v_cmp_ge_u32_e64 s[48:49], v56, s16
  v_cmp_ge_u32_e64 s[50:51], v57, s16
  v_cmp_ge_u32_e64 s[52:53], v58, s16
  v_cmp_ge_u32_e64 s[54:55], v59, s16
  v_cmp_ge_u32_e64 s[56:57], v60, s16
  v_cmp_ge_u32_e64 s[58:59], v61, s16
  v_cmp_ge_u32_e64 s[60:61], v62, s16
  v_cmp_ge_u32_e64 s[62:63], v63, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
  s_cmp_le_u32 s23, 3
  s_cbranch_scc1 label_step_tail
label_T_3:
  v_cmp_ge_u32_e64 s[32:33], v64, s16
  v_cmp_ge_u32_e64 s[34:35], v65, s16
  v_cmp_ge_u32_e64 s[36:37], v66, s16
  v_cmp_ge_u32_e64 s[38:39], v67, s16
  v_cmp_ge_u32_e64 s[40:41], v68, s16
  v_cmp_ge_u32_e64 s[42:43], v69, s16
  v_cmp_ge_u32_e64 s[44:45], v70, s16
  v_cmp_ge_u32_e64 s[46:47], v71, s16
  v_cmp_ge_u32_e64 s[48:49], v72, s16
  v_cmp_ge_u32_e64 s[50:51], v73, s16
  v_cmp_ge_u32_e64 s[52:53], v74, s16
  v_cmp_ge_u32_e64 s[54:55], v75, s16
  v_cmp_ge_u32_e64 s[56:57], v76, s16
  v_cmp_ge_u32_e64 s[58:59], v77, s16
  v_cmp_ge_u32_e64 s[60:61], v78, s16
  v_cmp_ge_u32_e64 s[62:63], v79, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
  s_cmp_le_u32 s23, 4
  s_cbranch_scc1 label_step_tail
label_T_4:
  v_cmp_ge_u32_e64 s[32:33], v80, s16
  v_cmp_ge_u32_e64 s[34:35], v81, s16
  v_cmp_ge_u32_e64 s[36:37], v82, s16
  v_cmp_ge_u32_e64 s[38:39], v83, s16
  v_cmp_ge_u32_e64 s[40:41], v84, s16
  v_cmp_ge_u32_e64 s[42:43], v85, s16
  v_cmp_ge_u32_e64 s[44:45], v86, s16
  v_cmp_ge_u32_e64 s[46:47], v87, s16
  v_cmp_ge_u32_e64 s[48:49], v88, s16
  v_cmp_ge_u32_e64 s[50:51], v89, s16
  v_cmp_ge_u32_e64 s[52:53], v90, s16
  v_cmp_ge_u32_e64 s[54:55], v91, s16
  v_cmp_ge_u32_e64 s[56:57], v92, s16
  v_cmp_ge_u32_e64 s[58:59], v93, s16
  v_cmp_ge_u32_e64 s[60:61], v94, s16
  v_cmp_ge_u32_e64 s[62:63], v95, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
  s_cmp_le_u32 s23, 5
  s_cbranch_scc1 label_step_tail
label_T_5:
  v_cmp_ge_u32_e64 s[32:33], v96, s16
  v_cmp_ge_u32_e64 s[34:35], v97, s16
  v_cmp_ge_u32_e64 s[36:37], v98, s16
  v_cmp_ge_u32_e64 s[38:39], v99, s16
  v_cmp_ge_u32_e64 s[40:41], v100, s16
  v_cmp_ge_u32_e64 s[42:43], v101, s16
  v_cmp_ge_u32_e64 s[44:45], v102, s16
  v_cmp_ge_u32_e64 s[46:47], v103, s16
  v_cmp_ge_u32_e64 s[48:49], v104, s16
  v_cmp_ge_u32_e64 s[50:51], v105, s16
  v_cmp_ge_u32_e64 s[52:53], v106, s16
  v_cmp_ge_u32_e64 s[54:55], v107, s16
  v_cmp_ge_u32_e64 s[56:57], v108, s16
  v_cmp_ge_u32_e64 s[58:59], v109, s16
  v_cmp_ge_u32_e64 s[60:61], v110, s16
  v_cmp_ge_u32_e64 s[62:63], v111, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
  s_cmp_le_u32 s23, 6
  s_cbranch_scc1 label_step_tail
label_T_6:
  v_cmp_ge_u32_e64 s[32:33], v112, s16
  v_cmp_ge_u32_e64 s[34:35], v113, s16
  v_cmp_ge_u32_e64 s[36:37], v114, s16
  v_cmp_ge_u32_e64 s[38:39], v115, s16
  v_cmp_ge_u32_e64 s[40:41], v116, s16
  v_cmp_ge_u32_e64 s[42:43], v117, s16
  v_cmp_ge_u32_e64 s[44:45], v118, s16
  v_cmp_ge_u32_e64 s[46:47], v119, s16
  v_cmp_ge_u32_e64 s[48:49], v120, s16
  v_cmp_ge_u32_e64 s[50:51], v121, s16
  v_cmp_ge_u32_e64 s[52:53], v122, s16
  v_cmp_ge_u32_e64 s[54:55], v123, s16
  v_cmp_ge_u32_e64 s[56:57], v124, s16
  v_cmp_ge_u32_e64 s[58:59], v125, s16
  v_cmp_ge_u32_e64 s[60:61], v126, s16
  v_cmp_ge_u32_e64 s[62:63], v127, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
  s_cmp_le_u32 s23, 7
  s_cbranch_scc1 label_step_tail
label_T_7:
  v_cmp_ge_u32_e64 s[32:33], v128, s16
  v_cmp_ge_u32_e64 s[34:35], v129, s16
  v_cmp_ge_u32_e64 s[36:37], v130, s16
  v_cmp_ge_u32_e64 s[38:39], v131, s16
  v_cmp_ge_u32_e64 s[40:41], v132, s16
  v_cmp_ge_u32_e64 s[42:43], v133, s16
  v_cmp_ge_u32_e64 s[44:45], v134, s16
  v_cmp_ge_u32_e64 s[46:47], v135, s16
  v_cmp_ge_u32_e64 s[48:49], v136, s16
  v_cmp_ge_u32_e64 s[50:51], v137, s16
  v_cmp_ge_u32_e64 s[52:53], v138, s16
  v_cmp_ge_u32_e64 s[54:55], v139, s16
  v_cmp_ge_u32_e64 s[56:57], v140, s16
  v_cmp_ge_u32_e64 s[58:59], v141, s16
  v_cmp_ge_u32_e64 s[60:61], v142, s16
  v_cmp_ge_u32_e64 s[62:63], v143, s16
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s18, s18, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s18, s18, s25
label_step_tail:
  s_cmp_ge_u32 s18, 2048
  s_cselect_b32 s17, s16, s17
  s_lshr_b32 s19, s19, 1
  s_cbranch_scc1 label_step
  // C: n_gt, the count of keys above t
  s_mov_b32 s20, 0
  // W_SV: t's scalar write to the first compare: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
label_C_0:
  v_cmp_gt_u32_e64 s[32:33], v16, s17
  v_cmp_gt_u32_e64 s[34:35], v17, s17
  v_cmp_gt_u32_e64 s[36:37], v18, s17
  v_cmp_gt_u32_e64 s[38:39], v19, s17
  v_cmp_gt_u32_e64 s[40:41], v20, s17
  v_cmp_gt_u32_e64 s[42:43], v21, s17
  v_cmp_gt_u32_e64 s[44:45], v22, s17
  v_cmp_gt_u32_e64 s[46:47], v23, s17
  v_cmp_gt_u32_e64 s[48:49], v24, s17
  v_cmp_gt_u32_e64 s[50:51], v25, s17
  v_cmp_gt_u32_e64 s[52:53], v26, s17
  v_cmp_gt_u32_e64 s[54:55], v27, s17
  v_cmp_gt_u32_e64 s[56:57], v28, s17
  v_cmp_gt_u32_e64 s[58:59], v29, s17
  v_cmp_gt_u32_e64 s[60:61], v30, s17
  v_cmp_gt_u32_e64 s[62:63], v31, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
label_C_1:
  v_cmp_gt_u32_e64 s[32:33], v32, s17
  v_cmp_gt_u32_e64 s[34:35], v33, s17
  v_cmp_gt_u32_e64 s[36:37], v34, s17
  v_cmp_gt_u32_e64 s[38:39], v35, s17
  v_cmp_gt_u32_e64 s[40:41], v36, s17
  v_cmp_gt_u32_e64 s[42:43], v37, s17
  v_cmp_gt_u32_e64 s[44:45], v38, s17
  v_cmp_gt_u32_e64 s[46:47], v39, s17
  v_cmp_gt_u32_e64 s[48:49], v40, s17
  v_cmp_gt_u32_e64 s[50:51], v41, s17
  v_cmp_gt_u32_e64 s[52:53], v42, s17
  v_cmp_gt_u32_e64 s[54:55], v43, s17
  v_cmp_gt_u32_e64 s[56:57], v44, s17
  v_cmp_gt_u32_e64 s[58:59], v45, s17
  v_cmp_gt_u32_e64 s[60:61], v46, s17
  v_cmp_gt_u32_e64 s[62:63], v47, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
label_C_2:
  v_cmp_gt_u32_e64 s[32:33], v48, s17
  v_cmp_gt_u32_e64 s[34:35], v49, s17
  v_cmp_gt_u32_e64 s[36:37], v50, s17
  v_cmp_gt_u32_e64 s[38:39], v51, s17
  v_cmp_gt_u32_e64 s[40:41], v52, s17
  v_cmp_gt_u32_e64 s[42:43], v53, s17
  v_cmp_gt_u32_e64 s[44:45], v54, s17
  v_cmp_gt_u32_e64 s[46:47], v55, s17
  v_cmp_gt_u32_e64 s[48:49], v56, s17
  v_cmp_gt_u32_e64 s[50:51], v57, s17
  v_cmp_gt_u32_e64 s[52:53], v58, s17
  v_cmp_gt_u32_e64 s[54:55], v59, s17
  v_cmp_gt_u32_e64 s[56:57], v60, s17
  v_cmp_gt_u32_e64 s[58:59], v61, s17
  v_cmp_gt_u32_e64 s[60:61], v62, s17
  v_cmp_gt_u32_e64 s[62:63], v63, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
  s_cmp_le_u32 s23, 3
  s_cbranch_scc1 label_counted
label_C_3:
  v_cmp_gt_u32_e64 s[32:33], v64, s17
  v_cmp_gt_u32_e64 s[34:35], v65, s17
  v_cmp_gt_u32_e64 s[36:37], v66, s17
  v_cmp_gt_u32_e64 s[38:39], v67, s17
  v_cmp_gt_u32_e64 s[40:41], v68, s17
  v_cmp_gt_u32_e64 s[42:43], v69, s17
  v_cmp_gt_u32_e64 s[44:45], v70, s17
  v_cmp_gt_u32_e64 s[46:47], v71, s17
  v_cmp_gt_u32_e64 s[48:49], v72, s17
  v_cmp_gt_u32_e64 s[50:51], v73, s17
  v_cmp_gt_u32_e64 s[52:53], v74, s17
  v_cmp_gt_u32_e64 s[54:55], v75, s17
  v_cmp_gt_u32_e64 s[56:57], v76, s17
  v_cmp_gt_u32_e64 s[58:59], v77, s17
  v_cmp_gt_u32_e64 s[60:61], v78, s17
  v_cmp_gt_u32_e64 s[62:63], v79, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
  s_cmp_le_u32 s23, 4
  s_cbranch_scc1 label_counted
label_C_4:
  v_cmp_gt_u32_e64 s[32:33], v80, s17
  v_cmp_gt_u32_e64 s[34:35], v81, s17
  v_cmp_gt_u32_e64 s[36:37], v82, s17
  v_cmp_gt_u32_e64 s[38:39], v83, s17
  v_cmp_gt_u32_e64 s[40:41], v84, s17
  v_cmp_gt_u32_e64 s[42:43], v85, s17
  v_cmp_gt_u32_e64 s[44:45], v86, s17
  v_cmp_gt_u32_e64 s[46:47], v87, s17
  v_cmp_gt_u32_e64 s[48:49], v88, s17
  v_cmp_gt_u32_e64 s[50:51], v89, s17
  v_cmp_gt_u32_e64 s[52:53], v90, s17
  v_cmp_gt_u32_e64 s[54:55], v91, s17
  v_cmp_gt_u32_e64 s[56:57], v92, s17
  v_cmp_gt_u32_e64 s[58:59], v93, s17
  v_cmp_gt_u32_e64 s[60:61], v94, s17
  v_cmp_gt_u32_e64 s[62:63], v95, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
  s_cmp_le_u32 s23, 5
  s_cbranch_scc1 label_counted
label_C_5:
  v_cmp_gt_u32_e64 s[32:33], v96, s17
  v_cmp_gt_u32_e64 s[34:35], v97, s17
  v_cmp_gt_u32_e64 s[36:37], v98, s17
  v_cmp_gt_u32_e64 s[38:39], v99, s17
  v_cmp_gt_u32_e64 s[40:41], v100, s17
  v_cmp_gt_u32_e64 s[42:43], v101, s17
  v_cmp_gt_u32_e64 s[44:45], v102, s17
  v_cmp_gt_u32_e64 s[46:47], v103, s17
  v_cmp_gt_u32_e64 s[48:49], v104, s17
  v_cmp_gt_u32_e64 s[50:51], v105, s17
  v_cmp_gt_u32_e64 s[52:53], v106, s17
  v_cmp_gt_u32_e64 s[54:55], v107, s17
  v_cmp_gt_u32_e64 s[56:57], v108, s17
  v_cmp_gt_u32_e64 s[58:59], v109, s17
  v_cmp_gt_u32_e64 s[60:61], v110, s17
  v_cmp_gt_u32_e64 s[62:63], v111, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
  s_cmp_le_u32 s23, 6
  s_cbranch_scc1 label_counted
label_C_6:
  v_cmp_gt_u32_e64 s[32:33], v112, s17
  v_cmp_gt_u32_e64 s[34:35], v113, s17
  v_cmp_gt_u32_e64 s[36:37], v114, s17
  v_cmp_gt_u32_e64 s[38:39], v115, s17
  v_cmp_gt_u32_e64 s[40:41], v116, s17
  v_cmp_gt_u32_e64 s[42:43], v117, s17
  v_cmp_gt_u32_e64 s[44:45], v118, s17
  v_cmp_gt_u32_e64 s[46:47], v119, s17
  v_cmp_gt_u32_e64 s[48:49], v120, s17
  v_cmp_gt_u32_e64 s[50:51], v121, s17
  v_cmp_gt_u32_e64 s[52:53], v122, s17
  v_cmp_gt_u32_e64 s[54:55], v123, s17
  v_cmp_gt_u32_e64 s[56:57], v124, s17
  v_cmp_gt_u32_e64 s[58:59], v125, s17
  v_cmp_gt_u32_e64 s[60:61], v126, s17
  v_cmp_gt_u32_e64 s[62:63], v127, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
  s_cmp_le_u32 s23, 7
  s_cbranch_scc1 label_counted
label_C_7:
  v_cmp_gt_u32_e64 s[32:33], v128, s17
  v_cmp_gt_u32_e64 s[34:35], v129, s17
  v_cmp_gt_u32_e64 s[36:37], v130, s17
  v_cmp_gt_u32_e64 s[38:39], v131, s17
  v_cmp_gt_u32_e64 s[40:41], v132, s17
  v_cmp_gt_u32_e64 s[42:43], v133, s17
  v_cmp_gt_u32_e64 s[44:45], v134, s17
  v_cmp_gt_u32_e64 s[46:47], v135, s17
  v_cmp_gt_u32_e64 s[48:49], v136, s17
  v_cmp_gt_u32_e64 s[50:51], v137, s17
  v_cmp_gt_u32_e64 s[52:53], v138, s17
  v_cmp_gt_u32_e64 s[54:55], v139, s17
  v_cmp_gt_u32_e64 s[56:57], v140, s17
  v_cmp_gt_u32_e64 s[58:59], v141, s17
  v_cmp_gt_u32_e64 s[60:61], v142, s17
  v_cmp_gt_u32_e64 s[62:63], v143, s17
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_bcnt1_i32_b64 s25, s[32:33]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[34:35]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[36:37]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[38:39]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[40:41]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[42:43]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[44:45]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[46:47]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s20, s20, s25
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s20, s20, s25
label_counted:
  // need = 2048 - n_gt; the running counts; the lanes' j for the compares and for the stores
  s_sub_u32 s20, 2048, s20
  s_mov_b32 s21, 0
  s_mov_b32 s22, 0
  v_mov_b32_e32 v11, v0
  v_mov_b32_e32 v12, v0
label_E_0:
  v_cmp_gt_u32_e64 s[32:33], v16, s17
  v_cmp_eq_u32_e64 s[48:49], v16, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v17, s17
  v_cmp_eq_u32_e64 s[50:51], v17, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v18, s17
  v_cmp_eq_u32_e64 s[52:53], v18, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v19, s17
  v_cmp_eq_u32_e64 s[54:55], v19, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v20, s17
  v_cmp_eq_u32_e64 s[56:57], v20, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v21, s17
  v_cmp_eq_u32_e64 s[58:59], v21, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v22, s17
  v_cmp_eq_u32_e64 s[60:61], v22, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v23, s17
  v_cmp_eq_u32_e64 s[62:63], v23, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 0 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v16, v15, v14, s[28:29]
  buffer_store_dword v12, v16, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 1 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v17, v15, v14, s[28:29]
  buffer_store_dword v12, v17, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 2 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v18, v15, v14, s[28:29]
  buffer_store_dword v12, v18, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 3 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v19, v15, v14, s[28:29]
  buffer_store_dword v12, v19, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 4 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v20, v15, v14, s[28:29]
  buffer_store_dword v12, v20, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 5 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v21, v15, v14, s[28:29]
  buffer_store_dword v12, v21, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 6 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v22, v15, v14, s[28:29]
  buffer_store_dword v12, v22, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 7 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v23, v15, v14, s[28:29]
  buffer_store_dword v12, v23, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_1:
  v_cmp_gt_u32_e64 s[32:33], v24, s17
  v_cmp_eq_u32_e64 s[48:49], v24, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v25, s17
  v_cmp_eq_u32_e64 s[50:51], v25, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v26, s17
  v_cmp_eq_u32_e64 s[52:53], v26, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v27, s17
  v_cmp_eq_u32_e64 s[54:55], v27, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v28, s17
  v_cmp_eq_u32_e64 s[56:57], v28, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v29, s17
  v_cmp_eq_u32_e64 s[58:59], v29, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v30, s17
  v_cmp_eq_u32_e64 s[60:61], v30, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v31, s17
  v_cmp_eq_u32_e64 s[62:63], v31, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 8 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v24, v15, v14, s[28:29]
  buffer_store_dword v12, v24, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 9 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v25, v15, v14, s[28:29]
  buffer_store_dword v12, v25, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 10 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v26, v15, v14, s[28:29]
  buffer_store_dword v12, v26, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 11 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v27, v15, v14, s[28:29]
  buffer_store_dword v12, v27, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 12 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v28, v15, v14, s[28:29]
  buffer_store_dword v12, v28, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 13 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v29, v15, v14, s[28:29]
  buffer_store_dword v12, v29, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 14 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v30, v15, v14, s[28:29]
  buffer_store_dword v12, v30, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 15 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v31, v15, v14, s[28:29]
  buffer_store_dword v12, v31, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_2:
  v_cmp_gt_u32_e64 s[32:33], v32, s17
  v_cmp_eq_u32_e64 s[48:49], v32, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v33, s17
  v_cmp_eq_u32_e64 s[50:51], v33, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v34, s17
  v_cmp_eq_u32_e64 s[52:53], v34, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v35, s17
  v_cmp_eq_u32_e64 s[54:55], v35, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v36, s17
  v_cmp_eq_u32_e64 s[56:57], v36, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v37, s17
  v_cmp_eq_u32_e64 s[58:59], v37, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v38, s17
  v_cmp_eq_u32_e64 s[60:61], v38, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v39, s17
  v_cmp_eq_u32_e64 s[62:63], v39, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 16 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v32, v15, v14, s[28:29]
  buffer_store_dword v12, v32, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 17 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v33, v15, v14, s[28:29]
  buffer_store_dword v12, v33, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 18 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v34, v15, v14, s[28:29]
  buffer_store_dword v12, v34, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 19 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v35, v15, v14, s[28:29]
  buffer_store_dword v12, v35, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 20 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v36, v15, v14, s[28:29]
  buffer_store_dword v12, v36, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 21 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v37, v15, v14, s[28:29]
  buffer_store_dword v12, v37, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 22 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v38, v15, v14, s[28:29]
  buffer_store_dword v12, v38, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 23 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v39, v15, v14, s[28:29]
  buffer_store_dword v12, v39, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_3:
  v_cmp_gt_u32_e64 s[32:33], v40, s17
  v_cmp_eq_u32_e64 s[48:49], v40, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v41, s17
  v_cmp_eq_u32_e64 s[50:51], v41, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v42, s17
  v_cmp_eq_u32_e64 s[52:53], v42, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v43, s17
  v_cmp_eq_u32_e64 s[54:55], v43, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v44, s17
  v_cmp_eq_u32_e64 s[56:57], v44, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v45, s17
  v_cmp_eq_u32_e64 s[58:59], v45, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v46, s17
  v_cmp_eq_u32_e64 s[60:61], v46, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v47, s17
  v_cmp_eq_u32_e64 s[62:63], v47, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 24 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v40, v15, v14, s[28:29]
  buffer_store_dword v12, v40, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 25 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v41, v15, v14, s[28:29]
  buffer_store_dword v12, v41, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 26 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v42, v15, v14, s[28:29]
  buffer_store_dword v12, v42, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 27 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v43, v15, v14, s[28:29]
  buffer_store_dword v12, v43, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 28 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v44, v15, v14, s[28:29]
  buffer_store_dword v12, v44, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 29 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v45, v15, v14, s[28:29]
  buffer_store_dword v12, v45, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 30 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v46, v15, v14, s[28:29]
  buffer_store_dword v12, v46, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 31 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v47, v15, v14, s[28:29]
  buffer_store_dword v12, v47, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  s_waitcnt vmcnt(0)
label_E_4:
  v_cmp_gt_u32_e64 s[32:33], v48, s17
  v_cmp_eq_u32_e64 s[48:49], v48, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v49, s17
  v_cmp_eq_u32_e64 s[50:51], v49, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v50, s17
  v_cmp_eq_u32_e64 s[52:53], v50, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v51, s17
  v_cmp_eq_u32_e64 s[54:55], v51, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v52, s17
  v_cmp_eq_u32_e64 s[56:57], v52, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v53, s17
  v_cmp_eq_u32_e64 s[58:59], v53, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v54, s17
  v_cmp_eq_u32_e64 s[60:61], v54, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v55, s17
  v_cmp_eq_u32_e64 s[62:63], v55, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 32 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v48, v15, v14, s[28:29]
  buffer_store_dword v12, v48, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 33 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v49, v15, v14, s[28:29]
  buffer_store_dword v12, v49, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 34 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v50, v15, v14, s[28:29]
  buffer_store_dword v12, v50, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 35 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v51, v15, v14, s[28:29]
  buffer_store_dword v12, v51, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 36 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v52, v15, v14, s[28:29]
  buffer_store_dword v12, v52, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 37 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v53, v15, v14, s[28:29]
  buffer_store_dword v12, v53, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 38 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v54, v15, v14, s[28:29]
  buffer_store_dword v12, v54, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 39 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v55, v15, v14, s[28:29]
  buffer_store_dword v12, v55, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_5:
  v_cmp_gt_u32_e64 s[32:33], v56, s17
  v_cmp_eq_u32_e64 s[48:49], v56, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v57, s17
  v_cmp_eq_u32_e64 s[50:51], v57, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v58, s17
  v_cmp_eq_u32_e64 s[52:53], v58, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v59, s17
  v_cmp_eq_u32_e64 s[54:55], v59, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v60, s17
  v_cmp_eq_u32_e64 s[56:57], v60, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v61, s17
  v_cmp_eq_u32_e64 s[58:59], v61, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v62, s17
  v_cmp_eq_u32_e64 s[60:61], v62, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v63, s17
  v_cmp_eq_u32_e64 s[62:63], v63, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 40 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v56, v15, v14, s[28:29]
  buffer_store_dword v12, v56, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 41 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v57, v15, v14, s[28:29]
  buffer_store_dword v12, v57, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 42 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v58, v15, v14, s[28:29]
  buffer_store_dword v12, v58, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 43 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v59, v15, v14, s[28:29]
  buffer_store_dword v12, v59, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 44 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v60, v15, v14, s[28:29]
  buffer_store_dword v12, v60, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 45 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v61, v15, v14, s[28:29]
  buffer_store_dword v12, v61, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 46 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v62, v15, v14, s[28:29]
  buffer_store_dword v12, v62, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 47 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v63, v15, v14, s[28:29]
  buffer_store_dword v12, v63, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  s_cmp_le_u32 s23, 3
  s_cbranch_scc1 label_done
label_E_6:
  v_cmp_gt_u32_e64 s[32:33], v64, s17
  v_cmp_eq_u32_e64 s[48:49], v64, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v65, s17
  v_cmp_eq_u32_e64 s[50:51], v65, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v66, s17
  v_cmp_eq_u32_e64 s[52:53], v66, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v67, s17
  v_cmp_eq_u32_e64 s[54:55], v67, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v68, s17
  v_cmp_eq_u32_e64 s[56:57], v68, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v69, s17
  v_cmp_eq_u32_e64 s[58:59], v69, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v70, s17
  v_cmp_eq_u32_e64 s[60:61], v70, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v71, s17
  v_cmp_eq_u32_e64 s[62:63], v71, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 48 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v64, v15, v14, s[28:29]
  buffer_store_dword v12, v64, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 49 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v65, v15, v14, s[28:29]
  buffer_store_dword v12, v65, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 50 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v66, v15, v14, s[28:29]
  buffer_store_dword v12, v66, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 51 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v67, v15, v14, s[28:29]
  buffer_store_dword v12, v67, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 52 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v68, v15, v14, s[28:29]
  buffer_store_dword v12, v68, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 53 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v69, v15, v14, s[28:29]
  buffer_store_dword v12, v69, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 54 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v70, v15, v14, s[28:29]
  buffer_store_dword v12, v70, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 55 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v71, v15, v14, s[28:29]
  buffer_store_dword v12, v71, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_7:
  v_cmp_gt_u32_e64 s[32:33], v72, s17
  v_cmp_eq_u32_e64 s[48:49], v72, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v73, s17
  v_cmp_eq_u32_e64 s[50:51], v73, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v74, s17
  v_cmp_eq_u32_e64 s[52:53], v74, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v75, s17
  v_cmp_eq_u32_e64 s[54:55], v75, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v76, s17
  v_cmp_eq_u32_e64 s[56:57], v76, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v77, s17
  v_cmp_eq_u32_e64 s[58:59], v77, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v78, s17
  v_cmp_eq_u32_e64 s[60:61], v78, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v79, s17
  v_cmp_eq_u32_e64 s[62:63], v79, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 56 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v72, v15, v14, s[28:29]
  buffer_store_dword v12, v72, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 57 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v73, v15, v14, s[28:29]
  buffer_store_dword v12, v73, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 58 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v74, v15, v14, s[28:29]
  buffer_store_dword v12, v74, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 59 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v75, v15, v14, s[28:29]
  buffer_store_dword v12, v75, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 60 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v76, v15, v14, s[28:29]
  buffer_store_dword v12, v76, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 61 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v77, v15, v14, s[28:29]
  buffer_store_dword v12, v77, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 62 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v78, v15, v14, s[28:29]
  buffer_store_dword v12, v78, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 63 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v79, v15, v14, s[28:29]
  buffer_store_dword v12, v79, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  s_waitcnt vmcnt(0)
  s_cmp_le_u32 s23, 4
  s_cbranch_scc1 label_done
label_E_8:
  v_cmp_gt_u32_e64 s[32:33], v80, s17
  v_cmp_eq_u32_e64 s[48:49], v80, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v81, s17
  v_cmp_eq_u32_e64 s[50:51], v81, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v82, s17
  v_cmp_eq_u32_e64 s[52:53], v82, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v83, s17
  v_cmp_eq_u32_e64 s[54:55], v83, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v84, s17
  v_cmp_eq_u32_e64 s[56:57], v84, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v85, s17
  v_cmp_eq_u32_e64 s[58:59], v85, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v86, s17
  v_cmp_eq_u32_e64 s[60:61], v86, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v87, s17
  v_cmp_eq_u32_e64 s[62:63], v87, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 64 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v80, v15, v14, s[28:29]
  buffer_store_dword v12, v80, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 65 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v81, v15, v14, s[28:29]
  buffer_store_dword v12, v81, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 66 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v82, v15, v14, s[28:29]
  buffer_store_dword v12, v82, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 67 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v83, v15, v14, s[28:29]
  buffer_store_dword v12, v83, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 68 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v84, v15, v14, s[28:29]
  buffer_store_dword v12, v84, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 69 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v85, v15, v14, s[28:29]
  buffer_store_dword v12, v85, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 70 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v86, v15, v14, s[28:29]
  buffer_store_dword v12, v86, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 71 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v87, v15, v14, s[28:29]
  buffer_store_dword v12, v87, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_9:
  v_cmp_gt_u32_e64 s[32:33], v88, s17
  v_cmp_eq_u32_e64 s[48:49], v88, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v89, s17
  v_cmp_eq_u32_e64 s[50:51], v89, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v90, s17
  v_cmp_eq_u32_e64 s[52:53], v90, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v91, s17
  v_cmp_eq_u32_e64 s[54:55], v91, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v92, s17
  v_cmp_eq_u32_e64 s[56:57], v92, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v93, s17
  v_cmp_eq_u32_e64 s[58:59], v93, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v94, s17
  v_cmp_eq_u32_e64 s[60:61], v94, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v95, s17
  v_cmp_eq_u32_e64 s[62:63], v95, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 72 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v88, v15, v14, s[28:29]
  buffer_store_dword v12, v88, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 73 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v89, v15, v14, s[28:29]
  buffer_store_dword v12, v89, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 74 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v90, v15, v14, s[28:29]
  buffer_store_dword v12, v90, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 75 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v91, v15, v14, s[28:29]
  buffer_store_dword v12, v91, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 76 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v92, v15, v14, s[28:29]
  buffer_store_dword v12, v92, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 77 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v93, v15, v14, s[28:29]
  buffer_store_dword v12, v93, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 78 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v94, v15, v14, s[28:29]
  buffer_store_dword v12, v94, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 79 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v95, v15, v14, s[28:29]
  buffer_store_dword v12, v95, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  s_cmp_le_u32 s23, 5
  s_cbranch_scc1 label_done
label_E_10:
  v_cmp_gt_u32_e64 s[32:33], v96, s17
  v_cmp_eq_u32_e64 s[48:49], v96, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v97, s17
  v_cmp_eq_u32_e64 s[50:51], v97, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v98, s17
  v_cmp_eq_u32_e64 s[52:53], v98, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v99, s17
  v_cmp_eq_u32_e64 s[54:55], v99, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v100, s17
  v_cmp_eq_u32_e64 s[56:57], v100, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v101, s17
  v_cmp_eq_u32_e64 s[58:59], v101, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v102, s17
  v_cmp_eq_u32_e64 s[60:61], v102, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v103, s17
  v_cmp_eq_u32_e64 s[62:63], v103, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 80 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v96, v15, v14, s[28:29]
  buffer_store_dword v12, v96, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 81 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v97, v15, v14, s[28:29]
  buffer_store_dword v12, v97, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 82 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v98, v15, v14, s[28:29]
  buffer_store_dword v12, v98, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 83 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v99, v15, v14, s[28:29]
  buffer_store_dword v12, v99, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 84 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v100, v15, v14, s[28:29]
  buffer_store_dword v12, v100, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 85 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v101, v15, v14, s[28:29]
  buffer_store_dword v12, v101, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 86 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v102, v15, v14, s[28:29]
  buffer_store_dword v12, v102, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 87 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v103, v15, v14, s[28:29]
  buffer_store_dword v12, v103, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_11:
  v_cmp_gt_u32_e64 s[32:33], v104, s17
  v_cmp_eq_u32_e64 s[48:49], v104, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v105, s17
  v_cmp_eq_u32_e64 s[50:51], v105, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v106, s17
  v_cmp_eq_u32_e64 s[52:53], v106, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v107, s17
  v_cmp_eq_u32_e64 s[54:55], v107, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v108, s17
  v_cmp_eq_u32_e64 s[56:57], v108, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v109, s17
  v_cmp_eq_u32_e64 s[58:59], v109, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v110, s17
  v_cmp_eq_u32_e64 s[60:61], v110, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v111, s17
  v_cmp_eq_u32_e64 s[62:63], v111, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 88 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v104, v15, v14, s[28:29]
  buffer_store_dword v12, v104, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 89 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v105, v15, v14, s[28:29]
  buffer_store_dword v12, v105, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 90 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v106, v15, v14, s[28:29]
  buffer_store_dword v12, v106, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 91 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v107, v15, v14, s[28:29]
  buffer_store_dword v12, v107, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 92 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v108, v15, v14, s[28:29]
  buffer_store_dword v12, v108, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 93 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v109, v15, v14, s[28:29]
  buffer_store_dword v12, v109, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 94 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v110, v15, v14, s[28:29]
  buffer_store_dword v12, v110, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 95 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v111, v15, v14, s[28:29]
  buffer_store_dword v12, v111, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  s_waitcnt vmcnt(0)
  s_cmp_le_u32 s23, 6
  s_cbranch_scc1 label_done
label_E_12:
  v_cmp_gt_u32_e64 s[32:33], v112, s17
  v_cmp_eq_u32_e64 s[48:49], v112, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v113, s17
  v_cmp_eq_u32_e64 s[50:51], v113, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v114, s17
  v_cmp_eq_u32_e64 s[52:53], v114, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v115, s17
  v_cmp_eq_u32_e64 s[54:55], v115, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v116, s17
  v_cmp_eq_u32_e64 s[56:57], v116, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v117, s17
  v_cmp_eq_u32_e64 s[58:59], v117, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v118, s17
  v_cmp_eq_u32_e64 s[60:61], v118, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v119, s17
  v_cmp_eq_u32_e64 s[62:63], v119, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 96 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v112, v15, v14, s[28:29]
  buffer_store_dword v12, v112, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 97 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v113, v15, v14, s[28:29]
  buffer_store_dword v12, v113, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 98 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v114, v15, v14, s[28:29]
  buffer_store_dword v12, v114, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 99 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v115, v15, v14, s[28:29]
  buffer_store_dword v12, v115, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 100 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v116, v15, v14, s[28:29]
  buffer_store_dword v12, v116, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 101 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v117, v15, v14, s[28:29]
  buffer_store_dword v12, v117, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 102 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v118, v15, v14, s[28:29]
  buffer_store_dword v12, v118, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 103 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v119, v15, v14, s[28:29]
  buffer_store_dword v12, v119, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_13:
  v_cmp_gt_u32_e64 s[32:33], v120, s17
  v_cmp_eq_u32_e64 s[48:49], v120, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v121, s17
  v_cmp_eq_u32_e64 s[50:51], v121, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v122, s17
  v_cmp_eq_u32_e64 s[52:53], v122, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v123, s17
  v_cmp_eq_u32_e64 s[54:55], v123, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v124, s17
  v_cmp_eq_u32_e64 s[56:57], v124, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v125, s17
  v_cmp_eq_u32_e64 s[58:59], v125, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v126, s17
  v_cmp_eq_u32_e64 s[60:61], v126, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v127, s17
  v_cmp_eq_u32_e64 s[62:63], v127, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 104 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v120, v15, v14, s[28:29]
  buffer_store_dword v12, v120, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 105 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v121, v15, v14, s[28:29]
  buffer_store_dword v12, v121, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 106 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v122, v15, v14, s[28:29]
  buffer_store_dword v12, v122, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 107 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v123, v15, v14, s[28:29]
  buffer_store_dword v12, v123, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 108 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v124, v15, v14, s[28:29]
  buffer_store_dword v12, v124, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 109 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v125, v15, v14, s[28:29]
  buffer_store_dword v12, v125, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 110 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v126, v15, v14, s[28:29]
  buffer_store_dword v12, v126, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 111 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v127, v15, v14, s[28:29]
  buffer_store_dword v12, v127, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  s_cmp_le_u32 s23, 7
  s_cbranch_scc1 label_done
label_E_14:
  v_cmp_gt_u32_e64 s[32:33], v128, s17
  v_cmp_eq_u32_e64 s[48:49], v128, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v129, s17
  v_cmp_eq_u32_e64 s[50:51], v129, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v130, s17
  v_cmp_eq_u32_e64 s[52:53], v130, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v131, s17
  v_cmp_eq_u32_e64 s[54:55], v131, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v132, s17
  v_cmp_eq_u32_e64 s[56:57], v132, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v133, s17
  v_cmp_eq_u32_e64 s[58:59], v133, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v134, s17
  v_cmp_eq_u32_e64 s[60:61], v134, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v135, s17
  v_cmp_eq_u32_e64 s[62:63], v135, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 112 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v128, v15, v14, s[28:29]
  buffer_store_dword v12, v128, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 113 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v129, v15, v14, s[28:29]
  buffer_store_dword v12, v129, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 114 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v130, v15, v14, s[28:29]
  buffer_store_dword v12, v130, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 115 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v131, v15, v14, s[28:29]
  buffer_store_dword v12, v131, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 116 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v132, v15, v14, s[28:29]
  buffer_store_dword v12, v132, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 117 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v133, v15, v14, s[28:29]
  buffer_store_dword v12, v133, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 118 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v134, v15, v14, s[28:29]
  buffer_store_dword v12, v134, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 119 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v135, v15, v14, s[28:29]
  buffer_store_dword v12, v135, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
label_E_15:
  v_cmp_gt_u32_e64 s[32:33], v136, s17
  v_cmp_eq_u32_e64 s[48:49], v136, s17
  v_cmp_ge_i32_e64 s[64:65], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[34:35], v137, s17
  v_cmp_eq_u32_e64 s[50:51], v137, s17
  v_cmp_ge_i32_e64 s[66:67], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[36:37], v138, s17
  v_cmp_eq_u32_e64 s[52:53], v138, s17
  v_cmp_ge_i32_e64 s[68:69], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[38:39], v139, s17
  v_cmp_eq_u32_e64 s[54:55], v139, s17
  v_cmp_ge_i32_e64 s[70:71], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[40:41], v140, s17
  v_cmp_eq_u32_e64 s[56:57], v140, s17
  v_cmp_ge_i32_e64 s[72:73], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[42:43], v141, s17
  v_cmp_eq_u32_e64 s[58:59], v141, s17
  v_cmp_ge_i32_e64 s[74:75], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[44:45], v142, s17
  v_cmp_eq_u32_e64 s[60:61], v142, s17
  v_cmp_ge_i32_e64 s[76:77], v11, s24
  v_add_u32_e32 v11, 64, v11
  v_cmp_gt_u32_e64 s[46:47], v143, s17
  v_cmp_eq_u32_e64 s[62:63], v143, s17
  v_cmp_ge_i32_e64 s[78:79], v11, s24
  v_add_u32_e32 v11, 64, v11
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // register 120 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[48:49], s[48:49], s[64:65]
  s_andn2_b64 s[32:33], s[32:33], s[64:65]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s48, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s49, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[48:49]
  s_or_b64 s[28:29], s[26:27], s[32:33]
  s_bcnt1_i32_b64 s25, s[48:49]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v136, v15, v14, s[28:29]
  buffer_store_dword v12, v136, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 121 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[50:51], s[50:51], s[66:67]
  s_andn2_b64 s[34:35], s[34:35], s[66:67]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s50, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s51, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[50:51]
  s_or_b64 s[28:29], s[26:27], s[34:35]
  s_bcnt1_i32_b64 s25, s[50:51]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v137, v15, v14, s[28:29]
  buffer_store_dword v12, v137, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 122 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[52:53], s[52:53], s[68:69]
  s_andn2_b64 s[36:37], s[36:37], s[68:69]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s52, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s53, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[52:53]
  s_or_b64 s[28:29], s[26:27], s[36:37]
  s_bcnt1_i32_b64 s25, s[52:53]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v138, v15, v14, s[28:29]
  buffer_store_dword v12, v138, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 123 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[54:55], s[54:55], s[70:71]
  s_andn2_b64 s[38:39], s[38:39], s[70:71]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s54, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s55, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[54:55]
  s_or_b64 s[28:29], s[26:27], s[38:39]
  s_bcnt1_i32_b64 s25, s[54:55]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v139, v15, v14, s[28:29]
  buffer_store_dword v12, v139, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 124 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[56:57], s[56:57], s[72:73]
  s_andn2_b64 s[40:41], s[40:41], s[72:73]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s56, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s57, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[56:57]
  s_or_b64 s[28:29], s[26:27], s[40:41]
  s_bcnt1_i32_b64 s25, s[56:57]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v140, v15, v14, s[28:29]
  buffer_store_dword v12, v140, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 125 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[58:59], s[58:59], s[74:75]
  s_andn2_b64 s[42:43], s[42:43], s[74:75]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s58, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s59, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[58:59]
  s_or_b64 s[28:29], s[26:27], s[42:43]
  s_bcnt1_i32_b64 s25, s[58:59]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v141, v15, v14, s[28:29]
  buffer_store_dword v12, v141, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 126 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[60:61], s[60:61], s[76:77]
  s_andn2_b64 s[44:45], s[44:45], s[76:77]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s60, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s61, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[60:61]
  s_or_b64 s[28:29], s[26:27], s[44:45]
  s_bcnt1_i32_b64 s25, s[60:61]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v142, v15, v14, s[28:29]
  buffer_store_dword v12, v142, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  // register 127 of the row: remove the absent lanes; the tie rank; the select mask
  s_andn2_b64 s[62:63], s[62:63], s[78:79]
  s_andn2_b64 s[46:47], s[46:47], s[78:79]
  // W_SV: the masks and the running counts to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_and_b32_e64 v13, s62, v1
  v_bcnt_u32_b32_e64 v14, v13, s21
  v_and_b32_e64 v13, s63, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_cmp_lt_u32_e64 s[26:27], v14, s20
  // W_VS: the last compare of the batch to the first scalar read of a pair: 5 wait states, no-ops alone
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_and_b64 s[26:27], s[26:27], s[62:63]
  s_or_b64 s[28:29], s[26:27], s[46:47]
  s_bcnt1_i32_b64 s25, s[62:63]
  s_add_u32 s21, s21, s25
  // W_SV: the select mask to the vector instructions: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  // the slot = n_before + the selected lanes below l; its byte offset, or the dropped offset
  v_and_b32_e64 v13, s28, v1
  v_bcnt_u32_b32_e64 v14, v13, s22
  v_and_b32_e64 v13, s29, v2
  v_bcnt_u32_b32_e64 v14, v13, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_cndmask_b32_e64 v143, v15, v14, s[28:29]
  buffer_store_dword v12, v143, s[8:11], 0 offen
  // the store to the next write of its data register: 2 wait states, no-ops alone
  s_nop 0
  s_nop 0
  v_add_u32_e32 v12, 64, v12
  s_bcnt1_i32_b64 s25, s[28:29]
  s_add_u32 s22, s22, s25
  s_waitcnt vmcnt(0)
label_done:
  s_waitcnt vmcnt(0)
  s_endpgm
.Lk1c2_select_end:
  .size k1c2_select, .Lk1c2_select_end-k1c2_select

.rodata
.p2align 6
.amdhsa_kernel k1c2_select
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_user_sgpr_count 2
  .amdhsa_kernarg_size 24
  .amdhsa_next_free_vgpr 144
  .amdhsa_next_free_sgpr 80
  .amdhsa_accum_offset 144
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.target: amdgcn-amd-amdhsa--gfx950
amdhsa.kernels:
  - .name: k1c2_select
    .symbol: k1c2_select.kd
    .kernarg_segment_size: 24
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 64
    .sgpr_count: 80
    .vgpr_count: 144
    .max_flat_workgroup_size: 64
    .args:
      - .size: 8
        .offset: 0
        .value_kind: global_buffer
      - .size: 8
        .offset: 8
        .value_kind: global_buffer
      - .size: 4
        .offset: 16
        .value_kind: by_value
...
.end_amdgpu_metadata
