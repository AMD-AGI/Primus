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
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl k1v0_score
.p2align 8
.type k1v0_score,@function
k1v0_score:
  // ENTRY (adapted from the AITER tile). Kernel arguments, wave and lane.
  s_load_dwordx2 s[8:9], s[0:1], 0
  s_load_dwordx2 s[12:13], s[0:1], 8
  s_load_dwordx2 s[16:17], s[0:1], 16
  s_load_dwordx2 s[4:5], s[0:1], 24
  s_load_dword s20, s[0:1], 32
  s_load_dword s21, s[0:1], 36
  v_lshrrev_b32_e32 v1, 6, v0
  v_and_b32_e32 v0, 63, v0
  v_readfirstlane_b32 s22, v1
  s_waitcnt lgkmcnt(0)
  // the unit: U = 4x + wave; i0 = 64y; j0 = 64U
  s_lshl_b32 s23, s2, 2
  s_add_u32 s23, s23, s22
  s_lshl_b32 s24, s3, 6
  s_lshl_b32 s25, s23, 6
  // the output's descriptor (adapted from the AITER tile); num_records = 4 s s bytes
  s_mov_b32 s7, 0x20000
  s_and_b32 s5, s5, 0xffff
  s_or_b32 s5, s5, 0x40000
  s_mul_i32 s6, s20, s20
  s_lshl_b32 s6, s6, 2
  // lane pieces: l mod 16, l div 16
  v_and_b32_e32 v1, 15, v0
  v_lshrrev_b32_e32 v2, 4, v0
  // store addresses, one register per query block, written once and never again:
  //   (i0 + 16 qb + l mod 16) * 4s + 4 j0 + 16 (l div 16); the key block goes in the store's offset field
  s_lshl_b32 s27, s20, 2
  v_add_u32_e32 v3, s24, v1
  v_mul_lo_u32 v3, v3, s27
  v_lshlrev_b32_e32 v4, 4, v2
  s_lshl_b32 s30, s25, 2
  v_add_u32_e32 v4, s30, v4
  v_add_u32_e32 v5, v3, v4
  s_lshl_b32 s31, s20, 6
  v_add_u32_e32 v6, s31, v5
  v_add_u32_e32 v7, s31, v6
  v_add_u32_e32 v8, s31, v7
  // THE DECISION, PER WORKGROUP (the same in its four waves): 4x <= y computes; 4x > y: all four units are absent
  s_lshl_b32 s27, s2, 2
  s_cmp_le_u32 s27, s3
  s_cbranch_scc0 label_absent
  // COMPUTE PATH. Descriptors of q, k, w (adapted from the AITER tile); num_records in bytes
  s_mov_b32 s11, 0x20000
  s_and_b32 s9, s9, 0xffff
  s_or_b32 s9, s9, 0x40000
  s_mov_b32 s15, 0x20000
  s_and_b32 s13, s13, 0xffff
  s_or_b32 s13, s13, 0x40000
  s_mov_b32 s19, 0x20000
  s_and_b32 s17, s17, 0xffff
  s_or_b32 s17, s17, 0x40000
  s_lshl_b32 s10, s20, 13
  s_lshl_b32 s14, s20, 8
  s_lshl_b32 s18, s20, 7
  s_mov_b32 s29, 0x100
  s_mov_b32 s32, 4
  // LDS base vector: 32768 wave + 16 lane
  s_lshl_b32 s28, s22, 15
  v_lshlrev_b32_e32 v9, 4, v0
  v_add_u32_e32 v9, s28, v9
  // D = (i0 - j0) + (l mod 16) - 4 (l div 16): i - j of register 0 of block (0, 0)
  s_sub_u32 s27, s24, s25
  v_lshlrev_b32_e32 v3, 2, v2
  v_sub_u32_e32 v10, v1, v3
  v_add_u32_e32 v10, s27, v10
  // query offsets: (i0 + 16 qb + l mod 16) * 8192 + 16 (l div 16)
  v_add_u32_e32 v3, s24, v1
  v_lshlrev_b32_e32 v11, 13, v3
  v_lshlrev_b32_e32 v4, 4, v2
  v_add_u32_e32 v11, v11, v4
  s_mov_b32 s27, 0x20000
  v_add_u32_e32 v12, s27, v11
  v_add_u32_e32 v13, s27, v12
  v_add_u32_e32 v14, s27, v13
  // weight offsets: (i0 + 16 qb + l mod 16) * 128
  v_lshlrev_b32_e32 v15, 7, v3
  s_mov_b32 s27, 0x800
  v_add_u32_e32 v16, s27, v15
  v_add_u32_e32 v17, s27, v16
  v_add_u32_e32 v18, s27, v17
  // key offsets: (j0 + 16 kb + l mod 16) * 256 + 16 (l div 16)
  v_add_u32_e32 v3, s25, v1
  v_lshlrev_b32_e32 v27, 8, v3
  v_add_u32_e32 v27, v27, v4
  s_mov_b32 s27, 0x1000
  v_add_u32_e32 v28, s27, v27
  v_add_u32_e32 v29, s27, v28
  v_add_u32_e32 v30, s27, v29
  // FIRST LOADS. Keys: 16 LDS-DMA loads, one fragment each, into the wave's key region (once per unit).
  //   (adapted from the AITER tile.) The offset field is added to the LDS address too, so M0 is lowered by it.
  s_add_u32 m0, 0x0, s28
  buffer_load_dwordx4 v27, s[12:15], 0 offen offset:0 lds
  s_add_u32 m0, 0x3c0, s28
  buffer_load_dwordx4 v27, s[12:15], 0 offen offset:64 lds
  s_add_u32 m0, 0x780, s28
  buffer_load_dwordx4 v27, s[12:15], 0 offen offset:128 lds
  s_add_u32 m0, 0xb40, s28
  buffer_load_dwordx4 v27, s[12:15], 0 offen offset:192 lds
  s_add_u32 m0, 0x1000, s28
  buffer_load_dwordx4 v28, s[12:15], 0 offen offset:0 lds
  s_add_u32 m0, 0x13c0, s28
  buffer_load_dwordx4 v28, s[12:15], 0 offen offset:64 lds
  s_add_u32 m0, 0x1780, s28
  buffer_load_dwordx4 v28, s[12:15], 0 offen offset:128 lds
  s_add_u32 m0, 0x1b40, s28
  buffer_load_dwordx4 v28, s[12:15], 0 offen offset:192 lds
  s_add_u32 m0, 0x2000, s28
  buffer_load_dwordx4 v29, s[12:15], 0 offen offset:0 lds
  s_add_u32 m0, 0x23c0, s28
  buffer_load_dwordx4 v29, s[12:15], 0 offen offset:64 lds
  s_add_u32 m0, 0x2780, s28
  buffer_load_dwordx4 v29, s[12:15], 0 offen offset:128 lds
  s_add_u32 m0, 0x2b40, s28
  buffer_load_dwordx4 v29, s[12:15], 0 offen offset:192 lds
  s_add_u32 m0, 0x3000, s28
  buffer_load_dwordx4 v30, s[12:15], 0 offen offset:0 lds
  s_add_u32 m0, 0x33c0, s28
  buffer_load_dwordx4 v30, s[12:15], 0 offen offset:64 lds
  s_add_u32 m0, 0x3780, s28
  buffer_load_dwordx4 v30, s[12:15], 0 offen offset:128 lds
  s_add_u32 m0, 0x3b40, s28
  buffer_load_dwordx4 v30, s[12:15], 0 offen offset:192 lds
  // queries of head 0 into the wave's query region; weights of head 0
  s_add_u32 m0, 0x4000, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x43c0, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x4780, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x4b40, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:192 lds
  s_add_u32 m0, 0x5000, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x53c0, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x5780, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x5b40, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:192 lds
  s_add_u32 m0, 0x6000, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x63c0, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x6780, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x6b40, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:192 lds
  s_add_u32 m0, 0x7000, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x73c0, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x7780, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x7b40, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:192 lds
  buffer_load_dword v23, v15, s[16:19], 0 offen
  buffer_load_dword v24, v16, s[16:19], 0 offen
  buffer_load_dword v25, v17, s[16:19], 0 offen
  buffer_load_dword v26, v18, s[16:19], 0 offen
  // R1's state: +0.0, written once
  v_mov_b32_e32 v160, 0
  v_mov_b32_e32 v161, 0
  v_mov_b32_e32 v162, 0
  v_mov_b32_e32 v163, 0
  v_mov_b32_e32 v164, 0
  v_mov_b32_e32 v165, 0
  v_mov_b32_e32 v166, 0
  v_mov_b32_e32 v167, 0
  v_mov_b32_e32 v168, 0
  v_mov_b32_e32 v169, 0
  v_mov_b32_e32 v170, 0
  v_mov_b32_e32 v171, 0
  v_mov_b32_e32 v172, 0
  v_mov_b32_e32 v173, 0
  v_mov_b32_e32 v174, 0
  v_mov_b32_e32 v175, 0
  v_mov_b32_e32 v176, 0
  v_mov_b32_e32 v177, 0
  v_mov_b32_e32 v178, 0
  v_mov_b32_e32 v179, 0
  v_mov_b32_e32 v180, 0
  v_mov_b32_e32 v181, 0
  v_mov_b32_e32 v182, 0
  v_mov_b32_e32 v183, 0
  v_mov_b32_e32 v184, 0
  v_mov_b32_e32 v185, 0
  v_mov_b32_e32 v186, 0
  v_mov_b32_e32 v187, 0
  v_mov_b32_e32 v188, 0
  v_mov_b32_e32 v189, 0
  v_mov_b32_e32 v190, 0
  v_mov_b32_e32 v191, 0
  v_mov_b32_e32 v192, 0
  v_mov_b32_e32 v193, 0
  v_mov_b32_e32 v194, 0
  v_mov_b32_e32 v195, 0
  v_mov_b32_e32 v196, 0
  v_mov_b32_e32 v197, 0
  v_mov_b32_e32 v198, 0
  v_mov_b32_e32 v199, 0
  v_mov_b32_e32 v200, 0
  v_mov_b32_e32 v201, 0
  v_mov_b32_e32 v202, 0
  v_mov_b32_e32 v203, 0
  v_mov_b32_e32 v204, 0
  v_mov_b32_e32 v205, 0
  v_mov_b32_e32 v206, 0
  v_mov_b32_e32 v207, 0
  v_mov_b32_e32 v208, 0
  v_mov_b32_e32 v209, 0
  v_mov_b32_e32 v210, 0
  v_mov_b32_e32 v211, 0
  v_mov_b32_e32 v212, 0
  v_mov_b32_e32 v213, 0
  v_mov_b32_e32 v214, 0
  v_mov_b32_e32 v215, 0
  v_mov_b32_e32 v216, 0
  v_mov_b32_e32 v217, 0
  v_mov_b32_e32 v218, 0
  v_mov_b32_e32 v219, 0
  v_mov_b32_e32 v220, 0
  v_mov_b32_e32 v221, 0
  v_mov_b32_e32 v222, 0
  v_mov_b32_e32 v223, 0
  s_waitcnt vmcnt(0)
  // the 16 key fragments, read ONCE into registers (adapted from the AITER tile)
  ds_read_b128 v[32:35], v9 offset:0
  ds_read_b128 v[36:39], v9 offset:1024
  ds_read_b128 v[40:43], v9 offset:2048
  ds_read_b128 v[44:47], v9 offset:3072
  ds_read_b128 v[48:51], v9 offset:4096
  ds_read_b128 v[52:55], v9 offset:5120
  ds_read_b128 v[56:59], v9 offset:6144
  ds_read_b128 v[60:63], v9 offset:7168
  ds_read_b128 v[64:67], v9 offset:8192
  ds_read_b128 v[68:71], v9 offset:9216
  ds_read_b128 v[72:75], v9 offset:10240
  ds_read_b128 v[76:79], v9 offset:11264
  ds_read_b128 v[80:83], v9 offset:12288
  ds_read_b128 v[84:87], v9 offset:13312
  ds_read_b128 v[88:91], v9 offset:14336
  ds_read_b128 v[92:95], v9 offset:15360
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s26, 0
label_head:
  // HEAD LOOP, h = 0 .. 31. This head's queries are in the query region, its weights in v23..v26.
  s_waitcnt vmcnt(0)
  ds_read_b128 v[96:99], v9 offset:16384
  ds_read_b128 v[100:103], v9 offset:17408
  ds_read_b128 v[104:107], v9 offset:18432
  ds_read_b128 v[108:111], v9 offset:19456
  ds_read_b128 v[112:115], v9 offset:20480
  ds_read_b128 v[116:119], v9 offset:21504
  ds_read_b128 v[120:123], v9 offset:22528
  ds_read_b128 v[124:127], v9 offset:23552
  ds_read_b128 v[128:131], v9 offset:24576
  ds_read_b128 v[132:135], v9 offset:25600
  ds_read_b128 v[136:139], v9 offset:26624
  ds_read_b128 v[140:143], v9 offset:27648
  ds_read_b128 v[144:147], v9 offset:28672
  ds_read_b128 v[148:151], v9 offset:29696
  ds_read_b128 v[152:155], v9 offset:30720
  ds_read_b128 v[156:159], v9 offset:31744
  v_mov_b32_e32 v19, v23
  v_mov_b32_e32 v20, v24
  v_mov_b32_e32 v21, v25
  v_mov_b32_e32 v22, v26
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s26, 31
  s_cbranch_scc0 label_noload
  // h < 31: advance the q and w descriptors by one head (adapted from the AITER tile); 31 times in all
  s_add_u32 s8, s29, s8
  s_addc_u32 s9, 0, s9
  s_sub_u32 s10, s10, s29
  s_add_u32 s16, s32, s16
  s_addc_u32 s17, 0, s17
  s_sub_u32 s18, s18, s32
  // head h + 1's queries (the reads above have returned: lgkmcnt(0)) and weights
  s_add_u32 m0, 0x4000, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x43c0, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x4780, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x4b40, s28
  buffer_load_dwordx4 v11, s[8:11], 0 offen offset:192 lds
  s_add_u32 m0, 0x5000, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x53c0, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x5780, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x5b40, s28
  buffer_load_dwordx4 v12, s[8:11], 0 offen offset:192 lds
  s_add_u32 m0, 0x6000, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x63c0, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x6780, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x6b40, s28
  buffer_load_dwordx4 v13, s[8:11], 0 offen offset:192 lds
  s_add_u32 m0, 0x7000, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:0 lds
  s_add_u32 m0, 0x73c0, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:64 lds
  s_add_u32 m0, 0x7780, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:128 lds
  s_add_u32 m0, 0x7b40, s28
  buffer_load_dwordx4 v14, s[8:11], 0 offen offset:192 lds
  buffer_load_dword v23, v15, s[16:19], 0 offen
  buffer_load_dword v24, v16, s[16:19], 0 offen
  buffer_load_dword v25, v17, s[16:19], 0 offen
  buffer_load_dword v26, v18, s[16:19], 0 offen
label_mfma:
  // G: 64 MFMAs, K slices ascending; SrcA = key fragment, SrcB = query fragment; slice 0 starts from the constant 0
  v_mfma_f32_16x16x32_bf16 a[0:3], v[32:35], v[96:99], 0
  v_mfma_f32_16x16x32_bf16 a[4:7], v[32:35], v[112:115], 0
  v_mfma_f32_16x16x32_bf16 a[8:11], v[32:35], v[128:131], 0
  v_mfma_f32_16x16x32_bf16 a[12:15], v[32:35], v[144:147], 0
  v_mfma_f32_16x16x32_bf16 a[16:19], v[48:51], v[96:99], 0
  v_mfma_f32_16x16x32_bf16 a[20:23], v[48:51], v[112:115], 0
  v_mfma_f32_16x16x32_bf16 a[24:27], v[48:51], v[128:131], 0
  v_mfma_f32_16x16x32_bf16 a[28:31], v[48:51], v[144:147], 0
  v_mfma_f32_16x16x32_bf16 a[32:35], v[64:67], v[96:99], 0
  v_mfma_f32_16x16x32_bf16 a[36:39], v[64:67], v[112:115], 0
  v_mfma_f32_16x16x32_bf16 a[40:43], v[64:67], v[128:131], 0
  v_mfma_f32_16x16x32_bf16 a[44:47], v[64:67], v[144:147], 0
  v_mfma_f32_16x16x32_bf16 a[48:51], v[80:83], v[96:99], 0
  v_mfma_f32_16x16x32_bf16 a[52:55], v[80:83], v[112:115], 0
  v_mfma_f32_16x16x32_bf16 a[56:59], v[80:83], v[128:131], 0
  v_mfma_f32_16x16x32_bf16 a[60:63], v[80:83], v[144:147], 0
  v_mfma_f32_16x16x32_bf16 a[0:3], v[36:39], v[100:103], a[0:3]
  v_mfma_f32_16x16x32_bf16 a[4:7], v[36:39], v[116:119], a[4:7]
  v_mfma_f32_16x16x32_bf16 a[8:11], v[36:39], v[132:135], a[8:11]
  v_mfma_f32_16x16x32_bf16 a[12:15], v[36:39], v[148:151], a[12:15]
  v_mfma_f32_16x16x32_bf16 a[16:19], v[52:55], v[100:103], a[16:19]
  v_mfma_f32_16x16x32_bf16 a[20:23], v[52:55], v[116:119], a[20:23]
  v_mfma_f32_16x16x32_bf16 a[24:27], v[52:55], v[132:135], a[24:27]
  v_mfma_f32_16x16x32_bf16 a[28:31], v[52:55], v[148:151], a[28:31]
  v_mfma_f32_16x16x32_bf16 a[32:35], v[68:71], v[100:103], a[32:35]
  v_mfma_f32_16x16x32_bf16 a[36:39], v[68:71], v[116:119], a[36:39]
  v_mfma_f32_16x16x32_bf16 a[40:43], v[68:71], v[132:135], a[40:43]
  v_mfma_f32_16x16x32_bf16 a[44:47], v[68:71], v[148:151], a[44:47]
  v_mfma_f32_16x16x32_bf16 a[48:51], v[84:87], v[100:103], a[48:51]
  v_mfma_f32_16x16x32_bf16 a[52:55], v[84:87], v[116:119], a[52:55]
  v_mfma_f32_16x16x32_bf16 a[56:59], v[84:87], v[132:135], a[56:59]
  v_mfma_f32_16x16x32_bf16 a[60:63], v[84:87], v[148:151], a[60:63]
  v_mfma_f32_16x16x32_bf16 a[0:3], v[40:43], v[104:107], a[0:3]
  v_mfma_f32_16x16x32_bf16 a[4:7], v[40:43], v[120:123], a[4:7]
  v_mfma_f32_16x16x32_bf16 a[8:11], v[40:43], v[136:139], a[8:11]
  v_mfma_f32_16x16x32_bf16 a[12:15], v[40:43], v[152:155], a[12:15]
  v_mfma_f32_16x16x32_bf16 a[16:19], v[56:59], v[104:107], a[16:19]
  v_mfma_f32_16x16x32_bf16 a[20:23], v[56:59], v[120:123], a[20:23]
  v_mfma_f32_16x16x32_bf16 a[24:27], v[56:59], v[136:139], a[24:27]
  v_mfma_f32_16x16x32_bf16 a[28:31], v[56:59], v[152:155], a[28:31]
  v_mfma_f32_16x16x32_bf16 a[32:35], v[72:75], v[104:107], a[32:35]
  v_mfma_f32_16x16x32_bf16 a[36:39], v[72:75], v[120:123], a[36:39]
  v_mfma_f32_16x16x32_bf16 a[40:43], v[72:75], v[136:139], a[40:43]
  v_mfma_f32_16x16x32_bf16 a[44:47], v[72:75], v[152:155], a[44:47]
  v_mfma_f32_16x16x32_bf16 a[48:51], v[88:91], v[104:107], a[48:51]
  v_mfma_f32_16x16x32_bf16 a[52:55], v[88:91], v[120:123], a[52:55]
  v_mfma_f32_16x16x32_bf16 a[56:59], v[88:91], v[136:139], a[56:59]
  v_mfma_f32_16x16x32_bf16 a[60:63], v[88:91], v[152:155], a[60:63]
  v_mfma_f32_16x16x32_bf16 a[0:3], v[44:47], v[108:111], a[0:3]
  v_mfma_f32_16x16x32_bf16 a[4:7], v[44:47], v[124:127], a[4:7]
  v_mfma_f32_16x16x32_bf16 a[8:11], v[44:47], v[140:143], a[8:11]
  v_mfma_f32_16x16x32_bf16 a[12:15], v[44:47], v[156:159], a[12:15]
  v_mfma_f32_16x16x32_bf16 a[16:19], v[60:63], v[108:111], a[16:19]
  v_mfma_f32_16x16x32_bf16 a[20:23], v[60:63], v[124:127], a[20:23]
  v_mfma_f32_16x16x32_bf16 a[24:27], v[60:63], v[140:143], a[24:27]
  v_mfma_f32_16x16x32_bf16 a[28:31], v[60:63], v[156:159], a[28:31]
  v_mfma_f32_16x16x32_bf16 a[32:35], v[76:79], v[108:111], a[32:35]
  v_mfma_f32_16x16x32_bf16 a[36:39], v[76:79], v[124:127], a[36:39]
  v_mfma_f32_16x16x32_bf16 a[40:43], v[76:79], v[140:143], a[40:43]
  v_mfma_f32_16x16x32_bf16 a[44:47], v[76:79], v[156:159], a[44:47]
  v_mfma_f32_16x16x32_bf16 a[48:51], v[92:95], v[108:111], a[48:51]
  v_mfma_f32_16x16x32_bf16 a[52:55], v[92:95], v[124:127], a[52:55]
  v_mfma_f32_16x16x32_bf16 a[56:59], v[92:95], v[140:143], a[56:59]
  v_mfma_f32_16x16x32_bf16 a[60:63], v[92:95], v[156:159], a[60:63]
  // 20 wait states before the accumulator reads (the CDNA ISA guide's required wait states for MFMA results)
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  // M1, M2, R1 per accumulator register: read; max with 0; times the weight of the lane's query row; add into the state
  v_accvgpr_read_b32 v27, a0
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v19
  v_add_f32_e32 v160, v160, v27
  v_accvgpr_read_b32 v28, a1
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v19
  v_add_f32_e32 v161, v161, v28
  v_accvgpr_read_b32 v29, a2
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v19
  v_add_f32_e32 v162, v162, v29
  v_accvgpr_read_b32 v30, a3
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v19
  v_add_f32_e32 v163, v163, v30
  v_accvgpr_read_b32 v27, a4
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v20
  v_add_f32_e32 v164, v164, v27
  v_accvgpr_read_b32 v28, a5
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v20
  v_add_f32_e32 v165, v165, v28
  v_accvgpr_read_b32 v29, a6
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v20
  v_add_f32_e32 v166, v166, v29
  v_accvgpr_read_b32 v30, a7
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v20
  v_add_f32_e32 v167, v167, v30
  v_accvgpr_read_b32 v27, a8
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v21
  v_add_f32_e32 v168, v168, v27
  v_accvgpr_read_b32 v28, a9
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v21
  v_add_f32_e32 v169, v169, v28
  v_accvgpr_read_b32 v29, a10
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v21
  v_add_f32_e32 v170, v170, v29
  v_accvgpr_read_b32 v30, a11
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v21
  v_add_f32_e32 v171, v171, v30
  v_accvgpr_read_b32 v27, a12
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v22
  v_add_f32_e32 v172, v172, v27
  v_accvgpr_read_b32 v28, a13
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v22
  v_add_f32_e32 v173, v173, v28
  v_accvgpr_read_b32 v29, a14
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v22
  v_add_f32_e32 v174, v174, v29
  v_accvgpr_read_b32 v30, a15
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v22
  v_add_f32_e32 v175, v175, v30
  v_accvgpr_read_b32 v27, a16
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v19
  v_add_f32_e32 v176, v176, v27
  v_accvgpr_read_b32 v28, a17
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v19
  v_add_f32_e32 v177, v177, v28
  v_accvgpr_read_b32 v29, a18
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v19
  v_add_f32_e32 v178, v178, v29
  v_accvgpr_read_b32 v30, a19
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v19
  v_add_f32_e32 v179, v179, v30
  v_accvgpr_read_b32 v27, a20
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v20
  v_add_f32_e32 v180, v180, v27
  v_accvgpr_read_b32 v28, a21
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v20
  v_add_f32_e32 v181, v181, v28
  v_accvgpr_read_b32 v29, a22
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v20
  v_add_f32_e32 v182, v182, v29
  v_accvgpr_read_b32 v30, a23
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v20
  v_add_f32_e32 v183, v183, v30
  v_accvgpr_read_b32 v27, a24
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v21
  v_add_f32_e32 v184, v184, v27
  v_accvgpr_read_b32 v28, a25
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v21
  v_add_f32_e32 v185, v185, v28
  v_accvgpr_read_b32 v29, a26
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v21
  v_add_f32_e32 v186, v186, v29
  v_accvgpr_read_b32 v30, a27
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v21
  v_add_f32_e32 v187, v187, v30
  v_accvgpr_read_b32 v27, a28
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v22
  v_add_f32_e32 v188, v188, v27
  v_accvgpr_read_b32 v28, a29
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v22
  v_add_f32_e32 v189, v189, v28
  v_accvgpr_read_b32 v29, a30
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v22
  v_add_f32_e32 v190, v190, v29
  v_accvgpr_read_b32 v30, a31
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v22
  v_add_f32_e32 v191, v191, v30
  v_accvgpr_read_b32 v27, a32
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v19
  v_add_f32_e32 v192, v192, v27
  v_accvgpr_read_b32 v28, a33
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v19
  v_add_f32_e32 v193, v193, v28
  v_accvgpr_read_b32 v29, a34
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v19
  v_add_f32_e32 v194, v194, v29
  v_accvgpr_read_b32 v30, a35
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v19
  v_add_f32_e32 v195, v195, v30
  v_accvgpr_read_b32 v27, a36
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v20
  v_add_f32_e32 v196, v196, v27
  v_accvgpr_read_b32 v28, a37
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v20
  v_add_f32_e32 v197, v197, v28
  v_accvgpr_read_b32 v29, a38
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v20
  v_add_f32_e32 v198, v198, v29
  v_accvgpr_read_b32 v30, a39
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v20
  v_add_f32_e32 v199, v199, v30
  v_accvgpr_read_b32 v27, a40
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v21
  v_add_f32_e32 v200, v200, v27
  v_accvgpr_read_b32 v28, a41
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v21
  v_add_f32_e32 v201, v201, v28
  v_accvgpr_read_b32 v29, a42
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v21
  v_add_f32_e32 v202, v202, v29
  v_accvgpr_read_b32 v30, a43
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v21
  v_add_f32_e32 v203, v203, v30
  v_accvgpr_read_b32 v27, a44
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v22
  v_add_f32_e32 v204, v204, v27
  v_accvgpr_read_b32 v28, a45
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v22
  v_add_f32_e32 v205, v205, v28
  v_accvgpr_read_b32 v29, a46
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v22
  v_add_f32_e32 v206, v206, v29
  v_accvgpr_read_b32 v30, a47
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v22
  v_add_f32_e32 v207, v207, v30
  v_accvgpr_read_b32 v27, a48
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v19
  v_add_f32_e32 v208, v208, v27
  v_accvgpr_read_b32 v28, a49
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v19
  v_add_f32_e32 v209, v209, v28
  v_accvgpr_read_b32 v29, a50
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v19
  v_add_f32_e32 v210, v210, v29
  v_accvgpr_read_b32 v30, a51
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v19
  v_add_f32_e32 v211, v211, v30
  v_accvgpr_read_b32 v27, a52
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v20
  v_add_f32_e32 v212, v212, v27
  v_accvgpr_read_b32 v28, a53
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v20
  v_add_f32_e32 v213, v213, v28
  v_accvgpr_read_b32 v29, a54
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v20
  v_add_f32_e32 v214, v214, v29
  v_accvgpr_read_b32 v30, a55
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v20
  v_add_f32_e32 v215, v215, v30
  v_accvgpr_read_b32 v27, a56
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v21
  v_add_f32_e32 v216, v216, v27
  v_accvgpr_read_b32 v28, a57
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v21
  v_add_f32_e32 v217, v217, v28
  v_accvgpr_read_b32 v29, a58
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v21
  v_add_f32_e32 v218, v218, v29
  v_accvgpr_read_b32 v30, a59
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v21
  v_add_f32_e32 v219, v219, v30
  v_accvgpr_read_b32 v27, a60
  v_max_f32_e32 v27, 0, v27
  v_mul_f32_e32 v27, v27, v22
  v_add_f32_e32 v220, v220, v27
  v_accvgpr_read_b32 v28, a61
  v_max_f32_e32 v28, 0, v28
  v_mul_f32_e32 v28, v28, v22
  v_add_f32_e32 v221, v221, v28
  v_accvgpr_read_b32 v29, a62
  v_max_f32_e32 v29, 0, v29
  v_mul_f32_e32 v29, v29, v22
  v_add_f32_e32 v222, v222, v29
  v_accvgpr_read_b32 v30, a63
  v_max_f32_e32 v30, 0, v30
  v_mul_f32_e32 v30, v30, v22
  v_add_f32_e32 v223, v223, v30
  s_add_u32 s26, s26, 1
  s_cmp_lt_u32 s26, 32
  s_cbranch_scc1 label_head
  // V and W: per register, keep the score where i - j >= 0, else -inf; then the block's store.
  //   (in a unit with U > y, i - j <= -1 in every lane: all -inf)
  v_mov_b32_e32 v4, 0xff800000
  v_add_u32_e32 v3, 0x0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v160, v4, v160, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v161, v4, v161, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v162, v4, v162, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v163, v4, v163, s[34:35]
  buffer_store_dwordx4 v[160:163], v5, s[4:7], 0 offen offset:0
  v_add_u32_e32 v3, 0x10, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v164, v4, v164, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v165, v4, v165, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v166, v4, v166, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v167, v4, v167, s[34:35]
  buffer_store_dwordx4 v[164:167], v6, s[4:7], 0 offen offset:0
  v_add_u32_e32 v3, 0x20, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v168, v4, v168, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v169, v4, v169, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v170, v4, v170, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v171, v4, v171, s[34:35]
  buffer_store_dwordx4 v[168:171], v7, s[4:7], 0 offen offset:0
  v_add_u32_e32 v3, 0x30, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v172, v4, v172, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v173, v4, v173, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v174, v4, v174, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v175, v4, v175, s[34:35]
  buffer_store_dwordx4 v[172:175], v8, s[4:7], 0 offen offset:0
  v_add_u32_e32 v3, 0xfffffff0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v176, v4, v176, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v177, v4, v177, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v178, v4, v178, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v179, v4, v179, s[34:35]
  buffer_store_dwordx4 v[176:179], v5, s[4:7], 0 offen offset:64
  v_add_u32_e32 v3, 0x0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v180, v4, v180, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v181, v4, v181, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v182, v4, v182, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v183, v4, v183, s[34:35]
  buffer_store_dwordx4 v[180:183], v6, s[4:7], 0 offen offset:64
  v_add_u32_e32 v3, 0x10, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v184, v4, v184, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v185, v4, v185, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v186, v4, v186, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v187, v4, v187, s[34:35]
  buffer_store_dwordx4 v[184:187], v7, s[4:7], 0 offen offset:64
  v_add_u32_e32 v3, 0x20, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v188, v4, v188, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v189, v4, v189, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v190, v4, v190, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v191, v4, v191, s[34:35]
  buffer_store_dwordx4 v[188:191], v8, s[4:7], 0 offen offset:64
  v_add_u32_e32 v3, 0xffffffe0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v192, v4, v192, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v193, v4, v193, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v194, v4, v194, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v195, v4, v195, s[34:35]
  buffer_store_dwordx4 v[192:195], v5, s[4:7], 0 offen offset:128
  v_add_u32_e32 v3, 0xfffffff0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v196, v4, v196, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v197, v4, v197, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v198, v4, v198, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v199, v4, v199, s[34:35]
  buffer_store_dwordx4 v[196:199], v6, s[4:7], 0 offen offset:128
  v_add_u32_e32 v3, 0x0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v200, v4, v200, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v201, v4, v201, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v202, v4, v202, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v203, v4, v203, s[34:35]
  buffer_store_dwordx4 v[200:203], v7, s[4:7], 0 offen offset:128
  v_add_u32_e32 v3, 0x10, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v204, v4, v204, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v205, v4, v205, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v206, v4, v206, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v207, v4, v207, s[34:35]
  buffer_store_dwordx4 v[204:207], v8, s[4:7], 0 offen offset:128
  v_add_u32_e32 v3, 0xffffffd0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v208, v4, v208, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v209, v4, v209, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v210, v4, v210, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v211, v4, v211, s[34:35]
  buffer_store_dwordx4 v[208:211], v5, s[4:7], 0 offen offset:192
  v_add_u32_e32 v3, 0xffffffe0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v212, v4, v212, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v213, v4, v213, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v214, v4, v214, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v215, v4, v215, s[34:35]
  buffer_store_dwordx4 v[212:215], v6, s[4:7], 0 offen offset:192
  v_add_u32_e32 v3, 0xfffffff0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v216, v4, v216, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v217, v4, v217, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v218, v4, v218, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v219, v4, v219, s[34:35]
  buffer_store_dwordx4 v[216:219], v7, s[4:7], 0 offen offset:192
  v_add_u32_e32 v3, 0x0, v10
  v_cmp_ge_i32_e64 s[34:35], v3, 0
  v_cndmask_b32_e64 v220, v4, v220, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 1
  v_cndmask_b32_e64 v221, v4, v221, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 2
  v_cndmask_b32_e64 v222, v4, v222, s[34:35]
  v_cmp_ge_i32_e64 s[34:35], v3, 3
  v_cndmask_b32_e64 v223, v4, v223, s[34:35]
  buffer_store_dwordx4 v[220:223], v8, s[4:7], 0 offen offset:192
label_end:
  // (adapted from the AITER tile)
  s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
  s_endpgm
label_noload:
  // the last head issues no load: 11 wait states between the query reads and the first MFMA on this path too
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_nop 0
  s_branch label_mfma
label_absent:
  // ABSENT WORKGROUP (4x > y): no load, no compute. full_write = 0: end. full_write != 0: 16 stores of -inf, end.
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 label_end
  v_mov_b32_e32 v32, 0xff800000
  v_mov_b32_e32 v33, 0xff800000
  v_mov_b32_e32 v34, 0xff800000
  v_mov_b32_e32 v35, 0xff800000
  buffer_store_dwordx4 v[32:35], v5, s[4:7], 0 offen offset:0
  buffer_store_dwordx4 v[32:35], v6, s[4:7], 0 offen offset:0
  buffer_store_dwordx4 v[32:35], v7, s[4:7], 0 offen offset:0
  buffer_store_dwordx4 v[32:35], v8, s[4:7], 0 offen offset:0
  buffer_store_dwordx4 v[32:35], v5, s[4:7], 0 offen offset:64
  buffer_store_dwordx4 v[32:35], v6, s[4:7], 0 offen offset:64
  buffer_store_dwordx4 v[32:35], v7, s[4:7], 0 offen offset:64
  buffer_store_dwordx4 v[32:35], v8, s[4:7], 0 offen offset:64
  buffer_store_dwordx4 v[32:35], v5, s[4:7], 0 offen offset:128
  buffer_store_dwordx4 v[32:35], v6, s[4:7], 0 offen offset:128
  buffer_store_dwordx4 v[32:35], v7, s[4:7], 0 offen offset:128
  buffer_store_dwordx4 v[32:35], v8, s[4:7], 0 offen offset:128
  buffer_store_dwordx4 v[32:35], v5, s[4:7], 0 offen offset:192
  buffer_store_dwordx4 v[32:35], v6, s[4:7], 0 offen offset:192
  buffer_store_dwordx4 v[32:35], v7, s[4:7], 0 offen offset:192
  buffer_store_dwordx4 v[32:35], v8, s[4:7], 0 offen offset:192
  s_branch label_end
.Lfunc_end_k1v0_score:
.size k1v0_score, .Lfunc_end_k1v0_score-k1v0_score

.rodata
.p2align 6
.amdhsa_kernel k1v0_score
  .amdhsa_group_segment_fixed_size 131840
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_kernarg_size 40
  .amdhsa_user_sgpr_count 2
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_next_free_vgpr 288
  .amdhsa_next_free_sgpr 36
  .amdhsa_accum_offset 224
  .amdhsa_reserve_vcc 1
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_dx10_clamp 0
  .amdhsa_ieee_mode 0
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name:            k1v0_score
    .symbol:          k1v0_score.kd
    .kernarg_segment_size: 40
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 131840
    .private_segment_fixed_size: 0
    .wavefront_size:  64
    .sgpr_count:      36
    .vgpr_count:      288
    .agpr_count:      64
    .max_flat_workgroup_size: 256
    .reqd_workgroup_size: [ 256, 1, 1 ]
    .args:
      - .name:           q
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
        .address_space:  global
        .actual_access:  read_only
      - .name:           k
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
        .address_space:  global
        .actual_access:  read_only
      - .name:           w
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
        .address_space:  global
        .actual_access:  read_only
      - .name:           out
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
        .address_space:  global
        .actual_access:  read_write
      - .name:           s
        .offset:         32
        .size:           4
        .value_kind:     by_value
        .value_type:     i32
      - .name:           full_write
        .offset:         36
        .size:           4
        .value_kind:     by_value
        .value_type:     i32
...
.end_amdgpu_metadata
