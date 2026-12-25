/*****************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 ****************************************************************************/

// One pass over the FP32 master shard of every MXFP4 (de-oscillated) weight:
//   Adam/AdamW with in-kernel global-norm clipping (fused_adam_clip_kernel.cu)
//   + BF16 model-parameter writeback
//   + weight de-oscillation tracking/closure (Primus-Turbo weight_deosc_qdq,
//     direct QDQ, packed layout).
//
// The per-element arithmetic is copied expression for expression from the two
// stock kernels, so every output is bit-identical to running them back to back:
//   * Adam: fused_adam_clip_kernel<AdamW, MomentT, GradT> (same compiler, flags).
//   * deosc: weight_deosc_qdq_kernel<Seed=false, Close, Count=false, Packed>.
//     A wave owns one 32x32 tile (MXFP4 2-D block); the tile is quantized from
//     the BF16-rounded updated master with the same gfx950 cvt instructions.
//
// Snapshot traffic is removed, not just re-ordered:
//   * previous == bf16(master) after every stock deosc call (a snapped element
//     gets master = qdq and previous = qdq). So previous is recomputed from the
//     master the Adam pass reads anyway; it is written only on closure steps.
//   * previous_qdq == QDQ(bf16(master)) unless the last call was a closure
//     (snapping can move a tile's amax). The kernel recomputes it from the old
//     master tile unless ReadPrevQ (state slab valid), and writes it only on
//     closure steps. The Python side tracks which slabs are stale and
//     materializes them (kernel below, Materialize=true) before any stock use.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <hip/hip_bfloat16.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>

namespace {

constexpr int kWave = 64;
constexpr int kBlock = 256;  // four waves; consecutive waves take consecutive global tile indices
constexpr int kMeta = 18;    // int64 words per tensor

enum MetaField {
  F_GRAD = 0, F_MASTER, F_EXP_AVG, F_EXP_AVG_SQ, F_MODEL, F_PREV, F_PREVQ, F_DIST, F_DISTQ,
  F_NUMEL, F_ROWS, F_COLS, F_START, F_FIRST_TILE_ROW, F_TILE_BEGIN, F_FLAGS
};  // words 16 and 17 are padding; optfuse_patches.py's _F mirrors this layout
enum Flags : int64_t {
  FLAG_CLOSE = 1, FLAG_READ_PREVQ = 2, FLAG_GROUPED = 4, FLAG_VEC = 8
};

__device__ __forceinline__ uint32_t f2u(float f) { return __float_as_uint(f); }
__device__ __forceinline__ float u2f(uint32_t u) { return __uint_as_float(u); }

// float(hip_bfloat16(x)), the BF16 grid the forward quantizer sees.
__device__ __forceinline__ float bf16_round(float x) {
  return static_cast<float>(hip_bfloat16(x));
}

// Wave amax over 16 values per lane and E8M0 scale: weight_deosc_qdq_kernel.
__device__ __forceinline__ float tile_scale(const float* values, int64_t rows, int64_t cols,
                                            int64_t start, int64_t numel, int64_t matrix,
                                            bool grouped, int rounding_bias) {
  uint32_t amax = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = max(amax, f2u(values[i]) & 0x7fffffffU);
#pragma unroll
  for (int delta = 32; delta > 0; delta >>= 1) amax = max(amax, __shfl_xor(amax, delta, kWave));
  if (amax > 0x7f800000U) {
    const int64_t matrix_begin = matrix * rows * cols;
    const bool partial_matrix = start > matrix_begin || start + numel < matrix_begin + rows * cols;
    const bool flydsl = grouped && cols % 64 == 0 && (rows % 64 == 0 || partial_matrix);
    if (!flydsl) {
      float finite_max = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) finite_max = fmaxf(finite_max, fabsf(values[i]));
#pragma unroll
      for (int delta = 32; delta > 0; delta >>= 1)
        finite_max = fmaxf(finite_max, __shfl_xor(finite_max, delta, kWave));
      amax = f2u(finite_max);
    }
  }
  const int exponent = static_cast<int>(((amax + rounding_bias) >> 23) & 511) - 2;
  const uint32_t biased = static_cast<uint32_t>(max(0, min(255, exponent)));
  return u2f(biased << 23);
}

// QDQ of a value pair -> two BF16 bit patterns packed (low = first).
__device__ __forceinline__ uint32_t qdq_pair(float a, float b, float scale) {
#if defined(__gfx950__)
  uint32_t packed_fp4 = 0;
  asm volatile("v_cvt_scalef32_pk_fp4_f32 %0, %1, %2, %3"
               : "+v"(packed_fp4)
               : "v"(a), "v"(b), "v"(scale));
  uint32_t packed_bf16;
  asm volatile("v_cvt_scalef32_pk_bf16_fp4 %0, %1, %2 op_sel:[0,0]"
               : "=v"(packed_bf16)
               : "v"(packed_fp4), "v"(scale));
  return packed_bf16;
#else
  __builtin_trap();
  return 0;
#endif
}

__device__ __forceinline__ int find_tensor(const int64_t* __restrict__ meta, int n, int64_t tile) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (meta[mid * kMeta + F_TILE_BEGIN] <= tile) lo = mid; else hi = mid - 1;
  }
  return lo;
}

// Load 4 contiguous BF16/FP32 values as float.
template <typename T>
__device__ __forceinline__ void load4(const T* p, float* out) {
  if constexpr (std::is_same_v<T, float>) {
    const float4 x = *reinterpret_cast<const float4*>(p);
    out[0] = x.x; out[1] = x.y; out[2] = x.z; out[3] = x.w;
  } else {
    const uint2 x = *reinterpret_cast<const uint2*>(p);
    out[0] = c10::detail::f32_from_bits(static_cast<uint16_t>(x.x & 0xffffU));
    out[1] = c10::detail::f32_from_bits(static_cast<uint16_t>(x.x >> 16));
    out[2] = c10::detail::f32_from_bits(static_cast<uint16_t>(x.y & 0xffffU));
    out[3] = c10::detail::f32_from_bits(static_cast<uint16_t>(x.y >> 16));
  }
}

template <bool AdamW, typename MomentT, typename GradT, bool Materialize>
__global__ __launch_bounds__(kBlock) void optfuse_adam_deosc_kernel(
    const int64_t* __restrict__ meta, int num_tensors, int64_t total_tiles,
    float beta1, float beta2, float step_size, float beta2_corr_inv, float epsilon, float lr,
    float decay, const float* __restrict__ grad_norm, float max_norm, int rounding_bias,
    float ratio_threshold, float eps) {
#if defined(__gfx950__)
  const int lane = threadIdx.x % kWave;
  const int64_t gtile = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.x / kWave;
  if (gtile >= total_tiles) return;
  const int t = find_tensor(meta, num_tensors, gtile);
  const int64_t* m_ = meta + t * kMeta;
  const int64_t numel = m_[F_NUMEL], rows = m_[F_ROWS], cols = m_[F_COLS], start = m_[F_START];
  const int64_t flags = m_[F_FLAGS];
  const bool close = (flags & FLAG_CLOSE) != 0;
  const bool read_prevq = (flags & FLAG_READ_PREVQ) != 0;
  const bool grouped = (flags & FLAG_GROUPED) != 0;
  const bool vec = (flags & FLAG_VEC) != 0;

  const int64_t tile = gtile - m_[F_TILE_BEGIN];
  const int64_t tile_cols = (cols + 31) / 32;
  const int64_t tile_row = m_[F_FIRST_TILE_ROW] + tile / tile_cols;
  const int64_t tile_rows_per_matrix = (rows + 31) / 32;
  const int64_t matrix = tile_row / tile_rows_per_matrix;
  const int64_t row_base = (tile_row % tile_rows_per_matrix) * 32;
  const int64_t col_base = (tile % tile_cols) * 32;

  GradT* __restrict__ grad = reinterpret_cast<GradT*>(m_[F_GRAD]);
  float* __restrict__ master = reinterpret_cast<float*>(m_[F_MASTER]);
  MomentT* __restrict__ exp_avg = reinterpret_cast<MomentT*>(m_[F_EXP_AVG]);
  MomentT* __restrict__ exp_avg_sq = reinterpret_cast<MomentT*>(m_[F_EXP_AVG_SQ]);
  c10::BFloat16* __restrict__ model_param = reinterpret_cast<c10::BFloat16*>(m_[F_MODEL]);
  uint16_t* __restrict__ previous = reinterpret_cast<uint16_t*>(m_[F_PREV]);
  uint16_t* __restrict__ previous_qdq = reinterpret_cast<uint16_t*>(m_[F_PREVQ]);
  float* __restrict__ dist = reinterpret_cast<float*>(m_[F_DIST]);
  float* __restrict__ dist_qdq = reinterpret_cast<float*>(m_[F_DISTQ]);

  // Lane owns 4 quads of 4 contiguous columns: element e = quad*256 + lane*4.
  int64_t offset[4];
  bool full[4];
  uint32_t valid_mask = 0;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int e = q * 256 + lane * 4;
    const int64_t row = row_base + e / 32;
    const int64_t col = col_base + e % 32;
    offset[q] = (matrix * rows + row) * cols + col - start;
    bool all = true;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bool v = row < rows && col + j < cols && offset[q] + j >= 0 && offset[q] + j < numel;
      if (v) valid_mask |= 1u << (q * 4 + j);
      all = all && v;
    }
    full[q] = all;
  }
  auto valid = [&](int i) { return (valid_mask >> i) & 1u; };

  float p_old[16];
  // ---------------------------------------------------------------- loads
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if (vec && full[q]) {
      load4(master + offset[q], p_old + q * 4);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        p_old[q * 4 + j] = valid(q * 4 + j) ? master[offset[q] + j] : 0.0f;
    }
  }

  float old_values[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) old_values[i] = valid(i) ? bf16_round(p_old[i]) : 0.0f;

  if constexpr (Materialize) {
    const float scale = tile_scale(old_values, rows, cols, start, numel, matrix, grouped,
                                   rounding_bias);
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const uint32_t qq = qdq_pair(old_values[i], old_values[i + 1], scale);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (!valid(i + j)) continue;
        const int64_t o = offset[(i + j) / 4] + (i + j) % 4;
        previous[o] = static_cast<uint16_t>(f2u(old_values[i + j]) >> 16);
        previous_qdq[o] = static_cast<uint16_t>((qq >> (16 * j)) & 0xffffU);
      }
    }
    return;
  } else {
    float g[16], m[16], v[16], d[16], dq[16];
    uint32_t old_q_bits[8];  // packed BF16 pairs of previous_qdq
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (vec && full[q]) {
        load4(grad + offset[q], g + q * 4);
        load4(exp_avg + offset[q], m + q * 4);
        load4(exp_avg_sq + offset[q], v + q * 4);
        load4(dist + offset[q], d + q * 4);
        load4(dist_qdq + offset[q], dq + q * 4);
        if (read_prevq) {
          const uint2 x = *reinterpret_cast<const uint2*>(previous_qdq + offset[q]);
          old_q_bits[q * 2] = x.x;
          old_q_bits[q * 2 + 1] = x.y;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = q * 4 + j;
          const int64_t o = offset[q] + j;
          const bool ok = valid(i);
          g[i] = ok ? static_cast<float>(grad[o]) : 0.0f;
          m[i] = ok ? static_cast<float>(exp_avg[o]) : 0.0f;
          v[i] = ok ? static_cast<float>(exp_avg_sq[o]) : 0.0f;
          d[i] = ok ? dist[o] : 0.0f;
          dq[i] = ok ? dist_qdq[o] : 0.0f;
        }
        if (read_prevq) {
#pragma unroll
          for (int j = 0; j < 4; j += 2) {
            const int i = q * 4 + j;
            const uint32_t lo = valid(i) ? previous_qdq[offset[q] + j] : 0u;
            const uint32_t hi = valid(i + 1) ? previous_qdq[offset[q] + j + 1] : 0u;
            old_q_bits[i / 2] = lo | (hi << 16);
          }
        }
      }
    }

    // ------------------------------------------------- Adam (stock expressions)
    const float clip_coeff = max_norm / (*grad_norm + 1.0e-6f);
    const float grad_scale = clip_coeff < 1.0f ? clip_coeff : 1.0f;
    float p[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      p[j] = p_old[j];
      g[j] *= grad_scale;
      if constexpr (!AdamW) g[j] += decay * p[j];
      m[j] = beta1 * m[j] + (1.0f - beta1) * g[j];
      v[j] = beta2 * v[j] + (1.0f - beta2) * g[j] * g[j];
      const float denom = sqrtf(v[j] * beta2_corr_inv) + epsilon;
      if constexpr (AdamW) {
        p[j] = p[j] - step_size * (m[j] / denom) - lr * decay * p[j];
      } else {
        p[j] -= step_size * (m[j] / denom);
      }
    }

    // ------------------------------------------------- deosc on the new tile
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = valid(i) ? bf16_round(p[i]) : 0.0f;
    const float scale = tile_scale(values, rows, cols, start, numel, matrix, grouped,
                                   rounding_bias);
    if (!read_prevq) {
      const float old_scale = tile_scale(old_values, rows, cols, start, numel, matrix, grouped,
                                         rounding_bias);
#pragma unroll
      for (int i = 0; i < 16; i += 2)
        old_q_bits[i / 2] = qdq_pair(old_values[i], old_values[i + 1], old_scale);
    }

    float master_out[16];
    uint32_t prev_bits[8], qdq_bits[8];
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const uint32_t packed_bf16 = qdq_pair(values[i], values[i + 1], scale);
      qdq_bits[i / 2] = packed_bf16;
      uint32_t next_prev = (f2u(values[i]) >> 16) | (f2u(values[i + 1]) & 0xffff0000U);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        master_out[i + j] = p[i + j];
        const hip_bfloat16 current(values[i + j]);
        const hip_bfloat16 qdq(u2f(((packed_bf16 >> (16 * j)) & 0xffffU) << 16));
        const hip_bfloat16 old(old_values[i + j]);
        const hip_bfloat16 old_q(u2f(((old_q_bits[i / 2] >> (16 * j)) & 0xffffU) << 16));
        const hip_bfloat16 delta = current - old;
        const hip_bfloat16 delta_q = qdq - old_q;
        d[i + j] += fabsf(static_cast<float>(delta));
        dq[i + j] += fabsf(static_cast<float>(delta_q));
        if (close) {
          const float denominator = d[i + j] < eps ? eps : d[i + j];
          if (d[i + j] > 0.0f && dq[i + j] / denominator >= ratio_threshold) {
            master_out[i + j] = static_cast<float>(qdq);
            const uint32_t mask = 0xffffU << (16 * j);
            next_prev = (next_prev & ~mask) | (packed_bf16 & mask);
          }
        }
      }
      prev_bits[i / 2] = next_prev;
    }
    if (close) {
#pragma unroll
      for (int i = 0; i < 16; ++i) { d[i] = 0.0f; dq[i] = 0.0f; }
    }

    // ---------------------------------------------------------------- stores
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int b = q * 4;
      if (vec && full[q]) {
        const int64_t o = offset[q];
        *reinterpret_cast<float4*>(master + o) =
            {master_out[b], master_out[b + 1], master_out[b + 2], master_out[b + 3]};
        if constexpr (std::is_same_v<MomentT, float>) {
          *reinterpret_cast<float4*>(exp_avg + o) = {m[b], m[b + 1], m[b + 2], m[b + 3]};
          *reinterpret_cast<float4*>(exp_avg_sq + o) = {v[b], v[b + 1], v[b + 2], v[b + 3]};
        } else {
          uint2 mm, vv;
          mm.x = static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[b])) |
                 (static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[b + 1])) << 16);
          mm.y = static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[b + 2])) |
                 (static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[b + 3])) << 16);
          vv.x = static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[b])) |
                 (static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[b + 1])) << 16);
          vv.y = static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[b + 2])) |
                 (static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[b + 3])) << 16);
          *reinterpret_cast<uint2*>(exp_avg + o) = mm;
          *reinterpret_cast<uint2*>(exp_avg_sq + o) = vv;
        }
        if (model_param != nullptr) {
          uint2 pp;
          pp.x = static_cast<uint32_t>(static_cast<c10::BFloat16>(p[b]).x) |
                 (static_cast<uint32_t>(static_cast<c10::BFloat16>(p[b + 1]).x) << 16);
          pp.y = static_cast<uint32_t>(static_cast<c10::BFloat16>(p[b + 2]).x) |
                 (static_cast<uint32_t>(static_cast<c10::BFloat16>(p[b + 3]).x) << 16);
          *reinterpret_cast<uint2*>(model_param + o) = pp;
        }
        *reinterpret_cast<float4*>(dist + o) = {d[b], d[b + 1], d[b + 2], d[b + 3]};
        *reinterpret_cast<float4*>(dist_qdq + o) = {dq[b], dq[b + 1], dq[b + 2], dq[b + 3]};
        if (close) {
          *reinterpret_cast<uint2*>(previous + o) = {prev_bits[q * 2], prev_bits[q * 2 + 1]};
          *reinterpret_cast<uint2*>(previous_qdq + o) = {qdq_bits[q * 2], qdq_bits[q * 2 + 1]};
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = b + j;
          if (!valid(i)) continue;
          const int64_t o = offset[q] + j;
          master[o] = master_out[i];
          exp_avg[o] = m[i];
          exp_avg_sq[o] = v[i];
          if (model_param != nullptr) model_param[o] = static_cast<c10::BFloat16>(p[i]);
          dist[o] = d[i];
          dist_qdq[o] = dq[i];
          if (close) {
            previous[o] = static_cast<uint16_t>((prev_bits[i / 2] >> (16 * (i % 2))) & 0xffffU);
            previous_qdq[o] = static_cast<uint16_t>((qdq_bits[i / 2] >> (16 * (i % 2))) & 0xffffU);
          }
        }
      }
    }
  }
#else
  __builtin_trap();
#endif
}

// ------------------------------------------------------------------------------------------
// Streaming kernel (BF16 moments and gradients). Same arithmetic, lower register footprint:
//   phase 1, quad by quad: load master/grad/moments, Adam, store master/moments/BF16 param
//            immediately; keep only the old and new BF16 bit patterns (packed, 2 per VGPR);
//   tile scales of the old and new BF16 tiles (wave shuffles, + LDS across W waves);
//   phase 2, quad by quad: QDQ, tracking, dist stores, snapshots/snaps on closing steps
//            (a snapped element's master is overwritten by the same thread, in order).
// W = waves per 32x32 tile (16/W elements per lane; launched with W = 1). MinWaves ->
// amdgpu_waves_per_eu.
// ------------------------------------------------------------------------------------------
template <int W>
__device__ __forceinline__ void tile_reduce(uint32_t& amax, float& finite_max,
                                            uint32_t (*lds)[4], int wave, int tile_in_block) {
#pragma unroll
  for (int delta = 32; delta > 0; delta >>= 1) {
    amax = max(amax, __shfl_xor(amax, delta, kWave));
    finite_max = fmaxf(finite_max, __shfl_xor(finite_max, delta, kWave));
  }
  if constexpr (W > 1) {
    if (threadIdx.x % kWave == 0) {
      lds[0][wave] = amax;
      lds[1][wave] = f2u(finite_max);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < W; ++k) {
      amax = max(amax, lds[0][tile_in_block * W + k]);
      finite_max = fmaxf(finite_max, u2f(lds[1][tile_in_block * W + k]));
    }
  }
}

__device__ __forceinline__ float scale_from(uint32_t amax, float finite_max, int64_t rows,
                                            int64_t cols, int64_t start, int64_t numel,
                                            int64_t matrix, bool grouped, int rounding_bias) {
  if (amax > 0x7f800000U) {
    const int64_t matrix_begin = matrix * rows * cols;
    const bool partial_matrix = start > matrix_begin || start + numel < matrix_begin + rows * cols;
    const bool flydsl = grouped && cols % 64 == 0 && (rows % 64 == 0 || partial_matrix);
    if (!flydsl) amax = f2u(finite_max);
  }
  const int exponent = static_cast<int>(((amax + rounding_bias) >> 23) & 511) - 2;
  const uint32_t biased = static_cast<uint32_t>(max(0, min(255, exponent)));
  return u2f(biased << 23);
}

__device__ __forceinline__ float bf16_bits_to_float(uint32_t packed, int j) {
  return u2f(((packed >> (16 * j)) & 0xffffU) << 16);
}

template <bool AdamW, typename MomentT, typename GradT, int W, int MinWaves>
__global__ __launch_bounds__(kBlock) __attribute__((amdgpu_waves_per_eu(MinWaves, 8)))
void optfuse_stream_kernel(
    const int64_t* __restrict__ meta, int num_tensors, int64_t total_tiles,
    float beta1, float beta2, float step_size, float beta2_corr_inv, float epsilon, float lr,
    float decay, const float* __restrict__ grad_norm, float max_norm, int rounding_bias,
    float ratio_threshold, float eps) {
#if defined(__gfx950__)
  constexpr int Q = 4 / W;    // quads per lane
  constexpr int TPB = 4 / W;  // tiles per block
  __shared__ uint32_t lds[2][4][4];
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int tile_in_block = wave / W;
  const int L = (wave % W) * kWave + lane;
  int64_t gtile = static_cast<int64_t>(blockIdx.x) * TPB + tile_in_block;
  const bool active = gtile < total_tiles;  // inactive waves still join the barriers (W > 1)
  if (!active) gtile = total_tiles - 1;
  if constexpr (W == 1) {
    if (!active) return;
  }
  const int t = find_tensor(meta, num_tensors, gtile);
  const int64_t* m_ = meta + t * kMeta;
  const int64_t numel = m_[F_NUMEL], rows = m_[F_ROWS], cols = m_[F_COLS], start = m_[F_START];
  const int64_t flags = m_[F_FLAGS];
  const bool close = (flags & FLAG_CLOSE) != 0;
  const bool read_prevq = (flags & FLAG_READ_PREVQ) != 0;
  const bool grouped = (flags & FLAG_GROUPED) != 0;
  const bool vec = (flags & FLAG_VEC) != 0;

  const int64_t tile = gtile - m_[F_TILE_BEGIN];
  const int64_t tile_cols = (cols + 31) / 32;
  const int64_t tile_row = m_[F_FIRST_TILE_ROW] + tile / tile_cols;
  const int64_t tile_rows_per_matrix = (rows + 31) / 32;
  const int64_t matrix = tile_row / tile_rows_per_matrix;
  const int64_t row_base = (tile_row % tile_rows_per_matrix) * 32;
  const int64_t col_base = (tile % tile_cols) * 32;

  GradT* __restrict__ grad = reinterpret_cast<GradT*>(m_[F_GRAD]);
  float* __restrict__ master = reinterpret_cast<float*>(m_[F_MASTER]);
  MomentT* __restrict__ exp_avg = reinterpret_cast<MomentT*>(m_[F_EXP_AVG]);
  MomentT* __restrict__ exp_avg_sq = reinterpret_cast<MomentT*>(m_[F_EXP_AVG_SQ]);
  c10::BFloat16* __restrict__ model_param = reinterpret_cast<c10::BFloat16*>(m_[F_MODEL]);
  uint16_t* __restrict__ previous = reinterpret_cast<uint16_t*>(m_[F_PREV]);
  uint16_t* __restrict__ previous_qdq = reinterpret_cast<uint16_t*>(m_[F_PREVQ]);
  float* __restrict__ dist = reinterpret_cast<float*>(m_[F_DIST]);
  float* __restrict__ dist_qdq = reinterpret_cast<float*>(m_[F_DISTQ]);

  // element e = q * 256 * W + L * 4: rows step by 8 * W per quad, same 4 columns.
  const int e0 = L * 4;
  const int64_t row0 = row_base + e0 / 32;
  const int64_t col = col_base + e0 % 32;
  const int64_t off0 = (matrix * rows + row0) * cols + col - start;
  uint32_t valid_mask = 0;
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int64_t o = off0 + static_cast<int64_t>(q) * 8 * W * cols;
    const bool row_ok = active && row0 + q * 8 * W < rows;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (row_ok && col + j < cols && o + j >= 0 && o + j < numel) valid_mask |= 1u << (q * 4 + j);
  }
  auto valid = [&](int i) { return ((valid_mask >> i) & 1u) != 0; };
  auto full = [&](int q) { return ((valid_mask >> (q * 4)) & 0xfu) == 0xfu; };
  auto qoff = [&](int q) { return off0 + static_cast<int64_t>(q) * 8 * W * cols; };

  const float clip_coeff = max_norm / (*grad_norm + 1.0e-6f);
  const float grad_scale = clip_coeff < 1.0f ? clip_coeff : 1.0f;

  uint32_t old_pk[Q * 2], new_pk[Q * 2];
  uint32_t amax_old = 0, amax_new = 0;
  float fin_old = 0.0f, fin_new = 0.0f;

  // ------------------------------------------------------------------ phase 1
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int64_t o = qoff(q);
    float p[4], g[4], m[4], v[4];
    const bool fv = vec && full(q);
    if (fv) {
      load4(master + o, p);
      load4(grad + o, g);
      load4(exp_avg + o, m);
      load4(exp_avg_sq + o, v);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool ok = valid(q * 4 + j);
        p[j] = ok ? master[o + j] : 0.0f;
        g[j] = ok ? static_cast<float>(grad[o + j]) : 0.0f;
        m[j] = ok ? static_cast<float>(exp_avg[o + j]) : 0.0f;
        v[j] = ok ? static_cast<float>(exp_avg_sq[o + j]) : 0.0f;
      }
    }
    uint32_t ob[4], nb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bool ok = valid(q * 4 + j);
      ob[j] = ok ? static_cast<uint32_t>(hip_bfloat16(p[j]).data) : 0u;
      g[j] *= grad_scale;
      if constexpr (!AdamW) g[j] += decay * p[j];
      m[j] = beta1 * m[j] + (1.0f - beta1) * g[j];
      v[j] = beta2 * v[j] + (1.0f - beta2) * g[j] * g[j];
      const float denom = sqrtf(v[j] * beta2_corr_inv) + epsilon;
      if constexpr (AdamW) {
        p[j] = p[j] - step_size * (m[j] / denom) - lr * decay * p[j];
      } else {
        p[j] -= step_size * (m[j] / denom);
      }
      nb[j] = ok ? static_cast<uint32_t>(hip_bfloat16(p[j]).data) : 0u;
      const float ov = u2f(ob[j] << 16), nv = u2f(nb[j] << 16);
      amax_old = max(amax_old, f2u(ov) & 0x7fffffffU);
      amax_new = max(amax_new, f2u(nv) & 0x7fffffffU);
      fin_old = fmaxf(fin_old, fabsf(ov));
      fin_new = fmaxf(fin_new, fabsf(nv));
    }
    old_pk[q * 2] = ob[0] | (ob[1] << 16);
    old_pk[q * 2 + 1] = ob[2] | (ob[3] << 16);
    new_pk[q * 2] = nb[0] | (nb[1] << 16);
    new_pk[q * 2 + 1] = nb[2] | (nb[3] << 16);
    if (fv) {
      *reinterpret_cast<float4*>(master + o) = {p[0], p[1], p[2], p[3]};
      if constexpr (std::is_same_v<MomentT, float>) {
        *reinterpret_cast<float4*>(exp_avg + o) = {m[0], m[1], m[2], m[3]};
        *reinterpret_cast<float4*>(exp_avg_sq + o) = {v[0], v[1], v[2], v[3]};
      } else {
        uint2 mm, vv;
        mm.x = static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[0])) |
               (static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[1])) << 16);
        mm.y = static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[2])) |
               (static_cast<uint32_t>(c10::detail::round_to_nearest_even(m[3])) << 16);
        vv.x = static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[0])) |
               (static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[1])) << 16);
        vv.y = static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[2])) |
               (static_cast<uint32_t>(c10::detail::round_to_nearest_even(v[3])) << 16);
        *reinterpret_cast<uint2*>(exp_avg + o) = mm;
        *reinterpret_cast<uint2*>(exp_avg_sq + o) = vv;
      }
      if (model_param != nullptr) {
        uint2 pp;
        pp.x = static_cast<uint32_t>(static_cast<c10::BFloat16>(p[0]).x) |
               (static_cast<uint32_t>(static_cast<c10::BFloat16>(p[1]).x) << 16);
        pp.y = static_cast<uint32_t>(static_cast<c10::BFloat16>(p[2]).x) |
               (static_cast<uint32_t>(static_cast<c10::BFloat16>(p[3]).x) << 16);
        *reinterpret_cast<uint2*>(model_param + o) = pp;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (!valid(q * 4 + j)) continue;
        master[o + j] = p[j];
        exp_avg[o + j] = m[j];
        exp_avg_sq[o + j] = v[j];
        if (model_param != nullptr) model_param[o + j] = static_cast<c10::BFloat16>(p[j]);
      }
    }
  }

  // ------------------------------------------------------------------ tile scales
  tile_reduce<W>(amax_old, fin_old, lds[0], wave, tile_in_block);
  tile_reduce<W>(amax_new, fin_new, lds[1], wave, tile_in_block);
  if constexpr (W > 1) {
    if (!active) return;
  }
  const float scale = scale_from(amax_new, fin_new, rows, cols, start, numel, matrix, grouped,
                                 rounding_bias);
  const float old_scale = scale_from(amax_old, fin_old, rows, cols, start, numel, matrix,
                                     grouped, rounding_bias);

  // ------------------------------------------------------------------ phase 2
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int64_t o = qoff(q);
    const bool fv = vec && full(q);
    float d[4], dq[4];
    uint32_t oq[2];
    if (fv) {
      load4(dist + o, d);
      load4(dist_qdq + o, dq);
      if (read_prevq) {
        const uint2 x = *reinterpret_cast<const uint2*>(previous_qdq + o);
        oq[0] = x.x;
        oq[1] = x.y;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool ok = valid(q * 4 + j);
        d[j] = ok ? dist[o + j] : 0.0f;
        dq[j] = ok ? dist_qdq[o + j] : 0.0f;
      }
      if (read_prevq) {
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
          const uint32_t lo = valid(q * 4 + j) ? previous_qdq[o + j] : 0u;
          const uint32_t hi = valid(q * 4 + j + 1) ? previous_qdq[o + j + 1] : 0u;
          oq[j / 2] = lo | (hi << 16);
        }
      }
    }
    if (!read_prevq) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
        oq[h] = qdq_pair(bf16_bits_to_float(old_pk[q * 2 + h], 0),
                         bf16_bits_to_float(old_pk[q * 2 + h], 1), old_scale);
    }
    uint32_t prev_bits[2], qdq_bits[2];
    bool snapped[4] = {false, false, false, false};
    float snap_val[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float v0 = bf16_bits_to_float(new_pk[q * 2 + h], 0);
      const float v1 = bf16_bits_to_float(new_pk[q * 2 + h], 1);
      const uint32_t packed_bf16 = qdq_pair(v0, v1, scale);
      qdq_bits[h] = packed_bf16;
      uint32_t next_prev = new_pk[q * 2 + h];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = h * 2 + j;
        const hip_bfloat16 current(j == 0 ? v0 : v1);
        const hip_bfloat16 qdq(bf16_bits_to_float(packed_bf16, j));
        const hip_bfloat16 old(bf16_bits_to_float(old_pk[q * 2 + h], j));
        const hip_bfloat16 old_q(bf16_bits_to_float(oq[h], j));
        const hip_bfloat16 delta = current - old;
        const hip_bfloat16 delta_q = qdq - old_q;
        d[i] += fabsf(static_cast<float>(delta));
        dq[i] += fabsf(static_cast<float>(delta_q));
        if (close) {
          const float denominator = d[i] < eps ? eps : d[i];
          if (d[i] > 0.0f && dq[i] / denominator >= ratio_threshold) {
            snapped[i] = true;
            snap_val[i] = static_cast<float>(qdq);
            const uint32_t mask = 0xffffU << (16 * j);
            next_prev = (next_prev & ~mask) | (packed_bf16 & mask);
          }
        }
      }
      prev_bits[h] = next_prev;
    }
    if (close) {
#pragma unroll
      for (int i = 0; i < 4; ++i) { d[i] = 0.0f; dq[i] = 0.0f; }
    }
    if (fv) {
      *reinterpret_cast<float4*>(dist + o) = {d[0], d[1], d[2], d[3]};
      *reinterpret_cast<float4*>(dist_qdq + o) = {dq[0], dq[1], dq[2], dq[3]};
      if (close) {
        *reinterpret_cast<uint2*>(previous + o) = {prev_bits[0], prev_bits[1]};
        *reinterpret_cast<uint2*>(previous_qdq + o) = {qdq_bits[0], qdq_bits[1]};
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (!valid(q * 4 + j)) continue;
        dist[o + j] = d[j];
        dist_qdq[o + j] = dq[j];
        if (close) {
          previous[o + j] = static_cast<uint16_t>((prev_bits[j / 2] >> (16 * (j % 2))) & 0xffffU);
          previous_qdq[o + j] = static_cast<uint16_t>((qdq_bits[j / 2] >> (16 * (j % 2))) & 0xffffU);
        }
      }
    }
    if (close) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (snapped[j]) master[o + j] = snap_val[j];
    }
  }
#else
  __builtin_trap();
#endif
}

int rounding_bias_for(int64_t mode) {
  constexpr int shift = 23 - 1;  // FP32_MANTISSA_BITS - FP4_MANTISSA_BITS
  switch (mode) {
    case 0: return 1 << (shift - 1);
    case 1: return 1 << shift;
    case 2: return 3 << (shift - 3);
    default: TORCH_CHECK(false, "scale_rounding_mode must be 0, 1, or 2");
  }
  return 0;
}

void check_meta(const torch::Tensor& meta, int64_t num_tensors, const torch::Tensor& grad_norm) {
  TORCH_CHECK(meta.is_cuda() && meta.scalar_type() == at::kLong && meta.is_contiguous(),
              "optfuse metadata must be a contiguous int64 CUDA tensor");
  TORCH_CHECK(meta.numel() == num_tensors * kMeta, "optfuse metadata size mismatch");
  TORCH_CHECK(num_tensors > 0, "optfuse needs at least one tensor");
  const auto* props = at::cuda::getDeviceProperties(meta.get_device());
  TORCH_CHECK(std::string(props->gcnArchName).find("gfx950") == 0, "optfuse requires gfx950");
  // Launches go to the current stream, so the metadata must live on the current device.
  TORCH_CHECK(meta.get_device() == at::cuda::current_device(),
              "optfuse metadata must be on the current device");
  if (grad_norm.defined()) {
    TORCH_CHECK(grad_norm.is_cuda() && grad_norm.scalar_type() == at::kFloat &&
                    grad_norm.numel() == 1,
                "optfuse grad_norm must be one FP32 GPU scalar");
    TORCH_CHECK(grad_norm.get_device() == meta.get_device(),
                "optfuse grad_norm must be on the metadata's device");
  }
}

void optfuse_adam_deosc(torch::Tensor meta, int64_t num_tensors, int64_t total_tiles, double lr,
                        double beta1, double beta2, double epsilon, int64_t step, int64_t mode,
                        int64_t bias_correction, double weight_decay, int64_t moment_dtype,
                        int64_t grad_dtype, torch::Tensor grad_norm, double max_norm,
                        int64_t scale_rounding_mode, double ratio_threshold, double eps) {
  check_meta(meta, num_tensors, grad_norm);
  TORCH_CHECK(mode == 0 || mode == 1, "Adam mode must be 0 or 1");
  TORCH_CHECK(moment_dtype == 0 || moment_dtype == 1, "optfuse moment dtype must be 0 (FP32) or 1 (BF16)");
  TORCH_CHECK(grad_dtype == 0 || grad_dtype == 1, "optfuse gradient dtype must be 0 (FP32) or 1 (BF16)");
  // Host scalars exactly as fused_adam_clip_kernel.cu computes them.
  float correction1 = 1.0f;
  float correction2 = 1.0f;
  if (bias_correction == 1) {
    correction1 = 1.0f - std::pow(static_cast<float>(beta1), static_cast<int>(step));
    correction2 = 1.0f - std::pow(static_cast<float>(beta2), static_cast<int>(step));
  }
  const float step_size = static_cast<float>(lr) / correction1;
  const float beta2_corr_inv = 1.0f / correction2;
  const int bias = rounding_bias_for(scale_rounding_mode);
  auto stream = at::cuda::getCurrentCUDAStream();
  // BF16 moments and gradients: the streaming kernel, one wave per tile. Other dtypes: the
  // kernel below, which keeps every element of a tile resident.
  if (moment_dtype == 1 && grad_dtype == 1) {
#define SLAUNCH(ADAMW, W, MINW)                                                                 \
  optfuse_stream_kernel<ADAMW, c10::BFloat16, c10::BFloat16, W, MINW>                           \
      <<<dim3(static_cast<unsigned>((total_tiles + (4 / W) - 1) / (4 / W))), kBlock, 0, stream>>>( \
          meta.data_ptr<int64_t>(), static_cast<int>(num_tensors), total_tiles,                 \
          static_cast<float>(beta1), static_cast<float>(beta2), step_size, beta2_corr_inv,      \
          static_cast<float>(epsilon), static_cast<float>(lr),                                  \
          static_cast<float>(weight_decay), grad_norm.data_ptr<float>(),                        \
          static_cast<float>(max_norm), bias, static_cast<float>(ratio_threshold),              \
          static_cast<float>(eps))
    if (mode == 1) {
      SLAUNCH(true, 1, 1);
    } else {
      SLAUNCH(false, 1, 1);
    }
#undef SLAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const dim3 grid(static_cast<unsigned>((total_tiles + 3) / 4));
#define LAUNCH(ADAMW, MOMENT_T, GRAD_T)                                                         \
  optfuse_adam_deosc_kernel<ADAMW, MOMENT_T, GRAD_T, false><<<grid, kBlock, 0, stream>>>(      \
      meta.data_ptr<int64_t>(), static_cast<int>(num_tensors), total_tiles,                     \
      static_cast<float>(beta1), static_cast<float>(beta2), step_size, beta2_corr_inv,          \
      static_cast<float>(epsilon), static_cast<float>(lr), static_cast<float>(weight_decay),    \
      grad_norm.data_ptr<float>(), static_cast<float>(max_norm), bias,                          \
      static_cast<float>(ratio_threshold), static_cast<float>(eps))
  if (mode == 1 && moment_dtype == 0 && grad_dtype == 0) {
    LAUNCH(true, float, float);
  } else if (mode == 1 && moment_dtype == 0) {
    LAUNCH(true, float, c10::BFloat16);
  } else if (mode == 1 && grad_dtype == 0) {
    LAUNCH(true, c10::BFloat16, float);
  } else if (mode == 1) {
    LAUNCH(true, c10::BFloat16, c10::BFloat16);
  } else if (moment_dtype == 0 && grad_dtype == 0) {
    LAUNCH(false, float, float);
  } else if (moment_dtype == 0) {
    LAUNCH(false, float, c10::BFloat16);
  } else if (grad_dtype == 0) {
    LAUNCH(false, c10::BFloat16, float);
  } else {
    LAUNCH(false, c10::BFloat16, c10::BFloat16);
  }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// previous = bf16(master), previous_qdq = QDQ(bf16(master)) for every listed shard.
void optfuse_materialize(torch::Tensor meta, int64_t num_tensors, int64_t total_tiles,
                         int64_t scale_rounding_mode) {
  check_meta(meta, num_tensors, torch::Tensor());
  const int bias = rounding_bias_for(scale_rounding_mode);
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>((total_tiles + 3) / 4));
  optfuse_adam_deosc_kernel<true, c10::BFloat16, c10::BFloat16, true>
      <<<grid, kBlock, 0, stream>>>(meta.data_ptr<int64_t>(), static_cast<int>(num_tensors),
                                    total_tiles, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, nullptr, 0.f,
                                    bias, 0.f, 0.f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("adam_deosc", &optfuse_adam_deosc,
             "Fused Adam(W)+clip+BF16 writeback+MXFP4 weight de-oscillation (gfx950)");
  module.def("materialize", &optfuse_materialize,
             "Rebuild deosc previous / previous_qdq snapshots from the FP32 master");
}
