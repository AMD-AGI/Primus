/*****************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 ****************************************************************************/

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kBlockSize = 512;
constexpr int kPacks = 2;

// Every operand is read and written once per step: the accesses are non-temporal, which keeps them from evicting
// each other in the caches (faster than plain accesses on gfx1250).
typedef float NtF4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4 load_f4(const float* p) {
  const NtF4 v = __builtin_nontemporal_load(reinterpret_cast<const NtF4*>(p));
  return make_float4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ void store_f4(float* p, float x, float y, float z, float w) {
  const NtF4 v = {x, y, z, w};
  __builtin_nontemporal_store(v, reinterpret_cast<NtF4*>(p));
}

typedef unsigned int NtU2 __attribute__((ext_vector_type(2)));

template <typename T>
__device__ __forceinline__ uint2 load_u2(const T* p) {
  const NtU2 v = __builtin_nontemporal_load(reinterpret_cast<const NtU2*>(p));
  return {v.x, v.y};
}

template <typename T>
__device__ __forceinline__ void store_u2(T* p, const uint2& u) {
  const NtU2 v = {u.x, u.y};
  __builtin_nontemporal_store(v, reinterpret_cast<NtU2*>(p));
}

__device__ __forceinline__ void unpack_bf16x4(const uint2& packed, float* values) {
  const uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    values[j * 2] = c10::detail::f32_from_bits(static_cast<uint16_t>(words[j] & UINT32_C(0xffff)));
    values[j * 2 + 1] = c10::detail::f32_from_bits(static_cast<uint16_t>(words[j] >> 16));
  }
}

__device__ __forceinline__ uint2 pack_bf16x4(const float* values) {
  uint32_t words[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    words[j] = static_cast<uint32_t>(c10::detail::round_to_nearest_even(values[j * 2])) |
        (static_cast<uint32_t>(c10::detail::round_to_nearest_even(values[j * 2 + 1])) << 16);
  }
  return {words[0], words[1]};
}

// FP32 master weights stored as their BF16 parameter plus the low 16 bits (TE's multi_tensor_adam_param_remainder
// encoding): the BF16 parameter is the master rounded to nearest with ties away from zero, so a remainder with its top
// bit set marks a parameter rounded up in magnitude.
__device__ __forceinline__ float join_param_remainder(uint16_t param, uint16_t remainder) {
  uint32_t high = param;
  if (remainder & UINT16_C(0x8000)) --high;
  return __uint_as_float((high << 16) | remainder);
}

__device__ __forceinline__ void split_param_remainder(float master, uint16_t& param, uint16_t& remainder) {
  const uint32_t bits = __float_as_uint(master);
  remainder = static_cast<uint16_t>(bits);
  param = static_cast<uint16_t>((bits >> 16) + ((remainder & UINT16_C(0x8000)) ? 1 : 0));
}

__device__ __forceinline__ void join_param_remainder_x4(const uint2& param, const uint2& remainder, float* values) {
  const uint32_t params[2] = {param.x, param.y};
  const uint32_t remainders[2] = {remainder.x, remainder.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    values[j * 2] = join_param_remainder(static_cast<uint16_t>(params[j]), static_cast<uint16_t>(remainders[j]));
    values[j * 2 + 1] = join_param_remainder(static_cast<uint16_t>(params[j] >> 16),
                                             static_cast<uint16_t>(remainders[j] >> 16));
  }
}

__device__ __forceinline__ void split_param_remainder_x4(const float* values, uint2& param, uint2& remainder) {
  uint32_t params[2];
  uint32_t remainders[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint16_t p0, r0, p1, r1;
    split_param_remainder(values[j * 2], p0, r0);
    split_param_remainder(values[j * 2 + 1], p1, r1);
    params[j] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    remainders[j] = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
  }
  param = {params[0], params[1]};
  remainder = {remainders[0], remainders[1]};
}

// ParamRemainder: the operands are (grad, BF16 param, exp_avg, exp_avg_sq, int16 remainder) and the FP32 master is
// rebuilt from the param and remainder; otherwise (grad, FP32 master, exp_avg, exp_avg_sq, optional BF16 copy).
template <bool AdamW, typename MomentT, typename GradT, bool ParamRemainder>
__global__ __launch_bounds__(kBlockSize) void fused_adam_clip_kernel(
    int chunk_size,
    const int64_t* __restrict__ addresses,
    const int64_t* __restrict__ sizes,
    const int* __restrict__ block_to_tensor,
    const int* __restrict__ chunk_offsets,
    int total_chunks,
    float beta1,
    float beta2,
    float step_size,
    float beta2_corr_inv,
    float epsilon,
    float lr,
    float decay,
    const float* __restrict__ grad_norm,
    float max_norm,
    float grad_prescale) {
  const int global_chunk = blockIdx.x;
  if (global_chunk >= total_chunks) return;

  const int tensor_idx = block_to_tensor[global_chunk];
  const int chunk_idx = global_chunk - chunk_offsets[tensor_idx];
  GradT* __restrict__ grad =
      reinterpret_cast<GradT*>(addresses[tensor_idx * 5 + 0]);
  float* __restrict__ param =
      reinterpret_cast<float*>(addresses[tensor_idx * 5 + 1]);
  uint16_t* __restrict__ param_bf16 =
      reinterpret_cast<uint16_t*>(addresses[tensor_idx * 5 + 1]);
  MomentT* __restrict__ exp_avg =
      reinterpret_cast<MomentT*>(addresses[tensor_idx * 5 + 2]);
  MomentT* __restrict__ exp_avg_sq =
      reinterpret_cast<MomentT*>(addresses[tensor_idx * 5 + 3]);
  c10::BFloat16* __restrict__ model_param =
      reinterpret_cast<c10::BFloat16*>(addresses[tensor_idx * 5 + 4]);
  uint16_t* __restrict__ remainder =
      reinterpret_cast<uint16_t*>(addresses[tensor_idx * 5 + 4]);

  const int64_t elem_offset = static_cast<int64_t>(chunk_idx) * chunk_size;
  grad += elem_offset;
  param += elem_offset;
  param_bf16 += elem_offset;
  exp_avg += elem_offset;
  exp_avg_sq += elem_offset;
  if (model_param != nullptr) model_param += elem_offset;
  remainder += elem_offset;
  const int n_this = static_cast<int>(
      min(sizes[tensor_idx] - elem_offset, static_cast<int64_t>(chunk_size)));
  // Optimizer shards can be views at any element offset of a flat buffer; the 16-byte vector path needs every
  // operand 16-byte aligned (as TE's kernels check), the bf16 parameter copy included, else this chunk takes the
  // per-element path.
  const bool aligned = ((reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(param) |
                         reinterpret_cast<uintptr_t>(exp_avg) | reinterpret_cast<uintptr_t>(exp_avg_sq) |
                         reinterpret_cast<uintptr_t>(model_param)) &
                        15) == 0;
  __shared__ float grad_scale_shared;
  if (threadIdx.x == 0) {
    const float clip_coeff = max_norm / (*grad_norm + 1.0e-6f);
    // Match Python's min(1.0, coeff), including its NaN behavior.
    grad_scale_shared = grad_prescale * (clip_coeff < 1.0f ? clip_coeff : 1.0f);
  }
  __syncthreads();
  const float grad_scale = grad_scale_shared;

  // Lane-contiguous layout: a thread's kPacks packs of 4 elements are blockDim.x * 4 elements apart, so each
  // load / store instruction of a wave covers one contiguous range.
  for (int base = threadIdx.x * 4; base < n_this; base += blockDim.x * 4 * kPacks) {
    // One flat update loop over all packs (pack s in elements 4s..4s+3): with it the compiler makes the
    // fused-multiply-add choices that keep the result bit-identical to TE's multi_tensor_adam.
    float g[kPacks * 4] = {};
    float p[kPacks * 4] = {};
    float m[kPacks * 4] = {};
    float v[kPacks * 4] = {};
    bool vectorized[kPacks];
#pragma unroll
    for (int s = 0; s < kPacks; ++s) {
      const int i = base + s * blockDim.x * 4;
      vectorized[s] = aligned && i + 4 <= n_this;
      if (vectorized[s]) {
        if constexpr (ParamRemainder) {
          join_param_remainder_x4(load_u2(param_bf16 + i), load_u2(remainder + i), p + s * 4);
        } else {
          const float4 p0 = load_f4(param + i);
          p[s * 4 + 0] = p0.x; p[s * 4 + 1] = p0.y; p[s * 4 + 2] = p0.z; p[s * 4 + 3] = p0.w;
        }
        if constexpr (std::is_same_v<GradT, float>) {
          const float4 g0 = load_f4(grad + i);
          g[s * 4 + 0] = g0.x; g[s * 4 + 1] = g0.y; g[s * 4 + 2] = g0.z; g[s * 4 + 3] = g0.w;
        } else {
          unpack_bf16x4(load_u2(grad + i), g + s * 4);
        }
        if constexpr (std::is_same_v<MomentT, float>) {
          const float4 m0 = load_f4(exp_avg + i);
          const float4 v0 = load_f4(exp_avg_sq + i);
          m[s * 4 + 0] = m0.x; m[s * 4 + 1] = m0.y; m[s * 4 + 2] = m0.z; m[s * 4 + 3] = m0.w;
          v[s * 4 + 0] = v0.x; v[s * 4 + 1] = v0.y; v[s * 4 + 2] = v0.z; v[s * 4 + 3] = v0.w;
        } else {
          unpack_bf16x4(load_u2(exp_avg + i), m + s * 4);
          unpack_bf16x4(load_u2(exp_avg_sq + i), v + s * 4);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (i + j < n_this) {
            g[s * 4 + j] = grad[i + j];
            if constexpr (ParamRemainder) {
              p[s * 4 + j] = join_param_remainder(param_bf16[i + j], remainder[i + j]);
            } else {
              p[s * 4 + j] = param[i + j];
            }
            m[s * 4 + j] = exp_avg[i + j];
            v[s * 4 + j] = exp_avg_sq[i + j];
          }
        }
      }
    }

#pragma unroll
    for (int j = 0; j < kPacks * 4; ++j) {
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

#pragma unroll
    for (int s = 0; s < kPacks; ++s) {
      const int i = base + s * blockDim.x * 4;
      if (vectorized[s]) {
        if constexpr (ParamRemainder) {
          uint2 param_out, remainder_out;
          split_param_remainder_x4(p + s * 4, param_out, remainder_out);
          store_u2(param_bf16 + i, param_out);
          store_u2(remainder + i, remainder_out);
        } else {
          store_f4(param + i, p[s * 4 + 0], p[s * 4 + 1], p[s * 4 + 2], p[s * 4 + 3]);
        }
        if constexpr (std::is_same_v<MomentT, float>) {
          store_f4(exp_avg + i, m[s * 4 + 0], m[s * 4 + 1], m[s * 4 + 2], m[s * 4 + 3]);
          store_f4(exp_avg_sq + i, v[s * 4 + 0], v[s * 4 + 1], v[s * 4 + 2], v[s * 4 + 3]);
        } else {
          store_u2(exp_avg + i, pack_bf16x4(m + s * 4));
          store_u2(exp_avg_sq + i, pack_bf16x4(v + s * 4));
        }
        if (!ParamRemainder && model_param != nullptr) store_u2(model_param + i, pack_bf16x4(p + s * 4));
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (i + j < n_this) {
            if constexpr (ParamRemainder) {
              split_param_remainder(p[s * 4 + j], param_bf16[i + j], remainder[i + j]);
            } else {
              param[i + j] = p[s * 4 + j];
              if (model_param != nullptr) model_param[i + j] = static_cast<c10::BFloat16>(p[s * 4 + j]);
            }
            exp_avg[i + j] = m[s * 4 + j];
            exp_avg_sq[i + j] = v[s * 4 + j];
          }
        }
      }
    }
  }
}

void fused_adam_clip(
    torch::Tensor addresses,
    torch::Tensor sizes,
    torch::Tensor block_to_tensor,
    torch::Tensor chunk_offsets,
    int total_chunks,
    int chunk_size,
    double lr,
    double beta1,
    double beta2,
    double epsilon,
    int step,
    int mode,
    int bias_correction,
    double weight_decay,
    int moment_dtype,
    int grad_dtype,
    int param_remainder,
    torch::Tensor grad_norm,
    double max_norm,
    double grad_prescale) {
  TORCH_CHECK(addresses.is_cuda() && sizes.is_cuda() &&
              block_to_tensor.is_cuda() && chunk_offsets.is_cuda(),
              "fused_adam_clip metadata must be on GPU");
  TORCH_CHECK(addresses.scalar_type() == at::kLong && sizes.scalar_type() == at::kLong,
              "fused_adam_clip addresses and sizes must be int64");
  TORCH_CHECK(block_to_tensor.scalar_type() == at::kInt &&
              chunk_offsets.scalar_type() == at::kInt,
              "fused_adam_clip maps must be int32");
  TORCH_CHECK(grad_norm.is_cuda() && grad_norm.scalar_type() == at::kFloat &&
              grad_norm.numel() == 1,
              "fused_adam_clip grad_norm must be one FP32 GPU scalar");
  TORCH_CHECK(grad_norm.get_device() == addresses.get_device(),
              "fused_adam_clip grad_norm and optimizer tensors must share a device");
  TORCH_CHECK(mode == 0 || mode == 1, "fused_adam_clip Adam mode must be 0 or 1");
  TORCH_CHECK(moment_dtype == 0 || moment_dtype == 1,
              "fused_adam_clip moment dtype must be 0 (FP32) or 1 (BF16)");
  TORCH_CHECK(grad_dtype == 0 || grad_dtype == 1,
              "fused_adam_clip gradient dtype must be 0 (FP32) or 1 (BF16)");
  TORCH_CHECK(param_remainder == 0 || param_remainder == 1,
              "fused_adam_clip param_remainder must be 0 (FP32 master) or 1 (BF16 param + int16 remainder)");

  float correction1 = 1.0f;
  float correction2 = 1.0f;
  if (bias_correction == 1) {
    correction1 = 1.0f - std::pow(static_cast<float>(beta1), step);
    correction2 = 1.0f - std::pow(static_cast<float>(beta2), step);
  }
  const float step_size = static_cast<float>(lr) / correction1;
  const float beta2_corr_inv = 1.0f / correction2;
  auto stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH(ADAMW, MOMENT_T, GRAD_T, REMAINDER) \
  fused_adam_clip_kernel<ADAMW, MOMENT_T, GRAD_T, REMAINDER> \
      <<<total_chunks, kBlockSize, 0, stream>>>( \
      chunk_size, addresses.data_ptr<int64_t>(), sizes.data_ptr<int64_t>(), \
      block_to_tensor.data_ptr<int>(), chunk_offsets.data_ptr<int>(), total_chunks, \
      static_cast<float>(beta1), static_cast<float>(beta2), step_size, \
      beta2_corr_inv, static_cast<float>(epsilon), static_cast<float>(lr), \
      static_cast<float>(weight_decay), grad_norm.data_ptr<float>(), \
      static_cast<float>(max_norm), static_cast<float>(grad_prescale))
#define LAUNCH_DTYPES(REMAINDER) \
  if (mode == 1 && moment_dtype == 0 && grad_dtype == 0) { \
    LAUNCH(true, float, float, REMAINDER); \
  } else if (mode == 1 && moment_dtype == 0) { \
    LAUNCH(true, float, c10::BFloat16, REMAINDER); \
  } else if (mode == 1 && grad_dtype == 0) { \
    LAUNCH(true, c10::BFloat16, float, REMAINDER); \
  } else if (mode == 1) { \
    LAUNCH(true, c10::BFloat16, c10::BFloat16, REMAINDER); \
  } else if (moment_dtype == 0 && grad_dtype == 0) { \
    LAUNCH(false, float, float, REMAINDER); \
  } else if (moment_dtype == 0) { \
    LAUNCH(false, float, c10::BFloat16, REMAINDER); \
  } else if (grad_dtype == 0) { \
    LAUNCH(false, c10::BFloat16, float, REMAINDER); \
  } else { \
    LAUNCH(false, c10::BFloat16, c10::BFloat16, REMAINDER); \
  }
  if (param_remainder == 1) {
    LAUNCH_DTYPES(true)
  } else {
    LAUNCH_DTYPES(false)
  }
#undef LAUNCH_DTYPES
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("fused_adam_clip", &fused_adam_clip,
             "Fused Adam/AdamW with FP32 or BF16 moments and in-register clipping");
}
