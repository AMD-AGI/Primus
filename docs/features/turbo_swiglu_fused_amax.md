# SwiGLU with abs-max partials (`turbo_swiglu_fused_amax`)

With FP8 tensorwise current scaling, the unfused Turbo grouped-GEMM experts (`use_turbo_grouped_gemm`,
`use_turbo_fused_act_with_probs`) run, per MoE layer call:

- forward: fc1 -> Turbo's Triton `swiglu_with_mask_fwd_kernel` (BF16 `[M, F]`) -> inside fc2's FP8
  grouped GEMM, an amax pass over that BF16 output (`tensorwise_amax_partial_kernel`) and the cast;
- backward: fc2 dgrad -> `swiglu_with_mask_bwd_kernel` (BF16 `[M, 2F]`) -> inside fc1's backward, an
  amax pass over that gradient and the cast.

Each amax pass re-reads the whole tensor the SwiGLU kernel just wrote. `turbo_swiglu_fused_amax: true`
removes both passes (`primus/backends/megatron/core/fusions/swiglu_fused_amax.py`):

1. A Primus copy of Turbo's Triton SwiGLU-with-mask forward and backward kernels also folds the abs
   of every value it stores (after the BF16 rounding) into a per-program max, and stores it as that
   program's float32 partial. The persistent grid has 6 programs per CU (at most 2048, the
   quantize's bound on partials), so no atomics are needed. An `atomic_max` into `pid % S` slots
   behind Turbo's 32 programs per CU was measured first and cost more than the amax pass it saves.
2. Primus calls Turbo's `quantize_fp8_tensorwise_pad_impl(x, dtype, k_align=128,
   amax_partials=buf)`, which reduces the partials to the scale instead of reading `x` again, and
   casts.
3. fc2's forward gets the SwiGLU output as a grouped tensorwise `QuantizedTensor` (e4m3), and fc1's
   backward gets its output gradient as a tensorwise `QuantizedTensor` (the recipe's gradient dtype,
   e5m2 under `fp8: hybrid`); neither quantizes again.

Numerics: the partials cover exactly the values that are stored, so the scale and the FP8 bytes are
bitwise equal to today's. Rows the row mask skips are neither written nor counted (today they are
`torch.empty` rows that the amax pass reads; with exact token counts there are none).

Requires `use_turbo_grouped_gemm`, `use_turbo_fused_act_with_probs`, `fp8_recipe: tensorwise`, no
bias in fc1, no `moe_act` recompute or offload (both need the BF16 output). On other recipes or a
layer outside Turbo FP8 the option does nothing. Default off.
