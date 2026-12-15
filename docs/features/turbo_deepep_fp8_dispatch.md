# FP8 token dispatch through DeepEP (`turbo_deepep_fp8_dispatch`)

With FP8 tensorwise current scaling, Turbo DeepEP and the Turbo grouped-GEMM experts, every MoE layer
call today dispatches the router-ordered tokens in BF16, permutes them (top-k times as many rows), and
then the experts quantize the permuted rows (an amax pass and a cast over them).

`turbo_deepep_fp8_dispatch: true` moves the quantize before the dispatch
(`PrimusTurboDeepEPTokenDispatcher` in `primus/backends/megatron/core/extensions/primus_turbo.py`):

1. The abs-max of the source tokens is all-reduced (MAX) over the EP group, so every rank casts with
   the same scale.
2. The source tokens are cast once to FP8 (hidden zero-padded to a multiple of 128, the K layout
   Turbo's grouped-GEMM operands use) and DeepEP dispatches the FP8 bytes, about half of the BF16 bytes.
3. The received rows are permuted as FP8 bytes, and the experts get a grouped tensorwise
   `QuantizedTensor`, which Turbo's `grouped_gemm_fp8` and `grouped_mlp_fp8` take as their input
   without quantizing it again.

Backward is unchanged: the input gradient is unpermuted and combined in BF16.

Numerics: the expert input uses the EP group's amax instead of the amax of this rank's permuted rows.
With the same scale the fc1 output is bitwise equal; with the group's scale (never smaller) it differs
only by that scale, within the FP8 tensorwise recipe's error.

Set in the experiment YAML (declared in `primus/configs/modules/megatron/primus_turbo.yaml`):

```yaml
use_turbo_deepep: true
use_turbo_grouped_gemm: true
turbo_grouped_gemm_without_padding: true   # or turbo_fused_grouped_gemm: true
turbo_deepep_fp8_dispatch: true
```

- Only tensorwise current scaling: `rocm_arg_validation.validate_turbo_deepep_fp8_dispatch` refuses the
  option without `fp8` or with an `fp8_recipe` other than `tensorwise`. A layer that runs outside Turbo
  FP8 keeps the BF16 dispatch.
- It cannot be combined with `turbo_fp8_permute` (that option quantizes after the dispatch) or with TE's
  `Fp8Padding` (it needs FP8-aware experts); the same validator refuses these configs. Default off.
- A rank that receives no tokens contributes 0 to the amax and still joins the all-reduce.
- The dispatch calls Primus-Turbo's internal dispatch, permute and quantize kernels
  (`quantize_fp8_tensorwise_pad_impl(..., amax_partials=)`, `moe_dispatch_impl`, `moe_permute_impl`, ...).
  The dispatcher checks they are there when it is built and otherwise stops with the names that are
  missing; the Primus-Turbo commit Primus's CI pins has them.
- MaxText has an option of the same name with the same meaning (tokens travel as FP8, gradients stay
  BF16) but 1x128 block scales; this one uses one tensorwise scale per EP group.
