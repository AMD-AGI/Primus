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

Backward of the dispatch is unchanged: the input gradient is unpermuted and combined in BF16.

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

- Only tensorwise current scaling. Under any other recipe, or in a layer outside Turbo FP8, the
  dispatcher keeps the BF16 dispatch.
- It cannot be combined with `turbo_fp8_permute` (that option quantizes after the dispatch) or with TE's
  `Fp8Padding` (it needs FP8-aware experts). `rocm_arg_validation.validate_turbo_deepep_fp8_dispatch`
  refuses these configs. Default off.

## FP8 output-gradient dispatch (`turbo_deepep_fp8_dispatch_bwd`)

The backward of the combine is a DeepEP dispatch of the output gradient, and the backward of the
unpermute is a permute. Without this option both move BF16 rows, and fc2's FP8 grouped GEMM then runs
an amax and a cast over the (top-k times larger) permuted gradient. With
`turbo_deepep_fp8_dispatch_bwd: true` (needs `turbo_deepep_fp8_dispatch: true`) the mirror of the
forward path runs:

1. The abs-max of the source gradient rows is all-reduced (MAX) over the EP group.
2. The rows are cast once to FP8 with that scale, in the recipe's gradient dtype (e5m2 under
   `fp8: hybrid`), hidden zero-padded to a multiple of 128.
3. DeepEP dispatches the FP8 bytes with the forward's cached handle (`_FP8GradDeepEPCombine`).
4. The received rows are permuted as FP8 bytes (`_FP8GradUnpermute`).
5. fc2 (`PrimusTurboGroupedLinear`, through `grouped_gemm_fp8_tensorwise_fp8_grad`) uses the FP8
   gradient as-is for its dgrad and variable-K wgrad. Turbo's fused grouped MLP takes it as well.

Numerics: with the same scale, fc2's dgrad and wgrad are bitwise equal to today's (the cast is
elementwise). The scale is the EP group's gradient amax instead of this rank's permuted rows', so it is
never smaller and the gradient differs by that scale only, within the FP8 tensorwise recipe's error.

## Early EP amax (`turbo_deepep_fp8_early_amax`)

`turbo_deepep_fp8_early_amax: true` (needs `turbo_deepep_fp8_dispatch: true`) starts the forward's EP
amax all-reduce asynchronously from `MoELayer.route` on the MoE layer's input (the pre-MLP norm's
output), before the router; `token_dispatch` waits for it just before the FP8 cast. The value is the
same. If the tensor that reaches the dispatch is not that input, the dispatcher runs its own
all-reduce as before.
