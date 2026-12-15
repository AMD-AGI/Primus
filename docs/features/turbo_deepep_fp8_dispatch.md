# FP8 token dispatch through DeepEP (`turbo_deepep_fp8_dispatch`)

With FP8 tensorwise current scaling, Turbo DeepEP and the Turbo grouped-GEMM experts, every MoE layer
call today dispatches the router-ordered tokens in BF16, permutes them (top-k times as many rows), and
then the experts quantize the permuted rows (an amax pass and a cast over them).

`turbo_deepep_fp8_dispatch: true` moves the quantize before the dispatch
(`PrimusTurboDeepEPTokenDispatcher` in `primus/backends/megatron/core/extensions/primus_turbo.py`):

1. The abs-max of the source tokens is all-reduced (MAX) over the dispatcher's group (TP × EP, the
   EP group when TP is 1), so every rank casts with the same scale. This is one small blocking
   all-reduce per MoE layer call; the measured gain is net of it.
2. The source tokens are cast once to FP8 (hidden zero-padded to a multiple of 128, the K layout
   Turbo's grouped-GEMM operands use) and DeepEP dispatches the FP8 bytes, about half of the BF16 bytes.
3. The received rows are permuted as FP8 bytes, and the experts get a grouped tensorwise
   `QuantizedTensor`, which Turbo's `grouped_gemm_fp8` and `grouped_mlp_fp8` take as their input
   without quantizing it again.

Backward of the dispatch is unchanged: the input gradient is unpermuted and combined in BF16. (The
backward of the combine, below, is a separate option.)

Numerics: the expert input uses the group's amax instead of the amax of this rank's permuted rows. With
the same scale the fc1 output is bitwise equal. The group's amax is never smaller than this rank's, so
a rank whose tokens are smaller than the group's largest uses a coarser FP8 step than before. The
loss check of the GPT-OSS-20B campaign (two seeds, iterations 3-20) stayed within the reference's
seed spread.

Set in the experiment YAML (declared in `primus/configs/modules/megatron/primus_turbo.yaml`):

```yaml
fp8: hybrid
fp8_recipe: tensorwise
enable_primus_turbo: true
use_turbo_deepep: true
use_turbo_grouped_gemm: true
turbo_grouped_gemm_without_padding: true   # or turbo_fused_grouped_gemm: true
turbo_deepep_fp8_dispatch: true
```

- Only tensorwise current scaling: `rocm_arg_validation.validate_turbo_deepep_fp8_dispatch` refuses the
  option without `fp8` or with an `fp8_recipe` other than `tensorwise`. A layer that runs outside Turbo
  FP8 keeps the BF16 dispatch.
- The same validator refuses: `turbo_fp8_permute` (that option quantizes after the dispatch); TE's
  `Fp8Padding` (it needs FP8-aware experts); `moe_router_padding_for_quantization`, which the
  sync-free MoE stages turn on with FP8 (the padded permute has no GPU test yet);
  `moe_apply_probs_on_input` and offload of `expert_fc1` (both treat the experts' input as a BF16
  tensor); and selective recompute of `moe_act` (not tested with it, as for `turbo_fp8_permute`).
  Default off.
- A rank with no tokens contributes 0 to the amax instead of failing before the all-reduce, which
  would leave the other ranks waiting in it.
- The dispatch calls Primus-Turbo's internal dispatch, permute and quantize kernels
  (`quantize_fp8_tensorwise_pad_impl(..., amax_partials=)`, `moe_dispatch_impl`, `moe_permute_impl`, ...).
  The dispatcher checks they are there, with the keywords it passes, when it is built and otherwise
  stops with the names that are missing. They are in Primus-Turbo from `b7898205` (the commit Primus's
  CI pins); the Primus-Turbo 0.2.0 release does not have them.
- MaxText has an option of the same name with the same meaning (tokens travel as FP8, gradients stay
  BF16) but 1x128 block scales; this one uses one tensorwise scale per EP group.

## FP8 output-gradient dispatch (`turbo_deepep_fp8_dispatch_bwd`)

The backward of the combine is a DeepEP dispatch of the output gradient, and the backward of the
unpermute is a permute. Without this option both move BF16 rows, and fc2's FP8 grouped GEMM then runs
an amax and a cast over the (top-k times larger) permuted gradient. With
`turbo_deepep_fp8_dispatch_bwd: true` (needs `turbo_deepep_fp8_dispatch: true`) the mirror of the
forward path runs:

1. The abs-max of the source gradient rows is all-reduced (MAX) over the dispatcher's group (TP × EP).
2. The rows are cast once to FP8 with that scale, in the recipe's gradient dtype (e5m2 under
   `fp8: hybrid`, e4m3 under `fp8: e4m3`, where small gradients underflow sooner under a group-wide
   scale), hidden zero-padded to a multiple of 128.
3. DeepEP dispatches the FP8 bytes with the forward's cached handle (`_FP8GradDeepEPCombine`).
4. The received rows are permuted as FP8 bytes (`_FP8GradUnpermute`).
5. fc2 (`PrimusTurboRowParallelGroupedLinear`, through `grouped_gemm_fp8_tensorwise_fp8_grad`) uses
   the FP8 gradient as-is for its dgrad and variable-K wgrad. Turbo's fused grouped MLP takes it as
   well. fc1 keeps Turbo's `grouped_gemm_fp8`.

The combine takes the FP8 path only when its own `token_dispatch` dispatched FP8 (recorded per
call), so a layer whose dispatch stayed BF16 never gets an FP8 gradient. The dispatcher also checks,
when it is built, that the Primus-Turbo internals this path calls are there (`FP8GroupedGemmTensorFunc`,
`_grouped_gemm_fp8_variable_k_impl_wrapper`, `grouped_gemm_fp8_impl` and their keywords), and the
backward checks the `ctx` fields it reads from Turbo's forward.

Numerics: with the same scale, fc2's dgrad and wgrad are bitwise equal to today's (the cast is
elementwise). The scale is the EP group's gradient amax instead of this rank's permuted rows', so it is
never smaller and the gradient differs by that scale only, within the FP8 tensorwise recipe's error.

## Early EP amax (`turbo_deepep_fp8_early_amax`)

`turbo_deepep_fp8_early_amax: true` (needs `turbo_deepep_fp8_dispatch: true`) starts the forward's EP
amax all-reduce asynchronously from `MoELayer.route` on the MoE layer's input (the pre-MLP norm's
output), before the router; `token_dispatch` waits for it just before the FP8 cast. The value is the
same. The pending all-reduce keeps a reference to that input and is used only when the tokens the
dispatch casts are that input, unchanged (same storage, dtype and element count, no in-place write
since; a reshape is fine). Otherwise the dispatch stops with an error that says to turn the option
off: falling back to a second, blocking all-reduce on one rank while the others reuse theirs would
leave the group with different collectives and hang. Megatron's MoE layer passes the router's input
to the dispatch unchanged. The hand-off is skipped in evaluation and with `moe_latent_size` (the
dispatched tokens are then the latent projection of the input).
