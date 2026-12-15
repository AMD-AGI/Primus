# Turbo gfx942 GQA attention backward without layout copies

On gfx942 (MI300X, MI325X), Primus-Turbo runs the BF16-atomic attention backward of GQA models with
head dim 64 (GPT-OSS) through `_gfx942_gqa_hd64_bf16_atomic_backward`, which calls aiter's
`fmha_v3_bwd`. That function makes q, k, v, out and dout contiguous and copies dq, dk and dv back on
every call. Under Primus's SBHD layout these are strided views, so each call spends eight copies on the
compute stream, four of them the size of q.

Set in the experiment YAML (declared in `primus/configs/modules/megatron/primus_turbo.yaml`):

```yaml
enable_primus_turbo: true
use_turbo_attention: true
turbo_attn_bwd_no_contiguous: true
```

The `before_train` patch `megatron.turbo.attn_bwd_no_contiguous`
(`primus/backends/megatron/patches/turbo/attn_bwd_no_contiguous_patches.py`) replaces that Turbo
function. The replacement calls the same `fmha_v3_bwd` with q, out, dout and dq in their own strides
and dk, dv in theirs; only k and v (an eighth of q's size with 8 KV groups) are still made contiguous.

- Same kernels and arithmetic: dk and dv are bitwise equal to Turbo's; dq differs only in the order of
  its BF16 atomic adds, which already varies from run to run.
- A call whose q, out, dout and dq strides differ, or whose dk and dv strides differ, runs Turbo's
  function unchanged.
- Turbo chooses this backward only on gfx942, so the option does nothing on other GPUs. Default off.
