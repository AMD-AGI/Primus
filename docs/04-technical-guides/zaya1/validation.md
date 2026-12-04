# ZAYA1-8B validation

The checked-in BF16 recipes are `zaya1_8B-BF16-pretrain.yaml` under `examples/megatron/configs/MI300X`, `MI325X`, and `MI355X`. They train on mock data (`mock_data: true`), so they need no dataset mount. They differ in batch size (see [Throughput](#throughput)), and the MI355X recipe also turns on five ZAYA1 compute paths (`zaya_attn_flash`, `zaya_fuse_norm`, `zaya_fuse_cca`, `zaya_conv_gemm` and `zaya_fuse_moe`), the split experts' sort-based dispatch (`zaya_sort_dispatch`, bit for bit with main's boolean masks) and the deferred router-bias all-reduce (`zaya_router_defer_ar`; these fields are off by default in `zaya1_base.yaml`), runs the experts as Primus Turbo grouped GEMMs (`enable_primus_turbo` and `use_turbo_grouped_gemm`) with the router's gate inside Turbo's `swiglu_with_probs` (`use_turbo_fused_act_with_probs`), and turns on `ddp_average_in_collective` and Transformer Engine's fused cross-entropy, which matches Megatron's precision only from Transformer Engine 2.20 (`rocm/primus:v26.10`; see [Throughput](#throughput)). The run below used micro-batch 1 and global batch 8 with `train_iters: 30000` on GSM8K instead of mock data.

The FP8 recipes are `zaya1_8B-FP8-pretrain.yaml` in the same three directories, also on mock data. They set `fp8: hybrid` with `fp8_recipe: tensorwise`, and the MI355X one also turns on the same five compute paths and the sort-based dispatch. Like every recipe but the MI355X BF16 one, it computes the loss with Megatron's cross-entropy. CCA Q/K/V/O projections and expert SwiGLU GEMMs are Transformer Engine FP8 linears. Primus Turbo's tensorwise FP8 grouped GEMMs can run the experts instead (`enable_primus_turbo` and `use_turbo_grouped_gemm`, with `turbo_grouped_gemm_backend: fp8:triton`, since Turbo's default FlyDSL backend can stall in its weight-gradient kernel); they quantize all 16 experts with one scale, and the MI355X recipe leaves them off. The router, depthwise convolutions, RMSNorm, attention, embeddings, and the tied logits projection stay in BF16. The training and parity numbers in this note are from the BF16 run.

Tensorwise (current) scaling takes each FP8 scale from the tensor being cast, so FP8 is accurate from the first step of a cold start. Delayed scaling starts with an empty amax history. On the released checkpoint, a cold delayed-scaling forward scored SGLang's greedy GSM8K rollouts at Pearson r 0.72 (BF16 gives 0.98) and stayed there until training-style backward passes filled the amax history. Keep `fp8_recipe: delayed` only for runs that warm the history before the steps that matter.

## Hardware and software

| Item | Value |
|---|---|
| GPU | 8x AMD Instinct MI300X (gfx942) |
| Model | ZAYA1-8B: 80 stages (40 CCA + 40 MoE), hidden 2048, vocab 262272 |
| dtype | BF16 (`bf16: true`) |
| Parallelism | Data parallel 8. Tensor, pipeline, context, and expert parallel size 1. Sequence parallel off. |
| Batch | micro-batch 1, global batch 8, sequence length 128 |
| Optimizer | AdamW, lr `1e-5` cosine to 0, weight decay 0.1 |
| Data | GSM8K indexed with the Gemma tokenizer shipped in `Zyphra/ZAYA1-8B` |
| PyTorch | 2.12.0+rocm10.0.0 |
| HIP | 7.15.26333 |
| Megatron-LM | `d3528a213` |
| Primus commit of the run | `5c7dc4113` |

The only MI355X (gfx950) runs in this note are the 30-step recipes in [Throughput](#throughput) and the 300-iteration loss check after them.

## Training

`pretrain()` finished 30,000 steps. Skipped iterations 0, NaN iterations 0. Final grad norm 2.710. Final validation lm loss 3.017.

| Iteration | lm loss |
|---|---|
| 1 | 12.820 |
| 10 | 11.229 |
| 30 | 7.597 |
| 30000 | 0.190 |

Excerpt from the rank-7 training log:

```text
iteration        1/   30000 | ... | lm loss: 1.282030E+01 | loss scale: 1.0 | grad norm: 12.429 | number of skipped iterations:   0 | number of nan iterations:   0
iteration       10/   30000 | ... | lm loss: 1.122902E+01 | loss scale: 1.0 | grad norm: 18.906 | number of skipped iterations:   0 | number of nan iterations:   0
iteration       30/   30000 | ... | lm loss: 7.597235E+00 | loss scale: 1.0 | grad norm: 6.582 | number of skipped iterations:   0 | number of nan iterations:   0
iteration    30000/   30000 | ... | lm loss: 1.897044E-01 | loss scale: 1.0 | grad norm: 2.710 | number of skipped iterations:   0 | number of nan iterations:   0
```

## Forward parity against the released checkpoint

A separate prefill comparison scored Primus ZAYA1 log probabilities against an SGLang prefill of `Zyphra/ZAYA1-8B` on 4 GSM8K prompts (4096 completion tokens):

| Metric | Value |
|---|---|
| Pearson r | 0.9965 |
| KL divergence | 0.00102 |
| MAE of logprob | 0.0230 |
| RMSE of logprob | 0.0732 |
| Mean rollout probability difference | -0.000144 |

That comparison checks the loaded checkpoint forward (CCA, router, residual scaling, RMSNorm). It is not a second training run. The unit tests in `tests/unit_tests/megatron/transformer/zaya1/` lock the same formulas on a tiny config: residual affine `(x + bias) * scale`, raw key temperature, vector EDA, mixture-of-depths skip, RMSNorm, builder wiring, one forward/backward, and a cold tensorwise FP8 forward checked against the same weights in high precision.

## Throughput

Each recipe was run as checked in at the time on one 8-GPU node with `rocm/primus:v26.8` (PyTorch 2.14.0, Transformer Engine 2.17.1): 30 steps of mock data, sequence length 128, data parallel 8, one micro-batch per GPU per step, the MI355X FP8 recipe with `--numa`, as its launch comment says. The MI355X rows predate later changes to those recipes. The FP8 row ran the ZAYA1 chunked cross-entropy, which that recipe now leaves off, and predates its `create_attention_mask_in_dataloader: false`, which made its steps slightly faster with identical losses. The BF16 row ran Transformer Engine's fused cross-entropy on Transformer Engine 2.17.1, where the recipe's comment now says to leave it off (see below). On MI300X and MI325X, each micro-batch size is the largest multiple of 8 that completes the recipe, including the end-of-training evaluation. The MI355X sizes were found that way before the ZAYA1 kernel changes and the MI355X recipes' current settings, which lowered their peak memory; larger sizes haven't been tried since. These rows cover the single-node recipes; the 4-node and 8-node recipes on MI325X and MI355X (`zaya1_8B-{BF16,FP8}-{4,8}nodes-pretrain.yaml`) are weak-scaling variants of them, with the measured throughput in each recipe's header.

| GPU | Precision | Micro / global batch | Peak memory per GPU | Next size up |
|---|---|---|---|---|
| MI300X | BF16 | 128 / 1024 | 181 of 192 GB | 136 stalls in evaluation |
| MI300X | FP8 | 120 / 960 | 187 of 192 GB | 128 runs out of memory |
| MI325X | BF16 | 216 / 1728 | 249 of 256 GB | 224 runs out of memory |
| MI325X | FP8 | 184 / 1472 | 245 of 256 GB | 192 runs out of memory |
| MI355X | BF16 | 248 / 1984 | 208 of 288 GB | not tried |
| MI355X | FP8 | 208 / 1664 | 192 of 288 GB | not tried |

The two MI325X rows are the `rocm/primus:v26.8` measurements. The MI325X recipes were re-sized later, to 352 / 2816 (BF16) and 264 / 2112 (FP8), on an internal CI image, and both sizes also fit on `rocm/primus:v26.9`; the comments in the recipes give the peaks and the image versions.

The model below describes the v26.8 measurements. It over-predicts for the re-sized MI325X recipes: it gives about 356 GB for BF16 at 352 and about 298 GB for FP8 at 264, against 244 GiB and 245 GiB reserved measured.

Memory per GPU is a fixed 74 GB (BF16) or 87 GB (FP8, 91 GB on MI355X) for weights, gradients, sharded optimizer state, and runtime buffers, plus about 0.8 GB per sample, mostly fp32 logits over the 262k vocabulary. The MI355X recipes peak lower at the same sizes. In their rows neither kept fp32 logits: the FP8 run computed them 4,096 tokens at a time with the ZAYA1 chunked cross-entropy, and the BF16 recipe keeps them in bf16 for Transformer Engine's fused cross-entropy. The FP8 recipe now leaves the chunked cross-entropy off, so it keeps fp32 logits and peaks higher than its row. FP8 holds extra FP8 weight copies, so it fits fewer samples. It is also slower than BF16 in these recipes: with hidden size 2048 and top-1 routing over 16 experts, the expert GEMMs are small, and the FP8 casts cost more than the faster GEMMs save.

The MI355X BF16 row comes from a run with Transformer Engine's fused cross-entropy on Transformer Engine 2.17.1, which rounds the logits gradient to bf16 twice where Megatron's cross-entropy rounds an fp32 gradient once. From Transformer Engine 2.20 (`rocm/primus:v26.10`) it rounds once, as Megatron's does. No training run in this note covers that setting: the GSM8K run above predates it, and the parity check is forward-only. Its only loss check in this note is a 300-iteration mock-data run of the MI355X BF16 recipe as it was then, on Transformer Engine 2.17.1, against `main`'s recipe from before these changes: the largest per-iteration loss difference was 6.04e-4, against 2.31e-4 between two runs of `main`'s, and all three runs ended at 0.0891.

The FP8 recipes set `NVTE_USE_CAST_TRANSPOSE_TRITON: "0"` in their `env:` block. The runner turns on Transformer Engine's Triton cast-transpose by default, and that kernel autotunes for each new tensor shape. Expert token counts change every step, so with the Triton kernel the MI325X FP8 run at micro-batch 64 spent its first step mostly autotuning, and steps 11 to 15 still took up to several times as long as with the HIP cast kernel.
