# Muse Spark on MI455X (gfx1250): 4-GPU EP 4 proxies and 1-GPU MXFP8 proxy

Pretraining proxy of Muse-Spark-Open-816B-A42B on one MI455X node (4 GPUs, mock data): the first 4 layers
(sliding, full / NoPE, sliding, sliding) with all 256 experts, top-8, EP 4 (64 experts per GPU), DP 4, sequence
4096, GBS 48. `run_muse_spark_4gpu_ep4_mi455x.sh` runs
`examples/megatron/configs/MI455X/muse_spark_816B_A42B-BF16-pretrain-4gpu-ep4-proxy.yaml` (or its MXFP8 sibling)
with one of three routed-expert paths.

## Run

From the host, the script starts `DOCKER_IMAGE` and re-runs itself inside it:

```bash
MOE=alltoall MBS=1 bash examples/megatron/models/muse-spark/run_muse_spark_4gpu_ep4_mi455x.sh
MOE=deepep   MBS=2 bash examples/megatron/models/muse-spark/run_muse_spark_4gpu_ep4_mi455x.sh
MOE=megamoe  MBS=1 bash examples/megatron/models/muse-spark/run_muse_spark_4gpu_ep4_mi455x.sh
DTYPE=MXFP8 MOE=megamoe bash examples/megatron/models/muse-spark/run_muse_spark_4gpu_ep4_mi455x.sh
```

Inside an already running container, add `PRIMUS_LAUNCHER=direct`. The log is written to
`output/<PRIMUS_TEAM>/<PRIMUS_USER>/<PRIMUS_EXP_NAME>/log_node0.txt`.

| variable | default | meaning |
|---|---|---|
| `MOE` | `deepep` | `alltoall` (Megatron alltoall dispatcher), `deepep` (Primus-Turbo DeepEP) or `megamoe` (Primus-Turbo Mega MoE, post-norm stage2) |
| `DTYPE` | `BF16` | `BF16` or `MXFP8` (the `-MXFP8-pretrain-4gpu-ep4-proxy.yaml` config; Mega MoE's experts stay bf16) |
| `MBS`, `GBS` | `1`, `48` | micro / global batch size; GBS 48 is the MAIDAS projection's Config 1 (4-layer proxy, 4 GPUs, EP 4, ZeRO-1): 12 micro-batches per GPU at MBS 1, 6 at MBS 2 |
| `TRAIN_ITERS` | `40` | the yaml's cosine LR decay runs over `train_iters`: compare losses only between runs of the same length |
| `DOCKER_IMAGE` | `amdprimus/amdprimus:tas-20261109-triton-83c9228329` | image used by the container launcher |
| `PRIMUS_LAUNCHER` | `container` | `container` (from the host) or `direct` (inside the container) |
| `EXTRA_ARGS` | | extra Megatron overrides |

The three paths share everything else in the yaml: Turbo FlyDSL grouped GEMM experts with the wgrads added into
the fp32 `main_grad`, the expert gradient scaling inside the fused Adam (`PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE`),
`ddp_average_in_collective`, compiled norms and Turbo FlyDSL sliding-window attention. As on the 1-GPU proxies, the
expert wgrads of six micro-batches run as one GEMM whose first write in a step stores the fp32 `main_grad`
(`PRIMUS_TURBO_GRAD_OWNERSHIP`, `PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`, `PRIMUS_TURBO_WGRAD_ACCUM_MERGE: 6`; Mega
MoE's at most four, `muse_spark_mega_moe_wgrad_accum_merge: 4`, as its fused launches leave less device memory for
the held operands), and the other parameters' gradients go into `main_grad` six micro-batches at a time
(`grad_accum_group: 6`, `grad_accum_first_write`).

At EP 4 = DP 4 the experts' data-parallel group is a single rank, so their gradient reduce-scatter and parameter
all-gather are identities and are skipped (`ddp_skip_single_rank_grad_reduce`). RCCL communicators are created at
their first collective (`nccl_lazy_init`): the single-rank groups never create one, which frees the device memory
the micro-batch merges and the MXFP8 recipe need.

On gfx1250 the backward of the centered RMSNorm, the gated residual and the experts' SwiGLU run as Primus-Turbo FlyDSL
kernels (`primus_turbo.flydsl.normalization.muse_norm_bwd_kernel`, `primus_turbo.flydsl.activation.muse_swiglu_bwd_kernel`)
when the installed Primus-Turbo has them, else the compiled backward runs. The compiled norms use Inductor's
coordinate-descent tuning.

With `deepep`, DeepEP's receive buffers are sized for every token of the 4 ranks (`turbo_deepep_worst_case_recv`,
see `docs/03-configuration-reference/megatron-parameters.md`), so a dispatch does not wait on the host for its
received token count. With a Primus-Turbo that has AMD-AGI/Primus-Turbo#898, the worst-case dispatch also hands its
per-expert counts to the permute without a stream sync, and AMD-AGI/Primus-Turbo#897 sends the dispatch's
per-expert counts thread-parallel. All three are bit-identical.

### Primus-Turbo

The proxies need a Primus-Turbo with:

- `fused_mega_moe_stage2(post_norm_weight=...)` for `MOE=megamoe` (AMD-AGI/Primus-Turbo#819);
- the merged Mega MoE expert wgrads for `PRIMUS_TURBO_WGRAD_ACCUM_MERGE` with `MOE=megamoe` (AMD-AGI/Primus-Turbo#895);
- the FlyDSL norm and SwiGLU backward kernels (AMD-AGI/Primus-Turbo#896); optional, without them the compiled
  backward runs, slower;
- for `MOE=deepep`, the thread-parallel `notify_dispatch` (AMD-AGI/Primus-Turbo#897) and the worst-case dispatch's
  per-expert counts handed to the permute (AMD-AGI/Primus-Turbo#898); optional, without them the dispatch and the
  permute are slower.

To build one before the run, set `REBUILD_PRIMUS_TURBO=1 GPU_ARCHS=gfx1250 PRIMUS_TURBO_REF=<commit>` (see
`runner/helpers/hooks/00_rebuild_primus_turbo.sh`).

With `megamoe`, the dispatch and the combine move their rows to the peer GPUs with TDM
(`PRIMUS_TURBO_MEGA_DISPATCH_TDM`, `PRIMUS_TURBO_MEGA_COMBINE_TDM`), and the post-norm stage2 runs its GEMMs and
communication one after another (`muse_spark_mega_moe_post_norm_overlap: false`; `PRIMUS_MUSE_MEGA_POST_NORM_OVERLAP=true`
for the fused launches that hide the communication), which was faster with balanced routing.

`DTYPE=MXFP8` adds the 1-GPU MXFP8 proxy's recipe and Primus-Turbo GEMM fusions (below) except the permute /
quantize fusions, which serve the EP 1 all-to-all dispatcher only.

## 1-GPU MXFP8 proxy

`examples/megatron/configs/MI455X/muse_spark_816B_A42B-MXFP8-pretrain-1gpu-proxy.yaml` is the MXFP8 sibling of the
1-GPU BF16 proxy (the first 4 layers, 64 experts, EP 1, sequence 4096). Inside the container:

```bash
GPUS_PER_NODE=1 MBS=1 GBS=2 bash ./runner/primus-cli direct -- train pretrain \
  --config examples/megatron/configs/MI455X/muse_spark_816B_A42B-MXFP8-pretrain-1gpu-proxy.yaml
```

TransformerEngine's MXFP8 recipe does not run on gfx1250, so Primus-Turbo does all the quantization:

- the dense linears, including the MoE latent projections, on Primus-Turbo's MXFP8 GEMM (`use_turbo_gemm`); Megatron
  builds the latent projections as `TELinear`, and Muse Spark builds them on Primus-Turbo's linear instead when
  `use_turbo_gemm` is on;
- the experts on Primus-Turbo's fused grouped MXFP8 MLP (`turbo_fused_grouped_gemm`): the SwiGLU and its backward come
  out of one pass with both quantized copies;
- the permute fused into the experts' quantizer, forward and backward (`moe_permute_quant_fusion`,
  `moe_backward_permute_quant_fusion`; see `docs/04-technical-guides/moe-gather-quantization.md`);
- the expert and dense MXFP8 wgrads added straight into the fp32 `main_grad`
  (`turbo_grouped_gemm_wgrad_accum_fusion`, `turbo_gemm_wgrad_accum_fusion`); `gradient_accumulation_fusion` stays
  off for the BF16 LM head.

It needs a Primus-Turbo with the gfx1250 MXFP8 GEMMs and the fused grouped MXFP8 MLP that takes the permute handoff
(`grouped_mlp_fp8.CONSUMES_PERMUTE_SEAM_MXFP8`).

The 1-GPU proxies (BF16, MXFP8, FP8) run without host waits at the layer and step boundaries
(`moe_skip_idle_dtoh_sync`, `light_log_sync`, `light_log_sync_events`; see the BF16 config's header): each step's log
line is written one step later, with the same values.

## Notes (2026-11-26, at GBS 8: two micro-batches per GPU)

- `deepep` (64 CUs) was the fastest of the three paths at MBS 1 and MBS 2, and is the yaml's default.
- Every run trained normally: lm loss 12.26 at iteration 1 and 6.61 (MBS 1) / 6.55 (MBS 2) at iteration 40, the
  same to within 0.0005 at every iteration across the three paths.
- `megamoe`: two iterations per run take a few seconds longer: the FlyDSL grouped GEMMs on the Mega MoE pool
  compile one kernel per new pool size, until the on-disk FlyDSL cache covers the range of pool sizes routing
  produces. It needs a Primus-Turbo whose `fused_mega_moe_stage2` takes `post_norm_weight` (Muse Spark applies the
  routing weight after a per-expert RMSNorm, which Mega MoE's standard stage2 cannot express;
  AMD-AGI/Primus-Turbo#819) and Primus's `muse_spark_mega_moe`.
- `overlap_moe_expert_parallel_comm` (1F1B all-to-all overlap, with DeepEP) is off in the yaml: with two
  micro-batches per GPU only the middle of the three phases overlaps, and it was not faster.
- Image `amdprimus/amdprimus:tas-20261109-triton-83c9228329` (Triton 3.9.0+git83c92283), with
  `TRITON_HIP_USE_EXPERT_SCHEDULING` unset and `PRIMUS_SKIP_PIP=1`.
