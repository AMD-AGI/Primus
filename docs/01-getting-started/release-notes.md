# Release notes

AMD publishes two families of Primus training Docker image:

| Image | Backends | Documented in |
| ----- | -------- | ------------- |
| `rocm/primus:<version>` | Megatron-LM, TorchTitan, Megatron Bridge | [Megatron-LM](../02-user-guide/megatron-lm-training.md), [TorchTitan](../02-user-guide/torchtitan-training.md) |
| `rocm/jax-training:maxtext-<version>` | MaxText (JAX) | [JAX MaxText](../02-user-guide/jax-maxtext-training.md) |

The two families share a version number but are **not** built in lockstep — the same `vNN.N` tag can be weeks apart between families, and the MaxText family also ships patch releases (`v26.3.1`, `v26.3.2`) with no `rocm/primus` counterpart. Always read the section for the exact tag you are running.

**This page is the single source of truth for image contents.** Other pages link here instead of repeating version tables, so there is exactly one place to update per release. If you add a page that names an image tag, link to the relevant section below rather than restating the stack.

Every version below was read out of the published image itself. From v26.4 on, the values were additionally cross-checked against the release Dockerfiles in [`.github/workflows/docker-release/`](https://github.com/AMD-AGI/Primus/tree/main/.github/workflows/docker-release); earlier releases predate those files and are image-derived only. See [Verifying the stack in an image](#verifying-the-stack-in-an-image) to reproduce any table.

---

## Highlights for v26.11

**Both images move from ROCm nightlies to the ROCm 10.3.0 release candidate** (`10.3.0rc0`) and share its hipBLASLt and RCCL. `rocm/primus` takes PyTorch 2.15.0, which the release candidate requires, where v26.10 had a 2.16 pre-release, with a Transformer Engine 2.21 development build still built from source. On the Primus side it fixes the expert weights of the fused MoE router for routers that take the softmax over the selected experts, adds MegaUlysses context parallelism, and adds AutoModel recipes for FLUX.1-schnell and Wan 2.1 / 2.2 text-to-video. Hybrid linear-attention and SSM models train slower than on v26.10 with this PyTorch, and the MLPerf Llama 2 70B LoRA and Llama 3.1 8B recipes train 1.6–3.4× slower unless `PRIMUS_TURBO_FLYDSL_ROPE=0` is set: known issues (see [`rocm/primus:v26.11`](#rocmprimusv2611)). `rocm/jax-training:maxtext` moves to JAX 0.12.1, whose ROCm plugin pair is now built from source in the image, with a Transformer Engine 2.21 development build tagged for a newer 10.3 nightly. Its MaxText is now the `rocm-main` commit Primus pins, with the ROCm `release/v26.10` changes applied by Primus as patches, and its Primus-Turbo adds DeepEP for JAX, which this release uses for **DeepEP expert parallelism in MaxText MoE models**. The two images were built from different commits on `release/v26.11`, `a613be30` and `b19432de`—see [Primus source for v26.11](#primus-source-for-v2611).

### Both families

- **A config's `env:` block now includes the `env:` of the presets it `extends`.** Variables set in an extended preset's `env:` block now reach the run along with the config's own; check the environment of runs whose presets set variables ([#1604](https://github.com/AMD-AGI/Primus/pull/1604)).

### `rocm/primus` — Megatron-LM and TorchTitan

#### Changes you might need to act on

- **The logged loss and time of iteration 2 change.** With `log_interval: 1`, Primus's default, Megatron's line for iteration 2 averaged iterations 1 and 2, and after a resume from iteration N the line for N+2 averaged N+1 and N+2. Each line now shows its own iteration. Training is unchanged, but logs compared across releases or across a resume differ at that line ([#1629](https://github.com/AMD-AGI/Primus/pull/1629)).
- **Energon runs change defaults.** `virtual_epoch_length` now falls back to `0` instead of `1e9`, so no `EpochizeDataset` is added; a dataloader state saved with one in the chain cannot be restored without it. The new key `energon_seed_offset` (default `0`) varies the training data order between runs. Energon loaders can now run with `dataloader_mp_context: forkserver` or `spawn`, which runs that register GPU memory for GPU-Direct RDMA need ([#1598](https://github.com/AMD-AGI/Primus/pull/1598)).
- **MXFP4 local-spec linears no longer require `PRIMUS_TURBO_GEMM_BACKEND=FP4:AITER`.** A run without it used to stop at model construction; it now trains on the configured FP4 backend without preshuffled operands and logs that once. Runs with the setting behave as before ([#1595](https://github.com/AMD-AGI/Primus/pull/1595)).
- **The native Llama checkpoint converter records the Hugging Face `rope_scaling`** (`use_rope_scaling`, `rope_scaling_factor`) and refuses a `rope_scaling` it cannot represent. Checkpoints converted with earlier releases do not record it ([#1541](https://github.com/AMD-AGI/Primus/pull/1541)).
- **The AutoModel FLUX.1-schnell and Wan example configs are renamed** to `<model>-<PRECISION>-pretrain.yaml` (for example `flux_1_schnell_sq256_synthetic-BF16-pretrain.yaml`); `examples/automodel/README.md` lists the old and new names. Update scripts that name the old files ([#1646](https://github.com/AMD-AGI/Primus/pull/1646)).
- **Some recipes train differently, so their results are not comparable with v26.10 runs of the same file:** the MI355X Mixtral 8x7B FP8 recipe trains with micro-batch 4 and global batch 256 instead of 2 and 32 ([#1496](https://github.com/AMD-AGI/Primus/pull/1496)); the MI325X ZAYA1-8B recipes use micro-batch 352 (BF16) and 264 (FP8) ([#1528](https://github.com/AMD-AGI/Primus/pull/1528)); and the MI325X TorchTitan GPT-OSS recipes force balanced routing, which TorchTitan GPT-OSS now honors (`debug.moe_force_load_balance`) ([#1446](https://github.com/AMD-AGI/Primus/pull/1446)).
- **The MI300X Qwen3-30B-A3B and Qwen3.5-35B-A3B recipes turn on the fused expert activation**, which the recipes run with forced balanced routing. For real routing, where the fused kernel can recompile on almost every call, the recipes' comments say to set `use_turbo_fused_act_with_probs: false` ([#1455](https://github.com/AMD-AGI/Primus/pull/1455)).
- **Qwen3.5's MoE experts follow `use_turbo_grouped_gemm`.** The experts of models with an experimental attention variant (gated delta net) silently stayed on Transformer Engine's grouped MLP; they now run Primus-Turbo's grouped GEMM. In the Qwen3.5 FP8 recipes, which keep the delayed FP8 recipe, the expert GEMMs therefore move from Transformer Engine FP8 to Primus-Turbo BF16; FP8 stays on the Transformer Engine linear layers ([#1465](https://github.com/AMD-AGI/Primus/pull/1465)).
- **The vision and WorldMirror backends default to aiter attention** instead of SDPA; set `VISION_ATTN_BACKEND` or `WORLD_MIRROR_ATTN_BACKEND` to `sdpa` to switch back ([#1577](https://github.com/AMD-AGI/Primus/pull/1577)).

#### New features

- **AutoModel diffusion recipes for MI355X:** FLUX.1-schnell at 256×256 in BF16 and FP8, on an encoded cache or on synthetic data ([#1581](https://github.com/AMD-AGI/Primus/pull/1581)), and Wan 2.1 T2V 14B and Wan 2.2 T2V A14B at 480p in BF16 and FP8 on synthetic data, with new Wan 2.1 1.3B and 14B presets ([#1583](https://github.com/AMD-AGI/Primus/pull/1583), [#1584](https://github.com/AMD-AGI/Primus/pull/1584)). They come with opt-in settings: Primus-Turbo fused ops for FLUX.1 ([#1529](https://github.com/AMD-AGI/Primus/pull/1529)) and Wan ([#1585](https://github.com/AMD-AGI/Primus/pull/1585)) blocks, which decline with a warning when the installed Primus-Turbo lacks an op, a compile-traceable tensorwise FP8 linear with delayed scaling (`primus_turbo.fp8_linear_impl: traceable`, [#1584](https://github.com/AMD-AGI/Primus/pull/1584)), a fused gradient-clip multiply ([#1467](https://github.com/AMD-AGI/Primus/pull/1467)), and fresh outputs from FLUX single-stream blocks ([#1468](https://github.com/AMD-AGI/Primus/pull/1468)). Pretraining from random weights now downloads only a Hub model's config files instead of the whole repository ([#1639](https://github.com/AMD-AGI/Primus/pull/1639)), and AutoModel diffusion runs log the model FLOPs per sample at the start of training ([#1632](https://github.com/AMD-AGI/Primus/pull/1632)).
- **MegaUlysses** (`use_turbo_mega_ulysses: true`): Ulysses context parallelism on Primus-Turbo's fused collective GEMMs, in place of Megatron's all-to-all CP in the attention block, for GQA / MHA and MLA attention with TP 1 and a CP group inside one node; settings it does not support keep the stock CP path with a warning. MI355X examples run Qwen3-30B-A3B at CP4 and 4-layer DeepSeek-V3 and Kimi-K2 proxies at CP8 ([#1514](https://github.com/AMD-AGI/Primus/pull/1514)).
- **Pipeline prefetches for the non-interleaved schedule,** off by default: `early_expert_param_gather` starts the last stage's expert-parameter all-gather before its first activation arrives, and `pipeline_forward_prefix_layers` lets the first stage run the first layers of a later micro-batch before its first pipeline exchange. The new MI355X GPT-OSS 120B FP8 64-GPU benchmark config turns both on ([#1517](https://github.com/AMD-AGI/Primus/pull/1517)).
- **CUDA graphs on current Megatron:** `trainer_base.yaml` defaults `cuda_graph_scope` to `null`, so `cuda_graph_modules` (for example `[attn]`) can be set without an assertion at startup (Megatron treats `null` as whole-layer capture, like `full`), and `cuda_graph_impl: local` no longer fails on the first step of hybrid and Mamba models ([#1625](https://github.com/AMD-AGI/Primus/pull/1625)). A new [CUDA graph guide](../04-technical-guides/cuda-graphs.md) covers the options and what can be captured ([#1617](https://github.com/AMD-AGI/Primus/pull/1617)).
- **Opt-in Megatron settings:** `light_log_sync` and `light_log_sync_events` take the per-step logging's host synchronizations off the GPU queue, with the logged values unchanged bit for bit ([#1597](https://github.com/AMD-AGI/Primus/pull/1597)); `torch_compile.coordinate_descent_tuning` and `torch_compile.combo_kernels` set the two Inductor options from the config instead of the environment ([#1596](https://github.com/AMD-AGI/Primus/pull/1596)).
- **Muse Spark Open 816B-A42B text decoder** (`model_type: muse_spark`), with BF16 pretraining recipes for MI300X and MI355X, an MI355X SFT recipe, and a Hugging Face checkpoint converter for the text decoder ([#1412](https://github.com/AMD-AGI/Primus/pull/1412)).
- **HyLo distillation of hybrid models:** an offline dense-to-hybrid upcycler with HyLo's from-teacher initialization ([#1205](https://github.com/AMD-AGI/Primus/pull/1205)), native stage-1 Enhanced-ILD for all-MLA and all-Mamba-2 students ([#1541](https://github.com/AMD-AGI/Primus/pull/1541)), replay of a HyLo run's recorded batches ([#1542](https://github.com/AMD-AGI/Primus/pull/1542)), and stage-2 pure-KL SFT of the 4MLA12GDN student ([#1543](https://github.com/AMD-AGI/Primus/pull/1543)), with MI300X recipes. See [HyLo native training](../04-technical-guides/hybrid-models/hylo-native-training.md).
- **FLUX.3 Image Klein base** text-to-image pretraining on synthetic data on the AutoModel backend, with an 8-GPU MI355X example ([#1574](https://github.com/AMD-AGI/Primus/pull/1574)), and a **native vision trainer** with VGGT and WorldMirror post-training recipes for MI355X ([#1577](https://github.com/AMD-AGI/Primus/pull/1577)).
- **Multi-node recipes:** ZAYA1-8B on 4 and 8 nodes of MI325X and MI355X, BF16 and FP8 ([#1557](https://github.com/AMD-AGI/Primus/pull/1557)), and the DLRMv4 MLPerf benchmark on 8 MI355X nodes, with an opt-in Slurm / Apptainer launcher ([#1626](https://github.com/AMD-AGI/Primus/pull/1626)).
- **`tools/perf`:** `BACKEND=mlperf` runs the MLPerf Training benchmarks to their quality target and records the time to train, which `report.xlsx` now shows ([#1589](https://github.com/AMD-AGI/Primus/pull/1589), [#1627](https://github.com/AMD-AGI/Primus/pull/1627)); MLPerf FLUX.1 joins it, and Mochi-1, which is no longer on Hugging Face, leaves the catalog ([#1662](https://github.com/AMD-AGI/Primus/pull/1662)). `BACKEND=automodel` runs the FLUX.1-schnell and Wan benchmarks and removes the models it downloaded at the end of the batch ([#1640](https://github.com/AMD-AGI/Primus/pull/1640)).
- **Projection:** benchmark mode is more accurate for Megatron-LM and TorchTitan and now projects tied-embedding, hybrid Mamba / GDN / KDA, and ZAYA1 configs ([#1446](https://github.com/AMD-AGI/Primus/pull/1446)); simulate mode gains a ceiling bound and an op bring-up agent for ops it cannot price yet ([#1524](https://github.com/AMD-AGI/Primus/pull/1524)); benchmark mode calibrates the compute clock and memory bandwidth first ([#1503](https://github.com/AMD-AGI/Primus/pull/1503)).

#### Performance

- **Retuned MoE recipes:** MI355X Mixtral 8x7B FP8, with Primus-Turbo DeepEP, the fused grouped MLP, and FlyDSL FP8 GEMMs ([#1496](https://github.com/AMD-AGI/Primus/pull/1496)); MI325X Mixtral 8x7B BF16, with DeepEP dispatch overlapped with the other micro-batch's compute ([#1622](https://github.com/AMD-AGI/Primus/pull/1622)); and MI300X Qwen3-30B-A3B and Qwen3.5-35B-A3B, with Transformer Engine cross-entropy fusion, more DeepEP CUs, and the fused expert activation ([#1455](https://github.com/AMD-AGI/Primus/pull/1455)).
- **DLRMv4 pre-loads hipBLASLt's code objects on this image's stack:** a BLAS replay table for ROCm `10.3.0rc0` and PyTorch 2.15 keeps hipBLASLt from loading them inside the timed steps ([#1664](https://github.com/AMD-AGI/Primus/pull/1664)).

#### Bug fixes

- **The fused MoE router gives the expert weights Megatron gives.** With `turbo_sync_free_moe_stage` 1 or higher, or `moe_use_fused_router_with_aux_score: true`, the fused router took the softmax over all experts even with `moe_router_pre_softmax: false`, so each token's expert weights summed to well under 1 and training converged more slowly, silently. They are now renormalized over the selected experts, which matches Megatron in forward and backward. This concerns the softmax routers with `moe_router_pre_softmax: false` (the Mixtral, Qwen3, Qwen3.5, GPT-OSS, and LFM2 example configs) whenever they run these settings; their losses differ from v26.10 runs ([#1495](https://github.com/AMD-AGI/Primus/pull/1495)).
- **Megatron Bridge runs start again.** nvidia-resiliency-ext 0.7.1, which the Bridge install hooks install, removed the `nvidia_resiliency_ext.inprocess` package that Megatron Bridge imports, so every Bridge pretraining and SFT run failed at import. Primus now provides that import when the package lacks it, and turning on Bridge's in-process restart raises an error that explains the removal ([#1564](https://github.com/AMD-AGI/Primus/pull/1564), [#1606](https://github.com/AMD-AGI/Primus/pull/1606)).
- **Deferred output-layer weight gradients are reduced.** With `defer_embedding_wgrad_compute`, `overlap_grad_reduce`, and pipeline parallelism, the output layer's weight gradient was computed after its bucket had been reduced, so `output_layer.weight` got a wrong gradient every step. No shipped config sets this combination ([#1362](https://github.com/AMD-AGI/Primus/pull/1362)).
- **DeepSeek-V4 on MI355X:** the sparse-MLA attention forward added the attention sink in every KV split instead of once, and rows with few KV entries are now valid inputs. With `PRIMUS_DETERMINISTIC=1`, MI355X and MI350X also turn off Transformer Engine's CK v3 attention forward, which is not run-to-run stable there for MLA head dimensions ([#1473](https://github.com/AMD-AGI/Primus/pull/1473)).
- **Flux on the Megatron backend:** the local-spec recipes no longer fail at the first step with a q / k / v dtype mismatch, model construction no longer raises for the default `auto` attention backend on the Primus images, and the first `torch_dist` checkpoint save no longer fails ([#1593](https://github.com/AMD-AGI/Primus/pull/1593)).
- **Copy-engine (RCCL-SDMA) all-gathers:** TorchTitan FSDP2 now attaches the copy-engine all-gather that `FSDP_ALL_GATHER_BACKEND=rccl_sdma` selects, Flux FSDP2 defaults to `FSDP_ALL_GATHER_IMPL=symm`, which also works across nodes, and multi-node runs warn when `NCCL_CROSS_NIC=0` keeps the copy-engine all-gather off. See [RCCL-SDMA for TorchTitan](../04-technical-guides/rccl-sdma-torchtitan.md) ([#1511](https://github.com/AMD-AGI/Primus/pull/1511)).
- Smaller fixes: DLRMv4 accepts torchrec 1.10 ([#1609](https://github.com/AMD-AGI/Primus/pull/1609)) and no longer needs `torch.jit.script` ([#1592](https://github.com/AMD-AGI/Primus/pull/1592)).

### `rocm/jax-training:maxtext` — MaxText

- **MaxText is the commit Primus pins, with the ROCm changes applied as Primus patches.** The image's `/workspace/maxtext` and Primus's `third_party/maxtext` are both at the ROCm/maxtext `rocm-main` commit `57de8f3d`. The ROCm commits of `release/v26.10` (`2fb48f50`, v26.10's MaxText), including the Primus-Turbo grouped GEMM path for MoE and its config keys, are applied by Primus when a run starts and skip themselves on a MaxText that already has them. Run MaxText in this image through Primus: MaxText started on its own does not get them ([#1523](https://github.com/AMD-AGI/Primus/pull/1523)). See the [backend patch notes](../06-developer-guide/backend-patch-notes.md#jax-maxtext-patch-notes).
- **Some MI355X recipes train with larger per-device batches.** Llama 3 70B and Llama 3.3 70B BF16 go from 10 to 12, Qwen3 14B BF16 from 4 to 6, and Qwen3 14B FP8 from 4 to 5, so their results are not comparable with v26.10 runs of the same files ([#1656](https://github.com/AMD-AGI/Primus/pull/1656)).
- **`scan_layers: false` trains the same model as scanned layers.** MaxText initialized unscanned decoder layers from a different random stream than the scanned stack, so unrolling the layers changed the starting weights; Primus now gives layer *i* the weights of slice *i* of the scanned stack. Runs with `scan_layers: false` therefore start from different weights than in v26.10. The MI355X Mixtral 8x7B BF16 recipe now unrolls its 32 layers ([#1620](https://github.com/AMD-AGI/Primus/pull/1620)).
- **DeepEP expert parallelism for MaxText MoE models.** With `use_turbo_deepep_dispatch: true`, MoE layers send tokens with Primus-Turbo's DeepEP dispatch and combine instead of XLA's `ragged_all_to_all`, with one process per GPU, which `primus-cli` starts under torchrun. It comes with 16 single-node MI355X recipes: `*-deepep-pretrain.yaml` for DeepSeek-V2-16B, Qwen3-30B-A3B, Gemma4-26B, Mixtral-8x7B, and Mixtral-8x22B in BF16 and FP8, and `*-deepep-balanced-pretrain.yaml` benchmark variants that force balanced routing and so change the model's routing. Two MI325X recipes run Qwen3-235B-A22B (new `qwen3_235B_A22B` preset) on 2 and 4 nodes, with EP8 in each node and FSDP across nodes; they set `NCCL_PROTO: "Simple"`. DeepEP across nodes is experimental. See the [DeepEP guide](../04-technical-guides/jax-maxtext-deepep.md) ([#1604](https://github.com/AMD-AGI/Primus/pull/1604)).
- **Faster MoE routing for dropless runs, and an opt-in `moe_weights_on_activation`.** Primus replaces the index arithmetic around the expert sort with cheaper operations that give the same values, for every dropless MoE run. The new key `moe_weights_on_activation` (default `false`) applies the routing weights to each routed token's activation before the `wo` GEMM, which computes the same output with less memory in the backward pass when the experts are not sharded. The MI355X Qwen3-30B-A3B BF16 recipe sets it and uses the freed memory to save more activations ([#1621](https://github.com/AMD-AGI/Primus/pull/1621)).
- **`remat_extra_saved_names` applies under every remat policy** (`minimal*`, `full`, `save_*`, `custom`), and the DeepEP dispatch outputs can be saved by name (`deepep_dispatch`) so the backward pass does not dispatch again ([#1604](https://github.com/AMD-AGI/Primus/pull/1604)).
- **Gemma4 trains on packed real data.** For Gemma4's global attention layers, whose head dimension Transformer Engine's fused attention does not support, Primus builds the dense causal mask that the unfused fallback needs instead of the sequence descriptor it rejected ([#1604](https://github.com/AMD-AGI/Primus/pull/1604)).

---

## v26.11 (current)

Both v26.11 images are now released. `rocm/jax-training:maxtext-v26.11` came first and `rocm/primus:v26.11` followed; they were built from different commits on `release/v26.11`—see [Primus source for v26.11](#primus-source-for-v2611).

### `rocm/primus:v26.11`

Megatron-LM, TorchTitan, and Megatron Bridge backends.

| | |
| --- | --- |
| Image ID | `bae832962dcf` |
| Built | 2026-12-11 |
| Size | 48.4 GB |
| Manifest | `d815fccd8e600b83ddcb51e480da114ac7d2f36e` |
| Dockerfile | [`Dockerfile.primus-v26.11`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.primus-v26.11) |

| Software component | Version |
| ------------------ | ------- |
| ROCm | 10.3.0rc0 |
| Python | 3.12.3 |
| PyTorch | 2.15.0+rocm10.3.0rc0 |
| Transformer Engine | 2.21.0.dev0+ce0c96018 |
| Flash Attention | 2.8.4 |
| hipBLASLt | 1.5.0-2344aa74b |
| Triton | 3.9.0+git0a6e13e6.rocm10.3.0rc0 |
| RCCL | 2.32.7 |
| torchvision | 0.29.2+rocm10.3.0rc0 |
| torchaudio | 2.11.1+rocm10.3.0rc0 |
| APEX | 1.15.0+rocm10.3.0rc0 |
| AITER | 0.1.31.post1 |
| Primus-Turbo | 0.8.1.dev5 |
| torchao | 0.15.0+gite9c7bead9 |
| FBGEMM | 2026.12.11 |
| mamba-ssm / causal-conv1d / grouped_gemm | 2.3.1 / 1.5.0.post8 / 1.1.4 |
| transformers / datasets | 5.10.0 / 5.0.1 |
| NumPy | 2.5.5 |

> **The image moves from a ROCm nightly to the ROCm 10.3.0 release candidate, with PyTorch 2.15.** It takes ROCm `10.3.0rc0` from `rc.repo.amd.com`, where v26.10 used the nightly `10.3.0a20261111`, and PyTorch, torchvision, torchaudio, and APEX from the release-candidate PyTorch index on the same host. The ROCm 10.3 release candidate requires PyTorch 2.15, so PyTorch goes from v26.10's 2.16 pre-release to 2.15.0, and torchvision (0.29.2), torchaudio (2.11.1), and APEX (1.15.0) are the builds that go with it; APEX now matches the image's ROCm instead of reading ahead of it. Both v26.11 images are on the same ROCm, with the same hipBLASLt (`1.5.0-2344aa74b`) and RCCL (2.32.7).

> **Known issue: hybrid models train slower than on v26.10.** Models with linear-attention or SSM layers (GDN-1B, KDA-1B, the Zebra-Llama KDA, GDN, and Mamba 1B models, and Mamba-370M) run below their v26.10 throughput on MI300X, MI325X, and MI355X. The cause is the PyTorch version: v26.10 shipped a PyTorch 2.16 pre-release, and the ROCm 10.3 release candidate requires PyTorch 2.15. Dense and MoE transformers are not affected.

> **Known issue: the MLPerf Llama 2 70B LoRA and Llama 3.1 8B recipes train 1.6–3.4× slower than on v26.10.1. Set `PRIMUS_TURBO_FLYDSL_ROPE=0`.** Both recipes turn on Primus-Turbo's FlyDSL fused QKV RoPE (`PRIMUS_TURBO_FLYDSL_ROPE=1` in `examples/mlperf/llama2_70b` and `examples/mlperf/llama3.1_8b`). With FlyDSL 0.5.5 in this image, Primus-Turbo `cbb35406` launches that RoPE through FlyDSL's per-call tracing path, about 9 ms of host time per forward and 18 ms per backward against 0.1–0.2 ms in v26.10.1, so training waits on the host. On MI355X the time to train goes from 7.0 to 18.8–23.8 minutes for Llama 2 70B LoRA and from 77.6 to 122–154 minutes for Llama 3.1 8B, with the same convergence. Export `PRIMUS_TURBO_FLYDSL_ROPE=0` before `run_with_docker.sh` (or before sourcing `config_MI355X_1x8x1.sh` in a container) to use Transformer Engine's fused RoPE instead: 7.0 and 77.3 minutes on MI355X. No other recipe turns this RoPE on. A Primus-Turbo fix will ship in a later image.

> **Transformer Engine is still built from source.** It comes from `ROCm/TransformerEngine` at `ce0c9601` (it reports `2.21.0.dev0+ce0c96018`), the same commit as the Transformer Engine build in `rocm/jax-training:maxtext-v26.11`. Flash Attention is the same `ROCm/flash-attention` fork commit as in v26.10 (tag `v2.8.4.1-cktile`, reported as `2.8.4`), rebuilt for the release candidate.

> **The image is smaller: 48.4 GB, from 61 GB.** One cause is in the Dockerfile: the FBGEMM source and build tree, which the v26.10 image kept after installing FBGEMM, is now removed in the same build step (the Dockerfile puts it at about 6 GiB).

> **The image carries Primus at its build commit.** `/workspace/Primus` is at `a613be30` and `/workspace/Primus-Turbo` at `cbb35406` (v26.10: `9ad9d38d`); `/workspace/DLRMBenchmark` is still there. A `release/v26.11` checkout is still the recommended way to run it—see [Primus source for v26.11](#primus-source-for-v2611).

### `rocm/jax-training:maxtext-v26.11`

MaxText (JAX) backend.

| | |
| --- | --- |
| Image ID | `60855df0aa02` |
| Built | 2026-12-11 |
| Size | 53.0 GB |
| Manifest | `3ef3cce5d61c3588bccd3a68b5c4b45e3efaa906` |
| Dockerfile | [`Dockerfile.jax-v26.11`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.jax-v26.11) |

| Software component | Version |
| ------------------ | ------- |
| ROCm | 10.3.0rc0 |
| Python | 3.12.3 |
| JAX / jaxlib | 0.12.1 |
| jax-rocm10-pjrt / jax-rocm10-plugin | 0.12.1+rocm10.3.0rc0 |
| Transformer Engine | 2.21.0.dev0+rocm10.3.0a20261203.ce0c960 |
| hipBLASLt | 1.5.0-2344aa74b |
| RCCL | 2.32.7 |
| Flax | 0.12.10 |
| TensorFlow | 2.21.0 |
| Optax / Orbax / Grain / tensorstore | 0.2.9 / 0.12.13 / 0.2.18 / 0.1.87 |
| MaxText | 57de8f3d |
| transformers / datasets | 4.57.3 / 5.0.1 |
| NumPy | 2.5.5 |

> **The image moves from ROCm nightlies to the ROCm 10.3.0 release candidate.** It takes ROCm `10.3.0rc0` from `rc.repo.amd.com`, where v26.10 used the nightly `10.3.0a20261109`; hipBLASLt and RCCL (2.32.7) come with it. JAX moves to 0.12.1, and its ROCm plugin pair (`jax-rocm10-pjrt`, `jax-rocm10-plugin`) is now built from source during the image build, from ROCm/jax `164f60f3` and ROCm/xla `d3283a39` (the `rocm-jaxlib-v0.12.1` branch tips), instead of being installed from a wheel index. Transformer Engine is still a 2.21 development build from the ROCm frameworks staging index, tagged for the 10.3 nightly `10.3.0a20261203`: no Transformer Engine build for `10.3.0rc0` was published when the image was built.

> **MaxText is now the commit Primus pins, and Primus applies the ROCm MaxText changes.** `/workspace/maxtext` (also `MAXTEXT_PATH`) is at `57de8f3d`, an unmodified ROCm/maxtext `rocm-main` commit and the same one as `third_party/maxtext` in Primus, where v26.10 shipped ROCm/maxtext `release/v26.10` (`2fb48f50`). The ROCm commits of `release/v26.10`, among them the Primus-Turbo grouped GEMM path that the dropless MoE recipes use, are applied by Primus as patches when a run starts ([#1523](https://github.com/AMD-AGI/Primus/pull/1523)); see the [backend patch notes](../06-developer-guide/backend-patch-notes.md#jax-maxtext-patch-notes). Run MaxText in this image through Primus: MaxText started on its own does not get them.

> **Primus-Turbo is built with DeepEP for JAX, including rocSHMEM.** `/workspace/Primus-Turbo` is at `fb5bd77a` (v26.10: `fe9229ef`), which adds the JAX DeepEP dispatch and combine that the new MaxText DeepEP recipes use. It is now built after OpenMPI and the AINIC libraries so that rocSHMEM, which DeepEP across nodes needs, is compiled in, and the build fails if it is not. DeepEP across nodes is still experimental; see [DeepEP expert parallelism for JAX MaxText](../04-technical-guides/jax-maxtext-deepep.md). Primus-Turbo is installed from source and reports its version as `0.0.0`.

> **The image carries Primus at its build commit.** `/workspace/Primus` is at `b19432de`, next to MaxText at `/workspace/maxtext` (`57de8f3d`) and MaxDiffusion at `/workspace/maxdiffusion` (`68e06965`, as in v26.10). A `release/v26.11` checkout is still the recommended way to run it—see [Primus source for v26.11](#primus-source-for-v2611).

> **The image sets `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=0`.** JAX 0.12.1 turns `jax_use_simplified_jaxpr_constants` on by default, and MaxDiffusion's model setup then fails with `Received incompatible devices for jitted computation`, so the image restores JAX 0.12.0's behavior for every JAX program it runs. JAX documents the flag as temporary.

> **Note:** `transformers` is 4.57.3 in the MaxText image because the published tag includes the MaxDiffusion stage, which pins transformers back to 4.x for Flax CLIP / T5. The build-time manifest records 5.22.0, captured before that stage runs; 4.57.3 is what you actually get (`huggingface-hub` 0.36.2 and `tokenizers` 0.22.2 move back with it). The same stage pins `datasets` to 5.0.1, a release that still accepts that `huggingface-hub`; the manifest records 5.1.0. It also installs PyTorch 2.14.0 and torchvision 0.29.0 for ROCm `10.3.0rc0`, with their gfx942 and gfx950 device wheels, for MaxDiffusion's video processing; v26.10 had PyTorch 2.15.0 built for a 10.3 nightly, and no torchvision for PyTorch 2.15 is published for `10.3.0rc0`.

> **Primus enables Shardy by default** (`shardy: true` in its MaxText module config). Leave it on. See the [Shardy guide for JAX users](https://openxla.org/shardy/getting_started_jax).

### Primus source for v26.11

Use the **`release/v26.11`** branch for both images:

```bash
git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
cd Primus
git checkout release/v26.11
git submodule update --init --recursive
```

| | |
| --- | --- |
| Build commit | `a613be30` (2026-12-10) for `rocm/primus:v26.11`, `b19432de` (2026-12-09) for `rocm/jax-training:maxtext-v26.11`, both on `release/v26.11` |
| Branch tip | `233e054b` (2026-12-12) |
| Megatron-LM | `4b4acac9` |
| TorchTitan | `73a0e697` |
| Megatron Bridge | `9577b128` |
| MaxText | `57de8f3d` |
| Emerging-Optimizers | `1f29ffd2` |
| HummingbirdXT | `ed7b7bd0` |
| HunyuanWorld-Mirror | `c61300e4` |

The pins are the same at both build commits. Since v26.10, MaxText moved from ROCm/maxtext `release/v26.10` (`2fb48f50`) to the `rocm-main` commit `57de8f3d`, with the ROCm commits of `release/v26.10` carried as Primus patches ([#1523](https://github.com/AMD-AGI/Primus/pull/1523)); Megatron-LM, TorchTitan, Megatron Bridge, Emerging-Optimizers, HummingbirdXT, and HunyuanWorld-Mirror are on the same commits.

> **Use a `release/v26.11` checkout rather than the copy baked into either image.**
>
> - `rocm/primus:v26.11` was built from `a613be30` and `rocm/jax-training:maxtext-v26.11` from `b19432de`; each carries its own build commit at `/workspace/Primus`.
> - The commits between `b19432de` and `a613be30` are PyTorch-family changes only: MLPerf FLUX.1 on the `mlperf` backend of `tools/perf` (with Mochi-1 dropped from its catalog), and a DLRMv4 BLAS replay table for ROCm `10.3.0rc0` and PyTorch 2.15.
> - `release/v26.11` has moved since the PyTorch build: it is now at `233e054b` (2026-12-12), which adds MLPerf launchers that pass `HF_TOKEN` to the containers by name instead of by value. The branch checkout includes it; the in-image copies do not.
> - The MaxText recipes were validated on `rocm/jax-training:maxtext-v26.11` from a `release/v26.11` checkout at `a613be30`, which differs from that image's build commit only in PyTorch-family changes.
> - The MaxText image's `/workspace/maxtext` (`57de8f3d`) matches the branch's `third_party/maxtext`.

### Changes since v26.10

`rocm/primus`:

| Component | v26.10 | v26.11 |
| --------- | ----- | ----- |
| ROCm | 10.3.0a20261111 | 10.3.0rc0 |
| PyTorch | 2.16.0a0+rocm10.3.0a20261111 | 2.15.0+rocm10.3.0rc0 |
| Transformer Engine | 2.21.0.dev0+b5c00f432 | 2.21.0.dev0+ce0c96018 |
| hipBLASLt | 1.5.0-2d3b6e98 | 1.5.0-2344aa74b |
| Triton | 3.9.0+gitb7ddcf86.rocm10.3.0a20261111 | 3.9.0+git0a6e13e6.rocm10.3.0rc0 |
| RCCL | 2.32.3 | 2.32.7 |
| torchvision | 0.30.0a0+rocm10.3.0a20261111 | 0.29.2+rocm10.3.0rc0 |
| torchaudio | 2.11.0a0+rocm10.3.0a20261111 | 2.11.1+rocm10.3.0rc0 |
| APEX | 1.16.0a0+rocm10.3.0a20261123 | 1.15.0+rocm10.3.0rc0 |
| AITER | 0.1.29 | 0.1.31.post1 |
| Primus-Turbo | 0.6.1.dev27 | 0.8.1.dev5 |
| FBGEMM | 2026.11.23 | 2026.12.11 |
| Image size | 61 GB | 48.4 GB |

`rocm/jax-training:maxtext`:

| Component | v26.10 | v26.11 |
| --------- | ----- | ----- |
| ROCm | 10.3.0a20261109 | 10.3.0rc0 |
| JAX / jaxlib | 0.12.0 | 0.12.1 |
| jax-rocm10-pjrt / jax-rocm10-plugin | 0.12.0+rocm10.3.0a20261109 | 0.12.1+rocm10.3.0rc0 |
| Transformer Engine | 2.21.0.dev0+rocm10.3.0a20261109.4c7ed18 | 2.21.0.dev0+rocm10.3.0a20261203.ce0c960 |
| hipBLASLt | 1.5.0-60b43a5a | 1.5.0-2344aa74b |
| RCCL | 2.32.3 | 2.32.7 |
| Optax / Orbax / Grain / tensorstore | 0.2.9 / 0.12.11 / 0.2.18 / 0.1.86 | 0.2.9 / 0.12.13 / 0.2.18 / 0.1.87 |
| MaxText | 2fb48f50 | 57de8f3d |
| Image size | 56.2 GB | 53.0 GB |

---

## v26.10

### Highlights for v26.10

**Both images are now on ROCm 10.3 nightlies.** `rocm/primus` moves from a ROCm 10.2 nightly to a 10.3 one (`10.3.0a20261111`), with a PyTorch 2.16 pre-release built for it and a Transformer Engine 2.21 development build, still built from source. On the Primus side it moves Megatron-LM to `core_v0.19.2` and adds DLRMv4 on a new `recommendation` backend, the AMDiffusionBenchmark workloads on Primus's own diffusion backend, and the Inkling model. It also adds MiniMax-M3.1-Flash recipes for MI355X and new WAN and AutoModel diffusion training paths, which this release's QA did not cover. `rocm/jax-training:maxtext` stays on JAX 0.12.0 and the ROCm 10.3 nightly line, rebuilt on a newer nightly (`10.3.0a20261109`) with a Transformer Engine 2.21 development build tagged for that same nightly. It moves MaxText to `release/v26.10` and **adds Primus-Turbo for JAX**, which together make dropless MoE recipes the default for Qwen3-30B-A3B, DeepSeek-V2-16B, and Gemma4-26B. The two images were built from different commits on `release/v26.10`, `b66e63e1` and `31128a29`—see [Primus source for v26.10](#primus-source-for-v2610).

#### Both families

- **The `tools/perf` runners no longer need privileged containers.** Containers start without `--privileged` and `CAP_SYS_ADMIN`, so the runners work on clusters whose docker refuses both. Note the behavior change: perf runs use `tools/perf/primus-cli.yaml` and no longer load `~/.primus.yaml`; set `PRIMUS_CLI_CONFIG=~/.primus.yaml` to keep using it ([#1442](https://github.com/AMD-AGI/Primus/pull/1442)).
- **The pretrain prepare step honors `DATA_PATH`.** It used `./data/` unless `--data_path` was passed, ignoring the `DATA_PATH` environment variable that the docs use; `--data_path` still takes precedence, and a relative value resolves against the launch directory ([#1414](https://github.com/AMD-AGI/Primus/pull/1414)).

#### `rocm/primus` — Megatron-LM and TorchTitan

##### Changes you might need to act on

- **Megatron-LM moves to `core_v0.19.2`**, with Primus ported to it ([#1321](https://github.com/AMD-AGI/Primus/pull/1321), [#1370](https://github.com/AMD-AGI/Primus/pull/1370)). Three keys in `trainer_base.yaml` take Megatron 0.19's names (`use_gloo_process_groups`, `fp4_param_gather`, `muon_nesterov`), `scatter_gather_tensors_in_pipeline` and `tiktoken_special_tokens` are gone, and Muon on this Megatron needs Emerging-Optimizers v0.3.1, which the Muon install hook now installs, replacing an older copy ([#1388](https://github.com/AMD-AGI/Primus/pull/1388)). Update local configs that set the old keys.
- **Megatron uses a Triton fused AdamW by default** (`use_triton_fused_adam: true`). It falls back to Transformer Engine's `FusedAdam` for every path it does not implement and keeps the same checkpoint state layout; set the flag to `false` to keep `FusedAdam` ([#1190](https://github.com/AMD-AGI/Primus/pull/1190)).
- **The GPT-OSS presets match the published architecture.** `gpt_oss_20B` and `gpt_oss_120B` no longer add a shared expert that GPT-OSS does not have, and take the MLPerf GPT-OSS recipe's RoPE base and router settings (no load-balancing loss). Every GPT-OSS example now trains a different model than in v26.9, and its reported TFLOP/s per GPU drops because the shared expert's FLOPs are no longer counted; compare with older runs by tokens/s ([#1381](https://github.com/AMD-AGI/Primus/pull/1381)).
- **Native Hugging Face → Megatron conversion writes `torch_dist` by default**, so one conversion loads at any TP, PP, or EP; experiments that set `ckpt_format: torch` still get the legacy layout. The default output directory now names the format, so the first run after upgrading converts once more ([#1406](https://github.com/AMD-AGI/Primus/pull/1406)).
- **The AutoModel backend is renamed `automodel`** (from `nemo_automodel`, which still works with a deprecation warning), and the newer AutoModel it pins renames config keys: `optim.learning_rate` is now `optimizer.lr`, `optim.optimizer.*` is `optimizer.*`, and `step_scheduler.log_every` is `step_scheduler.log_remote_every_steps`. AutoModel rejects the old keys at startup, so update out-of-tree configs ([#1314](https://github.com/AMD-AGI/Primus/pull/1314)).

##### New features

- **DLRMv4 on a new `recommendation` backend** (`framework: recommendation`): the HSTU ranker of MLPerf Training `dlrmv4`, trained on Yambda-5b, with MI355X MLPerf recipes for 1, 2, and 4 nodes ([#1435](https://github.com/AMD-AGI/Primus/pull/1435)). A `synthetic_data: true` option trains on generated data in the real dataset's layout, with no dataset download, and BF16 configs for MI300X, MI325X, and MI355X plus an FP8 config for MI355X go into the `tools/perf` catalog ([#1499](https://github.com/AMD-AGI/Primus/pull/1499)). See the [DLRMv4 guide](../04-technical-guides/recommendation/dlrm_v4/README.md).
- **The AMDiffusionBenchmark workloads run on Primus's diffusion backend:** FLUX.1-dev, SDXL, Mochi-1, HunyuanVideo, and Wan 2.1 image-to-video, each with `benchmark_*-posttrain.yaml` recipes for MI300X, MI325X, and MI355X ([#1341](https://github.com/AMD-AGI/Primus/pull/1341), [#1344](https://github.com/AMD-AGI/Primus/pull/1344), [#1379](https://github.com/AMD-AGI/Primus/pull/1379), [#1391](https://github.com/AMD-AGI/Primus/pull/1391)). The recipes skip the final model save, which nothing reads; set `SAVE_STRATEGY=dit_only` to keep it ([#1459](https://github.com/AMD-AGI/Primus/pull/1459)).
- **Inkling** (`model_type: inkling`), the text backbone of Thinking Machines' Inkling-Small and Inkling, on the Megatron backend ([#1256](https://github.com/AMD-AGI/Primus/pull/1256)), with Primus-Turbo grouped GEMM, GEMM, DeepEP, and RMSNorm and BF16 and FP8 recipes for the 6-layer Large proxy on MI355X ([#1388](https://github.com/AMD-AGI/Primus/pull/1388)). Inkling now saves, resumes, and converts `torch_dist` checkpoints; tensor parallelism is rejected at startup ([#1487](https://github.com/AMD-AGI/Primus/pull/1487)). Multi-node recipes run the full Inkling-Small on 4 nodes and the full 66-layer Inkling on 16 nodes, each in BF16 and FP8 ([#1485](https://github.com/AMD-AGI/Primus/pull/1485)); they are not covered by this release's QA, which ran the 6-layer proxy.
- **MiniMax-M3.1-Flash on MI355X:** BF16 and FP8 recipes for the new `minimax_m3.1_flash` preset, which keeps MiniMax-M3's shapes and runs MiniMax Sparse Attention in all 60 layers, plus an 8-layer single-node BF16 proxy ([#1418](https://github.com/AMD-AGI/Primus/pull/1418)). Not covered by this release's QA.
- **WAN 2.1 / 2.2 video DiT training on Megatron-Core:** the WAN video diffusion transformer on the Megatron backend, trained from pre-encoded latents, with three MI355X WAN 2.1 text-to-video 1.3B recipes (Transformer Engine, Primus-Turbo local spec, and MXFP4 backward) and a Hugging Face → Primus checkpoint converter. Tensor, pipeline, and context parallelism are fixed at 1, and WAN 2.2 A14B trains as one job per expert ([#1132](https://github.com/AMD-AGI/Primus/pull/1132)). Not covered by this release's QA.
- **AutoModel diffusion training paths:** FLUX.1 (`dev` and `schnell`) and Wan 2.2 training with synthetic-data presets ([#1322](https://github.com/AMD-AGI/Primus/pull/1322)); Ideogram-4 text-to-image training with var-len attention, an encoded-data cache, ZeRO-1, and context parallelism ([#1324](https://github.com/AMD-AGI/Primus/pull/1324)); Megatron-FSDP for the diffusion recipe ([#1401](https://github.com/AMD-AGI/Primus/pull/1401)); and opt-in Primus-Turbo attention and FP8 / MXFP4 linear swaps ([#1323](https://github.com/AMD-AGI/Primus/pull/1323)), with Turbo attention now also under context parallelism ([#1420](https://github.com/AMD-AGI/Primus/pull/1420)). MI355X examples are under `examples/automodel/configs/MI355X/diffusion/`. Not covered by this release's QA.
- **Turbo grouped-GEMM MoE checkpoints reshard.** Every MoE model with `use_turbo_grouped_gemm` now writes its experts to `torch_dist` checkpoints in Transformer Engine's per-expert layout, so a run can resume at a different PP or EP with a fully reshardable optimizer state, and checkpoints load in either direction between Turbo and Transformer Engine experts ([#1487](https://github.com/AMD-AGI/Primus/pull/1487)).
- **SpecForge online training on a single node** (`specforge_online.single_node`), with capture now through SGLang's capture plugin ([#1421](https://github.com/AMD-AGI/Primus/pull/1421), [#1392](https://github.com/AMD-AGI/Primus/pull/1392)).
- **Opt-in QK-Norm on MLA's rotary component** (`mla_rope_qk_norm`), which stops a divergence seen in KDA/MLA hybrids; it adds no parameters, so existing checkpoints resume unchanged ([#1176](https://github.com/AMD-AGI/Primus/pull/1176)).

##### Performance

- **ZAYA1-8B runs faster.** New kernel paths (flash attention and compiled convolutions for CCA, compiled norm and MoE chains, sort-based dispatch, and Primus-Turbo grouped-GEMM experts) are off by default and turned on in the MI355X and MI325X BF16 and FP8 recipes ([#1500](https://github.com/AMD-AGI/Primus/pull/1500), [#1501](https://github.com/AMD-AGI/Primus/pull/1501)). The MI325X GPT-OSS-20B recipes take the MI300X tuning ([#1354](https://github.com/AMD-AGI/Primus/pull/1354)).
- **Shorter Megatron launches.** The patch step no longer builds apex extensions a run does not use, and the `filelock` debug lines are gone from the logs ([#1273](https://github.com/AMD-AGI/Primus/pull/1273)).
- **No graph break in `RowParallelLinear` under `torch.compile`**, from a deprecation warning Dynamo could not trace; set `PRIMUS_TP_GROUP_TRACE_FIX=0` to restore it ([#1169](https://github.com/AMD-AGI/Primus/pull/1169)).
- **Opt-in MoE and MXFP4 work:** `moe_router_grad_merge` folds the router's input gradient into the experts' in one kernel ([#1372](https://github.com/AMD-AGI/Primus/pull/1372)), and de-oscillation state views align with the MXFP4 quantization tiles ([#1371](https://github.com/AMD-AGI/Primus/pull/1371)).

##### Bug fixes

- **Supervised fine-tuning without sequence packing now trains on the response tokens.** The loss mask was one position off: the first response token was never a target, and the token after the response was, so models with a dedicated pad token learned to emit it after every answer. The unpacked path now also appends a supervised EOS, so every tokenizer learns to stop ([#1404](https://github.com/AMD-AGI/Primus/pull/1404)).
- **Megatron Bridge:** with transformers 5.x, models such as Qwen3 were built with the configuration class's default RoPE base instead of the checkpoint's; they now use the checkpoint's ([#1297](https://github.com/AMD-AGI/Primus/pull/1297)). Packed SFT of text-only models with `pad_to_max_length: false` no longer fails at the first step ([#1298](https://github.com/AMD-AGI/Primus/pull/1298)).
- **`fp8_recipe: delayed` runs no longer crash early.** Prefetched batches could be overwritten while still in use, which faulted in the first backward pass ([#1281](https://github.com/AMD-AGI/Primus/pull/1281)), and middle pipeline stages failed at iteration 1 with TP 1 and PP 3 or more ([#1336](https://github.com/AMD-AGI/Primus/pull/1336)).
- **Muon with Primus-Turbo grouped-GEMM experts is rejected at startup.** Muon only orthogonalizes 2-D weights, so the stacked expert weights were silently trained with Adam ([#1388](https://github.com/AMD-AGI/Primus/pull/1388)).
- **Flux sensitive layers stay out of FP8 and MXFP4.** `sensitive_layers_enabled` did not keep the first and last layers in bf16 on the Transformer Engine spec, nor under FP8 on the local spec. Configs it cannot honor on the Transformer Engine spec are now rejected ([#1204](https://github.com/AMD-AGI/Primus/pull/1204)).
- Smaller fixes: Megatron and Megatron Bridge import on PyTorch builds that no longer export `torch.jit.script` ([#1457](https://github.com/AMD-AGI/Primus/pull/1457)); the MI355X Zebra-Llama MLA recipes run MLA attention through Transformer Engine ([#1470](https://github.com/AMD-AGI/Primus/pull/1470)); the masked flow-matching loss is averaged over elements ([#1200](https://github.com/AMD-AGI/Primus/pull/1200)); Primus imports newer Primus-Turbo builds from a `TURBO_DIR` checkout ([#1382](https://github.com/AMD-AGI/Primus/pull/1382)); and the Zebra-Llama Hugging Face converter wrapper points at a KDA checkpoint ([#1262](https://github.com/AMD-AGI/Primus/pull/1262)).

#### `rocm/jax-training:maxtext` — MaxText

- **Dropless MoE recipes are the default for Qwen3-30B-A3B, DeepSeek-V2-16B, and Gemma4-26B** on MI300X, MI325X, and MI355X. They drop no tokens and run the expert matmuls on the Primus-Turbo grouped GEMM: hipBLASLt on MI300X and MI325X, FlyDSL on MI355X, where the FP8 recipes quantize the grouped GEMM to per-tensor FP8. They are faster than the token-dropping recipes they replace, which stay available as `<model>-bf16-token_dropping-pretrain.yaml` (and `<model>-fp8-token_dropping-pretrain.yaml` on MI355X). The Mixtral and `nanoo_fp8` recipes are unchanged. Scripts that name `<model>-bf16-pretrain.yaml` now run the dropless recipe, so results are not comparable with v26.9 runs of the same file name ([#1450](https://github.com/AMD-AGI/Primus/pull/1450)).
- **The dropless recipes raise XLA's first-collective timeout.** They set `--xla_gpu_first_collective_call_terminate_timeout_seconds=900`, because on the current XLA the first collective of a run can start more than 40 s late on one GPU and the default limit then aborts the run. Keep the flag in configs derived from them ([#1450](https://github.com/AMD-AGI/Primus/pull/1450)).
- **MaxText moves to `release/v26.10`** (`2fb48f50`): 12 ROCm commits on the same upstream base as v26.9, adding the Primus-Turbo grouped GEMM path for MoE (CK, hipBLASLt, and FlyDSL backends, optional per-tensor FP8), ring-of-experts support for it, and saving the router's top-k ids across rematerialization. The new config keys `use_turbo_grouped_gemm` (default `false`), `turbo_grouped_gemm_backend` (default `ck`), and `turbo_grouped_gemm_quant` (default `bf16`) are additive; no key is removed or renamed ([#1443](https://github.com/AMD-AGI/Primus/pull/1443)).
- **The MI325X Llama-2 7B and 70B `nanoo_fp8` recipes no longer run out of memory** at the first training step: their per-device batch sizes drop from 18 to 17 and from 22 to 20 ([#1453](https://github.com/AMD-AGI/Primus/pull/1453)).

Both v26.10 images are now released. `rocm/jax-training:maxtext-v26.10` came first and `rocm/primus:v26.10` followed; they were built from different commits on `release/v26.10`—see [Primus source for v26.10](#primus-source-for-v2610).

### `rocm/primus:v26.10`

Megatron-LM, TorchTitan, and Megatron Bridge backends.

| | |
| --- | --- |
| Image ID | `3a39815f485e` |
| Built | 2026-11-23 |
| Size | 61 GB |
| Manifest | `a1bf6505efa1eab3b7b6ab3334bd12d31b0c44e6` |
| Dockerfile | [`Dockerfile.primus-v26.10`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.primus-v26.10) |

| Software component | Version |
| ------------------ | ------- |
| ROCm | 10.3.0a20261111 |
| Python | 3.12.3 |
| PyTorch | 2.16.0a0+rocm10.3.0a20261111 |
| Transformer Engine | 2.21.0.dev0+b5c00f432 |
| Flash Attention | 2.8.4 |
| hipBLASLt | 1.5.0-2d3b6e98 |
| Triton | 3.9.0+gitb7ddcf86.rocm10.3.0a20261111 |
| RCCL | 2.32.3 |
| torchvision | 0.30.0a0+rocm10.3.0a20261111 |
| torchaudio | 2.11.0a0+rocm10.3.0a20261111 |
| APEX | 1.16.0a0+rocm10.3.0a20261123 |
| AITER | 0.1.29 |
| Primus-Turbo | 0.6.1.dev27 |
| torchao | 0.15.0+gite9c7bead9 |
| FBGEMM | 2026.11.23 |
| mamba-ssm / causal-conv1d / grouped_gemm | 2.3.1 / 1.5.0.post8 / 1.1.4 |
| transformers / datasets | 5.10.0 / 5.0.1 |
| NumPy | 2.5.5 |

> **Both images are now on ROCm 10.3 nightlies, and not the same one.** `rocm/primus:v26.10` takes ROCm `10.3.0a20261111` from `nightly.repo.amd.com`, where v26.9 used the 10.2 nightly `10.2.0a20261020`; PyTorch, torchvision, torchaudio, and Triton are the matching pre-release builds from the nightly PyTorch index, on the same base versions as in v26.9 (Triton from a different commit). `rocm/jax-training:maxtext-v26.10` takes ROCm `10.3.0a20261109`. hipBLASLt differs between the two images as a result; RCCL is 2.32.3 in both.

> **Transformer Engine is still built from source, now a 2.21 development build.** It comes from `ROCm/TransformerEngine` at `b5c00f43` (it reports `2.21.0.dev0+b5c00f432`). Flash Attention is the same `ROCm/flash-attention` fork commit as in v26.9 (tag `v2.8.4.1-cktile`, reported as `2.8.4`), rebuilt for ROCm 10.3.

> **The MI355X Zebra-Llama MLA recipes run MLA attention through Transformer Engine.** On gfx950, the backward pass of this image's Flash Attention build is much slower for those layers than v26.9's, so `zebra_llama_mamba_1B`, `zebra_llama_mamba_3B`, `zebra_llama_mamba_8B`, and `zebra_llama_kda_1B` on MI355X set `PRIMUS_FLA_MLA_ATTN: "0"` in their `env:` block, which overrides the image's `PRIMUS_FLA_MLA_ATTN=1` ([#1470](https://github.com/AMD-AGI/Primus/pull/1470)). MI300X and MI325X are not affected. Keep the setting in configs derived from those recipes. Likewise, SDXL runs its unmasked bf16 attention on PyTorch SDPA instead of aiter, whose attention backward in this image is slow for SDXL's shapes on gfx950 ([#1477](https://github.com/AMD-AGI/Primus/pull/1477)).

> **The APEX row reads ahead of the image's ROCm.** The Dockerfile installs `apex` unpinned from the nightly PyTorch index, which resolved to `1.16.0a0+rocm10.3.0a20261123`, a build against a later ROCm 10.3 nightly than the image's `10.3.0a20261111`.

> **`/workspace/AMDiffusionBenchmark` is no longer in the image.** The five AMDiffusionBenchmark workloads (FLUX.1-dev, SDXL, Mochi-1, HunyuanVideo, Wan 2.1 I2V) now run on Primus's own diffusion backend from the `examples/diffusion/configs/<GPU>/benchmark_*-posttrain.yaml` recipes. `/workspace/DLRMBenchmark` is still there.

> **The image carries Primus at its build commit.** `/workspace/Primus` is at `b66e63e1` and `/workspace/Primus-Turbo` at `9ad9d38d`. A `release/v26.10` checkout is still the recommended way to run it—see [Primus source for v26.10](#primus-source-for-v2610).

### `rocm/jax-training:maxtext-v26.10`

MaxText (JAX) backend.

| | |
| --- | --- |
| Image ID | `cba61cee9442` |
| Built | 2026-11-16 |
| Size | 56.2 GB |
| Manifest | `1e84cb0e419c65707cf7fca5454161ccf8fa4b07` |
| Dockerfile | [`Dockerfile.jax-v26.10`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.jax-v26.10) |

| Software component | Version |
| ------------------ | ------- |
| ROCm | 10.3.0a20261109 |
| Python | 3.12.3 |
| JAX / jaxlib | 0.12.0 |
| jax-rocm10-pjrt / jax-rocm10-plugin | 0.12.0+rocm10.3.0a20261109 |
| Transformer Engine | 2.21.0.dev0+rocm10.3.0a20261109.4c7ed18 |
| hipBLASLt | 1.5.0-60b43a5a |
| RCCL | 2.32.3 |
| Flax | 0.12.10 |
| TensorFlow | 2.21.0 |
| Optax / Orbax / Grain / tensorstore | 0.2.9 / 0.12.11 / 0.2.18 / 0.1.86 |
| MaxText | 2fb48f50 |
| transformers / datasets | 4.57.3 / 5.0.1 |
| NumPy | 2.5.5 |

> **A newer build of the same ROCm nightly line, and Transformer Engine now matches it.** The image takes ROCm `10.3.0a20261109`, where v26.9 used `10.3.0a20261026`; the JAX plugin pair is rebuilt for it and JAX stays at 0.12.0. Transformer Engine moves to a 2.21 development build from the ROCm frameworks staging index, tagged for the image's own nightly (`rocm10.3.0a20261109`), where v26.9's 2.19 build was tagged for an older 10.2 nightly.

> **`rocm/jax-training:maxtext-v26.10` adds Primus-Turbo for JAX.** `/workspace/Primus-Turbo` (`fe9229ef`) is built for gfx942 and gfx950 with its grouped GEMM backends: hipBLASLt on MI300X and MI325X (with CK as the fallback), and FlyDSL or hipBLASLt on MI355X, with FlyDSL 0.3.4.1 installed for it. With MaxText `release/v26.10` this is what the new default dropless MoE recipes need. It is installed from source and reports its version as `0.0.0`.

> **The image carries Primus at its build commit.** `/workspace/Primus` is at `31128a29`, next to MaxText at `/workspace/maxtext` (`2fb48f50`, `release/v26.10`, also set as `MAXTEXT_PATH`) and MaxDiffusion at `/workspace/maxdiffusion` (`68e06965`, as in v26.9). A `release/v26.10` checkout is still the recommended way to run it—see [Primus source for v26.10](#primus-source-for-v2610).

> **Note:** `transformers` is 4.57.3 in the MaxText image because the published tag includes the MaxDiffusion stage, which pins transformers back to 4.x for Flax CLIP / T5. The build-time manifest records 5.17.0, captured before that stage runs; 4.57.3 is what you actually get (`huggingface-hub` 0.36.2 and `tokenizers` 0.22.2 move back with it). The same stage pins `datasets` to 5.0.1, a release that still accepts that `huggingface-hub`; the manifest records 4.8.5.

> **Primus enables Shardy by default** (`shardy: true` in its MaxText module config). Leave it on. See the [Shardy guide for JAX users](https://openxla.org/shardy/getting_started_jax).

### Primus source for v26.10

Use the **`release/v26.10`** branch for both images:

```bash
git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
cd Primus
git checkout release/v26.10
git submodule update --init --recursive
```

| | |
| --- | --- |
| Build commit | `b66e63e1` (2026-11-19) for `rocm/primus:v26.10`, `31128a29` (2026-11-16) for `rocm/jax-training:maxtext-v26.10`, both on `release/v26.10` |
| Branch tip | `582f042d` (2026-11-20) |
| Megatron-LM | `4b4acac9` |
| TorchTitan | `73a0e697` |
| Megatron Bridge | `9577b128` |
| MaxText | `2fb48f50` |
| Emerging-Optimizers | `1f29ffd2` |
| HummingbirdXT | `ed7b7bd0` |
| HunyuanWorld-Mirror | `c61300e4` |

The pins are the same at both build commits. Since v26.9, MaxText moved to `release/v26.10` ([#1443](https://github.com/AMD-AGI/Primus/pull/1443)), Megatron-LM to `core_v0.19.2` ([#1321](https://github.com/AMD-AGI/Primus/pull/1321)), Emerging-Optimizers to v0.3.1, which Muon needs on that Megatron-LM ([#1388](https://github.com/AMD-AGI/Primus/pull/1388)), and AutoModel (`third_party/Automodel`, now `d7ada67a`) to a newer commit; TorchTitan, Megatron Bridge, HummingbirdXT, and HunyuanWorld-Mirror are on the same commits.

> **Use a `release/v26.10` checkout rather than the copy baked into either image.**
>
> - `rocm/primus:v26.10` was built from `b66e63e1` and `rocm/jax-training:maxtext-v26.10` from `31128a29`; each carries its own build commit at `/workspace/Primus`.
> - The commits between `31128a29` and `b66e63e1` are PyTorch-family changes only: among them Inkling multi-node recipes and checkpointing, MLA attention through Transformer Engine in the MI355X Zebra-Llama recipes, SDPA attention for SDXL, the ZAYA1-8B speedups, and the DLRMv4 synthetic-data benchmarks.
> - `release/v26.10` has moved since the PyTorch build: it is now at `582f042d` (2026-11-20), which adds a fix to the `tools/perf` runner: batch sizes written as `${VAR:default}` are resolved, and log names stay filename-safe ([#1510](https://github.com/AMD-AGI/Primus/pull/1510)). The branch checkout includes it; the in-image copies do not.
> - The MaxText recipes were validated on `rocm/jax-training:maxtext-v26.10` from a `release/v26.10` checkout at `bc8ffa4b`, which differs from that image's build commit only in PyTorch-family changes.
> - The MaxText image's `/workspace/maxtext` (`2fb48f50`) matches the branch's `third_party/maxtext`.

### Changes since v26.9

`rocm/primus`:

| Component | v26.9 | v26.10 |
| --------- | ----- | ----- |
| ROCm | 10.2.0a20261020 | 10.3.0a20261111 |
| PyTorch | 2.16.0a0+rocm10.2.0a20261020 | 2.16.0a0+rocm10.3.0a20261111 |
| Transformer Engine | 2.20.0.dev0+023639b51 | 2.21.0.dev0+b5c00f432 |
| hipBLASLt | 1.5.0-cb261897 | 1.5.0-2d3b6e98 |
| Triton | 3.9.0+gitfc8d31a5.rocm10.2.0a20261020 | 3.9.0+gitb7ddcf86.rocm10.3.0a20261111 |
| torchvision | 0.30.0a0+rocm10.2.0a20261020 | 0.30.0a0+rocm10.3.0a20261111 |
| torchaudio | 2.11.0a0+rocm10.2.0a20261020 | 2.11.0a0+rocm10.3.0a20261111 |
| APEX | 1.16.0a0+rocm10.3.0a20261029 | 1.16.0a0+rocm10.3.0a20261123 |
| AITER | 0.1.27 | 0.1.29 |
| Primus-Turbo | 0.6.1.dev4 | 0.6.1.dev27 |
| FBGEMM | 2026.10.30 | 2026.11.23 |
| NumPy | 2.5.4 | 2.5.5 |
| Image size | 60.5 GB | 61 GB |

`rocm/jax-training:maxtext`:

| Component | v26.9 | v26.10 |
| --------- | ----- | ----- |
| ROCm | 10.3.0a20261026 | 10.3.0a20261109 |
| jax-rocm10-pjrt / jax-rocm10-plugin | 0.12.0+rocm10.3.0a20261026 | 0.12.0+rocm10.3.0a20261109 |
| Transformer Engine | 2.19.0.dev0+rocm10.2.0a20261002.bfe94fb | 2.21.0.dev0+rocm10.3.0a20261109.4c7ed18 |
| hipBLASLt | 1.5.0-565c4c74 | 1.5.0-60b43a5a |
| Optax / Orbax / Grain / tensorstore | 0.2.8 / 0.12.8 / 0.2.18 / 0.1.86 | 0.2.9 / 0.12.11 / 0.2.18 / 0.1.86 |
| MaxText | 8d1d43c0 | 2fb48f50 |
| transformers / datasets | 4.57.3 / 4.8.5 | 4.57.3 / 5.0.1 |
| NumPy | 2.5.4 | 2.5.5 |
| Image size | 50.0 GB | 56.2 GB |

---

## v26.9

### Highlights for v26.9

**Both families move to ROCm nightlies.** `rocm/primus` moves from the ROCm 10.1.0 release to a ROCm 10.2 nightly (`10.2.0a20261020`), with a PyTorch 2.16 pre-release and a Transformer Engine 2.20 development build, still built from source. `rocm/jax-training:maxtext` moves to a ROCm 10.3 nightly (`10.3.0a20261026`) with JAX 0.12.0, a Transformer Engine 2.19 development build, and MaxText `release/v26.9`, and **ships a copy of Primus again**. Both images were built from the same Primus commit, `db1a4160` on `release/v26.9`—see [Primus source for v26.9](#primus-source-for-v269).

#### Both families

- **A convergence test for Megatron and MaxText.** `tools/convergence_test/` builds a dataset from a real corpus, lints the config for settings that silently spoil a convergence run (mock or synthetic data, forced load balancing, vocab mismatches), trains through the normal `primus-cli` path, plots the loss, and gates it against a previous release's baseline ([#1229](https://github.com/AMD-AGI/Primus/pull/1229)). It ships Llama-3.2-1B, Llama-2-7B, and Mixtral-8x7B recipes for both backends, plus a MaxText Llama-2-7B FP8 recipe for MI355X ([#1261](https://github.com/AMD-AGI/Primus/pull/1261)).
- **The `tools/perf` batch runner is ready for unattended runs.** Each run is bounded by `MAX_RUN_SECONDS` (default 1 h) and `MAX_IDLE_SECONDS` (default 20 min); busy GPUs and bad network interfaces are refused up front; failures are classified with the log line that shows them; every result records the image, host, and platform it came from; diffusion and DLRM benchmarks join the batch; and results go into an Excel report that can compare against a baseline ([#1260](https://github.com/AMD-AGI/Primus/pull/1260), [#1266](https://github.com/AMD-AGI/Primus/pull/1266), [#1299](https://github.com/AMD-AGI/Primus/pull/1299)). Two misreported throughput values are fixed: TorchTitan values printed with a thousands separator, and Megatron-Bridge's post-training estimate. Note the behavior changes: single-node runs now time out, output files have fixed names, and the runners exit non-zero when any run fails.
- **Release benchmark suites in the auto-benchmark menu.** One choice detects the GPU and runs the whole Primus suite (Megatron, Megatron Bridge, TorchTitan) or JAX suite (MaxText, MaxDiffusion), recording the image digest, Primus commit, and submodule pins with every result ([#1251](https://github.com/AMD-AGI/Primus/pull/1251)).
- **A preset `HIP_VISIBLE_DEVICES` is kept.** The runner used to overwrite it with `0..GPUS_PER_NODE-1`, so on a shared node a job could land on another user's GPU; it now keeps your selection and warns when its count differs from `GPUS_PER_NODE` ([#1237](https://github.com/AMD-AGI/Primus/pull/1237)).

#### `rocm/primus`: Megatron-LM and TorchTitan

##### Changes you might need to act on

- **Mock-data runs use the model's real vocabulary.** Megatron mock data used to size every model for a 131,072-token vocabulary; each model config now sets its real `vocab_size`, so embeddings, output layer, and logits have their true size. Mock-data throughput and memory are therefore not comparable with earlier releases ([#1249](https://github.com/AMD-AGI/Primus/pull/1249)).
- **Megatron-only example material moved under `examples/megatron/`.** For example `examples/deepseek-v4/` is now `examples/megatron/models/deepseek-v4/`, and `examples/moe_package/` is now `examples/megatron/guides/moe_package/`; `examples/mlperf/` and `examples/hardware_configs/` stay where they were. Update scripts that name the old paths ([#1130](https://github.com/AMD-AGI/Primus/pull/1130)).
- **Some environment switches are now config keys, and the old variables do nothing.** `PRIMUS_FUSED_QK_RMSNORM_ROPE` is replaced by `use_turbo_fused_qk_rmsnorm_rope` ([#1247](https://github.com/AMD-AGI/Primus/pull/1247)); `PRIMUS_TURBO_CROSS_ENTROPY` and `PRIMUS_TURBO_CE_OVERWRITE_INPUT` by `use_turbo_cross_entropy` and `turbo_ce_overwrite_input` ([#1245](https://github.com/AMD-AGI/Primus/pull/1245)); the MoE gather-quantization variables by `moe_permute_quant_fusion`, `moe_backward_permute_quant_fusion`, and `moe_skip_identity_sort` ([#1241](https://github.com/AMD-AGI/Primus/pull/1241)).
- **Transformer Engine fused cross entropy reuses the logits buffer by default** (`te_ce_overwrite_input: true`), so after the loss backward the logits tensor holds its gradient. Set it to `false` when the same logits feed anything else in the step, such as a distillation or auxiliary loss, metrics, or hooks ([#1287](https://github.com/AMD-AGI/Primus/pull/1287)).
- **TorchTitan uses a Triton fused AdamW by default** (`optimizer.use_triton_fused_adam: true`). Checkpoints stay interchangeable with `torch.optim.AdamW`; set the flag to `false` to go back to it. Reading `optimizer.state` directly between steps now shows stale `step` values ([#1233](https://github.com/AMD-AGI/Primus/pull/1233)).
- **Turbo grouped GEMM expects expandable segments.** Primus warns when `use_turbo_grouped_gemm` is on without `expandable_segments:True`, and a runner hook stops the launch when `expandable_segments:True` is requested but not in effect on the PyTorch build ([#1257](https://github.com/AMD-AGI/Primus/pull/1257)).

##### New features

- **GLM-5.3-Flash** (`model_type: glm5_next`): KDA linear attention, DSA sparse attention, and manifold-constrained hyper-connections with a 288-expert MoE, an MI355X BF16 recipe, and online loading of the released Hugging Face checkpoint for any TP / EP / PP layout ([#1230](https://github.com/AMD-AGI/Primus/pull/1230)). Packed sequences now run under context parallelism ([#1265](https://github.com/AMD-AGI/Primus/pull/1265)) and text-only checkpoint exports load ([#1254](https://github.com/AMD-AGI/Primus/pull/1254)). Training was validated on an 8-layer proxy; the full 45-layer model was checked forward-only against SGLang, and its DSA indexer is frozen.
- **ZAYA1-8B FP8 recipes** for MI300X, MI325X, and MI355X (`fp8: hybrid`, tensorwise scaling, accurate from a cold start) and an MI325X BF16 recipe ([#1269](https://github.com/AMD-AGI/Primus/pull/1269)); the MI355X micro-batch sizes now fill that GPU's memory ([#1279](https://github.com/AMD-AGI/Primus/pull/1279)).
- **HunyuanWorld-Mirror post-training**, stage 1 (geometry heads) and stage 2 (Gaussian head), with MI355X configs launched through `train posttrain`. The upstream trainer is the new `third_party/HunyuanWorld-Mirror-rocm` submodule; Primus applies ROCm fixes at runtime ([#1242](https://github.com/AMD-AGI/Primus/pull/1242)).
- **MiniMax-M3 on MegaMoE.** The fused MegaMoE expert layer accepts MiniMax-M3's `swigluoai` activation and matches the DeepEP path's loss ([#1243](https://github.com/AMD-AGI/Primus/pull/1243)).
- **Opt-in fusions:** Primus-Turbo fused cross entropy for TP1 training ([#1245](https://github.com/AMD-AGI/Primus/pull/1245)); FlyDSL Q/K RMSNorm + RoPE and residual RMSNorm + MXFP4 QKV fusions for GPT-OSS ([#1208](https://github.com/AMD-AGI/Primus/pull/1208)), with the fused Q/K RMSNorm + RoPE now also covering head dimension 128 ([#1247](https://github.com/AMD-AGI/Primus/pull/1247)); and gradient reduce-scatter on the GPU's copy engines (`MEGATRON_GRAD_REDUCE_BACKEND=rccl_sdma`, which needs an RCCL build with CE ReduceScatter) ([#1207](https://github.com/AMD-AGI/Primus/pull/1207)).
- **gfx1250 FP8 hybrid LoRA SFT proxies** for Llama-2-70B, Qwen2.5-72B, and Qwen3-235B-A22B on one GPU ([#1248](https://github.com/AMD-AGI/Primus/pull/1248)).

##### Performance

- **Optimizer and MoE kernel work, opt-in:** gradient clipping and BF16 Adam moments fused into the Adam update ([#1219](https://github.com/AMD-AGI/Primus/pull/1219)), fused MXFP4 weight de-oscillation ([#1222](https://github.com/AMD-AGI/Primus/pull/1222)), BF16 router backward GEMMs (`moe_router_bwd_bf16`, [#1240](https://github.com/AMD-AGI/Primus/pull/1240)), and MoE gathers folded into Primus-Turbo MXFP4 quantization ([#1241](https://github.com/AMD-AGI/Primus/pull/1241)).
- **Qwen3-30B-A3B FP8 on MI355X** moves to Primus-Turbo tensorwise FP8 with the Turbo grouped-MLP, activation, and permute fusions ([#1247](https://github.com/AMD-AGI/Primus/pull/1247)).
- **Tuned configs:** MI355X GPT-OSS-20B, DeepSeek-V2-Lite, Llama 70B, Qwen, Mixtral, and TorchTitan Llama recipes ([#1218](https://github.com/AMD-AGI/Primus/pull/1218), [#1252](https://github.com/AMD-AGI/Primus/pull/1252), [#1349](https://github.com/AMD-AGI/Primus/pull/1349)); MI300X GPT-OSS-20B and Llama 70B ([#1307](https://github.com/AMD-AGI/Primus/pull/1307), [#1332](https://github.com/AMD-AGI/Primus/pull/1332), [#1304](https://github.com/AMD-AGI/Primus/pull/1304)); MI325X Llama 70B and ZAYA1-8B ([#1318](https://github.com/AMD-AGI/Primus/pull/1318)). Two of these change more than speed: MI355X DeepSeek-V2-Lite BF16 now uses MLA, the model's real attention, and MI355X GPT-OSS-20B FP8 trains with global batch 96 instead of 80 ([#1252](https://github.com/AMD-AGI/Primus/pull/1252)).

##### Bug fixes

- **Stale expert weights with the fused grouped MLP.** With `turbo_fused_grouped_gemm` and `overlap_param_gather`, the fused op skipped the hooks that wait for the expert-weight all-gather, so whenever expert data parallelism exceeded one it read partly stale weights: no error and no NaN, just a drifting loss ([#1252](https://github.com/AMD-AGI/Primus/pull/1252)).
- **Forced "even" routing under DeepEP.** With DeepEP on, most routed slots received weight 0 and the MoE output collapsed toward the shared expert; the router now does the remap itself ([#1243](https://github.com/AMD-AGI/Primus/pull/1243)).
- **MoE recipes no longer force the DeepEP cheap fence.** v26.8 recipes set `PRIMUS_TURBO_DEEPEP_DISABLE_CHEAP_FENCE=0`, which could corrupt DeepEP dispatch-backward rows; the variable is removed from the 13 MI355X and MI325X recipes that set it ([#1236](https://github.com/AMD-AGI/Primus/pull/1236)).
- **MoE models no longer hang on hosts with an amdgpu DRM interface older than 3.64.** A runner hook detects such hosts and keeps HIP memory pools off virtual-memory mappings ([#1302](https://github.com/AMD-AGI/Primus/pull/1302)).
- **DeepSeek-V4 hyper-connections** contract on the same axis as the inference kernels; the old convention drifted from SGLang by more with every layer ([#1040](https://github.com/AMD-AGI/Primus/pull/1040)).
- **TorchTitan:** DeepSeek blocks are compiled inside their activation-checkpoint wrappers, so with full checkpointing the MoE block no longer runs eagerly ([#1320](https://github.com/AMD-AGI/Primus/pull/1320)); and the Primus-Turbo attention converter applies only when both `enable_primus_turbo` and `use_turbo_attention` are on, fixing a `TypeError` on the first forward otherwise ([#1234](https://github.com/AMD-AGI/Primus/pull/1234)).
- Smaller fixes: the Turbo FP8 weight cache is stored in the operator's padded layout ([#1333](https://github.com/AMD-AGI/Primus/pull/1333)), and `enable_turbo_attention_float8` no longer fails on its first call ([#1247](https://github.com/AMD-AGI/Primus/pull/1247)).

#### `rocm/jax-training:maxtext`: MaxText

- **The image ships Primus again.** `/workspace/Primus` is at `db1a4160`, the commit the image was built from; a `release/v26.9` checkout is still recommended—see [Primus source for v26.9](#primus-source-for-v269).
- **MaxText moves to `release/v26.9`** (`8d1d43c0`), carrying the same ROCm patches as v26.8 on newer upstream. Upstream drops the `retry_when_tokens_dropped` config key, so remove it from any local config, and renames the `cosmos3-*-reasoner` model configs to `weaver-max` / `weaver-mini` ([#1316](https://github.com/AMD-AGI/Primus/pull/1316)).
- **XLA autotuning defaults to level 3.** At Primus's previous default, level 4, the autotuner's correctness checks intermittently aborted compilation of the train step on GPU 0; level 3 keeps autotuning and drops only those checks. Set `XLA_GPU_AUTOTUNE_LEVEL=4` to restore the old default ([#1316](https://github.com/AMD-AGI/Primus/pull/1316)).
- **Transformer Engine's per-call `return_max_logit` warning is silenced.** It was printed on every backward attention call, per layer, per GPU, and per step; Primus now passes the same fallback value TE was using, so numerics are unchanged ([#1316](https://github.com/AMD-AGI/Primus/pull/1316)).
- **MaxText runs on real data no longer stop before the first step.** Grain data-loader workers read absl flags that Primus had left unparsed, and MaxText reported the error as a graceful stop: zero steps trained, exit status 0. Synthetic-data runs, including the benchmark configs, were not affected ([#1229](https://github.com/AMD-AGI/Primus/pull/1229)).
- **Recipe fixes:** the MI300X Wan2.1-1.3B and MI355X Mixtral-8x7B FP8 out-of-memory errors are fixed, and FLUX.1-dev is retuned on MI300X and MI355X ([#1338](https://github.com/AMD-AGI/Primus/pull/1338), [#1349](https://github.com/AMD-AGI/Primus/pull/1349)).
- **Primus Projection gains a MaxText/JAX backend** ([#1232](https://github.com/AMD-AGI/Primus/pull/1232)). Its benchmark path has so far been verified on CPU only.

### `rocm/primus:v26.9`

Megatron-LM, TorchTitan, and Megatron Bridge backends.

| | |
| --- | --- |
| Image ID | `cd678296ff5b` |
| Built | 2026-10-30 |
| Size | 60.5 GB |
| Manifest | `8c8b5b3d977cfd4f746ba6cdd96731a894995bc0` |
| Dockerfile | [`Dockerfile.primus-v26.9`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.primus-v26.9) |

| Software component | Version |
| ------------------ | ------- |
| ROCm | 10.2.0a20261020 |
| Python | 3.12.3 |
| PyTorch | 2.16.0a0+rocm10.2.0a20261020 |
| Transformer Engine | 2.20.0.dev0+023639b51 |
| Flash Attention | 2.8.4 |
| hipBLASLt | 1.5.0-cb261897 |
| Triton | 3.9.0+gitfc8d31a5.rocm10.2.0a20261020 |
| RCCL | 2.32.3 |
| torchvision | 0.30.0a0+rocm10.2.0a20261020 |
| torchaudio | 2.11.0a0+rocm10.2.0a20261020 |
| APEX | 1.16.0a0+rocm10.3.0a20261029 |
| AITER | 0.1.27 |
| Primus-Turbo | 0.6.1.dev4 |
| torchao | 0.15.0+gite9c7bead9 |
| FBGEMM | 2026.10.30 |
| mamba-ssm / causal-conv1d / grouped_gemm | 2.3.1 / 1.5.0.post8 / 1.1.4 |
| transformers / datasets | 5.10.0 / 5.0.1 |
| NumPy | 2.5.4 |

> **Both families run on ROCm nightlies this release, and not the same one.** `rocm/primus:v26.9` takes ROCm `10.2.0a20261020` from `nightly.repo.amd.com`, where v26.8 used the 10.1.0 release from `stable.repo.amd.com`; PyTorch, torchvision, and torchaudio are the matching pre-release builds from the nightly PyTorch index. `rocm/jax-training:maxtext-v26.9` takes ROCm `10.3.0a20261026`. hipBLASLt differs between the two images as a result; RCCL is 2.32.3 in both.

> **Transformer Engine is still built from source.** It comes from `ROCm/TransformerEngine` at `023639b5` (it reports `2.20.0.dev0+023639b51`). Flash Attention is unchanged: the `ROCm/flash-attention` fork at tag `v2.8.4.1-cktile`, reported as `2.8.4`.

> **The APEX row reads ahead of the image's ROCm.** The Dockerfile installs `apex` unpinned from the nightly PyTorch index, which resolved to `1.16.0a0+rocm10.3.0a20261029`, a build against a ROCm 10.3 nightly, on this ROCm 10.2 image.

### `rocm/jax-training:maxtext-v26.9`

MaxText (JAX) backend.

| | |
| --- | --- |
| Image ID | `2b6f7537faff` |
| Built | 2026-10-30 |
| Size | 50.0 GB |
| Manifest | `aa44dbf5a9a7edc0fc76694adc624023df6c50e7` |
| Dockerfile | [`Dockerfile.jax-v26.9`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.jax-v26.9) |

| Software component | Version |
| ------------------ | ------- |
| ROCm | 10.3.0a20261026 |
| Python | 3.12.3 |
| JAX / jaxlib | 0.12.0 |
| jax-rocm10-pjrt / jax-rocm10-plugin | 0.12.0+rocm10.3.0a20261026 |
| Transformer Engine | 2.19.0.dev0+rocm10.2.0a20261002.bfe94fb |
| hipBLASLt | 1.5.0-565c4c74 |
| RCCL | 2.32.3 |
| Flax | 0.12.10 |
| TensorFlow | 2.21.0 |
| Optax / Orbax / Grain / tensorstore | 0.2.8 / 0.12.8 / 0.2.18 / 0.1.86 |
| MaxText | 8d1d43c0 |
| transformers / datasets | 4.57.3 / 4.8.5 |
| NumPy | 2.5.4 |

> **`rocm/jax-training:maxtext-v26.9` contains Primus again.** v26.8 shipped without it; this image has `/workspace/Primus` at `db1a4160`, the commit both images were built from, next to MaxText at `/workspace/maxtext` (`8d1d43c0`) and MaxDiffusion at `/workspace/maxdiffusion` (`68e06965`). A `release/v26.9` checkout is still the recommended way to run it—see [Primus source for v26.9](#primus-source-for-v269).

> **Transformer Engine is a development build against an older nightly.** TE `2.19.0.dev0` comes from the ROCm frameworks staging index and is tagged `rocm10.2.0a20261002`, while the image's ROCm and its JAX plugin pair are `10.3.0a20261026`.

> **Note:** `transformers` is 4.57.3 in the MaxText image because the published tag includes the MaxDiffusion stage, which pins transformers back to 4.x for Flax CLIP / T5. The build-time manifest records 5.17.0, captured before that stage runs; 4.57.3 is what you actually get (`huggingface-hub` 0.36.2 and `tokenizers` 0.22.2 move back with it). The PyTorch image is on 5.10.0.

> **Primus enables Shardy by default** (`shardy: true` in its MaxText module config). Leave it on. See the [Shardy guide for JAX users](https://openxla.org/shardy/getting_started_jax).

### Primus source for v26.9

Use the **`release/v26.9`** branch for both images:

```bash
git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
cd Primus
git checkout release/v26.9
git submodule update --init --recursive
```

| | |
| --- | --- |
| Build commit | `db1a4160` (2026-10-30), on `release/v26.9` |
| Branch tip | `93dd9201` (2026-10-31) |
| Megatron-LM | `d3528a21` |
| TorchTitan | `73a0e697` |
| Megatron Bridge | `9577b128` |
| MaxText | `8d1d43c0` |
| Emerging-Optimizers | `93d9eb3a` |
| HummingbirdXT | `ed7b7bd0` |
| HunyuanWorld-Mirror | `c61300e4` |

MaxText moved to `release/v26.9` and HunyuanWorld-Mirror (`third_party/HunyuanWorld-Mirror-rocm`) is new since v26.8; Megatron-LM, TorchTitan, Megatron Bridge, Emerging-Optimizers, and HummingbirdXT are on the same commits.

> **Use a `release/v26.9` checkout rather than anything baked into the images.**
>
> - `rocm/primus:v26.9` and `rocm/jax-training:maxtext-v26.9` were both built from `db1a4160`, and both carry that commit at `/workspace/Primus`.
> - `release/v26.9` has moved since the build: it is now at `93dd9201` (2026-10-31), which adds MI325X GPT-OSS-20B and ZAYA1-8B recipe tuning ([#1355](https://github.com/AMD-AGI/Primus/pull/1355)). The branch checkout includes it; the in-image copy does not.
> - The MaxText image's `/workspace/maxtext` (`8d1d43c0`) matches the branch's `third_party/maxtext`.

### Changes since v26.8

`rocm/primus`:

| Component | v26.8 | v26.9 |
| --------- | ----- | ----- |
| ROCm | 10.1.0 | 10.2.0a20261020 |
| PyTorch | 2.14.0+rocm10.1.0 | 2.16.0a0+rocm10.2.0a20261020 |
| Transformer Engine | 2.17.1+130099ce4 | 2.20.0.dev0+023639b51 |
| hipBLASLt | 1.4.1-39d8d603 | 1.5.0-cb261897 |
| Triton | 3.8.0+git669b31ac.rocm10.1.0 | 3.9.0+gitfc8d31a5.rocm10.2.0a20261020 |
| RCCL | 2.30.7 | 2.32.3 |
| torchvision | 0.29.0a0+rocm10.1.0 | 0.30.0a0+rocm10.2.0a20261020 |
| torchaudio | 2.11.0+rocm10.1.0 | 2.11.0a0+rocm10.2.0a20261020 |
| APEX | 1.14.0+rocm10.1.0 | 1.16.0a0+rocm10.3.0a20261029 |
| AITER | 0.1.22.post1 | 0.1.27 |
| Primus-Turbo | 0.5.1.dev7 | 0.6.1.dev4 |
| FBGEMM | 2026.10.8 | 2026.10.30 |
| transformers / datasets | 5.10.0 / 3.6.0 | 5.10.0 / 5.0.1 |
| NumPy | 2.5.3 | 2.5.4 |
| Image size | 56.4 GB | 60.5 GB |

`rocm/jax-training:maxtext`:

| Component | v26.8 | v26.9 |
| --------- | ----- | ----- |
| ROCm | 10.2.0a20260923 | 10.3.0a20261026 |
| JAX / jaxlib | 0.11.1 | 0.12.0 |
| jax-rocm10-pjrt / jax-rocm10-plugin | 0.11.1+rocm10.2.0a20260923 | 0.12.0+rocm10.3.0a20261026 |
| Transformer Engine | 2.18.0.dev0+rocm10.2.0a20260929.03afd8f | 2.19.0.dev0+rocm10.2.0a20261002.bfe94fb |
| hipBLASLt | 1.5.0-9bb8b541 | 1.5.0-565c4c74 |
| RCCL | 2.31.2 | 2.32.3 |
| Flax | 0.12.9 | 0.12.10 |
| Optax / Orbax / Grain / tensorstore | 0.2.8 / 0.12.6 / 0.2.18 / 0.1.85 | 0.2.8 / 0.12.8 / 0.2.18 / 0.1.86 |
| MaxText | 07c240fa | 8d1d43c0 |
| NumPy | 2.5.3 | 2.5.4 |
| Image size | 43.9 GB | 50.0 GB |

---

## Earlier releases

Headline versions only. Read [the in-image manifest](#verifying-the-stack-in-an-image) for the full stack of any image below — except `v26.2` and `v26.1`, which predate the manifest (use `pip list` there).

The three MaxText v26.3.x images ship an identical software stack; they differ only in MaxText and Primus content.

| Image | Python | ROCm | Framework | Transformer Engine | RCCL |
| ----- | ------ | ---- | --------- | ------------------ | ---- |
| `rocm/primus:v26.8` | 3.12.3 | 10.1.0 | PyTorch 2.14.0+rocm10.1.0 | 2.17.1+130099ce4 | 2.30.7 |
| `rocm/primus:v26.7` | 3.12.3 | 10.0.0 | PyTorch 2.12.0+rocm10.0.0 | 2.17.0+rocm10.0.0 | 2.30.4 |
| `rocm/primus:v26.6` | 3.12.3 | 7.15.0 | PyTorch 2.12.0+rocm7.15.0a20260727 | 2.17.0+rocm7.15.0a20260727.e028a6c | 2.30.4 |
| `rocm/primus:v26.5` | 3.12.3 | 7.15.0 | PyTorch 2.12.0+rocm7.15.0a20260720 | 2.15.0.dev0+rocm7.15.0a20260716.a07e607 | 2.30.4 |
| `rocm/primus:v26.4` | 3.12.3 | 7.14.0 | PyTorch 2.12.0+rocm7.14.0a20260608 | 2.14.0.dev0+e6ede467 | 2.29.7 |
| `rocm/primus:v26.3` | 3.12.3 | 7.2.1 | PyTorch 2.10.0+git94c6e04 | 2.12.0.dev0+40434cf6 | 2.27.7 |
| `rocm/primus:v26.2` | 3.12.3 | 7.2.0 | PyTorch 2.10.0a0+git449b176 | 2.8.0.dev0+51f74fa7 | 2.27.7 |
| `rocm/primus:v26.1` | 3.10.12 | 7.1.0 | PyTorch 2.10.0.dev20251112+rocm7.1 | 2.6.0.dev0+f141f34b | 2.27.7 |
| `rocm/jax-training:maxtext-v26.8` | 3.12.3 | 10.2.0a20260923 | JAX 0.11.1 | 2.18.0.dev0+rocm10.2.0a20260929.03afd8f | 2.31.2 |
| `rocm/jax-training:maxtext-v26.7` | 3.12.3 | 10.0.0 | JAX 0.11.0 | 2.17.0+rocm10.0.0 | 2.30.4 |
| `rocm/jax-training:maxtext-v26.6` | 3.12.3 | 7.14.0 | JAX 0.11.0 | 2.17.0+rocm7.14.0.50a84ad | 2.30.4 |
| `rocm/jax-training:maxtext-v26.5` | 3.12.3 | 7.14.0 | JAX 0.10.0 | 2.15.0.dev0+rocm7.15.0a20260707.72d01a0 | 2.30.4 |
| `rocm/jax-training:maxtext-v26.4` | 3.12.3 | 7.14.0 | JAX 0.9.1 | 2.12.0.dev0+635d7c08 | 2.28.9 |
| `rocm/jax-training:maxtext-v26.3.2` | 3.12.3 | 7.2.1 | JAX 0.8.2 | 2.8.0.dev0+9b312832 | 2.27.7 |
| `rocm/jax-training:maxtext-v26.3.1` | 3.12.3 | 7.2.1 | JAX 0.8.2 | 2.8.0.dev0+9b312832 | 2.27.7 |
| `rocm/jax-training:maxtext-v26.3` | 3.12.3 | 7.2.1 | JAX 0.8.2 | 2.8.0.dev0+9b312832 | 2.27.7 |
| `rocm/jax-training:maxtext-v26.2` | 3.12.3 | 7.1.1 | JAX 0.8.2 | 2.8.0.dev0+aec00a7f | 2.27.7 |

---

## Verifying the stack in an image

Images from v26.3 onward ship a manifest at `/workspace/.manifest/` recording exactly what was installed at build time:

| File | Contents |
| ---- | -------- |
| `requirements.txt` | full `pip list` |
| `dpkg-list.txt` | full `dpkg -l` |
| `env.txt` | every environment variable baked into the image |
| `training_docker_version` | the build's commit tag |
| `docker-build-recipe.txt` | the Dockerfile the image was built from (named `Dockerfile` in `rocm/primus` images before v26.8 and in `rocm/jax-training:maxtext` images before v26.6) |

```bash
docker run --rm --entrypoint bash rocm/primus:v26.9 -c 'cat /workspace/.manifest/requirements.txt'
```

Native library versions are not pip packages; read them from the ROCm headers:

```bash
docker run --rm --entrypoint bash rocm/primus:v26.9 -c '
  grep -E "HIPBLASLT_VERSION_(MAJOR|MINOR|PATCH|TWEAK)" $(find $ROCM_PATH /opt/rocm -name hipblaslt-version.h 2>/dev/null | head -1)
  grep -E "define NCCL_(MAJOR|MINOR|PATCH)"              $(find $ROCM_PATH /opt/rocm -name rccl.h            2>/dev/null | head -1)'
```

Images older than v26.3 predate the manifest; query them with `pip list` directly.

---

## Related documentation

- [Installation and setup](./installation.md)
- [Quickstart](./quickstart.md)
- [Megatron-LM training performance validation](../02-user-guide/megatron-lm-training.md)
- [TorchTitan training performance validation](../02-user-guide/torchtitan-training.md)
- [JAX MaxText training performance validation](../02-user-guide/jax-maxtext-training.md)
