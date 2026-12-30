# Model support matrix

This document summarizes which model families Primus targets per backend and lists representative checked-in model presets and example experiment YAML under the repository. It distinguishes **curated examples** from **theoretical** support (a preset or upstream stack may exist without a matching `examples/` entry). Use the filesystem under `primus/configs/models/` and `examples/*/configs/` as the authoritative live inventory.

For how to add presets, see [Adding model configurations](./adding-models.md). Backend parameter references: [Megatron](../03-configuration-reference/megatron-parameters.md), [TorchTitan](../03-configuration-reference/torchtitan-parameters.md), [MaxText](../03-configuration-reference/maxtext-parameters.md), [Megatron Bridge](../03-configuration-reference/megatron-bridge-parameters.md).

---

## Overview: Supported model families (high level)

The following aligns with the backend overview and the configs present in this tree.

| Backend | Model families (documentation / stack scope) |
| ------- | ---------------------------------------------- |
| **Megatron-LM** | LLaMA2 / LLaMA3 / LLaMA3.1 / LLaMA3.3 / LLaMA4 (sizes from small to 405B+), DeepSeek-V2 (including lite), DeepSeek-V3, and DeepSeek-V4 (flash / pro—from v26.7 also on `gfx942` with context parallelism at 128k, and packed-sequence THD SFT; see [`examples/megatron/models/deepseek-v4`](https://github.com/AMD-AGI/Primus/tree/main/examples/megatron/models/deepseek-v4)), Mixtral MoE and large MoE recipe YAML, Qwen2.5 and Qwen3 (dense and MoE), Grok, GPT-OSS (20B / 120B), GLM (including GLM-5.3-Flash, from v26.9), Inkling (Inkling-Small and Inkling text backbones, from v26.10), Kimi K2, LFM2, MiniMax (M2.5, the M3 text tower, and M3.1-Flash, from v26.10), Mistral Large 4 (1T-A52B text decoder; not yet in a release), Muse Spark Open 816B-A42B (text decoder, from v26.11), ZAYA1-8B (from v26.8), Zebra LLaMA (including GDN and KDA linear-attention variants), HyLo-distilled 1B hybrid students (from v26.11; see [HyLo native training](../04-technical-guides/hybrid-models/hylo-native-training.md)), Mamba, and generic `language_model.yaml` bases. |
| **TorchTitan** | LLaMA3 family (including 3.1), LLaMA4 examples, DeepSeek-V3 examples, and Qwen3 examples including 0.6B, 1.7B, 4B, 8B, 14B, and 32B variants where present. Additional presets exist under `primus/configs/models/torchtitan/` without being exhaustively listed here. |
| **MaxText (JAX)** | LLaMA2 / LLaMA3 / LLaMA3.1 / LLaMA3.3, DeepSeek-V2 16B, Gemma4 26B / 31B, Mixtral-8x7B / 8x22B, Grok1, Qwen3 14B / 30B-A3B / 235B-A22B (per presets and examples; dropless MoE recipes on the Primus-Turbo grouped GEMM for DeepSeek-V2 16B, Gemma4 26B and Qwen3 30B-A3B, from v26.10; Primus-Turbo DeepEP expert-parallel recipes for DeepSeek-V2 16B, Gemma4 26B, Mixtral-8x7B / 8x22B and Qwen3 30B-A3B on MI355X, and for Qwen3 235B-A22B on 2 and 4 MI325X nodes, from v26.11; see [DeepEP for JAX MaxText](../04-technical-guides/jax-maxtext-deepep.md)). Broader coverage may exist in upstream MaxText; see [MaxText](https://github.com/AI-Hypercomputer/maxtext). |
| **Megatron Bridge** | Qwen3 pretraining and post-training examples, plus post-training examples for Zebra LLaMA and Mamba where present. LLaMA 3.1 70B Bridge examples appear under MI355X. |
| **Diffusion** | Flux.1 (`schnell` / `dev`) text-to-image and Wan 2.1 / 2.2 text- and image-to-video presets under `primus/configs/models/diffusion/`, with examples under `examples/diffusion/configs/` and `examples/megatron/configs/*/diffusion/`. The AMDiffusionBenchmark workloads (FLUX.1-dev, SDXL, Mochi-1, HunyuanVideo, and Wan 2.1 image-to-video) run on this backend from `examples/diffusion/configs/<GPU>/benchmark_*-posttrain.yaml` on MI300X, MI325X, and MI355X, from v26.10; Mochi-1 is no longer on Hugging Face, so its example cannot download the model, and `tools/perf` no longer lists it (from v26.11, [#1662](https://github.com/AMD-AGI/Primus/pull/1662)). WAN 2.1 / 2.2 video DiT training on Megatron-Core, from v26.10, uses the presets under `primus/configs/models/megatron/diffusion/` and three MI355X WAN 2.1 text-to-video 1.3B recipes under `examples/megatron/configs/MI355X/diffusion/`; it was not covered by the v26.10 QA. See [Diffusion models](../04-technical-guides/diffusion-models/README.md). |
| **Recommendation** | DLRMv4: the HSTU ranker on yambda-5b, MLPerf Training `dlrmv4` (`model_family: dlrm_v4`, preset `primus/configs/models/recommendation/dlrm_v4_hstu_yambda_5b.yaml`). The trainer (`generative_recommenders`, FP8 with Triton / FlyDSL / HIP kernels, gfx950) is in-tree under `primus/backends/recommendation/dlrm_v4/src/`; MI355X recipe in [`examples/mlperf/dlrm_v4`](../../examples/mlperf/dlrm_v4/README.md). Throughput configs on synthetic data (`synthetic_data: true`, no dataset download) are under `examples/recommendation/configs/`: BF16 for MI300X, MI325X, and MI355X, and FP8 for MI355X. See [Recommendation models](../04-technical-guides/recommendation/README.md). |
| **World Mirror** | HunyuanWorld-Mirror geometry training and Gaussian-head post-training, with two backends. Both stages use `train posttrain`, and stage 2 loads the stage-1 checkpoint and freezes the backbone while training the Gaussian head. **Native** (`framework: vision`): the Primus vision trainer with the model ported into the vision package. Stage 1 trains the geometry heads from VGGT weights renamed with `examples/vision/convert_vggt_to_worldmirror.py` (the paper recipe), or from the public Hugging Face WorldMirror weights when `PRETRAINED_PATH` is unset. Examples live under `examples/vision/configs/MI355X/`. **Official trainer** (`framework: worldmirror`): the upstream Lightning and Hydra trainer. The model checkout is the unmodified submodule `third_party/HunyuanWorld-Mirror-rocm`, tracking `main` from [HunyuanWorld-Mirror](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror). Stage 1 starts from the public Hugging Face weights. The official stage configs, the Hypersim-only configs, aiter attention, the float32 raster cast, and the depth-mask fix live in Primus and are applied in memory. Examples live under `examples/worldmirror/configs/MI355X/`. |
| **Vision** | Primus-owned multi-view trainer (`framework: vision`) with VGGT and HunyuanWorld-Mirror stage 1 and stage 2. The loop is DDP or FSDP2. VGGT and WorldMirror source live in the vision package, and there is no runtime checkout. Presets live under `primus/configs/models/vision/` and MI355X examples under `examples/vision/configs/MI355X/`. Stage 2's gsplat is built by the vision install hook when `VISION_BUILD_GSPLAT=1`: gsplat v1.5.3 in a temporary copy, the ROCm patch, then GLM. |
| **AutoModel** | Flux.1 (`dev` / `schnell`) text-to-image, Wan 2.2 T2V A14B text-to-video, and Ideogram-4 text-to-image, trained through [AutoModel](https://github.com/NVIDIA-NeMo/Automodel)'s diffusion recipe, with Megatron-FSDP, context parallelism, and Primus-Turbo attention (from v26.10; not covered by the v26.10 QA). From v26.11, FLUX.1-schnell 256×256 recipes in BF16 and FP8 (on an encoded cache or on synthetic data) and Wan 2.1 T2V 14B and Wan 2.2 T2V A14B 480p recipes in BF16 and FP8 on synthetic data, with Wan 2.1 1.3B and 14B presets; the v26.11 QA covered the FLUX.1-schnell 256×256, Wan 2.1 T2V 14B 480p, and Wan 2.2 T2V A14B 480p recipes in BF16 and FP8. FLUX.3 Image Klein base (from v26.11; not covered by the v26.11 QA) and Qwen-Image-2.1 text-to-image pretraining on synthetic data, FSDP2 only. Presets under `primus/configs/models/automodel/`, MI355X examples under `examples/automodel/configs/MI355X/diffusion/`. See [AutoModel examples](../../examples/automodel/README.md). |
| **HummingbirdXT** | Registered backend with a post-training trainer and one checked-in example; user-facing support level still needs maintainer confirmation. |

**Interpretation:** “Supported” in upstream code can exceed what this repository ships as YAML. Rows below reference representative files that exist under `primus/configs/models/` and `examples/`; they should not be treated as a complete generated inventory.

---

## Megatron model configs

Model presets live in `primus/configs/models/megatron/`. Example experiments that reference those presets appear under `examples/megatron/configs/MI300X/`, `MI325X/`, `MI355X/`, and `MI455X/`.

For **TorchTitan**, the MI300X, MI325X, and MI355X example directories carry the same model set (25 configs each). For **Megatron**, MI300X has 100 example configs and MI325X 77: MI325X has everything MI300X has except the pure GDN/KDA and the GDN/KDA/300M Zebra LLaMA hybrid recipes, `qwen3_5_35B_A3B` (BF16 and FP8), `muse_Spark_Open_816B_A42B` (BF16 pretrain), the 13 HyLo distillation recipes (`hylo_*`, from v26.11), and the MoE token-dedup variant `qwen3_30B_A3B-BF16-pretrain-token_dedup`, and adds the 4-node and 8-node ZAYA1-8B recipes (from v26.11). **MI355X** has 147, adding models such as `glm5`, `glm5_3_flash`, `gpt_oss_120B`, `inkling_*` (from v26.10), `kimi_k2`, `lfm2_8B_A1B`, `minimax_m2.5`, `minimax_m3`, and `muse_Spark_Open_816B_A42B` (BF16 pretrain and SFT). From v26.11, MI355X also has MegaUlysses context-parallel examples (`qwen3_30B_A3B-BF16-cp4-mega-ulysses-pretrain.yaml` and the 4-layer `deepseek_v3_4layer` / `kimi_k2_4layer` CP8 proxies), a 64-GPU GPT-OSS 120B FP8 benchmark config with the pipeline prefetches on (`gpt_oss_120B-FP8-tensorwise-64gpu-benchmark.yaml`), and the 4-node and 8-node ZAYA1-8B recipes; none of them was covered by the v26.11 QA. **gfx1250** (`examples/megatron/configs/MI455X/`) has 22 files: seven single-GPU LoRA-SFT configs (the BF16 recipes, plus FP8 hybrid proxies for Llama-2-70B, Qwen2.5-72B, and Qwen3-235B-A22B added in v26.9), 14 pretraining configs, for the DeepSeek-V3 proxy (BF16 and MXFP8), GPT-OSS 20B / 120B, Llama-3.1-8B, MiniMax-M3 and M3.1-Flash (BF16, and MXFP8 for M3.1-Flash), a Kimi K3.1 Pro 4-layer proxy (BF16 and MXFP8), and Muse Spark proxies (BF16 on one and on four GPUs, FP8, and MXFP8), and one Transformer Engine precision file that the Muse Spark FP8 proxy loads, which is not an experiment config. Each row's SKU list in the following table reflects exactly which SKUs ship a curated example (see, for example, `qwen3_5_35B_A3B`, which is MI300X/MI355X only).

| Model name (file) | Preset path | Role | Example experiment dirs | Precision in examples |
| ----------------- | ----------- | ---- | ----------------------- | ---------------------- |
| `deepseek_v2.yaml` | `primus/configs/models/megatron/deepseek_v2.yaml` | Dense model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `deepseek_v2_base.yaml` | `primus/configs/models/megatron/deepseek_v2_base.yaml` | Base fragment (`extends` only) | — | — |
| `deepseek_v2_lite.yaml` | `primus/configs/models/megatron/deepseek_v2_lite.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `deepseek_v3.yaml` | `primus/configs/models/megatron/deepseek_v3.yaml` | MoE model preset | MI300X, MI325X, MI355X, gfx1250 | BF16, FP8 (MXFP8 on gfx1250) |
| `deepseek_v3_base.yaml` | `primus/configs/models/megatron/deepseek_v3_base.yaml` | Base fragment | — | — |
| `deepseek_v4_flash.yaml` | `primus/configs/models/megatron/deepseek_v4_flash.yaml` | MoE model preset | MI355X (pretrain BF16/FP8, plus a 4-layer BF16 SFT) | BF16, FP8 |
| `deepseek_v4_pro.yaml` | `primus/configs/models/megatron/deepseek_v4_pro.yaml` | MoE model preset | No curated example in this repo | — |
| `deepseek_v4_base.yaml` | `primus/configs/models/megatron/deepseek_v4_base.yaml` | Base fragment | — | — |
| `glm4_7.yaml` | `primus/configs/models/megatron/glm4_7.yaml` | Model preset | No curated example in this repo | — |
| `glm5.yaml` | `primus/configs/models/megatron/glm5.yaml` | Model preset | MI355X | BF16, FP8 |
| `glm5_3_flash.yaml` | `primus/configs/models/megatron/glm5_3_flash.yaml` | Hybrid MoE preset (GLM-5.3-Flash, 45 layers, KDA + DSA with mHC) | MI355X | BF16 |
| `glm5_3_flash_8L.yaml` | `primus/configs/models/megatron/glm5_3_flash_8L.yaml` | First 8 layers of GLM-5.3-Flash, for smoke tests | MI355X (`PRIMUS_MODEL=glm5_3_flash_8L`) | BF16 |
| `glm5_next_base.yaml` | `primus/configs/models/megatron/glm5_next_base.yaml` | Base fragment | — | — |
| `gpt_oss_20B.yaml` | `primus/configs/models/megatron/gpt_oss_20B.yaml` | Model preset | MI300X, MI325X, MI355X, gfx1250 | BF16, FP8 (BF16 only on gfx1250) |
| `gpt_oss_120B.yaml` | `primus/configs/models/megatron/gpt_oss_120B.yaml` | Model preset | MI355X, gfx1250 | BF16, FP8 (BF16 only on gfx1250) |
| `grok1.yaml` | `primus/configs/models/megatron/grok1.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `grok2.yaml` | `primus/configs/models/megatron/grok2.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `grok_base.yaml` | `primus/configs/models/megatron/grok_base.yaml` | Base fragment | — | — |
| `hybrid_model_base.yaml` | `primus/configs/models/megatron/hybrid_model_base.yaml` | Base fragment | — | — |
| `hylo_gdn_1B_hybrid.yaml` | `primus/configs/models/megatron/hylo_gdn_1B_hybrid.yaml` | HyLo 1B hybrid student (4MLA12GDN topology; the all-MLA and all-GDN recipes override the pattern) | MI300X (from v26.11) | BF16 |
| `hylo_m2_1B_hybrid.yaml` | `primus/configs/models/megatron/hylo_m2_1B_hybrid.yaml` | HyLo 1B all-Mamba-2 student | MI300X (from v26.11) | BF16 |
| `inkling_base.yaml` | `primus/configs/models/megatron/inkling_base.yaml` | Base fragment | — | — |
| `inkling_small.yaml` | `primus/configs/models/megatron/inkling_small.yaml` | MoE model preset (Inkling-Small, 42 layers) | MI355X (4 nodes) | BF16, FP8 |
| `inkling_small_12L.yaml` | `primus/configs/models/megatron/inkling_small_12L.yaml` | Inkling-Small depth proxy | MI355X | BF16 |
| `inkling_small_tiny.yaml` | `primus/configs/models/megatron/inkling_small_tiny.yaml` | 2-layer preset for unit tests | No curated example in this repo | — |
| `inkling_large.yaml` | `primus/configs/models/megatron/inkling_large.yaml` | MoE model preset (Inkling, 66 layers) | MI355X (16 nodes) | BF16, FP8 |
| `inkling_large_20L.yaml` | `primus/configs/models/megatron/inkling_large_20L.yaml` | 20-layer Inkling proxy | MI355X (4 nodes) | BF16 |
| `inkling_large_6L.yaml` | `primus/configs/models/megatron/inkling_large_6L.yaml` | 6-layer Inkling proxy at released widths | MI355X (one node; BF16 also with asynchronous checkpointing) | BF16, FP8 |
| `kimi_k2.yaml` | `primus/configs/models/megatron/kimi_k2.yaml` | MoE model preset | MI355X | BF16, FP8 |
| `kimi_k3.1_pro_4L.yaml` | `primus/configs/models/megatron/kimi_k3.1_pro_4L.yaml` | 4-layer proxy (`extends` `kimi_k3.1_pro.yaml`) | gfx1250 | BF16, MXFP8 |
| `language_model.yaml` | `primus/configs/models/megatron/language_model.yaml` | Generic Megatron LM defaults | Used via `extends` | — |
| `lfm2_8B_A1B.yaml` | `primus/configs/models/megatron/lfm2_8B_A1B.yaml` | MoE model preset | MI355X | BF16, FP8 |
| `lfm_base.yaml` | `primus/configs/models/megatron/lfm_base.yaml` | Base fragment | — | — |
| `llama2_7B.yaml` | `primus/configs/models/megatron/llama2_7B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama2_13B.yaml` | `primus/configs/models/megatron/llama2_13B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama2_70B.yaml` | `primus/configs/models/megatron/llama2_70B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama2_70B_4layer_proxy.yaml` | `primus/configs/models/megatron/llama2_70B_4layer_proxy.yaml` | 4-layer single-GPU proxy | gfx1250 (LoRA SFT) | BF16, FP8 |
| `llama2_base.yaml` | `primus/configs/models/megatron/llama2_base.yaml` | Base fragment | — | — |
| `llama_base.yaml` | `primus/configs/models/megatron/llama_base.yaml` | Base fragment | — | — |
| `llama3_8B.yaml` | `primus/configs/models/megatron/llama3_8B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama3_70B.yaml` | `primus/configs/models/megatron/llama3_70B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama3_base.yaml` | `primus/configs/models/megatron/llama3_base.yaml` | Base fragment | — | — |
| `llama3.1_8B.yaml` | `primus/configs/models/megatron/llama3.1_8B.yaml` | Model preset | MI300X, MI325X, MI355X, gfx1250 | BF16, FP8 (BF16 only on gfx1250) |
| `llama3.1_70B.yaml` | `primus/configs/models/megatron/llama3.1_70B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama3.1_405B.yaml` | `primus/configs/models/megatron/llama3.1_405B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama3.2_1B.yaml` | `primus/configs/models/megatron/llama3.2_1B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama3.2_1B_hf.yaml` | `primus/configs/models/megatron/llama3.2_1B_hf.yaml` | Hugging Face-tokenizer variant for native SFT | gfx1250 (LoRA SFT) | BF16 |
| `llama3.2_3B.yaml` | `primus/configs/models/megatron/llama3.2_3B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama3.3_70B.yaml` | `primus/configs/models/megatron/llama3.3_70B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama4_17B128E.yaml` | `primus/configs/models/megatron/llama4_17B128E.yaml` | MoE model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama4_17B16E.yaml` | `primus/configs/models/megatron/llama4_17B16E.yaml` | MoE model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `llama4_base.yaml` | `primus/configs/models/megatron/llama4_base.yaml` | Base fragment | — | — |
| `mamba_370M.yaml` | `primus/configs/models/megatron/mamba_370M.yaml` | Model preset | MI300X, MI325X, MI355X | Set in experiment overrides |
| `mamba_base.yaml` | `primus/configs/models/megatron/mamba_base.yaml` | Base fragment | — | — |
| `minimax_m2.5.yaml` | `primus/configs/models/megatron/minimax_m2.5.yaml` | MoE model preset | MI355X | BF16, FP8 |
| `minimax_m3.yaml` | `primus/configs/models/megatron/minimax_m3.yaml` | MoE model preset | MI355X, gfx1250 | BF16, FP8 (BF16 only on gfx1250) |
| `minimax_m3.1_flash.yaml` | `primus/configs/models/megatron/minimax_m3.1_flash.yaml` | MoE model preset (`extends` `minimax_m3.yaml`) | MI355X, gfx1250 | BF16, FP8 (BF16 and MXFP8 on gfx1250) |
| `mistral_Large_4_1T_A52B.yaml` | `primus/configs/models/megatron/mistral_Large_4_1T_A52B.yaml` | MoE model preset (text decoder) | MI300X, MI325X, MI355X (unvalidated on MI300X and MI325X; no full-scale layout measured on any SKU; see note) | BF16 |
| `mistral_large4_base.yaml` | `primus/configs/models/megatron/mistral_large4_base.yaml` | Base fragment | — | — |
| `mixtral_8x7B_v0.1.yaml` | `primus/configs/models/megatron/mixtral_8x7B_v0.1.yaml` | MoE model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `mixtral_8x22B_v0.1.yaml` | `primus/configs/models/megatron/mixtral_8x22B_v0.1.yaml` | MoE model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `mixtral_base.yaml` | `primus/configs/models/megatron/mixtral_base.yaml` | Base fragment | — | — |
| `moe_515B.yaml` | `primus/configs/models/megatron/moe_515B.yaml` | Large MoE template | No curated example in this repo | — |
| `moe_1T.yaml` | `primus/configs/models/megatron/moe_1T.yaml` | Large MoE template | No curated example in this repo | — |
| `moe_2T.yaml` | `primus/configs/models/megatron/moe_2T.yaml` | Large MoE template | No curated example in this repo | — |
| `moe_4T.yaml` | `primus/configs/models/megatron/moe_4T.yaml` | Large MoE template | No curated example in this repo | — |
| `moe_proxy_single_node.yaml` | `primus/configs/models/megatron/moe_proxy_single_node.yaml` | MoE proxy / test template | No curated example in this repo | — |
| `muse_Spark_Open_816B_A42B.yaml` | `primus/configs/models/megatron/muse_Spark_Open_816B_A42B.yaml` | MoE model preset (`model_type: muse_spark`: text decoder; frozen vision tower with `muse_spark_vision: true`) | MI300X, MI355X, gfx1250 | BF16 (FP8 and MXFP8 on gfx1250) |
| `muse_spark/muse_spark_base.yaml` | `primus/configs/models/megatron/muse_spark/muse_spark_base.yaml` | Base fragment | — | — |
| `primus_megatron_model.yaml` | `primus/configs/models/megatron/primus_megatron_model.yaml` | Primus Megatron root defaults | Used via `extends` | — |
| `qwen2.5_3B.yaml` | `primus/configs/models/megatron/qwen2.5_3B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen2.5_7B.yaml` | `primus/configs/models/megatron/qwen2.5_7B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen2.5_14B.yaml` | `primus/configs/models/megatron/qwen2.5_14B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen2.5_32B.yaml` | `primus/configs/models/megatron/qwen2.5_32B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen2.5_72B.yaml` | `primus/configs/models/megatron/qwen2.5_72B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 (MXFP4 on MI355X) |
| `qwen2.5_72B_4layer_proxy.yaml` | `primus/configs/models/megatron/qwen2.5_72B_4layer_proxy.yaml` | 4-layer single-GPU proxy | gfx1250 (LoRA SFT) | BF16, FP8 |
| `qwen2.5_base.yaml` | `primus/configs/models/megatron/qwen2.5_base.yaml` | Base fragment | — | — |
| `qwen3_4B.yaml` | `primus/configs/models/megatron/qwen3_4B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen3_8B.yaml` | `primus/configs/models/megatron/qwen3_8B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen3_14B.yaml` | `primus/configs/models/megatron/qwen3_14B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen3_32B.yaml` | `primus/configs/models/megatron/qwen3_32B.yaml` | Model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen3_30B_A3B.yaml` | `primus/configs/models/megatron/qwen3_30B_A3B.yaml` | MoE model preset | MI300X, MI325X, MI355X | BF16, FP8 (MXFP4 on MI355X) |
| `qwen3_5_35B_A3B.yaml` | `primus/configs/models/megatron/qwen3_5_35B_A3B.yaml` | MoE model preset | MI300X, MI355X | BF16, FP8 |
| `qwen3_235B_A22B.yaml` | `primus/configs/models/megatron/qwen3_235B_A22B.yaml` | MoE model preset | MI300X, MI325X, MI355X | BF16, FP8 |
| `qwen3_235B_A22B_4layer_proxy.yaml` | `primus/configs/models/megatron/qwen3_235B_A22B_4layer_proxy.yaml` | 4-layer single-GPU MoE proxy | gfx1250 (LoRA SFT) | BF16, FP8 |
| `zaya1.yaml` | `primus/configs/models/megatron/zaya1.yaml` | MoE model preset (ZAYA1-8B, CCA + MoE) | MI300X, MI325X, MI355X | BF16, FP8 |
| `zaya1_base.yaml` | `primus/configs/models/megatron/zaya1_base.yaml` | Base fragment | — | — |
| `zebra_mamba_1B_hybrid.yaml` | `primus/configs/models/megatron/zebra_mamba_1B_hybrid.yaml` | Model preset | MI300X, MI325X, MI355X | Set in experiment overrides |
| `zebra_mamba_3B_hybrid.yaml` | `primus/configs/models/megatron/zebra_mamba_3B_hybrid.yaml` | Model preset | MI300X, MI325X, MI355X | Set in experiment overrides |
| `zebra_mamba_8B_hybrid.yaml` | `primus/configs/models/megatron/zebra_mamba_8B_hybrid.yaml` | Model preset | MI300X, MI325X, MI355X | Set in experiment overrides |
| `zebra_mamba_300M_hybrid.yaml` | `primus/configs/models/megatron/zebra_mamba_300M_hybrid.yaml` | Model preset | MI300X | Set in experiment overrides |
| `zebra_kda_1B_hybrid.yaml` | `primus/configs/models/megatron/zebra_kda_1B_hybrid.yaml` | Model preset | MI300X, MI355X | Set in experiment overrides |
| `zebra_gdn_1B_hybrid.yaml` | `primus/configs/models/megatron/zebra_gdn_1B_hybrid.yaml` | Model preset | MI300X, MI355X | Set in experiment overrides |
| `zebra_gdn_300M_hybrid.yaml` | `primus/configs/models/megatron/zebra_gdn_300M_hybrid.yaml` | Model preset | MI300X | Set in experiment overrides |
| `kda_1B.yaml` | `primus/configs/models/megatron/kda_1B.yaml` | Pure KDA preset | MI300X, MI355X | `kda_1B_BF16-pretrain.yaml` |
| `kda_300M.yaml` | `primus/configs/models/megatron/kda_300M.yaml` | Pure KDA preset | MI300X | `kda_300M_BF16-pretrain.yaml` |
| `gdn_1B.yaml` | `primus/configs/models/megatron/gdn_1B.yaml` | Pure GDN preset | MI300X, MI355X | `gdn_1B_BF16-pretrain.yaml` |
| `gdn_300M.yaml` | `primus/configs/models/megatron/gdn_300M.yaml` | Pure GDN preset | MI300X | `gdn_300M_BF16-pretrain.yaml` |

**ZAYA1-8B:** `zaya1.yaml` follows the released Zyphra/ZAYA1-base checkpoint (80 decoder stages alternating CCA attention and MoE). The MI300X, MI325X, and MI355X BF16 and FP8 examples are 30-iteration mock-data runs. On each GPU the micro-batch size is the largest that completed on one 8-GPU node with `rocm/primus:v26.8`, when the recipes were sized. The MI325X recipes were re-sized later; their comments give the sizes, the images and the peaks. MI325X and MI355X also have 4-node and 8-node weak-scaling variants (`zaya1_8B-{BF16,FP8}-{4,8}nodes-pretrain.yaml` under `MI325X/` and `MI355X/`) with the single-node micro-batch size and a 4 or 8 times larger global batch; their header comments give the launch command, the measured scaling and, for MI325X, every environment variable the measurement used. The multi-node recipes are new in v26.11 ([#1557](https://github.com/AMD-AGI/Primus/pull/1557)); the v26.11 QA ran the single-node recipes only. The `zaya1_8B-FP8-pretrain.yaml` recipes set `fp8: hybrid` with tensorwise scaling, so FP8 is accurate from a cold start: CCA projections and expert SwiGLU GEMMs run as Transformer Engine FP8 linears, and the router, convolutions, norms, attention, embeddings, and tied logits stay in BF16. They also set `NVTE_USE_CAST_TRANSPOSE_TRITON=0`, because the Triton cast kernel autotunes for every new expert token count. The BF16 port landed on `main` in [#1199](https://github.com/AMD-AGI/Primus/pull/1199).

**GLM-5.3-Flash:** `glm5_3_flash.yaml` (`model_type: glm5_next`) is a 45-layer hybrid: KDA linear attention on 34 layers, DSA sparse attention on 11, manifold-constrained hyper-connections (mHC) as the residual, and a 288-expert MoE. `examples/megatron/configs/MI355X/glm5_3_flash-BF16-pretrain.yaml` and [`examples/megatron/models/glm5-3-flash/run_glm5_3_flash.sh`](https://github.com/AMD-AGI/Primus/tree/main/examples/megatron/models/glm5-3-flash) run it, and can load the released Hugging Face checkpoint for any TP / EP / PP (`GLM5_HF_LOAD`). Its forward-only log-probabilities match SGLang on the released checkpoint, and the 8-layer `glm5_3_flash_8L.yaml` trains from scratch. Training the full 45-layer model needs at least four MI355X nodes and has not been run. The DSA indexer is frozen (no gradient, no indexer distillation loss), and no Primus Turbo paths are enabled (`enable_primus_turbo: false`) ([#1230](https://github.com/AMD-AGI/Primus/pull/1230)). Packed sequences (`--qkv-format thd`) run under context parallelism, and the loader also accepts text-only Hugging Face exports ([#1265](https://github.com/AMD-AGI/Primus/pull/1265), [#1254](https://github.com/AMD-AGI/Primus/pull/1254)).

**Muse Spark Open 816B-A42B:** `muse_Spark_Open_816B_A42B.yaml` (`model_type: muse_spark`, base `muse_spark/muse_spark_base.yaml`) covers the text decoder of meta-models/Muse-Spark-Open-816B-A42B, and its frozen vision tower with `muse_spark_vision: true` (below). The text decoder: 62 layers in a 3:1 sliding-window (2048, RoPE) / global (NoPE) pattern, gated GQA with weightless QK and output norms, sandwich norms, learned residual gates, and a latent MoE (8 of 256 experts at width 4096, per-expert output norm) in every layer, with a tanh-softcapped untied head. The MI300X and MI355X BF16 pretrain examples, the MI355X SFT example and the gfx1250 proxies run it; the posttrain hook converts the released Hugging Face checkpoint through the `muse_spark` native family. The vision tower is ported: `muse_spark_vision: true` builds it frozen on the first pipeline stage (the posttrain hook then converts its weights too), and `forward_with_images` merges its image features into the text for inference; the training forward stays text-only. The audio tower is not ported, and the sliding-window attention runs on TE (not Primus-Turbo), except in the gfx1250 proxies, which run every attention layer on Primus-Turbo's FlyDSL kernels (`use_turbo_attention: true`). The gfx1250 MXFP8 proxy quantizes its dense linears and experts in Primus-Turbo, because Transformer Engine's MXFP8 recipe does not run on gfx1250. The model and its MI300X and MI355X recipes are new in v26.11 and were not covered by the v26.11 QA ([#1412](https://github.com/AMD-AGI/Primus/pull/1412)). See [Megatron parameters §11.5](../03-configuration-reference/megatron-parameters.md).

**MiniMax M3:** `minimax_m3.yaml` covers the text tower only. The `swigluoai` activation and Gemma-style RMSNorm map onto existing Megatron options, and MiniMax Sparse Attention (MSA) runs on FlyDSL kernels on MI355X and gfx1250 by default (`msa_backend: flydsl`), with a plain-PyTorch reference backend (`msa_backend: eager`) for other GPUs. Tensor, context and sequence parallelism for MSA, MTP, and the vision tower are not supported yet. The preset records the unmapped `config.json` values as comments.

**MiniMax M3.1-Flash:** `minimax_m3.1_flash.yaml` extends `minimax_m3.yaml`, because M3.1-Flash keeps M3's shapes. It overrides only the values its `config.json` changes: MSA runs in all 60 layers (M3 runs dense attention in layers 1-3, whose MLPs stay dense in both models), `rope_theta` is 1e7 instead of 5e6, and there is no MTP. The release's quantization-aware-training formats (MXFP8 linears, NVFP4 experts) and its DSpark draft model are not modeled. The MI355X examples include `minimax_m3.1_flash_8layer-BF16-pretrain.yaml`, an 8-layer single-node proxy (3 dense-MLP + 5 MoE layers, all MSA); the gfx1250 example `examples/megatron/configs/MI455X/minimax_m3_1_flash-BF16-pretrain.yaml` extends the gfx1250 MiniMax M3 recipe, and `minimax_m3_1_flash-MXFP8-pretrain.yaml` extends that example with its linears and, on one GPU, its routed experts on Primus-Turbo's MXFP8 GEMMs (with MegaMoE on several GPUs the routed experts stay BF16). The MI355X BF16 and FP8 recipes are from v26.10 and were not covered by the v26.10 or v26.11 QA.

**Inkling:** `inkling_small.yaml` and `inkling_large.yaml` (`model_type: inkling`) cover the text backbones of Thinking Machines' Inkling-Small and Inkling ([#1256](https://github.com/AMD-AGI/Primus/pull/1256)). The single-node MI355X recipes run the 6-layer Large proxy, which keeps every released width, in BF16 and FP8 tensorwise with Primus Turbo grouped GEMM, GEMM, DeepEP, and RMSNorm (`PRIMUS_TURBO=false` turns them off); the FP8 recipe needs Primus-Turbo 0.6 or later ([#1388](https://github.com/AMD-AGI/Primus/pull/1388)). The multi-node recipes run the full Inkling-Small on 4 nodes and the full 66-layer Inkling on 16 nodes, each in BF16 and FP8, with one pipeline stage per node and expert parallelism inside the node ([#1423](https://github.com/AMD-AGI/Primus/pull/1423)); the v26.10 and v26.11 QA ran the 6-layer proxy and did not cover them. All recipes train on mock data. Inkling saves, resumes, and converts `torch_dist` checkpoints, and tensor parallelism is rejected at startup ([#1487](https://github.com/AMD-AGI/Primus/pull/1487)). Muon cannot be combined with Turbo grouped GEMM; run Muon with `PRIMUS_TURBO=false`. See [`primus/backends/megatron/core/models/inkling/README.md`](https://github.com/AMD-AGI/Primus/tree/main/primus/backends/megatron/core/models/inkling).

**HyLo:** the `hylo_*` recipes under `examples/megatron/configs/MI300X/` (from v26.11) distill a Llama teacher into 1B hybrid students natively in Primus (`model_type: hylo` in the distillation recipes): constructor recipes build each student's from-teacher initialization, stage 1 trains the all-MLA, all-Mamba-2, and all-GDN students with Enhanced-ILD (padded and packed), stage 2 trains the 4MLA12GDN student assembled from them with pure-KL SFT against Llama-3.1-8B-Instruct at 8K, and the `*-ild-eval.yaml` recipes score fixed weights ([#1205](https://github.com/AMD-AGI/Primus/pull/1205), [#1541](https://github.com/AMD-AGI/Primus/pull/1541), [#1542](https://github.com/AMD-AGI/Primus/pull/1542), [#1543](https://github.com/AMD-AGI/Primus/pull/1543)). They were not covered by the v26.11 QA. See [HyLo native training](../04-technical-guides/hybrid-models/hylo-native-training.md).

**Mistral Large 4:** `mistral_Large_4_1T_A52B.yaml` (`model_type: mistral_large4`) is the 1T-A52B text decoder: MLA with NoPE layers, DSA indexer with index sharing, and cross-layer KV sharing. The pretrain and SFT examples for MI300X, MI325X, and MI355X are layouts for the full 72-layer model on several nodes: 12 nodes on MI325X and MI355X (TP8, PP3, EP32 with expert TP 1), 24 nodes on MI300X (TP8, PP6, EP32 with expert TP 1). None of these full-scale layouts was measured on any SKU: each is a memory estimate (see the config headers), and the MI325X layout is MI355X's. What ran: the one-node reduced SFT cut and the 4-layer trainer test on MI355X; the MI300X and MI325X configs (full and reduced) have not run. MI325X has 256 GB per GPU against MI355X's 288 GB, and at EP32 the expert optimizer state is not sharded (expert data parallel 1), so its MI355X-derived layout may not fit. `mistral_Large_4_1T_A52B-BF16-sft-reduced.yaml` is a separate one-node 16-layer SFT cut, not one of the full-model examples above; it sets `num_layers: 16` as a run setting over the released checkpoint (the converted 72-layer checkpoint loads into the first 16 layers), not as another architecture. Fine-tuning starts from the released FP8 checkpoint through the native converter, which dequantises it to BF16; training is BF16 by default; FP8 training (`fp8: e4m3`, tensorwise or blockwise, optionally `fp8_experts_only`) is documented in the [configuration reference](../03-configuration-reference/megatron-parameters.md#108-mistral-large-4-model_type-mistral_large4-modelsmegatronmistral_large4_baseyaml); it was checked on MI355X on a reduced-layer model (tensorwise, blockwise and `fp8_experts_only`), with no FP8 example config; on gfx950 blockwise FP8 needs `use_turbo_gemm` with TP 1, or `tensorwise`. Not covered by a release QA yet.

**Parallelism:** Tensor, pipeline, and expert parallel sizes are **not** fixed in model presets; they are set in experiment `overrides` (for example `tensor_model_parallel_size`, `pipeline_model_parallel_size`, `expert_model_parallel_size`). MoE presets such as `qwen3_235B_A22B.yaml` typically require non-default expert parallelism in real runs—see the matching experiment YAML.

---

## TorchTitan model configs

Presets: `primus/configs/models/torchtitan/`. Examples: `examples/torchtitan/configs/MI300X/`, `MI325X/`, and `MI355X/`.

| Model name (file) | Preset path | Example experiment dirs | Precision in examples |
| ----------------- | ----------- | ------------------------- | ---------------------- |
| `deepseek_v3_16b.yaml` | `primus/configs/models/torchtitan/deepseek_v3_16b.yaml` | MI300X, MI325X, MI355X | BF16 |
| `deepseek_v3_16b-fp8.yaml` | `primus/configs/models/torchtitan/deepseek_v3_16b-fp8.yaml` | MI300X, MI325X, MI355X | FP8 |
| `deepseek_v3_236b.yaml` | `primus/configs/models/torchtitan/deepseek_v3_236b.yaml` | MI300X, MI325X, MI355X | BF16 |
| `deepseek_v3_236b-fp8.yaml` | `primus/configs/models/torchtitan/deepseek_v3_236b-fp8.yaml` | MI300X, MI325X, MI355X | FP8 |
| `deepseek_v3_671b.yaml` | `primus/configs/models/torchtitan/deepseek_v3_671b.yaml` | MI300X, MI325X, MI355X | (see experiment) |
| `deepseek_v3_671b-fp8.yaml` | `primus/configs/models/torchtitan/deepseek_v3_671b-fp8.yaml` | Preset only; stock examples use `deepseek_v3_671b.yaml` | — |
| `llama3_8B.yaml` | `primus/configs/models/torchtitan/llama3_8B.yaml` | No example in this repo | — |
| `llama3_8B-fp8.yaml` | `primus/configs/models/torchtitan/llama3_8B-fp8.yaml` | No example in this repo | — |
| `llama3_70B.yaml` | `primus/configs/models/torchtitan/llama3_70B.yaml` | No example in this repo | — |
| `llama3_70B-fp8.yaml` | `primus/configs/models/torchtitan/llama3_70B-fp8.yaml` | No example in this repo | — |
| `llama3.1_8B.yaml` | `primus/configs/models/torchtitan/llama3.1_8B.yaml` | MI300X, MI325X, MI355X | BF16 |
| `llama3.1_8B-fp8.yaml` | `primus/configs/models/torchtitan/llama3.1_8B-fp8.yaml` | MI300X, MI325X, MI355X | FP8 |
| `llama3.1_70B.yaml` | `primus/configs/models/torchtitan/llama3.1_70B.yaml` | MI300X, MI325X, MI355X | BF16 |
| `llama3.1_70B-fp8.yaml` | `primus/configs/models/torchtitan/llama3.1_70B-fp8.yaml` | MI300X, MI325X, MI355X | FP8 |
| `llama3.1_405B.yaml` | `primus/configs/models/torchtitan/llama3.1_405B.yaml` | MI300X, MI325X, MI355X | BF16 |
| `llama3.1_405B-fp8.yaml` | `primus/configs/models/torchtitan/llama3.1_405B-fp8.yaml` | MI300X, MI325X, MI355X | FP8 |
| `llama3.2_1B.yaml` | `primus/configs/models/torchtitan/llama3.2_1B.yaml` | No example in this repo | — |
| `llama3.3_70B.yaml` | `primus/configs/models/torchtitan/llama3.3_70B.yaml` | No example in this repo | — |
| `llama3.3_70B-fp8.yaml` | `primus/configs/models/torchtitan/llama3.3_70B-fp8.yaml` | No example in this repo | — |
| `llama4_17Bx128E.yaml` | `primus/configs/models/torchtitan/llama4_17Bx128E.yaml` | MoE; MI300X, MI325X, MI355X | BF16 |
| `llama4_17Bx128E-fp8.yaml` | `primus/configs/models/torchtitan/llama4_17Bx128E-fp8.yaml` | MoE; MI300X, MI325X, MI355X | FP8 |
| `llama4_17Bx16E.yaml` | `primus/configs/models/torchtitan/llama4_17Bx16E.yaml` | MoE; MI300X, MI325X, MI355X | BF16 |
| `llama4_17Bx16E-fp8.yaml` | `primus/configs/models/torchtitan/llama4_17Bx16E-fp8.yaml` | MoE; MI300X, MI325X, MI355X | FP8 |
| `qwen3_0.6b.yaml` | `primus/configs/models/torchtitan/qwen3_0.6b.yaml` | MI300X, MI325X, MI355X | (see experiment) |
| `qwen3_1.7b.yaml` | `primus/configs/models/torchtitan/qwen3_1.7b.yaml` | MI300X, MI325X, MI355X | (see experiment) |
| `qwen3_4b.yaml` | `primus/configs/models/torchtitan/qwen3_4b.yaml` | MI300X, MI325X, MI355X | (see experiment) |
| `qwen3_8b.yaml` | `primus/configs/models/torchtitan/qwen3_8b.yaml` | MI300X, MI325X, MI355X | (see experiment) |
| `qwen3_14b.yaml` | `primus/configs/models/torchtitan/qwen3_14b.yaml` | MI300X, MI325X, MI355X | (see experiment) |
| `qwen3_32b.yaml` | `primus/configs/models/torchtitan/qwen3_32b.yaml` | MI300X, MI325X, MI355X | (see experiment) |

**Parallelism:** Controlled by TorchTitan launch configuration and Primus module overrides (see TorchTitan patch notes and [TorchTitan parameters](../03-configuration-reference/torchtitan-parameters.md)); not embedded in the small `job` / `model` preset alone.

---

## MaxText model configs

Presets: `primus/configs/models/maxtext/`. Examples: `examples/maxtext/configs/MI300X/`, `MI325X/` and `MI355X/`.

| Model name (file) | Preset path | Example experiment dirs |
| ----------------- | ----------- | ------------------------ |
| `deepseek_v2_16B.yaml` | `primus/configs/models/maxtext/deepseek_v2_16B.yaml` | MI300X, MI325X, MI355X (dropless default; token-dropping variant, from v26.10; DeepEP and DeepEP-balanced variants on MI355X, from v26.11) |
| `gemma4_26B.yaml` | `primus/configs/models/maxtext/gemma4_26B.yaml` | MI300X, MI325X, MI355X (dropless default; token-dropping variant, from v26.10; DeepEP variant on MI355X, from v26.11) |
| `gemma4_31B.yaml` | `primus/configs/models/maxtext/gemma4_31B.yaml` | MI300X, MI325X, MI355X |
| `grok1.yaml` | `primus/configs/models/maxtext/grok1.yaml` | MI300X, MI325X |
| `llama2_7B.yaml` | `primus/configs/models/maxtext/llama2_7B.yaml` | MI300X, MI325X, MI355X |
| `llama2_70B.yaml` | `primus/configs/models/maxtext/llama2_70B.yaml` | MI300X, MI325X, MI355X |
| `llama3_8B.yaml` | `primus/configs/models/maxtext/llama3_8B.yaml` | MI300X, MI325X, MI355X |
| `llama3_70B.yaml` | `primus/configs/models/maxtext/llama3_70B.yaml` | MI300X, MI325X, MI355X |
| `llama3.1_405B.yaml` | `primus/configs/models/maxtext/llama3.1_405B.yaml` | MI355X |
| `llama3.2_1B.yaml` | `primus/configs/models/maxtext/llama3.2_1B.yaml` | Convergence test only (`tools/convergence_test/configs/maxtext/`) |
| `llama3.3_70B.yaml` | `primus/configs/models/maxtext/llama3.3_70B.yaml` | MI300X, MI325X, MI355X |
| `mixtral_8x7B.yaml` | `primus/configs/models/maxtext/mixtral_8x7B.yaml` | MI300X, MI325X, MI355X (DeepEP and DeepEP-balanced variants on MI355X, from v26.11) |
| `mixtral_8x22B.yaml` | `primus/configs/models/maxtext/mixtral_8x22B.yaml` | MI300X, MI325X, MI355X (DeepEP variant on MI355X, from v26.11) |
| `qwen3_14B.yaml` | `primus/configs/models/maxtext/qwen3_14B.yaml` | MI300X, MI325X, MI355X |
| `qwen3_30B_A3B.yaml` | `primus/configs/models/maxtext/qwen3_30B_A3B.yaml` | MI300X, MI325X, MI355X (dropless default; token-dropping variant, from v26.10; DeepEP and DeepEP-balanced variants on MI355X, from v26.11) |
| `qwen3_235B_A22B.yaml` | `primus/configs/models/maxtext/qwen3_235B_A22B.yaml` | MI325X (DeepEP, 2 and 4 nodes, from v26.11) |
| `model_base.yaml` | `primus/configs/models/maxtext/model_base.yaml` | Extended by other presets (not a standalone run) |

For `deepseek_v2_16B`, `gemma4_26B` and `qwen3_30B_A3B`, the `bf16` examples (and the `fp8` examples on MI355X) are dropless MoE recipes on the Primus-Turbo grouped GEMM; the previous recipes ship next to them as `<model>-<precision>-token_dropping-pretrain.yaml`. See [JAX MaxText training → Dropless MoE recipes](../02-user-guide/jax-maxtext-training.md#dropless-moe-recipes-primus-turbo-grouped-gemm).

The DeepEP examples (`<model>-<precision>-deepep-pretrain.yaml` and the forced-balanced-routing `-deepep-balanced-` benchmark variants on MI355X, in BF16 and FP8; `qwen3_235B_A22B-bf16-deepep-{2,4}nodes-pretrain.yaml` on MI325X) run the MoE layers with Primus-Turbo's DeepEP dispatch and combine, one process per GPU. They are new in v26.11. See [DeepEP expert parallelism for JAX MaxText](../04-technical-guides/jax-maxtext-deepep.md).

**Parallelism:** JAX / MaxText sharding is configured in experiment overrides (for example `ici_fsdp_parallelism`, `ici_data_parallelism`, `dcn_*` in sample experiments). See [MaxText parameters](../03-configuration-reference/maxtext-parameters.md).

---

## Megatron Bridge model configs

Presets: `primus/configs/models/megatron_bridge/`. Examples: `examples/megatron_bridge/configs/MI300X/` and `examples/megatron_bridge/configs/MI355X/`.

| Model name (file) | Preset path | Recipe / flavor (from preset) | Example experiment dirs |
| ----------------- | ----------- | ----------------------------- | ------------------------ |
| `qwen3_8b.yaml` | `primus/configs/models/megatron_bridge/qwen3_8b.yaml` | `qwen.qwen3` / `qwen3_8b_finetune_config` | MI300X pretrain, MI355X posttrain |
| `qwen3_32b.yaml` | `primus/configs/models/megatron_bridge/qwen3_32b.yaml` | `qwen.qwen3` / `qwen3_32b_finetune_config` | MI300X, MI355X |
| `llama31_70b.yaml` | `primus/configs/models/megatron_bridge/llama31_70b.yaml` | `llama.llama3` / `llama31_70b_finetune_config` | MI355X |
| `zebra_mamba_1B_hybrid.yaml`, `zebra_mamba_3B_hybrid.yaml`, `zebra_mamba_8B_hybrid.yaml` | `primus/configs/models/megatron_bridge/` | Zebra LLaMA presets | MI300X posttrain |
| `mamba_370M.yaml` | `primus/configs/models/megatron_bridge/mamba_370M.yaml` | Mamba preset | MI300X posttrain |

Example filenames include `*_pretrain.yaml`, `*_sft_posttrain.yaml`, and `*_lora_posttrain.yaml`; precision such as `bf16_mixed` is set in experiment `overrides`.

---

## Hardware compatibility (example directories)

Curated example layouts under `examples/` use GPU SKU subdirectories. As of this document:

| GPU SKU | `examples/megatron/configs/` | `examples/torchtitan/configs/` | `examples/maxtext/configs/` | `examples/megatron_bridge/configs/` |
| ------- | ---------------------------- | ------------------------------ | ---------------------------- | ----------------------------------- |
| **MI300X** | Yes | Yes | Yes | Yes |
| **MI355X** | Yes | Yes | Yes | Yes |
| **MI325X** | Yes | Yes | Yes | No |
| **gfx1250** | Yes | No | No | No |

Megatron, TorchTitan and MaxText ship MI325X example directories in addition to MI300X and MI355X examples. MaxText includes MI355X-only entries such as `llama3.1_405B-bf16-pretrain.yaml` and `llama3.1_405B-fp8-pretrain.yaml`, and MI325X-only multi-node DeepEP entries for Qwen3-235B-A22B (from v26.11). Megatron's gfx1250 examples (`examples/megatron/configs/MI455X/`) are single-node pretraining recipes (DeepSeek-V3, GPT-OSS, Llama-3.1-8B, MiniMax-M3, Kimi K3.1 Pro, and Muse Spark), single-GPU LoRA-SFT proxies, and a single-GPU Muse Spark image-QA SFT proxy (`muse_spark_816B_A42B-BF16-sft-image-qa-1gpu-proxy.yaml`); the MLPerf Muse Spark Open TextVQA SFT recipe has a 1-layer cut for one gfx1250 GPU under `examples/mlperf/muse_spark_open/configs/MI455X/`. Megatron Bridge MI300X examples include Qwen3 8B and 32B pretraining plus Qwen3 32B, Zebra LLaMA, and Mamba post-training examples; LLaMA 3.1 70B Bridge examples appear under MI355X.

Absence of a SKU directory for a given backend does **not** imply the backend cannot run there; it means this tree does not currently provide a checked-in example path to copy from.

---

## Model architecture reference (Megatron presets)

Values below come from `primus/configs/models/megatron/` presets (merged through `extends`). **Vocabulary size** is usually defined by the tokenizer / Hugging Face config, not duplicated in every YAML; **context** is `max_position_embeddings` where set in the chain. Use this table as a quick reference for common sizes—not an exhaustive spec of every parameter.

| Model family | Example preset | Hidden size | Layers | Attention heads | KV heads (GQA) | Max position (context) |
| ------------ | -------------- | ----------- | ------ | ----------------- | ---------------- | ------------------------ |
| LLaMA 2 7B | `llama2_7B.yaml` | 4096 | 32 | 32 | 32 (no GQA) | From `llama2_base` / tokenizer |
| LLaMA 3 8B | `llama3_8B.yaml` | 4096 | 32 | 32 | 8 | 8192 (`llama3_base`) |
| LLaMA 3 70B | `llama3_70B.yaml` | 8192 | 80 | 64 | 8 | 8192 |
| LLaMA 3.1 405B | `llama3.1_405B.yaml` | 16384 | 126 | 128 | 8 | 8192 |
| Qwen3 8B | `qwen3_8B.yaml` | 4096 | 36 | 32 | 8 | 131072 (`qwen2.5_base` chain) |
| Mixtral 8x7B | `mixtral_8x7B_v0.1.yaml` | 4096 | 32 | 32 | — | 4096 |
| DeepSeek-V3 (MoE) | `deepseek_v3.yaml` | 7168 | 61 | 128 (MLA) | — | See preset / HF |
| Mamba 370M | `mamba_370M.yaml` | (Mamba stack) | — | — | — | — |

For MoE and hybrid architectures (LLaMA 4, Qwen3-MoE, large `moe_*.yaml` templates), refer to the full YAML and upstream model cards; headline dimensions alone do not capture expert layout or MLA.
