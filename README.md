# Primus

[![Primus CLI CI](https://github.com/AMD-AGI/Primus/actions/workflows/ci.yml/badge.svg)](https://github.com/AMD-AGI/Primus/actions/workflows/ci.yml)
[![Primus-CI-TAS](https://github.com/AMD-AGI/Primus/actions/workflows/ci.yaml/badge.svg)](https://github.com/AMD-AGI/Primus/actions/workflows/ci.yaml)
[![CodeQL](https://github.com/AMD-AGI/Primus/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/AMD-AGI/Primus/security/code-scanning)

**Primus/Primus-LM** is a flexible and high-performance training framework designed for large-scale foundation model training and inference on AMD GPUs. It supports **pretraining**, **posttraining**, and **reinforcement learning** workflows with multiple backends including [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), [TorchTitan](https://github.com/pytorch/torchtitan), and [JAX MaxText](https://github.com/google/maxtext), alongside ROCm-optimized components.

> **Part of the Primus Ecosystem**: Primus-LM is the training framework layer of the [Primus ecosystem](#-primus-ecosystem), working together with [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo) (high-performance operators) and [Primus-SaFE](https://github.com/AMD-AGI/Primus-SaFE) (stability & platform).

---

## ✨ Key Features

- **🔄 Multi-Backend Support**: Seamlessly switch between Megatron-LM, TorchTitan, JAX MaxText, Megatron-Bridge, and the diffusion backend under one configuration system
- **🎯 Full Training Lifecycle**: Pretraining, SFT / LoRA post-training ([Docs](./docs/02-user-guide/posttraining.md)), and image / video diffusion training ([Docs](./docs/04-technical-guides/diffusion-models/README.md))
- **🚀 Unified CLI**: One command interface for local development, containers, and Slurm clusters ([Docs](./docs/02-user-guide/cli-reference.md))
- **⚡ ROCm Optimized**: Deep integration with AMD ROCm stack, Primus-Turbo kernels, DeepEP, fused [MegaMoE](./docs/04-technical-guides/mega-moe.md), and FP8 / MXFP8 / MXFP4 recipes
- **📐 Plan Before You Train**: [Projection](./docs/02-user-guide/projection.md) estimates parallelism and memory fit before you allocate a cluster, and the [tuning agent](./docs/02-user-guide/tuning-agent.md) searches configs automatically
- **📦 Production Ready**: Battle-tested on large-scale training with hundreds of GPUs; shipped as ROCm Docker images and a pip wheel
- **🔌 Extensible Architecture**: Patch-based backend integration for custom models and workflows ([Docs](./docs/06-developer-guide/extending-backends.md))
- **🛡️ Enterprise Features**: Built-in fault tolerance, checkpoint management, and monitoring with MLflow / TraceLens

---

## ✅ Supported Models (high level)

- **Megatron-LM**: LLaMA2 / LLaMA3.x / LLaMA4 families, DeepSeek-V2 / V3 / V4, Qwen2.5 and Qwen3 (dense and MoE), Mixtral, Grok, GPT-OSS 20B/120B, GLM, Kimi K2, MiniMax, LFM2, plus hybrid and linear-attention stacks (Mamba, Zebra-LLaMA with GDN / KDA)
- **TorchTitan**: LLaMA3.x / LLaMA4, DeepSeek-V3 (16B to 671B), and Qwen3 0.6B to 32B
- **MaxText (JAX)**: LLaMA2 / LLaMA3.x, DeepSeek-V2 16B, Mixtral-8x7B, Grok1, and Qwen3 14B / 30B-A3B (subset; see MaxText docs for details)
- **Megatron-Bridge**: SFT and LoRA post-training for Qwen3 8B/32B, LLaMA3.1 70B, Zebra-LLaMA, and Mamba
- **Diffusion**: Flux.1 (schnell / dev) text-to-image and Wan 2.1 / 2.2 text- and image-to-video
- **AutoModel**: Flux.1, FLUX.3 Image Klein, Qwen-Image-2.1, Wan 2.2 and Ideogram-4 diffusion training through AutoModel's diffusion recipe ([examples](./examples/automodel/README.md))

For the full and up-to-date model matrix, see [Supported Models](./docs/06-developer-guide/model-support-matrix.md).

---

## 🆕 What's New

- **[2026/12/29]** Muse Spark's routed experts on Primus-Turbo **Mega MoE** in the 4-GPU EP4 proxy (and a faster DeepEP path there), a Muse Spark **image-QA SFT** 1-GPU proxy whose vision tower runs on Primus-Turbo's FlyDSL varlen attention, the MLPerf Muse Spark Open TextVQA SFT recipe on one GPU with a 1-layer cut, and an in-kernel expert balance for the BF16 MegaMoE layer (`turbo_mega_moe_balance`), all on **gfx1250** ([Muse Spark](./examples/megatron/models/muse-spark/README.md), [image-QA SFT](./docs/04-technical-guides/native-sft-lora.md), [MLPerf Muse Spark Open](./examples/mlperf/muse_spark_open/README.md), [MegaMoE guide](./docs/04-technical-guides/mega-moe.md))
- **[2026/12/23]** A Kimi K3.1 Pro **MXFP8** recipe on **gfx1250** (attention and routed experts in MXFP8, dense MLP and shared experts in BF16), plus examples that take the hipBLASLt tuning file of the installed library build, single-GPU runs that create their NCCL communicators on first use, faster Muse Spark 1-GPU proxies (skipped idle host waits, first-write and merged expert weight gradients from Primus-Turbo) and MiniMax-M3.1-Flash on Primus's HIP Adam with a retuned output layer ([Kimi K3.1 Pro](./examples/megatron/configs/MI455X/kimi_k3.1_pro_4L-MXFP8-pretrain.yaml), [Muse Spark](./examples/megatron/models/muse-spark/README.md), [MiniMax-M3](./examples/megatron/models/minimax-m3/README.md), [parameters](./docs/03-configuration-reference/megatron-parameters.md))
- **[2026/12/15]** A MiniMax-M3.1-Flash **MXFP8** recipe on Primus-Turbo's MXFP8 GEMMs and Kimi K3.1 Pro's routed experts on Primus-Turbo's fused MegaMoE layer on **gfx1250**, plus Muse Spark 1-GPU proxies that add their small-parameter gradients into `main_grad` in batches or in the backward kernels and run the FP32 router GEMMs on the BF16 matrix cores ([MiniMax-M3](./examples/megatron/models/minimax-m3/README.md), [Kimi K3.1 Pro](./examples/megatron/configs/MI455X/kimi_k3.1_pro_4L-BF16-pretrain.yaml), [Muse Spark](./examples/megatron/models/muse-spark/README.md), [MegaMoE guide](./docs/04-technical-guides/mega-moe.md))
- **[2026/12/14]** Primus **v26.11** JAX training image: `rocm/jax-training:maxtext-v26.11` (JAX 0.12.1 on the ROCm 10.3.0 release candidate), with MaxText at the commit Primus pins and its ROCm changes applied by Primus ([release notes](./docs/01-getting-started/release-notes.md#highlights-for-v2611))
- **[2026/12/08]** A Muse Spark **MXFP8** proxy on Primus-Turbo's MXFP8 kernels and Kimi K3.1 Pro's routed experts on Primus-Turbo's FlyDSL grouped GEMM on **gfx1250**, plus retuned MiniMax-M3 / M3.1-Flash recipes (hipBLASLt tuning for `MBS=2`, Primus-Turbo RMSNorm, more FlyDSL MSA kernel paths) ([Muse Spark](./examples/megatron/models/muse-spark/README.md), [Kimi K3.1 Pro](./examples/megatron/configs/MI455X/kimi_k3.1_pro_4L-BF16-pretrain.yaml), [MiniMax-M3](./examples/megatron/models/minimax-m3/README.md))
- **[2026/12/01]** **MXFP8 training on gfx1250** for DeepSeek-V3 through Primus-Turbo, plus Primus-Turbo attention and a 4-GPU EP4 proxy for Muse Spark, a FlyDSL KDA backend for Kimi K3.1 Pro, and MegaMoE for multi-GPU MiniMax-M3 on gfx1250 ([DeepSeek-V3](./examples/megatron/models/deepseek-v3/README.md), [Muse Spark](./examples/megatron/models/muse-spark/README.md), [Kimi K3.1 Pro](./examples/megatron/configs/MI455X/kimi_k3.1_pro_4L-BF16-pretrain.yaml), [MiniMax-M3](./examples/megatron/models/minimax-m3/README.md))
- **[2026/11/23]** Primus **v26.10** PyTorch training image: `rocm/primus:v26.10` (PyTorch 2.16 pre-release on a ROCm 10.3 nightly, Megatron-LM `core_v0.19.2`), plus DLRMv4 on a new `recommendation` backend and Inkling on Megatron-LM ([release notes](./docs/01-getting-started/release-notes.md#highlights-for-v2610))
- **[2026/11/19]** Primus **v26.10** JAX training image: `rocm/jax-training:maxtext-v26.10` (JAX 0.12.0 on a ROCm 10.3 nightly, MaxText `release/v26.10`), with dropless MoE recipes on the Primus-Turbo grouped GEMM as the default for Qwen3-30B-A3B, DeepSeek-V2-16B, and Gemma4-26B ([release notes](./docs/01-getting-started/release-notes.md#highlights-for-v2610))
- **[2026/11/10]** MiniMax-M3 / M3.1-Flash and Kimi K3.1 Pro proxy pretraining on **gfx1250**; the gfx1250 DeepSeek-V3 recipe runs on fused MegaMoE since 11/03 ([MiniMax-M3](./examples/megatron/models/minimax-m3/README.md), [Kimi K3.1 Pro](./examples/megatron/configs/MI455X/kimi_k3.1_pro_4L-BF16-pretrain.yaml), [MegaMoE guide](./docs/04-technical-guides/mega-moe.md))
- **[2026/11/03]** Primus **v26.9** training images: `rocm/primus:v26.9` (PyTorch 2.16 pre-release on a ROCm 10.2 nightly) and `rocm/jax-training:maxtext-v26.9` (JAX 0.12.0 on a ROCm 10.3 nightly), plus GLM-5.3-Flash and HunyuanWorld-Mirror post-training ([release notes](./docs/01-getting-started/release-notes.md#highlights-for-v269))
- **[2026/10/21]** First **gfx1250** pretraining examples on Megatron-LM: a DeepSeek-V3 proxy on Primus-Turbo's FlyDSL attention and grouped GEMM kernels, and GPT-OSS 20B / 120B; Llama-3.1-8B on FlyDSL attention followed on 10/27 ([DeepSeek-V3](./examples/megatron/models/deepseek-v3/README.md), [GPT-OSS](./examples/megatron/models/gpt-oss/README.md), [Llama-3.1-8B](./examples/megatron/models/llama3.1-8b/README.md))
- **[2026/10/08]** Primus **v26.8** training images: `rocm/primus:v26.8` (**ROCm 10.1.0**, PyTorch 2.14) and `rocm/jax-training:maxtext-v26.8` (JAX 0.11.1 on a ROCm 10.2 nightly), plus ZAYA1-8B and MiniMax-M3 on Megatron-LM ([release notes](./docs/01-getting-started/release-notes.md#earlier-releases))
- **[2026/09/16]** Primus **v26.7** training images: `rocm/primus:v26.7` and `rocm/jax-training:maxtext-v26.7` — **ROCm 10.0.0** across both families, plus DeepSeek-V4 on gfx942 with 128k context parallelism ([release notes](./docs/01-getting-started/release-notes.md#earlier-releases))
- **[2026/09/07]** Primus **v26.6** training images: `rocm/primus:v26.6` and `rocm/jax-training:maxtext-v26.6` (JAX 0.11.0, Transformer Engine 2.17)
- **[2026/07/29]** ⚡ **MegaMoE** - FlyDSL-based fused MoE layer that folds expert all-to-all into the grouped GEMMs, plus FP4 grouped GEMM support ([MegaMoE guide](./docs/04-technical-guides/mega-moe.md))
- **[2026/07/29]** Hybrid linear-attention models: Gated Delta Net (GDN) and Kimi Delta Attention (KDA) on Megatron-LM ([Hybrid models](./docs/04-technical-guides/hybrid-models/README.md))
- **[2026/07/22]** Backend upgrades: TorchTitan v0.2.2 (PyTorch 2.12) with GPT-OSS, and MaxText v26.5
- **[2026/07/17]** 🚀 **DeepSeek-V4 training support** - model definition, fused attention/MoE kernels, Muon optimizer, FP8/FP4 recipes, and a projection toolkit ([examples](./examples/megatron/models/deepseek-v4))
- **[2026/07/16]** 🎨 **Diffusion backend** - Flux.1 image and Wan video training with FP8/MXFP4, FSDP2, and Energon data pipelines ([Diffusion docs](./docs/04-technical-guides/diffusion-models/README.md))
- **[2026/07/14]** MLPerf Training 6.0 examples on MI355X: Llama2-70B LoRA, Llama3.1-8B, and GPT-OSS-20B ([examples](./examples/mlperf))
- **[2026/06/15]** [Tuning agent](./docs/02-user-guide/tuning-agent.md) with memory-aware benchmarking for automatic config search
- **[2026/06/08]** Primus is published as a pip wheel with a bundled `primus-cli` ([install](#install-as-a-python-package-pip))
- **[2026/01/22]** Post-training via Megatron-Bridge - SFT and LoRA workflows ([Post-training](./docs/02-user-guide/posttraining.md))
- **[2026/01/06]** MXFP4 low-precision training in the Megatron-LM backend, with MXFP8 recipes following in June
- **[2025/11/14]** 🎉 **Primus CLI 1.0 Released** - Unified command-line interface with comprehensive documentation

> Looking for the technical articles behind these releases? See [Technical Blogs](#-technical-blogs).

<details>
<summary>Earlier updates</summary>

- **[2025/06/18]** Added TorchTitan backend support
- **[2025/05/16]** Added benchmark suite for performance evaluation
- **[2025/04/18]** Added [Preflight](./primus/tools/preflight/README.md) cluster sanity checker
- **[2025/04/14]** Integrated HipBLASLt autotuning for optimized GPU kernel performance
- **[2025/04/09]** Extended support for LLaMA2, LLaMA3, DeepSeek-V2/V3 models
- **[2025/03/04]** Released Megatron trainer module

</details>

---

## 🚀 Setup & Deployment

Primus leverages AMD’s ROCm Docker images to provide a consistent, ready-to-run environment optimized for AMD GPUs. This eliminates manual dependency and environment configuration.  **It is recommended to use the AMD published training Docker images to run training.**

### Install as a Python package (pip)

Besides the Docker image, Primus can be installed as a wheel that bundles the `primus-cli` launcher.

```bash
# Option 1 — install directly from the Git repository (pin a tag, branch, or commit):
pip install "git+https://github.com/AMD-AGI/Primus.git@v26.9.0"

# Option 2 — install a released wheel from the GitHub Pages index (recommended; pin the version):
pip install "primus==26.11.0" --extra-index-url https://amd-agi.github.io/Primus/simple/
```

The wheel ships the `primus-cli` toolkit but not the heavy backend sources. Fetch the backend
sources pinned for that release (full source, including nested submodules) with:

```bash
primus-cli deps sync --dir ~/.cache/Primus/third_party
```

`primus-cli direct` also auto-runs `deps sync` on first use when the sources are missing
(set `PRIMUS_AUTO_DEPS_SYNC=0` to disable).

### Prerequisites

- AMD ROCm drivers (version ≥ 7.0 recommended)
- Docker (version ≥ 24.0) with ROCm support
- ROCm-compatible AMD GPUs (e.g., Instinct MI300 series)
- Proper permissions for Docker and GPU device access

### Quick Start with Primus CLI and AMD published training Docker images

#### Option 1: git clone this repository and run training in container (recommended)

1. **Pull the latest Docker image**

    Check the AMD published training Docker images here:

    - For Megatron-LM and TorchTitan backends: https://hub.docker.com/r/rocm/primus/tags
    - For MaxText backend: https://hub.docker.com/r/rocm/jax-training/tags

    ```bash
    # For Megatron-LM and TorchTitan backends
    docker pull rocm/primus:v26.11
    # For MaxText backend
    docker pull rocm/jax-training:maxtext-v26.11
    ```

2. **Clone the repository**

    ```bash
    git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
    cd Primus
    # checkout the branch for the specific release
    git checkout release/v26.11
    git submodule update --init --recursive
    ```

3. **Run your first training**

    ```bash
    # Run training in container
    # NOTE: If your config downloads weights/tokenizer from Hugging Face Hub,
    #       you typically need to pass HF_TOKEN into the container.
    # Run in the Primus repository root directory
    ./primus-cli container --image rocm/primus:v26.11 \
      --env HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" \
      -- train pretrain --config examples/megatron/configs/MI300X/llama2_7B-BF16-pretrain.yaml
    ```

For more detailed usage instructions, see the [CLI User Guide](./docs/02-user-guide/cli-reference.md).

#### Option 2: wheel installation of Primus and run training in container

1. **Install Primus as a Python package**

    It is recommended to install Primus and other dependencies in a virtual environment.

    ```bash
    # Create a virtual environment
    python -m venv primus-env
    source primus-env/bin/activate
    # Install Primus
    pip install "primus==26.11.0" --no-deps --extra-index-url https://amd-agi.github.io/Primus/simple/

    ```

    >**Note**: this will only install the Primus CLI in your virtual environment under the `site-packages` directory, without other dependencies. The third party submodules will be downloaded on the first run. The complete dependencies and training software stack is provided in the AMD published training Docker images. You can use `primus-cli` to launch the training in container from any directory.

    >**Note**: If you don't want to use docker container to run training, and want to install the complete dependencies and training software stack on your host machine, please refer to the instruction: [Install training environment on your host machine](docs/01-getting-started/installation.md#bare-metal-host-setup). The automated installation script is under development and will be released soon.

2. **Run training in container using pip-installed Primus**

    ```bash
    primus-cli container --image rocm/primus:v26.11 \
    --env HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" \
    --volume /path/to/your/data:/data  -- --log_file /data/run.log \
    -- train pretrain --config /data/your/config.yaml
    ```

    > **Note**: The `--volume` option is used to mount the local data directory to the container. The `--log_file` option is used to save the training log to the local data directory. if `--log_file` is not specified, the training log will be saved to the primus installation directory (`site-packages/primus/logs` by default).

    If you install all the dependencies and training software stack on your host machine, you can run the training without using docker container.

    ```bash
    primus-cli direct -- train pretrain --config /path/to/your/config.yaml
    ```

---

## 📚 Documentation

Comprehensive documentation is available in the [`docs/`](./docs/) directory:

- **[Quick Start Guide](./docs/01-getting-started/quickstart.md)** - Get started in 5 minutes
- **[Primus CLI User Guide](./docs/02-user-guide/cli-reference.md)** - Complete CLI reference and usage
- **[CLI Architecture](./docs/06-developer-guide/cli-architecture.md)** - Technical design and architecture
- **[Backend Patch Notes](./docs/06-developer-guide/backend-patch-notes.md)** - Primus-specific backend arguments
- **[Full Documentation Index](./docs/README.md)** - Browse all available documentation

---

## 📖 Technical Blogs

Deep-dives from the AMD Brain-TIO (Training and Inference Optimization) team. Most recent first:

- **[2026/09/03]** [Enabling DeepSeek-V4-Flash Training on AMD Instinct MI355X GPUs with Primus](https://rocm.blogs.amd.com/software-tools-optimization/primus-deepseek-v4/README.html)
- **[2026/08/12]** [Using ODC to Accelerate AMD SFT Training](https://rocm.blogs.amd.com/software-tools-optimization/odc-accelerate-training/README.html)
- **[2026/07/06]** [Primus Tuning Agent: Closing the Configuration-Search Loop](https://rocm.blogs.amd.com/software-tools-optimization/primus-tuning-agent/README.html)
- **[2026/06/10]** [Dropless MoE Training in JAX with Primus-Turbo](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-dropless-moe/README.html)
- **[2026/04/24]** [Primus Projection: Estimate Memory and Performance Before You Train](https://rocm.blogs.amd.com/software-tools-optimization/primus-projection/README.html)

For every article, what each one covers, and the documentation it maps to, see the [technical blog index](./docs/07-technical-blogs/README.md).

---

## 🌐 Primus Ecosystem

Primus-LM is part of a comprehensive ecosystem designed to provide end-to-end solutions for large model training on AMD GPUs:

### 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                   Primus-SaFE                       │
│         (Stability & Platform Layer)                │
│   Cluster Management | Fault Tolerance | Scheduling │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│                   Primus-LM                         │
│              (Training Framework)                   │
│    Megatron | TorchTitan | Unified CLI | Workflows  │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│                  Primus-Turbo                       │
│           (High-Performance Operators)              │
│  FlashAttention | GEMM | Collectives | GroupedGemm  │
│        AITER | CK | hipBLASLt | Triton              │
└─────────────────────────────────────────────────────┘
```

### 📦 Component Details

| Component | Role | Key Features | Repository |
|-----------|------|--------------|------------|
| **Primus (Primus-LM)** | Training Framework | Multi-backend support, unified CLI, production-ready workflows | [This repo](https://github.com/AMD-AGI/Primus) |
| **Primus-Turbo** | Performance Layer | Optimized kernels for attention, GEMM, communication, and more | [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo) |
| **Primus-SaFE** | Platform Layer | Cluster orchestration, fault tolerance, topology-aware scheduling | [Primus-SaFE](https://github.com/AMD-AGI/Primus-SaFE) |

### 🔗 How They Work Together

1. **Primus-LM** provides the training framework and workflow orchestration
2. **Primus-Turbo** supplies highly optimized compute kernels for maximum performance
3. **Primus-SaFE** ensures stability and efficient resource utilization at scale

This separation of concerns allows each component to evolve independently while maintaining seamless integration.

---

## 📝 TODOs

- [ ] Add support for more model architectures and backends
- [ ] Expand documentation with more examples and tutorials

---

## 🙏 Upstream Optimizations

Primus builds on top of several ROCm-native operator libraries and compiler projects—we couldn’t reach current performance levels without them:

- [ROCm AITer](https://github.com/ROCm/aiter) – AI Tensor Engine kernels (elementwise, attention, KV-cache, fused MoE, etc.)
- [Composable Kernel](https://github.com/ROCm/composable_kernel) – performance-portable tensor operator generator for GEMM and convolutions
- [hipBLASLt](https://github.com/ROCm/hipBLASLt) – low-level BLAS Lt API with autotuning support for ROCm GPUs
- [ROCm Triton](https://github.com/ROCm/triton) – Python-first kernel compiler used for custom attention and MoE paths

If you rely on Primus, please consider starring or contributing to these projects as well—they are foundational to our stack.

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](./CONTRIBUTING.md) for details.

## 📌 Citation

If you use Primus in your research, please cite the repository - GitHub renders [`CITATION.cff`](./CITATION.cff) as a **Cite this repository** button in the sidebar:

```bibtex
@software{primus,
  title  = {Primus: A Unified Training Framework for Large Models on AMD GPUs},
  author = {{AMD Brain-TIO (Training and Inference Optimization) Team}},
  url    = {https://github.com/AMD-AGI/Primus},
  year   = {2025}
}
```

## 📄 License

Primus is released under the [Apache 2.0 License](./LICENSE).

---

**Built with ❤️ by AMD Brain-TIO (Training and Inference Optimization) Team**
