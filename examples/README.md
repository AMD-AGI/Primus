# 🧠 Pretraining with Primus

This guide demonstrates how to perform pretraining using **Megatron**/**torchtitan** within the **Primus** framework.
It supports both **single-node** and **multi-node** training, and includes optional **HipBLASLt auto-tuning** for optimal AMD GPU performance.

---

## 📚 Table of Contents

- [🧠 Pretraining with Primus](#-pretraining-with-primus)
  - [📚 Table of Contents](#-table-of-contents)
  - [⚙️ Supported Backends](#️-supported-backends)
  - [📂 Directory Layout](#-directory-layout)
  - [🖥️ Single Node Training](#️-single-node-training)
    - [Setup Docker](#setup-docker)
    - [Setup Primus](#setup-primus)
    - [Run Pretraining](#run-pretraining)
      - [🚀 Quick Start Mode](#-quick-start-mode)
      - [🧑‍🔧 Interactive Mode](#-interactive-mode)
  - [🌐 Multi-node Training](#-multi-node-training)
  - [🔧 HipblasLT Auto Tuning](#-hipblaslt-auto-tuning)
    - [Stage 1: Dump GEMM Shape](#stage-1-dump-gemm-shape)
    - [Stage 2: Tune GEMM Kernel](#stage-2-tune-gemm-kernel)
    - [Stage 3: Train with Tuned Kernel](#stage-3-train-with-tuned-kernel)
  - [✅ Supported Models](#-supported-models)
    - [🏃‍♂️ How to Run a Supported Model](#️-how-to-run-a-supported-model)

---

## ⚙️ Supported Backends

Primus supports multiple backends.

| Backend        | Description                                                  |
| -------------- | ------------------------------------------------------------ |
| Megatron       | Open-source framework for large-scale transformer training   |
| TorchTitan     | PyTorch-compatible framework developed for training at scale |
| AutoModel | [AutoModel](https://github.com/NVIDIA-NeMo/Automodel) diffusion training; `third_party/Automodel` submodule, installed editable on first run |

## 📂 Directory Layout

Every backend owns a top-level directory whose name matches the `framework` field in
the experiment YAML. Anything specific to one backend lives underneath it, so a config
and the material explaining it stay together:

```text
examples/
├── megatron/              # framework: megatron
│   ├── configs/           #   experiment YAMLs, grouped by GPU (MI300X, MI355X, MI455X, …)
│   ├── models/            #   model-specific launchers and studies
│   │   ├── deepseek-v3/
│   │   ├── deepseek-v4/
│   │   ├── glm5-3-flash/
│   │   ├── gpt-oss/
│   │   ├── kimi-k3/
│   │   ├── kimi-k3.1-pro/ #   hipBLASLt tuning only; the recipe is in configs/MI455X
│   │   ├── llama3.1-8b/
│   │   ├── minimax-m3/
│   │   ├── muse-spark/
│   │   └── mi455x_launcher.sh #   sourced by the MI455X launch scripts
│   └── guides/            #   walkthroughs and packaged workflows
│       ├── customer_package/
│       ├── moe_package/
│       ├── odc/
│       ├── offline_tune/
│       └── tuning_agent/
├── torchtitan/            # framework: torchtitan
├── maxtext/               # framework: maxtext
├── megatron_bridge/       # framework: megatron_bridge
├── diffusion/             # framework: diffusion
├── maxdiffusion/          # framework: maxdiffusion
├── automodel/             # framework: automodel
├── hummingbirdxt/         # framework: hummingbirdxt
├── deepspeed/             # framework: deepspeed (HF transformers models + DeepSpeed ZeRO)
├── specforge/             # framework: specforge
├── mlperf/                # MLPerf submissions; spans several backends
└── hardware_configs/      # per-GPU bandwidth/latency inputs for primus projection
```

`mlperf/` and `hardware_configs/` sit at the top level because they are not tied to a
single backend: MLPerf submissions cover Megatron, Megatron-Bridge, diffusion and
recommendation (DLRMv4), and
the hardware configs are consumed by `primus projection`.


## 🖥️ Single Node Training

### Setup Docker
We recommend using the official [rocm/megatron-lm Docker image](https://hub.docker.com/r/rocm/megatron-lm) to ensure a stable and compatible training environment. Use the following commands to pull and launch the container:

```bash
# Pull the latest Docker image
docker pull docker.io/rocm/primus:v26.8

```

---

### Setup Primus
Clone the repository and install dependencies:

```bash
# Clone with submodules
cd /workspace
git clone --recurse-submodules git@github.com:AMD-AGI/Primus.git

# Or initialize submodules if already cloned
git submodule update --init --recursive

cd Primus

# Install Python dependencies
pip install -r requirements.txt

# Set up pre-commit hooks
pre-commit install
```

---

### Run Pretraining

`./primus-cli` is the single entry point for all training. Pick a mode based on
where you want the process to run, then pass the Primus command after `--`:

| Mode | When to use | Command |
| ---- | ----------- | ------- |
| `container` | Single node, launch from the host; the CLI starts the Docker/Podman container for you | `./primus-cli container -- train pretrain --config <exp.yaml>` |
| `slurm` | Multi-node via SLURM (`srun` or `sbatch`) | `./primus-cli slurm srun -N <N> -- container -- train pretrain --config <exp.yaml>` |
| `direct` | You are already inside a container (or on a prepared bare-metal host) | `./primus-cli direct -- train pretrain --config <exp.yaml>` |

Notes on the argument shape:

- `--` separates launcher options from the Primus Python CLI. Everything after the last
  `--` (e.g. `--num_layers 4`) is forwarded to Primus as a config override.
- Use `train posttrain` instead of `train pretrain` for SFT / post-training leaf configs.
- Environment defaults (NCCL/RCCL, ROCm, persistent JIT caches, `DATA_PATH`, `HF_HOME`)
  come from `runner/helpers/envs/base_env.sh` plus the per-GPU file
  `runner/helpers/envs/<GPU_MODEL>.sh`; setup steps such as dependency installs, AINIC
  enablement and dataset preparation run as hooks under `runner/helpers/hooks/`.
- `runner/.primus.yaml` holds the defaults for each mode (container image, devices, and
  the list of environment variables forwarded into the container).

The packaged launchers under `examples/megatron/guides/customer_package/` and
`examples/megatron/guides/moe_package/` share
`runner/helpers/launch/slurm_pretrain.sh`, which turns the `EXP` / `NNODES` / `DATA_PATH`
environment contract into the `primus-cli slurm srun ... -- container -- train pretrain`
command above. It is an internal helper, not an entry point: launch training with
`primus-cli` directly.

#### 🚀 Quick Start Mode

Use this mode for **rapid iteration or validation** of a model config.
You do not need to enter the Docker container. Just set the config and run.

```bash
# Example for megatron llama3.1_8B
export EXP=examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml
./primus-cli container -- train pretrain --config "$EXP"

# Custom leaf config (SFT, mlperf, bridge_aligned, etc.)
export EXP=examples/megatron/configs/MI355X/llama3_8B-BF16-sft.yaml
./primus-cli container -- train posttrain --config "$EXP"

# examples for torchtitan llama3.1_8B
export EXP=examples/torchtitan/configs/MI300X/llama3.1_8B-pretrain.yaml
./primus-cli container -- train pretrain --config "$EXP"
```

---

#### 🧑‍🔧 Interactive Mode

This mode is recommended for **development, debugging**, or running **custom workflows**.
You will manually enter the container and execute training inside.

```bash
# Launch the container
bash tools/docker/start_container.sh

# Access the container
docker exec -it dev_primus bash

# install required packages
cd Primus && pip install -r requirements.txt

# Example for megatron llama3.1_8B
export EXP=examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml
./primus-cli direct -- train pretrain --config "$EXP"

# examples for torchtitan llama3.1_8B
export EXP=examples/torchtitan/configs/MI300X/llama3.1_8B-pretrain.yaml
./primus-cli direct -- train pretrain --config "$EXP"

# MaxDiffusion (JAX) directly from Primus (on a JAX base image, e.g. rocm/jax-training).
# Requires the vendored submodule: git submodule update --init third_party/maxdiffusion
# The train/pretrain/maxdiffusion prepare hooks install the dependencies.
# See docs/02-user-guide/pretraining.md ("MaxDiffusion (JAX) pretraining").
BACKEND=MaxDiffusion ./primus-cli direct -- train pretrain \
  --config examples/maxdiffusion/configs/MI355X/wan2.1_1.3b-pretrain.yaml

```

---

## 🌐 Multi-node Training

Multi-node training is launched via **SLURM**.
Specify the number of nodes and the model config:

```bash
export DOCKER_IMAGE="docker.io/rocm/primus:v26.8"
export NNODES=8

# Example for megatron llama3.1_8B
export EXP=examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml
./primus-cli slurm srun -N "$NNODES" -- container -- train pretrain --config "$EXP"

# examples for torchtitan llama3.1_8b
export EXP=examples/torchtitan/configs/MI300X/llama3.1_8B-pretrain.yaml
./primus-cli slurm srun -N "$NNODES" -- container -- train pretrain --config "$EXP"
```

## 🔧 HipblasLT Auto Tuning

HipblasLT tuning is divided into three stages, selected with `PRIMUS_HIPBLASLT_TUNING_STAGE`.
The stage is only honored when the master switch `PRIMUS_HIPBLASLT_TUNING=1` is also set and
deterministic mode is off (`PRIMUS_DETERMINISTIC != 1`); otherwise the
`runner/helpers/hooks/train/pretrain/prepare_experiment.sh` hook skips tuning entirely.

```bash
# master switch: tuning is off unless this is 1
export PRIMUS_HIPBLASLT_TUNING=1
# default 0 means no tuning
export PRIMUS_HIPBLASLT_TUNING_STAGE=${PRIMUS_HIPBLASLT_TUNING_STAGE:-0}
```

---

### Stage 1: Dump GEMM Shape
In this stage, GEMM shapes used during training are collected.
It is recommended to reduce `train_iters` for faster shape generation.

```bash
# Output will be stored to:
# ./output/tune_hipblaslt/${PRIMUS_MODEL}/gemm_shape

export PRIMUS_HIPBLASLT_TUNING_STAGE=1
export EXP=examples/megatron/configs/MI300X/llama2_7B-BF16-pretrain.yaml
./primus-cli slurm srun -N 1 -- container -- train pretrain --config "$EXP"
```

---

### Stage 2: Tune GEMM Kernel

This stage performs kernel tuning based on the dumped GEMM shapes using the [offline_tune tool](https://github.com/AMD-AGI/Primus/tree/main/examples/megatron/guides/offline_tune).
It typically takes 10–30 minutes depending on model size and shape complexity.


```bash
# Output will be stored to:
# ./output/tune_hipblaslt/${PRIMUS_MODEL}/gemm_tune/tune_hipblas_gemm_results.txt

export PRIMUS_HIPBLASLT_TUNING_STAGE=2
export EXP=examples/megatron/configs/MI300X/llama2_7B-BF16-pretrain.yaml
./primus-cli slurm srun -N 1 -- container -- train pretrain --config "$EXP"
```

---

### Stage 3: Train with Tuned Kernel

In this final stage, the tuned kernel is loaded for efficient training:

```bash
export PRIMUS_HIPBLASLT_TUNING_STAGE=3
export EXP=examples/megatron/configs/MI300X/llama2_7B-BF16-pretrain.yaml
./primus-cli slurm srun -N 1 -- container -- train pretrain --config "$EXP"
```

## ✅ Supported Models

The following models are supported out of the box via provided configuration files:

| Model            | Huggingface Config | Megatron Config | TorchTitan Config |
| ---------------- | ------------------ | --------------- | ----------------- |
| llama2_7B        | [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf)         | [llama2_7B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/llama2_7B-BF16-pretrain.yaml)               | |
| llama2_70B       | [meta-llama/Llama-2-70b-hf](https://huggingface.co/meta-llama/Llama-2-70b-hf)       | [llama2_70B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/llama2_70B-BF16-pretrain.yaml)             | |
| llama3_8B        | [meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)     | [llama3_8B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/llama3_8B-BF16-pretrain.yaml)               | |
| llama3_70B       | [meta-llama/Meta-Llama-3-70B](https://huggingface.co/meta-llama/Meta-Llama-3-70B)   | [llama3_70B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/llama3_70B-BF16-pretrain.yaml)             | |
| llama3.1_8B      | [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B)           | [llama3.1_8B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml)           | [llama3.1_8B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/torchtitan/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml)|
| llama3.1_70B     | [meta-llama/Llama-3.1-70B](https://huggingface.co/meta-llama/Llama-3.1-70B)         | [llama3.1_70B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/llama3.1_70B-BF16-pretrain.yaml)         | [llama3.1_70B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/torchtitan/configs/MI300X/llama3.1_70B-BF16-pretrain.yaml)|
| llama3.1_405B     | [meta-llama/Llama-3.1-405B](https://huggingface.co/meta-llama/Llama-3.1-405B)         | [llama3.1_405B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/llama3.1_405B-BF16-pretrain.yaml)         | [llama3.1_405B-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/torchtitan/configs/MI300X/llama3.1_405B-BF16-pretrain.yaml)|
| deepseek_v2_lite | [deepseek-ai/DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) | [deepseek_v2_lite-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/deepseek_v2_lite-BF16-pretrain.yaml) | |
| deepseek_v2      | [deepseek-ai/DeepSeek-V2](https://huggingface.co/deepseek-ai/DeepSeek-V2)           | [deepseek_v2-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/deepseek_v2-BF16-pretrain.yaml)           | |
| deepseek_v3      | [deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3)           | [deepseek_v3-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/deepseek_v3-BF16-pretrain.yaml)           | |
| Mixtral-8x7B-v0.1 | [mistralai/Mixtral-8x7B-v0.1 ](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1)           | [mixtral_8x7B_v0.1-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/mixtral_8x7B_v0.1-BF16-pretrain.yaml)           | |
| Mixtral-8x22B-v0.1 | [mistralai/Mixtral-8x22B-v0.1 ](https://huggingface.co/mistralai/Mixtral-8x22B-v0.1)           | [mixtral_8x22B_v0.1-BF16-pretrain.yaml](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/configs/MI300X/mixtral_8x22B_v0.1-BF16-pretrain.yaml)           | |

### Diffusion Models

- **Flux** - Flow-based diffusion model for text-to-image generation
  - Training guide: [examples/megatron/diffusion/README.md](megatron/diffusion/README.md) (Flux 535M and 12B)
  - Architecture & developer docs: [docs/04-technical-guides/diffusion-models/README.md](../docs/04-technical-guides/diffusion-models/README.md)
  - FP8 training: [docs/04-technical-guides/diffusion-models/fp8_training.md](../docs/04-technical-guides/diffusion-models/fp8_training.md)

---

### 🏃‍♂️ How to Run a Supported Model

Use the following command pattern to start training with a selected model configuration:

```bash
export EXP=examples/megatron/configs/MI300X/<model_config>
./primus-cli container -- train pretrain --config "$EXP"
```

For example, to run the llama3.1_8B model quickly:

```bash
export EXP=examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml
./primus-cli container -- train pretrain --config "$EXP"

export EXP=examples/torchtitan/configs/MI300X/llama3.1_8B-pretrain.yaml
./primus-cli container -- train pretrain --config "$EXP"
```


For multi-node training via SLURM, use:

```bash
export NNODES=8

# run megatron
export EXP=examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml
./primus-cli slurm srun -N "$NNODES" -- container -- train pretrain --config "$EXP"

# run torchtitan
export EXP=examples/torchtitan/configs/MI300X/llama3.1_8B-pretrain.yaml
./primus-cli slurm srun -N "$NNODES" -- container -- train pretrain --config "$EXP"
```
