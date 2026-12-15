# Training a model with Primus and JAX MaxText

Training performance validation with the ROCm JAX MaxText training Docker image on AMD Instinct accelerators.

## Overview

MaxText for ROCm is a specialized fork of upstream MaxText, designed to enable training of large language models (LLMs) on AMD GPUs. By leveraging AMD Instinct™ MI300X and MI355X GPUs, MaxText delivers scalability, performance, and resource utilization for AI workloads. See the GitHub repository at [ROCm/maxtext](https://github.com/ROCm/maxtext/).

AMD provides a ready-to-use Docker image for AMD Instinct MI300X and MI355X GPUs containing essential components, including JAX, XLA, ROCm libraries, and MaxText utilities.

For the full software stack of this image (ROCm, JAX, Transformer Engine, hipBLASLt, RCCL, TensorFlow, and the rest), see [Release notes → `rocm/jax-training:maxtext-v26.11`](../01-getting-started/release-notes.md#rocmjax-trainingmaxtext-v2611). The release notes are the single source of truth for image contents.

> **Primus source:** The v26.11 image bundles Primus at its build commit `b19432de` (`/workspace/Primus`). `release/v26.11` has moved on since the build, so use a checkout of the branch—`primus-cli container` mounts it into the image for you. See [Release notes → Primus source for v26.11](../01-getting-started/release-notes.md#primus-source-for-v2611).

---

## Important notes for v26.11

Read this section before starting a training run. It collects the settings this release requires, the architecture-specific workarounds, and the known issues. The contents change from release to release, so re-read it when you move to a new image tag.

### Required settings

**Use the `release/v26.11` branch.** It is the Primus branch matching the `rocm/jax-training:maxtext-v26.11` image. The image bundles Primus at its build commit `b19432de` on that branch, with MaxText `57de8f3d` (the ROCm/maxtext `rocm-main` commit that `third_party/maxtext` pins) in `/workspace/maxtext` and Primus-Turbo for JAX, now with DeepEP, in `/workspace/Primus-Turbo`. The branch has moved on since the build with PyTorch-family changes only (DLRMv4 and MLPerf); `primus-cli container` mounts your checkout into the image and runs it, so a checkout picks those up. See [Release notes → Primus source for v26.11](../01-getting-started/release-notes.md#primus-source-for-v2611). The branch carries the Primus-managed MaxText environment defaults: CUB radix sort is turned off for MoE top-k (`--xla_gpu_enable_cub_radix_sort=false`), stream priority is honored (`DEBUG_HIP_IGNORE_STREAM_PRIORITY=0`) so collectives overlap compute, and dynamic-slice fusion is turned off (`--xla_gpu_enable_dynamic_slice_fusion=false`) ([#1228](https://github.com/AMD-AGI/Primus/pull/1228)). A config's own `env:` block or `XLA_FLAGS_APPEND` can still override them.

**XLA autotuning defaults to level 3.** Level 4 adds the autotuner's correctness checks, which intermittently abort compilation of the train step on GPU 0 with `Mismatched results with host and device comparison` (`redzone_allocator.cc`) or `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`; level 3 keeps autotuning and drops only those checks ([#1316](https://github.com/AMD-AGI/Primus/pull/1316)). If an `fp8` MoE run with MaxText's `quantization: fp8` on MI355X (Mixtral 8x7B `fp8` or the `-fp8-token_dropping-` recipes) produces NaN losses, set `XLA_GPU_AUTOTUNE_LEVEL=4`. The dropless MoE recipes set their own level in their `env:` block; see [Dropless MoE recipes](#dropless-moe-recipes-primus-turbo-grouped-gemm).

**Keep Shardy on.** Shardy is the partitioning system in JAX, and the JAX in this image uses it. Primus enables it by default (`shardy: true` in its MaxText module config), so you only need to act if you have turned it off. See the [Shardy migration guide](https://docs.jax.dev/en/latest/shardy_jax_migration.html).

### Changes you may need to act on

**Keep the first-collective timeout in configs derived from the dropless MoE recipes.** They set `--xla_gpu_first_collective_call_terminate_timeout_seconds=900` in `XLA_FLAGS_APPEND`: the first collective of a run can start more than 40 s late on one GPU, and XLA's default 40 s limit for it then aborts the run ([#1450](https://github.com/AMD-AGI/Primus/pull/1450)).

### Changes you may need to act on

**Run MaxText through Primus.** The image's MaxText is now the unmodified ROCm/maxtext `rocm-main` commit `57de8f3d`, the same one as `third_party/maxtext`, where v26.10 shipped ROCm/maxtext `release/v26.10` (`2fb48f50`). The ROCm commits of `release/v26.10`, among them the Primus-Turbo grouped GEMM path for MoE and its config keys (`use_turbo_grouped_gemm`, `turbo_grouped_gemm_backend`, `turbo_grouped_gemm_quant`), are applied by Primus as patches when a run starts, to whichever MaxText `MAXTEXT_PATH` points at (the image's, by default) ([#1523](https://github.com/AMD-AGI/Primus/pull/1523)). MaxText started on its own in this image, for example `python3 -m maxtext.trainers.pre_train.train` as in [the standalone profiling example](#example-profile-a-model-standalone-in-docker), does not get them, and rejects configs that use those keys. If `MAXTEXT_PATH` points at another MaxText checkout whose source the patches cannot match, Primus stops before training rather than train without them. See the [backend patch notes](../06-developer-guide/backend-patch-notes.md#jax-maxtext-patch-notes).

**Some MI355X recipes changed, so their results are not comparable with v26.10 runs of the same files.**

- Llama 3 70B and Llama 3.3 70B `bf16`, Qwen3 14B `bf16` and Qwen3 14B `fp8` train with larger per-device batches ([#1656](https://github.com/AMD-AGI/Primus/pull/1656)).
- Mixtral 8x7B `bf16` unrolls its decoder layers (`scan_layers: false`); see [Unscanned decoder layers](#unscanned-decoder-layers) ([#1620](https://github.com/AMD-AGI/Primus/pull/1620)).
- Qwen3 30B-A3B `bf16` sets `moe_weights_on_activation`, a `custom` remat policy that saves more activations, and `PRIMUS_FLYDSL_ALLOW_NOZERO: "1"`, which lets the FlyDSL grouped GEMM skip zeroing its output because no expert is padded ([#1621](https://github.com/AMD-AGI/Primus/pull/1621)).

**`scan_layers: false` starts from different weights than in v26.10.** Primus now initializes unscanned decoder layers from the same random streams as the scanned stack, so the two settings train the same model. Runs of your own configs with `scan_layers: false` therefore do not reproduce their v26.10 loss curves step for step ([#1620](https://github.com/AMD-AGI/Primus/pull/1620)).

**A config's `env:` block now includes the `env:` of the presets it `extends`.** Variables that an extended preset sets now reach the run along with the config's own; check the environment of runs whose presets set variables ([#1604](https://github.com/AMD-AGI/Primus/pull/1604)).

**New: DeepEP expert parallelism for MoE models.** With `use_turbo_deepep_dispatch: true`, MoE layers dispatch tokens with Primus-Turbo's DeepEP instead of XLA's `ragged_all_to_all`, with one process per GPU, which `primus-cli` starts under torchrun. 16 single-node MI355X recipes (`*-deepep-pretrain.yaml`, and `*-deepep-balanced-pretrain.yaml` benchmark variants that force balanced routing and so change the model's routing) and two MI325X recipes for Qwen3 235B-A22B on 2 and 4 nodes ship with it; DeepEP across nodes is experimental. These recipes are new in this release and were not part of the v26.11 QA runs. See [DeepEP expert parallelism for JAX MaxText](../04-technical-guides/jax-maxtext-deepep.md) for the requirements and limitations ([#1604](https://github.com/AMD-AGI/Primus/pull/1604)).

### Architecture-specific settings

**MI355X (gfx950) — disable RCCL WarpSpeed.** RCCL's WarpSpeed feature (`RCCL_WARP_SPEED_AUTO`) is a gfx950-only optimization that is enabled by default in gfx950 builds, and it can cause **NaN losses** during training. Primus automatically sets `RCCL_WARP_SPEED_AUTO=0` when a gfx950 (MI355X) device is detected, so `primus-cli` handles it for you. If you launch training manually on MI355X outside of Primus, export it yourself:

```bash
export RCCL_WARP_SPEED_AUTO=0
```

This variable is a no-op on MI300X (gfx942).

### Known issues

The v26.11 QA runs found no MaxText issues. They covered the MaxText recipes on MI300X, MI325X and MI355X; the Llama 3.1 405B and Grok-1 recipes and the new DeepEP recipes were not part of them.

**v26.11 runs on a ROCm release candidate.** The image takes ROCm `10.3.0rc0` and a Transformer Engine 2.21 development build tagged for a ROCm 10.3 nightly. Re-check convergence on your own hardware before relying on a recipe for a long run.

**Loss curve discrepancy with `packing=false`.** With `packing=false` the loss converges at a slightly higher value than in earlier images. To reproduce the earlier convergence, set `NVTE_CK_USES_FWD_V3=0`, which uses Flash Attention v2 for the forward pass instead of v3. This is being tracked for a future release.

**Fixed in v26.11:**

- Gemma4 now trains on packed real data. Transformer Engine's fused attention does not support the head dimension of Gemma4's global attention layers, and its unfused fallback rejected the packed-sequence descriptor; Primus now builds the dense causal mask the fallback needs ([#1604](https://github.com/AMD-AGI/Primus/pull/1604)).

---

## Supported features and models

MaxText supports the following key features to train large language models efficiently:

- Transformer Engine (TE)
- Flash Attention (FA) 3, with or without input sequence packing
- GEMM tuning
- Multi-node support
- NANOO FP8 (for MI300X) or FP8 (for MI355X)

The following models are pre-optimized for performance on the AMD Instinct MI300X, MI325X, and MI355X accelerators. Each cell lists the precisions that ship as experiment configs for that device; the config path is `examples/maxtext/configs/<DEVICE>/<prefix>-<precision>-pretrain.yaml`.

| Model | Config prefix | MI300X / MI325X | MI355X |
| ----- | ------------- | --------------- | ------ |
| Llama 2 7B | `llama2_7B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Llama 2 70B | `llama2_70B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Llama 3/3.1 8B | `llama3_8B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Llama 3/3.1 70B | `llama3_70B` | `bf16` | `bf16`, `fp8` |
| Llama 3.1 405B | `llama3.1_405B` | — | `bf16`, `fp8` |
| Llama 3.3 70B | `llama3.3_70B` | `bf16` | `bf16`, `fp8` |
| DeepSeek-V2-lite (16B) | `deepseek_v2_16B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Gemma4 26B | `gemma4_26B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Gemma4 31B | `gemma4_31B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Grok-1 | `grok1` | `nanoo_fp8` | — |
| Mixtral 8x7B | `mixtral_8x7B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Mixtral 8x22B | `mixtral_8x22B` | `bf16` | `bf16` |
| Qwen3 14B | `qwen3_14B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |
| Qwen3 30B-A3B | `qwen3_30B_A3B` | `bf16`, `nanoo_fp8` | `bf16`, `fp8` |

For DeepSeek-V2-lite (16B), Gemma4 26B and Qwen3 30B-A3B, the `bf16` recipes (and the `fp8` recipes on MI355X) are dropless, and each also ships as a `<prefix>-<precision>-token_dropping-pretrain.yaml` variant; see [Dropless MoE recipes](#dropless-moe-recipes-primus-turbo-grouped-gemm).

DeepEP expert-parallel recipes, new in v26.11, ship next to them: on MI355X, `<prefix>-<precision>-deepep-pretrain.yaml` for DeepSeek-V2-lite (16B), Gemma4 26B, Mixtral 8x7B, Mixtral 8x22B and Qwen3 30B-A3B in `bf16` and `fp8`, and `<prefix>-<precision>-deepep-balanced-pretrain.yaml` benchmark variants with forced balanced routing for DeepSeek-V2-lite (16B), Mixtral 8x7B and Qwen3 30B-A3B; on MI325X, Qwen3 235B-A22B (`qwen3_235B_A22B`) in `bf16` on 2 and 4 nodes (`qwen3_235B_A22B-bf16-deepep-{2,4}nodes-pretrain.yaml`). They were not part of the v26.11 QA runs; see [DeepEP expert parallelism for JAX MaxText](../04-technical-guides/jax-maxtext-deepep.md).

Browse `examples/maxtext/configs/` for the authoritative list — it tracks whatever configs ship in your checkout.

### Dropless MoE recipes (Primus-Turbo grouped GEMM)

For Qwen3 30B-A3B, DeepSeek-V2-lite (16B) and Gemma4 26B, the default `bf16` recipes (and the `fp8` recipes on MI355X) are dropless: every token reaches every expert it is routed to (`capacity_factor: -1`), and the expert matmuls run as one grouped GEMM on Primus-Turbo (`sparse_matmul: true`, `megablox: false`, `use_turbo_grouped_gemm: true`) with FSDP 8 instead of expert parallelism. The grouped GEMM backend is `hipblaslt` on MI300X/MI325X and `flydsl` on MI355X.

**Requirements.** These recipes need MaxText `release/v26.10` or later, or the `third_party/maxtext` commit Primus pins, which Primus patches to match, and Primus-Turbo built for JAX with the hipBLASLt and FlyDSL grouped GEMM backends (FlyDSL 0.3.4.1 on MI355X). The `rocm/jax-training:maxtext-v26.11` image described in this page has all of them (see [Release notes → `rocm/jax-training:maxtext-v26.11`](../01-getting-started/release-notes.md#rocmjax-trainingmaxtext-v2611)). On older images MaxText rejects the recipes at startup; use the `<model>-bf16-token_dropping-pretrain.yaml` recipes there.

**fp8 on MI355X.** The dropless `fp8` recipes set `turbo_grouped_gemm_quant: fp8` instead of MaxText's `quantization: fp8`: the routed-expert matmuls run in fp8 (per-tensor e4m3, forward and both gradients), while attention and the other dense layers run in bf16. MaxText's `quantization` cannot be combined with the Turbo grouped GEMM.

For each of the three models, the dropless recipe is faster than the token-dropping recipe it replaces on every GPU and precision. The MI300X recipes (192 GB HBM) use smaller per-device batches than the MI325X ones (256 GB).

The previous token-dropping recipes (8-way expert parallelism, dense dispatch, a capacity factor of 1 or 1.25) are kept as `<model>-bf16-token_dropping-pretrain.yaml` (and `<model>-fp8-token_dropping-pretrain.yaml` on MI355X). The `nanoo_fp8` recipes on MI300X/MI325X and the Mixtral recipes are unchanged: for Mixtral the token-dropping recipes are as fast as the dropless ones.

**Routing weights on the activation (`moe_weights_on_activation`).** With this Primus key set, a dropless MoE layer whose experts are not sharded (no expert or tensor parallelism, no ring of experts) scales each routed token's activation by its routing weight before the `wo` GEMM, and the combine adds the top-k rows. This computes the same output; the backward no longer keeps every token copy's `wo` output for the routing weights' gradient. The MI355X Qwen3 30B-A3B `bf16` recipe sets it and spends the memory it frees on saving more activations (`remat_policy: custom`), with the same loss curve. Primus also replaces the index arithmetic around the expert sort with cheaper equivalents (one packed-key sort, a scatter for its inverse, a compare-and-reduce for the tokens per expert) for every dropless run.

**Environment set by the recipes.** The dropless recipes set `XLA_GPU_AUTOTUNE_LEVEL: "1"` (the level they were tuned and measured at) and their own `XLA_FLAGS_APPEND` in their `env:` block; these take precedence over values exported in the shell or passed with `primus-cli --env`, so change them in the recipe. The flags lower the collective combine thresholds (256 MiB on MI300X/MI325X, 1 GiB with pipelined collectives on MI355X) so FSDP collectives overlap with compute, and set `--xla_gpu_first_collective_call_terminate_timeout_seconds=900`: the first collective of a run can start more than 40 s late on one GPU, and XLA's default 40 s limit for it would abort the run.

### Unscanned decoder layers

With `scan_layers: false`, MaxText unrolls the decoder layers instead of scanning one stacked layer. MaxText initializes the scanned decoder stack from one RNG stream forked per layer, and unscanned layers from the parent RNG in turn, so `scan_layers: false` used to start training from different weights. Primus patches the unscanned initialization to fork the stream as the scanned path does: layer *i* starts from the weights of slice *i* of the scanned stack, so the two settings train the same model and differ only in how the step is compiled. The MI355X Mixtral 8x7B `bf16` recipe now unrolls its 32 layers this way, with less peak memory and the same loss curve.

> **Note:** Some models, such as Llama 3, require an external license agreement through a third party (for example, Meta). The only models supported in this workflow are those listed above.

---

## System validation

If you have already validated your system, skip this step. Otherwise, complete the [system validation and optimization steps](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/system-setup/prerequisite-system-validation.html#prerequisite-system-validation-before-running-ai-workloads) to set up your system before starting training.

---

## Environment setup

This Docker image is optimized for specific model configurations outlined below. Performance can vary for other training workloads, as AMD doesn't validate configurations and run conditions outside those described.

This container should not be expected to provide generalized performance across all training workloads. Expect the container to perform in the model configurations described below; other configurations and run conditions are not validated by AMD.

### Multi-node prerequisites (RDMA only)

For multi-node runs, make sure all packages are installed based on the network device you use. You only need the setup below if you are using multi-node with RDMA—otherwise skip this part.

Install the packages below for building and installing the RDMA driver:

```bash
apt install iproute2 -y
apt install -y linux-headers-"$(uname -r)" libelf-dev
apt install -y gcc make libtool autoconf librdmacm-dev rdmacm-utils infiniband-diags ibverbs-utils perftest ethtool libibverbs-dev rdma-core strace libibmad5 libibnetdisc5 ibverbs-providers libibumad-dev libibumad3 libibverbs1 libnl-3-dev libnl-route-3-dev
```

Refer to your NIC manufacturer's webpage for further steps about compiling and installing the RoCE driver. For Broadcom, see the section **Compiling Broadcom NIC Software from Source** in the [Ethernet Networking Guide for AMD Instinct MI300X GPU Clusters](https://docs.broadcom.com/doc/957608-AN2XX).

### Multi-node environment variables

Set the following environment variables.

**Master address**—change `localhost` to the master node's hostname:

```bash
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
```

**Number of nodes**—set the number of nodes you want to train on (for example, 2, 4, 8):

```bash
export NNODES="${NNODES:-1}"
```

**Node rank**—set the rank of each node (0 for master, 1 for the first worker node, and so on):

```bash
export NODE_RANK="${NODE_RANK:-0}"
```

**Network interface**—update the network interface in the script to match your system's network interface. To find your network interface, run this outside the container:

```bash
ip a
```

Then update the following variable in the script:

```bash
export NCCL_SOCKET_IFNAME=ens50f0np0
```

**RDMA interface**—first make sure the packages above are installed on all the nodes. Then set the RDMA interfaces to use for communication:

```bash
# If using Broadcom NIC
export NCCL_IB_HCA=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7

# If using Mellanox NIC
export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
```

For Primus-specific networking guidance, see [Multi-node networking](../04-technical-guides/multi-node-networking.md).

---

## Training and benchmarking options

Use the following instructions to set up the environment, configure the script to train models, and reproduce the benchmark results on the MI300X, MI325X, MI350X, and MI355X accelerators with the Docker image.

All training runs through `primus-cli`. There are two ways to reach it:

| Method | Use it when |
| ------ | ----------- |
| [**`primus-cli`**](#running-training-with-primus-cli-recommended) **(recommended)** | Any new work. One CLI covers direct, container, and Slurm launches, and the same YAML configurations work across every Primus backend. |
| [Standalone benchmarking](#standalone-benchmarking) | You want to launch the container yourself and reproduce a single benchmark configuration by hand. |

JAX MaxText is integrated into [Primus](https://github.com/AMD-AGI/Primus), which supports multiple backends including Megatron-LM, TorchTitan, and JAX MaxText alongside ROCm-optimized components. The unified `primus-cli` runs training jobs with the JAX MaxText backend and is the path we recommend.

---

## Running training with primus-cli (recommended)

**Clone the Primus branch matching the image.** Do this on the host — every command below runs from this directory:

```bash
git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
cd Primus
git checkout release/v26.11
git submodule update --init third_party/maxtext/
```

That is all the setup required. `primus-cli container` starts the image for you, mounts this checkout into it at the same path, and runs the training inside—so this is the code that executes. It also forwards environment variables you export on the host; the forwarded list is `container.options.env` in `runner/.primus.yaml`.

> **Pass `--image` for MaxText.** The default image in `runner/.primus.yaml` is `rocm/primus`, which is the PyTorch image. MaxText runs need `--image rocm/jax-training:maxtext-v26.11` in container mode, or the image set in your Slurm config file.

For detailed usage of `primus-cli`, refer to the [CLI reference](./cli-reference.md).

The examples below target MI355X. Primus automatically sets `RCCL_WARP_SPEED_AUTO=0` when it detects a gfx950 (MI355X) device — see [Architecture-specific settings](#architecture-specific-settings). The variable is a no-op on MI300X, so it is safe to leave in place on either architecture if you are exporting it manually.

**Container mode (recommended)**—run from the host; `primus-cli` starts the container:

```bash
./runner/primus-cli container --image rocm/jax-training:maxtext-v26.11 \
  -- train pretrain --config examples/maxtext/configs/MI355X/llama2_7B-bf16-pretrain.yaml
```

**Direct mode**—only when you already have a shell **inside** the MaxText container (or a bare-metal JAX install); no `--image` needed:

```bash
./runner/primus-cli direct \
  -- train pretrain --config examples/maxtext/configs/MI355X/llama2_7B-bf16-pretrain.yaml
```

**Slurm mode**—distributed training on a Slurm cluster:

```bash
# Use a custom config file, where you can specify the docker image and set environment variables.
./runner/primus-cli --config my_maxtext_config.yaml slurm srun -N 8 \
  -- train pretrain --config examples/maxtext/configs/MI355X/llama2_7B-bf16-pretrain.yaml
```

To run a different model or GPU architecture, swap the `--config` path. Configurations live under `examples/maxtext/configs/MI300X/`, `MI325X/` and `MI355X/`. Config filenames follow the pattern `<model>-<precision>-pretrain.yaml`, where `<precision>` is `bf16`, `fp8` (MI355X), or `nanoo_fp8` (MI300X/MI325X). See [End-to-end training recipes](./end-to-end-training-recipes.md) for the full inventory and [MaxText parameters](../03-configuration-reference/maxtext-parameters.md) for the YAML fields.

---

## Standalone benchmarking

Use the following command to pull the Docker image from Docker Hub:

```bash
docker pull rocm/jax-training:maxtext-v26.11
```

### Single-node training

#### Setup

> **Note:** Adjust the following variables based on your environment.

Export variables:

- `HF_TOKEN` is your Hugging Face token to access models, tokenizers, and data. See [User access tokens](https://huggingface.co/docs/hub/en/security-tokens) for more information.
- `HF_HOME` is where `huggingface_hub` will store local data. Refer to the [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli#hf-download) on how to download the data. If you already have downloaded or cached Hugging Face artifacts, set this variable to that path. Downloaded files typically get cached to a place like `~/.cache/huggingface`.

```bash
export HF_TOKEN=<Your HuggingFace token>
export HF_HOME=<Location of saved/cached HuggingFace models>
```

Launch the Docker container:

```bash
docker run -it \
  --device /dev/dri --device /dev/kfd \
  --network host --ipc host --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --privileged \
  -v $HOME:$HOME -v $HOME/.ssh:/root/.ssh \
  -v $HF_HOME:/hf_cache -e HF_HOME=/hf_cache \
  -e HF_TOKEN=$HF_TOKEN \
  --shm-size 64G --name training_env \
  rocm/jax-training:maxtext-v26.11
```

Execute the `training_env` container (optional if you are already in the container):

```bash
docker start training_env
docker exec -it training_env bash
```

The image carries Primus at its build commit in `/workspace/Primus`, but run from your `release/v26.11` checkout. The preceding `docker run` command mounts `$HOME`, so a checkout under your home directory is visible at the same path. Run training with `primus-cli` in direct mode; configs live under `examples/maxtext/configs/<DEVICE>/` where `<DEVICE>` is `MI300X`, `MI325X`, or `MI355X`.

```bash
cd ~/Primus   # your release/v26.11 checkout

# Unquantized (bf16), e.g. Llama 2 7B on MI300X
# Note: RCCL_WARP_SPEED_AUTO=0 is auto-set by Primus on MI355X (gfx950).
./primus-cli direct -- train pretrain \
  --config examples/maxtext/configs/MI300X/llama2_7B-bf16-pretrain.yaml
```

For quantized training, replace `-bf16-` in the config name with `-fp8-` (MI355X) or `-nanoo_fp8-` (MI300X):

```bash
# nanoo_fp8 on MI300X
./primus-cli direct -- train pretrain \
  --config examples/maxtext/configs/MI300X/llama2_7B-nanoo_fp8-pretrain.yaml

# fp8 on MI355X
./primus-cli direct -- train pretrain \
  --config examples/maxtext/configs/MI355X/llama2_7B-fp8-pretrain.yaml
```

### Benchmarking examples

Every listed model has a bf16 variant. Quantization is device-specific: MI300X uses NANOO FP8 (`-nanoo_fp8-`) and MI355X uses FP8 (`-fp8-`). The columns below show which quantized variant is also available:

| Model            | MI300X (bf16 + …) | MI355X (bf16 + …) |
| ---------------- | ----------------- | ----------------- |
| Llama 2 7B       | `-nanoo_fp8-`     | `-fp8-`           |
| Llama 2 70B      | `-nanoo_fp8-`     | `-fp8-`           |
| Llama 3/3.1 8B   | `-nanoo_fp8-`     | `-fp8-`           |
| Llama 3/3.1 70B  | bf16 only         | `-fp8-`           |
| Llama 3.3 70B    | bf16 only         | `-fp8-`           |
| DeepSeek-V2-lite | `-nanoo_fp8-`     | `-fp8-`           |
| Gemma4 26B       | `-nanoo_fp8-`     | `-fp8-`           |
| Gemma4 31B       | `-nanoo_fp8-`     | `-fp8-`           |
| Mixtral-8x7B     | `-nanoo_fp8-`     | `-fp8-`           |
| Qwen3 14B        | `-nanoo_fp8-`     | `-fp8-`           |
| Qwen3 30B-A3B    | `-nanoo_fp8-`     | `-fp8-`           |

### Multi-node training

> **Note:** These scripts will launch the Docker container and execute the benchmark, so **run them outside of any Docker container**.

Multi-node training is launched through the unified `primus-cli` in Slurm mode. The general form for a multi-node run is:

```bash
# From your release/v26.11 Primus checkout
# RCCL_WARP_SPEED_AUTO=0 is auto-set by Primus on MI355X (gfx950).
./primus-cli --config my_maxtext_config.yaml slurm srun -N <NUM_NODES> \
  -- train pretrain --config examples/maxtext/configs/<DEVICE>/<model>-<precision>-pretrain.yaml
```

where `<DEVICE>` is `MI300X`, `MI325X` or `MI355X`, `<model>` is one of the MaxText configs (for example, `llama2_7B`, `llama2_70B`, `llama3_8B`, `llama3_70B`, `gemma4_26B`, `gemma4_31B`, `mixtral_8x7B`, `qwen3_14B`, `qwen3_30B_A3B`), and `<precision>` is `bf16`, `fp8` (MI355X), or `nanoo_fp8` (MI300X/MI325X).

#### Example commands

1. **Multi-node training with the Llama 2 7B model on 2 nodes:**

```bash
./primus-cli --config my_maxtext_config.yaml slurm srun -N 2 \
  -- train pretrain --config examples/maxtext/configs/MI300X/llama2_7B-bf16-pretrain.yaml
```

2. **Multi-node training with the Llama 2 70B model on 4 nodes:**

```bash
./primus-cli --config my_maxtext_config.yaml slurm srun -N 4 \
  -- train pretrain --config examples/maxtext/configs/MI300X/llama2_70B-bf16-pretrain.yaml
```

3. **Multi-node training with the Llama 3 8B model on 2 nodes:**

```bash
./primus-cli --config my_maxtext_config.yaml slurm srun -N 2 \
  -- train pretrain --config examples/maxtext/configs/MI300X/llama3_8B-bf16-pretrain.yaml
```

4. **Multi-node training with the Llama 3 70B model on 8 nodes:**

```bash
./primus-cli --config my_maxtext_config.yaml slurm srun -N 8 \
  -- train pretrain --config examples/maxtext/configs/MI300X/llama3_70B-bf16-pretrain.yaml
```

5. **Multi-node training with the Llama 3.1 405B model on MI355X (gfx950) with 8 nodes:**

```bash
./primus-cli --config my_maxtext_config.yaml slurm srun -N 8 \
  -- train pretrain --config examples/maxtext/configs/MI355X/llama3.1_405B-bf16-pretrain.yaml
```

---

## Profiling with JAX XPlane Profiler

MaxText has built-in XPlane profiling support via JAX's profiler. Traces capture GPU kernel timelines, RCCL collectives, HLO graphs, and more. The output can be viewed in TensorBoard's Trace Viewer or analyzed with TraceLens.

### Key MaxText profiler flags

The following MaxText config keys control profiling:

```text
profiler=xplane                    # Use xplane format (produces .xplane.pb files)
skip_first_n_steps_for_profiler=2  # Skip compilation/warmup steps
profiler_steps=5                   # Number of steps to profile
upload_all_profiler_results=True   # Save all GPU profiles (not just GPU0)
```

**Choosing step counts:**

- `steps` should be greater than `skip_first_n_steps_for_profiler` + `profiler_steps` (for example, `steps=12` with `skip=2` and `profile=5` gives 5 warmup + 5 profiled + 2 cooldown)
- `skip_first_n_steps_for_profiler=2` skips step 0 (compilation) and step 1 (warmup)
- `profiler_steps=5` is typically enough; more steps mean larger `.xplane.pb` files

### Enabling the profiler in an experiment config

The Primus MaxText experiment configs (`examples/maxtext/configs/<DEVICE>/<model>-<precision>-pretrain.yaml` in your Primus checkout) already include a `profiler` key under `overrides` (set to `""` by default). To profile a config without passing flags on every launch, edit its `overrides` block and set the profiler fields:

```yaml
profiler: "xplane"
skip_first_n_steps_for_profiler: 2
profiler_steps: 5
upload_all_profiler_results: True
steps: 12
```

Then run the config as usual:

```bash
./primus-cli direct -- train pretrain \
  --config examples/maxtext/configs/MI300X/llama3_8B-bf16-pretrain.yaml
```

Profile output will be written under the `base_output_directory` specified in the YAML (see [Output structure](#output-structure) below).

### Example: profile a model standalone in Docker

```bash
#!/bin/bash
set -e

IMAGE="$1"       # Docker image, for example rocm/jax-training:maxtext-v26.11
TAG="$2"         # Short tag for output folder, for example v26.9_llama2_7b
PROFILE_DIR="/path/to/profiles/${TAG}"

mkdir -p "${PROFILE_DIR}"

docker run --rm --privileged --network=host \
  --device=/dev/dri --device=/dev/kfd --ipc=host \
  -v "${PROFILE_DIR}:/mnt/profile" \
  "${IMAGE}" bash -c '
export XLA_PYTHON_CLIENT_MEM_FRACTION=.97
export LD_LIBRARY_PATH=/usr/local/lib/:/opt/rocm/lib:$LD_LIBRARY_PATH
export XLA_FLAGS="--xla_gpu_enable_latency_hiding_scheduler=True --xla_gpu_enable_command_buffer= <your other XLA flags>"
export GPU_MAX_HW_QUEUES=2
# On MI355X (gfx950), disable RCCL WarpSpeed to avoid NaN losses (no-op on MI300X)
export RCCL_WARP_SPEED_AUTO=0

cd /workspace/maxtext

python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=profile \
  base_output_directory=/mnt/profile \
  hardware=gpu \
  steps=12 \
  model_name=<your-model> \
  dataset_type=synthetic \
  enable_checkpointing=False \
  enable_goodput_recording=False \
  monitor_goodput=False \
  <your model-specific flags> \
  profiler=xplane \
  skip_first_n_steps_for_profiler=2 \
  profiler_steps=5 \
  upload_all_profiler_results=True
' 2>&1 | tee "${PROFILE_DIR}/run.log"

echo "Profile files:"
find "${PROFILE_DIR}" -name "*.xplane.pb" -o -name "*.trace.json.gz" 2>/dev/null
```

### Output structure

MaxText writes profiles in TensorBoard format:

```text
<base_output_directory>/
└── profile/
    └── tensorboard/
        └── plugins/
            └── profile/
                └── <YYYY_MM_DD_HH_MM_SS>/
                    ├── <hostname>.xplane.pb      # Raw XPlane proto (GPU timelines)
                    ├── <hostname>.trace.json.gz  # Trace viewer data
                    └── *.hlo_proto.pb            # HLO graphs for each compiled module
```

### Viewing traces in TensorBoard

```bash
pip install tensorboard tensorboard-plugin-profile

# Point --logdir at the directory containing the tensorboard/ folder
tensorboard --logdir /path/to/profiles/<TAG>/profile --port 6006
```

Navigate to **Profile > Trace Viewer** in the TensorBoard UI.

**Tips:**

- Zoom into a single training step (skip the first profiled step as it may have residual warmup)
- Look at individual GPU streams to see compute/RCCL overlap

### Keeping profile files small

- Use `profiler_steps=5` (not more) to keep `.xplane.pb` under approximately 100 MB
- Too many steps can produce files over 500 MB that TensorBoard struggles to load
- `enable_checkpointing=False` avoids checkpoint I/O noise in the trace
- `dataset_type=synthetic` eliminates data loading variability

---

## Profiling with rocprofv3

If you need to collect a trace and the JAX profiler isn't working, you can use `rocprofv3` as a temporary workaround:

```bash
rocprofv3 --hip-trace --kernel-trace --memory-copy-trace --rccl-trace --output-format pftrace -d ./v3_traces -- python3 app.py
```

- Replace `python3 app.py` with any command line command that you want to run, such as `./primus-cli direct -- train pretrain --config examples/maxtext/configs/MI300X/llama2_7B-bf16-pretrain.yaml` (run from your Primus checkout).
- You can set the directory where you want the `.json` traces to be saved using `-d <TRACE_DIRECTORY>`.
- The resulting traces can be opened in [Perfetto](https://ui.perfetto.dev/).

---

## Related documentation

- [End-to-end training recipes](./end-to-end-training-recipes.md)
- [Pretraining workflows](./pretraining.md)
- [MaxText parameters](../03-configuration-reference/maxtext-parameters.md)
- [CLI reference](./cli-reference.md)
- [Multi-node networking](../04-technical-guides/multi-node-networking.md)
