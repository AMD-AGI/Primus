# FLUX.1-Schnell MLPerf on MI355X (Primus)

> [!IMPORTANT]
> To reproduce the MLPerf Training v6.1 submission numbers for FLUX.1, use the `rocm/primus:v26.9` image and check out Primus commit [`ad2fd2b6150b61afdce6deed5fb799ca8f35a23f`](https://github.com/AMD-AGI/Primus/commit/ad2fd2b6150b61afdce6deed5fb799ca8f35a23f) (`fix(sdma): attach FSDP2 copy-engine all-gather reliably in TorchTitan and Flux, etc (#1511)`) or a later commit on `main`. That commit includes the SDMA all-gather fix and the FLUX launcher changes in `config_common.sh`, `run_with_docker.sh`, and `run_with_docker_slurm.sh`. Earlier commits do not include these changes.

MLPerf Training Flux.1-Schnell on **MI355X** via the in-tree diffusion backend and `primus-cli`.

Precision defaults are in `config_common.sh`: MXFP4 `dgrad,wgrad` with A6W4 forward, fused norm/RoPE, FlyDSL attention, local AdamW, and the SDMA all-gather. The 6.1 disclosure defaults are mxfp4 linear, bfloat16 attention, and mxfp4 communication. Target validation loss is `0.586`. An evaluation runs every 262,144 training samples.

## Key files

- `flux.1_schnell_t2i-pretrain.yaml` — pretrain config (`EXP` inside the container)
- `config_common.sh` — shared Flux flags
- `config_MI355X_1x8x32.sh` — 1 node
- `config_MI355X_4x8x32.sh` — 4 nodes
- `config_MI355X_8x8x32.sh` — 8 nodes
- `run_with_docker.sh` — single-node host launcher (N timed trials)
- `run_with_docker_slurm.sh` — one container per node, used by `job.sh`
- `run_and_time.sh` — timed run inside the container
- `job.sh` — `sbatch` wrapper for the multinode launcher
- `runtime_tunables.sh` — host CPU/THP/cache tuning
- `scripts/download_ref_data.sh` — optional download of the preprocessed dataset
- `scripts/stage_dataset_local.sh` — copy the dataset onto node-local disk

## Configurations

`DGXSYSTEM` selects `config_${DGXSYSTEM}.sh`. Each file sets the node count and the global batch, then sources `config_common.sh`.

| Config | Nodes × GPUs | Local batch | Grad accum | Global batch | LR | Eval every |
|--------|-------------:|------------:|-----------:|-------------:|----|-----------:|
| `config_MI355X_1x8x32.sh` | 1 × 8 | 32 | 2 | 512 | 0.0002 | 512 steps |
| `config_MI355X_4x8x32.sh` | 4 × 8 | 32 | 1 | 1024 | 0.00025 | 256 steps |
| `config_MI355X_8x8x32.sh` | 8 × 8 | 32 | 1 | 2048 | 0.00027 | 128 steps |

Eval step count is `262144 / global batch`. The 4-node config switches the forward to FP8 at step 7325. The 8-node config switches at step 4150 and defaults `DP_REPLICATE=2`.

## Data

`DATADIR` must contain the three preprocessed directories:

```text
$DATADIR/
├── cc12m_preprocessed/
├── coco_preprocessed/
└── empty_encodings/
```

Inside the container they are `/dataset/cc12m_preprocessed`, `/dataset/coco_preprocessed`, and `/dataset/empty_encodings`.

Downloading is optional when those directories are already on shared storage. The preprocessed set is about 2.5 TB. To fetch it once:

```bash
cd examples/mlperf/flux1
PREPROCESSED_PATH=/path/to/flux1/data ./scripts/download_ref_data.sh
```

Point `DATADIR` at that path. Preprocessing details are in the [MLPerf text-to-image instructions](https://github.com/mlcommons/training/tree/master/text_to_image#preprocessing).

## Single node

From the Primus repo root, on the compute node:

```bash
export CONT=rocm/primus:v26.9
export DGXSYSTEM=MI355X_1x8x32
export DATADIR=/path/to/flux1/data
export LOGDIR=/path/to/results
export NEXP=1
bash examples/mlperf/flux1/run_with_docker.sh
```

`NEXP=10` is the submission trial count. A short smoke test:

```bash
export MAX_STEPS=6
export NEXP=1
bash examples/mlperf/flux1/run_with_docker.sh
```

Each trial writes `${LOGDIR}/<DATESTAMP>_<N>.log`. The MLPerf log is `${LOGDIR}/mlperf_logging.out`. The diffusers recipes set `primus_diffusion_mlperf.log_exists: append`, so a trial does not stop at setup because that file already holds the earlier trials: with `NEXP` above 1 it holds all of them. `run_with_docker_slurm.sh` cuts each trial's part out of it into the trial's `<DATESTAMP>_<N>.log`; `run_with_docker.sh` does not (there the `.log` is the trial's console output).

Optional settings of `run_with_docker.sh`:

| Variable | Effect |
|----------|--------|
| `PRIMUS_HOST=<checkout>` | Mount that Primus checkout over the image's `/workspace/Primus` (default: the image's Primus) |
| `SEED=<n>` | The seed of a single trial (`NEXP=1`). With more trials, each keeps its own seed, derived from `ROOT_SEED` |
| `CONT_LABEL=KEY=VALUE` | A docker label on the container |
| `RUN_RUNTIME_TUNABLES=0` | Skip `runtime_tunables.sh` (host tuning through `sudo`) |

`tools/perf` runs this recipe as its `mlperf` benchmark `flux1` (see [tools/perf/README.md](../../../tools/perf/README.md)).

| Host | Container |
|------|-----------|
| this example directory | `/workspace/code` |
| `DATADIR` | `/dataset` |
| `LOGDIR` | `/results` |

## Multiple nodes

Stage the dataset onto each node's local disk, then submit one task per node. `job.sh` checks that the allocation size matches `NNODES` from the sourced config.

```bash
cd examples/mlperf/flux1
export CONT=rocm/primus:v26.9
export DATADIR=/path/to/flux1/data
export LOGDIR=/path/to/results
source config_MI355X_4x8x32.sh
sbatch --nodes=$NNODES job.sh
```

Eight nodes is the same command after `source config_MI355X_8x8x32.sh`.

From inside an existing allocation, skip `sbatch` and run the per-node script directly:

```bash
export CONT=rocm/primus:v26.9
export DGXSYSTEM=MI355X_4x8x32
export DATADIR=/path/to/flux1/data
export LOGDIR=/path/to/results
srun --ntasks-per-node=1 bash examples/mlperf/flux1/run_with_docker_slurm.sh
```

`run_with_docker_slurm.sh` starts one container per node. `torchrun` inside `primus-cli` creates the eight GPU workers. Rank 0 is the first host in the allocation. Set `FLUX_STAGE_LOCAL=0` to read `DATADIR` directly instead of the node-local copy.

## Diffusers-backend recipe: A6W4

This recipe runs the Flux model of the diffusers path of the in-tree diffusion backend (`framework: diffusion`,
`model: flux.1_schnell_diffusers.yaml`, package `primus/backends/diffusion/diffusers`). The recipe above runs the native path of
the same backend (`model: flux.1_schnell_t2i.yaml`) and is the one the v6.1 native submission ran. The A6W4 recipe copies the
numbers of that submission: the MXFP6 activation x MXFP4 weight forward, the MXFP4 backward, FSDP2 with the pre-quantized weight
gather and, from the switch step, the delayed tensorwise FP8 forward.

> [!NOTE]
> This recipe has run only as a short 2-GPU smoke, at an earlier head of this branch, on a reduced Flux with synthetic latents on torch 2.15,
> including `all_gather_backend: rccl_sdma` with the FP8 payloads across the switch. That smoke had the recipe's fused Flux keys and
> `torch.compile` (the `combo_kernels` option only) on. It did not run in MLPerf mode, so the warm-up's second compile pass in the
> switched forward has not run on a GPU, it did not set the other two Inductor options of the YAML or read the MLPerf data, and it did
> not run at full size or on more than one node. The YAML sets
> `all_gather_backend: rccl_sdma`: from the switch step the copy-engine gather carries the FP8 payloads, and the setup checks
> accept that pair. Do not quote a time-to-train for it.

The pre-quantized gather follows the torch, with no key in the YAML (`mxfp6_prequant_gather_one_pass_copy_out` stays at its default, on). Where
FSDP2 has the `AllGatherInput` records (torch 2.16), the A6W4 payloads are uint8 and Primus-Turbo's one-pass copy-out is installed. Where it has not
(torch 2.14, 2.15), the A6W4 payloads and, from the switch step, the FP8 payloads are flat bf16 views gathered rank-major with torch's own copy-out,
and Primus-Turbo regroups the stacked MXFP4 column slabs where the data gradient reads them; that needs a Primus-Turbo with
`A6W4ShardPacker(..., flat_payloads=True)` and `fp8_h16_col_regroup`, and the build log names the path taken. The rank-major path adds that regroup,
which has not been measured in a training run. A short 2-GPU smoke on torch 2.15 ran the rank-major path on the reduced Flux, also together with
`all_gather_backend: rccl_sdma` and across the A6W4 to FP8 switch, with finite loss and gradient norm; it did not compare the run with the K-major gather.

A CPU test, `tests/unit_tests/backends/diffusion/diffusers/mlperf/test_recipe_setup_a6w4.py` (run in the `--dist-only` pass, as it starts a
shell), sources each `config_*_diffusers_a6w4.sh` and runs the trainer's setup checks on the recipe YAML it selects (every key declared, run
options, sharding rules, MLPerf mode and its precision disclosure, the FP8 switch and the copy-engine gather it accepts, compile options)
and the batch, LR and warm-up the config sets. It does not cover the Primus-Turbo A6W4 op probe, which runs at model build and needs a
GPU, or the copy-engine gather itself.

Files (added):

- `flux.1_schnell_t2i_diffusers-a6w4-pretrain.yaml` -- the recipe: precision, sharding, fused ops, compile, attention and the MLPerf harness
- `config_MI355X_{1,4,8}x8x32_diffusers_a6w4.sh` -- node count, batch, LR, warm-up, step cap and the FP8 switch step
- `config_common_diffusers.sh` -- the runtime settings the diffusers recipes share (paths, offline flags, MLLOG names, ROCm / RCCL tunables)

`config_common.sh` is not sourced: it sets about 80 `FLUX_*` variables for the native backend, and Primus-Turbo reads some of
them to select kernels. The launchers, `job.sh`, `runtime_tunables.sh`, `requirements.txt` and `scripts/` are the same ones the
native recipe uses: `DGXSYSTEM` picks `config_${DGXSYSTEM}.sh`, which sets `EXP` to the YAML. The config scripts set only
variables the launchers already read; the recipe is in the YAML.

| Config | Nodes × GPUs | Local batch | Grad accum | Global batch | LR | Warm-up | Cap (steps) | Eval every | Forward switches to FP8 |
|--------|-------------:|------------:|-----------:|-------------:|----|--------:|------------:|-----------:|------------------------:|
| `config_MI355X_1x8x32_diffusers_a6w4.sh` | 1 × 8 | 32 | 2 | 512 | 0.0002 | 1600 | 30000 | 512 steps | never |
| `config_MI355X_4x8x32_diffusers_a6w4.sh` | 4 × 8 | 32 | 1 | 1024 | 0.00025 | 1600 | 30000 | 256 steps | step 7325 |
| `config_MI355X_8x8x32_diffusers_a6w4.sh` | 8 × 8 | 32 | 1 | 2048 | 0.00027 | 0 | 30000 | 128 steps | step 4150 (`DP_REPLICATE=2`) |

These are the values of the native `config_MI355X_<n>x8x32.sh`. The 1-node row is the MLPerf Flux reference row for global
batch 512 (LR 2.0e-4, warm-up 1600). **The 4- and 8-node LR and warm-up are not anchored to the MLPerf reference convergence
points (RCPs):** they are the native configs' values, and the reference rows are LR 2.5e-4 with warm-up 800 at global batch
1024 and LR 2.5e-4 with warm-up 0 at 2048 (the 4-node warm-up of 1600 and the 8-node LR of 2.7e-4 differ). The caps are
not run lengths: the run stops at the target loss `0.586`. The eval interval is 262,144 samples (MLPerf closed division).

| Forward | Backward | Sharding | Weight gather | Attention |
|---------|----------|----------|---------------|-----------|
| MXFP6 activation × MXFP4 weight; delayed FP8 from the switch step | MXFP4 | FSDP2 (HSDP at 8 nodes), fp32 master weights, bf16 reduce | pre-quantized, copy-engine | `flash` (Primus-Turbo `flash_attn_func` on aiter FMHA v3) |

Differences from the native submission: the attention kernel, the dtype of the objective's tensors and, for speed only, the
copy-engine gather and the Inductor options. The native submission ran its FlyDSL attention; this recipe runs the Primus-Turbo
`flash_attn_func` kernel (aiter FMHA v3). Both are bf16, so the disclosed attention precision is the same. This recipe attaches
the copy-engine gather to both block stacks, where native attaches `single_blocks` only, and sets its own Inductor options
(native sets `TORCH_COMPILE_MODE=max-autotune-no-cudagraphs`). The native submission computes the posterior sample, the noise,
`x_t` and the target in bf16, outside autocast. This recipe keeps fp32 master weights and runs the step under bf16 autocast,
where `exp` runs in float32, so its objective computes those four tensors in float32 (the loss is float32 in both). The effect
has not been measured.

Data: the same `DATADIR` layout, `scripts/download_ref_data.sh` and `scripts/stage_dataset_local.sh` as above.

The image and the Primus / Primus-Turbo checkout must contain the diffusers backend and the Primus-Turbo ops this recipe calls;
the `rocm/primus:v26.9` pin above is the native recipe's. `<IMAGE>` and `<PRIMUS_CHECKOUT>` below stand for them.

```bash
export CONT=<IMAGE>
export DATADIR=/path/to/flux1/data
export LOGDIR=/path/to/results
export PRIMUS_HOST=<PRIMUS_CHECKOUT>

# one node
export DGXSYSTEM=MI355X_1x8x32_diffusers_a6w4
export NEXP=1
bash examples/mlperf/flux1/run_with_docker.sh

# four nodes (eight nodes: source config_MI355X_8x8x32_diffusers_a6w4.sh)
cd examples/mlperf/flux1
source config_MI355X_4x8x32_diffusers_a6w4.sh
sbatch --nodes=$NNODES job.sh
```

A short smoke run is `MAX_STEPS=6 NEXP=1`, as for the native recipe. The per-config values can be overridden the same way (`LR`,
`WARMUP_STEPS`, `MAX_STEPS`, `DP_REPLICATE`, `FLUX_FPROP_SWITCH_STEP`); YAML keys can be overridden with `EXTRA_ARGS`.
`FLUX_FPROP_SWITCH_STEP` keeps its native meaning (the step the forward switches to FP8; unset in the 1-node config) and feeds
`primus_diffusion_precision.fprop_switch_step`. The banner of `run_and_time.sh` prints the native `FLUX_*` settings (GEMM,
MXFP4), which mean nothing for this recipe except the `FP8 fwd` line; the recipe in force is the YAML named on the `Config:` line.

## Inside an existing container

```bash
export DGXSYSTEM=MI355X_1x8x32
export SEED=10007
source /workspace/code/config_${DGXSYSTEM}.sh
bash /workspace/code/run_and_time.sh
```

`run_and_time.sh` prints `RESULT,FLUX1,,<seconds>,AMD,<start time>` when the trial finishes.

## Diffusers-backend recipe: A6W6

This recipe runs the Flux model of the diffusers path of the in-tree diffusion backend (`framework: diffusion`,
`model: flux.1_schnell_diffusers.yaml`, package `primus/backends/diffusion/diffusers`). The recipe at the top of this file runs the native path of
the same backend (`model: flux.1_schnell_t2i.yaml`). The A6W6 recipe copies the numbers of the Primus Megatron backend's
4-node FLUX.1 MLPerf v6.1 submission: MXFP6 forward, MXFP4 backward, `zero1_flat` sharding (DDP with a distributed optimizer),
pre-quantized weight gather.

> [!NOTE]
> This recipe has not run on a GPU yet, and `zero1_flat` has not run on more than one node. Do not quote a time-to-train for it.

A CPU test, `tests/unit_tests/backends/diffusion/diffusers/mlperf/test_recipe_setup.py`, sources each `config_*_diffusers_*.sh` and runs the
trainer's setup checks on the recipe YAML it selects (every key declared, run options, sharding rules, MLPerf mode and its precision
disclosure, compile options) and the batch, LR and warm-up the config sets (and `zero1_flat` for the A6W6 configs). It does not cover the Primus-Turbo `main_grad` API probe,
which needs a GPU. Any other diffusers recipe with node configs of this name is picked up by it.

Files (added):

- `flux.1_schnell_t2i_diffusers-a6w6-pretrain.yaml` -- the recipe: precision, sharding, fused ops, compile, attention and the MLPerf harness
- `config_MI355X_1x8x32_diffusers_a6w6.sh`, `config_MI355X_4x8x32_diffusers_a6w6.sh` -- node count, batch, LR, warm-up and step cap
- `config_common_diffusers.sh` -- the runtime settings the diffusers recipes share (paths, offline flags, MLLOG names, ROCm / RCCL tunables)

`config_common.sh` is not sourced: it sets about 80 `FLUX_*` variables for the native backend, and Primus-Turbo reads some of
them to select kernels. The launchers, `job.sh`, `runtime_tunables.sh`, `requirements.txt` and `scripts/` are the same ones the
native recipe uses: `DGXSYSTEM` picks `config_${DGXSYSTEM}.sh`, which sets `EXP` to the YAML. The config scripts set only
variables the launchers already read; the recipe is in the YAML.

| Config | Nodes × GPUs | Local batch | Grad accum | Global batch | LR | Warm-up | Cap (steps) | Eval every |
|--------|-------------:|------------:|-----------:|-------------:|----|--------:|------------:|-----------:|
| `config_MI355X_1x8x32_diffusers_a6w6.sh` | 1 × 8 | 32 | 1 | 256 | 0.0002 | 1600 | 80000 | 1024 steps |
| `config_MI355X_4x8x32_diffusers_a6w6.sh` | 4 × 8 | 32 | 1 | 1024 | 0.00025 | 800 | 20000 | 256 steps |

The 4-node row is the Megatron submission's (LR 2.5e-4, warm-up 800). **The 1-node LR 0.0002 and warm-up 1600 are not
RCP-anchored:** the MLPerf Flux reference table has rows for global batch 512, 1024, 2048 and 4096 only, so there is no
reference value for 256. The 1-node row takes the global-batch-512 values; a submission at global batch 256 needs its own RCP
or a convergence no faster than the 512 reference. The caps are not run lengths: the run stops at the target loss `0.586`, and
the 1-node cap (80000 steps = 20.48M samples) is the sample budget of the 4-node cap (20000 × 1024). The eval interval is
262,144 samples (MLPerf closed division).

| Forward | Backward | Sharding | Weight gather | Attention |
|---------|----------|----------|---------------|-----------|
| MXFP6 × MXFP6 | MXFP4 | `zero1_flat`, fp32 master weights, bf16 gradients and reduce | pre-quantized, copy-engine | `flash` (Primus-Turbo `flash_attn_func` on aiter FMHA v3) |

Differences from the Megatron submission:

- The Megatron submission runs the text stream of its joint blocks (MLP fc1 / fc2 and the attention out-projection) in MXFP4
  until step 7325 and then in MXFP6; this recipe runs MXFP6 there throughout.
- Attention is the same kernel as the Megatron submission's. The native submission ran its FlyDSL attention, which this recipe
  does not select.
- The Megatron submission casts its batch to bf16 and computes the posterior sample, the noise, `x_t` and the target in bf16,
  outside autocast. This recipe keeps fp32 master weights and runs the step under bf16 autocast, where `exp` runs in float32, so
  its objective computes those four tensors in float32 (the loss is float32 in both). The effect has not been measured.
- The Megatron submission's Q/K RMSNorms use epsilon 1e-6. This recipe's model config sets `qk_norm_eps: null`, the native
  `nn.RMSNorm(eps=None)` behaviour: the float32 machine epsilon (2^-23, about 1.2e-7), also for bf16 inputs. The effect has not
  been measured.

Data: the same `DATADIR` layout, `scripts/download_ref_data.sh` and `scripts/stage_dataset_local.sh` as above.

The image and the Primus / Primus-Turbo checkout must contain the diffusers backend and the Primus-Turbo ops this recipe calls;
the `rocm/primus:v26.9` pin above is the native recipe's. `<IMAGE>` and `<PRIMUS_CHECKOUT>` below stand for them.

```bash
export CONT=<IMAGE>
export DATADIR=/path/to/flux1/data
export LOGDIR=/path/to/results
export PRIMUS_HOST=<PRIMUS_CHECKOUT>

# one node
export DGXSYSTEM=MI355X_1x8x32_diffusers_a6w6
export NEXP=1
bash examples/mlperf/flux1/run_with_docker.sh

# four nodes
cd examples/mlperf/flux1
source config_MI355X_4x8x32_diffusers_a6w6.sh
sbatch --nodes=$NNODES job.sh
```

A short smoke run is `MAX_STEPS=6 NEXP=1`, as for the native recipe. The per-config values can be overridden the same way (`LR`,
`WARMUP_STEPS`, `MAX_STEPS`); YAML keys can be overridden with `EXTRA_ARGS`. The banner of `run_and_time.sh` prints the native
`FLUX_*` settings (GEMM, MXFP4, FP8 forward switch), which mean nothing for this recipe; the recipe in force is the YAML named on
the `Config:` line.
