# DLRMv4 MLPerf Training (HSTU on yambda-5b)

MLPerf Training `dlrmv4` on 1, 2, 4 or 8 MI355X nodes (8 GPUs each) with Primus: an
HSTU sequential ranking model trained in streaming order on the
[Yambda-5b](https://huggingface.co/datasets/yandex/yambda) music dataset until the
eval AUC reaches 0.75.

## Setup

### Configuration

- **Model**: HSTU ranker (generative recommenders), native FP8 / MXFP6 + BF16 configuration, Triton / FlyDSL / HIP kernels
- **Training**: streaming, daily windows 0-298 in time order, 24k-step warmup. One-node default: global batch 8192 (1024 per GPU), LR 1e-6; eight-node recipe: global batch 16384 (256 per GPU), LR 2e-6.
- **Eval**: a fixed held-out day (window 299, 2,058,204 samples) every 0.1% of the data, first eval by the MLPerf rule; target AUC 0.75
- **Backend**: `recommendation`, model family `dlrm_v4`
  (`primus/backends/recommendation/`). The model, kernel and precision settings
  are the trainer's gin file
  `primus/backends/recommendation/dlrm_v4/src/generative_recommenders/dlrm_v4/train/gin/yambda_5b.gin`.
  User guide and benchmark reference:
  [docs/04-technical-guides/recommendation](../../../docs/04-technical-guides/recommendation/README.md).
- **Image**: GA `rocm/primus:v26.10`, pinned by the Docker launcher to manifest
  `sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf`.
  Both launchers bind this source checkout over `/workspace/Primus`: the image
  supplies the runtime, while the checkout supplies the new replay table and
  trainer. Use a checkout containing these examples, with its submodules initialized.
  The `recommendation` hook adds `polars-u64-idx`,
  `gin-config` and the MLPerf logging package (all `--no-deps`) and links
  `/opt/rocm` to the image's ROCm, at the first launch in a container. It also
  installs FlyDSL 0.2.4 into `/opt/primus-recommendation/site-packages`, which
  only the trainer puts first on its path. Do not replace the image's torch,
  torchrec, FBGEMM, Triton or RCCL when installing these extra requirements.

### Data

227 GB, ready to train (no preprocessing), from MLCommons:

```bash
export DLRM_DATA_PATH=/data/mlperf_dlrm_v4
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) \
    -d "$DLRM_DATA_PATH" https://training.mlcommons-storage.org/metadata/dlrmv4_dataset.uri
DLRM_DATA_PATH=$DLRM_DATA_PATH bash examples/mlperf/dlrm_v4/data/verify_dataset.sh
```

The trainer reads `processed_5b/hstu_cache_L4086/` and `shared_metadata/`.
Keep the dataset on node-local NVMe: training reads it with random page faults.
To copy it from shared storage to a node:
`DLRM_DATA_SRC=/shared/mlperf_dlrm_v4 bash examples/mlperf/dlrm_v4/data/stage_data_local.sh /mnt/nvme/dlrm_data 4086`.
Building the dataset from the HuggingFace release instead:
`examples/mlperf/dlrm_v4/data/download_dataset.sh` (see the benchmark page).

## Run with Docker (Docker-enabled hosts)

```bash
cd /path/to/Primus

export DATADIR=/mnt/nvme/dlrm_data      # mounted read-only at /data
export LOGDIR=/mnt/nvme/dlrm_results    # mounted at /results

# Optional; these are the defaults.
# Leave CONT unset to use the pinned GA v26.10 default.
export DGXSYSTEM=MI355X_1x8x1
export NEXP=1
# export SEED=731542219                 # default: a random seed per trial
# export CHECK_COMPLIANCE=1             # MLPerf compliance checker per trial

bash examples/mlperf/dlrm_v4/run_with_docker.sh
```

Each trial writes `LOGDIR/mlperf_<date>_<n>.log` (the MLPerf log),
`LOGDIR/train_<date>_<n>.log` and the console log `LOGDIR/<date>_<n>.log`, and
prints `RESULT,DLRM_V4,<seed>,<seconds>,...`.

The container gets no `--privileged` by default (some clusters forbid it). The
cache flush then evicts the dataset's own pages and verifies with `mincore`
that less than 1% is resident; `PRIVILEGED=1` also drops the global page cache.

### Shorter runs

The run shape comes from environment variables (`EXTRA_ENV` passes them in):

```bash
# 200-step throughput check (median global_sps over steps 20-200 in the train log)
EXTRA_ENV="NUM_TRAIN_TS=31 METRIC_LOG_FREQ=20 CLEAR_CACHES=0" bash examples/mlperf/dlrm_v4/run_with_docker.sh
# a few windows with early evals
EXTRA_ENV="NUM_TRAIN_TS=4 METRIC_LOG_FREQ=20 SKIP_EVAL_EPOCH_PCT=0 EVAL_EVERY_DATA_PCT=0.00005 CLEAR_CACHES=0" \
    bash examples/mlperf/dlrm_v4/run_with_docker.sh
```

For a throughput benchmark without the dataset, see
`examples/recommendation/configs/MI355X/dlrm_v4-FP8-pretrain.yaml` (synthetic data;
[docs](../../../docs/04-technical-guides/recommendation/dlrm_v4/README.md#throughput-runs-on-synthetic-data)).

## Run inside an existing container

```bash
docker run -it --device /dev/dri --device /dev/kfd --network host --ipc host \
    --group-add video --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
    -v /path/to/Primus:/workspace/Primus -v /mnt/nvme/dlrm_data:/data:ro -v /mnt/nvme/dlrm_results:/results \
    rocm/primus:v26.9

cd /workspace/Primus
source examples/mlperf/dlrm_v4/config_MI355X_1x8x1.sh
bash examples/mlperf/dlrm_v4/run_and_time.sh
```

or directly: `./primus-cli direct -- train pretrain --config examples/mlperf/dlrm_v4/configs/MI355X/dlrm_v4-yambda5b-mlperf.yaml`.

### Key files

- `configs/MI355X/dlrm_v4-yambda5b-mlperf.yaml`: the experiment (backend `dlrm_v4`; run shape from the environment)
- `config_MI355X_1x8x1.sh`: system configuration and environment
- `config_MI355X_2x8x1.sh`, `config_MI355X_4x8x1.sh`: 2 and 4 nodes (the 1-node file plus what changes with the node count)
- `run_and_time.sh`: timed run inside the container
- `run_with_docker.sh`: host launcher (container, trials, compliance check)
- `data/`: dataset download, verification and staging scripts, checksums
- `primus/configs/modules/recommendation/pre_trainer.yaml`: every backend parameter, with its meaning

## Eight-node recipe

`config_MI355X_8x8x1.sh` is a separate recipe; the default Docker configuration
remains one node. It sets 256 samples/GPU (global batch 16384), dense/sparse LR
`2e-6`, 24000 warmup steps, all 299 training windows, and normal-priority NCCL
streams. It keeps AUC 0.75, eval cadence and the native MLPerf first-eval rule.
`BLAS_WARMUP` and `DLRM_BLAS_REPLAY` default to 1. Replay happens in native INIT
only when the software validators, gfx950 architecture and CU count match the
registered table; check for `[blas-replay] armed` in the training logs. A
mismatched runtime is not made compatible merely by setting those switches.

On eight **Docker-enabled** MI355X hosts, stage the dataset on each local NVMe,
use the same checkout/runtime and working site RDMA configuration on every host,
then run the following on **each host**. Set `NODE_RANK` to a different value
0 through 7 and use the same first-node address, port and seed everywhere:

```bash
export DGXSYSTEM=MI355X_8x8x1
export NODE_RANK=0                    # Change on each host: 0,1,...,7.
export MASTER_ADDR=first-node-address # Routable from all eight hosts.
export MASTER_PORT=29500 SEED=701 NEXP=1
export PRIMUS_HOST="$PWD"
export DATADIR=/mnt/nvme/dlrm_data
export LOGDIR="$PWD/output/dlrm-node-$NODE_RANK"
bash examples/mlperf/dlrm_v4/run_with_docker.sh
```

This starts one local container, not eight remote containers. The trainer
spawns eight GPU workers inside it. Do not wrap each local GPU in another
torchrun or Slurm task. An externally scheduled launch must still invoke only
one wrapper per node. Caller rank/master/port are applied after the configuration;
explicit `EXTRA_ENV` values are applied after those. Multi-node launch rejects
missing rendezvous information and requires a common seed. The eight-node
recipe defaults to seed 701; use the required seed protocol and independently
validate compliance for any formal submission, rather than treating repeated
fixed-seed trials as a submission score.

## Slurm and Apptainer (no Docker)

Prerequisites: an approved eight-node exclusive allocation, eight MI355X GPUs
visible in their original local order on every node, a shared checkout/results
directory, sufficient node-local NVMe and pinned-memory headroom, and the public
Python requirements prepared as wheels below. Use the site's
approved account, partition, image conversion and allocation procedures.

First pull/convert the image in a site-permitted preparation allocation with
enough temporary scratch and RAM (do not convert it on a login node):

```bash
export SIF=/shared/images/primus-v26.10.sif
mkdir -p "$(dirname "$SIF")"
apptainer pull "$SIF" docker://rocm/primus:v26.10@sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf
```

Prepare the four public dependency wheels on an Internet-connected preparation
machine, then copy the wheelhouse to shared storage accessible to every node.
The download explicitly targets Linux x86_64 / CPython 3.12 in the GA image;
the MLCommons wheel is built from the immutable commit behind `6.1.0-rc2`.
Compute nodes do not need GitHub access when this wheelhouse is provided.

```bash
export WHEELHOUSE="$PWD/dlrm-wheelhouse"
mkdir -p "$WHEELHOUSE"
python3 -m pip download --only-binary=:all: --no-deps --dest "$WHEELHOUSE" \
  --platform manylinux_2_27_x86_64 --platform manylinux_2_17_x86_64 \
  --implementation cp --python-version 3.12 --abi cp312 --abi abi3 --abi none \
  gin-config==0.5.0 polars-u64-idx==1.33.1 flydsl==0.2.4
python3 -m pip wheel --no-deps --wheel-dir "$WHEELHOUSE" \
  git+https://github.com/mlcommons/logging.git@8a0cc0558ab498b3b003b106d7eae0de19801876
(cd "$WHEELHOUSE" && sha256sum ./*.whl > SHA256SUMS)
# Copy this directory, including SHA256SUMS, to /shared/dlrm-wheelhouse.
```

Then request eight nodes. Replace the two site/account values before running:

```bash
export DLRM_SLURM_ACCOUNT=your_project
export DLRM_SLURM_PARTITION=your_gpu_partition
salloc --account="$DLRM_SLURM_ACCOUNT" --partition="$DLRM_SLURM_PARTITION" \
  --nodes=8 --ntasks-per-node=1 --gpus-per-node=8 --exclusive --time=02:30:00

# Inside the granted allocation, from the shared Primus checkout:
export PRIMUS_HOST="$PWD"
export SIF=/shared/images/primus-v26.10.sif
export DLRM_DATA_SRC=/shared/mlperf_dlrm_v4  # Downloaded dataset described above.
# Set this to an existing, writable node-local NVMe mount on every node.
: "${DLRM_NODE_LOCAL_ROOT:?Set the node-local storage root for this allocation}"
export DATADIR="$DLRM_NODE_LOCAL_ROOT/$SLURM_JOB_ID/dlrm-data"
export DLRM_CACHE_ROOT="$DLRM_NODE_LOCAL_ROOT/$SLURM_JOB_ID/dlrm-cache"
export LOGDIR="$PWD/output/dlrm8x8-$SLURM_JOB_ID"
export DLRM_WHEELHOUSE=/shared/dlrm-wheelhouse
(cd "$DLRM_WHEELHOUSE" && sha256sum -c SHA256SUMS)
export SEED=701
bash examples/mlperf/dlrm_v4/run_with_apptainer_slurm.sh --prepare-only
bash examples/mlperf/dlrm_v4/run_with_apptainer_slurm.sh
```

Preparation installs the repository's public extra requirements with `--no-deps`
into user-writable per-node targets and stages the dataset without deleting an
existing copy. If it is already staged, omit `DLRM_DATA_SRC`. No internal package
directory is needed. The launcher mounts a user-owned SDK alias at `/opt/rocm`
whose links point into this SIF's own ROCm SDK; it does not modify the SIF, write
to root-owned `/opt`, or require fakeroot. Dependencies persist within the job;
each invocation gets separate compiler caches and `/tmp`. Package preparation
does not execute the model or move model warmup outside native INIT.

With `DLRM_WHEELHOUSE`, all four packages are installed using standard pip
`--no-index`/`--find-links`; the logging wheel bypasses the hook's normal Git
clone. Exactly one `mlperf_logging-*.whl` is required. The hook checks its
installed archive SHA256 before reusing it. Without a wheelhouse, the original
online installation path remains available and needs Python-index/GitHub
access. `MLPERF_LOGGING_WHEEL` is the underlying optional hook input.

Network setup is operator supplied. The wrapper does not select a transport,
HCA family, GID, queue setting or host provider library. Validate connectivity
and GPU-to-NIC topology for the allocation before training. For example, use
Apptainer's standard `APPTAINERENV_NCCL_*` / `APPTAINERENV_RCCL_*` variables to
pass your validated communication settings through `--cleanenv`. When the
runtime needs host RDMA providers, use `APPTAINER_CONTAINLIBS` for the required
absolute library paths and `APPTAINER_BINDPATH` for their configuration directory.
Use only paths and settings supported by the container and your environment.

Optional per-worker binding is available through `DLRM_LOCAL_RANK_HCA_PREFIX`
and `DLRM_LOCAL_RANK_HCA_PORT` (default port 1). Set the prefix only after
verifying that physical GPU `i` is paired with device `<prefix><i>` on every
node; this is an explicit mapping contract, not automatic topology discovery.
The helper verifies the chosen device/port and rejects GPU masking/reordering.
Leave the prefix unset to retain the runtime's HCA selection. These optional
variables can be supplied before the two wrapper calls above; no machine-specific
profile or provider path is enabled by default. Pinned-data memory headroom
also follows the native model default; use
`APPTAINERENV_DL_PIN_PREWARM_HEADROOM_GIB` only after sizing available host memory.

The Slurm wrapper checks eight distinct nodes and launches one task per node,
each with eight GPUs. It uses `SLURM_NODEID` for node rank and explicitly passes
the shared master address/port through Apptainer's clean environment. Logs are
separate under `$LOGDIR/<run-id>/node<rank>/`; node 0 also runs the MLPerf
compliance checker. Inspect the original `run_start`/`run_stop` and AUC events,
not the wrapper's whole-process `RESULT` duration, for time to target. These are
reproduction inputs, not a promised percentage or an accepted MLPerf score.

## Notes

- **Process model**: the trainer starts one process per GPU itself, so
  `primus-cli direct` runs one Primus process per node (the `recommendation`
  prepare hook selects single mode), not a torchrun fan-out.
- **Page cache (C1)**: with `CLEAR_CACHES=1` the dataset is evicted and verified
  before INIT; with `WARM_CACHE_AFTER_RUN_START=1` a background reader on every
  node streams the node's copy back into the page cache once the node's ranks are
  past `run_start`, so all of that I/O is in the timed region. Cold random reads
  cannot feed 8 MI355X GPUs from network-attached NVMe. Disclose the in-run reader
  in a submission.
- **Transparent huge pages**: `NUMPY_MADVISE_HUGEPAGE=0` (set by the config and
  the backend) keeps numpy from asking for huge pages; with THP `defrag=madvise`
  a fragmented host otherwise stalls all ranks at once.
- **Image stack**: never reinstall torch, FBGEMM or torchrec, and install
  extras with `--no-deps`; otherwise pip pulls a CUDA / CPU torch over the ROCm
  build. Stock `polars` silently overflows on yambda-5b: the hook installs
  `polars-u64-idx`. Do not set `TRITON_LIBHIP_PATH` (Triton needs a name ending
  in `.so`; TheRock ships `.so.7`).
- **First run in a container** builds the trainer's HIP extensions under
  `/tmp/dlrm_hstu_*` before `run_start` (init ~3-7 min); later runs reuse them.
  Use a fresh container (or `/tmp`) after changing the image: builds are reused
  when the sources match, even across stacks.
- **Per-stack tables and pins**: the BLAS replay and HIP preload tables and the
  FP8 BLAS solution pins are recorded for one software stack and turn themselves
  off on another (the Triton spec replay is keyed by Triton version instead): library loads then stall the timed
  region (five 3-6 s stalls, ~19 s, before the v26.9 tables) and the X2L-B
  fused backward fails closed. After an image change, re-record them with
  `tools/recommendation/dlrm_v4/record_stack_tables.sh` and check the m4 lines of
  a full run; see
  [Updating the image](../../../docs/04-technical-guides/recommendation/dlrm_v4/README.md#updating-the-image).
- **GPU hardware queues**: the experiment yaml sets `GPU_MAX_HW_QUEUES=4` (the HIP
  default) over Primus' runner default of 2 (+0.44%). Keep
  `TORCH_NCCL_HIGH_PRIORITY=1` (Primus' default) on one node: with 2 queues,
  normal-priority NCCL streams cost 5.1%. The 2- and 4-node configs set 0 (below).
- **Multi-node**: `config_MI355X_2x8x1.sh` / `config_MI355X_4x8x1.sh`, one Primus
  process per node. Under Slurm, `run_and_time.sh` and primus-cli take `NNODES`,
  `NODE_RANK` and `MASTER_ADDR` from `SLURM_*` (pass `MASTER_ADDR` into a container
  without `scontrol`); elsewhere set them per node before sourcing the config. The
  configs set the MLPerf RCP LR (2e-6 at 2 nodes, 4e-6 at 4 nodes) and
  `TORCH_NCCL_HIGH_PRIORITY=0`, as in the MLPerf submission version: with Primus'
  default of 1, on v26.9 the ProcessGroupNCCL stream shares a hardware (HSA) queue
  with the train pipeline's data-dist stream, each step's splits copy waits behind
  the backward collectives, and time to target was longer than the submission
  version's; with 0 it is shorter (see the comment in `config_MI355X_2x8x1.sh`).
