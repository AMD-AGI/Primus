#!/bin/bash
# One task and one ROCm container per node. See LORA.md and CONVERGENCE.md.
set -euo pipefail
umask 077
recipe=examples/mlperf/muse_spark_open
system=MI355X_16x8x1_lora
if [[ ${1:-} == --config ]]; then
    system=${2:?Missing config name}
    shift 2
fi
case "$system" in
    MI355X_16x8x1_lora) nodes=16 ;;
    MI355X_16x8x1_sft_curve) nodes=16 ;;
    MI355X_4x8x1_lora_curve) nodes=4 ;;
    *) echo "Unsupported SPUR config $system" >&2; exit 2 ;;
esac

inside() {
    export PATH=/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin
    export PRIMUS_PATH=/workspace/Primus PRIMUS_GPU_MODEL=MI355X
    export PRIMUS_AUTO_INSTALL=0 PRIMUS_AUTO_DEPS_SYNC=0 PYTHONDONTWRITEBYTECODE=1
    export LOGNAME="$USER"
    export HOME=/results/home HF_HOME=/results/home/hf VENV_ACTIVATE=/opt/venv/bin/activate
    export DATADIR=/data LOGDIR=/results PYTHONUNBUFFERED=1
    mkdir -p "$HF_HOME" /results/logs /results/predictions
    cd "$PRIMUS_PATH"
    export PYTHONPATH="/workspace/logging:$PRIMUS_PATH:$PRIMUS_PATH/third_party/Megatron-LM:$PRIMUS_PATH/third_party/Megatron-Bridge/src:${PYTHONPATH:-}"
    source "$recipe/config_${system}.sh"
    [[ "$NNODES" == "$nodes" ]] || { echo "Node count mismatch for $system" >&2; exit 2; }
    export EXTRA_ARGS="--sft_eval_predictions_dir /results/predictions $EXTRA_ARGS"
    # Warm the per-node AITER cache before the eight workers start together.
    python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import os
import shutil

import mlperf_logging.mllog
import torch
from transformers import AutoProcessor

assert torch.cuda.device_count() == 8
jit = Path(find_spec("aiter").origin).parent / "jit"
cache = Path.home() / ".aiter" / "jit"
shutil.copytree(jit, cache, dirs_exist_ok=True)
(cache / "build").mkdir(exist_ok=True)
AutoProcessor.from_pretrained(os.environ["MUSE_SPARK_HF_PATH"], local_files_only=True)
PY
    touch "/ready/node.$NODE_RANK"
    wait_for_nodes /ready/node
    bash "$recipe/run_and_time.sh"
}

wait_for_nodes() {
    local prefix=$1 files i
    for ((i=0; i<240; i++)); do
        files=("$prefix".*)
        if ((${#files[@]} == nodes)); then return; fi
        if compgen -G "${prefix%/*}/failed.*" >/dev/null; then break; fi
        sleep 5
    done
    echo "Missing peers for $prefix" >&2
    return 1
}

node() {
    local root=$1 model=$2 ckpt=$3 data=$4 logging=$5 out=$6 job=$7 seed=$8
    shift 8
    local rank=${SLURM_PROCID:-${SPUR_PROCID:?}} topo=/etc/crusoe/rccl_topo/mi355x-288gb-ib.xml
    local run="$out/node-$rank" nic port addr hca entry
    [[ $rank =~ ^[0-9]+$ ]] && ((10#$rank < nodes)) || return 2
    mkdir -p "$run/data"
    exec > >(tee "$run/console.log") 2>&1
    # Use the intersection of active RoCE rails across hosts.
    if ((rank == 0)); then
        addr=$(ip -o -4 addr show dev ens3 | awk 'NR==1 {split($4,a,"/"); print a[1]}')
        test -n "$addr"
        echo "$addr" > "$out/master"
    fi
    for nic in ionic_{0..7}; do
        port=/sys/class/infiniband/$nic/ports/1
        if grep -q '4: ACTIVE' "$port/state" && [[ $(cat "$port/gids/1") == fc* ]] &&
            grep -q 'RoCE v2' "$port/gid_attrs/types/1"; then
            echo "$nic:1"
        fi
    done > "$run/ports"
    mv "$run/ports" "$out/ready/ports.$rank"
    wait_for_nodes "$out/ready/ports"
    hca=$(sort "$out"/ready/ports.* | uniq -c | awk -v n="$nodes" '$1==n {print $2}' | paste -sd,)
    test -n "$hca" && test -s "$out/master" && test -r "$topo" || return 1
    # A local image or a staged archive avoids concurrent registry pulls.
    if [[ -s "$out/archive" ]] && ! docker image inspect rocm/primus:v26.9 >/dev/null 2>&1; then
        docker image load -i "$(cat "$out/archive")"
        docker image inspect rocm/primus:v26.9 >/dev/null
    fi
    local renders=(/dev/dri/render*) env_args=()
    for entry in "$@"; do env_args+=(-e "$entry"); done
    printf 'root:x:0:0:root:/root:/bin/bash\n%s:x:%s:%s::/results/home:/bin/bash\n' \
        "$(id -un)" "$(id -u)" "$(id -g)" > "$run/passwd"
    docker run --rm --init --label "spur_job_id=$job" --name "muse-$job-$rank" \
        --network=host --ipc=host --device=/dev/kfd --device=/dev/dri --device=/dev/infiniband \
        --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "${renders[0]}")" \
        --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
        -e RUN_UID="$(id -u)" -e RUN_GID="$(id -g)" -e USER="$(id -un)" -e SEED="$seed" -e DGXSYSTEM="$system" \
        -e NODE_RANK="$rank" -e MASTER_ADDR="$(cat "$out/master")" -e MASTER_PORT=29512 \
        -e NCCL_SOCKET_IFNAME=ens3 -e GLOO_SOCKET_IFNAME=ens3 -e NCCL_IB_GID_INDEX=1 \
        -e NCCL_IB_HCA="$hca" -e NCCL_TOPO_FILE="$topo" -v "$topo:$topo:ro" \
        -e USING_AINIC=1 -e RCCL_AINIC_ROCE=1 -e NCCL_ALGO=Ring -e NCCL_PROTO=Simple \
        -e NCCL_NET_PLUGIN=none -e NCCL_DMABUF_ENABLE=0 -e NCCL_NET_GDR_LEVEL=LOC \
        -e NCCL_BUFFSIZE=1048576 -e NCCL_IB_QPS_PER_CONNECTION=1 -e NCCL_MAX_NCHANNELS=8 \
        -e NCCL_MAX_P2P_CHANNELS=4 -e NCCL_P2P_NCHANNELS_PER_PEER=1 "${env_args[@]}" \
        -v "$root:/workspace/Primus:ro" -v "$logging:/workspace/logging:ro" \
        -v "$run:/results" -v "$run/data:/data" -v "$out/ready:/ready" -v "$run/passwd:/etc/passwd:ro" \
        -v "$model:/data/Muse-Spark-Open-816B-A42B:ro" -v "$data:/data/textvqa:ro" \
        -v "$ckpt:/data/megatron_checkpoints/Muse-Spark-Open-816B-A42B_native_torch_dist_vision:ro" \
        --entrypoint /bin/bash rocm/primus:v26.9 -ec '
            export PATH=/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin
            python -m pip install --disable-pip-version-check --no-cache-dir --no-deps --upgrade \
                transformers==5.20.0 tokenizers==0.23.3 huggingface-hub==1.31.0 \
                safetensors==0.8.0 regex==2026.12.10
            exec setpriv --reuid="$RUN_UID" --regid="$RUN_GID" --keep-groups \
                bash /workspace/Primus/examples/mlperf/muse_spark_open/run_with_spur.sh --config "$DGXSYSTEM" --inside
        '
}

case "${1:-}" in
    --inside) inside; exit ;;
    --node)
        shift
        trap 'if (( $? != 0 )); then touch "$6/ready/failed.${SLURM_PROCID:-${SPUR_PROCID:-unknown}}"; fi' EXIT
        node "$@"
        exit ;;
esac

# sbatch runs a spooled copy. Use absolute paths and pass the seed to srun once.
root=${1:?Primus checkout}
model=${2:?HF processor directory}
ckpt=${3:?converted vision checkpoint}
data=${4:?TextVQA directory}
logging=${5:?MLCommons logging checkout}
logs=${6:?output directory}
shift 6
for file in "$root/primus-cli" "$root/third_party/Megatron-LM/megatron/core/__init__.py" \
    "$model/config.json" "$ckpt/latest_checkpointed_iteration.txt" "$ckpt/release/.metadata" \
    "$data/train.jsonl" "$data/validation.jsonl" "$logging/mlperf_logging/__init__.py"; do
    [[ "$file" = /* && -r "$file" ]] || { echo "Missing or relative input $file" >&2; exit 2; }
done
[[ "$logs" = /* ]] || { echo "Supply an absolute output directory" >&2; exit 2; }
for entry in "$@"; do
    if [[ "$system" == *_curve && "$entry" != PRIMUS_LR=* && "$entry" != PRIMUS_MIN_LR=* ]]; then
        echo "Curve configs only accept PRIMUS_LR and PRIMUS_MIN_LR overrides" >&2
        exit 2
    fi
    case "$entry" in
        PRIMUS_TRAIN_ITERS=*|PRIMUS_LR=*|PRIMUS_MIN_LR=*|PRIMUS_LR_WARMUP_ITERS=*|PRIMUS_EVAL_INTERVAL=*|PRIMUS_EVAL_SAMPLES=*|TARGET_ACCURACY=*) ;;
        *) echo "Unsupported override $entry" >&2; exit 2 ;;
    esac
done
job=${SPUR_JOB_ID:-${SLURM_JOB_ID:?}}
out="$logs/$job"
mkdir -p "$logs"
mkdir "$out" "$out/ready"
if [[ -n "${MUSE_IMAGE_ARCHIVE:-}" ]]; then
    [[ "$MUSE_IMAGE_ARCHIVE" = /* && -r "$MUSE_IMAGE_ARCHIVE" ]]
    echo "$MUSE_IMAGE_ARCHIVE" > "$out/archive"
fi
scontrol show hostnames "${SPUR_JOB_NODELIST:-${SLURM_JOB_NODELIST:?}}" > "$out/hosts"
[[ $(sort -u "$out/hosts" | wc -l) -eq "$nodes" ]] || { echo "Expected $nodes nodes" >&2; exit 2; }
if [[ "$system" == *_curve ]]; then SEED=${SEED:-56842545}; fi
seed=${SEED:-$(((RANDOM << 15) | RANDOM))}
echo "$system" > "$out/config"
echo "$seed" > "$out/seed"
srun -N"$nodes" -n"$nodes" --ntasks-per-node=1 --cpu-bind=none bash "$root/$recipe/run_with_spur.sh" \
    --config "$system" \
    --node "$root" "$model" "$ckpt" "$data" "$logging" "$out" "$job" "$seed" "$@"
