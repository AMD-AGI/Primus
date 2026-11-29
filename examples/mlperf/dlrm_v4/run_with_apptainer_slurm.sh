#!/bin/bash
# DLRMv4 8x8 example inside an existing Slurm allocation, without Docker/root.
# Public inputs: SIF, DATADIR (node-local), LOGDIR (shared), PRIMUS_HOST.
# --prepare-only installs the public extra requirements and optionally stages data.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

container_run() {
    local rank=$DLRM_NODE_RANK master=$DLRM_MASTER_ADDR port=$DLRM_MASTER_PORT
    # Source first: the one-node base intentionally assigns paths/rendezvous.
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/config_MI355X_8x8x1.sh"
    export NODE_RANK=$rank MASTER_ADDR=$master MASTER_PORT=$port
    export PRIMUS_PATH=/workspace/Primus DLRM_DATA_PATH=/data DLRM_OUTPUT_DIR=/results
    export PRIMUS_WORKSPACE=/results/workspace MLPERF_LOG_PATH=/results/mlperf_logging.out
    export TRAIN_LOG_FILE=/results/train.log TRAIN_LOG=/results/primus-cli.log
    export HOME=/dlrm-cache/home TMPDIR=/tmp PRIMUS_CACHE_ROOT=/dlrm-cache/run/primus
    export TRITON_CACHE_DIR=/dlrm-cache/run/triton TORCH_EXTENSIONS_DIR=/dlrm-cache/run/torch
    export FLYDSL_AUTOTUNE_CACHE_DIR=/dlrm-cache/run/flydsl-autotune
    export FLYDSL_RUNTIME_CACHE_DIR=/dlrm-cache/run/flydsl-runtime XDG_CACHE_HOME=/dlrm-cache/run/xdg
    export PRIMUS_RECOMMENDATION_BASE_SITE=/dlrm-deps/base
    export PRIMUS_RECOMMENDATION_SITE=/dlrm-deps/flydsl
    export PYTHONPATH="${PRIMUS_RECOMMENDATION_BASE_SITE}:${PRIMUS_PATH}${PYTHONPATH:+:$PYTHONPATH}"
    export PRIMUS_AUTO_DEPS_SYNC=0 PRIMUS_REBUILD_RCCL=0
    mkdir -p "$HOME" "$PRIMUS_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" \
        "$FLYDSL_AUTOTUNE_CACHE_DIR" "$FLYDSL_RUNTIME_CACHE_DIR" "$XDG_CACHE_HOME"
    # The host mounted an SDK alias from this SIF; no root-owned /opt writes.
    test -x /opt/rocm/bin/hipcc || { echo "Missing SIF SDK alias /opt/rocm/bin/hipcc" >&2; exit 1; }
    cd "$PRIMUS_PATH"
    if [[ "$DLRM_PREPARE_ONLY" == 1 ]]; then
        bash runner/helpers/hooks/train/pretrain/recommendation/00_install_requirements.sh
        if [[ -n "${DLRM_DATA_SRC:-}" ]]; then
            STAGE_CLEAN=0 STAGE_CHECK_TS_INDEX=1 DLRM_HSTU_FP8_STAGE_REF_ONLY=1 \
                bash examples/mlperf/dlrm_v4/data/stage_data_local.sh /data 4086
        fi
        return
    fi
    test ! -e "$MLPERF_LOG_PATH" || { echo "Refusing to overwrite $MLPERF_LOG_PATH" >&2; exit 1; }
    bash examples/mlperf/dlrm_v4/run_and_time.sh
    if [[ "$NODE_RANK" == 0 && "${CHECK_COMPLIANCE:-1}" == 1 ]]; then
        python3 -m mlperf_logging.compliance_checker --usage training --ruleset 6.1.0 \
            --log_output /results/compliance.out "$MLPERF_LOG_PATH"
    fi
}

node_run() {
    local rank=${SLURM_NODEID:?Slurm must provide one task per node}
    [[ "$rank" =~ ^[0-7]$ ]] || { echo "Invalid Slurm node rank: $rank" >&2; exit 1; }
    local cache="$DLRM_CACHE_ROOT/node$rank/$DLRM_RUN_ID" deps="$DLRM_CACHE_ROOT/node$rank/deps"
    local output="$LOGDIR/$DLRM_RUN_ID/node$rank"
    mkdir -p "$cache/tmp" "$cache/rocm" "$deps" "$DATADIR" "$output"
    local sdk_info
    # Read only the image's SDK layout; no model import or GPU work here.
    sdk_info=$(apptainer exec --cleanenv "$SIF" python3 -c \
        'import json,os; p=os.path.realpath(os.environ["ROCM_PATH"]); assert os.path.isdir(p); print(json.dumps({"root":p,"entries":os.listdir(p)}))')
    # A bindable, user-owned directory whose links resolve INSIDE the image.
    # Unlike ln -s /opt/rocm in the container, this does not need root/fakeroot.
    python3 - "$cache/rocm" "$sdk_info" <<'PY'
import json, os, pathlib, sys
target = pathlib.Path(sys.argv[1])
info = json.loads(sys.argv[2])
root = pathlib.PurePosixPath(info["root"])
assert root.is_absolute() and ".." not in root.parts and str(root) != "/opt/rocm"
for name in info["entries"]:
    assert name and name not in (".", "..") and "/" not in name
    dest = target / name
    if dest.is_symlink():
        assert os.readlink(dest) == str(root / name)
    else:
        os.symlink(str(root / name), dest)
PY
    local binds=(--bind "$PRIMUS_HOST:/workspace/Primus:ro" --bind "$DATADIR:/data"
        --bind "$output:/results" --bind "$cache:/dlrm-cache" --bind "$deps:/dlrm-deps"
        --bind "$cache/tmp:/tmp" --bind "$cache/rocm:/opt/rocm:ro")
    if [[ -n "${DLRM_DATA_SRC:-}" ]]; then
        test -d "$DLRM_DATA_SRC"
        binds+=(--bind "$DLRM_DATA_SRC:/source-data:ro")
        export APPTAINERENV_DLRM_DATA_SRC=/source-data
    fi
    if [[ -n "${DLRM_WHEELHOUSE:-}" ]]; then
        test -d "$DLRM_WHEELHOUSE"
        local logging_wheels=("$DLRM_WHEELHOUSE"/mlperf_logging-*.whl)
        [[ ${#logging_wheels[@]} == 1 && -f "${logging_wheels[0]}" ]] || {
            echo "DLRM_WHEELHOUSE must contain exactly one mlperf_logging wheel" >&2; exit 1;
        }
        binds+=(--bind "$DLRM_WHEELHOUSE:/dlrm-wheelhouse:ro")
        export APPTAINERENV_PIP_NO_INDEX=1 APPTAINERENV_PIP_FIND_LINKS=/dlrm-wheelhouse
        APPTAINERENV_MLPERF_LOGGING_WHEEL="/dlrm-wheelhouse/$(basename "${logging_wheels[0]}")"
        export APPTAINERENV_MLPERF_LOGGING_WHEEL
    fi
    if [[ -n "${DLRM_LOCAL_RANK_HCA_PREFIX:-}" ]]; then
        export APPTAINERENV_DLRM_LOCAL_RANK_HCA_PREFIX=$DLRM_LOCAL_RANK_HCA_PREFIX
        export APPTAINERENV_DLRM_LOCAL_RANK_HCA_PORT=${DLRM_LOCAL_RANK_HCA_PORT:-1}
    fi
    # This mapping is site-specific and must not affect other RDMA topologies.
    if [[ "${DLRM_LUX_IONIC:-0}" == 1 ]]; then
        local key value
        for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
            value=${!key-}
            if [[ -v "$key" && "${value// /}" != 0,1,2,3,4,5,6,7 ]]; then
                echo "Lux rank/HCA mapping rejects masking/reordering in $key" >&2; exit 1
            fi
        done
        local libs=(/usr/lib64/libionic.so.1 /usr/lib64/libibverbs.so /usr/lib64/libibverbs.so.1
            /usr/lib64/libmlx4.so.1 /usr/lib64/libmlx5.so.1 /usr/lib64/libnl-3.so.200
            /usr/lib64/libnl-route-3.so.200 /usr/lib64/libibverbs/*.so)
        local lib i gid
        for lib in "${libs[@]}"; do test -r "$lib" || { echo "Missing host provider: $lib" >&2; exit 1; }; done
        libs+=("$(readlink -f /usr/lib64/libionic.so.1)")
        APPTAINER_CONTAINLIBS="$(IFS=,; echo "${libs[*]}")"
        export APPTAINER_CONTAINLIBS
        binds+=(--bind /etc/libibverbs.d:/etc/libibverbs.d:ro)
        for i in {0..7}; do
            gid=$(cat "/sys/class/infiniband/ionic_$i/ports/1/gids/1")
            [[ "$gid" == 0000:0000:0000:0000:0000:ffff:* ]] || { echo "Expected Ionic IPv4 GID1" >&2; exit 1; }
        done
        export APPTAINERENV_NCCL_NET=IB-CAST APPTAINERENV_NCCL_IB_QPS_PER_CONNECTION=2
        export APPTAINERENV_NCCL_IB_PCI_RELAXED_ORDERING=0 APPTAINERENV_NCCL_IB_GID_INDEX=1
        export APPTAINERENV_NCCL_IB_HCA=ionic APPTAINERENV_DLRM_LOCAL_RANK_HCA_PREFIX=ionic_
    fi
    export APPTAINERENV_DLRM_NODE_RANK=$rank APPTAINERENV_DLRM_MASTER_ADDR=$MASTER_ADDR
    export APPTAINERENV_DLRM_MASTER_PORT=$MASTER_PORT APPTAINERENV_DLRM_PREPARE_ONLY=$DLRM_PREPARE_ONLY
    export APPTAINERENV_SEED=$SEED APPTAINERENV_CHECK_COMPLIANCE=${CHECK_COMPLIANCE:-1}
    export APPTAINERENV_DL_PIN_PREWARM_HEADROOM_GIB=128
    echo "node_rank=$rank source_commit=$(git -C "$PRIMUS_HOST" rev-parse HEAD) image=$SIF" > "$output/launch.txt"
    apptainer exec --cleanenv --writable-tmpfs --rocm "${binds[@]}" "$SIF" \
        bash /workspace/Primus/examples/mlperf/dlrm_v4/run_with_apptainer_slurm.sh --container \
        2>&1 | tee "$output/console.log"
}

case "${1:-}" in
    --container) container_run; exit ;;
    --node) node_run; exit ;;
    --prepare-only) export DLRM_PREPARE_ONLY=1 ;;
    "") export DLRM_PREPARE_ONLY=0 ;;
    *) echo "Usage: $0 [--prepare-only] (inside an allocated 8-node job)" >&2; exit 2 ;;
esac

: "${SLURM_JOB_ID:?Run inside an exclusive 8-node/64-GPU Slurm allocation}"
[[ "${SLURM_NNODES:-}" == 8 ]] || { echo "Expected 8 allocated nodes" >&2; exit 1; }
: "${SIF:?Set SIF to the GA v26.10 SIF path}"
: "${DATADIR:?Set DATADIR to a node-local dataset directory}"
: "${LOGDIR:?Set LOGDIR to a shared results directory}"
export PRIMUS_HOST="${PRIMUS_HOST:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
test -f "$PRIMUS_HOST/primus-cli"
test -f "$PRIMUS_HOST/primus/backends/recommendation/dlrm_v4/src/generative_recommenders/dlrm_v4/train/blas_replay_table_primus_v26.10.jsonl"
test -r "$SIF"
mapfile -t _nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ "${#_nodes[@]}" == 8 ]] || { echo "Expected eight unique Slurm nodes" >&2; exit 1; }
[[ "$(printf '%s\n' "${_nodes[@]}" | sort -u | wc -l)" -eq 8 ]] || { echo "Repeated Slurm node names" >&2; exit 1; }
export MASTER_ADDR=${MASTER_ADDR:-${_nodes[0]}} MASTER_PORT=${MASTER_PORT:-29500}
[[ "$MASTER_ADDR" != localhost && "$MASTER_ADDR" != 127.0.0.1 ]] || { echo "MASTER_ADDR must reach the first node" >&2; exit 1; }
[[ "$MASTER_PORT" =~ ^[0-9]+$ && "$MASTER_PORT" -gt 0 && "$MASTER_PORT" -le 65535 ]] || { echo "Invalid MASTER_PORT" >&2; exit 1; }
export SEED=${SEED:-701}
export DLRM_RUN_ID=${DLRM_RUN_ID:-"${SLURM_JOB_ID}-$(date +%Y%m%dT%H%M%S)"}
[[ "$DLRM_RUN_ID" =~ ^[A-Za-z0-9_-][A-Za-z0-9._-]*$ ]] || { echo "Invalid DLRM_RUN_ID" >&2; exit 1; }
export DLRM_CACHE_ROOT=${DLRM_CACHE_ROOT:-"${TMPDIR:-/tmp}/primus-dlrm-${SLURM_JOB_ID}"}
export SIF DATADIR LOGDIR
mkdir -p "$LOGDIR"
test ! -e "$LOGDIR/$DLRM_RUN_ID" || { echo "Use a fresh DLRM_RUN_ID; refusing to overwrite existing results" >&2; exit 1; }
srun --nodes=8 --ntasks=8 --ntasks-per-node=1 --gpus-per-task=8 --cpu-bind=none \
    --gres-flags=allow-task-sharing --kill-on-bad-exit=1 \
    bash "$SCRIPT_DIR/run_with_apptainer_slurm.sh" --node
