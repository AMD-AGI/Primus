#!/bin/bash
# Multi-node MLPerf Muse Spark Open TextVQA SFT launcher (Slurm + Docker or Apptainer): N timed
# trials, each one `srun` with one container per node. README.md, "Several nodes (Slurm)".
#
# Run it inside an allocation of whole nodes (the config's NNODES nodes, GPUS_PER_NODE GPUs each):
#   sbatch -N 16 --exclusive --gpus-per-node=8 --wrap "bash ${PWD}/examples/mlperf/muse_spark_open/run_with_slurm.sh"
#   salloc -N 16 --exclusive --gpus-per-node=8, then bash examples/mlperf/muse_spark_open/run_with_slurm.sh
# with, in the environment:
#   CONT        the image: a Docker image (rocm/primus:v26.9), or for Apptainer a .sif file
#   DATADIR     shared storage, mounted at /data: the model, its conversion and TextVQA (README.md)
#   LOGDIR      shared storage: LOGDIR/<RUN_ID>/trial<k>/node<rank> is each node's /results
#   DGXSYSTEM   config_<DGXSYSTEM>.sh (default MI355X_16x8x1)
#   CONTAINER_RUNTIME  docker | apptainer (default: docker when `docker info` works, else apptainer)
#
# Modes:
#   (none)      NEXP timed trials; every trial's seed is chosen here, once, for all nodes
#   --convert   convert MUSE_SPARK_HF_PATH (with the vision tower) into PRIMUS_PRETRAINED_CHECKPOINT,
#               on the first node only; once, before the timed runs (the full model: ~30 min, 1.5 TB)
#   --node      one node's part of a trial or of the conversion (srun runs it on every node)
# DRY_RUN=1 prints each node's container command instead of running it.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "${SCRIPT_DIR}/run_and_time.sh" ]]; then
    # `sbatch <this file>` runs a copy from Slurm's spool directory: find the recipe from PRIMUS_HOST
    SCRIPT_DIR="${PRIMUS_HOST:?sbatch ran a copy of this script: set PRIMUS_HOST to the Primus checkout, or use sbatch --wrap}/examples/mlperf/muse_spark_open"
fi
PRIMUS_HOST="${PRIMUS_HOST:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
SELF="${SCRIPT_DIR}/run_with_slurm.sh"

: "${DGXSYSTEM:=MI355X_16x8x1}"
: "${CONTAINER_RUNTIME:=auto}"
: "${NEXP:=1}"
: "${CHECK_COMPLIANCE:=0}"
: "${MLPERF_RULESET:=6.1.0}"
: "${MLPERF_LOGGING_REF:=6.1.0-rc2}"
: "${MLPERF_LOGGING_PIP:=git+https://github.com/mlcommons/logging.git@${MLPERF_LOGGING_REF}}"
: "${SRUN_EXTRA_ARGS:=}"
: "${MUSE_NODE_TMP:=/tmp}"
: "${CONT_NAME:=mlperf_muse_spark_open_slurm}"
: "${APPTAINER_OVERLAY_MB:=16384}"
: "${PRIVILEGED:=1}"
: "${DRY_RUN:=0}"

readonly _config_file="${SCRIPT_DIR}/config_${DGXSYSTEM}.sh"
readonly _primus_mount="/workspace/Primus"
readonly _example_dir="${_primus_mount}/examples/mlperf/muse_spark_open"

die() {
    echo "[run_with_slurm] ERROR: $*" >&2
    exit 1
}

# The config's environment, as run_with_docker.sh builds it: host values for the config's
# ${NAME:-default} switches, everything else from the config.
config_env() {
    local name overrides=()
    while read -r name; do
        [[ -n "${!name+set}" ]] && overrides+=("${name}=${!name}")
    done < <(grep -oE '\$\{[A-Za-z_][A-Za-z0-9_]*:-' "${_config_file}" | sed -e 's/^\${//' -e 's/:-$//' | sort -u)
    env -i HOME="${HOME}" PATH="${PATH}" ${overrides[@]+"${overrides[@]}"} bash -c "
        set -a
        source '${_config_file}'
        set +a
        env
    " | grep -E -v '^(PWD|SHLVL|_|OLDPWD|PATH|PYTHONHOME|HOME|SEED)=' || true
}

# Every node's output goes to its console.log; node 0's also to the batch step's log.
to_console() {
    if [[ "$2" == 0 ]]; then tee "$1"; else cat >"$1"; fi
}

# --------------------------------------------------------------------------------------------
# --node: one node's container, the pinned packages, then the timed run (or the conversion)
# --------------------------------------------------------------------------------------------
node_part() {
    local rank="${SLURM_NODEID:?srun sets SLURM_NODEID}"
    local ntmp="${MUSE_NODE_TMP}/muse-open-${SLURM_JOB_ID}"
    local out
    if [[ "${MUSE_MODE}" == convert ]]; then
        out="${LOGDIR}/${RUN_ID}/convert"
    else
        out="${LOGDIR}/${RUN_ID}/trial${MUSE_TRIAL}/node${rank}"
    fi
    mkdir -p "${out}" "${ntmp}/cache"

    # every value the container gets: the config (with the container's paths), the rendezvous and
    # seed chosen by the batch step, node-local caches (compile caches on shared storage block
    # across nodes), and the site's network and proxy settings
    export NNODES="${SLURM_NNODES}" NODE_RANK="${rank}" MASTER_ADDR MASTER_PORT
    export PRIMUS_PATH="${_primus_mount}" DATA_PATH=/data
    local env_list=()
    mapfile -t env_list < <(config_env)

    if [[ "${DRY_RUN}" != 1 ]]; then
        local want gpus
        want=$(printf '%s\n' "${env_list[@]}" | sed -n 's/^GPUS_PER_NODE=//p')
        if ! { [[ -e /dev/kfd ]] && (exec 3<>/dev/kfd) 2>/dev/null; }; then
            die "$(hostname -s): /dev/kfd cannot be opened in this Slurm step (request the GPUs: SRUN_EXTRA_ARGS=--gpus-per-node=8)"
        fi
        gpus=$(find /dev/dri -maxdepth 1 -name 'renderD*' 2>/dev/null | wc -l)
        [[ "${gpus}" -ge "${want:-8}" ]] || die "$(hostname -s): ${gpus} GPU render nodes, the config needs ${want}"
    fi
    env_list+=(
        "SEED=${MUSE_SEED}"
        "PRIMUS_PATH=${_primus_mount}"
        "DATADIR=/data"
        "DATA_PATH=/data"
        "LOGDIR=/results"
        "PRIMUS_WORKSPACE=/run/workspace"
        "PRIMUS_AUTO_INSTALL=0"
        "PRIMUS_GPU_MODEL=${PRIMUS_GPU_MODEL:-${DGXSYSTEM%%_*}}"
        "VENV_ACTIVATE=/opt/venv/bin/activate"
        "MLPERF_LOGGING_PIP=${MLPERF_LOGGING_PIP}"
    )
    local cache
    for cache in AMD_COMGR_CACHE_DIR:comgr TRITON_CACHE_DIR:triton FLYDSL_RUNTIME_CACHE_DIR:flydsl \
        FLYDSL_AUTOTUNE_CACHE_DIR:flydsl-autotune XDG_CACHE_HOME:xdg TORCHINDUCTOR_CACHE_DIR:inductor \
        TORCH_EXTENSIONS_DIR:torch-ext MIOPEN_USER_DB_PATH:miopen MIOPEN_CUSTOM_CACHE_DIR:miopen HF_HOME:hf; do
        env_list+=("${cache%%:*}=/muse-cache/${cache#*:}")
    done
    while IFS= read -r line; do
        env_list+=("${line}")
    done < <(env | grep -E '^((NCCL|RCCL|HSA|GLOO|IONIC|UCX|FI|PIP)_[A-Za-z0-9_]*|(HTTPS?|NO)_PROXY|(https?|no)_proxy)=' || true)

    # inside the container: the pinned packages (unless the image has them), then the work
    local setup run
    setup="python -c 'import transformers as t, transformers.models.muse_spark; assert t.__version__ == \"5.20.0\"' 2>/dev/null \
|| pip install -q 'transformers==5.20.0' 'tokenizers>=0.23.1,<0.24'
python -c 'import mlperf_logging.mllog' 2>/dev/null || pip install -q --no-deps \"\${MLPERF_LOGGING_PIP}\""
    if [[ "${MUSE_MODE}" == convert ]]; then
        # the host's value wins, also with a config that does not name the conversion
        [[ -n "${PRIMUS_PRETRAINED_CHECKPOINT:-}" ]] && env_list+=("PRIMUS_PRETRAINED_CHECKPOINT=${PRIMUS_PRETRAINED_CHECKPOINT}")
        run=": \"\${PRIMUS_PRETRAINED_CHECKPOINT:?set PRIMUS_PRETRAINED_CHECKPOINT: where the conversion goes (a /data path)}\"
python3 ${_example_dir}/scripts/convert_checkpoint.py \"\${MUSE_SPARK_HF_PATH}\" \"\${PRIMUS_PRETRAINED_CHECKPOINT}\""
    else
        run="bash ${_example_dir}/run_and_time.sh"
        if [[ "${rank}" == 0 && "${CHECK_COMPLIANCE}" == 1 ]]; then
            run+="; rc=\$?; python3 -m mlperf_logging.compliance_checker --usage training --ruleset '${MLPERF_RULESET}' \
--log_output /results/compliance.out /results/mlperf_logging.out || echo '[WARN] compliance check failed (non-blocking; no ruleset has this benchmark yet)'; exit \$rc"
        fi
    fi
    local inner="set -e
${setup}
set +e
${run}"

    local mounts=(
        "${PRIMUS_HOST}:${_primus_mount}"
        "${DATADIR}:/data"
        "${out}:/results"
        "${LOGDIR}/${RUN_ID}:/run"
        "${ntmp}/cache:/muse-cache"
    )
    echo "[run_with_slurm] $(hostname -s): node ${rank} of ${SLURM_NNODES}, master ${MASTER_ADDR}:${MASTER_PORT}, seed ${MUSE_SEED}, ${CONTAINER_RUNTIME}, results ${out}"

    if [[ "${CONTAINER_RUNTIME}" == docker ]]; then
        # globals: the exit trap runs after this function has returned
        _docker=(docker)
        _cont="${CONT_NAME}_${SLURM_JOB_ID}"
        [[ "${DRY_RUN}" == 1 ]] || docker info >/dev/null 2>&1 || _docker=(sudo docker)
        local opts=(--rm --init --detach --net=host --uts=host --ipc=host
            --device=/dev/dri --device=/dev/kfd --security-opt=seccomp=unconfined --group-add=video
            --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --shm-size=128g --ulimit=memlock=-1
            --ulimit=stack=67108864 --ulimit=nofile=1048576:1048576 "--name=${_cont}")
        [[ -e /dev/infiniband ]] && opts+=(--device=/dev/infiniband)
        [[ "${PRIVILEGED}" == 1 ]] && opts+=(--cap-add=CAP_SYS_ADMIN --privileged)
        local m e args=()
        for m in "${mounts[@]}"; do opts+=("--volume=${m}"); done
        for e in "${env_list[@]}"; do args+=("--env=${e}"); done
        args+=("--env=PATH=/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin")
        if [[ "${DRY_RUN}" == 1 ]]; then
            printf '%q ' "${_docker[@]}" run "${opts[@]}" "${CONT}" sleep infinity
            echo
            printf '%q ' "${_docker[@]}" exec "${args[@]}" "${_cont}" bash -lc "${inner}"
            echo
            return 0
        fi
        "${_docker[@]}" container rm -f "${_cont}" >/dev/null 2>&1 || true
        trap '"${_docker[@]}" container rm -f "${_cont}" >/dev/null 2>&1 || true' EXIT
        trap 'exit 143' TERM INT
        "${_docker[@]}" run "${opts[@]}" "${CONT}" sleep infinity >/dev/null
        set +e
        "${_docker[@]}" exec "${args[@]}" "${_cont}" bash -lc "${inner}" 2>&1 | to_console "${out}/console.log" "${rank}"
        local rc=${PIPESTATUS[0]}
        set -e
        return "${rc}"
    fi

    # Apptainer: the image's own ROCm user space (no --rocm), a node-local writable overlay for the
    # pinned packages (kept for the job's later trials), the environment through APPTAINERENV_
    local ovl="${ntmp}/overlay.img" binds=() m e
    for m in "${mounts[@]}"; do binds+=(--bind "${m}"); done
    if [[ -f /opt/amdgpu/share/libdrm/amdgpu.ids ]]; then
        binds+=(--bind /opt/amdgpu/share/libdrm/amdgpu.ids:/opt/amdgpu/share/libdrm/amdgpu.ids:ro
            --bind /opt/amdgpu/share/libdrm/amdgpu.ids:/usr/share/libdrm/amdgpu.ids:ro)
    fi
    for e in "${env_list[@]}"; do export "APPTAINERENV_${e%%=*}=${e#*=}"; done
    local cmd=(apptainer exec --cleanenv --overlay "${ovl}" "${binds[@]}" --pwd "${_primus_mount}" "${CONT}" bash -c "${inner}")
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '%q ' "${env_list[@]}"
        echo
        printf '%q ' "${cmd[@]}"
        echo
        return 0
    fi
    [[ -f "${ovl}" ]] || apptainer overlay create --sparse --size "${APPTAINER_OVERLAY_MB}" "${ovl}" >/dev/null
    set +e
    "${cmd[@]}" 2>&1 | to_console "${out}/console.log" "${rank}"
    local rc=${PIPESTATUS[0]}
    set -e
    return "${rc}"
}

# --------------------------------------------------------------------------------------------
# the batch step: checks, the rendezvous, then one srun per trial (or for the conversion)
# --------------------------------------------------------------------------------------------
batch_part() {
    : "${SLURM_JOB_ID:?run inside a Slurm allocation (sbatch --wrap / salloc): README.md, Several nodes}"
    : "${CONT:?set CONT: a Docker image, or an Apptainer .sif}"
    : "${DATADIR:?set DATADIR: shared storage with the model, its conversion and TextVQA}"
    : "${LOGDIR:?set LOGDIR: shared storage for the results}"
    [[ -f "${_config_file}" ]] || die "config not found: ${_config_file} (set DGXSYSTEM)"

    local want_nodes
    want_nodes=$(config_env | sed -n 's/^NNODES=//p')
    if [[ "${MUSE_MODE}" == run && "${SLURM_NNODES}" != "${want_nodes}" ]]; then
        die "the allocation has ${SLURM_NNODES} nodes, config_${DGXSYSTEM}.sh needs ${want_nodes}"
    fi

    if [[ "${CONTAINER_RUNTIME}" == auto ]]; then
        if docker info >/dev/null 2>&1; then
            CONTAINER_RUNTIME=docker
        elif command -v apptainer >/dev/null; then
            CONTAINER_RUNTIME=apptainer
        else
            die "neither docker nor apptainer is usable here (set CONTAINER_RUNTIME)"
        fi
    fi
    [[ "${CONTAINER_RUNTIME}" == docker || "${CONTAINER_RUNTIME}" == apptainer ]] \
        || die "CONTAINER_RUNTIME must be docker or apptainer, not ${CONTAINER_RUNTIME}"
    if [[ "${CONTAINER_RUNTIME}" == apptainer && "${CONT}" != *://* && ! -r "${CONT}" ]]; then
        die "CONT=${CONT} is not a readable .sif file"
    fi

    local hosts=()
    mapfile -t hosts < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
    [[ "${#hosts[@]}" -ge 1 ]] || die "no hosts in SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-}"
    export MASTER_ADDR="${MASTER_ADDR:-${hosts[0]}}"
    export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
    export RUN_ID="${RUN_ID:-${SLURM_JOB_ID}-$(date +%Y%m%d-%H%M%S)}"
    export CONTAINER_RUNTIME PRIMUS_HOST CONT DATADIR LOGDIR DGXSYSTEM
    mkdir -p "${LOGDIR}/${RUN_ID}"
    echo "[run_with_slurm] ${MUSE_MODE}: ${SLURM_NNODES} nodes (${hosts[*]}), ${CONTAINER_RUNTIME} ${CONT}"
    echo "[run_with_slurm] config ${_config_file}; /data <- ${DATADIR}; results ${LOGDIR}/${RUN_ID}"

    # every node part ends with the step: one that fails stops the others (--kill-on-bad-exit). The
    # step shares the job's resources (--overlap --mem=0): it inherits the job's memory request
    # (SLURM_MEM_PER_CPU / _NODE), which another step of the job (a batch step, an agent) may hold.
    local srun_args=(--ntasks-per-node=1 --kill-on-bad-exit=1 --cpu-bind=none --overlap --mem=0)
    # shellcheck disable=SC2206  # SRUN_EXTRA_ARGS is a list of srun options
    srun_args+=(${SRUN_EXTRA_ARGS})

    if [[ "${MUSE_MODE}" == convert ]]; then
        export MUSE_SEED=0
        srun --nodes=1 --ntasks=1 "${srun_args[@]}" bash "${SELF}" --node
        return
    fi

    local k seed rc mllog result
    for k in $(seq 1 "${NEXP}"); do
        # SEED on the host: the same seed for every trial; else a random seed per trial. Chosen
        # here and passed to every node, so no node can start a trial with another seed.
        seed="${SEED:-$(((RANDOM << 15) | RANDOM))}"
        export MUSE_TRIAL="${k}" MUSE_SEED="${seed}"
        echo "============================================"
        echo "Beginning trial ${k} of ${NEXP} (seed ${seed})"
        echo "============================================"
        set +e
        srun --nodes="${SLURM_NNODES}" "${srun_args[@]}" bash "${SELF}" --node
        rc=$?
        set -e
        mllog=$(find "${LOGDIR}/${RUN_ID}/trial${k}" -name mlperf_logging.out -size +0 2>/dev/null | sort | head -1)
        if [[ -n "${mllog}" ]]; then
            cp -f "${mllog}" "${LOGDIR}/${RUN_ID}/mlperf_logging_${k}.out"
        fi
        result=$(grep -ah '^RESULT,' "${LOGDIR}/${RUN_ID}/trial${k}/node0/console.log" 2>/dev/null | tail -1 || true)
        [[ -n "${result}" ]] && echo "${result}"
        if [[ "${rc}" -ne 0 ]]; then
            echo "[run_with_slurm] trial ${k} failed (exit ${rc}); the later trials are not run" >&2
            return "${rc}"
        fi
    done
    echo "[run_with_slurm] completed ${NEXP} trial(s): ${LOGDIR}/${RUN_ID}"
}

case "${1:-}" in
    --node) node_part ;;
    --convert) export MUSE_MODE=convert && batch_part ;;
    "") export MUSE_MODE=run && batch_part ;;
    *)
        echo "usage: $0 [--convert]   (inside a Slurm allocation; README.md, Several nodes)" >&2
        exit 2
        ;;
esac
