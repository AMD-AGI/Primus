#!/bin/bash
# Host-side MLPerf Muse Spark Open TextVQA SFT launcher (Primus + Docker): N timed trials in a
# long-lived container, as the other examples/mlperf recipes.
#
# Prerequisites on the host:
#   - Docker + ROCm devices (/dev/kfd, /dev/dri)
#   - Primus repo with submodules (this script lives under examples/mlperf/muse_spark_open/)
#   - DATADIR (mounted at /data) holding the model (MUSE_SPARK_HF_PATH) and TextVQA (TEXTVQA_DIR),
#     prepared as in README.md; the posttrain hook writes its conversion under it
#   - LOGDIR (mounted at /results): trial logs and the MLLOG file
#
# Quick start (single node, the 4-layer cut):
#   export DATADIR=/data/mlperf_muse_spark_open LOGDIR=/data/mlperf_muse_spark_open/results
#   export DGXSYSTEM=MI355X_1x8x1_cut4 CONT=rocm/primus:v26.9
#   bash examples/mlperf/muse_spark_open/run_with_docker.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRIMUS_HOST="${PRIMUS_HOST:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

: "${DGXSYSTEM:=MI355X_1x8x1_cut4}"
: "${CONT:=rocm/primus:v26.9}"
: "${DATADIR:=${HOME}/data/mlperf_muse_spark_open}"
: "${LOGDIR:=${DATADIR}/results}"
: "${NEXP:=1}"
: "${CONT_NAME:=mlperf_muse_spark_open_primus}"
: "${CLEAR_CACHES:=0}"
: "${CHECK_COMPLIANCE:=0}"
: "${MLPERF_RULESET:=6.1.0}"
: "${MLPERF_LOGGING_REF:=6.1.0-rc2}"
: "${DATESTAMP:=$(date +'%y%m%d%H%M%S')}"
: "${SUBMISSION_QUIET:=0}"
: "${RUN_RUNTIME_TUNABLES:=0}"
: "${PRIVILEGED:=1}"

if [[ -z "${PRIMUS_GPU_MODEL:-}" && "${DGXSYSTEM}" =~ ^(MI[0-9]+[A-Z]*) ]]; then
    export PRIMUS_GPU_MODEL="${BASH_REMATCH[1]}"
fi

# config_<SYSTEM>.sh next to this script, or under configs/<GPU model>/ (e.g. configs/MI455X/)
_config_file="${SCRIPT_DIR}/config_${DGXSYSTEM}.sh"
if [[ ! -f "${_config_file}" && -n "${PRIMUS_GPU_MODEL:-}" ]]; then
    _config_file="${SCRIPT_DIR}/configs/${PRIMUS_GPU_MODEL}/config_${DGXSYSTEM}.sh"
fi
readonly _config_file
if [[ ! -f "${_config_file}" ]]; then
    echo "[ERROR] Config not found: ${_config_file} (set DGXSYSTEM correctly)" >&2
    exit 1
fi
mkdir -p "${DATADIR}" "${LOGDIR}" "${LOGDIR}/artifacts"

readonly _logfile_base="${LOGDIR}/${DATESTAMP}"
readonly _primus_mount="/workspace/Primus"
readonly _example_dir="${_primus_mount}/examples/mlperf/muse_spark_open"
_cont_mounts=(
    "--volume=${PRIMUS_HOST}:${_primus_mount}"
    "--volume=${DATADIR}:/data"
    "--volume=${LOGDIR}:/results"
)
_container_path="/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin"
_extra_env=(
    "--env=PATH=${_container_path}"
    "--env=VENV_ACTIVATE=/opt/venv/bin/activate"
    "--env=PRIMUS_AUTO_INSTALL=0"
    "--env=PRIMUS_GPU_MODEL=${PRIMUS_GPU_MODEL:-MI355X}"
    "--env=PRIMUS_PATH=${_primus_mount}"
    "--env=DATADIR=/data"
    "--env=DATA_PATH=/data"
    "--env=HF_HOME=/data/.cache/huggingface"
    "--env=ENABLE_MLLOG=1"
    "--env=DGXSYSTEM=${DGXSYSTEM}"
    "--env=LOGDIR=/results"
)
if [[ "${SUBMISSION_QUIET}" == "1" ]]; then
    _extra_env+=("--env=PRIMUS_STDERR_SINK_LEVEL=ERROR" "--env=PRIMUS_LOG_INTERVAL=99999")
fi
# the GPUs a fewer-GPU config runs on (e.g. one GPU of a shared node)
if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
    _extra_env+=("--env=HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}")
fi

# Host values for the config's ${NAME:-default} switches; everything else comes from the config.
_config_overrides=()
while read -r _name; do
    [[ -n "${!_name+set}" ]] && _config_overrides+=("${_name}=${!_name}")
done < <(grep -oE '\$\{[A-Za-z_][A-Za-z0-9_]*:-' "${_config_file}" | sed -e 's/^\${//' -e 's/:-$//' | sort -u)
mapfile -t _config_env < <(
    env -i HOME="${HOME}" PATH="${PATH}" "${_config_overrides[@]}" bash -c "
        set -a
        source '${_config_file}'
        set +a
        env
    " | grep -E -v '^(PWD|SHLVL|_|OLDPWD)=' || true
)
_config_docker_env=()
for v in "${_config_env[@]}"; do
    case "${v}" in PATH=*|PYTHONHOME=*|HOME=*|SEED=* ) continue ;; esac
    _config_docker_env+=("--env=${v}")
done
_base_exec_env=("${_config_docker_env[@]}" "${_extra_env[@]}")

cleanup_docker() {
    docker container rm -f "${CONT_NAME}" >/dev/null 2>&1 || true
}
cleanup_docker
trap 'cleanup_docker' EXIT

echo "[INFO] Primus: ${PRIMUS_HOST}  image: ${CONT}  config: ${_config_file}"
echo "[INFO] /data <- ${DATADIR}  /results <- ${LOGDIR}  trials: ${NEXP}"

_cont_opts=()
if [[ "${PRIVILEGED}" == "1" ]]; then
    _cont_opts+=(--cap-add=CAP_SYS_ADMIN --privileged)
fi
docker run --rm --init --detach \
    --net=host --uts=host --ipc=host \
    --device=/dev/dri --device=/dev/kfd \
    --security-opt=seccomp=unconfined \
    --group-add=video \
    --cap-add=SYS_PTRACE \
    ${_cont_opts[@]+"${_cont_opts[@]}"} \
    --shm-size=128g \
    --ulimit=memlock=-1 \
    --ulimit=stack=67108864 \
    --ulimit=nofile=1048576:1048576 \
    --name="${CONT_NAME}" "${_cont_mounts[@]}" \
    "${CONT}" sleep infinity
sleep 3

# Editable Primus from the host mount, transformers with Muse Spark, and the MLPerf logging package.
docker exec "${_base_exec_env[@]}" "${CONT_NAME}" bash -lc "
set -e
pip install -q -e '${_primus_mount}' --no-deps 2>/dev/null || true
python -c 'import transformers.models.muse_spark' 2>/dev/null || pip install -q 'transformers==5.20.0'
pip install -q --upgrade --force-reinstall --no-deps 'git+https://github.com/mlcommons/logging.git@${MLPERF_LOGGING_REF}'
"
# a system's own container setup (e.g. configs/MI455X/run_MI455X_1x1x1_cut1.sh pins flydsl)
if [[ -n "${CONT_SETUP:-}" ]]; then
    docker exec "${_base_exec_env[@]}" "${CONT_NAME}" bash -lc "set -e; ${CONT_SETUP}"
fi

for _k in $(seq 1 "${NEXP}"); do
    echo "============================================"
    echo "Beginning trial ${_k} of ${NEXP}"
    echo "============================================"
    if [[ "${RUN_RUNTIME_TUNABLES}" == "1" ]]; then
        bash "${SCRIPT_DIR}/runtime_tunables.sh"
    fi
    if [[ "${CLEAR_CACHES}" == "1" ]]; then
        sync
        echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null || true
    fi
    # SEED=<n> on the host: the same seed for every trial (default: random per trial)
    _run_env=("${_base_exec_env[@]}" --env="SEED=${SEED:-${RANDOM}}")
    set +e
    docker exec "${_run_env[@]}" "${CONT_NAME}" bash -lc "bash ${_example_dir}/run_and_time.sh" \
        2>&1 | tee "${_logfile_base}_${_k}.log"
    _trial_exit=${PIPESTATUS[0]}
    set -e
    if [[ "${_trial_exit}" -ne 0 ]]; then
        echo "[ERROR] Trial ${_k} failed with exit code ${_trial_exit}" >&2
        exit "${_trial_exit}"
    fi
    [[ -f "${LOGDIR}/mlperf_logging.out" ]] && \
        cp -f "${LOGDIR}/mlperf_logging.out" "${LOGDIR}/artifacts/mlperf_logging_${DATESTAMP}_${_k}.out"
    [[ -f "${LOGDIR}/train.mlperfposttrain.exp.log" ]] && \
        cp -f "${LOGDIR}/train.mlperfposttrain.exp.log" "${LOGDIR}/artifacts/train_${DATESTAMP}_${_k}.log"
    if [[ "${CHECK_COMPLIANCE}" == "1" ]]; then
        docker exec "${_run_env[@]}" "${CONT_NAME}" bash -lc \
            "python3 -m mlperf_logging.compliance_checker --usage training --ruleset '${MLPERF_RULESET}' \
             --log_output '/results/compliance_${DATESTAMP}_${_k}.out' '/results/mlperf_logging.out'" \
            || echo "[WARN] Compliance check failed for trial ${_k} (non-blocking; no ruleset has this benchmark yet)"
    fi
done
echo "[OK] Completed ${NEXP} trial(s). Logs: ${_logfile_base}_*.log  MLLOG: ${LOGDIR}/mlperf_logging.out"
