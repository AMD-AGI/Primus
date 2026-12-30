#!/bin/bash
# Data and model for run_MI455X_1x1x1_cut1.sh, on the host, in CPU-only containers of the run's image
# (no GPU is used): the 1-layer cut of Muse Spark Open and TextVQA under DATADIR, each step logged to
# ${DATADIR}/setup_logs/<step>.log (the command, its environment and its output).
#
#   export DATADIR=/data/mlperf_muse_spark_open
#   bash examples/mlperf/muse_spark_open/configs/MI455X/setup_MI455X_1x1x1_cut1.sh
#
# MUSE_SPARK_WEIGHTS selects the cut's weights:
#   unsloth (default)  the released bf16 weights from unsloth/Muse-Spark-Open-816B-A42B, an ungated
#                      upload of the model (no HF_TOKEN; same config, processor and chat template as the
#                      revision make_hf_cut.py pins; for speed runs, not the accuracy reference)
#   meta               meta-models/Muse-Spark-Open-816B-A42B at make_hf_cut.py's pinned revision (gated:
#                      HF_TOKEN with access to the model)
#   random             random weights (scripts/make_random_hf_cut.py) with unsloth's non-weight files
# Steps already done (their output present) are skipped; the two downloads run in parallel.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRIMUS_HOST="$(cd "${HERE}/../../../../.." && pwd)"
RECIPE=/workspace/Primus/examples/mlperf/muse_spark_open

: "${DATADIR:?set DATADIR (the host directory run_with_docker.sh mounts at /data)}"
CONT=${CONT:-unifiedtrainingdockers.azurecr.io/utd/nightly:primus_rocm10.4_20261216}
MUSE_SPARK_WEIGHTS=${MUSE_SPARK_WEIGHTS:-unsloth}
NUM_LAYERS=${PRIMUS_NUM_LAYERS:-1}
CUT_DIR=Muse-Spark-Open-816B-A42B-cut${NUM_LAYERS}
UNSLOTH_REPO=unsloth/Muse-Spark-Open-816B-A42B
UNSLOTH_REVISION=49cade7b0c6ed297f0434229ac67eea5f9ae1220
LOGS="${DATADIR}/setup_logs"
mkdir -p "${DATADIR}" "${LOGS}"

# one CPU-only container per step: the image's Python (huggingface_hub, pyarrow, requests, Pillow),
# Primus mounted read-only, DATADIR at /data; HF_TOKEN is passed by name only (never on the command line)
step() {
    local name=$1
    shift
    local log="${LOGS}/${name}.log"
    {
        echo "# $(date -u +%FT%TZ) ${name}"
        echo "# image: ${CONT}  Primus: ${PRIMUS_HOST} ($(git -C "${PRIMUS_HOST}" rev-parse --short HEAD 2>/dev/null || echo no git))"
        echo "# command: $*"
    } >"${log}"
    docker run --rm --name "muse-setup-${name}-$$" \
        -v "${PRIMUS_HOST}:/workspace/Primus:ro" -v "${DATADIR}:/data" \
        -e HF_TOKEN -e HF_HOME=/data/.cache/huggingface \
        "${CONT}" bash -lc "source /opt/venv/bin/activate 2>/dev/null || true; set -e; $*; chmod -R a+rX /data" \
        >>"${log}" 2>&1
    echo "# $(date -u +%FT%TZ) ${name} done" >>"${log}"
}

model() {
    if [[ -f "${DATADIR}/${CUT_DIR}/cut.json" ]]; then
        echo "[setup] ${CUT_DIR} exists, skipped"
        return
    fi
    case "${MUSE_SPARK_WEIGHTS}" in
    unsloth)
        step model python "${RECIPE}/scripts/make_hf_cut.py" --repo "${UNSLOTH_REPO}" \
            --revision "${UNSLOTH_REVISION}" --layers "${NUM_LAYERS}" --out "/data/${CUT_DIR}"
        ;;
    meta)
        step model python "${RECIPE}/scripts/make_hf_cut.py" --layers "${NUM_LAYERS}" --out "/data/${CUT_DIR}"
        ;;
    random)
        # transformers 5.20: Muse Spark's model class
        step model "pip install -q transformers==5.20.0 && python ${RECIPE}/scripts/make_random_hf_cut.py \
            --repo ${UNSLOTH_REPO} --revision ${UNSLOTH_REVISION} --layers ${NUM_LAYERS} --out /data/${CUT_DIR}"
        ;;
    *)
        echo "MUSE_SPARK_WEIGHTS=${MUSE_SPARK_WEIGHTS}: unsloth, meta or random" >&2
        return 1
        ;;
    esac
}

textvqa() {
    if [[ -f "${DATADIR}/textvqa/manifest.json" ]]; then
        echo "[setup] textvqa exists, skipped"
        return
    fi
    step textvqa python "${RECIPE}/scripts/prepare_textvqa.py" --out /data/textvqa --cache /data/.cache/textvqa
}

echo "[setup] DATADIR=${DATADIR} weights=${MUSE_SPARK_WEIGHTS} layers=${NUM_LAYERS} logs=${LOGS}"
model &
model_pid=$!
textvqa &
textvqa_pid=$!
rc=0
wait "${model_pid}" || { echo "[setup] model failed: ${LOGS}/model.log" >&2; rc=1; }
wait "${textvqa_pid}" || { echo "[setup] textvqa failed: ${LOGS}/textvqa.log" >&2; rc=1; }
[[ ${rc} -eq 0 ]] && du -sh "${DATADIR}/${CUT_DIR}" "${DATADIR}/textvqa"
exit "${rc}"
