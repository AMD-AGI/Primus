#!/bin/bash
# Timed MLPerf run of the Muse Spark Open TextVQA SFT inside the container (run_with_docker.sh
# calls it with the config_${DGXSYSTEM}.sh environment). The posttrain hook converts
# MUSE_SPARK_HF_PATH (with the vision tower) into ${DATA_PATH}/megatron_checkpoints on the first
# run and reuses that conversion afterwards.

set -e

mkdir -p /results
cd "${PRIMUS_PATH}/examples/mlperf/muse_spark_open"

if [[ -n "${SLURM_NNODES:-}" && "${SLURM_NNODES}" -gt 1 ]]; then
    NNODES="${SLURM_NNODES}"
    NODE_RANK="${SLURM_NODEID:-0}"
fi

echo "============================================"
echo "MLPerf Muse Spark Open TextVQA SFT"
echo "============================================"
echo "Config:  ${EXP}"
echo "Model:   ${MUSE_SPARK_HF_PATH} (${PRIMUS_NUM_LAYERS:-62} layers)"
echo "Data:    ${TEXTVQA_DIR}"
echo "GPUs:    ${GPUS_PER_NODE} x ${NNODES} nodes (rank ${NODE_RANK}, master ${MASTER_ADDR}:${MASTER_PORT})"
echo "Layout:  TP ${PRIMUS_TP} PP ${PRIMUS_PP} EP ${PRIMUS_EP} ${EXTRA_ARGS:+(extra: ${EXTRA_ARGS})}"
echo "Seed:    ${SEED:-1234}"
echo "============================================"

for f in "${MUSE_SPARK_HF_PATH}/config.json" "${TEXTVQA_DIR}/train.jsonl" "${TEXTVQA_DIR}/validation.jsonl"; do
    if [[ ! -f "$f" ]]; then
        echo "[ERROR] missing $f (README.md: prepare the model and the data first)" >&2
        exit 1
    fi
done

# one run per MLLOG file (run_with_docker.sh copies it after each trial)
if [[ -n "${MLLOG_OUTPUT_FILE:-}" && -f "${MLLOG_OUTPUT_FILE}" && "${NODE_RANK:-0}" == 0 ]]; then
    rm -f "${MLLOG_OUTPUT_FILE}"
fi

start=$(date +%s)
start_fmt=$(date +%Y-%m-%d\ %r)
echo "STARTING TIMING RUN AT $start_fmt"

set +e
# shellcheck disable=SC2086  # EXTRA_ARGS is a list of CLI overrides
"${PRIMUS_PATH}/primus-cli" direct --log_file "/results/logs/log_$(date +%Y%m%d_%H%M%S).txt" -- \
    train posttrain --config "${EXP}" ${EXTRA_ARGS:-} \
    2>&1 | tee /results/train.mlperfposttrain.exp.log
ret_code=${PIPESTATUS[0]}
set -e

end=$(date +%s)
end_fmt=$(date +%Y-%m-%d\ %r)
echo "ENDING TIMING RUN AT $end_fmt"
result=$(( end - start ))
echo "RESULT,MUSE_SPARK_OPEN_TEXTVQA,,$result,AMD,$start_fmt"

if [[ $ret_code != 0 ]]; then
    echo "Training failed with exit code: $ret_code"
    exit "$ret_code"
fi
exit 0
