#!/bin/bash
# Timed MLPerf run of the Muse Spark Open TextVQA SFT inside the container (run_with_docker.sh and
# run_with_slurm.sh call it with the config_${DGXSYSTEM}.sh environment). The posttrain hook converts
# MUSE_SPARK_HF_PATH (with the vision tower) into ${DATA_PATH}/megatron_checkpoints on the first
# run and reuses that conversion afterwards, unless PRIMUS_PRETRAINED_CHECKPOINT names one.
# MLPERF_DRY_RUN=1 prints the training command and exits.

set -e

if [[ -n "${SLURM_NNODES:-}" && "${SLURM_NNODES}" -gt 1 ]]; then
    NNODES="${SLURM_NNODES}"
    NODE_RANK="${SLURM_NODEID:-0}"
fi

# The config's switches (README.md, "Quality metric"): a schedule in samples, and the validation
# loss as the quality metric instead of the TextVQA accuracy.
GBS="${PRIMUS_GLOBAL_BATCH_SIZE}"
if [[ -n "${TRAIN_EPOCHS:-}" ]]; then
    # whole global batches within the epochs: one epoch is 270 steps at GBS 128
    PRIMUS_TRAIN_ITERS=$(python3 -c "print(int(${TRAIN_EPOCHS} * ${MLPERF_TRAIN_SAMPLES:-34602} // ${GBS}))")
    export PRIMUS_TRAIN_ITERS
fi
if [[ -n "${EVAL_INTERVAL_SAMPLES:-}" ]]; then
    # the nearest whole step, half up: 3,456 samples are 27 steps at GBS 128, 14 at GBS 256; at
    # least 1 (fewer samples than half a batch: every step; 0 would turn the evaluation off)
    PRIMUS_EVAL_INTERVAL=$(((2 * EVAL_INTERVAL_SAMPLES + GBS) / (2 * GBS)))
    ((PRIMUS_EVAL_INTERVAL >= 1)) || PRIMUS_EVAL_INTERVAL=1
    export PRIMUS_EVAL_INTERVAL
fi
case "${QUALITY_METRIC:-accuracy}" in
    accuracy)
        _target="TextVQA accuracy >= ${TARGET_ACCURACY}"
        ;;
    val_loss)
        : "${TARGET_VAL_LOSS:?QUALITY_METRIC=val_loss needs TARGET_VAL_LOSS}"
        _rows="${PRIMUS_EVAL_LOSS_SAMPLES:-0}"
        [[ "${_rows}" == 0 ]] && _rows=all
        _target="validation loss per question <= ${TARGET_VAL_LOSS} (validation rows: ${_rows})"
        EXTRA_ARGS="--sft_eval_generation false --sft_eval_loss true --sft_eval_loss_samples ${PRIMUS_EVAL_LOSS_SAMPLES:-0} \
--mlperf_target_accuracy null --target_val_loss ${TARGET_VAL_LOSS} ${EXTRA_ARGS:-}"
        ;;
    *)
        echo "[ERROR] QUALITY_METRIC must be accuracy or val_loss, not ${QUALITY_METRIC}" >&2
        exit 1
        ;;
esac

echo "============================================"
echo "MLPerf Muse Spark Open TextVQA SFT"
echo "============================================"
echo "Config:  ${EXP}"
echo "Model:   ${MUSE_SPARK_HF_PATH} (${PRIMUS_NUM_LAYERS:-62} layers)"
echo "Data:    ${TEXTVQA_DIR}"
echo "GPUs:    ${GPUS_PER_NODE} x ${NNODES} nodes (rank ${NODE_RANK}, master ${MASTER_ADDR}:${MASTER_PORT})"
echo "Layout:  TP ${PRIMUS_TP} PP ${PRIMUS_PP} EP ${PRIMUS_EP} ${EXTRA_ARGS:+(extra: ${EXTRA_ARGS})}"
echo "Steps:   ${PRIMUS_TRAIN_ITERS} at GBS ${GBS}, evaluation every ${PRIMUS_EVAL_INTERVAL}"
echo "Target:  ${_target}"
echo "Seed:    ${SEED:-1234}"
echo "============================================"

_cmd=("${PRIMUS_PATH}/primus-cli" direct --log_file "/results/logs/log_$(date +%Y%m%d_%H%M%S).txt" --
    train posttrain --config "${EXP}")
# shellcheck disable=SC2206  # EXTRA_ARGS is a list of CLI overrides
_cmd+=(${EXTRA_ARGS:-})
if [[ "${MLPERF_DRY_RUN:-0}" == 1 ]]; then
    echo "PRIMUS_TRAIN_ITERS=${PRIMUS_TRAIN_ITERS} PRIMUS_EVAL_INTERVAL=${PRIMUS_EVAL_INTERVAL} ${_cmd[*]}"
    exit 0
fi

mkdir -p /results
cd "${PRIMUS_PATH}/examples/mlperf/muse_spark_open"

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
"${_cmd[@]}" 2>&1 | tee /results/train.mlperfposttrain.exp.log
ret_code=${PIPESTATUS[0]}
set -e

end=$(date +%s)
end_fmt=$(date +%Y-%m-%d\ %r)
echo "ENDING TIMING RUN AT $end_fmt"
result=$((end - start))
echo "RESULT,MUSE_SPARK_OPEN_TEXTVQA,,$result,${MLLOG_SUBMISSION_ORG:-AMD},$start_fmt"

if [[ $ret_code != 0 ]]; then
    echo "Training failed with exit code: $ret_code"
    exit "$ret_code"
fi
exit 0
