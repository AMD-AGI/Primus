#!/bin/bash
# Shared TextVQA schedule for the MI355X SFT and LoRA curve configs.
# Keep the exact update count. Rounding two epochs at GBS 64 would give 1,081.
export SEED=${SEED:-56842545}
export PRIMUS_GLOBAL_BATCH_SIZE=64 PRIMUS_MICRO_BATCH_SIZE=1
export TRAIN_EPOCHS="" PRIMUS_TRAIN_ITERS=1080 PRIMUS_LR_WARMUP_ITERS=20
export PRIMUS_LOG_INTERVAL=1 PRIMUS_EVAL_ITERS=1
export PRIMUS_EVAL_INTERVAL=54 EVAL_INTERVAL_SAMPLES=3456
export PRIMUS_EVAL_SAMPLES=1000 MLPERF_EVAL_SAMPLES=1000 PRIMUS_EVAL_LOSS_SAMPLES=1000
export QUALITY_METRIC=accuracy TARGET_ACCURACY=1.0
export EXTRA_ARGS="--sft_eval_generation true --sft_eval_loss true --sft_eval_loss_samples 1000${EXTRA_ARGS:+ $EXTRA_ARGS}"
source "$(dirname "${BASH_SOURCE[0]}")/../../config_MI355X_16x8x1.sh"
export MLLOG_CONFIG_FILENAME="config_${DGXSYSTEM}.sh"
