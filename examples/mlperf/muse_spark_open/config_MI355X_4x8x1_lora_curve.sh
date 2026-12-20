#!/bin/bash
# LoRA on four MI355X nodes. Two microbatches per rank at global batch 64.
export DGXSYSTEM=MI355X_4x8x1_lora_curve
export NNODES=4
export PRIMUS_TP=1 PRIMUS_PP=1 PRIMUS_EP=32 PRIMUS_SP=false
export PRIMUS_LR=${PRIMUS_LR:-1.0e-4}
export PRIMUS_MIN_LR=${PRIMUS_MIN_LR:-1.0e-5}
export PRIMUS_LORA_DIM=16 PRIMUS_LORA_ALPHA=32 PRIMUS_LORA_DROPOUT=0.1
source "$(dirname "${BASH_SOURCE[0]}")/configs/MI355X/textvqa_curve.sh"
# The portable LoRA experiment inherits the MI355X architecture and disables Turbo.
export EXP="${PRIMUS_PATH}/examples/mlperf/muse_spark_open/configs/GB300/muse_spark_open_textvqa_lora.yaml"
