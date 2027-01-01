#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# A6W4 recipe on the diffusers backend, 1 node(s): the values of the native v6.1 config_MI355X_1x8x32.sh (batch, LR, warm-up, switch step).
export DGXSYSTEM=MI355X_1x8x32_diffusers_a6w4
export NNODES=1
export DGXNNODES=${NNODES}
export MLLOG_SUBMISSION_PLATFORM=MI355X
export LOCAL_BATCH_SIZE=${LOCAL_BATCH_SIZE:-32}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-2}
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-$LOCAL_BATCH_SIZE}
# Only run_and_time.sh reads this (it echoes it); the run's own global batch is the product of the values above and its ranks.
export GLOBAL_BATCH_SIZE=$((LOCAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * NNODES * 8))
export LR=${LR:-0.0002}
export WARMUP_STEPS=${WARMUP_STEPS:-1600}
export MAX_STEPS=${MAX_STEPS:-30000}
export EXP=${EXP:-/workspace/code/flux.1_schnell_t2i_diffusers-a6w4-pretrain.yaml}

# shellcheck disable=SC1091
source "$(dirname -- "${BASH_SOURCE[0]}")/config_common_diffusers.sh"
