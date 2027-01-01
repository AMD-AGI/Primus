#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# A6W6 recipe on the diffusers backend, 1 node: 8 GPUs x local batch 32 x gradient accumulation 1 = global batch 256.
# The Megatron v6.1 submission this recipe follows ran on 4 nodes only. LR 2e-4 and warm-up 1600 are the values the MLPerf
# Flux reference table gives for global batch 512; it has no row for 256, so they are not RCP-anchored.
# MAX_STEPS 80000 x 256 = 20.48M samples, the sample budget of the 4-node cap (20000 x 1024); the run stops at the target loss.
export DGXSYSTEM=MI355X_1x8x32_diffusers_a6w6
export NNODES=1
export DGXNNODES=${NNODES}
export MLLOG_SUBMISSION_PLATFORM=MI355X
export LOCAL_BATCH_SIZE=${LOCAL_BATCH_SIZE:-32}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-$LOCAL_BATCH_SIZE}
# Only run_and_time.sh reads this (it echoes it); the run's own global batch is the product of the values above and its ranks.
export GLOBAL_BATCH_SIZE=$((LOCAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * NNODES * 8))
export LR=${LR:-0.0002}
export WARMUP_STEPS=${WARMUP_STEPS:-1600}
export MAX_STEPS=${MAX_STEPS:-80000}
export EXP=${EXP:-/workspace/code/flux.1_schnell_t2i_diffusers-a6w6-pretrain.yaml}

# shellcheck disable=SC1091
source "$(dirname -- "${BASH_SOURCE[0]}")/config_common_diffusers.sh"
