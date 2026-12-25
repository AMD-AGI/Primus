#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# A6W4 recipe on the diffusers backend, 8 node(s): the values of the native v6.1 config_MI355X_8x8x32.sh (batch, LR, warm-up, switch step).
export DGXSYSTEM=MI355X_8x8x32_diffusers_a6w4
export NNODES=8
export DGXNNODES=${NNODES}
export MLLOG_SUBMISSION_PLATFORM=MI355X
export LOCAL_BATCH_SIZE=32
export GRADIENT_ACCUMULATION_STEPS=1
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-$LOCAL_BATCH_SIZE}
export GLOBAL_BATCH_SIZE=2048
export LR=${LR:-0.00027}
export WARMUP_STEPS=${WARMUP_STEPS:-0}
export MAX_STEPS=${MAX_STEPS:-30000}
export DP_REPLICATE=${DP_REPLICATE:-2}
export FLUX_FPROP_SWITCH_STEP=${FLUX_FPROP_SWITCH_STEP-4150}  # 8.5M samples; feeds primus_diffusion_precision.fprop_switch_step in the YAML
export EXP=${EXP:-/workspace/code/flux.1_schnell_t2i_diffusers-a6w4-pretrain.yaml}

# shellcheck disable=SC1091
source "$(dirname -- "${BASH_SOURCE[0]}")/config_common_diffusers.sh"
