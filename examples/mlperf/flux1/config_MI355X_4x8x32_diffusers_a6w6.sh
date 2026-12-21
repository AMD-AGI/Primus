#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# A6W6 recipe on the diffusers backend, 4 nodes: the values of the Megatron v6.1 submission (LR 2.5e-4 constant after 800
# warm-up steps, 20000 steps as the cap, global batch 1024).
export DGXSYSTEM=MI355X_4x8x32_diffusers_a6w6
export NNODES=4
export DGXNNODES=${NNODES}
export MLLOG_SUBMISSION_PLATFORM=MI355X
export LOCAL_BATCH_SIZE=32
export GRADIENT_ACCUMULATION_STEPS=1
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-$LOCAL_BATCH_SIZE}
export GLOBAL_BATCH_SIZE=1024
export LR=${LR:-0.00025}
export WARMUP_STEPS=${WARMUP_STEPS:-800}
export MAX_STEPS=${MAX_STEPS:-20000}
export NCCL_IB_QPS_PER_CONNECTION=${NCCL_IB_QPS_PER_CONNECTION:-2}
export NCCL_IB_SPLIT_DATA_ON_QPS=${NCCL_IB_SPLIT_DATA_ON_QPS:-0}
export NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-1048576}  # as in the Megatron v6.1 submission (CPU-free step boundary)
export EXP=${EXP:-/workspace/code/flux.1_schnell_t2i_diffusers-a6w6-pretrain.yaml}

# shellcheck disable=SC1091
source "$(dirname -- "${BASH_SOURCE[0]}")/config_common_diffusers.sh"
