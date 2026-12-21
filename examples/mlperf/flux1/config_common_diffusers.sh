#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# Runtime settings shared by the diffusers-backend MLPerf recipes (config_MI355X_<n>x8x32_diffusers_<recipe>.sh).
# Source this before primus-cli. It is NOT config_common.sh: that file sets about 80 FLUX_* variables for the native backend
# and Primus-Turbo reads some of them (they select kernels), so it must not leak into a diffusers-backend run.
#
# Every variable here is one the files of this directory already use, with the value and default of config_common.sh
# (paths, offline flags, MLLOG names, ROCm / RCCL tunables). The recipe itself (precision, sharding, fused ops, compile,
# MLPerf harness) is in the recipe YAML. Per-node values come from the config_*.sh that sources this file.

export TQDM_DISABLE=True
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-}

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1

export DATASET_PATH=${DATASET_PATH:-/dataset/cc12m_preprocessed}
export EVAL_DATASET_PATH=${EVAL_DATASET_PATH:-/dataset/coco_preprocessed}
export EMPTY_ENCODINGS_PATH=${EMPTY_ENCODINGS_PATH:-/dataset/empty_encodings}
export MLLOG_OUTPUT_FILE=${MLLOG_OUTPUT_FILE:-/results/mlperf_logging.out}
export MLLOG_CONFIG_FILENAME=${MLLOG_CONFIG_FILENAME:-config_${DGXSYSTEM}.sh}
export MLLOG_SUBMISSION_ORG=AMD
export PRIMUS_WORKSPACE=${PRIMUS_WORKSPACE:-/results/primus_workspace}

export GPU_FORCE_BLIT_COPY_SIZE=${GPU_FORCE_BLIT_COPY_SIZE:-512}
# 4 hardware queues and 2 connections let the reduce-scatter stream leave the compute queue (see config_common.sh).
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-4}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-2}
# Upper bound on the CTAs of an RCCL kernel (run_with_docker_slurm.sh already forwards it).
export NCCL_MAX_CTAS=${NCCL_MAX_CTAS:-64}

export NCCL_NVLS_ENABLE=0
export NCCL_GRAPH_REGISTER=${NCCL_GRAPH_REGISTER:-0}
export NCCL_LOCAL_REGISTER=${NCCL_LOCAL_REGISTER:-0}

export NCCL_MIN_P2P_NCHANNELS=${NCCL_MIN_P2P_NCHANNELS:-32}
export NCCL_MIN_CTAS=${NCCL_MIN_CTAS:-32}
export NCCL_NCHANNELS_PER_NET_PEER=${NCCL_NCHANNELS_PER_NET_PEER:-32}

# Copy-engine parameter all-gather: the recipe YAMLs ask for it (primus_diffusion_parallel.all_gather_backend: rccl_sdma); the
# launcher hook runner/helpers/hooks/06_enable_sdma_all_gather.sh reads this variable and exports the RCCL settings it needs.
export FSDP_ALL_GATHER_BACKEND=${FSDP_ALL_GATHER_BACKEND:-rccl_sdma}
if [[ "${FSDP_ALL_GATHER_BACKEND:-}" == "rccl_sdma" ]]; then
    export NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-2}
    export NCCL_SYM_GIN_KERNELS_ENABLE=${NCCL_SYM_GIN_KERNELS_ENABLE:-0}
    export NCCL_DMABUF_ENABLE=${NCCL_DMABUF_ENABLE:-1}
    export NCCL_HIER_CE_COLL_NUM_CTX=${NCCL_HIER_CE_COLL_NUM_CTX:-1}
else
    export NCCL_DMABUF_ENABLE=${NCCL_DMABUF_ENABLE:-0}
fi
export FSDP_ALL_GATHER_IMPL=${FSDP_ALL_GATHER_IMPL:-symm}

export NCCL_IB_HCA=${NCCL_IB_HCA:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}
export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-1}
export NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-none}

export GPUS_PER_NODE=8
export SEED=${SEED:-10007}
export MLPERF_CLEAR_CACHES=${MLPERF_CLEAR_CACHES:-true}
export MLPERF_WARMUP_TRAIN_STEPS=2
export MLPERF_WARMUP_VALIDATION_STEPS=2
export TARGET_ACCURACY=${TARGET_ACCURACY:-0.586}
export VAL_CHECK_INTERVAL=${VAL_CHECK_INTERVAL:-262144}
# 1-node MLPerf recipe evaluates at the train microbatch, not batch 1.
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-${LOCAL_BATCH_SIZE:-32}}
export DP_REPLICATE=${DP_REPLICATE:-1}

# The recipe YAML is the file next to the config (mounted at /workspace/code); the config sets EXP before sourcing this file.
export EXP=${EXP:?the config_*.sh must set EXP before sourcing config_common_diffusers.sh}
