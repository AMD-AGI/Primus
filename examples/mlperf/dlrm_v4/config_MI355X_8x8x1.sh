#!/bin/bash
# MLPerf DLRMv4, 8 MI355X nodes x 8 GPUs; one Primus parent per node.
# Preserve the launcher's rendezvous across the one-node base configuration.
_dlrm_node_rank=${NODE_RANK-} _dlrm_master_addr=${MASTER_ADDR-} _dlrm_master_port=${MASTER_PORT-}
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/config_MI355X_1x8x1.sh"
unset NODE_RANK MASTER_ADDR
[[ -n "$_dlrm_node_rank" ]] && export NODE_RANK="$_dlrm_node_rank"
[[ -n "$_dlrm_master_addr" ]] && export MASTER_ADDR="$_dlrm_master_addr"
[[ -n "$_dlrm_master_port" ]] && export MASTER_PORT="$_dlrm_master_port"
unset _dlrm_node_rank _dlrm_master_addr _dlrm_master_port

export DGXSYSTEM=MI355X_8x8x1
export NNODES=8
export BATCH_SIZE=256  # Per GPU; global batch = 8 x 8 x 256 = 16384.
export DENSE_LR=2e-6
export SPARSE_LR=2e-6
export LR_WARMUP_STEPS=24000
export NUM_TRAIN_TS=299
export START_TS=0
export SEED=${SEED:-701}
export TORCH_NCCL_HIGH_PRIORITY=0
export BLAS_WARMUP=${BLAS_WARMUP:-1}
export DLRM_BLAS_REPLAY=${DLRM_BLAS_REPLAY:-1}
export PRIMUS_AUTO_DEPS_SYNC=0
export PRIMUS_REBUILD_RCCL=0
# Leave SKIP_EVAL_EPOCH_PCT unset: the trainer derives the first eval from GBS.
unset SKIP_EVAL_EPOCH_PCT
MLLOG_CONFIG_FILENAME=$(basename "${BASH_SOURCE[0]}")
export MLLOG_CONFIG_FILENAME
