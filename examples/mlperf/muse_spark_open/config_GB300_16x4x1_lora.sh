#!/bin/bash
# MLPerf Muse Spark Open TextVQA SFT with LoRA: the full released model on 16 nodes x 4 GB300.
# Adapters on the text decoder's attention projections, the vision projector trained in full,
# everything else frozen (configs/GB300/muse_spark_open_textvqa_lora.yaml), so a GPU holds its
# share of the weights without their gradients and optimizer state. The checkpoint is converted
# beforehand (README.md).
export DGXSYSTEM=${DGXSYSTEM:-GB300_16x4x1_lora}
export GPUS_PER_NODE=4
export NNODES=${NNODES:-16}
export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=29512
export PRIMUS_PATH=${PRIMUS_PATH:-/workspace/Primus}
export PYTHONPATH="${PRIMUS_PATH}:${PRIMUS_PATH}/third_party/Megatron-LM:${PYTHONPATH:-}"
export EXP=${PRIMUS_PATH}/examples/mlperf/muse_spark_open/configs/GB300/muse_spark_open_textvqa_lora.yaml
export DATA_PATH=${DATA_PATH:-/data}

# model and data (under /data: run_with_docker.sh mounts DATADIR there)
export MUSE_SPARK_HF_PATH=${MUSE_SPARK_HF_PATH:-/data/Muse-Spark-Open-816B-A42B}
export PRIMUS_PRETRAINED_CHECKPOINT=${PRIMUS_PRETRAINED_CHECKPOINT:-/data/megatron_checkpoints/Muse-Spark-Open-816B-A42B_native_torch_dist_vision}
export TEXTVQA_DIR=${TEXTVQA_DIR:-/data/textvqa}
export PRIMUS_NUM_LAYERS=62

# schedule: the full recipe's batch and evaluation points; the LoRA learning rate is not tuned yet
export PRIMUS_TRAIN_ITERS=${PRIMUS_TRAIN_ITERS:-540}
export PRIMUS_MICRO_BATCH_SIZE=${PRIMUS_MICRO_BATCH_SIZE:-1}
export PRIMUS_GLOBAL_BATCH_SIZE=${PRIMUS_GLOBAL_BATCH_SIZE:-128}
export PRIMUS_LR=${PRIMUS_LR:-1.0e-4}
export PRIMUS_MIN_LR=${PRIMUS_MIN_LR:-1.0e-5}
export PRIMUS_LR_WARMUP_ITERS=${PRIMUS_LR_WARMUP_ITERS:-10}
export PRIMUS_EVAL_INTERVAL=${PRIMUS_EVAL_INTERVAL:-54}
export PRIMUS_EVAL_ITERS=${PRIMUS_EVAL_ITERS:-1}
export PRIMUS_EVAL_SAMPLES=${PRIMUS_EVAL_SAMPLES:-0}   # the whole validation set (5,000)
if [[ "${PRIMUS_EVAL_SAMPLES}" != 0 ]]; then export MLPERF_EVAL_SAMPLES=${PRIMUS_EVAL_SAMPLES}; fi
export TARGET_ACCURACY=${TARGET_ACCURACY:-1.0}        # set after the pilots

# parallelism: no pipeline split, the experts over all 64 GPUs
export PRIMUS_TP=${PRIMUS_TP:-1}
export PRIMUS_PP=${PRIMUS_PP:-1}
export PRIMUS_EP=${PRIMUS_EP:-64}
export PRIMUS_SP=${PRIMUS_SP:-false}
export EXTRA_ARGS=${EXTRA_ARGS:-}

# MLPerf logging (mlperf_logging_patches.py)
export ENABLE_MLLOG=1
export MLLOG_OUTPUT_FILE=${MLLOG_OUTPUT_FILE:-/results/mlperf_logging.out}
export MLLOG_SUBMISSION_BENCHMARK=muse_spark_open
export MLLOG_SUBMISSION_DIVISION=closed
export MLLOG_SUBMISSION_ORG=NVIDIA
export MLLOG_SUBMISSION_PLATFORM=${MLLOG_SUBMISSION_PLATFORM:-${DGXSYSTEM%%_*}}
MLLOG_CONFIG_FILENAME=$(basename "${BASH_SOURCE[0]}")
export MLLOG_CONFIG_FILENAME

export CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
