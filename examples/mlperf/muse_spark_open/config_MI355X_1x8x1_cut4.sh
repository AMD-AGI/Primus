#!/bin/bash
# MLPerf Muse Spark Open TextVQA SFT: single-node development configuration (1 node x 8 GPUs) on a
# 4-layer cut of the released checkpoint (scripts/make_hf_cut.py --layers 4). It runs the whole
# reference flow (conversion with the vision tower, trainable tower, TextVQA data, generation-based
# eval, MLLOG) at a size one node holds; its accuracy says nothing about the full model's.
# Tested on MI325X (gfx942) as well; set DGXSYSTEM to name the platform in the MLLOG lines.
export DGXSYSTEM=${DGXSYSTEM:-MI355X_1x8x1_cut4}
export GPUS_PER_NODE=8
export NNODES=1
export NODE_RANK=0
export MASTER_ADDR=localhost
export MASTER_PORT=29512
export PRIMUS_PATH=${PRIMUS_PATH:-/workspace/Primus}
export PYTHONPATH="${PRIMUS_PATH}:${PRIMUS_PATH}/third_party/Megatron-LM:${PYTHONPATH:-}"
export EXP=${PRIMUS_PATH}/examples/mlperf/muse_spark_open/configs/MI355X/muse_spark_open_textvqa_sft.yaml
export DATA_PATH=${DATA_PATH:-/data}

# model and data (under /data: run_with_docker.sh mounts DATADIR there)
export MUSE_SPARK_HF_PATH=${MUSE_SPARK_HF_PATH:-/data/Muse-Spark-Open-816B-A42B-cut4}
export TEXTVQA_DIR=${TEXTVQA_DIR:-/data/textvqa}
export PRIMUS_NUM_LAYERS=${PRIMUS_NUM_LAYERS:-4}

# schedule: a short run that shows the loss falling and the accuracy moving
export PRIMUS_TRAIN_ITERS=${PRIMUS_TRAIN_ITERS:-100}
export PRIMUS_MICRO_BATCH_SIZE=${PRIMUS_MICRO_BATCH_SIZE:-1}
export PRIMUS_GLOBAL_BATCH_SIZE=${PRIMUS_GLOBAL_BATCH_SIZE:-32}
export PRIMUS_LR=${PRIMUS_LR:-2.0e-5}
export PRIMUS_MIN_LR=${PRIMUS_MIN_LR:-2.0e-6}
export PRIMUS_LR_WARMUP_ITERS=${PRIMUS_LR_WARMUP_ITERS:-5}
export PRIMUS_EVAL_INTERVAL=${PRIMUS_EVAL_INTERVAL:-50}
export PRIMUS_EVAL_ITERS=${PRIMUS_EVAL_ITERS:-1}
export PRIMUS_EVAL_SAMPLES=${PRIMUS_EVAL_SAMPLES:-512}
export MLPERF_EVAL_SAMPLES=${PRIMUS_EVAL_SAMPLES}
export PRIMUS_EVAL_KV_CACHE=${PRIMUS_EVAL_KV_CACHE:-true}  # generation with a key / value cache
export TARGET_ACCURACY=${TARGET_ACCURACY:-1.0}   # not reachable by a cut: the run goes to train_iters

# the quality metric and a schedule in samples (README.md, "Quality metric"; run_and_time.sh applies
# them). Unset: the accuracy target and the step-based values above.
export QUALITY_METRIC=${QUALITY_METRIC:-accuracy}               # accuracy | val_loss
export TARGET_VAL_LOSS=${TARGET_VAL_LOSS:-}                     # val_loss: per question, lower is better
export PRIMUS_EVAL_LOSS_SAMPLES=${PRIMUS_EVAL_LOSS_SAMPLES:-0}   # val_loss: validation rows (0: all)
export TRAIN_EPOCHS=${TRAIN_EPOCHS:-}                           # train_iters = floor(epochs x 34,602 / GBS)
export EVAL_INTERVAL_SAMPLES=${EVAL_INTERVAL_SAMPLES:-}         # eval_interval = samples / GBS, rounded
# a dead node stops the run in minutes, not Primus's SFT default of an hour
export PRIMUS_DIST_TIMEOUT_MINUTES=${PRIMUS_DIST_TIMEOUT_MINUTES:-20}

# parallelism: one node, experts over the 8 GPUs
export PRIMUS_TP=${PRIMUS_TP:-1}
export PRIMUS_PP=${PRIMUS_PP:-1}
export PRIMUS_EP=${PRIMUS_EP:-8}
export PRIMUS_SP=${PRIMUS_SP:-false}
export EXTRA_ARGS=${EXTRA_ARGS:-}

# MLPerf logging (mlperf_logging_patches.py)
export ENABLE_MLLOG=1
export MLLOG_OUTPUT_FILE=${MLLOG_OUTPUT_FILE:-/results/mlperf_logging.out}
export MLLOG_SUBMISSION_BENCHMARK=muse_spark_open
export MLLOG_SUBMISSION_DIVISION=closed
export MLLOG_SUBMISSION_ORG=AMD
export MLLOG_SUBMISSION_PLATFORM=${MLLOG_SUBMISSION_PLATFORM:-${DGXSYSTEM%%_*}}
MLLOG_CONFIG_FILENAME=$(basename "${BASH_SOURCE[0]}")
export MLLOG_CONFIG_FILENAME

export CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
