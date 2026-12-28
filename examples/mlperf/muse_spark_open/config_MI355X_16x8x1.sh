#!/bin/bash
# MLPerf Muse Spark Open TextVQA SFT: the full model on 16 nodes x 8 MI355X (128 GPUs).
# Run on 16 x 8 MI355X (README.md, "Full model, 16 nodes"). The layout is the smallest the
# Muse Spark memory check fits with the trainable vision tower: TP 8, PP 2, EP 64 (DP 8), about
# 124 GB of model states per GPU (weights, grads, distributed-optimizer states; activations
# not counted). The LR is the sweep's best (1.25e-6, of 1e-5 to 6.25e-7); TARGET_ACCURACY is not
# set yet (proposed: 0.900 on the first 1,000 validation questions).
export DGXSYSTEM=${DGXSYSTEM:-MI355X_16x8x1}
export GPUS_PER_NODE=8
export NNODES=${NNODES:-16}
export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-29512}
export PRIMUS_PATH=${PRIMUS_PATH:-/workspace/Primus}
export PYTHONPATH="${PRIMUS_PATH}:${PRIMUS_PATH}/third_party/Megatron-LM:${PYTHONPATH:-}"
export EXP=${PRIMUS_PATH}/examples/mlperf/muse_spark_open/configs/MI355X/muse_spark_open_textvqa_sft.yaml
export DATA_PATH=${DATA_PATH:-/data}

# the released checkpoint (all 62 layers); convert it once with the vision tower before timing
# (README.md: "Full model") and point the run at the conversion (the posttrain hook reads it from
# the experiment, so it is set here, not in EXTRA_ARGS)
export MUSE_SPARK_HF_PATH=${MUSE_SPARK_HF_PATH:-/data/Muse-Spark-Open-816B-A42B}
export PRIMUS_PRETRAINED_CHECKPOINT=${PRIMUS_PRETRAINED_CHECKPOINT:-/data/megatron_checkpoints/Muse-Spark-Open-816B-A42B_native_torch_dist_vision}
export TEXTVQA_DIR=${TEXTVQA_DIR:-/data/textvqa}
export PRIMUS_NUM_LAYERS=62

# schedule (pilot values): one TextVQA epoch is 34,602 samples = 270 steps at GBS 128
export PRIMUS_TRAIN_ITERS=${PRIMUS_TRAIN_ITERS:-540}
export PRIMUS_MICRO_BATCH_SIZE=${PRIMUS_MICRO_BATCH_SIZE:-1}
export PRIMUS_GLOBAL_BATCH_SIZE=${PRIMUS_GLOBAL_BATCH_SIZE:-128}
export PRIMUS_LR=${PRIMUS_LR:-1.25e-6}   # the LR sweep (README.md, "Full model, 16 nodes")
export PRIMUS_MIN_LR=${PRIMUS_MIN_LR:-0.0}
export PRIMUS_LR_WARMUP_ITERS=${PRIMUS_LR_WARMUP_ITERS:-10}
export PRIMUS_EVAL_INTERVAL=${PRIMUS_EVAL_INTERVAL:-54}
export PRIMUS_EVAL_ITERS=${PRIMUS_EVAL_ITERS:-1}
export PRIMUS_EVAL_SAMPLES=${PRIMUS_EVAL_SAMPLES:-0}   # the whole validation set (5,000)
export PRIMUS_EVAL_KV_CACHE=${PRIMUS_EVAL_KV_CACHE:-true}  # generation with a key / value cache
export TARGET_ACCURACY=${TARGET_ACCURACY:-1.0}        # set after the pilots

# the quality metric and a schedule in samples (README.md, "Quality metric"; run_and_time.sh applies
# them). Unset: the accuracy target and the step-based values above.
export QUALITY_METRIC=${QUALITY_METRIC:-accuracy}               # accuracy | val_loss
export TARGET_VAL_LOSS=${TARGET_VAL_LOSS:-}                     # val_loss: per question, lower is better
export PRIMUS_EVAL_LOSS_SAMPLES=${PRIMUS_EVAL_LOSS_SAMPLES:-0}   # val_loss: validation rows (0: all)
export TRAIN_EPOCHS=${TRAIN_EPOCHS:-}                           # train_iters = floor(epochs x 34,602 / GBS)
export EVAL_INTERVAL_SAMPLES=${EVAL_INTERVAL_SAMPLES:-}         # eval_interval = samples / GBS, rounded
# a dead node stops the run in minutes, not Primus's SFT default of an hour
export PRIMUS_DIST_TIMEOUT_MINUTES=${PRIMUS_DIST_TIMEOUT_MINUTES:-20}

# parallelism
export PRIMUS_TP=${PRIMUS_TP:-8}
export PRIMUS_PP=${PRIMUS_PP:-2}
export PRIMUS_EP=${PRIMUS_EP:-64}
export PRIMUS_SP=${PRIMUS_SP:-true}
export EXTRA_ARGS=${EXTRA_ARGS:-}

# MLPerf logging (mlperf_logging_patches.py)
export ENABLE_MLLOG=1
export MLLOG_OUTPUT_FILE=${MLLOG_OUTPUT_FILE:-/results/mlperf_logging.out}
export MLLOG_SUBMISSION_BENCHMARK=muse_spark_open
export MLLOG_SUBMISSION_DIVISION=closed
export MLLOG_SUBMISSION_ORG=AMD
export MLLOG_SUBMISSION_PLATFORM=MI355X
MLLOG_CONFIG_FILENAME=$(basename "${BASH_SOURCE[0]}")
export MLLOG_CONFIG_FILENAME

export CUDA_DEVICE_MAX_CONNECTIONS=1
# PXN on (NCCL's default; Primus's base environment turns it off): on an AINIC network the
# cross-node expert all-to-all fails without it (ibv_reg_mr_iova2: Invalid argument)
export NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE:-0}
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
