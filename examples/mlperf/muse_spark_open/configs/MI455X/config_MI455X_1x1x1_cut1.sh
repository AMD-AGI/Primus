#!/bin/bash
# MLPerf Muse Spark Open TextVQA SFT: single-GPU development configuration on MI455X (gfx1250) with a
# 1-layer cut of the released checkpoint (scripts/make_hf_cut.py --layers 1). It runs the whole
# reference flow (conversion with the vision tower, trainable tower, TextVQA data, generation-based
# eval, MLLOG) on one GPU; its accuracy says nothing about the full model's.
export DGXSYSTEM=${DGXSYSTEM:-MI455X_1x1x1_cut1}
export GPUS_PER_NODE=1
export NNODES=1
export NODE_RANK=0
export MASTER_ADDR=localhost
export MASTER_PORT=29512
export PRIMUS_PATH=${PRIMUS_PATH:-/workspace/Primus}
export PYTHONPATH="${PRIMUS_PATH}:${PRIMUS_PATH}/third_party/Megatron-LM:${PYTHONPATH:-}"
export EXP=${PRIMUS_PATH}/examples/mlperf/muse_spark_open/configs/MI455X/muse_spark_open_textvqa_sft.yaml
export DATA_PATH=${DATA_PATH:-/data}

# model and data (under /data: run_with_docker.sh mounts DATADIR there)
export MUSE_SPARK_HF_PATH=${MUSE_SPARK_HF_PATH:-/data/Muse-Spark-Open-816B-A42B-cut1}
export TEXTVQA_DIR=${TEXTVQA_DIR:-/data/textvqa}
export PRIMUS_NUM_LAYERS=${PRIMUS_NUM_LAYERS:-1}
# the vision tower in fp32 (the MI355X experiment's choice), or bf16 with false
export PRIMUS_MUSE_VISION_FP32=${PRIMUS_MUSE_VISION_FP32:-true}
export PRIMUS_MUSE_VISION_FLYDSL_ATTN=${PRIMUS_MUSE_VISION_FLYDSL_ATTN:-false}

# schedule: a short run that shows the loss falling and the accuracy moving
export PRIMUS_TRAIN_ITERS=${PRIMUS_TRAIN_ITERS:-100}
export PRIMUS_MICRO_BATCH_SIZE=1
# gradient accumulation as the MAIDAS projection's Config 1 (k = 12 micro-batches per step per GPU at MBS 1),
# so the step aligns with the projection: one GPU, MBS 1 -> GBS 12
export PRIMUS_GLOBAL_BATCH_SIZE=${PRIMUS_GLOBAL_BATCH_SIZE:-12}
export PRIMUS_LR=${PRIMUS_LR:-2.0e-5}
export PRIMUS_MIN_LR=${PRIMUS_MIN_LR:-2.0e-6}
export PRIMUS_LR_WARMUP_ITERS=${PRIMUS_LR_WARMUP_ITERS:-5}
export PRIMUS_EVAL_INTERVAL=${PRIMUS_EVAL_INTERVAL:-50}
export PRIMUS_EVAL_ITERS=${PRIMUS_EVAL_ITERS:-1}
export PRIMUS_EVAL_SAMPLES=${PRIMUS_EVAL_SAMPLES:-256}
export MLPERF_EVAL_SAMPLES=${PRIMUS_EVAL_SAMPLES}
export TARGET_ACCURACY=${TARGET_ACCURACY:-1.0}   # not reachable by a cut: the run goes to train_iters

# parallelism: one GPU, all 256 experts on it
export PRIMUS_TP=${PRIMUS_TP:-1}
export PRIMUS_PP=${PRIMUS_PP:-1}
export PRIMUS_EP=${PRIMUS_EP:-1}
export PRIMUS_SP=${PRIMUS_SP:-false}
export EXTRA_ARGS=${EXTRA_ARGS:-}

# torch profiler trace of two steps after the warm-up (configs/MI455X/muse_spark_open_textvqa_sft.yaml):
# ${LOGDIR}/workspace/amd/root/muse_spark_open_textvqa_sft/tensorboard on the host
export PRIMUS_PROFILE=${PRIMUS_PROFILE:-true}
export PRIMUS_PROFILE_STEP_START=${PRIMUS_PROFILE_STEP_START:-20}
export PRIMUS_PROFILE_STEP_END=${PRIMUS_PROFILE_STEP_END:-22}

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
