#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# One WorldMirror benchmark run: one seed, both stages, then the score. Run it from the Primus root inside the
# Primus container, on one node with 8 GPUs.
#
#   HYPERSIM_TRAIN_DIR=/data/hypersim_split/train \
#   HYPERSIM_VAL_DIR=/data/hypersim_split/val \
#   PRETRAINED_PATH=/data/vggt_as_worldmirror.safetensors \
#   OUT=./output/worldmirror-benchmark/seed1 \
#   bash examples/vision/benchmark/run_worldmirror_benchmark.sh
#
# Steps
#   1. Stage 1: STAGE1_STEPS (1500), train loss every step, held-out eval every EVAL_STEPS (10),
#      one checkpoint at the last step.
#   2. Stage 2 starts from that Stage 1 checkpoint of the same seed: STAGE2_STEPS (400), only the Gaussian head trains.
#   3. Score: examples/vision/benchmark/score_worldmirror.py writes $OUT/score.json.
#   4. After a successful score, delete every checkpoint and exported weight (set KEEP_CHECKPOINTS=1 to keep them).
# Kept in $OUT: stage1/metrics.jsonl, stage2/metrics.jsonl, logs/, score.json. A failed run, or a run whose
# scoring fails, keeps all its files.
#
# SEED: unset (the default) draws a random seed for the run and logs it, as MLPerf requires. Set it only to
# repeat a run.
# STAGE1_TARGET / STAGE2_TARGET: quality targets for eval_geometry_score (lower is better) and eval_nvs_psnr
# (higher is better). With a target, a stage stops at the first eval that meets it (MAX steps become a cap) and
# logs run_stop success; without one it runs its full step count. MLPERF_LOGGING=1 writes
# <stage>/mlperf_result.log (needs the mlperf-logging package).
# GLOBAL_BATCH_SIZE: samples per optimizer step over all GPUs (default: 3 per GPU, 24 on 8 GPUs). It must divide the
# 384 samples per epoch (16, 24, 32, 48, 64, 96, 128, 192 or 384) and be at most 3 per GPU per accumulation step:
# 16 or 24 on 8 GPUs, up to 48 on 16, 96 on 32, 192 on 64.
# DROP_CACHES: 1 drops the host page cache before each stage, as MLPerf requires for a timed run (default: on when
# MLPERF_LOGGING is on). It needs root and a writable /proc/sys, and it affects every process on the host. The
# MLPerf log records cache_clear=true only when the drop succeeded.
# Other settings: MASTER_PORT (29531 for Stage 1, +1 for Stage 2), ATTENTION_BACKEND, VISION_BUILD_GSPLAT=1 on the
# first run so the install hook builds gsplat for Stage 2.

set -uo pipefail

SEED=${SEED:-$(python3 -c 'import secrets; print(secrets.randbelow(2**31 - 1))')}
HYPERSIM_TRAIN_DIR=${HYPERSIM_TRAIN_DIR:?set HYPERSIM_TRAIN_DIR (the train half of the volume split)}
HYPERSIM_VAL_DIR=${HYPERSIM_VAL_DIR:?set HYPERSIM_VAL_DIR (the held-out half of the volume split)}
PRETRAINED_PATH=${PRETRAINED_PATH:?set PRETRAINED_PATH (VGGT-1B renamed by convert_vggt_to_worldmirror.py)}
OUT=${OUT:-./output/worldmirror-benchmark/seed${SEED}}
STAGE1_TARGET=${STAGE1_TARGET:-}
STAGE2_TARGET=${STAGE2_TARGET:-}
STAGE1_STEPS=${STAGE1_STEPS:-1500}
STAGE2_STEPS=${STAGE2_STEPS:-400}
EVAL_STEPS=${EVAL_STEPS:-10}
KEEP_CHECKPOINTS=${KEEP_CHECKPOINTS:-0}
BASE_PORT=${MASTER_PORT:-29531}
CONFIG_DIR=examples/vision/configs/MI355X
case "${DROP_CACHES:-${MLPERF_LOGGING:-0}}" in
1 | true | True | TRUE | yes | on) DROP_CACHES=1 ;;
*) DROP_CACHES=0 ;;
esac

export SEED EVAL_STEPS HYPERSIM_TRAIN_DIR HYPERSIM_VAL_DIR
export GPUS_PER_NODE=${GPUS_PER_NODE:-8} NNODES=${NNODES:-1} NODE_RANK=${NODE_RANK:-0} MASTER_ADDR=${MASTER_ADDR:-localhost}

LOGS=$OUT/logs
mkdir -p "$LOGS"
say() { echo "[$(date +%F_%T)] $*" | tee -a "$LOGS/phase.log"; }

# run_stage <1|2> <steps> <port> <pretrained key> <pretrained file> <target metric> <target value>
run_stage() {
    local stage=$1 steps=$2 port=$3 key=$4 file=$5 metric=$6 target=$7
    mkdir -p "$OUT/stage$stage"
    local cleared=0
    if [ "$DROP_CACHES" = 1 ]; then
        if sync && { echo 3 >/proc/sys/vm/drop_caches; } 2>/dev/null; then
            cleared=1
        else
            say "stage$stage: could not drop the page cache (needs root and a writable /proc/sys); cache_clear=false"
        fi
    fi
    say "stage$stage start: seed=$SEED steps=$steps eval_steps=$EVAL_STEPS $key=$file target=${target:-none} cache_cleared=$cleared"
    env MASTER_PORT="$port" MAX_STEPS="$steps" SAVE_STEPS="$steps" LR_SCHEDULE_STEPS="$steps" "$key=$file" \
        TARGET_METRIC="${target:+$metric}" TARGET_VALUE="$target" MLPERF_CACHE_CLEARED="$cleared" \
        OUTPUT_DIR="$OUT/stage$stage" PRIMUS_WORKSPACE="$OUT/ws$stage" \
        ./primus-cli direct -- train posttrain --config "$CONFIG_DIR/worldmirror-stage$stage-posttrain.yaml" \
        >"$LOGS/stage$stage.log" 2>&1
    local rc=$?
    say "stage$stage done rc=$rc"
    return $rc
}

delete_checkpoints() { # delete_checkpoints <dir>: only the known checkpoint file names
    find "$1" -maxdepth 1 -type f \( -name 'step_*.pt' -o -name 'last.pt' -o -name 'model.safetensors' \) -print -delete |
        sed 's/^/  removed /' | tee -a "$LOGS/phase.log"
}

say "bench start: seed=$SEED stage1=$STAGE1_STEPS stage2=$STAGE2_STEPS global_batch=${GLOBAL_BATCH_SIZE:-default} host=$(hostname)"

run_stage 1 "$STAGE1_STEPS" "$BASE_PORT" PRETRAINED_PATH "$PRETRAINED_PATH" eval_geometry_score "$STAGE1_TARGET" || exit 1
STAGE1_WEIGHTS=$OUT/stage1/model.safetensors
[ -s "$STAGE1_WEIGHTS" ] || {
    say "no Stage 1 weights at $STAGE1_WEIGHTS"
    exit 1
}

run_stage 2 "$STAGE2_STEPS" "$((BASE_PORT + 1))" PRETRAINED_CKPT "$STAGE1_WEIGHTS" eval_nvs_psnr "$STAGE2_TARGET" || exit 1

say "done."
if python3 examples/vision/benchmark/score_worldmirror.py "$OUT" --seed "$SEED" \
    --stage1-steps "$STAGE1_STEPS" --stage2-steps "$STAGE2_STEPS" >"$LOGS/score.log" 2>&1; then
    say "scored: $OUT/score.json"
else
    say "scoring failed, see $LOGS/score.log. Checkpoints are kept."
    exit 1
fi

if [ "$KEEP_CHECKPOINTS" != 1 ]; then
    say "deleting checkpoints and exported weights"
    delete_checkpoints "$OUT/stage1"
    delete_checkpoints "$OUT/stage2"
fi
