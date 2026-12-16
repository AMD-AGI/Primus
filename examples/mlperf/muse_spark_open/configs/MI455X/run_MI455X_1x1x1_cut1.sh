#!/bin/bash
# MLPerf Muse Spark Open TextVQA SFT on one MI455X (gfx1250): run_with_docker.sh with
# config_MI455X_1x1x1_cut1.sh (a 1-layer cut, EP 1, gradient accumulation of the MAIDAS projection's
# Config 1) in an image with gfx1250 builds of torch and Primus-Turbo.
#
# Prerequisites: DATADIR holding the 1-layer cut and TextVQA (README.md, "MI455X"), e.g.
#   HF_TOKEN=... python examples/mlperf/muse_spark_open/scripts/make_hf_cut.py \
#       --out ${DATADIR}/Muse-Spark-Open-816B-A42B-cut1 --layers 1
#   python examples/mlperf/muse_spark_open/scripts/prepare_textvqa.py --out ${DATADIR}/textvqa
#
#   export DATADIR=/data/mlperf_muse_spark_open LOGDIR=/data/mlperf_muse_spark_open/results
#   bash examples/mlperf/muse_spark_open/configs/MI455X/run_MI455X_1x1x1_cut1.sh
# On a shared node, wrap it in the node's GPU lock and pick the GPU with HIP_VISIBLE_DEVICES.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DGXSYSTEM=${DGXSYSTEM:-MI455X_1x1x1_cut1}
export PRIMUS_GPU_MODEL=${PRIMUS_GPU_MODEL:-MI455X}
# an image with gfx1250 torch and Primus-Turbo (its gfx1250 FlyDSL attention takes head dim 64 and the
# sliding window)
export CONT=${CONT:-unifiedtrainingdockers.azurecr.io/utd/nightly:primus_rocm10.4_20261214}
# Primus-Turbo's gfx1250 attention accepts flydsl 0.3.4.x only (its version gate); the images ship 0.5.x,
# with which it declines and the dispatcher falls back to AITER, which does not run on gfx1250
export CONT_SETUP=${CONT_SETUP:-"pip install -q --no-deps 'flydsl==0.3.4.1'"}

exec bash "${HERE}/../../run_with_docker.sh" "$@"
