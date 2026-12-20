#!/bin/bash
# Full SFT with the low peak LR used for the TextVQA convergence study.
export DGXSYSTEM=MI355X_16x8x1_sft_curve
export NNODES=16
export PRIMUS_TP=8 PRIMUS_PP=2 PRIMUS_EP=64 PRIMUS_SP=true
export PRIMUS_LR=${PRIMUS_LR:-1.25e-7}
export PRIMUS_MIN_LR=${PRIMUS_MIN_LR:-1.25e-8}
source "$(dirname "${BASH_SOURCE[0]}")/configs/MI355X/textvqa_curve.sh"
