#!/bin/bash
# Launch one E5 GB300 arm (HPE MLPerf v6.0 GPT-OSS-20B recipe + the E5 overrides). Detached container e5_<run>.
# usage: WORK=... GPU_UUIDS=... run_arm.sh <gb_mxfp8|gb_bf16> [pilot]
#   pilot: stop cleanly after the eval at step 512 (same data and LR schedule as the full run, so steps 1-512 match it)
# Overrides vs the HPE config (both arms): MAX_STEPS=6144, TARGET_LOG_PPL=0 (no stop at target), CUDA_GRAPH_IMPLEMENTATION=none.
#   gb_mxfp8: MOE_EXPERT_RANK_CAPACITY_FACTOR=1.1 (static buffer only, eager mode; dropless math)
#   gb_bf16 : FP8=False MOE_EXPERT_RANK_CAPACITY_FACTOR=null
# The resolved environment of our runs is in env/<arm>.env.list (compare with runs/<run>/env.list).
set -euo pipefail
arm=$1; mode=${2:-full}
H=$(cd "$(dirname "$0")" && pwd)
COMMON="MAX_STEPS=6144 TARGET_LOG_PPL=0 CUDA_GRAPH_IMPLEMENTATION=none"
case $arm in
  gb_mxfp8) A="$COMMON MOE_EXPERT_RANK_CAPACITY_FACTOR=1.1" ;;
  gb_bf16)  A="$COMMON FP8=False MOE_EXPERT_RANK_CAPACITY_FACTOR=null" ;;
  *) echo "bad arm $arm"; exit 2 ;;
esac
name=${arm}_s121
[ "$mode" = pilot ] && { name=pilot512_$name; A="$A INSTR_STOP_AFTER=512"; }
bash "$H/src/launch.sh" "$name" instr $A
