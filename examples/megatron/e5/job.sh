#!/bin/bash
# Host side: run one E5 arm inside the MI455X container (GPUs 0-3 of the container).
# usage: job.sh <env assignments...> -- <run_e5.sh args>
#   e.g. job.sh -- mi_mxfp8_s3 6144          job.sh E5_STOP_AT=512 -- mi_bf16 6144
# Settings (host env):
#   CONTAINER     running container with the work dir mounted at /w and the Triton 3.9 package at /ro/triton_main
#                 (default e5_mi455)
#   E5_RUN_SCRIPT run_e5.sh path inside the container (default /w/Primus/examples/megatron/e5/run_e5.sh)
#   E5_LOCK_CMD   optional command prefix, e.g. a GPU-reservation wrapper on a shared node ("" = none)
set -euo pipefail
CONTAINER=${CONTAINER:-e5_mi455}
RUN_SCRIPT=${E5_RUN_SCRIPT:-/w/Primus/examples/megatron/e5/run_e5.sh}
envs=()
while [ "$1" != "--" ]; do envs+=(-e "$1"); shift; done; shift
exec ${E5_LOCK_CMD:-} docker exec -e HIP_VISIBLE_DEVICES "${envs[@]}" "$CONTAINER" bash "$RUN_SCRIPT" "$@"
