#!/bin/bash
# host side: job_flux.sh <arm> <max_steps> [tag]  (env FS_* passed through)
# one gpulock'd 4-GPU job in the dedicated container $FLUX_CTR (default s4_flux, see create_container.sh); queue it
# behind the E5 queue, never alongside it.
CTR=${FLUX_CTR:-s4_flux}
envs=(); for v in $(compgen -e | grep -E '^(FS_|NUMBUG_LOG_ITERS|NUMBUG_HASH_STEPS|MASTER_PORT)'); do envs+=(-e "$v"); done
exec "${GPULOCK:-gpulock}" run -g 0-3 -n "FLUX $1" --own-container "$CTR" -- \
  docker exec -e HIP_VISIBLE_DEVICES "${envs[@]}" "$CTR" bash /f/Primus/examples/diffusion/mxfp8_study/run_flux_study.sh "$@"
