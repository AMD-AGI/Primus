#!/bin/bash
# host side, once: dedicated container for the FLUX study, same image as the E5 container. No --privileged (it exposes
# every GPU on the node). Pass only the 4 render nodes of GPUs 0-3 (look them up; do not guess).
# Mounts: ~/flux_mxfp8 -> /f (data subset, Primus worktree, runs); the E5 Primus-Turbo build -> /t (read-only, unchanged);
# the Triton 3.9 build -> /ro/triton_main (read-only).
set -euo pipefail
: "${RENDER_NODES:?e.g. RENDER_NODES='renderD128 renderD136 renderD144 renderD152' for GPUs 0-3}"
dev=(); for r in $RENDER_NODES; do dev+=(--device /dev/dri/$r); done
docker run -d --name yyq_flux --ipc=host --shm-size 64g --group-add video \
  --security-opt seccomp=unconfined --device /dev/kfd "${dev[@]}" \
  -v $HOME/flux_mxfp8:/f -v $HOME/numbug_e5/Primus-Turbo:/t:ro -v $HOME/numbug_oss/ro/triton_main:/ro/triton_main:ro \
  amdprimus/amdprimus:tas-20261109 sleep infinity
# dependency probe (CPU only). The diffusion launch hook would pip-install requirements-diffusion.txt (incl.
# transformers==5.10.1) into the container: run_flux_study.sh sets PRIMUS_SKIP_PIP=1; install missing deps deliberately.
docker exec yyq_flux python3 -c "
import importlib
for m in ('datasets','pyarrow','einops','loguru','safetensors','numpy','mlperf_logging','mlperf_common','torchao','transformers'):
    try:
        mod = importlib.import_module(m); print('OK  ', m, getattr(mod, '__version__', ''))
    except Exception as e:
        print('MISS', m, type(e).__name__, e)
"
