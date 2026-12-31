#!/bin/bash
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
set -euo pipefail

if [[ "${PRIMUS_SKIP_PIP:-0}" == "1" ]]; then
  echo "[INFO] PRIMUS_SKIP_PIP=1: using image-installed Megatron-Bridge dependencies"
  exit 0
fi

# Install Megatron-Bridge dependencies
echo "[+] Installing Megatron-Bridge dependencies..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Pip cache must live on a path that exists inside THIS environment (e.g. Docker). Schedulers often set
# DATA_PATH to a *host* path (e.g. /home/.../data/mlperf_llama2) for dataset mounts; that path is not
# writable or may not exist in the container, so do not derive PIP_CACHE_DIR from DATA_PATH by default.
# Keep the cache outside the repo so it is never accidentally committed.
PIP_CACHE_DIR="${PIP_CACHE_DIR:-/tmp/primus-cache/pip}"

echo "[INFO] Using pip cache: ${PIP_CACHE_DIR}"
mkdir -p "${PIP_CACHE_DIR}"

pip install --cache-dir="${PIP_CACHE_DIR}" "onnx==1.20.0rc1"
# The image stub satisfies `import modelopt` but has no modelopt.torch. Install
# the real package over it. Training calls modelopt.torch.distill at startup.
pip install --cache-dir="${PIP_CACHE_DIR}" -U nvidia-modelopt
pip install --cache-dir="${PIP_CACHE_DIR}" -U nvidia_resiliency_ext

# No -U: keep the image's datasets, which matches its transformers and huggingface-hub.
pip install --cache-dir="${PIP_CACHE_DIR}" "datasets>=2.14.0,<5.3.0"

pip install --cache-dir="${PIP_CACHE_DIR}" -r "${SCRIPT_DIR}/requirements-megatron-bridge.txt"

# mlperf-logging: use the Primus image / pip install -r requirements.txt (6.1.0-rc2); do not pip here.

# datasets 5.0.1 requires fsspec<=2026.6.0; megatron-bridge deps may upgrade it. Do not cap
# lower: 2026.6.0 fixes CVE-2026-104851 and the image's s3fs needs it.
pip install --cache-dir="${PIP_CACHE_DIR}" 'fsspec>=2023.1.0,<=2026.6.0'

echo "[OK] Megatron-Bridge dependencies installed"
