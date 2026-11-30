#!/bin/bash
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PRIMUS_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"
PRIMUS_ROOT="${PRIMUS_PATH:-${DEFAULT_PRIMUS_ROOT}}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data_path)
      DATA_PATH="$2"
      shift 2
      ;;
    --primus_path)
      PRIMUS_ROOT="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

if [[ "${PRIMUS_SKIP_PIP:-0}" == "1" ]]; then
  echo "[INFO] PRIMUS_SKIP_PIP=1: skipping Megatron-Bridge dependency installation"
  exit 0
fi

DATA_PATH="${DATA_PATH:-${PRIMUS_ROOT}/data}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-${DATA_PATH}/pip_cache}"

echo "[INFO] Using pip cache: ${PIP_CACHE_DIR}"
mkdir -p "${PIP_CACHE_DIR}"

pip install --cache-dir="${PIP_CACHE_DIR}" "onnx==1.20.0rc1"
pip install --cache-dir="${PIP_CACHE_DIR}" -U nvidia-modelopt
# nvidia-resiliency-ext 0.7.1 removed the `inprocess` subpackage that Megatron-Bridge imports
# unconditionally (`from nvidia_resiliency_ext.inprocess import CallWrapper`), so an unpinned
# -U install fails every Megatron-Bridge run with ModuleNotFoundError. Cap at 0.7.0 (the last
# release that ships it) until Megatron-Bridge supports 0.7.x.
pip install --cache-dir="${PIP_CACHE_DIR}" -U "nvidia_resiliency_ext<0.7.1"

pip install --cache-dir="${PIP_CACHE_DIR}" -U "datasets>=2.14.0,<5.1.0"

REQ_FILE="${SCRIPT_DIR}/requirements-megatron_bridge.txt"
if [[ -f "${REQ_FILE}" ]] && grep -qE '^[[:space:]]*[^#[:space:]]' "${REQ_FILE}"; then
  echo "[+] Installing Megatron-Bridge dependencies..."
  pip install --cache-dir="${PIP_CACHE_DIR}" -r "${REQ_FILE}"
  echo "[OK] Megatron-Bridge dependencies installed"
fi
