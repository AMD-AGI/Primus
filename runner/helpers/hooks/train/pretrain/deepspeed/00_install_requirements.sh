#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# DeepSpeed backend setup hook.
#
# Installs DeepSpeed from the pinned third_party/DeepSpeed submodule (or
# --backend_path / BACKEND_PATH) in editable mode with DS_BUILD_OPS=0: no ops
# are pre-compiled; DeepSpeed JIT-builds the ones a run needs (e.g. FusedAdam)
# with the image's hipcc/ninja on first use. Running setup.py is what generates
# deepspeed/git_version_info_installed.py, without which a source checkout
# reports version 0.0.0.
#
# stdout of this hook is parsed for env.*/extra.* control lines, so all tool
# output goes to stderr.
set -euo pipefail

# This file: <primus>/runner/helpers/hooks/train/pretrain/deepspeed/ -> 6 levels up.
PRIMUS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)"
BACKEND_PATH_ARG=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend_path) BACKEND_PATH_ARG="$2"; shift 2 ;;
        --primus_path) PRIMUS_ROOT="$2"; shift 2 ;;
        *) shift ;;
    esac
done
DS_SRC="${BACKEND_PATH_ARG:-${BACKEND_PATH:-${PRIMUS_ROOT}/third_party/DeepSpeed}}"

if [[ ! -f "${DS_SRC}/setup.py" ]]; then
    echo "[deepspeed hook] DeepSpeed source not found at ${DS_SRC}" >&2
    echo "[deepspeed hook] Run: git submodule update --init third_party/DeepSpeed" >&2
    exit 1
fi

DATA_PATH="${DATA_PATH:-${PRIMUS_ROOT}/data}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-${DATA_PATH}/pip_cache}"
mkdir -p "${PIP_CACHE_DIR}"

DS_VERSION="$(cat "${DS_SRC}/version.txt")"
INSTALLED="$(python3 -c 'import importlib.metadata as m; print(m.version("deepspeed"))' 2>/dev/null || true)"
INSTALLED_FROM="$(python3 -c 'import deepspeed, os; print(os.path.dirname(os.path.dirname(deepspeed.__file__)))' 2>/dev/null || true)"

if [[ "${INSTALLED}" == "${DS_VERSION}"* && "$(realpath -m "${INSTALLED_FROM}")" == "$(realpath -m "${DS_SRC}")" ]]; then
    echo "[deepspeed hook] DeepSpeed ${INSTALLED} already installed from ${DS_SRC}" >&2
else
    echo "[deepspeed hook] Installing DeepSpeed ${DS_VERSION} from ${DS_SRC} (DS_BUILD_OPS=0, ops JIT-built at runtime)" >&2
    pip install --cache-dir="${PIP_CACHE_DIR}" -r "${DS_SRC}/requirements/requirements.txt" 1>&2
    # --no-build-isolation: setup.py imports torch to detect the ROCm/HIP toolchain.
    DS_BUILD_OPS=0 pip install --cache-dir="${PIP_CACHE_DIR}" --no-deps --no-build-isolation -e "${DS_SRC}" 1>&2
fi

python3 -c 'import deepspeed; print(f"[deepspeed hook] deepspeed {deepspeed.__version__} from {deepspeed.__file__}")' 1>&2
