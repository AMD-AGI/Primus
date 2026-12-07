#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# System hook: build an xAttention checkout for use_xattention before the main command.
#
# Trigger:
#   export BUILD_XATTENTION=1
#   export XATTENTION_ROOT=/path/to/xAttention    # an existing checkout; this hook does not clone it
#
# What it does:
#   - builds the checkout's Python API for this node's GPU (gfx950 -> cdna4, gfx1250 -> cdna5;
#     XATTENTION_GPU_ARCH overrides), unless it is already built for that architecture;
#   - links /opt/rocm to $ROCM_PATH when /opt/rocm is missing: xAttention's core runs
#     /opt/rocm/llvm/bin/clang++ and ld.lld to build a kernel on its first use.
#
# The build is serialized with a lock in the checkout, so nodes sharing one checkout do not
# build it at the same time.
###############################################################################

set -euo pipefail

if [[ "${BUILD_XATTENTION:-0}" != "1" ]]; then
    exit 0
fi

XATTENTION_ROOT="${XATTENTION_ROOT:-}"
if [[ -z "${XATTENTION_ROOT}" || ! -f "${XATTENTION_ROOT}/CMakeLists.txt" ]]; then
    LOG_ERROR "[hook system] BUILD_XATTENTION=1 needs XATTENTION_ROOT to name an xAttention checkout (got '${XATTENTION_ROOT}')"
    exit 1
fi

arch="${XATTENTION_GPU_ARCH:-}"
if [[ -z "${arch}" ]]; then
    gfx="$(python3 -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])" 2>/dev/null || true)"
    case "${gfx}" in
        gfx950) arch=cdna4 ;;
        gfx1250) arch=cdna5 ;;
        *)
            LOG_ERROR "[hook system] xAttention has no kernels for this GPU ('${gfx}'); set XATTENTION_GPU_ARCH to override"
            exit 1
            ;;
    esac
fi

if [[ ! -e /opt/rocm/llvm/bin/clang++ ]]; then
    if [[ ! -e /opt/rocm && -x "${ROCM_PATH:-}/llvm/bin/clang++" ]] && ln -s "${ROCM_PATH}" /opt/rocm 2>/dev/null; then
        LOG_INFO_RANK0 "[hook system] linked /opt/rocm -> ${ROCM_PATH} for xAttention's kernel build"
    else
        LOG_WARN "[hook system] /opt/rocm/llvm/bin/clang++ is missing: xAttention cannot build its kernels at run time"
    fi
fi

build_dir="${XATTENTION_ROOT}/build"
(
    flock 9
    if compgen -G "${build_dir}/lib/xattention_C.*.so" >/dev/null &&
        grep -q "^GPU_ARCH:STRING=${arch}\$" "${build_dir}/CMakeCache.txt" 2>/dev/null; then
        LOG_INFO_RANK0 "[hook system] xAttention is already built for ${arch}: ${build_dir}"
        exit 0
    fi
    LOG_INFO_RANK0 "[hook system] BUILD_XATTENTION=1 → building ${XATTENTION_ROOT} for ${arch}"
    log="${build_dir}.log"
    if ! {
        cmake -S "${XATTENTION_ROOT}" -B "${build_dir}" -DGPU_ARCH="${arch}" -DBUILD_PYTHON_API=ON &&
            cmake --build "${build_dir}" --target xattention_C -j "$(nproc)"
    } >"${log}" 2>&1; then
        LOG_ERROR "[hook system] the xAttention build failed, see ${log}"
        exit 1
    fi
    LOG_INFO_RANK0 "[hook system] built xAttention for ${arch}"
) 9>"${XATTENTION_ROOT}/.primus_build.lock"
