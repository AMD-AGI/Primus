#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# System hook: get and build xAttention for use_xattention before the main command.
#
# Trigger:
#   export BUILD_XATTENTION=1
# with either or both of
#   export XATTENTION_ROOT=/path/to/xAttention    # the checkout (default /tmp/primus_xattention)
#   export XATTENTION_REPO=<git remote>           # cloned into XATTENTION_ROOT if no checkout is there
# and optionally
#   export XATTENTION_REF=<commit, tag or branch> # the revision to build
#
# What it does:
#   - clones XATTENTION_REPO into XATTENTION_ROOT when that holds no checkout. Git uses the
#     credentials of the environment (a credential helper, an SSH agent, or a token in the URL;
#     the URL is logged without its credentials);
#   - with XATTENTION_REF, moves a checkout that this hook cloned to that revision, fetching
#     first unless the ref is a commit it already has. A checkout it did not clone is never
#     moved: the hook fails if that one is at another revision;
#   - builds the checkout's Python API for this node's GPU (gfx950 -> cdna4, gfx1250 -> cdna5;
#     XATTENTION_GPU_ARCH overrides), unless that revision is already built for that architecture;
#   - links /opt/rocm to $ROCM_PATH when /opt/rocm is missing: xAttention's core runs
#     /opt/rocm/llvm/bin/clang++ and ld.lld to build a kernel on its first use;
#   - exports XATTENTION_ROOT to the main command.
#
# Clone, checkout and build are serialized with a lock beside the checkout, so nodes sharing
# one checkout do not work on it at the same time.
###############################################################################

set -euo pipefail

if [[ "${BUILD_XATTENTION:-0}" != "1" ]]; then
    exit 0
fi

repo="${XATTENTION_REPO:-}"
ref="${XATTENTION_REF:-}"
root="${XATTENTION_ROOT:-}"
if [[ -z "${root}" ]]; then
    if [[ -z "${repo}" ]]; then
        LOG_ERROR "[hook system] BUILD_XATTENTION=1 needs XATTENTION_ROOT (an xAttention checkout) or XATTENTION_REPO (a Git remote to clone)"
        exit 1
    fi
    root=/tmp/primus_xattention
fi
root="$(realpath -m "${root}")"
repo_shown="$(sed -E 's#(://)[^/@]+@#\1#' <<<"${repo}")"
cloned_marker="${root}/.primus_cloned" # this hook cloned the checkout, so it may move it to another revision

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

# The commit XATTENTION_REF names in the checkout, or nothing. A branch is taken from the remote.
resolve_ref() {
    git -C "${root}" rev-parse --verify --quiet "origin/${ref}^{commit}" ||
        git -C "${root}" rev-parse --verify --quiet "${ref}^{commit}" || true
}

build_dir="${root}/build"
mkdir -p "$(dirname "${root}")"
(
    flock 9

    if [[ ! -f "${root}/CMakeLists.txt" ]]; then
        if [[ -z "${repo}" ]]; then
            LOG_ERROR "[hook system] no xAttention checkout at XATTENTION_ROOT=${root}, and XATTENTION_REPO is not set to clone one"
            exit 1
        fi
        if [[ -e "${root}" && -n "$(ls -A "${root}" 2>/dev/null)" ]]; then
            LOG_ERROR "[hook system] XATTENTION_ROOT=${root} is neither empty nor an xAttention checkout; not cloning into it"
            exit 1
        fi
        LOG_INFO_RANK0 "[hook system] cloning xAttention from ${repo_shown} into ${root}"
        log="${root}.clone.log"
        if ! git clone --recursive "${repo}" "${root}" >"${log}" 2>&1; then
            LOG_ERROR "[hook system] cloning xAttention failed, see ${log}"
            exit 1
        fi
        touch "${cloned_marker}"
    fi

    if [[ -n "${ref}" ]]; then
        have="$(git -C "${root}" rev-parse HEAD 2>/dev/null || true)"
        want="$(resolve_ref)"
        if [[ -f "${cloned_marker}" ]]; then
            if [[ -z "${want}" || ! "${ref}" =~ ^[0-9a-f]{7,40}$ ]]; then
                if ! git -C "${root}" fetch --quiet --tags origin >"${root}.clone.log" 2>&1; then
                    LOG_ERROR "[hook system] fetching xAttention for XATTENTION_REF=${ref} failed, see ${root}.clone.log"
                    exit 1
                fi
                want="$(resolve_ref)"
            fi
            if [[ -z "${want}" ]]; then
                LOG_ERROR "[hook system] XATTENTION_REF=${ref} names no commit of ${repo_shown:-the remote of the checkout}"
                exit 1
            fi
            if [[ "${want}" != "${have}" ]]; then
                LOG_INFO_RANK0 "[hook system] moving ${root} to XATTENTION_REF=${ref} (${want:0:12})"
                if ! git -C "${root}" checkout --quiet --detach "${want}" >"${root}.clone.log" 2>&1 ||
                    ! git -C "${root}" submodule update --quiet --init --recursive >>"${root}.clone.log" 2>&1; then
                    LOG_ERROR "[hook system] checking out XATTENTION_REF=${ref} failed, see ${root}.clone.log"
                    exit 1
                fi
            fi
        elif [[ -z "${want}" || "${want}" != "${have}" ]]; then
            at="${have:0:12}"
            LOG_ERROR "[hook system] XATTENTION_REF=${ref} but the checkout at ${root} is at ${at:-an unversioned tree}; this hook only moves a checkout it cloned. Check out the revision there, or unset XATTENTION_REF"
            exit 1
        fi
    fi

    # one line: the architecture and revision of the finished build
    built="${arch} $(git -C "${root}" rev-parse HEAD 2>/dev/null || echo unversioned)"
    stamp="${build_dir}/.primus_built"
    if compgen -G "${build_dir}/lib/xattention_C.*.so" >/dev/null && [[ "$(cat "${stamp}" 2>/dev/null)" == "${built}" ]]; then
        LOG_INFO_RANK0 "[hook system] xAttention is already built (${built:0:18}): ${build_dir}"
        exit 0
    fi
    LOG_INFO_RANK0 "[hook system] BUILD_XATTENTION=1 → building ${root} (${built:0:18})"
    log="${build_dir}.log"
    rm -f "${stamp}"
    if ! {
        cmake -S "${root}" -B "${build_dir}" -DGPU_ARCH="${arch}" -DBUILD_PYTHON_API=ON &&
            cmake --build "${build_dir}" --target xattention_C -j "$(nproc)"
    } >"${log}" 2>&1; then
        LOG_ERROR "[hook system] the xAttention build failed, see ${log}"
        exit 1
    fi
    echo "${built}" >"${stamp}"
    LOG_INFO_RANK0 "[hook system] built xAttention for ${arch}"
) 9>"${root}.primus.lock"

# for the main command (execute_hooks.sh exports env.NAME=value lines)
echo "env.XATTENTION_ROOT=${root}"
