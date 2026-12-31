#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# System hook: get and build xAttention for turbo_attention_backend: xattention before the main command.
#
# Trigger:
#   export BUILD_XATTENTION=1
# with either
#   export XATTENTION_ROOT=/path/to/xAttention    # a checkout that is already there
# or, to have this hook clone it,
#   export XATTENTION_REPO=<git remote>
#   export XATTENTION_REF=<commit, tag or branch> # required with XATTENTION_REPO; a commit is reproducible
#   export XATTENTION_ROOT=/path/for/the/clone    # optional, default /tmp/primus_xattention
#
# What it does:
#   - clones XATTENTION_REPO into XATTENTION_ROOT when that holds no checkout, and moves a checkout
#     it cloned to XATTENTION_REF (fetching unless the ref is a full commit hash it already has).
#     A checkout it did not clone is never moved: the hook fails if that one is at another revision;
#   - builds the checkout's Python API for this node's GPU (gfx950 -> cdna4, gfx1250 -> cdna5;
#     XATTENTION_GPU_ARCH overrides). A checkout it cloned is rebuilt only when the revision, the
#     files in the tree, the architecture or the Python/torch it was built against change; a
#     checkout it did not clone goes through an incremental build on every launch. Local edits,
#     committed or not, are picked up either way: the kernels xAttention compiled at run time
#     (cached by name in build/kernels) are dropped whenever one of those changes;
#   - links /opt/rocm to $ROCM_PATH when /opt/rocm is missing: xAttention's core runs
#     /opt/rocm/llvm/bin/clang++ and ld.lld to build a kernel on its first use;
#   - exports XATTENTION_ROOT to the main command.
#
# Credentials: Git runs without prompts, with whatever the environment the hook runs in (inside
# the container, for a container launch) gives it: a credential helper, an SSH key, or a token in
# the URL. This hook does not print XATTENTION_REPO and does not keep an http(s) URL's credentials
# in the clone. The launchers do print it: `primus-cli container` logs every forwarded variable
# with its value and passes it on a command line, so with a token in the URL prefer a checkout
# that is cloned beforehand and mounted (XATTENTION_ROOT).
#
# Everything is serialized with a lock on the checkout directory, so launches sharing one checkout
# do not work on it at the same time. One checkout serves one architecture at a time, and the lock
# ends with the hook: a rebuild replaces the library and the run-time kernels of a job that is
# still running on the checkout, so do not change a checkout that a job is using.
###############################################################################

set -euo pipefail

if [[ "${BUILD_XATTENTION:-0}" != "1" ]]; then
    exit 0
fi

fail() {
    LOG_ERROR "[hook system] $*"
    exit 1
}

# The last lines of a log, for the launch's own log (the file may be gone with the container),
# with the remote's URL replaced where git's messages spell it out.
show_log() {
    local line
    [[ -s "$1" ]] || return 0
    while IFS= read -r line; do
        [[ -n "${repo}" ]] && line="${line//"${repo}"/XATTENTION_REPO}"
        [[ -n "${repo_stored}" ]] && line="${line//"${repo_stored}"/XATTENTION_REPO}"
        echo "    ${line}" >&2
    done < <(tail -n 30 "$1")
}

repo="${XATTENTION_REPO:-}"
ref="${XATTENTION_REF:-}"
root="${XATTENTION_ROOT:-}"
if [[ -n "${repo}" && -z "${ref}" ]]; then
    fail "XATTENTION_REPO needs XATTENTION_REF: the revision to build (a commit hash is reproducible; a branch gives each node what it had when it fetched)"
fi
if [[ -z "${root}" ]]; then
    [[ -n "${repo}" ]] || fail "BUILD_XATTENTION=1 needs XATTENTION_ROOT (an xAttention checkout) or XATTENTION_REPO and XATTENTION_REF (a Git remote to clone and its revision)"
    root=/tmp/primus_xattention
fi
root="$(realpath -m "${root}")"
if [[ ! -d "${root}" ]]; then
    [[ -n "${repo}" ]] || fail "no xAttention checkout at XATTENTION_ROOT=${root}, and XATTENTION_REPO is not set to clone one"
    mkdir -p "${root}" || fail "cannot create XATTENTION_ROOT=${root}"
fi

# Git: no questions on a terminal, no waiting forever, and no refusal of a checkout owned by another
# user (root in a container over a mounted checkout).
export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes}"
git_timeout=1800
g() { git -c safe.directory="${root}" -C "${root}" "$@"; }

# What the clone keeps as its remote: an http(s) URL without its credentials.
repo_stored="${repo}"
if [[ "${repo}" =~ ^(https?://)[^/]*@(.*)$ ]]; then
    repo_stored="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
fi

# The Python and torch the extension is built against, and the GPU.
probe="$(
    python3 - 2>&1 <<'PY' || true
import sysconfig

import torch

try:
    gfx = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
except Exception as e:
    gfx = f"none ({type(e).__name__}: {e})"
print("PRIMUS_PROBE", sysconfig.get_config_var("SOABI"), torch.__version__, gfx, sep="\t")
PY
)"
IFS=$'\t' read -r _ soabi torch_version gfx < <(grep '^PRIMUS_PROBE' <<<"${probe}" | tail -n 1) || true
if [[ -z "${torch_version:-}" ]]; then
    fail "python3 cannot import torch, which xAttention's Python API is built against: $(tail -n 1 <<<"${probe}")"
fi

arch="${XATTENTION_GPU_ARCH:-}"
if [[ -z "${arch}" ]]; then
    case "${gfx}" in
        gfx950) arch=cdna4 ;;
        gfx1250) arch=cdna5 ;;
        none*) fail "could not detect this node's GPU: ${gfx}; set XATTENTION_GPU_ARCH (cdna4 or cdna5)" ;;
        *) fail "xAttention has no kernels for this GPU ('${gfx}'); set XATTENTION_GPU_ARCH to override" ;;
    esac
fi

if [[ ! -e /opt/rocm/llvm/bin/clang++ && ! -e /opt/rocm && -x "${ROCM_PATH:-}/llvm/bin/clang++" ]] &&
    ln -s "${ROCM_PATH}" /opt/rocm 2>/dev/null; then
    LOG_INFO_RANK0 "[hook system] linked /opt/rocm -> ${ROCM_PATH} for xAttention's kernel build"
fi

# The commit XATTENTION_REF names in the checkout, or nothing. A branch is taken from the remote.
resolve_ref() {
    g rev-parse --verify --quiet "origin/${ref}^{commit}" || g rev-parse --verify --quiet "${ref}^{commit}" || true
}

build_dir="${root}/build"
cloned_marker="${root}/.primus_cloned"   # this hook cloned the checkout, so it may move it to another revision
cloning_marker="${root}/.primus_cloning" # a clone by this hook is under way, or was interrupted
git_log="${root}/.primus_git.log"
# the lock is the checkout directory itself, which every launch sharing the checkout sees
# shellcheck disable=SC2094
(
    flock -w 3600 9 || fail "timed out waiting for another launch's lock on ${root}"

    if [[ -e "${cloning_marker}" ]]; then
        LOG_WARN "[hook system] removing an interrupted clone in ${root}"
        find "${root}" -mindepth 1 -delete
    fi

    if [[ ! -f "${root}/CMakeLists.txt" ]]; then
        [[ -n "${repo}" ]] || fail "no xAttention checkout at XATTENTION_ROOT=${root}, and XATTENTION_REPO is not set to clone one"
        if [[ -n "$(find "${root}" -mindepth 1 -maxdepth 1 ! -name '.primus_*' -print -quit)" ]]; then
            fail "XATTENTION_ROOT=${root} is neither empty nor an xAttention checkout; not cloning into it"
        fi
        LOG_INFO_RANK0 "[hook system] cloning XATTENTION_REPO into ${root}"
        # into a subdirectory first (git wants an empty one), under a marker: a launch that finds the
        # marker starts over
        touch "${cloning_marker}"
        clone_dir="${root}/.primus_clone_tmp"
        if ! timeout "${git_timeout}" git clone --recursive -- "${repo}" "${clone_dir}" >"${git_log}" 2>&1; then
            LOG_ERROR "[hook system] cloning XATTENTION_REPO failed (${git_log}):"
            show_log "${git_log}"
            rm -rf "${clone_dir}" "${cloning_marker}"
            exit 1
        fi
        git -C "${clone_dir}" remote set-url origin "${repo_stored}"
        (
            shopt -s dotglob nullglob
            mv "${clone_dir}"/* "${root}"/
        )
        rmdir "${clone_dir}"
        touch "${cloned_marker}"
        rm -f "${cloning_marker}"
    fi

    have=""
    if [[ -e "${root}/.git" ]]; then
        have="$(g rev-parse HEAD 2>&1)" || fail "git cannot read the checkout at ${root}: ${have}"
    fi

    if [[ -n "${ref}" ]]; then
        if [[ -f "${cloned_marker}" ]]; then
            if [[ -n "${repo}" && "$(g remote get-url origin 2>/dev/null || true)" != "${repo_stored}" ]]; then
                LOG_INFO_RANK0 "[hook system] XATTENTION_REPO is not the remote ${root} was cloned from; using it from now on"
                g remote set-url origin "${repo_stored}"
            fi
            want=""
            if [[ "${ref}" =~ ^[0-9a-f]{40}$ ]]; then
                want="$(g rev-parse --verify --quiet "${ref}^{commit}" || true)"
            fi
            if [[ -z "${want}" ]]; then
                # anything but a full hash can have moved on the remote; tags too, hence --force
                if ! timeout "${git_timeout}" git -c safe.directory="${root}" -C "${root}" fetch --force --tags --prune \
                    "${repo:-origin}" '+refs/heads/*:refs/remotes/origin/*' >"${git_log}" 2>&1; then
                    LOG_ERROR "[hook system] fetching xAttention for XATTENTION_REF=${ref} failed (${git_log}):"
                    show_log "${git_log}"
                    exit 1
                fi
                want="$(resolve_ref)"
            fi
            [[ -n "${want}" ]] || fail "XATTENTION_REF=${ref} names no commit of the checkout's remote"
            if [[ "${want}" != "${have}" ]]; then
                LOG_INFO_RANK0 "[hook system] moving ${root} to XATTENTION_REF=${ref} (${want:0:12})"
                if ! g checkout --detach "${want}" >"${git_log}" 2>&1 ||
                    ! g submodule update --init --recursive >>"${git_log}" 2>&1; then
                    LOG_ERROR "[hook system] checking out XATTENTION_REF=${ref} failed (${git_log}):"
                    show_log "${git_log}"
                    exit 1
                fi
                have="${want}"
            fi
        else
            want="$(resolve_ref)"
            if [[ -z "${want}" || "${want}" != "${have}" ]]; then
                at="${have:0:12}"
                fail "XATTENTION_REF=${ref} but the checkout at ${root} is at ${at:-an unversioned tree}; this hook only moves a checkout it cloned. Check out the revision there, or unset XATTENTION_REF"
            fi
        fi
    fi

    # xAttention builds its kernels on first use unless they were prebuilt (-DBUILD_KERNEL=AOT)
    if [[ ! -x /opt/rocm/llvm/bin/clang++ || ! -x /opt/rocm/llvm/bin/ld.lld ]] &&
        ! grep -q '^BUILD_KERNEL:STRING=AOT$' "${build_dir}/CMakeCache.txt" 2>/dev/null; then
        fail "/opt/rocm/llvm/bin/clang++ and ld.lld are missing: xAttention cannot build its kernels at run time. Link /opt/rocm to the ROCm SDK (ROCM_PATH=${ROCM_PATH:-unset})"
    fi

    # The files of the tree, as one digest: a commit does not say what was edited since, and an
    # unversioned tree has no commit. Without what the build and Python write there.
    tree="$(cd "${root}" && find . \( -path ./build -o -path ./.git -o -name '.primus_*' -o -name __pycache__ \) -prune \
        -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha1sum | sha1sum | cut -c1-16)"

    # one line: what the finished build was made of
    built="${arch} ${have:-unversioned} tree-${tree} ${soabi} torch-${torch_version}"
    stamp="${build_dir}/.primus_built"
    was="$(cat "${stamp}" 2>/dev/null || true)"
    shown="${arch} ${have:0:12}"
    if compgen -G "${build_dir}/lib/xattention_C.*.so" >/dev/null && [[ "${was}" == "${built}" ]]; then
        if [[ -f "${cloned_marker}" || ! -w "${build_dir}" ]]; then
            LOG_INFO_RANK0 "[hook system] xAttention is already built (${shown}): ${build_dir}"
            exit 0
        fi
        LOG_INFO_RANK0 "[hook system] BUILD_XATTENTION=1 → ${root} (${shown}) is built; building what changed since"
    else
        LOG_INFO_RANK0 "[hook system] BUILD_XATTENTION=1 → building ${root} (${shown})"
    fi
    mkdir -p "${build_dir}" || fail "cannot write to ${build_dir}"
    if [[ -n "${was}" && "${was}" != "${built}" ]]; then
        # kernels compiled at run time are cached by name: another build's are not this one's
        LOG_INFO_RANK0 "[hook system] the xAttention tree, GPU architecture or Python/torch changed since the last build: dropping its run-time kernels"
        rm -rf "${build_dir}/kernels" "${build_dir}/tmp"
    fi
    log="${build_dir}/.primus_build.log"
    rm -f "${stamp}"
    if ! {
        cmake -S "${root}" -B "${build_dir}" -DGPU_ARCH="${arch}" -DBUILD_PYTHON_API=ON \
            -DPython3_EXECUTABLE="$(command -v python3)" &&
            cmake --build "${build_dir}" --target xattention_C -j "$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)"
    } >"${log}" 2>&1; then
        LOG_ERROR "[hook system] the xAttention build failed (${log}):"
        show_log "${log}"
        exit 1
    fi
    echo "${built}" >"${stamp}"
    LOG_INFO_RANK0 "[hook system] built xAttention for ${arch}"
) 9<"${root}"

# for the main command (execute_hooks.sh exports env.NAME=value lines)
echo "env.XATTENTION_ROOT=${root}"
