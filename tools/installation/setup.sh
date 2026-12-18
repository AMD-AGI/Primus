#!/usr/bin/env bash
# setup.sh — Reproduce the Primus training environment in a Python venv
# (no sudo, no docker). Mirrors the pins of
#   .github/workflows/docker-release/Dockerfile.primus-v26.11
# adapted for:
#   * Python 3.12, auto-provisioned with `uv` (the pinned torch build is
#     cp312-only on Linux; see README.md)
#   * ROCm provided by the pip `rocm-sdk-devel` wheel (no system ROCm needed)
#   * Transient build sources on the local /tmp disk (fast, and freed afterwards)
#   * GPU arch auto-detected (gfx942 and/or gfx950); apt/sudo steps skipped
#
# Usage:
#   export PRIMUS_BASE=/big/disk/primus-env   # REQUIRED, no default
#   bash setup.sh                # run all default stages in order
#   bash setup.sh <stage>...     # run only specific stage(s), e.g.
#   bash setup.sh venv torch te
#
# Stages are re-runnable. List them with:  bash setup.sh --list

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The Primus checkout these scripts live in. Training is usually launched from
# here rather than from the workspace clone, so it needs the same treatment.
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DEFAULT_STAGES=(venv torch te flash_attn torchtune torchao pydeps \
                grouped_gemm causal_conv1d mamba primus aiter turbo boto \
                cleanup manifest)
OPTIONAL_STAGES=(torchrec)

usage() {
    cat <<EOF
setup.sh — build the Primus v26.11 training environment in a venv.

PRIMUS_BASE must be exported first; it has no default because the right location
is site-specific. Point it at a writable dir on a disk with tens of GB free:

    export PRIMUS_BASE="\$HOME/envs/primus-env"
    bash setup.sh

Run selected stages only (they are idempotent, so this is how you resume after a
failure):

    bash setup.sh flash_attn
    bash setup.sh venv torch

default stages: ${DEFAULT_STAGES[*]}
optional stages: ${OPTIONAL_STAGES[*]}
EOF
}

# Answer informational flags before sourcing env.sh, so listing the stages does
# not require PRIMUS_BASE.
case "${1:-}" in
    --list|-h|--help) usage; exit 0 ;;
esac

# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

log()  { echo -e "\n\033[1;36m[setup] $*\033[0m"; }
die()  { echo -e "\033[1;31m[setup][ERROR] $*\033[0m" >&2; exit 1; }
# shellcheck disable=SC1091
reload_env() { source "$SCRIPT_DIR/env.sh"; }

# ---- pinned versions / commits (from Dockerfile.primus-v26.11) ----
# ROCm core and the torch set live on separate rc.repo.amd.com indexes (the ROCm
# 10.3 release candidate), so stage_torch passes one as --index-url and the other
# as --extra-index-url.
ROCM_INDEX="https://rc.repo.amd.com/rocm/core/whl-next"
TORCH_INDEX="https://rc.repo.amd.com/rocm/pytorch/whl-next"
# The Dockerfile pins torch, torchaudio and torchvision exactly (the latter two as
# <version>+rocm${THE_ROCK_VERSION}, which stage_torch spells the same way) but
# installs apex unpinned, leaving it to the resolver. APEX_VERSION is the version
# read out of the rocm/primus:v26.11 image, i.e. what the Dockerfile resolved to
# on build day (the same ROCm build as the torch set), so a later index cannot
# hand bare metal another one.
PYTORCH_VERSION="2.15.0+rocm10.3.0rc0"
ROCM_SDK_VERSION="10.3.0rc0"
TORCHAUDIO_VERSION="2.11.1"
TORCHVISION_VERSION="0.29.2"
APEX_VERSION="1.15.0+rocm10.3.0rc0"
# TransformerEngine is built from source, as since v26.8 (v26.7 installed wheels). The
# Dockerfile names the commit TE_VERSION; the same name is kept here. CK fused
# attention is JIT-compiled at run time from an aiter tree that TE's QoLA tool
# checks out at the commit its manifest pins; stage_te keeps that tree under
# $WORKSPACE_DIR/deps/te-aiter, where the image keeps /workspace/deps/te-aiter.
TE_REPO="https://github.com/ROCm/TransformerEngine.git"
TE_VERSION="ce0c960184144a715a19bf1959823bf1570703d4"
# Numerically validated gfx950 backward attention payload, assembled and dropped
# into the te-aiter tree before TE is built. Only used on gfx950.
BWD_ATTN_ASM_REPO="https://github.com/mawad-amd/bwd-attn-asm.git"
BWD_ATTN_ASM_REF="9b9fb6444f3fee388617f62432c3faea74079377"
BWD_ATTN_SOURCE_SYMBOL="_ZN5aiter43fmha_bwd_hd64_bf16_causal_a16_rtz_recompileE"
BWD_ATTN_SYMBOL="_ZN5aiter44fmha_bwd_hd64_bf16_causal_a16_rtne_recompileE"
BWD_ATTN_SLOT="bwd_hd64_bf16_causal_a16_rtne.co"
# flash-attention is built from the ROCm fork, as since v26.8 (tag v2.8.4.1-cktile).
# PyPI flash-attn compiles the full CK-tile FMHA instance set, which OOM-kills a
# single translation unit at any -j; the fork's curated set builds cleanly.
FA_REPO="https://github.com/ROCm/flash-attention.git"
FA_REF="5301a359f59ef8fa10f211618d9f7a69716a8898"
TORCHTUNE_REPO="https://github.com/pytorch/torchtune.git"
TORCHTUNE_BRANCH="b4c98ac2a37f0397d64c22579aed415ce7264db6"
TORCHAO_REPO="https://github.com/pytorch/ao.git"
TORCHAO_BRANCH="e9c7bead90b840b280f97374308255957108ce47"
GROUPED_GEMM_REPO="https://github.com/caaatch22/grouped_gemm.git"
GROUPED_GEMM_BRANCH="rocm"
CAUSAL_CONV1D_REPO="https://github.com/Dao-AILab/causal-conv1d"
CAUSAL_CONV1D_BRANCH="e940ead2fd962c56854455017541384909ca669f"
MAMBA_REPO="https://github.com/AndreasKaratzas/mamba.git"
MAMBA_BRANCH="enable-primus-hybrid-models"
TVM_FFI_VERSION="0.1.11"
PRIMUS_REPO="https://github.com/AMD-AGI/Primus.git"
# The commit Dockerfile.primus-v26.11 pins (the `release/v26.11` tip of
# 2026-12-10). The commit is used rather than the branch so the install keeps
# matching the image. `release/v26.11` has moved since (an MLPerf launcher fix that
# passes HF_TOKEN to the containers by name); set PRIMUS_COMMIT=release/v26.11 here
# to take it.
PRIMUS_COMMIT="a613be30db1bb30dca04eada3697862651f0249a"
# The image clones Primus with `uv pip install --override` forcing filelock 4.2.1
# (CVE fix) past multi-storage-client's filelock<4 cap; pip has no --override, so
# stage_primus re-pins it with --no-deps after the requirements install.
FILELOCK_VERSION="4.2.1"
AITER_REPO="https://github.com/ROCm/aiter.git"
AITER_COMMIT="42154d8ee0a79aebe95ca621e9dbeac515eb36d5"
TURBO_REPO="https://github.com/AMD-AGI/Primus-Turbo.git"
# The commit Dockerfile.primus-v26.11 pins; ships as primus-turbo 0.8.1.dev5.
TURBO_COMMIT="cbb354061c93073e26daba37179549cddaadf42a"
# The flydsl the rocm/primus:v26.11 image resolved through Primus-Turbo's
# requirements; it is spelled out here because Turbo is installed with --no-deps
# (see stage_turbo). aiter only needs `flydsl.expr.vector` at runtime, and without
# it (0.3.0 removed it) aiter's whole CK/HIP JIT path is off ("CK and HIP ops are
# disabled. Triton ops remain available."). The image ships the same flydsl, so
# stage_turbo warns about a missing symbol rather than stopping.
# Primus-Turbo's requirements.txt drags setuptools down to 69.5.1, which then
# stays in the venv. The Dockerfile hits the same downgrade via FBGEMM's
# requirements and re-pins immediately afterwards; do the same so the venv ends
# where the image does. Observed on a full bare-metal run: 69.5.1 vs 80.10.2.
SETUPTOOLS_VERSION="80.10.2"
FLYDSL_VERSION="0.5.5"
NVDISASM_VERSION="13.3.73"
# Optional torchrec stage. The Dockerfile pinned it after torchrec 1.10.0 broke the
# DLRMv4 evaluation in its nightly (get_auc_states() got max_num_candidates, which
# Primus' gauc patch did not accept); bump together with the Dockerfile.
TORCHREC_VERSION="1.9.2"

PIP="python -m pip"

# pip install that honours the torch constraint file once stage_torch has
# written it, so no later resolve can swap the ROCm stack for a CUDA one.
pipi() {
    local args=()
    [ -f "${PRIMUS_PIP_CONSTRAINTS:-}" ] && args+=( -c "$PRIMUS_PIP_CONSTRAINTS" )
    $PIP install "${args[@]}" "$@"
}

# A clone only has the commits still on a branch, so every pinned SHA is fetched
# before it is checked out, as Dockerfile.primus-v26.11 does: the pin still builds
# after an upstream force-push, and fails if the SHA is gone. Branch pins
# (grouped_gemm, mamba) are checked out as they are.
#
# Fresh clone helper: clone into transient SRC_DIR, build, then optionally clean.
fresh_clone() {  # fresh_clone <url> <dir> [extra git clone args...]
    local url="$1"; local dir="$2"; shift 2
    rm -rf "${SRC_DIR:?}/$dir"
    git clone "$@" "$url" "$SRC_DIR/$dir"
}

# ======================== PYTHON PROVISIONING ========================
# v26.5 needs cp312 wheels but Ubuntu 22.04 ships only python3.10 and we have no
# sudo, so fetch a standalone CPython with uv (bootstrapping uv if needed).

UV_BIN=""

py_is_target() {  # py_is_target <interpreter>
    local p="${1:-}"
    [ -n "$p" ] && [ -x "$p" ] || return 1
    "$p" -c "import sys; raise SystemExit(0 if '%d.%d' % sys.version_info[:2] == '$PRIMUS_PYTHON_VERSION' else 1)" 2>/dev/null
}

find_uv() {
    local c
    for c in "$(command -v uv 2>/dev/null || true)" "$PRIMUS_BASE/bin/uv" "$HOME/.local/bin/uv"; do
        [ -n "$c" ] && [ -x "$c" ] && { UV_BIN="$c"; return 0; }
    done
    return 1
}

bootstrap_uv() {
    log "uv not found; installing it into $PRIMUS_BASE/bin (no sudo required)"
    mkdir -p "$PRIMUS_BASE/bin"
    curl -LsSf https://astral.sh/uv/install.sh \
        | env UV_INSTALL_DIR="$PRIMUS_BASE/bin" INSTALLER_NO_MODIFY_PATH=1 sh \
        || die "could not install uv. Provide Python $PRIMUS_PYTHON_VERSION yourself and re-run with PRIMUS_PYTHON=/path/to/python$PRIMUS_PYTHON_VERSION"
    UV_BIN="$PRIMUS_BASE/bin/uv"
}

resolve_python() {
    if [ -n "${PRIMUS_PYTHON:-}" ]; then
        py_is_target "$PRIMUS_PYTHON" \
            || die "PRIMUS_PYTHON=$PRIMUS_PYTHON is not Python $PRIMUS_PYTHON_VERSION"
        return 0
    fi
    local cand
    cand="$(command -v "python$PRIMUS_PYTHON_VERSION" 2>/dev/null || true)"
    py_is_target "$cand" && { PRIMUS_PYTHON="$cand"; return 0; }
    for cand in "$UV_PYTHON_INSTALL_DIR"/cpython-"$PRIMUS_PYTHON_VERSION"*/bin/"python$PRIMUS_PYTHON_VERSION"; do
        py_is_target "$cand" && { PRIMUS_PYTHON="$cand"; return 0; }
    done
    return 1
}

provision_python() {
    resolve_python && return 0
    find_uv || bootstrap_uv
    log "Provisioning CPython $PRIMUS_PYTHON_VERSION via uv into $UV_PYTHON_INSTALL_DIR"
    "$UV_BIN" python install "$PRIMUS_PYTHON_VERSION" || die "uv python install $PRIMUS_PYTHON_VERSION failed"
    resolve_python && return 0
    PRIMUS_PYTHON="$("$UV_BIN" python find "$PRIMUS_PYTHON_VERSION" 2>/dev/null || true)"
    py_is_target "${PRIMUS_PYTHON:-}" || die "could not provision Python $PRIMUS_PYTHON_VERSION"
}

# Pin the GPU stack so a later `pip install` cannot quietly replace the ROCm
# torch/triton builds with upstream ones (several deps ask for a bare `torch`,
# and Primus-Turbo asks for an exact upstream `triton`).
write_pip_constraints() {
    python - "$PRIMUS_PIP_CONSTRAINTS" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

pins = []
for pkg in ("torch", "triton", "pytorch-triton-rocm"):
    try:
        pins.append(f"{pkg}=={version(pkg)}")
    except PackageNotFoundError:
        pass
with open(sys.argv[1], "w") as fh:
    fh.write("# Generated by tools/installation/setup.sh.\n")
    fh.write("# Keeps pip from replacing the ROCm GPU stack with upstream builds.\n")
    fh.write("\n".join(pins) + "\n")
print("constraints: " + ", ".join(pins))
PY
}

# Regenerate the constraint file if it is missing or predates the torch install,
# so resuming at a single late stage still gets the guard.
ensure_pip_constraints() {
    grep -q '^torch==' "${PRIMUS_PIP_CONSTRAINTS:-/nonexistent}" 2>/dev/null && return 0
    write_pip_constraints
}

# ============================ STAGES ============================

stage_venv() {
    mkdir -p "$PRIMUS_BASE" "$SRC_DIR" "$WORKSPACE_DIR"
    provision_python
    log "Creating venv at $VENV_DIR (interpreter: $PRIMUS_PYTHON, $("$PRIMUS_PYTHON" --version))"
    if [ -f "$VENV_DIR/bin/python" ]; then
        local have
        have="$("$VENV_DIR/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo unknown)"
        [ "$have" = "$PRIMUS_PYTHON_VERSION" ] || die \
"existing venv at $VENV_DIR is Python $have, but this environment is built on
  Python $PRIMUS_PYTHON_VERSION, matching the v26.11 image. A venv cannot change its
  interpreter in place. Remove it and re-run:
      rm -rf '$VENV_DIR' && bash setup.sh"
    else
        "$PRIMUS_PYTHON" -m venv "$VENV_DIR" || die "venv creation failed"
    fi
    reload_env
    $PIP install --upgrade pip
    # Build front-end tooling. patchelf via pip (system one is missing/no sudo).
    $PIP install \
        pybind11 \
        typeguard \
        wheel==0.46.2 \
        cmake==3.31.6 \
        ninja==1.11.1.3 \
        packaging==25.0 \
        "setuptools==${SETUPTOOLS_VERSION}" \
        patchelf
}

stage_torch() {
    reload_env
    log "Installing PyTorch ${PYTORCH_VERSION} + ROCm SDK ${ROCM_SDK_VERSION} (arch: $PYTORCH_ROCM_ARCH)"
    # Early pip deps (Dockerfile block before torch). apex declares cxxfilt and
    # pytest requirements that the ROCm index does not serve, so these have
    # to land before the torch install or its resolve fails.
    $PIP install \
        cxxfilt==0.3.0 \
        tqdm==4.67.3 \
        pyyaml==6.0.3 \
        pytest==9.0.3 \
        matplotlib==3.10.9 \
        pandas==2.3.3 \
        py-cpuinfo==9.0.0 \
        build==1.5.0 \
        "filelock==${FILELOCK_VERSION}" \
        sympy==1.14.0 \
        networkx==3.6.1 \
        jinja2==3.1.6 \
        fsspec==2026.6.0

    $PIP uninstall -y torch || true

    # torchaudio and torchvision carry the ROCm build as a local label, as the
    # Dockerfile spells them: <version>+rocm${THE_ROCK_VERSION}.
    local torchaudio_build="${TORCHAUDIO_VERSION}+rocm${ROCM_SDK_VERSION}"
    local torchvision_build="${TORCHVISION_VERSION}+rocm${ROCM_SDK_VERSION}"

    # Per-arch device wheels, derived from PYTORCH_ROCM_ARCH (auto-detected in
    # env.sh, ";"-separated). Installs the matching gfx942 and/or gfx950 sets.
    local _arch arch_args=()
    local _arches; IFS=';' read -ra _arches <<< "$PYTORCH_ROCM_ARCH"
    for _arch in "${_arches[@]}"; do
        _arch="${_arch// /}"; [ -z "$_arch" ] && continue
        arch_args+=( "amd-torch-device-${_arch}==${PYTORCH_VERSION}" \
                     "rocm-sdk-device-${_arch}==${ROCM_SDK_VERSION}" \
                     "amd-torchvision-device-${_arch}==${torchvision_build}" )
    done
    [ ${#arch_args[@]} -gt 0 ] || die "no GPU arch resolved; export PYTORCH_ROCM_ARCH (e.g. gfx942;gfx950)"
    log "Installing device wheels for: $PYTORCH_ROCM_ARCH"

    $PIP install \
        --index-url "$ROCM_INDEX" \
        --extra-index-url "$TORCH_INDEX" \
        --pre \
        "rocm==${ROCM_SDK_VERSION}" \
        rocm-bootstrap \
        "rocm-sdk-core==${ROCM_SDK_VERSION}" \
        "rocm-sdk-devel==${ROCM_SDK_VERSION}" \
        "rocm-sdk-libraries==${ROCM_SDK_VERSION}" \
        "torch==${PYTORCH_VERSION}" \
        "torchaudio==${torchaudio_build}" \
        "torchvision==${torchvision_build}" \
        "apex==${APEX_VERSION}" \
        "${arch_args[@]}"

    patch_apex_cxx20
    patch_torch_cpp_extension

    log "Running rocm-sdk init"
    rocm-sdk init
    relink_comgr
    patch_rocprofv3
    reload_env
    [ -n "${ROCM_PATH:-}" ] || die "ROCM_PATH not resolved after rocm-sdk init"
    log "ROCM_PATH=$ROCM_PATH"
    write_pip_constraints
    python -c "import torch; print('torch', torch.__version__, 'cuda avail', torch.cuda.is_available())"
}

# apex JIT-compiles its fused wgrad kernel at run time through
# apex/op_builder/builder.py, which hardcodes -std=c++17 and so hits a C++20
# #error on the first fused-wgrad call. Same sed as Dockerfile.primus-v26.11,
# which also moves the from-source builds below to C++20.
patch_apex_cxx20() {
    local f
    f="$(python - <<'PY'
import os, sysconfig
for base in {sysconfig.get_paths()[k] for k in ("purelib", "platlib")}:
    p = os.path.join(base, "apex", "op_builder", "builder.py")
    if os.path.exists(p):
        print(p)
        break
PY
)"
    [ -n "$f" ] || die "apex/op_builder/builder.py not found; did the apex wheel install?"
    sed -i 's/-std=c++17/-std=c++20/g' "$f"
    grep -q -- '-std=c++17' "$f" && die "apex C++20 patch did not apply to $f"
    log "Patched $f to -std=c++20"
}

# torch 2.16 (pytorch/pytorch#194641) added a ROCm hipify warning in CUDAExtension
# that calls source.endswith(), which crashes on the pathlib.Path sources
# Primus-Turbo passes. Same sed as Dockerfile.primus-v26.11; a no-op on torch 2.15
# and once upstream fixes it.
patch_torch_cpp_extension() {
    local f
    f="$(python - <<'PY'
import os, sysconfig
for base in {sysconfig.get_paths()[k] for k in ("purelib", "platlib")}:
    p = os.path.join(base, "torch", "utils", "cpp_extension.py")
    if os.path.exists(p):
        print(p)
        break
PY
)"
    [ -n "$f" ] || die "torch/utils/cpp_extension.py not found; did the torch wheel install?"
    sed -i 's/if source\.endswith((/if str(source).endswith((/' "$f"
    log "Patched $f (Path sources in the hipify warning)"
}

# rocm-sdk-core and rocm-sdk-devel both ship libamd_comgr.so.3 as separate
# inodes, causing duplicate LLVM static constructor registration (SIGABRT).
# Same workaround as Dockerfile.primus-v26.11 (AIMA-248).
relink_comgr() {
    python - <<'PY' || true
import os, pathlib
try:
    import _rocm_sdk_core, _rocm_sdk_devel
except Exception as e:
    print("comgr relink skipped:", e)
    raise SystemExit(0)
src = pathlib.Path(_rocm_sdk_devel.__file__).parent / "lib" / "libamd_comgr.so.3"
dst = pathlib.Path(_rocm_sdk_core.__file__).parent / "lib" / "libamd_comgr.so.3"
if src.exists() and dst.parent.exists():
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)
    print(f"linked {dst} -> {src}")
PY
}

patch_rocprofv3() {
    local f
    f="$(python - <<'PY'
import os
try:
    import _rocm_sdk_devel
    p = os.path.join(os.path.dirname(_rocm_sdk_devel.__file__), "bin", "rocprofv3")
    print(p if os.path.exists(p) else "")
except Exception:
    pass
PY
)"
    [ -n "$f" ] || return 0
    sed -i 's/update_env("ROCPROFILER_LIBRARY_CTOR", True)/update_env("ROCPROFILER_LIBRARY_CTOR", False)/' "$f" || true
}

stage_flash_attn() {
    reload_env
    log "Building flash-attention @ $FA_REF (ROCm fork, CK-tile; arch: $PYTORCH_ROCM_ARCH)"
    fresh_clone "$FA_REPO" flash-attention --recursive
    ( cd "$SRC_DIR/flash-attention" \
        && git fetch origin "$FA_REF" \
        && git checkout "$FA_REF" \
        && git submodule update --init --recursive \
        && FLASH_ATTENTION_FORCE_BUILD=TRUE \
           MAX_JOBS="$MAX_JOBS" \
           GPU_ARCHS="$PYTORCH_ROCM_ARCH" \
           pipi --no-build-isolation . ) || die "flash-attention build failed"
    rm -rf "$SRC_DIR/flash-attention"
    python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" \
        || die "flash_attn installed but cannot be imported"
}

# Concurrent CK JIT compiles race to publish the same .so; without this the
# loser aborts the run. Same patch v26.5 applies inside the image.
# The single quotes below are deliberate: $_TMP_SO and $OUTPUT are literal text
# in the target script, not variables to expand here.
# shellcheck disable=SC2016
patch_te_ck_jit() {
    local f
    f="$(python - <<'PY'
import os, sysconfig
for base in {sysconfig.get_paths()[k] for k in ("purelib", "platlib")}:
    p = os.path.join(base, "transformer_engine", "lib", "ck_jit", "ck_jit_compile.sh")
    if os.path.exists(p):
        print(p)
        break
PY
)"
    if [ -z "$f" ]; then
        # TE ships this today; tolerate a layout change upstream rather than
        # failing the build over a race-condition mitigation.
        log "ck_jit_compile.sh not present, nothing to patch"
        return 0
    fi
    # The point of the patch is only that a lost `mv -n` race must not fail the
    # build. Accept any form that already tolerates it: our own `2>/dev/null ||
    # true`, or upstream's own fix. TE 2.17 and later ship
    # `mv -n ... || [ -f "$OUTPUT" ]` (the v26.8 source build included), which is
    # why the Dockerfiles stopped applying the sed v26.6 used.
    if grep -qE 'mv -n "\$_TMP_SO" "\$OUTPUT"[[:space:]]*($|\|\||2>)' "$f" \
        && grep -qE 'mv -n "\$_TMP_SO" "\$OUTPUT"[[:space:]]+(2>/dev/null|\|\|)' "$f"; then
        log "ck_jit_compile.sh already tolerates a lost mv race, nothing to patch"
        return 0
    fi
    sed -i 's|    mv -n "$_TMP_SO" "$OUTPUT"$|    mv -n "$_TMP_SO" "$OUTPUT" 2>/dev/null \|\| true|' "$f"
    grep -qF 'mv -n "$_TMP_SO" "$OUTPUT" 2>/dev/null' "$f" \
        || die "ck_jit_compile.sh patch did not apply; upstream changed $f"
    log "Patched $f"
}

# The gfx950 backward attention payload: assembled from bwd-attn-asm with the
# kernel symbol renamed to the slot the TE build expects, then installed into
# the te-aiter tree. Skipped when gfx950 is not a target, since nothing else
# loads it.
build_bwd_attn_payload() {  # build_bwd_attn_payload <te_aiter_dir>
    local aiter_dir="$1"
    case ";${PYTORCH_ROCM_ARCH};" in
        *";gfx950;"*) ;;
        *) log "gfx950 not in PYTORCH_ROCM_ARCH; skipping the gfx950 backward attention payload"; return 0 ;;
    esac
    log "Assembling the gfx950 backward attention payload @ $BWD_ATTN_ASM_REF"
    fresh_clone "$BWD_ATTN_ASM_REPO" bwd-attn-asm
    ( cd "$SRC_DIR/bwd-attn-asm" \
        && git fetch origin "$BWD_ATTN_ASM_REF" \
        && git checkout "$BWD_ATTN_ASM_REF" \
        && sed "s/${BWD_ATTN_SOURCE_SYMBOL}/${BWD_ATTN_SYMBOL}/g" \
               kernels/bwd_d64_v3_causal_opt_16x32.s > "$SRC_DIR/bwd_attn.s" \
        && amdclang -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx950 \
               -o "$SRC_DIR/bwd_attn.co" "$SRC_DIR/bwd_attn.s" \
        && install -m 0644 "$SRC_DIR/bwd_attn.co" \
               "$aiter_dir/hsa/gfx950/fmha_v3_bwd/${BWD_ATTN_SLOT}" ) \
        || die "gfx950 backward attention payload build failed"
    rm -rf "$SRC_DIR/bwd-attn-asm" "$SRC_DIR/bwd_attn.s" "$SRC_DIR/bwd_attn.co"
}

# TransformerEngine from source, as Dockerfile.primus-v26.11 builds it: QoLA
# checks out the aiter commit TE's manifest pins, the gfx950 payload is dropped
# into that tree, and five source patches are applied before the build:
#   * QoLA's export script: drop the quoted typeinfo patterns, which ROCm LLVM 24
#     lld (>= a20261004) treats as literals and rejects when they match nothing;
#   * comm.cpp: guard the legacy c10d/ProcessGroupNCCL.hpp include and its one use,
#     since newer torch builds no longer ship that header (pytorch#205374). The file
#     is absent from TE's 2.20.x release tree, so the patch is skipped there;
#   * cdna3 kittens: cast away hipFuncSetAttribute's unused return value;
#   * cdna4 kittens: stub the blockwise FP8 backend, as the image does;
#   * userbuffers-host.cpp: drop the dead cuda_nvml.h include, which hipify turns
#     into rocm_smi/rocm_smi.h -- a header the rocm-sdk wheels do not ship.
# The NVTE_* switches below are build-time only, which is why env.sh does not
# export them.
stage_te() {
    reload_env
    local aiter_dir="$WORKSPACE_DIR/deps/te-aiter"
    log "Building TransformerEngine from source @ $TE_VERSION (arch: $PYTORCH_ROCM_ARCH; aiter tree: $aiter_dir)"
    # Drop any TE left by an older install (v26.7 shipped three wheel
    # distributions), otherwise a stale prebuilt core library keeps winning the import.
    $PIP uninstall -y transformer_engine transformer_engine_rocm10 transformer_engine_rocm7 \
        transformer_engine_rocm_torch transformer_engine_torch >/dev/null 2>&1 || true
    pipi psutil
    rm -rf "$aiter_dir"
    mkdir -p "$(dirname "$aiter_dir")"
    fresh_clone "$TE_REPO" TransformerEngine --recursive
    ( cd "$SRC_DIR/TransformerEngine" \
        && git fetch origin "$TE_VERSION" \
        && git checkout "$TE_VERSION" \
        && git submodule update --init --recursive \
        && sed -i '/"typeinfo for qola::\*";/d; /"typeinfo name for qola::\*";/d' \
               3rdparty/QoLA/qola/cpp_itfs/qola_exports.lds \
        && { [ ! -f transformer_engine/pytorch/csrc/extensions/comm.cpp ] || sed -i \
               -e 's|^#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>$|#if __has_include(<torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>)\n#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>\n#define NVTE_HAS_LEGACY_NCCL_PG 1\n#endif|' \
               -e '/dynamic_cast<c10d::ProcessGroupNCCL\*>(backend.get())/{i #ifdef NVTE_HAS_LEGACY_NCCL_PG' -e 'n;n;a #endif' -e '}' \
               transformer_engine/pytorch/csrc/extensions/comm.cpp ; } \
        && PYTHONPATH="$PWD/3rdparty/QoLA:${PYTHONPATH:-}" \
           python -m qola.cli checkout \
               --manifest transformer_engine/common/ck_fused_attn/qola_manifest.toml \
               --aiter-root "$aiter_dir" ) || die "TransformerEngine checkout / QoLA aiter checkout failed"
    build_bwd_attn_payload "$aiter_dir"
    # The single quotes in the printf below are deliberate: the C++ is literal text.
    ( cd "$SRC_DIR/TransformerEngine" \
        && sed -i 's/hipFuncSetAttribute(/(void)hipFuncSetAttribute(/g' \
               transformer_engine/common/gemm/kittens/cdna3/blockwise_fp8_gemm.cpp \
        && printf '#include "../kittens_common.h"\nBlockwiseGemmBackend *BlockwiseGemmBackend::get_cdna4() { return nullptr; }\n' \
               > transformer_engine/common/gemm/kittens/cdna4/blockwise_fp8_gemm.cpp \
        && sed -i '\|#include "common/util/cuda_nvml.h"|d' \
               transformer_engine/common/comm_gemm_overlap/userbuffers/userbuffers-host.cpp \
        && CXXFLAGS="-Wno-error=unused-value" \
           HIPFLAGS="-Wno-error -Wno-unused-value" \
           NVTE_FRAMEWORK=pytorch \
           NVTE_USE_ROCM=1 \
           NVTE_USE_HIPBLASLT=1 \
           NVTE_ROCM_ARCH="$PYTORCH_ROCM_ARCH" \
           NVTE_FUSED_ATTN_AOTRITON=0 \
           NVTE_FUSED_ATTN_CK=1 \
           NVTE_CK_JIT=1 \
           NVTE_CK_FUSED_ATTN_PATH="" \
           NVTE_AITER_SOURCE_DIR="$aiter_dir" \
           NVTE_BUILD_MAX_JOBS="$MAX_JOBS" \
           NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD=1 \
           CU_NUM=304 \
           CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS" \
           GPU_ARCHS="$PYTORCH_ROCM_ARCH" \
           pipi --no-build-isolation . ) || die "TransformerEngine source build failed"
    rm -rf "$SRC_DIR/TransformerEngine"
    patch_te_ck_jit
    python -c "import transformer_engine.pytorch" \
        || die "TransformerEngine built but transformer_engine.pytorch cannot be imported"
}

stage_torchtune() {
    reload_env
    log "Installing torchtune @ $TORCHTUNE_BRANCH (with use_grouped_mm patch)"
    fresh_clone "$TORCHTUNE_REPO" torchtune
    # huggingface-hub is capped below 2: hub 2.x conflicts with tokenizers<2.0,
    # so pip backtracks tokenizers to 0.13.3, which has no cp312 wheel and fails
    # to build without Rust. The image capped it in its Flux stage until v26.10
    # dropped that stage; its resolve still lands below 2 (huggingface-hub 1.33.0).
    ( cd "$SRC_DIR/torchtune" \
        && git fetch origin "$TORCHTUNE_BRANCH" \
        && git checkout "$TORCHTUNE_BRANCH" \
        && sed -i 's/use_grouped_mm = True/use_grouped_mm = False/g' torchtune/modules/moe/utils.py \
        && pipi . "huggingface-hub<2" ) || die "torchtune install failed"
    rm -rf "$SRC_DIR/torchtune"
}

stage_torchao() {
    reload_env
    log "Building torchao @ $TORCHAO_BRANCH (with pad_inner_dim + swizzle patches)"
    fresh_clone "$TORCHAO_REPO" ao
    ( cd "$SRC_DIR/ao" \
        && git fetch origin "$TORCHAO_BRANCH" \
        && git checkout "$TORCHAO_BRANCH" \
        && sed -i 's/pad_inner_dim: bool = False/pad_inner_dim: bool = True/g' torchao/float8/config.py \
        && sed -i 's/if defined(HIPBLASLT_VEC_EXT)/if false/g' torchao/csrc/rocm/swizzle/swizzle.cpp \
        && pipi --no-build-isolation . ) || die "torchao build failed"
    rm -rf "$SRC_DIR/ao"
}

stage_pydeps() {
    reload_env
    log "Installing main pip dependency set"
    pipi \
        datasets==5.0.1 \
        av==16.0.1 \
        transformers==5.10.0 \
        optree==0.18.0 \
        sympy==1.14.0 \
        accelerate==1.9.0 \
        trl==0.21.0 \
        tensorboard==2.20.0 \
        peft \
        scipy \
        einops \
        flask-restful \
        nltk \
        pytest \
        pytest-cov \
        pytest_mock \
        pytest-csv \
        pytest-random-order \
        sentencepiece \
        wrapt \
        zarr==2.18.7 \
        numcodecs==0.12.1 \
        xarray \
        wandb==0.28.2 \
        tensorstore==0.1.45 \
        pybind11 \
        tiktoken \
        pynvml \
        z3-solver \
        "huggingface_hub[cli]"
    python -m nltk.downloader punkt_tab || true
    # The Primus diffusion backend decodes video (Wan, Mochi, HunyuanVideo) with
    # decord; the image installs it in its own step after flash-attention.
    pipi decord==0.6.0
}

stage_grouped_gemm() {
    reload_env
    log "Building grouped_gemm @ $GROUPED_GEMM_BRANCH"
    fresh_clone "$GROUPED_GEMM_REPO" grouped_gemm
    ( cd "$SRC_DIR/grouped_gemm" \
        && git checkout "$GROUPED_GEMM_BRANCH" \
        && git submodule update --init --recursive \
        && sed -i 's/-std=c++17/-std=c++20/g' setup.py \
        && pipi --no-build-isolation . ) || die "grouped_gemm build failed"
    rm -rf "$SRC_DIR/grouped_gemm"
}

stage_causal_conv1d() {
    reload_env
    log "Building causal-conv1d @ $CAUSAL_CONV1D_BRANCH"
    fresh_clone "$CAUSAL_CONV1D_REPO" causal-conv1d
    ( cd "$SRC_DIR/causal-conv1d" \
        && git fetch origin "$CAUSAL_CONV1D_BRANCH" \
        && git checkout "$CAUSAL_CONV1D_BRANCH" \
        && sed -i 's/-std=c++17/-std=c++20/g' setup.py \
        && pipi --no-build-isolation . ) || die "causal-conv1d build failed"
    rm -rf "$SRC_DIR/causal-conv1d"
}

# mamba_ssm pins quack-kernels, which pulls nvidia-cutlass-dsl. Its MLIR Python
# bindings and FlyDSL's (installed with Primus-Turbo) share one process-wide
# nanobind type registry, so whichever loads second aborts (AMD-AGI/Primus#955).
# No ROCm path can run these CUDA-only kernels and mamba's ops/cute/mamba3, their
# only importer, degrades silently without them: mamba_370M ran 50 iterations to
# bit-identical loss and grad norm after removal.
purge_cutlass_dsl() {
    local pkgs
    pkgs="$(python - <<'PY'
import importlib.metadata as md

names = set()
for dist in md.distributions():
    name = dist.metadata["Name"] or ""
    if name.lower().startswith(("quack-kernels", "nvidia-cutlass-dsl")):
        names.add(name)
print(" ".join(sorted(names)))
PY
)"
    [ -n "$pkgs" ] || { log "No CUTLASS DSL packages installed; nothing to purge"; return 0; }
    log "Uninstalling CUDA-only CUTLASS DSL stack: $pkgs"
    # shellcheck disable=SC2086  # deliberate word splitting: one package per arg
    $PIP uninstall -y $pkgs || die "failed to uninstall: $pkgs"
}

stage_mamba() {
    reload_env
    log "Building mamba @ $MAMBA_BRANCH"
    fresh_clone "$MAMBA_REPO" mamba --branch "$MAMBA_BRANCH"
    # IMPORTANT: use pip, NOT `python setup.py install`. The legacy easy_install
    # path does not recognize pip-installed packages and re-fetches the LATEST
    # of every unpinned dep as .egg files, clobbering our pins (it pulled
    # transformers 5.x, removed accelerate/trl, and dragged in NVIDIA CUDA
    # packages). pip respects already-installed versions.
    #
    # The complex-valued selective_scan backward kernels are dropped, as in the
    # image: the ROCm/TheRock LLVM crashes ("Cannot select: f32 = Constant<-1>") when
    # LTO-linking them for gfx942/gfx950, and real-valued Mamba/Mamba-2 never use
    # a complex A matrix. The ComplexFloat dispatch branch goes too, so nothing
    # references the dropped kernels under `ld.lld --no-undefined`.
    ( cd "$SRC_DIR/mamba" \
        && pipi "apache-tvm-ffi==${TVM_FFI_VERSION}" \
           "nvidia-cuda-nvdisasm==${NVDISASM_VERSION}" \
        && sed -i '/^\s*namespace std\s*=\s*::std\s*;/d' csrc/selective_scan/uninitialized_copy.cuh \
        && sed -i '/namespace cuda {/,/^    }/{/namespace cuda {/d;/namespace std = ::std;/d;/^    }$/d;}' \
               csrc/selective_scan/uninitialized_copy.cuh \
        && sed -i 's/::cuda::std::/::std::/g' csrc/selective_scan/uninitialized_copy.cuh \
        && sed -i '/selective_scan_bwd_fp32_complex\.cu/d;/selective_scan_bwd_fp16_complex\.cu/d;/selective_scan_bwd_bf16_complex\.cu/d' setup.py \
        && sed -i '/} else if (WTYPE == at::ScalarType::ComplexFloat) {/,+2d' csrc/selective_scan/selective_scan.cpp \
        && sed -i 's/-std=c++17/-std=c++20/g' setup.py \
        && pipi --no-build-isolation . ) || die "mamba build failed"
    rm -rf "$SRC_DIR/mamba"
    # Ahead of the check below, which then doubles as proof mamba survives it.
    purge_cutlass_dsl
    python -c "import mamba_ssm" 2>/dev/null \
        || die "mamba_ssm cannot be imported after purge_cutlass_dsl removed
  quack-kernels. Gate the import instead of putting the packages back --
  restoring nvidia-cutlass-dsl reintroduces Primus#955."
}

# Megatron's dataset indexing imports a pybind11 extension that has to be
# compiled, or training dies with `MockGPTDataset failed to build as a mock data
# generator`. Two traps:
#  * The Makefile takes the output filename from `python3-config
#    --extension-suffix`, but a venv does not ship `python3-config`, so it falls
#    through to the system interpreter and emits a `cpython-310` name that this
#    3.12 venv will never import. Pass LIBEXT explicitly.
#  * A checkout that has been bind-mounted into the training container may already
#    hold a root-owned .so built on Ubuntu 24.04. That one needs GLIBCXX_3.4.32
#    and cannot load here, yet it takes precedence over anything we build. It is
#    also not writable by us, so delete it before rebuilding.
compile_megatron_helpers() {  # compile_megatron_helpers <primus_checkout>
    local root="$1"
    local dir="$root/third_party/Megatron-LM/megatron/core/datasets"
    [ -f "$dir/Makefile" ] || return 0
    local ext
    ext="$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
    [ -n "$ext" ] || die "could not determine this interpreter's extension suffix"
    log "Compiling Megatron helpers_cpp in $dir"
    rm -f "$dir/helpers_cpp$ext"
    make -C "$dir" LIBEXT="$ext" || die "helpers_cpp build failed in $dir"
    python - "$dir/helpers_cpp$ext" <<'PY' || die "helpers_cpp built but will not load in $dir"
import importlib.util, sys

spec = importlib.util.spec_from_file_location("helpers_cpp", sys.argv[1])
spec.loader.exec_module(importlib.util.module_from_spec(spec))
PY
}

stage_primus() {
    reload_env
    log "Installing Primus @ $PRIMUS_COMMIT (kept in $WORKSPACE_DIR/Primus)"
    rm -rf "$WORKSPACE_DIR/Primus"
    git clone --recurse-submodules "$PRIMUS_REPO" "$WORKSPACE_DIR/Primus" || die "Primus clone failed"
    # The image appends nvidia-modelopt==0.48.0 to requirements.txt before this
    # install; passing it alongside resolves the same set without editing the clone.
    ( cd "$WORKSPACE_DIR/Primus" \
        && git fetch origin "$PRIMUS_COMMIT" \
        && git checkout "$PRIMUS_COMMIT" \
        && git submodule update --init --recursive \
        && pipi -r requirements.txt nvidia-modelopt==0.48.0 ) || die "Primus install failed"
    # The image's `--override filelock==4.2.1`: multi-storage-client caps filelock<4
    # but only uses FileLock/BaseFileLock/Timeout, which 4.x still provides.
    $PIP install --no-deps "filelock==${FILELOCK_VERSION}"
    # Build the Megatron dataset extension for every checkout that might be used.
    local seen=" " root
    for root in "$WORKSPACE_DIR/Primus" "$HOME/.cache/Primus" "$REPO_ROOT"; do
        case "$seen" in *" $root "*) continue ;; esac
        seen="$seen$root "
        compile_megatron_helpers "$root"
    done
}

stage_aiter() {
    reload_env
    log "Building aiter @ $AITER_COMMIT (kept in $WORKSPACE_DIR/aiter)"
    $PIP uninstall aiter amd-aiter -y || true
    rm -rf "$WORKSPACE_DIR/aiter"
    git clone --recursive "$AITER_REPO" "$WORKSPACE_DIR/aiter" || die "aiter clone failed"
    ( cd "$WORKSPACE_DIR/aiter" \
        && git fetch origin "$AITER_COMMIT" \
        && git checkout "$AITER_COMMIT" \
        && git submodule update --init --recursive \
        && PREBUILD_KERNELS=3 GPU_ARCHS="$PYTORCH_ROCM_ARCH" \
           pipi --no-cache-dir --use-pep517 . ) || die "aiter build failed"
}

stage_turbo() {
    reload_env
    ensure_pip_constraints
    log "Building Primus-Turbo @ $TURBO_COMMIT"
    # Installed with --no-deps on purpose. Up to v26.7 Primus-Turbo's setup.py
    # hard-pinned upstream `triton==3.7.0`, and letting that wheel replace ROCm's
    # triton breaks this environment: ROCm's HIP runtime already loads its own
    # libLLVM.so from the pip SDK, and upstream triton bundles a second,
    # statically linked LLVM, so importing it segfaults inside LLVM's static
    # initialisers -- taking down torch._dynamo, aiter, torchao and mamba_ssm.
    # Since v26.8 it asks for `triton>=3.7.0`, which ROCm's
    # 3.9.0+git...rocm10.3.0rc0 satisfies, but the install stays --no-deps: it is the
    # tested path, and it keeps a future re-pin from undoing the fix. The real
    # runtime requirements (scipy, flydsl) are supplied explicitly.
    #
    # Disable the DeepEP internode path. Primus-Turbo probes for rocSHMEM and,
    # finding none, falls back to the pip ROCm SDK dir, which does exist and even
    # ships rocshmem headers and device bitcode but no host `librocshmem.a`. With
    # a system OpenMPI on PATH that false positive turns the internode link on,
    # which then fails on the missing librocshmem.a. v26.5 dropped rocSHMEM from
    # the image entirely, so make the probe fail cleanly instead: it treats a
    # non-existent ROCSHMEM_HOME as "not found" and warns that internode DeepEP is
    # disabled. Export ROCSHMEM_HOME yourself if you do have a real rocSHMEM.
    local rocshmem_home="${ROCSHMEM_HOME:-$PRIMUS_BASE/.rocshmem-not-installed}"
    if [ -z "${ROCSHMEM_HOME:-}" ] && [ -e "$rocshmem_home" ]; then
        die "the placeholder path $rocshmem_home exists, so rocSHMEM detection
  would not be disabled as intended. Delete it, or export ROCSHMEM_HOME to point
  at a real rocSHMEM install."
    fi
    fresh_clone "$TURBO_REPO" Primus-Turbo --recursive
    ( cd "$SRC_DIR/Primus-Turbo" \
        && git fetch origin "$TURBO_COMMIT" \
        && git checkout "$TURBO_COMMIT" \
        && git submodule update --init --recursive \
        && { [ ! -f primus_turbo/triton/attention/attention_kernel.py ] \
             || sed -i '/^        "BLOCK_DMODEL",$/d' primus_turbo/triton/attention/attention_kernel.py; } \
        && pipi -r requirements.txt \
        && pipi "setuptools==${SETUPTOOLS_VERSION}" \
        && pipi scipy "flydsl==${FLYDSL_VERSION}" \
        && GPU_ARCHS="$PYTORCH_ROCM_ARCH" \
           PRIMUS_TURBO_FRAMEWORK=PYTORCH \
           ROCSHMEM_HOME="$rocshmem_home" \
           pipi --no-build-isolation --no-deps . -v ) || die "Primus-Turbo build failed"
    rm -rf "$SRC_DIR/Primus-Turbo"
    patch_fla_autotune_key
    # aiter silently downgrades itself to Triton-only ops if this symbol is gone,
    # so say so here rather than losing the CK/HIP kernels unnoticed at training time.
    # A check the Dockerfile does not make warns, never stops (the image ships the same
    # flydsl).
    python -c "from flydsl.expr import vector" 2>/dev/null \
        || log "WARNING: flydsl ${FLYDSL_VERSION} has no flydsl.expr.vector, so aiter's CK/HIP
  ops are disabled (its Triton ops remain), as in the image built from the same Dockerfile."
}

# fla 0.5.2 lists a stale "BT" autotune key on merge_fwd_bwd_kernel, which Triton
# 3.9 rejects at import (fixed upstream in fla-org/flash-linear-attention#1330, not
# yet released). Same guarded sed as Dockerfile.primus-v26.11.
patch_fla_autotune_key() {
    local f
    f="$(python - <<'PY'
import os, sysconfig
for base in {sysconfig.get_paths()[k] for k in ("purelib", "platlib")}:
    p = os.path.join(base, "fla", "ops", "cp", "chunk_delta_h.py")
    if os.path.exists(p):
        print(p)
        break
PY
)"
    [ -n "$f" ] || return 0
    sed -i "s/key=\['HV', 'K', 'V', 'BT'\]/key=['HV', 'K', 'V']/" "$f"
}

stage_boto() {
    reload_env
    log "Installing boto3/botocore and CVE-fix pins from the v26.11 image"
    pipi boto3==1.35.42 botocore==1.35.99
    pipi cryptography==50.0.0 diffusers==0.38.0 "jaraco.context==6.1.0" pyarrow==23.0.1 hydra-core==1.3.8
    # --no-deps, as in the image, so the mlflow pin cannot re-resolve anything else
    # (it keeps cryptography at the 50.0.0 above). mlflow pins mlflow-skinny and
    # mlflow-tracing to its own version, so they move with it; mlflow-skinny requires
    # python-multipart from 3.18.0 on, which nothing else installs.
    $PIP install --no-deps mlflow==3.18.0 mlflow-skinny==3.18.0 mlflow-tracing==3.18.0 \
        python-multipart==0.0.34
}

stage_cleanup() {
    reload_env
    # mamba-ssm depends on tilelang, which v26.5 removes again once everything
    # is built to keep it out of the dependency graph at runtime.
    log "Uninstalling tilelang (pulled in by mamba-ssm)"
    $PIP uninstall -y tilelang || true
}

stage_manifest() {
    reload_env
    log "Writing manifest to $WORKSPACE_DIR/.manifest"
    mkdir -p "$WORKSPACE_DIR/.manifest"
    env > "$WORKSPACE_DIR/.manifest/env.txt"
    $PIP list > "$WORKSPACE_DIR/.manifest/requirements.txt"
    python --version > "$WORKSPACE_DIR/.manifest/python_version"
    echo "Dockerfile.primus-v26.11" > "$WORKSPACE_DIR/.manifest/derived_from"
    cp "$SCRIPT_DIR/env.sh" "$WORKSPACE_DIR/.manifest/env.sh"
    [ -f "$PRIMUS_PIP_CONSTRAINTS" ] && cp "$PRIMUS_PIP_CONSTRAINTS" "$WORKSPACE_DIR/.manifest/"
    log "Environment ready. torch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo '??')"
}

# ---- Optional stages (DLRM / recommendation stack); not in default run ----
stage_torchrec() {
    reload_env
    log "Installing torchrec stack (optional)"
    pipi --no-deps "torchrec==${TORCHREC_VERSION}"
    pipi tensordict iopath torchmetrics==1.0.3 \
        "git+https://github.com/mlperf/logging.git" \
        --extra-index-url "$ROCM_INDEX" \
        --extra-index-url "$TORCH_INDEX"
}

run_stage() { local s="$1"; local fn="stage_$s"; declare -F "$fn" >/dev/null || die "unknown stage: $s"; "$fn"; }

main() {
    local stages=("$@"); [ ${#stages[@]} -eq 0 ] && stages=("${DEFAULT_STAGES[@]}")
    log "Base dir: $PRIMUS_BASE | python: $PRIMUS_PYTHON_VERSION | arch: $PYTORCH_ROCM_ARCH | stages: ${stages[*]}"
    # Tolerate a base dir that does not exist yet: under `pipefail` a failing df
    # would otherwise abort the whole run before the first stage.
    df -h "$PRIMUS_BASE" 2>/dev/null | tail -1 || true
    for s in "${stages[@]}"; do run_stage "$s"; done
    log "DONE. Activate later with:  source $SCRIPT_DIR/env.sh"
}

main "$@"
