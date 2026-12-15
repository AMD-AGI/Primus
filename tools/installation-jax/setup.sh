#!/usr/bin/env bash
# setup.sh — Reproduce the Primus JAX/MaxText training environment (v26.11) in a
# Python venv (no sudo, no docker). Mirrors the v26.11 JAX training Dockerfile,
# adapted for bare metal:
#   * ROCm from pip TheRock wheels (`rocm-sdk-*` 10.3.0rc0, the release
#     candidate on rc.repo.amd.com), same delivery as the image
#   * builds/checkouts on a big disk (home quota is usually tiny)
#   * GPU arch auto-detected (gfx942 and/or gfx950); apt/sudo steps skipped
#   * MaxText's own setup.sh apt/interactive steps skipped (system packages are
#     a one-time root action, documented in the guide's Section 2)
#   * TensorFlow (2.21 CPU) is built from source in the default flow (matching
#     the v26.11 image); RCCL is not — the image uses the ROCm SDK copy
#   * JAX 0.12.1 from PyPI + jax_rocm10_{pjrt,plugin} 0.12.1+rocm10.3.0rc0 built
#     from source (ROCm/jax + ROCm/xla at the image's commits), as in the image
#   * UCX + OpenMPI built into PRIMUS_JAX_BASE, then Primus-Turbo (JAX) built
#     from source with rocSHMEM for MaxText's grouped-GEMM MoE and DeepEP paths,
#     as in the image
#
# Usage:
#   bash setup.sh                # run all default stages in order
#   bash setup.sh <stage>...     # run only specific stage(s), e.g.
#   bash setup.sh venv rocm jax
#
# Stages are re-runnable. List them with:  bash setup.sh --list

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

log()  { echo -e "\n\033[1;36m[setup] $*\033[0m"; }
die()  { echo -e "\033[1;31m[setup][ERROR] $*\033[0m" >&2; exit 1; }
# shellcheck disable=SC1091
reload_env() { source "$SCRIPT_DIR/env.sh"; }

# ---- pinned versions / commits (from Dockerfile.jax-v26.11) ----
# ROCm: TheRock pip wheels. v26.8-v26.10 took ROCm nightlies; v26.11 takes the
# ROCm 10.3.0rc0 release-candidate build from rc.repo.amd.com.
# See: https://rc.repo.amd.com/rocm/whl-next/rocm/
ROCM_INDEX_URL="https://rc.repo.amd.com/rocm/whl-next"
THE_ROCK_VERSION="10.3.0rc0"

# JAX from PyPI; the ROCm PJRT/plugin pair (jax_rocm10_*) is built from source,
# as the image does since v26.11: ROCm/jax and ROCm/xla at the commits below
# (both the rocm-jaxlib-v0.12.1 branch tips; JAX's MODULE.bazel pins that XLA),
# with JAX's wsl_vmm_large_allocations.patch applied to the XLA checkout.
# JAX_ROCM_VERSION is the version the built wheels carry (0.12.1 plus
# +rocm${THE_ROCK_VERSION}).
JAX_VERSION="0.12.1"
JAX_ROCM_VERSION="0.12.1+rocm10.3.0rc0"
JAX_REPO="https://github.com/ROCm/jax.git"
JAX_COMMIT="164f60f31dd5005bd427c6481406c7c151ab22c7"
XLA_REPO="https://github.com/ROCm/xla.git"
XLA_COMMIT="d3283a39b10daf509d62dd16eeb1770ab702bed2"

# TransformerEngine (prebuilt ROCm JAX wheels). Two distributions since v26.8,
# both from the frameworks-nightlies staging index: the jax flavour and the
# transformer-engine-rocm10 native core (a manylinux_2_28 wheel). No TE build
# for ROCm 10.3.0rc0 is published yet, so the image (and this) takes the newest
# 10.3-line nightly. Nightly indexes are pruned; see the README if this pin
# stops resolving.
# See: https://rocm.frameworks-nightlies.amd.com/whl-multi-arch-staging/transformer-engine-rocm-jax/
TE_VERSION="2.21.0.dev0+rocm10.3.0a20261203.ce0c960"
TE_INDEX_URL="https://rocm.frameworks-nightlies.amd.com/whl-multi-arch-staging"
# From-source TransformerEngine (the optional `te_source` stage, used on hosts
# whose glibc is older than the wheels need). The commit is the one the wheel's
# local label names; the label carries only the abbreviated id, so that is what
# is checked out until the full commit id is pinned here.
TE_REPO="https://github.com/ROCm/TransformerEngine.git"
TE_SOURCE_COMMIT="${TE_SOURCE_COMMIT:-ce0c960}"

# TensorFlow (CPU) built from source — replaces the stock PyPI wheel, whose
# bundled LLVM collides with ROCm's libLLVM in Grain workers (SIGSEGV on
# `import tensorflow` after `import jax`). A CPU build also drops the bundled
# NCCL, preserving the XLA->RCCL collective fix.
TF_REPO="https://github.com/ROCm/tensorflow-upstream.git"
TF_BRANCH="upstream-v2.21.0"
# The sha256 the image checks TF's pinned LLVM archive against (Dockerfile:
# `grep -q <sha> third_party/xla/third_party/llvm/workspace.bzl`).
TF_LLVM_SHA256="3f986184ee126677dbd77edb16d6b82c057ec869fefd7a9871979941e52e837a"
BAZELISK_VERSION="v1.29.0"

# RCCL. Not built since v26.7: the pip ROCm SDK ships RCCL (2.32.7 in the v26.11
# image), and the image uses that copy, so the `rccl` stage is not in
# DEFAULT_STAGES. These pins remain only for the optional stage, which reproduces
# the v26.6 behaviour of overriding the SDK copy from rocm-systems.
RCCL_REPO="https://github.com/ROCm/rocm-systems.git"
RCCL_COMMIT="9e5e4084a4b8e1e86551b0eb054725c62354a926"

# MaxText (ROCm fork). The image pins a commit on `rocm-main` and, since that
# branch is force-pushed, fetches the exact commit before checking it out; so
# does this.
MAXTEXT_REPO="https://github.com/ROCm/maxtext.git"
MAXTEXT_COMMIT="${MAXTEXT_COMMIT:-57de8f3d78df8b1ec1226fe4203a7ac68cb316cc}"
# Which MaxText requirements set to install. The reference Docker image runs
# MaxText's setup.sh with defaults (DEVICE=tpu), which — on ROCm — pulls the
# framework-agnostic deps WITHOUT any CUDA packages. Override to `cuda12` only
# if you specifically need that set.
MAXTEXT_DEVICE="${MAXTEXT_DEVICE:-tpu}"

# Primus. This is the commit Dockerfile.jax-v26.11 pins (on `release/v26.11`);
# the commit is used rather than the branch so the install keeps matching the
# image. `release/v26.11` has moved since (through 233e054b, 2026-12-12: MLPerf
# and DLRM fixes and the perf catalog); export PRIMUS_COMMIT=release/v26.11 to
# take them.
PRIMUS_REPO="https://github.com/AMD-AGI/Primus.git"
PRIMUS_COMMIT="${PRIMUS_COMMIT:-b19432de537ccf3370dfc4a4b2adca3ff7017a90}"

# UCX + OpenMPI, built from the release tarballs into PRIMUS_JAX_BASE (the
# prefixes are in env.sh). Since v26.11 the image builds Primus-Turbo against
# this OpenMPI: rocSHMEM, which internode DeepEP needs, is compiled in only when
# MPI_HOME is set.
UCX_VERSION="1.18.0"
MPI_VERSION="4.1.6"

# Primus-Turbo (JAX): grouped GEMM for dropless MoE in MaxText
# (use_turbo_grouped_gemm: true) -- hipBLASLt on gfx942, FlyDSL and hipBLASLt on
# gfx950 -- and DeepEP expert parallelism (use_turbo_deepep_dispatch: true).
# The image pins a commit on `main` and fetches it exactly; so does this. flydsl
# is Primus-Turbo's only extra dependency (inert on gfx942).
# PRIMUS_TURBO_REQUIRE_ROCSHMEM=1 stops the install if rocSHMEM did not get
# compiled in, as the image's build does; export 0 to accept a build without it
# (internode DeepEP is then unavailable; DeepEP inside a node does not need it).
PRIMUS_TURBO_REPO="https://github.com/AMD-AGI/Primus-Turbo.git"
PRIMUS_TURBO_COMMIT="${PRIMUS_TURBO_COMMIT:-fb5bd77a28d297d646ff6921595f4cf9c1a84fb8}"
FLYDSL_VERSION="0.3.4.1"
PRIMUS_TURBO_REQUIRE_ROCSHMEM="${PRIMUS_TURBO_REQUIRE_ROCSHMEM:-1}"

PIP="python -m pip"
UVPIP="python -m uv pip"

# Fresh clone helper: clone into transient SRC_DIR, build, then optionally clean.
fresh_clone() {  # fresh_clone <url> <dir> [extra git clone args...]
    local url="$1"; local dir="$2"; shift 2
    rm -rf "${SRC_DIR:?}/$dir"
    git clone "$@" "$url" "$SRC_DIR/$dir"
}

# Return 0 if the host glibc is new enough for the prebuilt TE wheels.
#
# The native code ships as `transformer_engine_rocm10`, a manylinux_2_28 wheel
# (since v26.7), with the jax flavour a small sdist built locally. v26.6's wheels
# were Ubuntu 24.04 builds and did need 2.38.
#
# On failure to parse (unknown libc) we conservatively return non-zero so the
# caller falls back to the always-works from-source build.
TE_WHEEL_MIN_GLIBC_MINOR=28

_glibc_ge_te_min() {
    local v; v="$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$')"
    [ -n "$v" ] || return 1
    awk -v v="$v" -v min="$TE_WHEEL_MIN_GLIBC_MINOR" \
        'BEGIN{split(v,a,"."); exit !(a[1]>2 || (a[1]==2 && a[2]>=min))}'
}

# ============================ STAGES ============================

stage_venv() {
    # MaxText requires Python >= 3.12.
    _venv_python_ok() {  # _venv_python_ok <python>  -> 0 if >= 3.12
        local v; v="$("$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)" || return 1
        case "$v" in 3.1[2-9]|3.[2-9][0-9]|[4-9].*) return 0 ;; *) return 1 ;; esac
    }

    # If the resolved interpreter is too old, try to provision Python 3.12 with
    # uv (no sudo) — the standard fix on Ubuntu 22.04 where apt has no 3.12.
    if ! _venv_python_ok "$PRIMUS_PYTHON"; then
        if command -v uv >/dev/null 2>&1; then
            log "PRIMUS_PYTHON ($PRIMUS_PYTHON) is < 3.12; provisioning Python 3.12 via uv (no sudo)"
            uv python install 3.12 || die "uv python install 3.12 failed"
            PRIMUS_PYTHON="$(uv python find '>=3.12' 2>/dev/null || true)"
            if [ -z "$PRIMUS_PYTHON" ] || [ ! -x "$PRIMUS_PYTHON" ]; then
                die "could not locate a uv-managed Python >= 3.12 after install"
            fi
        else
            die "MaxText requires Python >= 3.12 but no suitable interpreter was found. Options (no sudo): install uv (pip install --user uv) then re-run — setup.sh will fetch Python 3.12 automatically; or install python3.12 yourself and re-run with PRIMUS_PYTHON=python3.12"
        fi
    fi
    log "Creating venv at $VENV_DIR (interpreter: $PRIMUS_PYTHON -> $("$PRIMUS_PYTHON" --version 2>&1))"
    mkdir -p "$PRIMUS_JAX_BASE" "$SRC_DIR" "$WORKSPACE_DIR" || die "could not create the install dirs under PRIMUS_JAX_BASE=$PRIMUS_JAX_BASE (SRC_DIR=$SRC_DIR, WORKSPACE_DIR=$WORKSPACE_DIR). Set PRIMUS_JAX_BASE to a directory you can write to with tens of GB free, e.g.  export PRIMUS_JAX_BASE=/big/disk/primus-jax-env"
    # Recreate the venv if it exists but was built with a too-old Python.
    if [ -f "$VENV_DIR/bin/activate" ] && ! _venv_python_ok "$VENV_DIR/bin/python"; then
        log "Existing venv at $VENV_DIR is < Python 3.12; recreating it"
        rm -rf "$VENV_DIR"
    fi
    [ -f "$VENV_DIR/bin/activate" ] || "$PRIMUS_PYTHON" -m venv "$VENV_DIR"
    reload_env
    $PIP install --upgrade pip
    # Build front-end tooling (matches the Dockerfile; add uv, used by MaxText).
    $PIP uninstall -y wheel || true
    $PIP install \
        cmake==3.31.6 \
        ninja==1.11.1.3 \
        wheel==0.46.2 \
        packaging==25.0 \
        setuptools==80.10.2 \
        msgpack==1.2.3 \
        urllib3==2.8.0 \
        uv
    rm -rf /root/.cache 2>/dev/null || true
}

stage_rocm() {
    reload_env
    # v26.7: ROCm comes from TheRock pip wheels (same as the JAX image), not a
    # tarball. Device wheels match the host arch detected in env.sh.
    log "Installing ROCm SDK ${THE_ROCK_VERSION} from $ROCM_INDEX_URL (arch: $PYTORCH_ROCM_ARCH)"
    local _arch arch_args=()
    local _arches; IFS=';' read -ra _arches <<< "$PYTORCH_ROCM_ARCH"
    for _arch in "${_arches[@]}"; do
        _arch="${_arch// /}"; [ -z "$_arch" ] && continue
        arch_args+=( "rocm-sdk-device-${_arch}==${THE_ROCK_VERSION}" )
    done
    [ ${#arch_args[@]} -gt 0 ] || die "no GPU arch resolved; export PYTORCH_ROCM_ARCH (e.g. gfx942;gfx950)"

    $PIP install \
        --index-url "$ROCM_INDEX_URL" \
        --pre \
        "rocm==${THE_ROCK_VERSION}" \
        rocm-bootstrap \
        "rocm-sdk-core==${THE_ROCK_VERSION}" \
        "rocm-sdk-devel==${THE_ROCK_VERSION}" \
        "rocm-sdk-libraries==${THE_ROCK_VERSION}" \
        "${arch_args[@]}"
    log "Running rocm-sdk init"
    rocm-sdk init
    # The image's workaround: rocm-sdk-core and rocm-sdk-devel both ship
    # libamd_comgr.so.3, and loading both copies registers LLVM's static
    # constructors twice (SIGABRT). Point the core copy at the devel one.
    local _site
    _site="$(python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')"
    ln -sf "$_site/_rocm_sdk_devel/lib/libamd_comgr.so.3" "$_site/_rocm_sdk_core/lib/libamd_comgr.so.3" \
        || die "could not link libamd_comgr.so.3 into _rocm_sdk_core"
    reload_env
    [ -n "${ROCM_PATH:-}" ] || die "ROCM_PATH not resolved after rocm-sdk init"
    log "ROCM_PATH=$ROCM_PATH"
    ( "$ROCM_PATH/bin/hipcc" --version || hipcc --version ) 2>/dev/null || log "hipcc not found yet; re-source env.sh"
}

# bazelisk into PRIMUS_JAX_BASE/bin (used by the jax and tf_source builds).
ensure_bazelisk() {
    local bz="$PRIMUS_JAX_BASE/bin/bazel"
    mkdir -p "$PRIMUS_JAX_BASE/bin"
    if [ ! -x "$bz" ]; then
        log "Fetching bazelisk $BAZELISK_VERSION -> $bz"
        wget -O "$bz" "https://github.com/bazelbuild/bazelisk/releases/download/${BAZELISK_VERSION}/bazelisk-linux-amd64" \
            || die "bazelisk download failed"
        chmod +x "$bz"
    fi
    export PATH="$PRIMUS_JAX_BASE/bin:$PATH"
}

stage_jax() {
    reload_env
    log "Installing JAX ${JAX_VERSION} + ROCm PJRT/plugin ${JAX_ROCM_VERSION} (rocm10 wheels, built from source)"
    # Note: JAX and related libraries need to be installed BEFORE TE and AFTER
    # MaxText (whose setup.sh pulls in a stock jax/tensorflow we override here).
    # jax/jaxlib come from PyPI; the jax_rocm10_* plugin pair is built from
    # ROCm/jax + ROCm/xla as in the image's jax_builder stage. The wheels are kept
    # in PRIMUS_JAX_BASE/wheels/jax, so re-running this stage reinstalls them
    # without rebuilding (delete that directory to force a rebuild).
    local wheels="$PRIMUS_JAX_BASE/wheels/jax"
    if ls "$wheels"/jax_rocm*_pjrt-*.whl "$wheels"/jax_rocm*_plugin-*.whl >/dev/null 2>&1; then
        log "Reusing the jax_rocm10_* wheels in $wheels"
    else
        build_jax_rocm_wheels "$wheels"
    fi
    # Not a check the image makes, so it only warns: the wheels should carry
    # the version the image's do.
    ls "$wheels"/jax_rocm*_pjrt-"${JAX_ROCM_VERSION}"-*.whl "$wheels"/jax_rocm*_plugin-"${JAX_ROCM_VERSION}"-*.whl >/dev/null 2>&1 \
        || log "WARNING: the jax_rocm10_* wheels in $wheels are not versioned ${JAX_ROCM_VERSION} (the image's are)"
    $PIP install "jax==${JAX_VERSION}" "jaxlib==${JAX_VERSION}" scipy==1.16
    $PIP install "$wheels"/jax_rocm*_pjrt-*.whl "$wheels"/jax_rocm*_plugin-*.whl \
        || die "installing the built jax_rocm10_* wheels failed"
    python -c "import jax; print('jax', jax.__version__); print('devices:', jax.devices())" || \
        log "WARNING: jax.devices() failed (expected if no GPU is visible on this build host)"
}

# The image's jax_builder stage: ROCm/jax and ROCm/xla at the pinned commits,
# JAX's wsl_vmm_large_allocations.patch on XLA, and ROCm/jax's release-wheel
# flags with the XLA override pointing at that checkout. HEAVY: an XLA build.
build_jax_rocm_wheels() {  # build_jax_rocm_wheels <outdir>
    local out="$1" pyver
    ensure_bazelisk
    pyver="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    log "Building jax-rocm-plugin + jax-rocm-pjrt from ROCm/jax @ $JAX_COMMIT, ROCm/xla @ $XLA_COMMIT (Python $pyver)"
    rm -rf "${SRC_DIR:?}/jax" "${SRC_DIR:?}/xla"
    { git init -q "$SRC_DIR/jax" \
        && git -C "$SRC_DIR/jax" fetch -q --depth 1 "$JAX_REPO" "$JAX_COMMIT" \
        && git -C "$SRC_DIR/jax" checkout -q FETCH_HEAD; } \
        || die "fetching ROCm/jax $JAX_COMMIT failed"
    { git init -q "$SRC_DIR/xla" \
        && git -C "$SRC_DIR/xla" fetch -q --depth 1 "$XLA_REPO" "$XLA_COMMIT" \
        && git -C "$SRC_DIR/xla" checkout -q FETCH_HEAD; } \
        || die "fetching ROCm/xla $XLA_COMMIT failed"
    # The image's own check: the XLA built must be the one JAX's MODULE.bazel pins.
    grep -q "$XLA_COMMIT" "$SRC_DIR/jax/MODULE.bazel" \
        || die "XLA_COMMIT $XLA_COMMIT is not the XLA pin in $JAX_COMMIT MODULE.bazel"
    git -C "$SRC_DIR/xla" apply "$SRC_DIR/jax/third_party/xla/wsl_vmm_large_allocations.patch" \
        || die "applying wsl_vmm_large_allocations.patch to XLA failed"
    rm -rf "$out"; mkdir -p "$out"
    # Keep bazel's (large) output tree off the tiny home quota.
    ( cd "$SRC_DIR/jax" \
        && python build/build.py build \
            --wheels=jax-rocm-plugin,jax-rocm-pjrt \
            --python_version="$pyver" \
            --bazel_startup_options=--output_user_root="$SRC_DIR/bazel-jax" \
            --bazel_startup_options=--bazelrc=build/rocm/rocm.bazelrc \
            --bazel_options=--config=rocm_release_wheel \
            --bazel_options=--repo_env=ROCM_PATH="$(rocm-sdk path --root)" \
            --bazel_options=--repo_env=ML_WHEEL_TYPE=release \
            --bazel_options=--repo_env=ML_WHEEL_VERSION_SUFFIX=+rocm"${THE_ROCK_VERSION}" \
            --bazel_options=--//jaxlib/tools:jaxlib_git_hash="$(git rev-parse HEAD)" \
            --bazel_options=--override_repository=xla="$SRC_DIR/xla" \
            --bazel_options=--override_module=xla="$SRC_DIR/xla" \
            --verbose \
            --output_path="$out" ) || die "jax-rocm-plugin / jax-rocm-pjrt build failed"
    ls -l "$out"
    # bazel marks its external trees read-only; see stage_tf_source.
    chmod -R u+w "$SRC_DIR/bazel-jax" 2>/dev/null || true
    rm -rf "$SRC_DIR/jax" "$SRC_DIR/xla" "$SRC_DIR/bazel-jax" 2>/dev/null || true
}

stage_te() {
    reload_env
    # The native TE package is a manylinux_2_28 wheel, so it loads on Ubuntu
    # 22.04 (glibc 2.35) as well as 24.04. Only genuinely older hosts fall back to
    # the from-source build, which links against the host glibc.
    if ! _glibc_ge_te_min; then
        log "host glibc < 2.$TE_WHEEL_MIN_GLIBC_MINOR (prebuilt TE needs >= 2.$TE_WHEEL_MIN_GLIBC_MINOR): building TransformerEngine from source instead (te_source)"
        stage_te_source
        return
    fi
    log "Installing TransformerEngine (JAX) ${TE_VERSION} (prebuilt ROCm wheel)"
    $PIP install \
        pybind11==3.0.4 \
        importlib-metadata==8.7.1 \
        pydantic==2.13.4 \
        flax==0.12.10
    # Drop the `transformer_engine` meta package an older (v26.7) install left
    # behind; the image has not shipped it since v26.8.
    $PIP uninstall -y transformer_engine >/dev/null 2>&1 || true
    $PIP install \
        --index-url "${TE_INDEX_URL}/" \
        --pre \
        --no-build-isolation \
        "transformer_engine_rocm_jax==${TE_VERSION}" \
        "transformer-engine-rocm10==${TE_VERSION}"
    patch_te_rocm10_core

    # Verify the prebuilt wheel actually loads NOW — otherwise training dies
    # later with a silent exit (the launcher swallows the OSError).
    log "Verifying TransformerEngine loads"
    if ! python -c "import transformer_engine.jax" 2>/tmp/te_import_err; then
        cat /tmp/te_import_err >&2 || true
        if grep -q "GLIBC_2" /tmp/te_import_err 2>/dev/null; then
            die "TransformerEngine failed to import: your host glibc ($(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$')) is older than the prebuilt wheel requires (manylinux_2_28, i.e. glibc>=2.28). Build TransformerEngine from source instead: bash setup.sh te_source (see docs Section 3.7). glibc cannot be side-loaded via LD_LIBRARY_PATH."
        fi
        die "TransformerEngine failed to import (see error above). See docs Section 3.7."
    fi
    log "TransformerEngine import OK"
    python - <<'PY' || true
import glob, os, sysconfig
for base in {sysconfig.get_paths()[k] for k in ("purelib", "platlib")}:
    p = os.path.join(base, "flaxlib_src")
    if os.path.isdir(p):
        import shutil; shutil.rmtree(p)
        print("removed", p)
PY
}

# TE locates its native core by distribution name. Dockerfile.jax-v26.11 seds
# `transformer-engine-rocm10` into that list; wheels since 2.18.0.dev0 already
# carry it (the image then lists it twice), so only patch when missing.
patch_te_rocm10_core() {
    local f
    f="$(python - <<'PY'
import os, sysconfig
for base in {sysconfig.get_paths()[k] for k in ("purelib", "platlib")}:
    p = os.path.join(base, "transformer_engine", "common", "__init__.py")
    if os.path.exists(p):
        print(p)
        break
PY
)"
    [ -n "$f" ] || die "transformer_engine/common/__init__.py not found after the TE install"
    if grep -qE 'te_core_packages = .*"transformer-engine-rocm10"' "$f"; then
        log "TE already lists transformer-engine-rocm10 as a core package"
        return 0
    fi
    sed -i 's|"transformer-engine-rocm7"|"transformer-engine-rocm7", "transformer-engine-rocm10"|' "$f"
    grep -qE 'te_core_packages = .*"transformer-engine-rocm10"' "$f" \
        || die "could not add transformer-engine-rocm10 to TE's core package list in $f"
    log "Patched $f to recognise transformer-engine-rocm10"
}

stage_te_source() {
    reload_env
    export PRIMUS_JAX_KEEP_ROCM_LD=1
    reload_env
    # Build TransformerEngine (JAX) from source, linking against the HOST glibc.
    # Use this instead of `te` on hosts whose glibc is older than the prebuilt
    # wheel needs (< 2.28). NOTE: this is a heavy build (CK
    # fused-attention kernels for your arch) — expect ~30-60 min.
    log "Building TransformerEngine (JAX) from source @ $TE_SOURCE_COMMIT"
    # TE 2.17 HipKittens grouped MXFP8 GEMM is compiled only when both gfx942
    # and gfx950 appear in CMAKE_HIP_ARCHITECTURES. A gfx942-only configure
    # still defines USE_HIPKITTENS_GEMM and then fails to find
    # kittens_grouped_mxfp8_gemm (CDNA4). The image builds both archs.
    $PIP install pybind11==3.0.4 importlib-metadata==8.7.1 pydantic==2.13.4 flax==0.12.10
    # Remove ALL prebuilt/stale TE variants so TE's install sanity-check sees a
    # single, self-consistent from-source package.
    $PIP uninstall -y transformer_engine transformer-engine transformer_engine_rocm7 \
        transformer_engine_rocm10 transformer_engine_rocm_jax transformer_engine_jax 2>/dev/null || true
    fresh_clone "$TE_REPO" TransformerEngine --recursive
    ( cd "$SRC_DIR/TransformerEngine" \
        && git checkout "$TE_SOURCE_COMMIT" \
        && git submodule update --init --recursive \
        && USE_ROCM=1 NVTE_FRAMEWORK=jax NVTE_USE_ROCM=1 \
           HIP_PATH="$ROCM_PATH" \
           NVTE_ROCM_ARCH="gfx942;gfx950" \
           CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS" \
           PYTHONPATH="$SRC_DIR/TransformerEngine/3rdparty/hipify_torch:${PYTHONPATH:-}" \
           python3 setup.py bdist_wheel \
        && $PIP install --no-deps --force-reinstall dist/*.whl ) || die "TransformerEngine source build failed"
    log "Verifying TransformerEngine (from source) loads"
    python -c "import transformer_engine.jax" || die "TransformerEngine (source) import failed"
    log "TransformerEngine (source) import OK"
    rm -rf "$SRC_DIR/TransformerEngine"
    unset PRIMUS_JAX_KEEP_ROCM_LD
    reload_env
}

stage_maxtext() {
    reload_env
    log "Installing MaxText @ $MAXTEXT_COMMIT (kept in $MAXTEXT_DIR)"
    rm -rf "$MAXTEXT_DIR"
    git clone "$MAXTEXT_REPO" "$MAXTEXT_DIR" || die "MaxText clone failed"
    # As in the image: fetch the exact commit (rocm-main is force-pushed, so a
    # clone may not contain it); no fallback if it is gone.
    ( cd "$MAXTEXT_DIR" && git fetch origin "$MAXTEXT_COMMIT" && git checkout "$MAXTEXT_COMMIT" ) \
        || die "MaxText checkout of $MAXTEXT_COMMIT failed"

    # Replicate the Python portion of MaxText's src/dependencies/scripts/setup.sh
    # for MODE=stable, WORKFLOW=pre-training, TF=true (what the image runs).
    # The apt/gcsfuse and interactive-venv steps of that script are skipped:
    # system packages are a one-time root action (see the guide's Section 2)
    # and the venv already exists here. release/v26.8 made the TensorFlow,
    # TFDS, seqio and JetStream extras opt-in (TF=true, i.e. --with-tf); the
    # image passes it, so this does too.
    local req="src/dependencies/requirements/generated_requirements/${MAXTEXT_DEVICE}-requirements.txt"
    [ -f "$MAXTEXT_DIR/$req" ] || die "MaxText requirements not found: $MAXTEXT_DIR/$req"
    ( cd "$MAXTEXT_DIR" \
        && $PIP install -U setuptools wheel uv \
        && $UVPIP install --resolution=lowest -r "$req" \
        && python -m src.dependencies.scripts.install_pre_train_extra_deps --with-tf \
        && $UVPIP install --no-deps -e . ) || die "MaxText dependency install failed"
}

stage_tf_cpu_fix() {
    reload_env
    # Fix: TF 2.20 sets RTLD_GLOBAL which exposes its bundled CUDA-targeting NCCL
    # symbols globally, causing XLA's ncclCommInitRankConfig to resolve to TF's
    # NCCL instead of the system ROCm RCCL. tensorflow-cpu has no bundled NCCL.
    local tfver
    tfver="$($PIP show tensorflow 2>/dev/null | awk '/^Version:/{print $2}')"
    if [ -z "$tfver" ]; then
        log "tensorflow not installed; skipping tensorflow-cpu override (run 'maxtext' stage first)"
        return 0
    fi
    log "Overriding tensorflow with tensorflow-cpu==$tfver (--no-deps) to avoid NCCL symbol clash"
    $PIP install --no-deps "tensorflow-cpu==${tfver}"
}

stage_tf_source() {
    reload_env
    # v26.5: build tensorflow-cpu 2.21 from ROCm's fork (bazel). The stock PyPI
    # TF wheel bundles an LLVM whose symbols collide with ROCm's libLLVM in Grain
    # "spawn" workers -> SIGSEGV on `import tensorflow` after `import jax`. A CPU
    # build has correct symbol visibility and no bundled NCCL. HEAVY: ~30-60 min.
    # Needs a host clang/lld (clang-18) and unzip/zip — see the guide's Section 2.
    # Idempotent: if the CPU build is already installed, skip the ~30-60 min
    # bazel rebuild (pip uninstall tensorflow-cpu first to force a rebuild).
    if $PIP show tensorflow-cpu >/dev/null 2>&1; then
        log "tensorflow-cpu already installed ($($PIP show tensorflow-cpu 2>/dev/null | awk '/^Version:/{print $2}')); skipping source build"
        return 0
    fi
    log "Building tensorflow-cpu ($TF_BRANCH) from source with bazel (~30-60 min)"
    local bz="$PRIMUS_JAX_BASE/bin/bazel"
    ensure_bazelisk
    fresh_clone "$TF_REPO" tensorflow-upstream --depth 1 --branch "$TF_BRANCH"
    # The image's own check: TF must still pin the LLVM archive it was built with.
    grep -q "$TF_LLVM_SHA256" "$SRC_DIR/tensorflow-upstream/third_party/xla/third_party/llvm/workspace.bzl" \
        || die "$TF_BRANCH no longer pins the LLVM archive sha256 $TF_LLVM_SHA256 that Dockerfile.jax-v26.11 checks"
    local distdir="$SRC_DIR/bazel_distdir"
    fetch_tf_llvm_archive "$SRC_DIR/tensorflow-upstream" "$distdir"
    # Build the wheel for the venv's ACTUAL Python (the reference image uses 3.12;
    # deriving the version keeps the recipe working on hosts whose interpreter is
    # 3.13). A cp312 wheel will not install into a cp313 venv and vice versa.
    local pyver pytag
    pyver="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    pytag="cp${pyver//./}"   # 3.12 -> cp312, 3.13 -> cp313
    # Keep bazel's (large) output tree off the tiny home quota.
    ( cd "$SRC_DIR/tensorflow-upstream" \
        && "$bz" --output_user_root="$SRC_DIR/bazel" build //tensorflow/tools/pip_package:wheel \
            --distdir="$distdir" \
            --repo_env=WHEEL_NAME=tensorflow_cpu \
            --repo_env=HERMETIC_PYTHON_VERSION="$pyver" ) || die "TensorFlow bazel build failed"
    $PIP uninstall -y tensorflow tensorflow-cpu tensorflow_cpu || true
    $PIP install --no-deps "$SRC_DIR"/tensorflow-upstream/bazel-bin/tensorflow/tools/pip_package/wheel_house/tensorflow_cpu-*-"${pytag}"-"${pytag}"-linux_x86_64.whl \
        || die "TensorFlow wheel install failed"
    python -c "import tensorflow as tf; print('tensorflow', tf.__version__)" || log "WARNING: tensorflow import failed"
    # bazel marks its external/downloaded trees read-only (dirs lose the write
    # bit), so a plain `rm -rf` fails with "Permission denied". Make them
    # writable first, and never let cleanup abort the install (TF is already
    # built + installed at this point).
    chmod -R u+w "$SRC_DIR/tensorflow-upstream" "$SRC_DIR/bazel" 2>/dev/null || true
    rm -rf "$SRC_DIR/tensorflow-upstream" "$SRC_DIR/bazel" "$distdir" 2>/dev/null || true
}

# TF pins the LLVM source archive by sha256, but its mirror.tensorflow.org copy
# is gone (404) and GitHub generates the .tar.gz on the fly, with a gzip stream
# that is not stable: the same commit has come back under two different hashes.
# The image feeds Bazel a frozen copy through --distdir. Do the same: fetch from
# GitHub and, when the bytes differ, re-gzip the (identical) tar the ways git
# archive does until one matches the pinned hash; or take a known-good copy from
# PRIMUS_TF_LLVM_ARCHIVE. If neither works, build the archive from the pinned
# LLVM commit (git_archive_tf_llvm below). The archive is always pinned: by
# TF's sha256, or by the commit id.
fetch_tf_llvm_archive() {  # fetch_tf_llvm_archive <tf_src> <distdir>
    local bzl="$1/third_party/xla/third_party/llvm/workspace.bzl"
    local distdir="$2" commit sha target attempt regzipped=0
    commit="$(sed -n 's/^ *LLVM_COMMIT = "\([0-9a-f]*\)".*/\1/p' "$bzl")"
    sha="$(sed -n 's/^ *LLVM_SHA256 = "\([0-9a-f]*\)".*/\1/p' "$bzl")"
    if [ -z "$commit" ] || [ -z "$sha" ]; then
        die "could not read LLVM_COMMIT/LLVM_SHA256 from $bzl"
    fi
    mkdir -p "$distdir"
    target="$distdir/$commit.tar.gz"
    if [ -n "${PRIMUS_TF_LLVM_ARCHIVE:-}" ]; then
        cp "$PRIMUS_TF_LLVM_ARCHIVE" "$target" || die "cannot copy PRIMUS_TF_LLVM_ARCHIVE=$PRIMUS_TF_LLVM_ARCHIVE"
        echo "$sha  $target" | sha256sum -c --status \
            || die "PRIMUS_TF_LLVM_ARCHIVE does not match the sha256 TensorFlow pins ($sha)"
        log "Using LLVM $commit archive from PRIMUS_TF_LLVM_ARCHIVE"
        return 0
    fi
    for attempt in 1 2 3 4 5 6; do
        log "Fetching LLVM $commit archive for bazel --distdir (attempt $attempt)"
        if ! curl -fsSL --retry 3 -o "$target" "https://github.com/llvm/llvm-project/archive/$commit.tar.gz"; then
            log "LLVM archive download failed, retrying"
            sleep 30
            continue
        fi
        echo "$sha  $target" | sha256sum -c --status && return 0
        # The tar is the same in every variant, so re-gzipping once is enough.
        if [ "$regzipped" = 0 ]; then
            regzipped=1
            log "LLVM archive hash differs from the pinned $sha; re-gzipping the tar as git archive does"
            regzip_tf_llvm_archive "$target" "$sha" && return 0
        fi
        log "LLVM archive hash differs from the pinned $sha; GitHub regenerated it, retrying"
        sleep 30
    done
    git_archive_tf_llvm "$bzl" "$commit" "$sha" "$target" && return 0
    die "Neither GitHub's LLVM $commit archive, a re-gzipped copy, nor one built from the commit could be used.
  Export PRIMUS_TF_LLVM_ARCHIVE=/path/to/$commit.tar.gz pointing at a copy that
  matches $sha, re-run 'bash setup.sh tf_source', or use the lighter tf_cpu_fix stage."
}

# Last resort, for a pinned archive no public source still serves (v26.9: the
# image takes its copy from a private mirror, and no gzip of GitHub's tar
# matches). Fetch the LLVM commit itself -- git verifies the objects against the
# commit id, so the content stays pinned -- `git archive` it under the prefix
# TF strips, and re-pin LLVM_SHA256 in the TF checkout to that archive. Only
# the gzip bytes are new; the substitution is logged with both hashes.
git_archive_tf_llvm() {  # git_archive_tf_llvm <bzl> <commit> <sha> <archive>
    local bzl="$1" commit="$2" sha="$3" archive="$4" repo="$SRC_DIR/llvm-project" newsha
    log "No GitHub archive matches $sha; building the LLVM $commit archive from the commit with git archive"
    rm -rf "$repo"
    if ! { git init -q "$repo" \
        && git -C "$repo" fetch -q --depth 1 https://github.com/llvm/llvm-project.git "$commit" \
        && [ "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$commit" ] \
        && git -C "$repo" archive --format=tar --prefix="llvm-project-$commit/" "$commit" \
            | gzip -n > "$archive"; }; then
        rm -rf "$repo"
        return 1
    fi
    rm -rf "$repo"
    newsha="$(sha256sum "$archive" | cut -d' ' -f1)"
    [ -n "$newsha" ] || return 1
    sed -i "s/^\( *LLVM_SHA256 = \"\)$sha\"/\1$newsha\"/" "$bzl"
    grep -q "LLVM_SHA256 = \"$newsha\"" "$bzl" || return 1
    log "LLVM $commit archive built from the commit; LLVM_SHA256 re-pinned $sha -> $newsha in $bzl"
}

# GitHub's archives come from `git archive`, gzipped either by an external
# `gzip -cn` or by git's built-in zlib gzip; the tar inside is the same. Rebuild
# both streams from the downloaded tar and keep the one with the pinned hash.
regzip_tf_llvm_archive() {  # regzip_tf_llvm_archive <archive> <sha>
    local archive="$1" sha="$2" tar="$1.tar" cand="$1.cand" level
    gzip -dc "$archive" > "$tar" || { rm -f "$tar"; return 1; }
    for level in 6 9; do
        if gzip -cn -"$level" < "$tar" > "$cand" \
            && echo "$sha  $cand" | sha256sum -c --status; then
            mv "$cand" "$archive"; rm -f "$tar"
            log "Re-gzipped LLVM archive (gzip -n -$level) matches $sha"
            return 0
        fi
    done
    # wbits=31: zlib's own gzip wrapper (mtime 0, no name), as git's built-in gzip.
    local zgz='import sys, zlib
z = zlib.compressobj(int(sys.argv[3]), zlib.DEFLATED, 31)
with open(sys.argv[1], "rb") as src, open(sys.argv[2], "wb") as dst:
    for chunk in iter(lambda: src.read(1 << 20), b""):
        dst.write(z.compress(chunk))
    dst.write(z.flush())'
    for level in 6 9; do
        if python -c "$zgz" "$tar" "$cand" "$level" \
            && echo "$sha  $cand" | sha256sum -c --status; then
            mv "$cand" "$archive"; rm -f "$tar"
            log "Re-gzipped LLVM archive (zlib -$level) matches $sha"
            return 0
        fi
    done
    rm -f "$tar" "$cand"
    return 1
}

stage_rccl() {
    reload_env
    export PRIMUS_JAX_KEEP_ROCM_LD=1
    reload_env
    # Optional since v26.7, which takes RCCL straight from the pip ROCm SDK --
    # the published image no longer overrides it, so the default stage list does
    # not run this. Kept for reproducing v26.6, or for hosts that need the
    # rocm-systems net-ib fix (ROCM-27881).
    #
    # Builds RCCL from source (rocm-systems) and drops the libraries into
    # the pip ROCm tree so JAX/XLA's collectives use it. Requires hipcc from
    # rocm-sdk-devel -> run AFTER the `rocm` stage. Existing librccl* entries
    # are symlinks from rocm-sdk-libraries; rm them first (a bare cp onto a
    # symlink hits ELOOP).
    [ -n "${ROCM_PATH:-}" ] || die "ROCM_PATH not set; run the 'rocm' stage first"
    log "Building RCCL from source @ $RCCL_COMMIT -> $ROCM_PATH/lib"
    fresh_clone "$RCCL_REPO" rocm-systems
    ( cd "$SRC_DIR/rocm-systems" \
        && git checkout "$RCCL_COMMIT" \
        && cd projects/rccl \
        && ./install.sh -l --prefix build/ --amdgpu_targets="$PYTORCH_ROCM_ARCH" \
        && rm -f "$ROCM_PATH"/lib/librccl* \
        && cp -r build/release/librccl* "$ROCM_PATH/lib/" ) || die "RCCL build failed"
    rm -rf "$SRC_DIR/rocm-systems"
    unset PRIMUS_JAX_KEEP_ROCM_LD
    reload_env
}

stage_primus() {
    reload_env
    log "Installing Primus @ $PRIMUS_COMMIT (kept in $WORKSPACE_DIR/Primus)"
    rm -rf "$WORKSPACE_DIR/Primus"
    git clone --recurse-submodules "$PRIMUS_REPO" "$WORKSPACE_DIR/Primus" || die "Primus clone failed"
    ( cd "$WORKSPACE_DIR/Primus" \
        && git fetch origin "$PRIMUS_COMMIT" \
        && git checkout "$PRIMUS_COMMIT" \
        && git submodule update --init third_party/maxtext/ ) || die "Primus checkout failed"
    # Primus' (torch-oriented) requirements.txt is not installed; the JAX runtime
    # deps live in requirements-jax.txt (the `jaxreqs` stage). As in the image,
    # stale dataclasses backports, which conflict on modern Python, are removed.
    $PIP uninstall -y dataclasses dataclasses_json || true
}

stage_ucx() {
    reload_env
    # As in the image: UCX from the release tarball, built against the in-venv
    # ROCm, installed under PRIMUS_JAX_BASE (UCX_INSTALL_DIR, from env.sh).
    if [ -x "$UCX_INSTALL_DIR/bin/ucx_info" ]; then
        log "UCX already installed in $UCX_INSTALL_DIR; skipping (remove it to rebuild)"
        return 0
    fi
    [ -n "${ROCM_PATH:-}" ] || die "ROCM_PATH not set; run the 'rocm' stage first"
    log "Building UCX ${UCX_VERSION} -> $UCX_INSTALL_DIR"
    local src="$SRC_DIR/ucx-${UCX_VERSION}"
    rm -rf "$src"; mkdir -p "$src"
    ( cd "$SRC_DIR" \
        && wget -O "ucx-${UCX_VERSION}.tar.gz" "https://github.com/openucx/ucx/releases/download/v${UCX_VERSION}/ucx-${UCX_VERSION}.tar.gz" \
        && tar -zxf "ucx-${UCX_VERSION}.tar.gz" -C "$src" --strip-components=1 \
        && mkdir -p "$src/build" && cd "$src/build" \
        && ../configure --prefix="$UCX_INSTALL_DIR" --with-rocm="$ROCM_PATH" \
        && make -j 16 \
        && make install ) || die "UCX build failed"
    rm -rf "$src" "$SRC_DIR/ucx-${UCX_VERSION}.tar.gz"
}

stage_openmpi() {
    reload_env
    # As in the image: OpenMPI from the release tarball with UCX, installed under
    # PRIMUS_JAX_BASE (MPI_HOME, from env.sh). The turbo stage builds rocSHMEM
    # against it.
    if [ -x "$MPI_HOME/bin/mpicc" ]; then
        log "OpenMPI already installed in $MPI_HOME; skipping (remove it to rebuild)"
        return 0
    fi
    [ -x "$UCX_INSTALL_DIR/bin/ucx_info" ] || die "UCX not found in $UCX_INSTALL_DIR; run the 'ucx' stage first"
    log "Building OpenMPI ${MPI_VERSION} -> $MPI_HOME"
    local src="$SRC_DIR/ompi-${MPI_VERSION}"
    rm -rf "$src"; mkdir -p "$src"
    ( cd "$SRC_DIR" \
        && wget -O "openmpi-${MPI_VERSION}.tar.gz" "https://download.open-mpi.org/release/open-mpi/v$(echo "${MPI_VERSION}" | cut -d. -f1-2)/openmpi-${MPI_VERSION}.tar.gz" \
        && tar -zxf "openmpi-${MPI_VERSION}.tar.gz" -C "$src" --strip-components=1 \
        && mkdir -p "$src/build" && cd "$src/build" \
        && ../configure --prefix="$MPI_HOME" --with-ucx="$UCX_INSTALL_DIR" --disable-oshmem --disable-mpi-fortran \
        && make -j 16 \
        && make install ) || die "OpenMPI build failed"
    rm -rf "$src" "$SRC_DIR/openmpi-${MPI_VERSION}.tar.gz"
}

stage_turbo() {
    reload_env
    # As in the image: Primus-Turbo's JAX extension for gfx942 and gfx950 (one
    # image serves both), with rocSHMEM for internode DeepEP. --no-deps keeps the
    # jax/jaxlib pins; the editable install needs the checkout, so it is kept like
    # Primus. rocSHMEM is compiled in only when Turbo finds librocshmem.a (in
    # rocm-sdk-devel) and MPI_HOME (the openmpi stage); the static library also
    # needs libhsakmt at link time, and the host's rdma-core/libionic libraries
    # (the guide's Section 2.3/2.4) for its GPU-direct backends.
    [ -x "$MPI_HOME/bin/mpicc" ] \
        || log "WARNING: OpenMPI not found in $MPI_HOME (run the 'ucx' and 'openmpi' stages); rocSHMEM will not be compiled in"
    local hsakmt
    hsakmt="$(find "$(python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')" \
        -name 'libhsakmt*.so*' -o -name 'libhsakmt*.a' 2>/dev/null | head -1)" || true
    log "MPI_HOME=${MPI_HOME} libhsakmt=${hsakmt}"
    # The image's own check.
    [ -n "$hsakmt" ] || die "libhsakmt not found in the venv (rocm-sdk wheels); run the 'rocm' stage first"
    log "Installing Primus-Turbo (JAX) @ $PRIMUS_TURBO_COMMIT (kept in $WORKSPACE_DIR/Primus-Turbo)"
    rm -rf "$WORKSPACE_DIR/Primus-Turbo"
    git clone --recurse-submodules "$PRIMUS_TURBO_REPO" "$WORKSPACE_DIR/Primus-Turbo" || die "Primus-Turbo clone failed"
    ( cd "$WORKSPACE_DIR/Primus-Turbo" \
        && git fetch origin "$PRIMUS_TURBO_COMMIT" \
        && git checkout "$PRIMUS_TURBO_COMMIT" \
        && git submodule update --init --recursive \
        && PRIMUS_TURBO_FRAMEWORK=JAX GPU_ARCHS="gfx942;gfx950" MAX_JOBS="$(nproc)" \
           ROCSHMEM_HOME="$ROCM_PATH" MPI_HOME="$MPI_HOME" \
           LDFLAGS="-L$(dirname "$hsakmt") -Wl,-rpath,$(dirname "$hsakmt") -Wl,--no-as-needed -lhsakmt -Wl,--as-needed" \
           $PIP install --no-build-isolation --no-deps -e ".[jax]" ) || die "Primus-Turbo build failed"
    $PIP install --no-deps "flydsl==${FLYDSL_VERSION}"
    # The image's own checks: the JAX extension imports, and rocSHMEM is compiled
    # in unless PRIMUS_TURBO_REQUIRE_ROCSHMEM=0.
    python -c "import primus_turbo.jax.lax as l; print('primus_turbo.jax OK')" \
        || die "primus_turbo.jax failed to import"
    python -c "from primus_turbo.jax._C import deep_ep as d; ok = d.has_rocshmem(); print('primus_turbo rocSHMEM (internode DeepEP):', ok); raise SystemExit(0 if ok or '${PRIMUS_TURBO_REQUIRE_ROCSHMEM}' == '0' else 'rocSHMEM not compiled into Primus-Turbo (set PRIMUS_TURBO_REQUIRE_ROCSHMEM=0 to accept)')" \
        || die "Primus-Turbo was built without rocSHMEM (see above). Check MPI_HOME and the RDMA libraries of the guide's Section 2.3/2.4, or export PRIMUS_TURBO_REQUIRE_ROCSHMEM=0 to accept a build without internode DeepEP."
}

stage_jaxreqs() {
    reload_env
    # Primus' JAX/MaxText runtime deps (normally installed by the Primus
    # MaxText pre-train hook at launch time). Front-load them here.
    local req="$WORKSPACE_DIR/Primus/requirements-jax.txt"
    if [ -f "$req" ]; then
        log "Installing Primus JAX requirements from $req"
        $PIP install -r "$req"
    else
        log "Primus requirements-jax.txt not found (skipping); run 'primus' stage first"
    fi
    # maxtext/Primus pull these in transitively at older, CVE-affected versions.
    # jax/jaxlib are re-pinned as a guardrail, as in the image, so nothing in the
    # requirements above can move them off JAX_VERSION.
    log "Force-upgrading CVE-fix pins from the v26.11 image"
    $PIP install --upgrade \
        pillow==13.0.0 \
        starlette==1.3.1 \
        pyasn1==0.6.5 \
        cryptography==50.0.0 \
        httplib2==0.32.0 \
        aiohttp==3.14.4 \
        urllib3==2.8.0 \
        virtualenv==21.14.13 \
        filelock==4.2.4 \
        black==26.10.1 \
        msgpack==1.2.3 \
        setuptools==80.10.2 \
        flax==0.12.10 \
        keras==3.15.0 \
        nltk==3.10.4 \
        oauthlib==4.0.1 \
        "jax==${JAX_VERSION}" \
        "jaxlib==${JAX_VERSION}"
    python - <<'PY' || true
import os, shutil, sysconfig
for base in {sysconfig.get_paths()[k] for k in ("purelib", "platlib")}:
    p = os.path.join(base, "flaxlib_src")
    if os.path.isdir(p):
        shutil.rmtree(p)
        print("removed", p)
PY
}

stage_manifest() {
    reload_env
    log "Writing manifest to $WORKSPACE_DIR/.manifest"
    mkdir -p "$WORKSPACE_DIR/.manifest"
    env > "$WORKSPACE_DIR/.manifest/env.txt"
    echo "Dockerfile.jax-v26.11" > "$WORKSPACE_DIR/.manifest/derived_from"
    $PIP list > "$WORKSPACE_DIR/.manifest/requirements.txt"
    cp "$SCRIPT_DIR/env.sh" "$WORKSPACE_DIR/.manifest/env.sh"
}

# Order: pip ROCm -> MaxText -> TF-from-source -> JAX (overrides MaxText)
# -> TE -> Primus -> CVE pins -> UCX -> OpenMPI -> Primus-Turbo. JAX/TE stay
# after MaxText so its setup.sh cannot clobber the ROCm plugin / TE wheels; the
# rest is the image's order (Primus-Turbo is built last, against OpenMPI).
DEFAULT_STAGES=(venv rocm maxtext tf_source jax te primus jaxreqs ucx openmpi turbo manifest)

run_stage() { local s="$1"; local fn="stage_$s"; declare -F "$fn" >/dev/null || die "unknown stage: $s"; "$fn"; }

main() {
    if [ "${1:-}" = "--list" ]; then
        echo "default: ${DEFAULT_STAGES[*]}"
        echo "note:     the 'te' stage auto-falls-back to a from-source build on glibc < 2.28 hosts"
        echo "optional: te_source  (force the from-source TransformerEngine build regardless of glibc)"
        echo "optional: tf_cpu_fix (lighter alternative to tf_source: pip tensorflow-cpu instead of the ~30-60 min bazel build)"
        echo "optional: rccl       (v26.6 behaviour: override the SDK's RCCL with a rocm-systems build; the image uses the ROCm SDK copy)"
        exit 0
    fi
    local stages=("$@"); [ ${#stages[@]} -eq 0 ] && stages=("${DEFAULT_STAGES[@]}")
    log "Base dir: $PRIMUS_JAX_BASE | arch: $PYTORCH_ROCM_ARCH | stages: ${stages[*]}"
    df -h "$PRIMUS_JAX_BASE" 2>/dev/null | tail -1 || true
    for s in "${stages[@]}"; do run_stage "$s"; done
    log "DONE. Activate later with:  source $SCRIPT_DIR/env.sh"
}

main "$@"
