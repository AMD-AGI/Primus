#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# K2 v0: THE ONE BUILD COMMAND FILE (written new). Builds the four code objects of this directory ON THE CPU, in
# the kernel language's compile-only mode. Nothing is launched and no tensor's value is read. A run that ends
# with a non-zero status is not a build.
#
# usage:  bash BUILD.sh <out_dir>
#   <out_dir> must not exist or must be empty. By default everything comes from the environment the script runs
#   in (the training image):
#   - the compiler: FlyDSL 0.5 in the interpreter `python3` (override: K2V0_COMPILER_PYTHON=<interpreter>);
#   - the toolchain (clang, llvm-objdump, llvm-readelf, llvm-nm): ROCm's LLVM, the first root with bin/clang of
#     $ROCMLLVM (override), $ROCM_PATH/llvm, $ROCM_PATH/lib/llvm, /opt/rocm/llvm, and the ROCm SDK's
#     _rocm_sdk_devel/lib/llvm in the interpreter's packages. FlyDSL 0.5 links the code objects itself;
#   - the seed: Primus-Turbo commit badfdfae (k2v0_seedload.py): $K2V0_SEED_ROOT, seed/ beside this file, a
#     third_party/primus-turbo-badfdfa directory, or the installed primus_turbo package when it was built from that
#     commit. The two files the build imports are held to their sha256 at that commit.
#
# What it records on its standard output (and in <out_dir>/BUILD_RECORD.txt): the compiler's and the toolchain's
# version lines and how the objects are linked; the no-op runtime library's sha256; per kernel and size the
# object's sha256; the final four objects with their disassembly and notes, each with sha256 and byte count.
#
# The set-up steps beyond a plain compile, each with its reason:
#   (1) NOTHING is linked from the device libraries (the compiler's own bundled copy or ROCm's): build_kernels.py
#       stops if any kernel's IR calls anything but a device intrinsic, and only a call pulls a library in.
#   (2) a NO-OP runtime library (k2v0_noop_runtime.c, 28 versioned symbols): the compiler's launch library binds
#       them when loaded; without them the process ends with a non-zero status after its dumps. This file checks
#       that the launch library asks for no symbol the no-op library lacks.
#   (3) a CPU-only shim for the framework's current-stream query (in build_kernels.py).
set -euo pipefail
ARM=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: BUILD.sh <out_dir>}
PY=${K2V0_COMPILER_PYTHON:-$(command -v python3 || true)}
if [ -z "$PY" ] || ! "$PY" -c 'import flydsl' 2>/dev/null; then
  echo "K2V0_FAIL no interpreter with FlyDSL (set K2V0_COMPILER_PYTHON)"; exit 1
fi
if [ -z "${ROCMLLVM:-}" ]; then
  SDK=$("$PY" -c 'import importlib.util as u; s = u.find_spec("_rocm_sdk_devel"); print(list(s.submodule_search_locations)[0] if s and s.submodule_search_locations else "")' 2>/dev/null || true)
  for c in ${ROCM_PATH:+"$ROCM_PATH/llvm" "$ROCM_PATH/lib/llvm"} /opt/rocm/llvm ${SDK:+"$SDK/lib/llvm"}; do
    [ -x "$c/bin/clang" ] && { ROCMLLVM=$c; break; }
  done
fi
if [ -z "${ROCMLLVM:-}" ] || [ ! -x "$ROCMLLVM/bin/clang" ]; then echo "K2V0_FAIL no ROCm LLVM toolchain (set ROCMLLVM)"; exit 1; fi
export PATH="$ROCMLLVM/bin:$PATH" LD_LIBRARY_PATH="$ROCMLLVM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$OUT"
[ -z "$(ls -A "$OUT")" ] || { echo "K2V0_FAIL the output directory is not empty"; exit 1; }
OUT=$(cd "$OUT" && pwd)
REC="$OUT/BUILD_RECORD.txt"
say() { echo "$@" | tee -a "$REC"; }

say "K2V0_TOOLCHAIN $ROCMLLVM: $(clang --version | head -1)"
say "K2V0_COMPILER_VERSION $("$PY" -c 'from importlib.metadata import version; print(version("flydsl"))') ($PY)"

# set-up (2): the no-op runtime library, and the launch library's runtime symbols against it
mkdir -p "$OUT/stub" "$OUT/build"
clang -shared -fPIC -Wl,--version-script="$ARM/k2v0_noop_runtime.map" -o "$OUT/stub/libamdhip64.so.7" "$ARM/k2v0_noop_runtime.c"
JITLIB=$("$PY" -c 'import flydsl, os; print(os.path.join(os.path.dirname(flydsl.__file__), "_mlir", "_mlir_libs", "libfly_jit_runtime.so"))')
WANTED=$(llvm-nm -D --undefined-only "$JITLIB" | sed -n 's/.* U \(hip[A-Za-z0-9_]*\).*/\1/p' | sort -u)
[ -n "$WANTED" ] || { echo "K2V0_FAIL no runtime symbols read from $JITLIB"; exit 1; }
MISSING=$(comm -23 <(echo "$WANTED") \
                   <(llvm-nm -D --defined-only "$OUT/stub/libamdhip64.so.7" | sed -n 's/.* T \(hip[A-Za-z0-9_]*\).*/\1/p' | sort -u))
[ -z "$MISSING" ] || { echo "K2V0_FAIL the no-op runtime library lacks: ${MISSING//$'\n'/ }"; exit 1; }
say "K2V0_NOOP_RUNTIME sha256=$(sha256sum "$OUT/stub/libamdhip64.so.7" | cut -d' ' -f1)"

export LD_LIBRARY_PATH="$OUT/stub:$LD_LIBRARY_PATH"
export FLYDSL_COMPILE_ONLY=1 FLYDSL_COMPILE_ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950 FLYDSL_DUMP_IR=1 FLYDSL_RUNTIME_ENABLE_CACHE=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

KERNELS="mask fwd delta kvqo"
SIZES="256 8192"
for k in $KERNELS; do
  for s in $SIZES; do
    d="$OUT/build/$k.$s"
    mkdir -p "$d/dump"
    ( cd "$d" && FLYDSL_DUMP_DIR="$d/dump" nice -n 19 "$PY" "$ARM/build_kernels.py" "$k" "$s" "$d" > "$d/log.txt" 2>&1 ) \
      || { echo "K2V0_FAIL $k at $s ended with a non-zero status; see $d/log.txt"; grep "K2V0_FAIL" "$d/log.txt" || true; exit 1; }
    if [ "$k$s" = mask256 ]; then say "$(grep '^K2V0_LINK' "$d/log.txt")"; fi
    say "$(grep '^K2V0_OBJECT' "$d/log.txt")"
    say "$(grep '^K2V0_SEED_MODULES' "$d/log.txt") ($k $s)"
  done
  cmp "$OUT/build/$k.256/k2v0_$k.co" "$OUT/build/$k.8192/k2v0_$k.co" \
    || { echo "K2V0_FAIL $k: the objects built at 256 and at 8192 differ: the sequence length is compiled in"; exit 1; }
  cp "$OUT/build/$k.8192/k2v0_$k.co" "$OUT/k2v0_$k.co"
  # by the bare file name, from inside the directory: the tools print the name they were given, and a path
  # there would make the disassembly's bytes depend on where the build ran
  ( cd "$OUT" && llvm-objdump -d --mcpu=gfx950 "k2v0_$k.co" > "k2v0_$k.dis" && llvm-readelf --notes "k2v0_$k.co" > "k2v0_$k.notes" )
done
( cd "$OUT" && for k in $KERNELS; do for e in co dis notes; do
    echo "K2V0_OUTPUT k2v0_$k.$e sha256=$(sha256sum "k2v0_$k.$e" | cut -d' ' -f1) bytes=$(stat -c %s "k2v0_$k.$e")"; done; done ) | tee -a "$REC"
say "K2V0_BUILD_OK four objects, each byte-equal at 256 and 8192"
# the wrapper's launch layout (k2v0_abi.py) against each object's own notes
"$PY" -I -B "$ARM/check_abi.py" "$OUT" | tee -a "$REC"
say "K2V0_ABI_OK"
