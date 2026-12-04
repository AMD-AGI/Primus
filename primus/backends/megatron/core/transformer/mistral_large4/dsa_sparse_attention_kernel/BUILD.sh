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
# usage:  K2V0_COMPILER_PYTHON=<the interpreter of the environment that holds the compiler>  bash BUILD.sh <out_dir>
#   <out_dir> must not exist or must be empty. The toolchain (clang, ld.lld, llvm-objdump, llvm-readelf) is taken
#   from $ROCMLLVM (set it to the ROCm LLVM root), else from the first line of a local configuration file (below).
#   It reads ONLY this directory and the six byte-equal copies of the Primus-Turbo source files it adapts
#   (commit d7ae81a), found in seed/ beside this file or in a third_party/ directory (k2v0_seedload.py).
#
# What it records on its standard output (and in <out_dir>/BUILD_RECORD.txt): the compiler's and the toolchain's
# version lines; the no-op runtime library's sha256; per kernel and size the object's sha256; the final four
# objects with their disassembly and notes, each with sha256 and byte count.
#
# The set-up steps beyond a plain compile, each with its reason:
#   (1) an EMPTY directory <out_dir>/rocm/amdgcn/bitcode: the compiler refuses to start its binary stage when the
#       toolchain root it is pointed at has no such directory. NOTHING is linked from it: this file checks it is
#       still empty at the end, and build_kernels.py stops if any kernel's IR calls anything but a device intrinsic.
#   (2) a NO-OP runtime library (k2v0_noop_runtime.c, 22 versioned symbols): the compiler's launch library binds
#       them when loaded; without them the process ends with status 127 after its dumps.
#   (3) a CPU-only shim for the framework's current-stream query (in build_kernels.py).
set -euo pipefail
ARM=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: BUILD.sh <out_dir>}
: "${K2V0_COMPILER_PYTHON:?set K2V0_COMPILER_PYTHON to the interpreter of the environment that holds the compiler}"
# the toolchain root that holds bin/clang (ROCm's LLVM, e.g. ${ROCM_PATH:-/opt/rocm}/llvm)
ROCMLLVM=${ROCMLLVM:-${ROCM_PATH:-/opt/rocm}/llvm}
[ -x "$ROCMLLVM/bin/clang" ] || { echo "K2V0_FAIL no toolchain"; exit 1; }
export PATH="$ROCMLLVM/bin:$PATH" LD_LIBRARY_PATH="$ROCMLLVM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$OUT"
[ -z "$(ls -A "$OUT")" ] || { echo "K2V0_FAIL the output directory is not empty"; exit 1; }
OUT=$(cd "$OUT" && pwd)
REC="$OUT/BUILD_RECORD.txt"
say() { echo "$@" | tee -a "$REC"; }

say "K2V0_TOOLCHAIN $(clang --version | head -1)"
say "K2V0_COMPILER_VERSION $("$K2V0_COMPILER_PYTHON" -c 'from importlib.metadata import version; print(version("flydsl"))')"

# set-up (1): the toolchain root the compiler is pointed at, with the empty bitcode directory
mkdir -p "$OUT/rocm/amdgcn/bitcode" "$OUT/stub" "$OUT/build"
ln -s "$ROCMLLVM" "$OUT/rocm/llvm"
# set-up (2): the no-op runtime library
clang -shared -fPIC -Wl,--version-script="$ARM/k2v0_noop_runtime.map" -o "$OUT/stub/libamdhip64.so.7" "$ARM/k2v0_noop_runtime.c"
say "K2V0_NOOP_RUNTIME sha256=$(sha256sum "$OUT/stub/libamdhip64.so.7" | cut -d' ' -f1)"

export ROCM_PATH="$OUT/rocm" LD_LIBRARY_PATH="$OUT/stub:$LD_LIBRARY_PATH"
export FLYDSL_COMPILE_ONLY=1 FLYDSL_COMPILE_ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950 FLYDSL_DUMP_IR=1 FLYDSL_RUNTIME_ENABLE_CACHE=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

KERNELS="mask fwd delta kvqo"
SIZES="256 8192"
for k in $KERNELS; do
  for s in $SIZES; do
    d="$OUT/build/$k.$s"
    mkdir -p "$d/dump"
    ( cd "$d" && FLYDSL_DUMP_DIR="$d/dump" nice -n 19 "$K2V0_COMPILER_PYTHON" "$ARM/build_kernels.py" "$k" "$s" "$d" > "$d/log.txt" 2>&1 ) \
      || { echo "K2V0_FAIL $k at $s ended with a non-zero status; see $d/log.txt"; grep "K2V0_FAIL" "$d/log.txt" || true; exit 1; }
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
[ -z "$(ls -A "$OUT/rocm/amdgcn/bitcode")" ] || { echo "K2V0_FAIL the bitcode directory is not empty"; exit 1; }
( cd "$OUT" && for k in $KERNELS; do for e in co dis notes; do
    echo "K2V0_OUTPUT k2v0_$k.$e sha256=$(sha256sum "k2v0_$k.$e" | cut -d' ' -f1) bytes=$(stat -c %s "k2v0_$k.$e")"; done; done ) | tee -a "$REC"
say "K2V0_BUILD_OK four objects, each byte-equal at 256 and 8192"
# the wrapper's launch layout (k2v0_abi.py) against each object's own notes
"$K2V0_COMPILER_PYTHON" -I -B "$ARM/check_abi.py" "$OUT" | tee -a "$REC"
say "K2V0_ABI_OK"
