#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# Tests for the xAttention build hook that need no GPU, no torch and no xAttention
# checkout: the hook being off, the requests it refuses before it touches anything, and what it
# keeps and drops around a build, with stand-ins for python3 and cmake.
###############################################################################
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HOOK="$PROJECT_ROOT/runner/helpers/hooks/07_build_xattention.sh"

# The hook logs through the runner's exported logging functions.
# shellcheck disable=SC1091
source "$PROJECT_ROOT/runner/lib/common.sh"

TESTS_RUN=0
TESTS_PASSED=0

assert_eq() {
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$1" == "$2" ]]; then
        echo "  ✓ PASS: $3"
        TESTS_PASSED=$((TESTS_PASSED + 1))
    else
        echo "  ✗ FAIL: $3 (expected $2, got $1)"
    fi
}

assert_contains() {
    TESTS_RUN=$((TESTS_RUN + 1))
    if grep -q -- "$2" <<<"$1"; then
        echo "  ✓ PASS: $3"
        TESTS_PASSED=$((TESTS_PASSED + 1))
    else
        echo "  ✗ FAIL: $3 (no '$2' in: $1)"
    fi
}

# Runs the hook with only the given XATTENTION_* / BUILD_XATTENTION variables set.
run_hook() {
    env -u BUILD_XATTENTION -u XATTENTION_ROOT -u XATTENTION_REPO -u XATTENTION_REF -u XATTENTION_GPU_ARCH \
        "$@" bash "$HOOK" 2>&1
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "xAttention build hook tests"

out="$(run_hook XATTENTION_ROOT="$TMP/none")"
assert_eq "$?" "0" "without BUILD_XATTENTION=1 the hook exits 0"
assert_eq "$out" "" "without BUILD_XATTENTION=1 the hook prints nothing"

out="$(run_hook BUILD_XATTENTION=1)"
assert_eq "$?" "1" "no XATTENTION_ROOT and no XATTENTION_REPO fails"
assert_contains "$out" "needs XATTENTION_ROOT" "the message names what is missing"

out="$(run_hook BUILD_XATTENTION=1 XATTENTION_REPO="https://user:SECRET@example.invalid/x.git")"
assert_eq "$?" "1" "XATTENTION_REPO without XATTENTION_REF fails"
assert_contains "$out" "XATTENTION_REPO needs XATTENTION_REF" "the message asks for the revision"
TESTS_RUN=$((TESTS_RUN + 1))
if grep -q -e "SECRET" -e "example.invalid" <<<"$out"; then
    echo "  ✗ FAIL: the message does not print the URL"
else
    echo "  ✓ PASS: the message does not print the URL"
    TESTS_PASSED=$((TESTS_PASSED + 1))
fi

out="$(run_hook BUILD_XATTENTION=1 XATTENTION_ROOT="$TMP/none")"
assert_eq "$?" "1" "an XATTENTION_ROOT that does not exist, with nothing to clone, fails"
assert_contains "$out" "no xAttention checkout at XATTENTION_ROOT" "the message names the path"
assert_eq "$([[ -e "$TMP/none" ]] && echo created || echo absent)" "absent" "the path is not created"

# The hook's bookkeeping around a build, with stand-ins for what needs a GPU: a python3 that reports
# a torch and a gfx950, a cmake that leaves the library where the build would, and a checkout whose
# kernels count as prebuilt (so that the ROCm LLVM tools are not asked for).
STUB="$TMP/bin"
SRC="$TMP/src"
mkdir -p "$STUB" "$SRC/python" "$SRC/build"
cat >"$STUB/python3" <<'EOF'
#!/bin/bash
printf 'PRIMUS_PROBE\tcpython-312\t2.0\tgfx950\n'
EOF
cat >"$STUB/cmake" <<'EOF'
#!/bin/bash
if [[ "$1" == "--build" ]]; then mkdir -p "$2/lib" && touch "$2/lib/xattention_C.stub.so"; fi
EOF
chmod +x "$STUB/python3" "$STUB/cmake"
echo "project(xattention)" >"$SRC/CMakeLists.txt"
echo "kernel v1" >"$SRC/kernel.S"
echo "BUILD_KERNEL:STRING=AOT" >"$SRC/build/CMakeCache.txt"
KERNEL="$SRC/build/kernels/cdna4/compiled_at_run_time.co"

build_hook() {
    run_hook -u ROCM_PATH PATH="$STUB:$PATH" BUILD_XATTENTION=1 XATTENTION_ROOT="$SRC"
}

out="$(build_hook)"
assert_eq "$?" "0" "a checkout that is there is built"
assert_contains "$out" "env.XATTENTION_ROOT=$SRC" "XATTENTION_ROOT is exported to the main command"
stamp="$(cat "$SRC/build/.primus_built" 2>/dev/null)"
assert_contains "$stamp" "^cdna4 unversioned tree-" "the build records the architecture and the tree"

# what a run leaves behind: a kernel compiled at run time, and Python's cache of the module
mkdir -p "$(dirname "$KERNEL")" "$SRC/python/__pycache__"
touch "$KERNEL" "$SRC/python/__pycache__/xattention.cpython-312.pyc"
out="$(build_hook)"
assert_eq "$?" "0" "a second launch on the same tree succeeds"
assert_eq "$(cat "$SRC/build/.primus_built" 2>/dev/null)" "$stamp" "the same tree is the same build"
assert_eq "$([[ -e "$KERNEL" ]] && echo kept || echo dropped)" "kept" "the same tree keeps its run-time kernels"

echo "kernel v2" >"$SRC/kernel.S"
out="$(build_hook)"
assert_eq "$?" "0" "a launch after an edit succeeds"
assert_eq "$([[ -e "$KERNEL" ]] && echo kept || echo dropped)" "dropped" "an edit that is not committed drops the run-time kernels"
TESTS_RUN=$((TESTS_RUN + 1))
if [[ -n "$stamp" && "$(cat "$SRC/build/.primus_built" 2>/dev/null)" != "$stamp" ]]; then
    echo "  ✓ PASS: the edited tree is another build"
    TESTS_PASSED=$((TESTS_PASSED + 1))
else
    echo "  ✗ FAIL: the edited tree is another build"
fi

echo ""
echo "Result: $TESTS_PASSED / $TESTS_RUN passed"
[[ "$TESTS_PASSED" -eq "$TESTS_RUN" ]]
