#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
# Tests for the xAttention build hook that need no GPU, no torch and no xAttention
# checkout: the hook being off, and the requests it refuses before it touches anything.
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

echo ""
echo "Result: $TESTS_PASSED / $TESTS_RUN passed"
[[ "$TESTS_PASSED" -eq "$TESTS_RUN" ]]
