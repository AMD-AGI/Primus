#!/bin/bash
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

# Unit tests for runner/lib/image_identity.sh
#
# Driven through a stub runtime on $PATH, so the real code runs. Three callers
# share this function, so a regression changes what all of them record.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)"

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

# shellcheck disable=SC1091
source "$PROJECT_ROOT/runner/lib/image_identity.sh"

assert_equals() {
    local expected="$1"
    local actual="$2"
    local test_name="$3"

    ((TESTS_RUN++))

    if [[ "$expected" == "$actual" ]]; then
        echo -e "${GREEN}✓${NC} $test_name"
        ((TESTS_PASSED++)) || true
        return 0
    fi
    echo -e "${RED}✗${NC} $test_name"
    echo "  Expected: '$expected'"
    echo "  Actual:   '$actual'"
    ((TESTS_FAILED++)) || true
    return 0
}

print_section() {
    echo ""
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}$1${NC}"
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

STUB_DIR="/tmp/test_image_identity_stub_$$"

setup_stub() {
    mkdir -p "$STUB_DIR"
    cat > "$STUB_DIR/faker" << 'STUB'
#!/bin/bash
# The id first, then the repo digests -- the shape of the single inspect.
# STUB_MISSING imitates an absent image: non-zero, no output.
#
# The TEMPLATE is checked, and a wrong one answers nothing while exiting 0, as
# podman does. A stub ignoring --format cannot catch a field name only one
# runtime accepts.
want='{{println .ID}}{{range .RepoDigests}}{{println .}}{{end}}'
for arg in "$@"; do
    if [[ "$arg" == "$want" ]]; then
        [[ "$STUB_MISSING" == "1" ]] && exit 1
        echo "$STUB_IMAGE_ID"
        [[ -n "$STUB_DIGESTS" ]] && printf '%s\n' "$STUB_DIGESTS"
        exit 0
    fi
done
echo "stub: unsupported --format: $*" >&2
exit 0
STUB
    chmod +x "$STUB_DIR/faker"
    PATH="$STUB_DIR:$PATH"
    export PATH
}

# Invoked through main's EXIT trap, which shellcheck cannot see.
# shellcheck disable=SC2317
teardown_stub() {
    rm -rf "$STUB_DIR"
}

test_repository_matching() {
    print_section "Repository matching"

    # docker's convention: short form whatever name was used. An unrelated
    # registry comes first on purpose.
    local out
    out=$(STUB_IMAGE_ID="sha256:0adca6da" \
        STUB_DIGESTS="otherreg.io/rocm/primus@sha256:deadbeef
rocm/primus@sha256:28014c0c" \
        resolve_image_digest "docker.io/rocm/primus:v26.11" faker)
    assert_equals "rocm/primus@sha256:28014c0c" "$out" \
        "A qualified reference matches a short-form digest"

    # podman's convention: a short reference, a qualified digest.
    out=$(STUB_IMAGE_ID="sha256:0adca6da" \
        STUB_DIGESTS="otherreg.io/rocm/primus@sha256:deadbeef
docker.io/rocm/primus@sha256:28014c0c" \
        resolve_image_digest "rocm/primus:v26.11" faker)
    assert_equals "rocm/primus@sha256:28014c0c" "$out" \
        "A short reference matches a registry-qualified digest"

    # The POINT of normalising the output: the two runtimes above reported one
    # image differently and both resolve to one string.
    local from_docker from_podman
    from_docker=$(STUB_IMAGE_ID="sha256:0adca6da" \
        STUB_DIGESTS="rocm/primus@sha256:28014c0c" \
        resolve_image_digest "rocm/primus:v26.11" faker)
    from_podman=$(STUB_IMAGE_ID="sha256:0adca6da" \
        STUB_DIGESTS="docker.io/rocm/primus@sha256:28014c0c" \
        resolve_image_digest "rocm/primus:v26.11" faker)
    assert_equals "$from_docker" "$from_podman" \
        "One image has one identity, whichever runtime read it"

    # Nothing matched but an entry exists: a local re-tag of something
    # pullable, whose content digest is still the truth. A MATCHING entry
    # still wins -- the first two cases above.
    out=$(STUB_IMAGE_ID="sha256:0adca6da" \
        STUB_DIGESTS="otherreg.io/rocm/primus@sha256:deadbeef" \
        resolve_image_digest "bench:pinned" faker)
    assert_equals "otherreg.io/rocm/primus@sha256:deadbeef" "$out" \
        "A re-tagged but pullable image records its real digest, not local:"
}

test_local_fallback() {
    print_section "Local fallback"

    local out
    out=$(STUB_IMAGE_ID="sha256:0adca6da" STUB_DIGESTS="" \
        resolve_image_digest "locally-built:v1" faker)
    assert_equals "local:sha256:0adca6da" "$out" \
        "No repo digest falls back to the local config digest"

    # podman reports the id as bare hex where docker prefixes it.
    out=$(STUB_IMAGE_ID="0adca6da" STUB_DIGESTS="" \
        resolve_image_digest "locally-built:v1" faker)
    assert_equals "local:sha256:0adca6da" "$out" \
        "A bare id is normalised to sha256: form"
}

test_unreadable_cases_return_nothing() {
    print_section "Unreadable cases"

    # Empty, not a sentinel: a sentinel reads as a value.
    local out
    out=$(STUB_MISSING=1 resolve_image_digest "absent:v1" faker)
    assert_equals "" "$out" "An absent image returns nothing"

    out=$(resolve_image_digest "" faker)
    assert_equals "" "$out" "An empty reference returns nothing"

    out=$(resolve_image_digest "rocm/primus:v26.11" definitely-not-a-runtime)
    assert_equals "" "$out" "A runtime that is not installed returns nothing"
}

test_docker_hub_library_namespace() {
    print_section "Docker Hub library/ namespace"

    # `library/` is Docker Hub's implied namespace: podman spells it out.
    # Three spellings, one identity -- without this the podman case recorded
    # `local:` for a pullable image.
    local short qualified explicit
    short=$(STUB_IMAGE_ID="sha256:aaa" STUB_DIGESTS="ubuntu@sha256:beef" \
        resolve_image_digest "ubuntu:22.04" faker)
    qualified=$(STUB_IMAGE_ID="sha256:aaa" STUB_DIGESTS="docker.io/library/ubuntu@sha256:beef" \
        resolve_image_digest "ubuntu:22.04" faker)
    explicit=$(STUB_IMAGE_ID="sha256:aaa" STUB_DIGESTS="ubuntu@sha256:beef" \
        resolve_image_digest "docker.io/library/ubuntu:22.04" faker)

    assert_equals "ubuntu@sha256:beef" "$short" "An official image on docker"
    assert_equals "ubuntu@sha256:beef" "$qualified" "The same image on podman"
    assert_equals "ubuntu@sha256:beef" "$explicit" "And named with library/ explicitly"

    # Only Docker Hub's: a real registry's library/ is part of the name.
    local other
    other=$(STUB_IMAGE_ID="sha256:aaa" STUB_DIGESTS="myreg.io/library/foo@sha256:beef" \
        resolve_image_digest "myreg.io/library/foo:v1" faker)
    assert_equals "myreg.io/library/foo@sha256:beef" "$other" \
        "library/ under another registry is left alone"
}

test_registry_port_is_not_a_tag() {
    print_section "Registry port"

    # The last path segment is checked for ':', so a port is not read as a tag.
    local out
    out=$(STUB_IMAGE_ID="sha256:0adca6da" \
        STUB_DIGESTS="localhost:5000/rocm/primus@sha256:28014c0c" \
        resolve_image_digest "localhost:5000/rocm/primus:v26.11" faker)
    assert_equals "localhost:5000/rocm/primus@sha256:28014c0c" "$out" \
        "A registry port survives tag stripping"
}

main() {
    echo "Starting image_identity.sh unit tests..."
    setup_stub
    trap teardown_stub EXIT

    test_repository_matching
    test_local_fallback
    test_unreadable_cases_return_nothing
    test_docker_hub_library_namespace
    test_registry_port_is_not_a_tag

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Test Summary:"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  Total:  $TESTS_RUN"
    echo -e "  Passed: ${GREEN}$TESTS_PASSED${NC}"
    if [[ $TESTS_FAILED -gt 0 ]]; then
        echo -e "  Failed: ${RED}$TESTS_FAILED${NC}"
    else
        echo "  Failed: 0"
    fi
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    if [[ $TESTS_FAILED -eq 0 ]]; then
        echo -e "${GREEN}✓ All tests passed!${NC}"
        exit 0
    fi
    echo -e "${RED}✗ Some tests failed${NC}"
    exit 1
}

main "$@"
