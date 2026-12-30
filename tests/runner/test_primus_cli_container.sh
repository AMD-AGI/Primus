#!/bin/bash
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

# Unit tests for primus-cli-container.sh
# Uses dry-run mode to verify functionality without actual execution

# Get project root
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER_DIR="$PROJECT_ROOT/runner"

# Test counters
TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Test helper functions
assert_equals() {
    local expected="$1"
    local actual="$2"
    local test_name="$3"

    ((TESTS_RUN++))

    if [[ "$expected" == "$actual" ]]; then
        echo -e "${GREEN}✓${NC} $test_name"
        ((TESTS_PASSED++)) || true
        return 0
    else
        echo -e "${RED}✗${NC} $test_name"
        echo "  Expected: $expected"
        echo "  Actual:   $actual"
        ((TESTS_FAILED++)) || true
        return 1
    fi
}

assert_contains() {
    local haystack="$1"
    local needle="$2"
    local test_name="$3"

    ((TESTS_RUN++))

    if echo "$haystack" | grep -qF -- "$needle"; then
        echo -e "${GREEN}✓${NC} $test_name"
        ((TESTS_PASSED++)) || true
        return 0
    else
        echo -e "${RED}✗${NC} $test_name"
        echo "  Expected to contain: $needle"
        echo "  Actual output (first 10 lines):"
        echo "$haystack" | head -10
        ((TESTS_FAILED++)) || true
        return 1
    fi
}

assert_not_contains() {
    local haystack="$1"
    local needle="$2"
    local test_name="$3"

    ((TESTS_RUN++))

    if ! echo "$haystack" | grep -qF -- "$needle"; then
        echo -e "${GREEN}✓${NC} $test_name"
        ((TESTS_PASSED++)) || true
        return 0
    else
        echo -e "${RED}✗${NC} $test_name"
        echo "  Should NOT contain: $needle"
        echo "  But found in output"
        ((TESTS_FAILED++)) || true
        return 1
    fi
}

assert_pass() {
    local test_name="$1"
    ((TESTS_RUN++))
    echo -e "${GREEN}✓${NC} $test_name"
    ((TESTS_PASSED++)) || true
}

# Evaluate a condition. assert_pass and assert_fail only RECORD a result, so
# `assert_pass "[[ ... ]]"` passes whatever the condition says.
#
# EVAL'd, so keep it to values you control: a captured command line carrying
# `$(...)` would be executed rather than compared. Use a plain `if` for that.
assert_true() {
    local condition="$1"
    local test_name="$2"
    if eval "$condition"; then
        assert_pass "$test_name"
    else
        assert_fail "$test_name" "condition was false: $condition"
    fi
}

assert_fail() {
    local test_name="$1"
    local message="${2:-Test failed}"
    ((TESTS_RUN++))
    echo -e "${RED}✗${NC} $test_name"
    echo "  $message"
    ((TESTS_FAILED++)) || true
}

# Print test section header
print_section() {
    echo ""
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}$1${NC}"
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# ============================================================================
# Test 1: Basic dry-run functionality
# ============================================================================
test_basic_dry_run() {
    print_section "Test 1: Basic Dry-Run Functionality"

    # Create a temporary config to provide required image
    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "rocm/primus:test"
    device:
      - "/dev/kfd"
      - "/dev/dri"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run -- test 2>&1 || true)

    assert_contains "$output" "primus-cli-container.sh" "Container launcher header displayed"
    assert_contains "$output" "Launching container" "Launching message displayed"
    assert_contains "$output" "Runtime:" "Runtime displayed"
    assert_contains "$output" "Image:" "Image displayed"
    assert_contains "$output" "Dry-run mode: command not executed" "Dry-run footer displayed"

    rm -f "$test_config"
}

# ============================================================================
# Test 2: Image override via CLI
# ============================================================================
test_image_override() {
    print_section "Test 2: Image Override via CLI"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "default_image:v1"
    device:
      - "/dev/kfd"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run --image custom_image:v2 -- test 2>&1 || true)

    assert_contains "$output" "Image: custom_image:v2" "CLI image overrides config"
    assert_not_contains "$output" "default_image:v1" "Default image not used"

    rm -f "$test_config"
}

# ============================================================================
# Test 3: Volume mounting
# ============================================================================
test_volume_mounting() {
    print_section "Test 3: Volume Mounting"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "test_image:v1"
    device:
      - "/dev/kfd"
    volume:
      - "/data:/data"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run --volume /tmp:/tmp -- test 2>&1 || true)

    assert_contains "$output" "--volume /data:/data" "Config volume mounted"
    assert_contains "$output" "--volume /tmp:/tmp" "CLI volume mounted"

    rm -f "$test_config"
}

# ============================================================================
# Test 4: Environment variables
# ============================================================================
test_environment_variables() {
    print_section "Test 4: Environment Variables"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "test_image:v1"
    device:
      - "/dev/kfd"
    env:
      - "CONFIG_VAR=from_config"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run --env CLI_VAR=from_cli -- test 2>&1 || true)

    assert_contains "$output" "--env CONFIG_VAR=from_config" "Config env var set"
    assert_contains "$output" "--env CLI_VAR=from_cli" "CLI env var set"

    rm -f "$test_config"
}

# ============================================================================
# Test 5: Device configuration
# ============================================================================
test_device_configuration() {
    print_section "Test 5: Device Configuration"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "test_image:v1"
    device:
      - "/dev/kfd"
      - "/dev/dri"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run -- test 2>&1 || true)

    assert_contains "$output" "--device /dev/kfd" "Device /dev/kfd configured"
    assert_contains "$output" "--device /dev/dri" "Device /dev/dri configured"

    rm -f "$test_config"
}

# ============================================================================
# Test 6: Resource limits (memory, cpus)
# ============================================================================
test_resource_limits() {
    print_section "Test 6: Resource Limits"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "test_image:v1"
    device:
      - "/dev/kfd"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run --memory 128G --cpus 16 -- test 2>&1 || true)

    assert_contains "$output" "--memory 128G" "Memory limit set"
    assert_contains "$output" "--cpus 16" "CPU limit set"

    rm -f "$test_config"
}

# ============================================================================
# Test 7: Network and IPC modes
# ============================================================================
test_network_ipc_modes() {
    print_section "Test 7: Network and IPC Modes"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "test_image:v1"
    device:
      - "/dev/kfd"
    network: "host"
    ipc: "host"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run -- test 2>&1 || true)

    assert_contains "$output" "--network host" "Network mode set"
    assert_contains "$output" "--ipc host" "IPC mode set"

    rm -f "$test_config"
}

# ============================================================================
# Test 8: Boolean flags (privileged, rm)
# ============================================================================
test_boolean_flags() {
    print_section "Test 8: Boolean Flags"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "test_image:v1"
    device:
      - "/dev/kfd"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run --privileged -- test 2>&1 || true)

    assert_contains "$output" "--privileged" "Privileged flag set"
    assert_contains "$output" "--rm" "Auto-remove flag set (always added)"

    rm -f "$test_config"
}

# ============================================================================
# Test 9: Config priority (CLI > Config > Default)
# ============================================================================
test_config_priority() {
    print_section "Test 9: Config Priority (CLI > Config > Default)"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "config_image:v1"
    device:
      - "/dev/kfd"
    memory: "64G"
    env:
      - "VAR1=config_value"
EOF

    local output
    output=$(timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" --dry-run --image cli_image:v2 --memory 128G --env VAR1=cli_value -- test 2>&1 || true)

    assert_contains "$output" "Image: cli_image:v2" "CLI image overrides config"
    assert_contains "$output" "--memory 128G" "CLI memory overrides config"
    assert_contains "$output" "--env VAR1=cli_value" "CLI env appends to config"

    rm -f "$test_config"
}

# ============================================================================
# Test 10: Help output
# ============================================================================
test_help_output() {
    print_section "Test 10: Help Output"

    local output
    output=$(bash "$RUNNER_DIR/primus-cli-container.sh" --help 2>&1)

    assert_contains "$output" "Usage:" "Usage section displayed"
    assert_contains "$output" "--image" "Image option documented"
    assert_contains "$output" "--volume" "Volume option documented"
    assert_contains "$output" "--env" "Env option documented"
    assert_contains "$output" "--memory" "Memory option documented"
    assert_contains "$output" "--cpus" "CPUs option documented"
}

# ============================================================================
# Test 11: Image identity is generated, not forwarded
# ============================================================================
test_image_identity_is_not_overridable_by_the_host() {
    print_section "Test 11: Image Identity (generated, not forwarded)"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "test_image:v1"
    device:
      - "/dev/kfd"
EOF

    # A stale digest left in the shell, which is the realistic accident: it is
    # the shape of thing people export once and forget.
    local stale="sha256:staaaaale000000000000000000000000000000000000000000000000000000"
    local output
    output=$(PRIMUS_RUN_IMAGE="rocm/primus:WRONG-TAG" SUITE_IMAGE_DIGEST="$stale" \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" \
        --config "$test_config" --dry-run -- test 2>&1 || true)

    # The launcher passes the computed identity to the runtime with -e.
    assert_contains "$output" "-e PRIMUS_RUN_IMAGE=test_image:v1" \
        "Computed PRIMUS_RUN_IMAGE is passed to the runtime"

    # The host values must NOT be forwarded as inner --env args. They would
    # win if they were: primus-cli-direct.sh exports --env values with highest
    # priority, after the runtime has applied -e, so a stale digest would
    # silently replace the real one and the run would record the wrong image.
    assert_not_contains "$output" "--env SUITE_IMAGE_DIGEST=$stale" \
        "A host-exported digest is not forwarded to the inner CLI"
    assert_not_contains "$output" "--env PRIMUS_RUN_IMAGE=rocm/primus:WRONG-TAG" \
        "A host-exported image tag is not forwarded to the inner CLI"
    assert_not_contains "$output" "WRONG-TAG" \
        "The stale tag reaches the container by no route at all"

    # An unrelated PRIMUS_* var must still auto-forward -- the reservation is
    # two names, not a hole in the passthrough.
    output=$(PRIMUS_MLFLOW_EXPERIMENT="/Perf/Flux" \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" \
        --config "$test_config" --dry-run -- test 2>&1 || true)
    assert_contains "$output" "--env PRIMUS_MLFLOW_EXPERIMENT=/Perf/Flux" \
        "Other PRIMUS_* vars still auto-forward"

    # The REST of auto_benchmark's record has to reach the container, or a
    # suite run records none of its provenance. Only the digest is reserved.
    output=$(SUITE_GIT_COMMIT="abc1234" SUITE_SUBMODULE_PINS="turbo=def5678" \
        SUITE_IMAGE_DIGEST="$stale" \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" \
        --config "$test_config" --dry-run -- test 2>&1 || true)
    assert_contains "$output" "--env SUITE_GIT_COMMIT=abc1234" \
        "auto_benchmark's SUITE_* record forwards into the container"
    assert_contains "$output" "--env SUITE_SUBMODULE_PINS=turbo=def5678" \
        "SUITE_SUBMODULE_PINS forwards too"
    assert_not_contains "$output" "--env SUITE_IMAGE_DIGEST=$stale" \
        "but the digest stays reserved: the launcher's value is the one that counts"

    # PRIMUS_IMAGE is a user INPUT, so reserving the generated names must not
    # capture it.
    output=$(PRIMUS_IMAGE="rocm/primus:v26.9" \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" \
        --config "$test_config" --dry-run -- test 2>&1 || true)
    assert_contains "$output" "--env PRIMUS_IMAGE=rocm/primus:v26.9" \
        "The PRIMUS_IMAGE input still forwards"

    rm -f "$test_config"
}

# ============================================================================
# Test 12: Repo digest selection
# ============================================================================
test_repo_digest_selection() {
    print_section "Test 12: Repo Digest Selection"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "placeholder:v1"
    device:
      - "/dev/kfd"
EOF

    # A stub found ahead of any real docker by $PATH, since the launcher
    # resolves its runtime with `command -v docker`.
    local stub_dir="/tmp/test_stub_rt_$$"
    mkdir -p "$stub_dir"
    cat > "$stub_dir/docker" << 'STUB'
#!/bin/bash
case "$*" in
    *RepoDigests*)
        # ONE inspect: the id is the first line, the digests follow.
        echo "$STUB_IMAGE_ID"
        # docker reports a Docker Hub digest SHORT, podman QUALIFIED;
        # STUB_QUALIFIED picks which. An unrelated registry comes first.
        [[ "$STUB_NO_REPO_DIGESTS" == "1" ]] && exit 0
        if [[ "$STUB_QUALIFIED" == "1" ]]; then
            echo "otherreg.io/rocm/primus@sha256:deadbeef"
            echo "docker.io/rocm/primus@sha256:28014c0c"
        else
            echo "otherreg.io/rocm/primus@sha256:deadbeef"
            echo "rocm/primus@sha256:28014c0c"
        fi
        ;;
    *.Id*) echo "$STUB_IMAGE_ID" ;;
    *) exit 0 ;;
esac
STUB
    chmod +x "$stub_dir/docker"

    local output
    # A fully qualified reference must still match the short-form digest.
    output=$(PATH="$stub_dir:$PATH" STUB_IMAGE_ID="sha256:0adca6da" \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --image docker.io/rocm/primus:v26.11 --dry-run -- test 2>&1 || true)
    assert_contains "$output" "-e SUITE_IMAGE_DIGEST=rocm/primus@sha256:28014c0c" \
        "A docker.io/ reference matches the short-form repo digest"
    assert_not_contains "$output" "SUITE_IMAGE_DIGEST=local:" \
        "A pullable image is not recorded as local:"
    assert_not_contains "$output" "otherreg.io" \
        "An unrelated registry's digest is not chosen"

    # The podman direction: a SHORT reference against a qualified digest.
    # Normalising only the reference leaves this matching nothing.
    output=$(PATH="$stub_dir:$PATH" STUB_QUALIFIED=1 STUB_IMAGE_ID="sha256:0adca6da" \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --image rocm/primus:v26.11 --dry-run -- test 2>&1 || true)
    assert_contains "$output" "-e SUITE_IMAGE_DIGEST=rocm/primus@sha256:28014c0c" \
        "A qualified digest is recorded in its normalised form"
    assert_not_contains "$output" "SUITE_IMAGE_DIGEST=local:" \
        "A pullable image is not recorded as local: on a qualified-digest runtime"

    # No repo digests: the local id, normalised to sha256: form even when the
    # runtime reports it bare.
    output=$(PATH="$stub_dir:$PATH" STUB_NO_REPO_DIGESTS=1 STUB_IMAGE_ID="0adca6da" \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --image locally-built:v1 --dry-run -- test 2>&1 || true)
    assert_contains "$output" "-e SUITE_IMAGE_DIGEST=local:sha256:0adca6da" \
        "A locally built image falls back to a normalised local digest"

    rm -rf "$stub_dir" "$test_config"
}

# ----------------------------------------------------------------------------
# A stub that RECORDS what it was asked to do, for the cases that run without
# --dry-run -- dry-run returns before login, the pull and the warnings, so
# such a test passes with the whole pull block deleted.
#
# `image inspect` answers only once the image is "present". One line per call
# to $STUB_LOG, so ORDER is assertable; `run` logs and does nothing.
# ----------------------------------------------------------------------------
write_recording_stub() {
    local stub_dir="$1"
    mkdir -p "$stub_dir"
    cat > "$stub_dir/docker" << 'STUB'
#!/bin/bash
echo "$*" >> "$STUB_LOG"
case "$1" in
    login)
        exit 0
        ;;
    pull)
        [[ "$STUB_PULL_FAILS" == "1" ]] && exit 1
        touch "$STUB_PRESENT_FLAG"
        exit 0
        ;;
    image)
        # image inspect [--format '...'] IMAGE
        [[ -f "$STUB_PRESENT_FLAG" ]] || exit 1
        # STUB_BAD_FORMAT rejects the template: nothing, exit 0, as podman
        # does. A boolean check with no --format still succeeds.
        if [[ "$STUB_BAD_FORMAT" == "1" && "$*" == *--format* ]]; then
            exit 0
        fi
        echo "sha256:0adca6da"
        echo "rocm/primus@sha256:28014c0c"
        exit 0
        ;;
    *)
        exit 0
        ;;
esac
STUB
    chmod +x "$stub_dir/docker"
}

# Index of the first log line matching a pattern, or -1, for ordering asserts.
stub_log_index() {
    local log="$1" pattern="$2" i=0 line
    while IFS= read -r line; do
        # Glob on the right is the point: "login*" matches by verb.
        # shellcheck disable=SC2053
        if [[ "$line" == $pattern ]]; then
            echo "$i"
            return 0
        fi
        i=$((i + 1))
    done < "$log"
    echo "-1"
}

# ============================================================================
# Test 13: Login, pull and digest read actually happen, in that order
# ============================================================================
test_pull_happens_before_the_digest_read() {
    print_section "Test 13: Pull Ordering (no --dry-run)"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "rocm/primus:v26.11"
    device:
      - "/dev/kfd"
EOF

    local stub_dir="/tmp/test_stub_rec_$$"
    write_recording_stub "$stub_dir"
    local log="/tmp/test_stub_log_$$" present="/tmp/test_stub_present_$$"
    local output

    rm -f "$log" "$present"
    touch "$log"
    output=$(PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        DOCKER_LOGIN_USER=someone DOCKER_LOGIN_KEY=somekey \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        -- test 2>&1 || true)

    local i_login i_pull i_inspect_ok i_run
    i_login=$(stub_log_index "$log" "login*")
    i_pull=$(stub_log_index "$log" "pull*")
    i_run=$(stub_log_index "$log" "run*")
    # The SUCCESSFUL inspect is the one after the pull; counting from the pull
    # is what pins the order.
    i_inspect_ok=$(awk -v p="$i_pull" 'NR-1 > p && /^image inspect/ {print NR-1; exit}' "$log")
    [[ -n "$i_inspect_ok" ]] || i_inspect_ok=-1

    assert_true "[[ $i_login -ge 0 && $i_pull -gt $i_login ]]" \
        "Registry login happens before the pull"
    assert_true "[[ $i_inspect_ok -gt $i_pull ]]" \
        "The digest is read after the pull, not before"
    assert_true "[[ $i_run -gt $i_inspect_ok ]]" \
        "The container runs after the identity is resolved"
    assert_contains "$output" "-e SUITE_IMAGE_DIGEST=rocm/primus@sha256:28014c0c" \
        "The pulled image's digest reaches the runtime"

    # A failed pull warns and still launches.
    rm -f "$log" "$present"
    touch "$log"
    output=$(PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        STUB_PULL_FAILS=1 \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        -- test 2>&1 || true)
    assert_contains "$output" "pull failed" \
        "A failed pull warns"
    assert_true "[[ $(stub_log_index "$log" "run*") -ge 0 ]]" \
        "A failed pull still reaches the run"

    rm -rf "$stub_dir" "$log" "$present" "$test_config"
}

# ============================================================================
# Test 14: --pull policy is honoured
# ============================================================================
test_pull_policy_is_honoured() {
    print_section "Test 14: --pull Policy"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "rocm/primus:v26.11"
    device:
      - "/dev/kfd"
EOF

    local stub_dir="/tmp/test_stub_pol_$$"
    write_recording_stub "$stub_dir"
    local log="/tmp/test_stub_log_pol_$$" present="/tmp/test_stub_present_pol_$$"

    # `always` over an ALREADY present image: without the policy the launcher
    # skips its pull and records a digest the runtime then replaces.
    rm -f "$log"
    touch "$log" "$present"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull always -- test > /dev/null 2>&1 || true
    assert_true "[[ $(stub_log_index "$log" "pull*") -ge 0 ]]" \
        "--pull always pulls even when the image is present"

    # The =-spelling reaches CONTAINER_OPTS by a different parser branch.
    rm -f "$log"
    touch "$log" "$present"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull=always -- test > /dev/null 2>&1 || true
    assert_true "[[ $(stub_log_index "$log" "pull*") -ge 0 ]]" \
        "--pull=always is recognised too"

    # `never` with NO local image: no pulling behind the user's back.
    rm -f "$log" "$present"
    touch "$log"
    local output
    output=$(PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull never -- test 2>&1 || true)
    assert_true "[[ $(stub_log_index "$log" "pull*") -eq -1 ]]" \
        "--pull never does not pull"
    # The name is always reserved, so it must always be supplied -- otherwise
    # nothing fills the gap here while every other SUITE_* still forwards.
    assert_contains "$output" "-e SUITE_IMAGE_DIGEST=unresolved:rocm/primus:v26.11" \
        "An unresolvable digest is still supplied, marked as unresolved"

    # After the launcher pulls, the runtime must NOT pull again: a second
    # round-trip, and a re-push between the two desynchronises the record.
    rm -f "$log" "$present"
    touch "$log"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull always -- test > /dev/null 2>&1 || true
    local run_line
    run_line=$(grep '^run ' "$log" | head -1)
    # NOT assert_true: it evals, and this line carries the container script,
    # `$(date ...)` and all.
    if [[ "$run_line" != *--pull* ]]; then
        assert_pass "A successful launcher pull strips --pull from the runtime command"
    else
        assert_fail "A successful launcher pull strips --pull from the runtime command" \
            "--pull survived into: $run_line"
    fi

    # If OUR pull failed, the runtime's --pull is the remaining chance.
    rm -f "$log" "$present"
    touch "$log"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        STUB_PULL_FAILS=1 \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull always -- test > /dev/null 2>&1 || true
    run_line=$(grep '^run ' "$log" | head -1)
    if [[ "$run_line" == *--pull* ]]; then
        assert_pass "A failed launcher pull leaves --pull for the runtime to retry"
    else
        assert_fail "A failed launcher pull leaves --pull for the runtime to retry" \
            "--pull was stripped despite the pull failing: $run_line"
    fi

    # A BARE --pull carries no value, and the filter must not swallow what
    # follows: dropping --device leaves /dev/kfd as a positional, which the
    # runtime reads as the image name.
    rm -f "$log" "$present"
    touch "$log"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull --privileged -- test > /dev/null 2>&1 || true
    run_line=$(grep '^run ' "$log" | head -1)
    # --device FOLLOWS --pull in CONTAINER_OPTS, so it is what a blind skip
    # eats. Asserted with its value attached.
    if [[ "$run_line" == *"--device /dev/kfd"* ]]; then
        assert_pass "A bare --pull does not swallow the option after it"
    else
        assert_fail "A bare --pull does not swallow the option after it" \
            "--device did not survive intact: $run_line"
    fi
    if [[ "$run_line" == *" /dev/kfd "* && "$run_line" != *"--device /dev/kfd"* ]]; then
        assert_fail "A bare --pull leaves no orphaned positional" \
            "a value lost its flag, and the runtime reads it as the image: $run_line"
    else
        assert_pass "A bare --pull leaves no orphaned positional"
    fi

    # A value this does not model must be left alone, not defaulted: pulling
    # for a value that may mean "do not", then stripping the flag so the
    # runtime never sees it either, is the worst of both.
    rm -f "$log" "$present"
    touch "$log"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull=false -- test > /dev/null 2>&1 || true
    assert_true "[[ $(stub_log_index "$log" "pull*") -eq -1 ]]" \
        "An unmodelled --pull value does not make the launcher pull"
    run_line=$(grep '^run ' "$log" | head -1)
    if [[ "$run_line" == *--pull=false* ]]; then
        assert_pass "An unmodelled --pull value still reaches the runtime"
    else
        assert_fail "An unmodelled --pull value still reaches the runtime" \
            "the instruction was filtered away: $run_line"
    fi

    # Unresolvable, and still supplied -- marked, so it cannot read as an
    # identity two builds of a tag share.
    local output2
    output2=$(PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --pull never -- test 2>&1 || true)
    assert_contains "$output2" "-e SUITE_IMAGE_DIGEST=unresolved:rocm/primus:v26.11" \
        "An unresolvable digest is marked, not passed off as the reference"

    # An unreadable digest is not an absent image: with the format rejected and
    # the image local, pulling would re-point a local tag.
    rm -f "$log"
    touch "$log" "$present"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        STUB_BAD_FORMAT=1 \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        -- test > /dev/null 2>&1 || true
    assert_true "[[ $(stub_log_index "$log" "pull*") -eq -1 ]]" \
        "An unreadable digest on a PRESENT image does not trigger a pull"

    # Control: genuinely absent must still pull.
    rm -f "$log" "$present"
    touch "$log"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        STUB_BAD_FORMAT=1 \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        -- test > /dev/null 2>&1 || true
    assert_true "[[ $(stub_log_index "$log" "pull*") -ge 0 ]]" \
        "An absent image still pulls when the digest is unreadable"

    # The default is unchanged: present image, no pull.
    rm -f "$log"
    touch "$log" "$present"
    PATH="$stub_dir:$PATH" STUB_LOG="$log" STUB_PRESENT_FLAG="$present" \
        timeout 20 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        -- test > /dev/null 2>&1 || true
    assert_true "[[ $(stub_log_index "$log" "pull*") -eq -1 ]]" \
        "A present image is not pulled by default"

    rm -rf "$stub_dir" "$log" "$present" "$test_config"
}

# ============================================================================
# Test 15: an explicit container.options.env entry overrides the computed value
# ============================================================================
test_config_env_overrides_the_generated_identity() {
    print_section "Test 15: Config env Override"

    local test_config="/tmp/test_container_config_$$.yaml"
    cat > "$test_config" << 'EOF'
container:
  options:
    image: "rocm/primus:v26.11"
    device:
      - "/dev/kfd"
    env:
      - "SUITE_IMAGE_DIGEST=rocm/primus@sha256:deliberate"
EOF

    # The reservation stops a STALE SHELL EXPORT. A config entry is deliberate
    # and still wins: it becomes an inner --env, which primus-cli-direct.sh
    # exports after the runtime has applied -e.
    local output
    output=$(SUITE_IMAGE_DIGEST=rocm/primus@sha256:stale \
        timeout 10 bash "$RUNNER_DIR/primus-cli-container.sh" --config "$test_config" \
        --dry-run -- test 2>&1 || true)
    assert_contains "$output" "--env SUITE_IMAGE_DIGEST=rocm/primus@sha256:deliberate" \
        "An explicit container.options.env entry is forwarded"
    assert_not_contains "$output" "sha256:stale" \
        "The host export is still not forwarded"

    rm -f "$test_config"
}

# ============================================================================
# Run all tests
# ============================================================================
main() {
    echo "Starting primus-cli-container.sh unit tests..."
    echo "Project root: $PROJECT_ROOT"
    echo ""

    test_basic_dry_run
    test_image_override
    test_volume_mounting
    test_environment_variables
    test_device_configuration
    test_resource_limits
    test_network_ipc_modes
    test_boolean_flags
    test_config_priority
    test_help_output
    test_image_identity_is_not_overridable_by_the_host
    test_repo_digest_selection
    test_pull_happens_before_the_digest_read
    test_pull_policy_is_honoured
    test_config_env_overrides_the_generated_identity

    # Print summary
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
    else
        echo -e "${RED}✗ Some tests failed${NC}"
        exit 1
    fi
}

# Run tests if executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
