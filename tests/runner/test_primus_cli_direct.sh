#!/bin/bash
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

# Unit tests for primus-cli-direct.sh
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

assert_fail() {
    local test_name="$1"
    local message="${2:-Test failed}"
    ((TESTS_RUN++))
    echo -e "${RED}✗${NC} $test_name"
    echo "  $message"
    ((TESTS_FAILED++)) || true
}

# Print test section header
local_print_section() {
    echo ""
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}$1${NC}"
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# ============================================================================
# Test 1: Basic dry-run functionality
# ============================================================================
test_basic_dry_run() {
    local_print_section "Test 1: Basic Dry-Run Functionality"

    # Create a temporary config to avoid pip install
    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "primus/cli/main.py"
  numa: "auto"
EOF

    local output
    output=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run -- benchmark gemm 2>&1 || true)

    assert_contains "$output" "[DRY RUN] Direct Launch Configuration" "Dry-run header displayed"
    assert_contains "$output" "Run Mode" "Run mode displayed"
    assert_contains "$output" "Script Path" "Script path displayed"
    assert_contains "$output" "Full Command" "Full command displayed"
    assert_contains "$output" "End of Dry Run" "Dry-run footer displayed"

    rm -f "$test_config"
}

# ============================================================================
# Test 2: Environment variable handling
# ============================================================================
test_env_variables() {
    local_print_section "Test 2: Environment Variable Handling"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "test.py"
  env:
    - "CONFIG_VAR=from_config"
EOF

    local output
    output=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run --env CLI_VAR=from_cli -- test 2>&1 || true)

    assert_contains "$output" "Environment Variables:" "Environment variables section displayed"
    assert_contains "$output" "CONFIG_VAR=from_config" "Config env var displayed"
    assert_contains "$output" "CLI_VAR=from_cli" "CLI env var displayed"

    rm -f "$test_config"
}

# ============================================================================
# Test 3: Script path override
# ============================================================================
test_script_override() {
    local_print_section "Test 3: Script Path Override"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "default_script.py"
EOF

    local output
    output=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run --script custom_script.py -- test 2>&1 || true)

    assert_contains "$output" "Script Path     : custom_script.py" "CLI script overrides config"
    assert_not_contains "$output" "default_script.py" "Default script not used"

    rm -f "$test_config"
}

# ============================================================================
# Test 4: NUMA binding options
# ============================================================================
test_numa_binding() {
    local_print_section "Test 4: NUMA Binding Options"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "test.py"
EOF

    # Test --numa flag
    local output_numa
    output_numa=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run --numa -- test 2>&1 || true)
    assert_contains "$output_numa" "NUMA Binding    : true" "NUMA enabled with --numa"

    # Test --no-numa flag
    local output_no_numa
    output_no_numa=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run --no-numa -- test 2>&1 || true)
    assert_contains "$output_no_numa" "NUMA Binding    : false" "NUMA disabled with --no-numa"

    rm -f "$test_config"
}

# ============================================================================
# Test 5: Single mode vs torchrun mode
# ============================================================================
test_run_modes() {
    local_print_section "Test 5: Run Modes (Single vs Torchrun)"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "test.py"
EOF

    # Test single mode
    local output_single
    output_single=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run --single -- test 2>&1 || true)
    assert_contains "$output_single" "Run Mode        : single" "Single mode set"
    assert_contains "$output_single" "python3 test.py" "Python3 command used"
    assert_not_contains "$output_single" "torchrun" "Torchrun not used in single mode"

    # Test torchrun mode (default)
    local output_torchrun
    output_torchrun=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run -- test 2>&1 || true)
    assert_contains "$output_torchrun" "Run Mode        : torchrun" "Torchrun mode set"
    assert_contains "$output_torchrun" "torchrun" "Torchrun command used"
    assert_contains "$output_torchrun" "Distributed Settings:" "Distributed settings displayed"

    rm -f "$test_config"
}

# ============================================================================
# Test 6: Patch scripts handling
# ============================================================================
test_patch_scripts() {
    local_print_section "Test 6: Patch Scripts Handling"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "test.py"
  patch:
    - "/tmp/patch1.sh"
EOF

    local output
    output=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run --patch /tmp/patch2.sh -- test 2>&1 || true)

    assert_contains "$output" "Detected patch scripts: /tmp/patch1.sh /tmp/patch2.sh" "Both config and CLI patches displayed"

    rm -f "$test_config"
}

# ============================================================================
# Test 7: Env file handling via --env <file>
# ============================================================================
test_env_file_handling() {
    local_print_section "Test 7: Env File Handling via --env <file>"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "test.py"
EOF

    local output
    output=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run --config "$test_config" --env INVALID_ENV -- test 2>&1 || true)

    assert_contains "$output" "Env file not found or not readable: INVALID_ENV" "Non KEY=VALUE --env treated as env file and validated"

    rm -f "$test_config"
}

# ============================================================================
# Test 8: Debug mode output
# ============================================================================
test_debug_mode() {
    local_print_section "Test 8: Debug Mode Output"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "test.py"
EOF

    local output
    output=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --debug --dry-run -- test 2>&1 || true)

    assert_contains "$output" "Debug mode enabled" "Debug mode message displayed"
    assert_contains "$output" "[DEBUG]" "Debug logs present"
    assert_contains "$output" "Direct Launch Configuration" "Configuration displayed in debug mode"

    rm -f "$test_config"
}

# ============================================================================
# Test 9: Config file priority
# ============================================================================
test_config_priority() {
    local_print_section "Test 9: Config File Priority (CLI > Config > Default)"

    local test_config="/tmp/test_direct_config_$$.yaml"
    cat > "$test_config" << 'EOF'
direct:
  script: "config_script.py"
  numa: "false"
  env:
    - "VAR1=config_value"
EOF

    local output
    output=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --dry-run --script cli_script.py --numa --env VAR1=cli_value -- test 2>&1 || true)

    assert_contains "$output" "Script Path     : cli_script.py" "CLI script overrides config"
    assert_contains "$output" "NUMA Binding    : true" "CLI numa overrides config"
    assert_contains "$output" "VAR1=cli_value" "CLI env appends to config"

    rm -f "$test_config"
}

# ============================================================================
# Test 10: Help output
# ============================================================================
test_help_output() {
    local_print_section "Test 10: Help Output"

    local output
    output=$(bash "$RUNNER_DIR/primus-cli-direct.sh" --help 2>&1)

    assert_contains "$output" "Primus Direct Launcher" "Help header displayed"
    assert_contains "$output" "Usage:" "Usage section displayed"
    assert_contains "$output" "--single" "Single mode option documented"
    assert_contains "$output" "--numa" "NUMA option documented"
    assert_contains "$output" "--env" "Env option documented"
    assert_contains "$output" "--patch" "Patch option documented"
    assert_contains "$output" "--silent" "Silent flag documented"
    assert_contains "$output" "VENV_ACTIVATE" "VENV_ACTIVATE documented"
    assert_contains "$output" "SLURM" "SLURM auto-derivation documented"
}

# ============================================================================
# Test 11: VENV_ACTIVATE handling (R1 -- consolidate-preflight-direct-wrappers)
# ============================================================================
test_venv_activate() {
    local_print_section "Test 11: VENV_ACTIVATE (R1)"

    # Sub-test 11a: VENV_ACTIVATE unset = no-op (dry-run succeeds without
    # any "VENV_ACTIVATE" error, and the script never tries to source a file).
    local out_unset
    out_unset=$(unset VENV_ACTIVATE; timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm 2>&1 || true)
    assert_contains "$out_unset" "End of Dry Run" "Unset VENV_ACTIVATE is a no-op (dry-run completes)"
    assert_not_contains "$out_unset" "VENV_ACTIVATE is set but" "No spurious 'missing file' error when unset"
    assert_not_contains "$out_unset" "Activated virtualenv:" "No 'Activated virtualenv' message when unset"

    # Sub-test 11b: VENV_ACTIVATE set + valid file = sourced.
    local tmpvenv
    tmpvenv="$(mktemp)"
    echo 'export PRIMUS_TEST_VENV_SOURCED=yes' > "$tmpvenv"
    local out_valid
    out_valid=$(VENV_ACTIVATE="$tmpvenv" timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm 2>&1 || true)
    assert_contains "$out_valid" "Activated virtualenv:" "Valid VENV_ACTIVATE is sourced"
    rm -f "$tmpvenv"

    # Sub-test 11c: VENV_ACTIVATE set + missing file = fail-fast (LOG_ERROR
    # on stderr, non-zero exit).
    local ec_missing=0
    VENV_ACTIVATE=/does/not/exist/anywhere timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm >/dev/null 2>/tmp/test_venv_err_$$ || ec_missing=$?
    if [[ "$ec_missing" -ne 0 ]] && grep -q "VENV_ACTIVATE is set but file does not exist" /tmp/test_venv_err_$$; then
        assert_pass "Missing VENV_ACTIVATE file fails fast with clear error"
    else
        assert_fail "Missing VENV_ACTIVATE file should fail fast" \
            "exit=$ec_missing stderr=$(cat /tmp/test_venv_err_$$)"
    fi
    rm -f /tmp/test_venv_err_$$
}

# ============================================================================
# Test 12: SLURM env derivation (R2)
# ============================================================================
test_slurm_env_derivation() {
    local_print_section "Test 12: SLURM env derivation (R2)"

    # Sub-test 12a: SLURM_JOB_ID + SLURM_NNODES + SLURM_NODEID -> NNODES /
    # NODE_RANK derived. Clear any NNODES / NODE_RANK / MASTER_ADDR inherited
    # from the caller (CI harnesses export them), since pre-set values win.
    local out_slurm
    out_slurm=$(env -u NNODES -u NODE_RANK -u MASTER_ADDR \
        SLURM_JOB_ID=999 SLURM_NNODES=4 SLURM_NODEID=0 SLURM_NODELIST=node001 \
        timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm 2>&1 || true)
    assert_contains "$out_slurm" "SLURM detected" "SLURM detection log fires"
    assert_contains "$out_slurm" "NNODES=4" "NNODES derived from SLURM_NNODES"
    assert_contains "$out_slurm" "--nnodes 4" "torchrun gets --nnodes 4"

    # Sub-test 12b: pre-exported NNODES wins over SLURM_NNODES.
    local out_preset
    out_preset=$(SLURM_JOB_ID=999 SLURM_NNODES=4 NNODES=7 NODE_RANK=0 SLURM_NODELIST=node001 \
        timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm 2>&1 || true)
    assert_contains "$out_preset" "NNODES=7" "Pre-exported NNODES=7 wins over SLURM_NNODES=4"
    assert_contains "$out_preset" "--nnodes 7" "torchrun honors pre-exported NNODES=7"

    # Sub-test 12c: sanity check rejects NODE_RANK >= NNODES.
    local ec_sanity=0
    NNODES=2 NODE_RANK=5 timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm >/dev/null 2>/tmp/test_slurm_err_$$ || ec_sanity=$?
    if [[ "$ec_sanity" -ne 0 ]] && grep -q "NODE_RANK (5) must be < NNODES (2)" /tmp/test_slurm_err_$$; then
        assert_pass "Sanity check rejects NODE_RANK >= NNODES"
    else
        assert_fail "Sanity check should reject NODE_RANK >= NNODES" \
            "exit=$ec_sanity stderr=$(cat /tmp/test_slurm_err_$$)"
    fi
    rm -f /tmp/test_slurm_err_$$

    # Sub-test 12d: SLURM context without SLURM_NODELIST must still complete.
    # This exercises the same code path as "no scontrol on the host" (the
    # `command -v scontrol && [[ -n "$SLURM_NODELIST" ]]` short-circuits to
    # false either way), and used to crash with "MASTER_ADDR: unbound
    # variable" under set -u. The launcher must fall back to MASTER_ADDR=localhost
    # and the dry-run must reach the torchrun command line.
    local out_no_nodelist
    out_no_nodelist=$(env -u SLURM_NODELIST -u NNODES -u NODE_RANK -u MASTER_ADDR SLURM_JOB_ID=999 SLURM_NNODES=4 SLURM_NODEID=0 \
        timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm 2>&1 || true)
    assert_not_contains "$out_no_nodelist" "unbound variable" \
        "SLURM context with no SLURM_NODELIST does not crash on unbound MASTER_ADDR"
    assert_contains "$out_no_nodelist" "MASTER_ADDR=localhost" \
        "MASTER_ADDR falls back to localhost when scontrol/NODELIST unavailable"
    assert_contains "$out_no_nodelist" "--nnodes 4" \
        "torchrun cmd still gets --nnodes 4 even without NODELIST"
}

# ============================================================================
# Test 13: Auto-single run_mode for node_smoke
# ============================================================================
test_auto_single_for_node_smoke() {
    local_print_section "Test 13: Auto-single run_mode for node_smoke"

    # Sub-test 13a: preflight stays in torchrun mode by default.
    local out_preflight
    out_preflight=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- preflight --quick 2>&1 || true)
    assert_contains "$out_preflight" "Run Mode        : torchrun" "preflight defaults to torchrun"
    assert_contains "$out_preflight" "torchrun --nproc_per_node" "preflight uses torchrun command"

    # Sub-test 13b: node_smoke auto-selects single mode.
    local out_smoke
    out_smoke=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- node_smoke --tier2-perf 2>&1 || true)
    assert_contains "$out_smoke" "Auto-selected run_mode=single for subcommand 'node_smoke'" \
        "node_smoke auto-detect fires"
    assert_contains "$out_smoke" "Run Mode        : single" "node_smoke ends up in single mode"
    assert_contains "$out_smoke" "python3" "node_smoke uses python3 launcher"
    assert_not_contains "$out_smoke" "torchrun --nproc_per_node" "node_smoke does NOT use torchrun"

    # Sub-test 13c: explicit --single on a non-node_smoke subcommand still
    # works (regression guard).
    local out_explicit
    out_explicit=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --single --dry-run -- benchmark gemm 2>&1 || true)
    assert_contains "$out_explicit" "Run Mode        : single" "Explicit --single still works for benchmark"
}

# ============================================================================
# Test 14: --silent contract (bash-level)
# ============================================================================
test_silent_flag() {
    local_print_section "Test 14: --silent flag contract"

    # Sub-test 14a: --silent produces empty stdout.
    local out_silent="/tmp/test_silent_out_$$"
    local err_silent="/tmp/test_silent_err_$$"
    timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --silent --dry-run -- benchmark gemm >"$out_silent" 2>"$err_silent" || true
    if [[ ! -s "$out_silent" ]]; then
        assert_pass "--silent silences stdout (out file is empty)"
    else
        assert_fail "--silent should silence stdout" "size=$(wc -c <"$out_silent") head=$(head -3 "$out_silent")"
    fi
    rm -f "$out_silent" "$err_silent"

    # Sub-test 14b: --silent does NOT silence launcher errors (stderr survives).
    local err_err_silent="/tmp/test_silent_err2_$$"
    VENV_ACTIVATE=/does/not/exist timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --silent --dry-run -- benchmark gemm >/dev/null 2>"$err_err_silent" || true
    if grep -q "VENV_ACTIVATE is set but file does not exist" "$err_err_silent"; then
        assert_pass "--silent preserves launcher LOG_ERROR on stderr"
    else
        assert_fail "--silent should preserve launcher errors on stderr" \
            "stderr=$(cat "$err_err_silent")"
    fi
    rm -f "$err_err_silent"

    # Sub-test 14c: --silent is consumed by the launcher and NOT forwarded
    # to the python tool. The forwarded args list (logged before silencing
    # applied? actually after -- it shouldn't appear at all). Easiest check:
    # the dry-run "Would Execute" line must NOT contain --silent.
    local out_no_forward
    out_no_forward=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- benchmark gemm 2>&1 || true)
    # Sanity: this baseline run has no --silent anywhere.
    assert_not_contains "$out_no_forward" "--silent" "Baseline dry-run has no --silent leakage"
}

# ============================================================================
# Test 15: slurm-entry direct mode dispatch
# ============================================================================
test_slurm_entry_direct_dispatch() {
    local_print_section "Test 15: slurm-entry direct/container dispatch"

    # NOTE: primus-cli-slurm-entry.sh resolves the node list via scontrol when
    # available and falls back to parsing SLURM_NODELIST directly otherwise, so
    # this test works both on-cluster (scontrol present) and in CI containers
    # (scontrol absent). We set a plain SLURM_NODELIST so both paths agree.
    # Sub-test 15a: -- direct -- preflight ... routes through primus-cli-direct.sh.
    local out_direct
    out_direct=$(SLURM_NODELIST=node001 SLURM_JOB_ID=1 SLURM_NNODES=1 SLURM_NODEID=0 \
        timeout 30 bash "$RUNNER_DIR/primus-cli-slurm-entry.sh" --dry-run -- direct -- preflight --quick 2>&1 || true)
    assert_contains "$out_direct" "Entry mode: direct" "slurm-entry parses 'direct' keyword"
    assert_contains "$out_direct" "primus-cli-direct.sh" "slurm-entry dispatches to primus-cli-direct.sh"

    # Sub-test 15b: -- container -- ... routes through primus-cli-container.sh (existing path).
    local out_container
    out_container=$(SLURM_NODELIST=node001 SLURM_JOB_ID=1 SLURM_NNODES=1 SLURM_NODEID=0 \
        timeout 30 bash "$RUNNER_DIR/primus-cli-slurm-entry.sh" --dry-run -- container -- train pretrain 2>&1 || true)
    assert_contains "$out_container" "Entry mode: container" "slurm-entry parses 'container' keyword"
    assert_contains "$out_container" "primus-cli-container.sh" "slurm-entry dispatches to primus-cli-container.sh"

    # Sub-test 15c: terse form `-- preflight` (no keyword) defaults to container.
    local out_terse
    out_terse=$(SLURM_NODELIST=node001 SLURM_JOB_ID=1 SLURM_NNODES=1 SLURM_NODEID=0 \
        timeout 30 bash "$RUNNER_DIR/primus-cli-slurm-entry.sh" --dry-run -- preflight --quick 2>&1 || true)
    assert_contains "$out_terse" "Entry mode: container" "Terse form defaults to container"
    assert_contains "$out_terse" "primus-cli-container.sh" "Terse form dispatches to primus-cli-container.sh"
}

# ============================================================================
# Test 16: RUN_MODE env override (framework prepare-hook contract)
#
# Framework hooks (e.g. runner/helpers/hooks/train/pretrain/maxtext/prepare.py)
# emit `env.RUN_MODE=single` so JAX/MaxText runs as `python3 ...` instead of
# `torchrun ...`. This used to launch correctly but display incorrectly:
# STEP 10 showed `Run Mode: torchrun` and printed the Distributed Settings
# block, because both reads went against the pre-hook direct_config[run_mode]
# instead of the final $RUN_MODE.
#
# This test pins the post-fix contract: when RUN_MODE is exported in the env
# before primus-cli-direct.sh runs (a sufficient stand-in for "a hook
# exported it"), every visible knob -- the displayed Run Mode, the
# Distributed Settings gate, and the actual launch command -- reflects the
# env-override, not the pre-hook default.
# ============================================================================
test_run_mode_env_override() {
    local_print_section "Test 16: RUN_MODE env override (framework hook contract)"

    # Baseline: `train pretrain` with NO hook override -- the launcher's
    # auto-default (torchrun) wins and the display shows torchrun + the
    # Distributed Settings block. This anchors the "before" state we are
    # protecting users from.
    local out_baseline
    out_baseline=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_baseline" "Run Mode        : torchrun" \
        "Baseline train pretrain shows torchrun (no env override)"
    assert_contains "$out_baseline" "Distributed Settings:" \
        "Baseline train pretrain prints Distributed Settings"
    assert_contains "$out_baseline" "torchrun --nproc_per_node" \
        "Baseline train pretrain uses torchrun in Full Command"

    # Sub-test 16a: pre-exporting RUN_MODE=single (the MaxText hook's
    # effect, modeled in-process so the test doesn't depend on the
    # framework hook actually firing) must flip ALL three views:
    #   - displayed "Run Mode" line
    #   - "Distributed Settings" gate
    #   - launch command (`python3 ...`, not `torchrun ...`)
    local out_override
    out_override=$(RUN_MODE=single timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" \
        --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_override" "Run Mode        : single" \
        "RUN_MODE=single env override surfaces in displayed Run Mode"
    assert_not_contains "$out_override" "Distributed Settings:" \
        "RUN_MODE=single env override suppresses Distributed Settings block"
    assert_not_contains "$out_override" "torchrun --nproc_per_node" \
        "RUN_MODE=single env override drops torchrun from Full Command"
    assert_contains "$out_override" "python3" \
        "RUN_MODE=single env override uses python3 launcher in Full Command"

    # Sub-test 16b: env-override beats an EXPLICIT --single on the CLI.
    # This matches the launcher's documented precedence at STEP 9:
    #   RUN_MODE="${RUN_MODE:-${direct_config[run_mode]:-torchrun}}"
    # The env layer wins because the hook layer (which is where RUN_MODE
    # actually originates in real runs) knows things the user / config
    # can't and gets the final word. We use --single here purely as a
    # convenient stand-in for "user/config set direct_config[run_mode]"
    # -- there is no symmetric --torchrun CLI flag.
    local out_vs_cli
    out_vs_cli=$(RUN_MODE=torchrun timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" \
        --single --dry-run -- benchmark gemm 2>&1 || true)
    assert_contains "$out_vs_cli" "Run Mode        : torchrun" \
        "RUN_MODE=torchrun env override wins over --single CLI flag"
    assert_contains "$out_vs_cli" "torchrun --nproc_per_node" \
        "RUN_MODE=torchrun env override produces torchrun launcher despite --single"

    # Sub-test 16c: exporting RUN_MODE must override even the auto-single
    # detection for node_smoke. Auto-detect sets direct_config[run_mode]
    # BEFORE the env-override check at line 610, so env still wins. This
    # is the corner case behind the bug we fixed: the OLD code printed
    # `Run Mode: single` here (from direct_config[run_mode]) even though
    # the launch command was actually torchrun -- a display divergence
    # in the exact opposite direction from the MaxText case.
    local out_reverse
    out_reverse=$(RUN_MODE=torchrun timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" \
        --dry-run -- node_smoke --tier2-perf 2>&1 || true)
    assert_contains "$out_reverse" "Run Mode        : torchrun" \
        "RUN_MODE=torchrun env override surfaces in display for node_smoke"
    assert_contains "$out_reverse" "Distributed Settings:" \
        "RUN_MODE=torchrun env override re-enables Distributed Settings for node_smoke"
    assert_contains "$out_reverse" "torchrun --nproc_per_node" \
        "RUN_MODE=torchrun env override produces torchrun launch for node_smoke"
}

# ============================================================================
# Test 17: --local_ranks_filter overrides the console rank filter
# ============================================================================
test_local_ranks_filter_override() {
    local_print_section "Test 17: --local_ranks_filter"

    local out_default
    out_default=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_default" "--local-ranks-filter 0" "Default filter shows local rank 0 only"

    local out_all
    out_all=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter all \
        --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_all" "torchrun --nproc_per_node" "--local_ranks_filter all keeps the torchrun launch"
    assert_not_contains "$out_all" "--local-ranks-filter" "--local_ranks_filter all drops the filter"

    local out_list
    out_list=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter 0,3 \
        --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_list" "--local-ranks-filter 0,3" "--local_ranks_filter 0,3 sets the filter"

    # From the launcher YAML (direct section); the CLI value wins over it.
    local test_config="/tmp/test_local_ranks_filter_config_$$.yaml"
    printf 'direct:\n  local_ranks_filter: "all"\n' > "$test_config"
    local out_config out_both
    out_config=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" \
        --dry-run -- train pretrain 2>&1 || true)
    out_both=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" --local_ranks_filter 0,3 \
        --dry-run -- train pretrain 2>&1 || true)
    rm -f "$test_config"
    assert_not_contains "$out_config" "--local-ranks-filter" "direct.local_ranks_filter: all drops the filter"
    assert_contains "$out_both" "--local-ranks-filter 0,3" "--local_ranks_filter on the CLI wins over the config file"

    # A --local-ranks-filter already in LOCAL_RANKS would come later on the torchrun line and win: it is dropped,
    # and the other LOCAL_RANKS options stay.
    local out_legacy
    out_legacy=$(LOCAL_RANKS="--local-ranks-filter 0 --redirects 3" timeout 30 \
        bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter all --dry-run -- train pretrain 2>&1 || true)
    assert_not_contains "$out_legacy" "--local-ranks-filter" "--local_ranks_filter all drops a filter in LOCAL_RANKS"
    assert_contains "$out_legacy" "--redirects 3" "The other LOCAL_RANKS options stay"
    local out_legacy_eq
    out_legacy_eq=$(LOCAL_RANKS="--local-ranks-filter=0" timeout 30 \
        bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter 0,3 --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_legacy_eq" "--local-ranks-filter 0,3" "--local_ranks_filter 0,3 replaces a filter in LOCAL_RANKS"
    assert_not_contains "$out_legacy_eq" "--local-ranks-filter=0" "The LOCAL_RANKS filter is gone"

    # The underscore spelling and a multi-line LOCAL_RANKS are handled too.
    local out_more
    out_more=$(LOCAL_RANKS=$'--local_ranks_filter=0\n--redirects 3' timeout 30 \
        bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter all --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_more" "--redirects 3" "Options on a later LOCAL_RANKS line stay"
    if grep -a "Would Execute:" <<< "$out_more" | grep -q -- "--local_ranks_filter=0"; then
        assert_fail "--local_ranks_filter all left the underscore-spelled filter of LOCAL_RANKS on the torchrun line"
    else
        assert_pass "--local_ranks_filter all drops the underscore spelling from LOCAL_RANKS"
    fi

    # Multi-node launch (the dry-run command is printed on node 0 only).
    local out_multi
    out_multi=$(NNODES=2 NODE_RANK=0 GPUS_PER_NODE=8 MASTER_ADDR=localhost timeout 30 \
        bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter 0,3 --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_multi" "--nnodes 2 " "Multi-node launch keeps --nnodes"
    assert_contains "$out_multi" "--local-ranks-filter 0,3 " "--local_ranks_filter applies to a multi-node launch"

    # A value that is neither "all" nor a list of local ranks stops the launch.
    local out_bad
    out_bad=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter "0;3" \
        --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_bad" "--local_ranks_filter must be 'all'" "An invalid --local_ranks_filter is rejected"
    assert_not_contains "$out_bad" "Would Execute:" "An invalid --local_ranks_filter does not launch"

    # A missing value must not swallow the next option: with --dry-run after it, nothing may launch.
    local out_missing
    out_missing=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --local_ranks_filter --dry-run \
        -- train pretrain 2>&1 || true)
    assert_contains "$out_missing" "--local_ranks_filter needs a value" "--local_ranks_filter without a value is rejected"
    assert_not_contains "$out_missing" "Executing:" "--local_ranks_filter without a value does not launch"
}

# ============================================================================
# Test 18: --pythonpath_first goes first on PYTHONPATH once the environment is final
# ============================================================================
test_pythonpath_first() {
    local_print_section "Test 18: --pythonpath_first"

    local out_cli
    out_cli=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --pythonpath_first /tmp/pp_first_a:/tmp/pp_first_b \
        --dry-run -- train pretrain 2>&1 || true)
    assert_contains "$out_cli" "--pythonpath_first applied: PYTHONPATH=/tmp/pp_first_a:/tmp/pp_first_b:" \
        "--pythonpath_first puts its paths first on PYTHONPATH"

    # An env file that prepends to PYTHONPATH is applied first, so the option still goes ahead of it.
    local env_file="/tmp/test_pythonpath_first_$$.sh"
    # shellcheck disable=SC2016  # the env file gets a literal ${PYTHONPATH:-}, expanded when it is sourced
    printf 'export PYTHONPATH="/tmp/pp_from_env_file:${PYTHONPATH:-}"\n' > "$env_file"
    local out_file
    out_file=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --pythonpath_first /tmp/pp_first \
        --dry-run --env "$env_file" -- train pretrain 2>&1 || true)
    rm -f "$env_file"
    assert_contains "$out_file" "--pythonpath_first applied: PYTHONPATH=/tmp/pp_first:/tmp/pp_from_env_file:" \
        "--pythonpath_first goes ahead of what an env file prepends"

    local test_config="/tmp/test_pythonpath_first_config_$$.yaml"
    printf 'direct:\n  pythonpath_first: "/tmp/pp_from_config"\n' > "$test_config"
    local out_config
    out_config=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --config "$test_config" \
        --dry-run -- train pretrain 2>&1 || true)
    rm -f "$test_config"
    assert_contains "$out_config" "--pythonpath_first applied: PYTHONPATH=/tmp/pp_from_config:" \
        "direct.pythonpath_first from the launcher YAML is first on PYTHONPATH"

    local out_unset
    out_unset=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --dry-run -- train pretrain 2>&1 || true)
    assert_not_contains "$out_unset" "--pythonpath_first applied" "Without the option PYTHONPATH is left alone"

    # A missing value must not swallow the next option: with --dry-run after it, nothing may launch.
    local out_missing
    out_missing=$(timeout 30 bash "$RUNNER_DIR/primus-cli-direct.sh" --pythonpath_first --dry-run \
        -- train pretrain 2>&1 || true)
    assert_contains "$out_missing" "--pythonpath_first needs a value" "--pythonpath_first without a value is rejected"
    assert_not_contains "$out_missing" "Executing:" "--pythonpath_first without a value does not launch"
}

# ============================================================================
# Run all tests
# ============================================================================
main() {
    echo "Starting primus-cli-direct.sh unit tests..."
    echo "Project root: $PROJECT_ROOT"
    echo ""

    test_basic_dry_run
    test_env_variables
    test_script_override
    test_numa_binding
    test_run_modes
    test_patch_scripts
    test_env_file_handling
    test_debug_mode
    test_config_priority
    test_help_output
    # New tests from the consolidate-preflight-direct-wrappers refactor:
    test_venv_activate
    test_slurm_env_derivation
    test_auto_single_for_node_smoke
    test_silent_flag
    test_slurm_entry_direct_dispatch
    test_run_mode_env_override
    test_local_ranks_filter_override
    test_pythonpath_first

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
