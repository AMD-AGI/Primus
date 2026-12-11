#!/bin/bash
# shellcheck disable=SC2034,SC2154  # variables are shared with the sourcing runner and lib/run.sh
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# Run control shared by run_batch.sh and run_batch_multinode.sh: launching a
# run under a watchdog, labelling and stopping training containers, the checks
# made before each run, the interrupt handler, and DRY_RUN.
#
# Callers source lib/common.sh and lib/run.sh first, set PERF_MULTINODE, and
# define build_launch_argv (which sets LAUNCH_ARGV for one config).
###############################################################################

# Exit codes, so a caller (or an agent) can tell outcomes apart.
PERF_EXIT_OK=0          # every run passed
PERF_EXIT_RUN_FAILED=1  # at least one run failed or was not started
PERF_EXIT_REFUSED=2     # bad input or a failed pre-run check; nothing launched
PERF_EXIT_INTERRUPTED=130

# Print a line, and append it to the batch summary once that file exists. The
# checks below log this way rather than being piped through tee by the caller,
# so they run in the caller's shell and their results (PERF_GPU_CHECK, an
# exported NCCL_SOCKET_IFNAME) stay visible to it.
perf_log() {
    printf '%s\n' "$*" | perf_log_stream
}

perf_log_stream() {
    if [ -n "${SUMMARY_FILE:-}" ] && [ -f "$SUMMARY_FILE" ]; then
        tee -a "$SUMMARY_FILE"
    else
        cat
    fi
}

# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

# Every run is stopped when it exceeds MAX_RUN_SECONDS, or when its log has not
# grown for MAX_IDLE_SECONDS; 0 disables either limit. POLL_INTERVAL is how
# often the log is checked.
perf_check_run_limits() {
    local name
    for name in MAX_RUN_SECONDS MAX_IDLE_SECONDS POLL_INTERVAL GPU_BUSY_MIB GPU_BUSY_WAIT_SECONDS; do
        # No leading zeros: bash arithmetic reads 08 as a bad octal number.
        if ! [[ "${!name}" =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo "[ERROR] $name must be a non-negative integer, got: '${!name}'" >&2
            return 1
        fi
    done
    if [ "$POLL_INTERVAL" -lt 1 ]; then
        echo "[ERROR] POLL_INTERVAL must be at least 1, got: '$POLL_INTERVAL'" >&2
        return 1
    fi
    # MAX_ATTEMPTS_PER_CONFIG exists only in the multi-node runner.
    for name in NUM_REPS MAX_ATTEMPTS_PER_CONFIG; do
        [ -n "${!name+x}" ] || continue
        if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
            echo "[ERROR] $name must be a positive integer, got: '${!name}'" >&2
            return 1
        fi
    done
}

# PERF_RUN_LIMITS_TEXT replaces the text for a run with limits of its own.
PERF_RUN_LIMITS_TEXT=""

perf_run_limits_text() {
    if [ -n "${PERF_RUN_LIMITS_TEXT:-}" ]; then
        echo "$PERF_RUN_LIMITS_TEXT"
    else
        echo "max_run=${MAX_RUN_SECONDS}s max_idle=${MAX_IDLE_SECONDS}s poll=${POLL_INTERVAL}s (0 = no limit)"
    fi
}

# ---------------------------------------------------------------------------
# Containers
#
# Every container this tool starts carries one label,
#   primus.perf=<user>/<batch stamp>/<runner host>/<runner pid>
# so cleanup can target exactly this batch's containers, and a later batch can
# find the ones an earlier batch left behind. primus-cli keeps only the last
# value of a repeated docker option, hence a single label.
# ---------------------------------------------------------------------------

PERF_LABEL_KEY="primus.perf"
PERF_LABEL_VALUE=""

perf_init_container_label() {
    PERF_LABEL_VALUE="$(id -un)/${BATCH_TS}/$(hostname)/$$"
}

# Multi-node always launches through the container entry. Single node does
# when PRIMUS_MODE is "container" (the default); "direct" runs in-process,
# e.g. when the runner itself is already inside a container.
perf_uses_containers() {
    [ "${PERF_MULTINODE:-0}" = 1 ] && return 0
    [ "${PRIMUS_MODE%% *}" = "container" ]
}

# Run a command on every node of the batch: locally for single node, once per
# node through srun for multi-node. PERF_ON_NODES_TIMEOUT (seconds) bounds it,
# which the interrupt handler uses so cleanup cannot hang.
#
# `-n NNODES` pins exactly one task per node: spur's srun otherwise starts a
# single task, and an inherited SLURM_NTASKS* would start several. --overlap
# (not understood by spur) lets these short steps run next to, or right after,
# a training step that is still completing.
perf_on_nodes() {
    local cmd=()
    [ -n "${PERF_ON_NODES_TIMEOUT:-}" ] && cmd=(timeout -k 10 "$PERF_ON_NODES_TIMEOUT")
    if [ "${PERF_MULTINODE:-0}" = 1 ]; then
        cmd+=(srun -N "$NNODES" -n "$NNODES")
        command -v spur >/dev/null 2>&1 || cmd+=(--overlap)
        "${cmd[@]}" "$@" </dev/null
    else
        # Guarded expansion: bash < 4.4 treats an empty array as unset under set -u.
        ${cmd[@]+"${cmd[@]}"} "$@"
    fi
}

# Stop this batch's training containers on every node.
perf_stop_batch_containers() {
    perf_uses_containers || return 0
    # Single quotes are deliberate: the body runs on the target node and gets
    # the label as $1.
    # shellcheck disable=SC2016
    perf_on_nodes bash -c '
        command -v docker >/dev/null 2>&1 || exit 0
        ids=$(docker ps -q --filter "label=$1")
        [ -n "$ids" ] || exit 0
        docker stop -t 20 $ids >/dev/null 2>&1
        # --rm removes the container asynchronously, and the next run reuses
        # its name (primus-training-<job id>), so wait until it is gone.
        for _ in $(seq 1 30); do
            [ -z "$(docker ps -aq --filter "label=$1")" ] && break
            sleep 1
        done
        exit 0
    ' _ "${PERF_LABEL_KEY}=${PERF_LABEL_VALUE}" >/dev/null 2>&1 || true
}

# Stop containers that earlier batches of the current user left running, e.g.
# after a SIGKILL or a scheduler time limit: docker containers live outside
# the job, so nothing else stops them. A container whose batch is still alive
# on this host is left alone; the GPU check then refuses to share the GPUs.
perf_stop_leftover_containers() {
    perf_uses_containers || return 0
    # shellcheck disable=SC2016
    perf_on_nodes bash -c '
        command -v docker >/dev/null 2>&1 || exit 0
        key=$1 me=$2 current=$3 stopped=""
        while IFS="|" read -r id name value; do
            [ -n "$id" ] || continue
            IFS=/ read -r user stamp host pid <<< "$value"
            [ "$user" = "$me" ] || continue
            [ "$value" = "$current" ] && continue
            if [ "$host" = "$(hostname)" ] && grep -qs run_batch "/proc/$pid/cmdline"; then
                echo "[WARN] $(hostname): container $name belongs to batch $stamp, which is still running (pid $pid); not stopping it."
                continue
            fi
            echo "[INFO] $(hostname): stopping container $name left over from batch $stamp."
            docker stop -t 20 "$id" >/dev/null 2>&1
            stopped="$stopped $id"
        done < <(docker ps --filter "label=$key" --format "{{.ID}}|{{.Names}}|{{.Label \"$key\"}}" 2>/dev/null)
        # Wait for --rm to finish removing them: this batch reuses the name.
        for id in $stopped; do
            for _ in $(seq 1 30); do
                [ -z "$(docker ps -aq --filter "id=$id")" ] && break
                sleep 1
            done
        done
        exit 0
    ' _ "$PERF_LABEL_KEY" "$(id -un)" "$PERF_LABEL_VALUE" 2>/dev/null | perf_log_stream
}

# DATA_PATH: where Primus keeps what it downloads (HF_HOME is
# $DATA_PATH/huggingface: models, datasets), <checkout>/data when unset.
# runner/.primus.yaml does not forward it into the container (the perf
# primus-cli.yaml does), and neither mounts a path outside the checkout, so
# the runner does both. The mount is left out when
# the path is inside the checkout (mounted already) or a volume of the config
# file primus-cli loads: docker refuses the same mount point twice.
#
# PERF_DATA_PATH is the value the runner was given. check_batch_inputs later
# exports EXTRA_ENV's pairs, so DATA_PATH itself may then come from EXTRA_ENV;
# that one is passed on by EXTRA_ENV as before, and mounting it is up to the
# caller.
DATA_PATH="${DATA_PATH:-}"
PERF_DATA_PATH="$DATA_PATH"
PERF_DATA_ARGS=()
PERF_DATA_MOUNT=""
PERF_DATA_CHECK="<unset; Primus uses <checkout>/data>"

# The container volumes of the one config file primus-cli loads (PERF_CLI_CONFIG
# when set, else ~/.primus.yaml if it exists, else runner/.primus.yaml), read
# with primus-cli's own parser. Its "already sourced" guards are cleared, or an
# exported one would skip the definitions.
perf_config_volumes() {
    # shellcheck disable=SC2016
    env -u __PRIMUS_COMMON_SOURCED -u __PRIMUS_CONFIG_SOURCED bash -c 'PRIMUS_RUNNER_DIR=$1/runner
        source "$1/runner/lib/common.sh" && source "$1/runner/lib/config.sh" &&
            load_config_auto "$2" perf >/dev/null 2>&1 &&
            printf "%s\n" "${PRIMUS_CONFIG[container.options.volume]:-}"' _ "$PRIMUS_PATH" "${PERF_CLI_CONFIG:-}" 2>/dev/null
}

# True when the container already gets PERF_DATA_PATH at the same path.
perf_data_path_mounted() {
    local volumes entry host dest
    case "$PERF_DATA_PATH/" in "${PRIMUS_PATH%/}"/*) return 0 ;; esac
    if ! volumes=$(perf_config_volumes); then
        echo "[WARN] Could not read primus-cli's config file; assuming it does not mount DATA_PATH." >&2
        return 1
    fi
    while IFS= read -r entry; do
        IFS=: read -r host dest _ <<< "$entry"
        dest="${dest:-$host}"
        [ "${dest%/}" = "$PERF_DATA_PATH" ] && return 0
    done <<< "$volumes"
    return 1
}

# Prints the DATA_PATH value EXTRA_ENV sets (PERF_EXTRA_ENV_ARGS is parsed);
# returns 1 when it sets none.
perf_extra_env_data_path() {
    local arg value="" found=1
    for arg in ${PERF_EXTRA_ENV_ARGS[@]+"${PERF_EXTRA_ENV_ARGS[@]}"}; do
        if [[ "$arg" == DATA_PATH=* ]]; then
            value="${arg#DATA_PATH=}"
            found=0
        fi
    done
    printf '%s' "$value"
    return "$found"
}

# Checks DATA_PATH and sets PERF_DATA_ARGS, the launcher's --volume/--env for
# it. No side effects, so DRY_RUN can show them. Returns 1 to refuse.
perf_prepare_data_path() {
    local given="$PERF_DATA_PATH" extra in_extra=0
    PERF_DATA_ARGS=()
    extra=$(perf_extra_env_data_path) && in_extra=1
    if [ -z "$given" ]; then
        [ "$in_extra" = 1 ] && PERF_DATA_CHECK="${extra:-<empty>} (from EXTRA_ENV; not mounted by the runner)"
        return 0
    fi
    PERF_DATA_PATH="${given%/}"
    case "$PERF_DATA_PATH" in
        *:*)
            echo "[ERROR] DATA_PATH cannot contain ':', which separates docker volume fields: '$given'" >&2
            return 1
            ;;
        /?*) ;;
        *)
            echo "[ERROR] DATA_PATH must be an absolute path below /, got: '$given'" >&2
            return 1
            ;;
    esac
    if [ "$in_extra" = 1 ] && [ "${extra%/}" != "$PERF_DATA_PATH" ]; then
        echo "[ERROR] DATA_PATH=$given but EXTRA_ENV sets DATA_PATH=$extra; set it once." >&2
        return 1
    fi
    export DATA_PATH="$PERF_DATA_PATH"
    # Direct mode runs in this shell's environment; there is no container.
    PERF_DATA_MOUNT="no container"
    perf_uses_containers || return 0
    PERF_DATA_ARGS=(--env "DATA_PATH=$PERF_DATA_PATH")
    PERF_DATA_MOUNT="already mounted"
    if ! perf_data_path_mounted; then
        PERF_DATA_ARGS=(--volume "$PERF_DATA_PATH:$PERF_DATA_PATH" "${PERF_DATA_ARGS[@]}")
        PERF_DATA_MOUNT="mounted by the runner"
    fi
}

# Before the first run: PERF_DATA_PATH exists on every node, owned by the user
# (docker would create a missing one as root), and PERF_DATA_CHECK says where
# it is and how much room it has (a quota shows in df too). Returns 1 to refuse.
perf_ensure_data_path() {
    local free err rc=0
    [ -n "$PERF_DATA_PATH" ] || return 0
    # shellcheck disable=SC2016
    err=$(PERF_ON_NODES_TIMEOUT=120 perf_on_nodes bash -c 'mkdir -p "$1"' _ "$PERF_DATA_PATH" 2>&1 >/dev/null) || rc=$?
    if [ "$rc" != 0 ]; then
        [ "$rc" = 124 ] && err="timed out after 120 s"
        perf_log "[ERROR] DATA_PATH=$PERF_DATA_PATH cannot be created on every node: ${err:-exit code $rc}"
        return 1
    fi
    free=$(timeout -k 5 10 df -Ph "$PERF_DATA_PATH" 2>/dev/null | awk 'NR == 2 { print $4 }')
    PERF_DATA_CHECK="$PERF_DATA_PATH (${free:-?} free on $(hostname -s); $PERF_DATA_MOUNT)"
    perf_log "[INFO] DATA_PATH: $PERF_DATA_CHECK"
}

# ---------------------------------------------------------------------------
# Diffusion model cache
#
# The diffusion backend's prepare hook downloads a benchmark's checkpoints and
# dataset (tens of GB per model) into PRIMUS_HF_HOME, and without it into
# ~/cache/huggingface -- in container mode a directory that goes away with the
# container, so every run would download them again. For diffusion configs the
# runner sets PRIMUS_HF_HOME to DIFFUSION_HF_CACHE and mounts that directory
# when the container would not see it otherwise. The default is PRIMUS_HF_HOME
# when that is set, else <DATA_PATH, or <checkout>/data>/huggingface_diffusion:
# next to Primus' other downloads, in a directory of its own, as the backend
# keeps its benchmark assets apart from the generic Hugging Face cache.
# ---------------------------------------------------------------------------

DIFFUSION_HF_CACHE="${DIFFUSION_HF_CACHE:-}"
PERF_DIFFUSION_CACHE=""
PERF_DIFFUSION_ARGS=()
PERF_DIFFUSION_MOUNT=""
PERF_DIFFUSION_CACHE_CHECK="not used (no diffusion config in this batch)"

# True when <path> is <dir> or below it.
perf_path_under() {
    case "${1%/}/" in "${2%/}"/*) return 0 ;; esac
    return 1
}

# True when a selected config trains the diffusion framework.
perf_batch_has_diffusion() {
    perf_batch_has_framework diffusion
}

# Whether the batch (CONFIG_FILES) has a config of framework $1.
perf_batch_has_framework() {
    local f
    for f in ${CONFIG_FILES[@]+"${CONFIG_FILES[@]}"}; do
        # An MLPerf recipe's YAML runs in the recipe's own container (lib/mlperf.sh).
        [ -n "$(perf_mlperf_benchmark "$f")" ] && continue
        [ "$(yq -r '.modules.pre_trainer.framework // .modules.post_trainer.framework // ""' "$f" 2>/dev/null)" = "$1" ] &&
            return 0
    done
    return 1
}

# True when the container already sees PERF_DIFFUSION_CACHE: it is in the
# checkout, in the DATA_PATH the runner passes, or in a volume of the config
# file primus-cli loads.
perf_diffusion_cache_mounted() {
    local volumes entry host dest
    perf_path_under "$PERF_DIFFUSION_CACHE" "$PRIMUS_PATH" && return 0
    [ -n "$PERF_DATA_PATH" ] && perf_path_under "$PERF_DIFFUSION_CACHE" "$PERF_DATA_PATH" && return 0
    volumes=$(perf_config_volumes) || return 1
    while IFS= read -r entry; do
        [ -n "$entry" ] || continue
        IFS=: read -r host dest _ <<< "$entry"
        dest="${dest:-$host}"
        perf_path_under "$PERF_DIFFUSION_CACHE" "$dest" && return 0
    done <<< "$volumes"
    return 1
}

# Checks DIFFUSION_HF_CACHE and sets PERF_DIFFUSION_ARGS, the launcher's
# --volume/--env for a diffusion config. No side effects, so DRY_RUN can show
# them. Returns 1 to refuse.
perf_prepare_diffusion_cache() {
    local given="${DIFFUSION_HF_CACHE:-${PRIMUS_HF_HOME:-${DATA_PATH:-$PRIMUS_PATH/data}/huggingface_diffusion}}"
    PERF_DIFFUSION_ARGS=()
    PERF_DIFFUSION_CACHE=""
    perf_batch_has_diffusion || return 0
    if [ -n "$DIFFUSION_HF_CACHE" ] && perf_extra_env_sets PRIMUS_HF_HOME && [ "${DIFFUSION_HF_CACHE%/}" != "${PRIMUS_HF_HOME%/}" ]; then
        echo "[ERROR] DIFFUSION_HF_CACHE=$DIFFUSION_HF_CACHE but EXTRA_ENV sets PRIMUS_HF_HOME=$PRIMUS_HF_HOME; set it once." >&2
        return 1
    fi
    PERF_DIFFUSION_CACHE="${given%/}"
    case "$PERF_DIFFUSION_CACHE" in
        *:*)
            echo "[ERROR] DIFFUSION_HF_CACHE cannot contain ':', which separates docker volume fields: '$given'" >&2
            return 1
            ;;
        /?*) ;;
        *)
            echo "[ERROR] DIFFUSION_HF_CACHE must be an absolute path below /, got: '$given'" >&2
            return 1
            ;;
    esac
    PERF_DIFFUSION_ARGS=(--env "PRIMUS_HF_HOME=$PERF_DIFFUSION_CACHE")
    PERF_DIFFUSION_MOUNT="no container"
    perf_uses_containers || return 0
    PERF_DIFFUSION_MOUNT="already mounted"
    if ! perf_diffusion_cache_mounted; then
        PERF_DIFFUSION_ARGS=(--volume "$PERF_DIFFUSION_CACHE:$PERF_DIFFUSION_CACHE" "${PERF_DIFFUSION_ARGS[@]}")
        PERF_DIFFUSION_MOUNT="mounted by the runner"
    fi
}

# Before the first run: the cache exists, owned by the user (docker would
# create a missing one as root), and PERF_DIFFUSION_CACHE_CHECK says where it
# is and how much room it has. Returns 1 to refuse.
perf_ensure_diffusion_cache() {
    local free
    [ -n "$PERF_DIFFUSION_CACHE" ] || return 0
    if ! mkdir -p "$PERF_DIFFUSION_CACHE" 2>/dev/null || [ ! -w "$PERF_DIFFUSION_CACHE" ]; then
        perf_log "[ERROR] the diffusion model cache is not a writable directory: $PERF_DIFFUSION_CACHE"
        perf_log "        Point DIFFUSION_HF_CACHE at a directory you own."
        return 1
    fi
    free=$(timeout -k 5 10 df -Ph "$PERF_DIFFUSION_CACHE" 2>/dev/null | awk 'NR == 2 { print $4 }')
    PERF_DIFFUSION_CACHE_CHECK="$PERF_DIFFUSION_CACHE (${free:-?} free; $PERF_DIFFUSION_MOUNT)"
    perf_log "[INFO] Diffusion model cache: $PERF_DIFFUSION_CACHE_CHECK"
}

# ---------------------------------------------------------------------------
# AutoModel checkout
#
# The automodel backend's prepare hook installs AutoModel into each run's
# container from the third_party/Automodel submodule (images ship none, or
# another commit), and stops the run when the checkout is missing. Every
# automodel run of a batch would then fail the same way, so a missing checkout
# refuses the batch instead. AUTOMODEL_PATH / BACKEND_PATH (another
# checkout), AUTOMODEL_REINSTALL=0 or PRIMUS_SKIP_PIP=1 (keep the image's copy)
# in the run's environment take the install out of the submodule's hands, and
# skip the check.
# ---------------------------------------------------------------------------

PERF_AUTOMODEL_SUBMODULE="third_party/Automodel"

# The value of variable $1 in the run's environment: EXTRA_ENV's (exported by
# check_batch_inputs), or in direct mode this shell's. Returns 1 when the run
# does not get it.
perf_run_env_value() {
    perf_extra_env_sets "$1" || ! perf_uses_containers || return 1
    [ -n "${!1+x}" ] || return 1
    printf '%s' "${!1}"
}

perf_check_automodel_checkout() {
    local value
    perf_batch_has_framework automodel || return 0
    value=$(perf_run_env_value AUTOMODEL_PATH) && [ -n "$value" ] && return 0
    value=$(perf_run_env_value BACKEND_PATH) && [ -n "$value" ] && return 0
    [ "$(perf_run_env_value AUTOMODEL_REINSTALL)" = 0 ] && return 0
    [ "$(perf_run_env_value PRIMUS_SKIP_PIP)" = 1 ] && return 0
    [ -f "$PRIMUS_PATH/$PERF_AUTOMODEL_SUBMODULE/pyproject.toml" ] && return 0
    echo "[ERROR] the automodel configs install AutoModel from $PERF_AUTOMODEL_SUBMODULE, which is not checked out:" >&2
    echo "            git -C $PRIMUS_PATH submodule update --init $PERF_AUTOMODEL_SUBMODULE" >&2
    echo "        (EXTRA_ENV=\"AUTOMODEL_REINSTALL=0\" uses an AutoModel the image already has instead.)" >&2
    return 1
}

# The Hugging Face downloads of the automodel runs. A config's model
# (pretrained_model_name_or_path) is downloaded into $DATA_PATH/huggingface/hub:
# its JSON files when the backend initialises it randomly (the
# automodel.models.config_only_download patch), the whole repository -- 54 to
# 118 GB with the weights and encoders -- otherwise. At the end of the batch
# (also an interrupted one) the runner removes the repositories that were not
# in that cache before the batch, so none of it stays behind; a cache you
# filled yourself is left alone. AUTOMODEL_KEEP_HF_CACHE=1 keeps them. They
# belong to the container's root, so the removal (lib/hf_cache_prune.py) runs
# in a container. A cache that the run's environment moves (HF_HOME,
# HF_HUB_CACHE) is not touched. A repository that was absent at the start and
# that another job on the same DATA_PATH downloaded meanwhile is removed too,
# and that job downloads it again.
AUTOMODEL_KEEP_HF_CACHE="${AUTOMODEL_KEEP_HF_CACHE:-0}"
PERF_AUTOMODEL_HF_HUB=""
PERF_AUTOMODEL_HF_REPOS=()
PERF_AUTOMODEL_HF_PRUNE=()
PERF_AUTOMODEL_HF_TEXT=""

# The Hub ids of the batch's automodel models, one per line: the config's
# model.pretrained_model_name_or_path, else its model preset's. Local paths
# are left out.
perf_automodel_model_ids() {
    local f train_module id preset
    for f in ${CONFIG_FILES[@]+"${CONFIG_FILES[@]}"}; do
        [ -n "$(perf_mlperf_benchmark "$f")" ] && continue
        train_module=$(detect_train_module "$f")
        [ "$(yq_or_na ".modules.$train_module.framework" "$f")" = automodel ] || continue
        id=$(perf_config_value ".modules.$train_module.overrides.model.pretrained_model_name_or_path" "$f")
        if [ "$id" = N/A ]; then
            preset="$PRIMUS_PATH/primus/configs/models/automodel/$(yq_or_na ".modules.$train_module.model" "$f")"
            [ -f "$preset" ] && id=$(yq_or_na '.model.pretrained_model_name_or_path' "$preset")
        fi
        [[ "$id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$ ]] && echo "$id"
    done | sort -u
}

# Sets PERF_AUTOMODEL_HF_HUB (the cache the containers use),
# PERF_AUTOMODEL_HF_REPOS (the folder each model gets there) and
# PERF_AUTOMODEL_HF_TEXT. No side effects.
perf_automodel_hf_prepare() {
    local id data name
    PERF_AUTOMODEL_HF_HUB=""
    PERF_AUTOMODEL_HF_REPOS=()
    PERF_AUTOMODEL_HF_TEXT="not used (no automodel config in this batch)"
    perf_batch_has_framework automodel || return 0
    if [ "$AUTOMODEL_KEEP_HF_CACHE" = 1 ]; then
        PERF_AUTOMODEL_HF_TEXT="kept (AUTOMODEL_KEEP_HF_CACHE=1)"
        return 0
    fi
    for name in HF_HOME HF_HUB_CACHE; do
        if perf_run_env_value "$name" >/dev/null; then
            PERF_AUTOMODEL_HF_TEXT="kept (the run's environment sets $name)"
            return 0
        fi
    done
    data="$PERF_DATA_PATH"
    [ -n "$data" ] || data=$(perf_extra_env_data_path) || data="$PRIMUS_PATH/data"
    PERF_AUTOMODEL_HF_HUB="${data%/}/huggingface/hub"
    while IFS= read -r id; do
        [ -n "$id" ] && PERF_AUTOMODEL_HF_REPOS+=( "models--${id//\//--}" )
    done < <(perf_automodel_model_ids)
    PERF_AUTOMODEL_HF_TEXT="the ones the batch downloads are removed at its end, from $PERF_AUTOMODEL_HF_HUB (AUTOMODEL_KEEP_HF_CACHE=1 keeps them)"
}

# Before the first run: which of those folders the batch will download, i.e.
# the ones the cache does not hold yet.
perf_automodel_hf_record() {
    local repo
    PERF_AUTOMODEL_HF_PRUNE=()
    for repo in ${PERF_AUTOMODEL_HF_REPOS[@]+"${PERF_AUTOMODEL_HF_REPOS[@]}"}; do
        [ -e "$PERF_AUTOMODEL_HF_HUB/$repo" ] || PERF_AUTOMODEL_HF_PRUNE+=( "$repo" )
    done
}

# At the end of the batch: remove what it downloaded. A removal that failed or
# was cut short keeps its list, and the next call (the interrupt handler's)
# runs it again in full: the prune finds a repository's shared files from their
# .refs, also once its folder is gone. <seconds> bounds the removal (default
# 600); the interrupt handler, where Ctrl+C no longer stops it, passes less.
PERF_AUTOMODEL_HF_RETRY=0

perf_automodel_hf_cleanup() {
    local limit="${1:-600}" repo present=() script out rc=0
    for repo in ${PERF_AUTOMODEL_HF_PRUNE[@]+"${PERF_AUTOMODEL_HF_PRUNE[@]}"}; do
        if [ "$PERF_AUTOMODEL_HF_RETRY" = 1 ] || [ -e "$PERF_AUTOMODEL_HF_HUB/$repo" ]; then
            present+=( "$repo" )
        fi
    done
    [ "${#present[@]}" -gt 0 ] || return 0
    script="$(dirname "${BASH_SOURCE[0]}")/hf_cache_prune.py"
    perf_log "[INFO] automodel: removing the Hugging Face downloads of this batch from $PERF_AUTOMODEL_HF_HUB: ${present[*]}"
    # Until it has succeeded: an interrupt here runs this again from the handler.
    PERF_AUTOMODEL_HF_PRUNE=( "${present[@]}" )
    PERF_AUTOMODEL_HF_RETRY=1
    if perf_uses_containers; then
        out=$(timeout -k 10 "$limit" docker run --rm -i --label "${PERF_LABEL_KEY}=${PERF_LABEL_VALUE}" \
            --entrypoint python3 -v "$PERF_AUTOMODEL_HF_HUB:$PERF_AUTOMODEL_HF_HUB" "$DOCKER_IMAGE" \
            - "$PERF_AUTOMODEL_HF_HUB" "${present[@]}" < "$script" 2>&1) || rc=$?
    else
        out=$(timeout -k 10 "$limit" python3 "$script" "$PERF_AUTOMODEL_HF_HUB" "${present[@]}" 2>&1) || rc=$?
    fi
    # shellcheck disable=SC2001  # indents every line of a multi-line value
    sed 's/^/        /' <<< "$out" | perf_log_stream
    if [ "$rc" = 0 ]; then
        PERF_AUTOMODEL_HF_PRUNE=()
        PERF_AUTOMODEL_HF_RETRY=0
    else
        perf_log "[WARN] automodel: the Hugging Face downloads were not all removed (exit $rc); they stay in $PERF_AUTOMODEL_HF_HUB."
    fi
}

# Make sure every node has the image before the first run. Without this the
# first `docker run` pulls it, which both counts against the run limits (a
# silent multi-GB pull can trip MAX_IDLE_SECONDS) and leaves the image digest
# unknown until then. PULL_IMAGE=1 pulls even when the tag is present, to
# replace a stale or locally re-tagged copy with the registry's.
#
# Every node must then hold the same image: the same tag can name different
# images on different nodes, and a multi-node run mixing them measures
# neither. Mismatching image IDs refuse the batch.
#
# Private images: like runner/primus-cli-container.sh, log in first when
# DOCKER_LOGIN_KEY / DOCKER_LOGIN_USER (/ DOCKER_LOGIN_REGISTRY) are set. The
# key is read from the environment, never passed on a command line.
PULL_IMAGE="${PULL_IMAGE:-0}"
PERF_IMAGE_CHECK="not checked"

perf_ensure_image() {
    local out rc ids pull=0 reported nodes
    perf_uses_containers || return 0
    [ -n "${DOCKER_IMAGE:-}" ] || return 0
    case "${PULL_IMAGE,,}" in
        1|true|yes) pull=1 ;;
    esac
    nodes=$([ "${PERF_MULTINODE:-0}" = 1 ] && echo "$NNODES" || echo 1)
    # The per-node output only arrives once every node is done, so say up
    # front that a pull may be about to take a while.
    perf_log "[INFO] Checking $DOCKER_IMAGE on $nodes node(s); missing copies are pulled first, which can take minutes."
    # shellcheck disable=SC2016
    out=$(perf_on_nodes bash -c '
        if ! command -v docker >/dev/null 2>&1; then
            echo "[WARN] $(hostname): docker not found; image presence not checked."
            exit 0
        fi
        if [ "$2" = 1 ] || ! docker image inspect "$1" >/dev/null 2>&1; then
            if [ -n "${DOCKER_LOGIN_KEY:-}" ] && [ -n "${DOCKER_LOGIN_USER:-}" ]; then
                printf "%s" "$DOCKER_LOGIN_KEY" | docker login ${DOCKER_LOGIN_REGISTRY:+"$DOCKER_LOGIN_REGISTRY"} \
                    -u "$DOCKER_LOGIN_USER" --password-stdin >/dev/null 2>&1 ||
                    echo "[WARN] $(hostname): docker login as $DOCKER_LOGIN_USER failed."
            fi
            echo "[INFO] $(hostname): pulling $1 before the batch starts."
            if ! docker pull -q "$1" >/dev/null; then
                echo "[ERROR] $(hostname): docker pull $1 failed."
                exit 1
            fi
        fi
        echo "IMAGE_ID $(hostname) $(docker image inspect --format "{{.Id}}" "$1" 2>/dev/null)"
    ' _ "$DOCKER_IMAGE" "$pull" 2>&1)
    rc=$?
    grep -v 'IMAGE_ID ' <<< "$out" | sed '/^$/d' | perf_log_stream
    [ "$rc" -eq 0 ] || return 1

    # "<host> <id>" per node that answered with an ID; tolerant of a prefix
    # srun may put on each line (SLURM_LABELIO).
    reported=$(awk '{ for (i = 1; i < NF; i++) if ($i == "IMAGE_ID") { if ($(i + 2) != "") print $(i + 1), $(i + 2); next } }' <<< "$out")
    ids=$(awk '{ print $2 }' <<< "$reported" | sed '/^$/d' | sort -u)
    if [ "$(sed '/^$/d' <<< "$ids" | wc -l)" -gt 1 ]; then
        perf_log "[ERROR] $DOCKER_IMAGE is a different image on different nodes:"
        # shellcheck disable=SC2001  # indents every line of a multi-line value
        sed 's/^/          /' <<< "$reported" | perf_log_stream
        perf_log "        Rerun with PULL_IMAGE=1 to pull the registry's copy on every node."
        return 1
    fi
    PERF_IMAGE_ID=$(head -1 <<< "$ids")
    if [ "$(sed '/^$/d' <<< "$reported" | wc -l)" -lt "$nodes" ]; then
        perf_log "[WARN] only $(sed '/^$/d' <<< "$reported" | wc -l) of $nodes node(s) reported an image ID; the same-image check is incomplete."
        PERF_IMAGE_CHECK="incomplete ($(sed '/^$/d' <<< "$reported" | wc -l) of $nodes nodes reported an ID)"
    else
        PERF_IMAGE_CHECK="same on all $nodes node(s)"
    fi
}

# ---------------------------------------------------------------------------
# GPU check
#
# A run sharing its GPUs with another process reports numbers that mean
# nothing, or dies with an out-of-memory error that looks like its own. So a
# run only starts when no GPU has more than GPU_BUSY_MIB of memory in use
# (idle MI355X GPUs show about 280 MiB). ALLOW_BUSY_GPUS=1 overrides this.
# ---------------------------------------------------------------------------

GPU_BUSY_MIB="${GPU_BUSY_MIB:-2048}"
GPU_BUSY_WAIT_SECONDS="${GPU_BUSY_WAIT_SECONDS:-60}"
ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"
PERF_GPU_CHECK="not checked yet"

# One "<gpu> <MiB in use>" line per GPU on this node; nothing when the memory
# cannot be read. Shipped to remote nodes as source text, so it must stay
# self-contained.
#
# amd-smi / rocm-smi come first: they only see the GPUs this job was given.
# A Slurm step started without the GPUs as a resource (how the multi-node
# check reaches the other nodes) sees none through them, so the amdgpu
# driver's counters in sysfs are the fallback. Device cgroups do not cover
# sysfs, so that fallback covers every GPU on the node, including another
# job's on a shared node.
perf_gpu_vram_used() {
    local tool readings f card used
    if command -v amd-smi >/dev/null 2>&1; then
        tool=amd-smi
    elif command -v rocm-smi >/dev/null 2>&1; then
        tool=rocm-smi
    fi
    if [ -n "${tool:-}" ]; then
        readings=$(perf_gpu_vram_from_tool "$tool")
        if [ -n "$readings" ]; then
            echo "$readings"
            return 0
        fi
    fi
    for f in /sys/class/drm/card*/device/mem_info_vram_used; do
        [ -r "$f" ] || continue
        used=$(cat "$f" 2>/dev/null </dev/null) || continue
        card=${f#/sys/class/drm/}
        card=${card%%/*}
        echo "${card}($(basename "$(readlink -f "/sys/class/drm/$card/device")")) $((used / 1048576))"
    done
}

perf_gpu_vram_from_tool() {
    local tool="$1"
    if [ "$tool" = amd-smi ]; then
        amd-smi metric --mem-usage --json 2>/dev/null </dev/null
    else
        rocm-smi --showmeminfo vram --json 2>/dev/null </dev/null
    fi | python3 -c '
import json, sys
tool = sys.argv[1]
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
scale = {"B": 1.0 / 2**20, "KB": 1.0 / 2**10, "KIB": 1.0 / 2**10, "MB": 1, "MIB": 1, "GB": 2**10, "GIB": 2**10}
if tool == "amd-smi":
    gpus = data.get("gpu_data", []) if isinstance(data, dict) else data
    for g in gpus:
        used = ((g.get("mem_usage") or {}).get("used_vram")) or {}
        value = used.get("value")
        if isinstance(value, (int, float)):
            print(g.get("gpu"), int(value * scale.get(str(used.get("unit", "MB")).upper(), 1)))
else:
    for card, fields in sorted(data.items()):
        used = fields.get("VRAM Total Used Memory (B)") if isinstance(fields, dict) else None
        if used is not None:
            print(card.replace("card", ""), int(int(used) / 2**20))
' "$tool" 2>/dev/null
}

# Sets PERF_GPU_CHECK to a one-line description and returns 1 if any GPU is
# busy. Not being able to check (no amd-smi / rocm-smi, or no GPUs visible)
# is recorded and does not block the run.
perf_check_gpus_idle_once() {
    local report busy max
    report=$(perf_on_nodes bash -c "$(declare -f perf_gpu_vram_used perf_gpu_vram_from_tool); h=\$(hostname); perf_gpu_vram_used | sed \"s/^/\$h /\"" 2>/dev/null)
    if [ -z "$report" ]; then
        PERF_GPU_CHECK="not checked (no GPU memory readings from sysfs, amd-smi or rocm-smi)"
        return 0
    fi
    max=$(awk '$3 > m { m = $3 } END { print m + 0 }' <<< "$report")
    busy=$(awk -v t="$GPU_BUSY_MIB" '$3 > t { printf "%s GPU %s: %s MiB in use\n", $1, $2, $3 }' <<< "$report")
    if [ -z "$busy" ]; then
        PERF_GPU_CHECK="idle ($(wc -l <<< "$report") GPUs, at most ${max} MiB in use; threshold ${GPU_BUSY_MIB} MiB)"
        return 0
    fi
    PERF_GPU_CHECK="busy (at most ${max} MiB in use; threshold ${GPU_BUSY_MIB} MiB)"
    PERF_GPU_BUSY_REPORT="$busy"
    return 1
}

# Get the GPUs ready for the next run: stop this tool's leftover containers,
# then wait up to GPU_BUSY_WAIT_SECONDS for memory to be released (a container
# that just exited can take a few seconds). Returns 1, after explaining why,
# when the GPUs are still busy.
perf_prepare_gpus() {
    local waited=0
    PERF_GPU_BUSY_REPORT=""
    perf_stop_batch_containers
    perf_stop_leftover_containers
    until perf_check_gpus_idle_once; do
        if [ "$ALLOW_BUSY_GPUS" = 1 ]; then
            perf_log "[WARN] GPUs are in use, continuing because ALLOW_BUSY_GPUS=1:"
            # shellcheck disable=SC2001  # indents every line of a multi-line value
            sed 's/^/         /' <<< "$PERF_GPU_BUSY_REPORT" | perf_log_stream
            PERF_GPU_CHECK="$PERF_GPU_CHECK; ALLOW_BUSY_GPUS=1"
            return 0
        fi
        if [ "$waited" -ge "$GPU_BUSY_WAIT_SECONDS" ]; then
            perf_log "[ERROR] GPUs are in use by something other than this batch:"
            # shellcheck disable=SC2001  # indents every line of a multi-line value
            sed 's/^/          /' <<< "$PERF_GPU_BUSY_REPORT" | perf_log_stream
            perf_log "        Running containers:"
            # shellcheck disable=SC2016
            perf_on_nodes bash -c 'command -v docker >/dev/null 2>&1 && docker ps --format "$(hostname) {{.Names}}  {{.Image}}  {{.Status}}"' 2>/dev/null |
                sed 's/^/          /' | perf_log_stream
            perf_log "        Free the GPUs, or set ALLOW_BUSY_GPUS=1 to run anyway (results may be meaningless)."
            return 1
        fi
        # Backgrounded so a Ctrl+C is handled at once rather than after it.
        sleep 5 &
        wait $!
        waited=$((waited + 5))
    done
}

# ---------------------------------------------------------------------------
# NCCL / Gloo socket interface
#
# When NCCL_SOCKET_IFNAME is unset, Primus picks the interface that owns the
# first address of `hostname -I`, which is docker0 on some nodes; RCCL then
# fails at its first collective, even on a single node. Bridges and loopback
# are refused outright, and an unusable automatic pick is replaced by the
# default-route interface.
# ---------------------------------------------------------------------------

PERF_NIC_CHECK="not checked yet"

perf_is_bad_ifname() {
    case "$1" in
        lo|docker*|br-*|veth*|virbr*|cni*|flannel*) return 0 ;;
    esac
    return 1
}

# True when a NCCL/Gloo interface setting selects a bridge or loopback. The
# value can be a comma list, optionally with `=` (exact match) per entry; a
# leading `^` makes it an exclusion list, which never selects one.
perf_ifname_setting_is_bad() {
    local entry entries
    [ "${1#^}" = "$1" ] || return 1
    IFS=',' read -r -a entries <<< "$1"
    for entry in ${entries[@]+"${entries[@]}"}; do
        perf_is_bad_ifname "${entry#=}" && return 0
    done
    return 1
}

perf_check_socket_ifname() {
    local var picked route
    for var in NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME; do
        if [ -n "${!var:-}" ] && perf_ifname_setting_is_bad "${!var}"; then
            perf_log "[ERROR] $var=${!var} selects a bridge or loopback interface; RCCL/Gloo cannot bootstrap over it."
            perf_log "        Export a real NIC instead (see \`ip -br addr\`), e.g. $var=eno0."
            return 1
        fi
    done
    if [ -n "${NCCL_SOCKET_IFNAME:-}" ]; then
        PERF_NIC_CHECK="NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME (set in the environment or by the runner)"
        return 0
    fi
    if ! command -v ip >/dev/null 2>&1; then
        PERF_NIC_CHECK="not checked (no ip command); Primus auto-detects"
        return 0
    fi

    picked=$(bash "$PRIMUS_PATH/runner/helpers/envs/get_ip_interface.sh" 2>/dev/null | head -1)
    if [ -n "$picked" ] && ! perf_is_bad_ifname "$picked"; then
        PERF_NIC_CHECK="$picked (Primus auto-detection)"
        return 0
    fi

    route=$(ip route get 1.1.1.1 2>/dev/null | awk '{ for (i = 1; i < NF; i++) if ($i == "dev") { print $(i + 1); exit } }')
    if [ -n "$route" ] && ! perf_is_bad_ifname "$route"; then
        export NCCL_SOCKET_IFNAME="$route"
        export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$route}"
        perf_log "[INFO] Primus would pick '${picked:-nothing}' for NCCL/Gloo; using the default-route interface '$route' instead."
        PERF_NIC_CHECK="$route (default route; Primus would have picked '${picked:-nothing}')"
        return 0
    fi

    perf_log "[ERROR] no usable NCCL/Gloo interface: Primus would pick '${picked:-nothing}' and there is no default-route interface."
    perf_log "        Export NCCL_SOCKET_IFNAME (and GLOO_SOCKET_IFNAME) with a real NIC from \`ip -br addr\`."
    return 1
}

# ---------------------------------------------------------------------------
# Checks before the first run. Logs what it does; returns 1 to refuse.
# ---------------------------------------------------------------------------

perf_preflight() {
    perf_log "[INFO] Pre-run checks: DATA_PATH, image, leftover containers, GPU memory, NCCL interface."
    perf_ensure_data_path || return 1
    perf_ensure_diffusion_cache || return 1
    perf_automodel_hf_record
    if ! perf_ensure_image; then
        perf_log "[ERROR] the image check failed (see above)."
        return 1
    fi
    perf_prepare_gpus || return 1
    perf_log "[INFO] GPU check: $PERF_GPU_CHECK"
    perf_check_socket_ifname || return 1
    perf_log "[INFO] NCCL interface: $PERF_NIC_CHECK"
}

# ---------------------------------------------------------------------------
# Launch under a watchdog
#
# The launcher runs in its own session (setsid), so its PID is also its
# process-group ID and one signal reaches primus-cli, docker and (multi-node)
# the local srun holding the Slurm step. Output goes through
# perf_redact_stream into the log; the terminal follows the log with tail.
#
# Sets RUN_EXIT_CODE, RUN_ELAPSED and RUN_FAILURE_REASON ("none" on success,
# otherwise "<category>: <detail>" with category timeout, idle, fail_pattern,
# signal or exit). When the run exits non-zero on its own and PERF_REASON_FN
# names a function, that function gets the log path and may print a more
# specific reason (diffusion_dlrm lists its failed steps this way). When
# PERF_SECTION_FN names a function, what it prints for the log goes between the
# run output and the footer (the mlperf backend's MLPerf log, lib/mlperf.sh).
# ---------------------------------------------------------------------------

RUN_PID=""
TAIL_PID=""
CURRENT_RESULT_FILE=""
CURRENT_RUN_START=0
FAIL_PATTERN="${FAIL_PATTERN:-}"
PERF_REASON_FN=""
PERF_SECTION_FN=""

perf_exit_reason() {
    local code="$1" sig
    if [ "$code" -eq 0 ]; then
        echo "none"
    elif [ "$code" -gt 128 ] && [ "$code" -lt 160 ]; then
        sig=$(kill -l $((code - 128)) 2>/dev/null)
        echo "signal: killed by SIG${sig:-$((code - 128))} (exit $code)"
    else
        echo "exit: launcher exited with code $code"
    fi
}

# Stop a run: SIGTERM to its process group, SIGKILL to whatever in the group
# is still alive after 10 s, then stop its containers, since `docker run`
# losing its client leaves the container up.
perf_kill_run() {
    local pid="$1" i
    if [ -n "$pid" ]; then
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
    fi
    perf_stop_batch_containers
}

# perf_launch_with_watchdog <result_file> <first output line of the log>
# Also writes the run's footer, so a finished run always gets one.
perf_launch_with_watchdog() {
    local result_file="$1" first_line="$2"
    local start end now size last_size last_change tick=0 reason="" refined=""
    # Run inside the new session: the launcher's output, with secret values
    # masked, appended to the log. The filter ignores the stop signals, so
    # what the launcher prints while shutting down still reaches the log; it
    # ends at EOF or with the final SIGKILL. PIPESTATUS[0] is the launcher's
    # exit code.
    local runner_cmd
    # shellcheck disable=SC2016  # $@ expands in the launched shell, not here
    runner_cmd="$(declare -f perf_redact_stream)"'
        set -o pipefail
        "$@" 2>&1 | { trap "" TERM INT HUP; perf_redact_stream; } >> "$PERF_RUN_LOG"
        exit "${PIPESTATUS[0]}"'

    # --pid: the terminal mirror exits with the runner, even after a SIGKILL.
    tail --pid=$$ -n +"$first_line" -F "$result_file" 2>/dev/null &
    TAIL_PID=$!

    start=$(date +%s)
    last_change=$start
    last_size=$(stat -c %s "$result_file" 2>/dev/null || echo 0)
    CURRENT_RESULT_FILE="$result_file"
    CURRENT_RUN_START=$start

    # Lets the interrupt handler adopt $! should a signal land between the
    # launch and the RUN_PID assignment.
    PERF_LAUNCHING=1
    if command -v setsid >/dev/null 2>&1; then
        PERF_RUN_LOG="$result_file" setsid bash -c "$runner_cmd" _ "${LAUNCH_ARGV[@]}" &
    else
        # Without setsid only the launcher itself can be signalled; the time
        # limits and container cleanup still apply.
        PERF_RUN_LOG="$result_file" bash -c "$runner_cmd" _ "${LAUNCH_ARGV[@]}" &
    fi
    RUN_PID=$!
    PERF_LAUNCHING=0

    while kill -0 "$RUN_PID" 2>/dev/null; do
        sleep 1
        tick=$((tick + 1))
        [ $((tick % POLL_INTERVAL)) -eq 0 ] || continue

        now=$(date +%s)
        size=$(stat -c %s "$result_file" 2>/dev/null || echo 0)
        if [ "$size" != "$last_size" ]; then
            last_size=$size
            last_change=$now
        fi

        # FAIL_PATTERN is matched against the run output only, never the
        # banner or the config dump above it. Not a pipeline: with pipefail,
        # grep -q exiting at the first match makes tail fail with SIGPIPE.
        if [ -n "$FAIL_PATTERN" ] && grep -qE -- "$FAIL_PATTERN" < <(tail -n +"$first_line" "$result_file" 2>/dev/null); then
            reason="fail_pattern: failure text matching FAIL_PATTERN appeared in the output"
        elif [ "$MAX_RUN_SECONDS" -gt 0 ] && [ $((now - start)) -ge "$MAX_RUN_SECONDS" ]; then
            reason="timeout: still running after MAX_RUN_SECONDS=${MAX_RUN_SECONDS}s"
        elif [ "$MAX_IDLE_SECONDS" -gt 0 ] && [ $((now - last_change)) -ge "$MAX_IDLE_SECONDS" ]; then
            reason="idle: no new output for MAX_IDLE_SECONDS=${MAX_IDLE_SECONDS}s"
        fi

        if [ -n "$reason" ]; then
            # The run may have ended between the checks; then it decides.
            if ! kill -0 "$RUN_PID" 2>/dev/null; then
                reason=""
                break
            fi
            {
                echo ""
                echo ">>> [$(date '+%H:%M:%S')] Stopping the run: $reason"
            } | tee -a "$result_file" >> "$SUMMARY_FILE"
            perf_kill_run "$RUN_PID"
            break
        fi
    done

    wait "$RUN_PID" 2>/dev/null
    RUN_EXIT_CODE=$?
    end=$(date +%s)
    RUN_ELAPSED=$((end - start))
    if [ -z "$reason" ] && [ "$RUN_EXIT_CODE" -ne 0 ] && [ -n "${PERF_REASON_FN:-}" ]; then
        refined=$("$PERF_REASON_FN" "$result_file" 2>/dev/null)
    fi
    RUN_FAILURE_REASON="${reason:-${refined:-$(perf_exit_reason "$RUN_EXIT_CODE")}}"
    # From here an interrupt records this result rather than "interrupted".
    PERF_RUN_DONE=1
    # A background child the launcher left behind must not outlive the run.
    local group=$RUN_PID
    kill -TERM -- "-$group" 2>/dev/null
    RUN_PID=""

    local section="" extra=""
    if [ "$RUN_FAILURE_REASON" != "none" ]; then
        section=$(perf_failing_rank_section "$result_file" "$start")
    fi
    if [ -n "${PERF_SECTION_FN:-}" ]; then
        extra=$("$PERF_SECTION_FN" "$result_file" 2>/dev/null)
        [ -n "$extra" ] && section="${section:+$section$'\n\n'}$extra"
    fi
    print_per_run_footer "$result_file" "$RUN_EXIT_CODE" "$RUN_ELAPSED" "$RUN_FAILURE_REASON" "$section"
    CURRENT_RESULT_FILE=""
    PERF_RUN_DONE=0

    # Let tail print the last lines before stopping it, and give stragglers
    # the same second before SIGKILL.
    sleep 1
    kill -KILL -- "-$group" 2>/dev/null
    kill "$TAIL_PID" 2>/dev/null
    wait "$TAIL_PID" 2>/dev/null
    TAIL_PID=""
}

# ---------------------------------------------------------------------------
# The failing rank's own log
#
# torchrun passes on the output of local rank 0 only (and the last local rank
# of the last node), so when another rank fails first, its error is not in
# the run log. torchrun's summary names that rank, and Primus writes each
# rank's ERROR records to <workspace>/.../rank-<N>/error.log; failure.py finds
# that file and prints this run's records as a section for the log.
# FAILING_RANK_OUTPUT=0 turns this off.
# ---------------------------------------------------------------------------

FAILING_RANK_OUTPUT="${FAILING_RANK_OUTPUT:-1}"

# perf_failing_rank_section <log> <run start, epoch seconds>
perf_failing_rank_section() {
    local result_file="$1" since="$2" spec out=""
    [ "$FAILING_RANK_OUTPUT" = 1 ] || return 0
    command -v python3 >/dev/null 2>&1 || return 0
    spec=$(timeout -k 5 60 python3 "$SCRIPT_DIR/failure.py" failing-rank \
        --log "$result_file" --primus-path "$PRIMUS_PATH" --since "$since" 2>/dev/null)
    [ -n "$spec" ] || return 0
    # The file is on the node the rank ran on, unless the workspace is shared;
    # each node looks, and the first section printed wins.
    if [ "${PERF_MULTINODE:-0}" = 1 ]; then
        out=$(PERF_ON_NODES_TIMEOUT=90 perf_on_nodes python3 "$SCRIPT_DIR/failure.py" rank-log \
            --spec "$spec" --this-host-only 2>/dev/null |
            awk '/Begin Failing Rank Output/ { n++ } n == 1 { print } /End Failing Rank Output/ && n == 1 { exit }')
    fi
    if [ -z "$out" ]; then
        out=$(timeout -k 5 60 python3 "$SCRIPT_DIR/failure.py" rank-log --spec "$spec" 2>/dev/null)
    fi
    printf '%s' "$out"
}

# ---------------------------------------------------------------------------
# Why a run failed, and whether another attempt can help
# ---------------------------------------------------------------------------

RETRY_ALL_FAILURES="${RETRY_ALL_FAILURES:-0}"
PERF_VERDICT=""
PERF_VERDICT_REASON=""
PERF_VERDICT_RECURS=0

# Exceptions a config or the code raises, not the cluster: during setup they
# recur on every attempt. RuntimeError, OSError, ImportError (a half-synced
# checkout, a shared library) and the distributed errors are left out, as a
# rendezvous, network or file system hiccup raises those too, and so is any
# message that reads like one.
PERF_CONFIG_ERRORS="AssertionError ValueError KeyError TypeError AttributeError IndexError ZeroDivisionError NotImplementedError ModuleNotFoundError"
PERF_TRANSIENT_WORDS_RE='connection|timed out|timeout|temporarily|unavailable|address already in use|eaddrinuse|stale file handle|broken pipe'

# perf_failure_verdict <log>: PERF_VERDICT is the extractor's reading of a
# failed run, e.g. "python_error at setup: AssertionError: ...", empty when it
# cannot tell, and PERF_VERDICT_REASON its failure_reason. PERF_VERDICT_RECURS
# is 1 when another attempt would fail the same way: a config error during
# setup (PERF_CONFIG_ERRORS, or an omegaconf, hydra or yaml one) that a
# traceback shows as the exception that stopped the run, or an unusable NIC.
perf_failure_verdict() {
    local log="$1" status="" reason="" failed_at="" from_traceback="" detail="" exception
    PERF_VERDICT=""
    PERF_VERDICT_REASON=""
    PERF_VERDICT_RECURS=0
    command -v python3 >/dev/null 2>&1 || return 0
    IFS=$'\x1f' read -r status reason failed_at from_traceback detail < <(
        timeout -k 5 120 python3 "$SCRIPT_DIR/extract_results.py" --verdict "$log" 2>/dev/null
    )
    [ -n "$reason" ] || return 0
    PERF_VERDICT="${reason}${failed_at:+ at $failed_at}${detail:+: $detail}"
    PERF_VERDICT_REASON="$reason"
    case "$reason" in
        nic_error) PERF_VERDICT_RECURS=1 ;;
        python_error)
            exception="${detail%%[: (]*}"
            if [ "$failed_at" = setup ] && [ "$from_traceback" = yes ] && ! [[ "${detail,,}" =~ $PERF_TRANSIENT_WORDS_RE ]] &&
                { [[ " $PERF_CONFIG_ERRORS " == *" ${exception##*.} "* ]] ||
                [[ "$exception" == omegaconf.* || "$exception" == hydra.* || "$exception" == yaml.* ]]; }; then
                PERF_VERDICT_RECURS=1
            fi
            ;;
    esac
    return 0
}

# perf_print_cause <log> <runner's failure reason>: the cause line under a
# [FAIL] line, unless it would only repeat the runner's own verdict.
perf_print_cause() {
    perf_failure_verdict "$1"
    if [ -n "$PERF_VERDICT" ] && [ "$PERF_VERDICT_REASON" != "${2%%:*}" ]; then
        echo "                           cause: $PERF_VERDICT" | tee -a "$SUMMARY_FILE"
    fi
}

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

# Refresh results.csv / results.json from every log in RESULT_DIR. EXTRACT=0
# skips it. A failure is reported but never changes the batch's exit code.
#
# Called from the interrupt handler too, which ignores INT/TERM; children
# inherit that, so the default handling is restored for the extractor, and a
# time limit keeps it from holding up the exit.
perf_extract_results() {
    local out rc
    [ "${EXTRACT:-1}" != 0 ] || return 0
    if ! command -v python3 >/dev/null 2>&1; then
        perf_log "[WARN] python3 not found; results.csv / results.json not written."
        return 0
    fi
    out=$(trap - INT TERM HUP; timeout -k 10 600 python3 "$SCRIPT_DIR/extract_results.py" --quiet "$RESULT_DIR" 2>&1)
    rc=$?
    [ -n "$out" ] && perf_log "$out"
    if [ "$rc" -eq 3 ]; then
        # The extractor's own code for "no run logs here yet".
        perf_log "[INFO] no run logs in $RESULT_DIR yet; results.csv / results.json not written."
        return 0
    elif [ "$rc" -ne 0 ]; then
        perf_log "[WARN] result extraction reported errors (see above); rerun: python3 $SCRIPT_DIR/extract_results.py $RESULT_DIR"
    fi
    perf_write_report
}

# report.xlsx from the results just extracted; REPORT=0 skips it. Never
# installs pandas or XlsxWriter mid-batch: without them, says how to get them.
perf_write_report() {
    local out rc
    [ "${REPORT:-1}" != 0 ] || return 0
    out=$(trap - INT TERM HUP; timeout -k 10 300 python3 "$SCRIPT_DIR/report.py" --no-install "$RESULT_DIR" 2>&1)
    rc=$?
    case "$rc" in
        0) perf_log "$out" ;;
        3) ;;
        4) perf_log "[INFO] report.xlsx not written: pandas or XlsxWriter is missing. Run python3 $SCRIPT_DIR/report.py $RESULT_DIR once to install them and write the report." ;;
        # The last lines only, to keep a traceback from filling the summary.
        *) perf_log "${out:+$(tail -n 5 <<< "$out")
}[WARN] report.xlsx not written (exit $rc); rerun: python3 $SCRIPT_DIR/report.py $RESULT_DIR" ;;
    esac
}

# ---------------------------------------------------------------------------
# Interrupt handling
#
# Ctrl+C, SIGTERM or SIGHUP stops the run in flight and its containers, closes
# its log, and abandons the rest of the batch. With the launcher in the
# background the trap fires within a second. A SIGKILL cannot be handled: the
# summary then shows which runs started, and the next batch stops the
# container that was left behind.
# ---------------------------------------------------------------------------

# Invoked through `trap`, so shellcheck sees no caller.
# shellcheck disable=SC2317,SC2329
perf_on_interrupt() {
    # PIPE as well: with `run_batch.sh | tee log`, Ctrl+C also kills tee, and
    # the first write below must not kill this handler before cleanup.
    trap '' INT TERM HUP PIPE
    echo "" >&2
    echo ">>> Interrupted. Stopping the current run; the rest of the batch is abandoned." >&2

    if [ -z "$RUN_PID" ] && [ "${PERF_LAUNCHING:-0}" = 1 ] && [ "$!" != "$TAIL_PID" ]; then
        RUN_PID=$!
    fi
    [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null
    # INT/TERM are ignored from here on, so cleanup gets a time bound instead.
    PERF_ON_NODES_TIMEOUT=120
    if [ -n "$RUN_PID" ]; then
        perf_kill_run "$RUN_PID"
    else
        perf_stop_batch_containers
    fi

    if [ -n "$CURRENT_RESULT_FILE" ]; then
        if [ "${PERF_RUN_DONE:-0}" = 1 ]; then
            # The run had already ended on its own; keep its real outcome.
            print_per_run_footer "$CURRENT_RESULT_FILE" "$RUN_EXIT_CODE" "$RUN_ELAPSED" "$RUN_FAILURE_REASON"
        else
            print_per_run_footer "$CURRENT_RESULT_FILE" "$PERF_EXIT_INTERRUPTED" \
                "$(( $(date +%s) - CURRENT_RUN_START ))" "interrupted: the batch was stopped by a signal"
        fi
        echo ">>> Interrupted run log: $CURRENT_RESULT_FILE" >&2
    fi
    # After the footer, as it can take a while. Defined by lib/diffusion_dlrm.sh,
    # which only run_batch.sh sources.
    if [ "${PERF_DD_ACTIVE:-0}" = 1 ] && declare -F perf_dd_finalize >/dev/null; then
        perf_dd_finalize "${PERF_DD_LOG:-}"
    fi
    # The automodel runs' Hugging Face downloads (Ctrl+C is ignored from here on).
    perf_automodel_hf_cleanup 180
    # The same for an MLPerf trial's root-owned files (lib/mlperf.sh).
    if [ -n "${PERF_MLPERF_ACTIVE:-}" ] && declare -F perf_mlperf_finalize >/dev/null; then
        # shellcheck disable=SC2086  # "<config> <start>": two arguments
        perf_mlperf_finalize "${CURRENT_RESULT_FILE:-/dev/null}" $PERF_MLPERF_ACTIVE
    fi

    {
        echo ""
        echo "################################################################################"
        echo "# Primus Benchmark Batch INTERRUPTED"
        echo "################################################################################"
        echo "# Interrupted at: $(date '+%Y-%m-%d %H:%M:%S %Z')"
        # Defaulted because an interrupt can land before the run loop starts.
        echo "# Runs started  : ${RUNS_STARTED:-0}"
        echo "# Runs failed   : ${RUNS_FAILED:-0}"
        echo "# In-flight run : ${CURRENT_RESULT_FILE:-<none>}"
        echo "################################################################################"
    } | tee -a "$SUMMARY_FILE"

    perf_extract_results
    exit "$PERF_EXIT_INTERRUPTED"
}

# ---------------------------------------------------------------------------
# DRY_RUN=1: show what would run, without docker, GPUs or HF_TOKEN.
# ---------------------------------------------------------------------------

perf_print_plan() {
    local config_file n=0 total
    total=$(( ${#CONFIG_FILES[@]} * NUM_REPS + ${PERF_DD_RUNS:-0} ))
    echo "DRY RUN -- nothing is launched."
    echo "Config source: $CONFIG_SOURCE"
    echo "RESULT_DIR   : $RESULT_DIR"
    echo "Run limits   : $(perf_run_limits_text)"
    echo "TRAIN_STEPS  : $(train_steps_text)"
    echo ""
    for config_file in ${CONFIG_FILES[@]+"${CONFIG_FILES[@]}"}; do
        n=$((n + 1))
        prepare_config "$config_file"
        echo "[$n/${#CONFIG_FILES[@]}] ${FRAMEWORK}/${TRAIN_SUITE:-?} ${config_name} [${config_hash}]"
        echo "      MBS=${MBS} GBS=${GBS} seq=${SEQ_LEN} steps=${STEPS} reps=${NUM_REPS}"
        if [ "$FRAMEWORK" = "$PERF_MLPERF_BACKEND" ]; then
            echo "      $(perf_mlperf_dgxsystem "$MODEL"), seed $MLPERF_SEED, data $(perf_mlperf_data_dirs "$MODEL"); $(perf_mlperf_limits_text)"
        fi
        if build_launch_argv "$config_file" "$FRAMEWORK" "$TRAIN_SUITE" 2>/dev/null; then
            echo "      log: $(run_log_name 1)"
            echo "      cmd: $(perf_display_argv "${LAUNCH_ARGV[@]}")"
            if ! train_steps_conflict "$config_file" "$FRAMEWORK" "$MODULE"; then
                echo "      NOT RUN: $TRAIN_STEPS_CONFLICT"
            fi
        else
            echo "      cannot build a launch command for this config (see the error when run)."
        fi
    done
    if [ "${PERF_DD_RUNS:-0}" -gt 0 ] && declare -F perf_dd_print_plan >/dev/null; then
        perf_dd_print_plan
    fi
    echo ""
    if [ "${PERF_DD_RUNS:-0}" -gt 0 ]; then
        echo "${#CONFIG_FILES[@]} configs + diffusion_dlrm, $total runs."
    else
        echo "${#CONFIG_FILES[@]} configs, $total runs."
    fi
}
