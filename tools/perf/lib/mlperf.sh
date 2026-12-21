#!/bin/bash
# shellcheck disable=SC2034,SC2154  # globals shared with run_batch.sh and lib/run.sh
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# The mlperf backend of run_batch.sh: MLPerf Training benchmarks to their
# quality target, each through its own examples/mlperf/<benchmark>/
# run_with_docker.sh, one trial per repetition. The catalog lists the
# experiment YAML the benchmark's config_<GPU>_1x8x<n>.sh runs (its EXP; <n>
# is 1 for most recipes, 32 for flux1), e.g.
#   MI355X:
#     mlperf:
#       - examples/mlperf/llama3.1_8b/configs/MI355X/llama3.1_8B-pretrain-FP4.yaml
#       - examples/mlperf/flux1/flux.1_schnell_t2i-pretrain.yaml
# so each benchmark has a unique name in the results. The result is the time
# to train (MLLOG run_start to run_stop) and whether the run converged.
#
# The runner launches the recipe as it is, with:
#   * one trial (NEXP=1) with the seed MLPERF_SEED (default 1234);
#   * the image's own Primus-Turbo and RCCL (PRIMUS_TURBO_REF="",
#     PRIMUS_REBUILD_RCCL=0), no host tuning (RUN_RUNTIME_TUNABLES=0,
#     CLEAR_CACHES=0);
#   * the checkout's Primus (PRIMUS_HOST), not the image's;
#   * the container labelled like every container of the batch, under a
#     name of its own, and without --privileged unless MLPERF_PRIVILEGED=1;
#   * the MLPerf compliance checker on the trial's log (MLPERF_CHECK_COMPLIANCE).
#
# Data: MLPERF_DATA_ROOT (default <DATA_PATH or checkout/data>/mlperf) holds
# each benchmark's data, staged beforehand (the datasets are 100-300 GB and
# are never downloaded by the runner):
#   c4/data, c4/model   llama3.1_8b, gpt_oss_20b: preprocessed C4 and the
#                       Llama 3.1 tokenizer (see their README.md)
#   llama2              llama2_70b: packed GovReport and the Megatron checkpoint
#   dlrm_data           dlrm_v4: Yambda-5b (mounted read-only)
#   flux1               flux1: cc12m_preprocessed, coco_preprocessed and
#                       empty_encodings (2.4 TB)
# A missing dataset refuses the batch before anything launches, except flux1's,
# which the runner fills once, and later batches reuse: copied from
# MLPERF_FLUX1_SOURCE (a complete copy elsewhere, e.g. on shared storage) by
# the recipe's resumable stage script, or downloaded with
# MLPERF_FLUX1_DOWNLOAD=1 by the recipe's download script.
#
# Callers source lib/common.sh, lib/run.sh and lib/control.sh first.
###############################################################################

PERF_MLPERF_BACKEND="mlperf"
MLPERF_SEED="${MLPERF_SEED:-1234}"
MLPERF_DATA_ROOT="${MLPERF_DATA_ROOT:-}"
# A trial runs to its quality target: about 80 min for llama3.1_8b on MI355X.
MLPERF_MAX_RUN_SECONDS="${MLPERF_MAX_RUN_SECONDS:-14400}"
# The recipes log little between evaluations.
MLPERF_MAX_IDLE_SECONDS="${MLPERF_MAX_IDLE_SECONDS:-3600}"
MLPERF_PRIVILEGED="${MLPERF_PRIVILEGED:-0}"
MLPERF_CHECK_COMPLIANCE="${MLPERF_CHECK_COMPLIANCE:-1}"
MLPERF_FLUX1_SOURCE="${MLPERF_FLUX1_SOURCE:-}"
MLPERF_FLUX1_DOWNLOAD="${MLPERF_FLUX1_DOWNLOAD:-0}"

PERF_MLPERF_COUNT=0   # mlperf configs in the batch
PERF_MLPERF_ACTIVE="" # "<config> <start>" while a trial is in flight (interrupt handler)

# The benchmark of an mlperf config (examples/mlperf/<benchmark>/configs/...,
# or a YAML in the recipe's own folder, as flux1's), or nothing for any other
# config.
perf_mlperf_benchmark() {
    local rel="${1#"$PRIMUS_PATH"/}"
    [[ "$rel" =~ ^examples/mlperf/([^/]+)/(configs/|[^/]+\.ya?ml$) ]] && echo "${BASH_REMATCH[1]}"
}

# The system (DGXSYSTEM) <benchmark> runs on this node: its first
# config_<GPU>_<NNODES>x<GPUS_PER_NODE>x<n>.sh (<n> is 1 for most recipes, 32
# for flux1), or <n> = 1 when it has none.
perf_mlperf_dgxsystem() {
    local base="${GPU}_${NNODES}x${GPUS_PER_NODE}x" cfg
    for cfg in "$PRIMUS_PATH/examples/mlperf/${1:-}/config_$base"*.sh; do
        [ -f "$cfg" ] || continue
        cfg="${cfg##*/config_}"
        cfg="${cfg%.sh}"
        # config_<system>_<recipe>.sh (the diffusers recipes) is another recipe of the same node count, not the benchmark's default
        case "${cfg#"$base"}" in *[!0-9]*) continue ;; esac
        echo "$cfg"
        return
    done
    echo "${base}1"
}

# The data directories of <benchmark>: "DATADIR MODELDIR" (MODELDIR may be empty).
perf_mlperf_data_dirs() {
    case "$1" in
        llama3.1_8b|gpt_oss_20b) echo "$MLPERF_DATA_ROOT/c4/data $MLPERF_DATA_ROOT/c4/model" ;;
        llama2_70b) echo "$MLPERF_DATA_ROOT/llama2" ;;
        dlrm_v4) echo "$MLPERF_DATA_ROOT/dlrm_data" ;;
        flux1) echo "$MLPERF_DATA_ROOT/flux1" ;;
    esac
}

# Whether <dir> holds a whole Hugging Face Arrow dataset: its state.json and
# one set of shards, data-<i>-of-<n>.arrow for every i < n, none of them empty.
# A shard cut short mid-file is not caught here (the stage script copies to
# .part first, so it leaves none).
perf_mlperf_arrow_complete() {
    local dir="$1" shards total expected i
    [ -f "$dir/state.json" ] || return 1
    shards=$(find "$dir" -maxdepth 1 -name 'data-*-of-*.arrow' -size +0 -printf '%f\n' 2>/dev/null | sort)
    total=$(sed -n '1s/^data-[0-9]*-of-\([0-9][0-9]*\)\.arrow$/\1/p' <<< "$shards")
    [ -n "$total" ] || return 1
    expected=$(for ((i = 0; i < 10#$total; i++)); do
        printf 'data-%0*d-of-%s.arrow\n' "${#total}" "$i" "$total"
    done)
    [ "$shards" = "$expected" ]
}

# What <benchmark>'s data must contain; prints the first thing missing.
perf_mlperf_missing_data() {
    local benchmark="$1" datadir modeldir f
    read -r datadir modeldir <<< "$(perf_mlperf_data_dirs "$benchmark")"
    if [ -z "$datadir" ]; then
        echo "no data layout known for benchmark '$benchmark' (lib/mlperf.sh)"
        return
    fi
    case "$benchmark" in
        llama3.1_8b|gpt_oss_20b)
            for f in c4-train.en_6_text_document c4-validation-91205-samples.en_text_document; do
                if [ ! -f "$datadir/$f.bin" ] || [ ! -f "$datadir/$f.idx" ]; then
                    echo "$datadir/$f.bin/.idx"
                    return
                fi
            done
            [ -n "$(ls -A "$modeldir" 2>/dev/null)" ] || echo "$modeldir (the tokenizer)"
            ;;
        llama2_70b)
            for f in train.npy validation.npy megatron_checkpoints/Llama-2-70b-hf/latest_train_state.pt; do
                [ -e "$datadir/$f" ] || { echo "$datadir/$f"; return; }
            done
            ;;
        dlrm_v4)
            [ -n "$(ls -A "$datadir" 2>/dev/null)" ] || echo "$datadir"
            ;;
        flux1)
            for f in cc12m_preprocessed coco_preprocessed; do
                perf_mlperf_arrow_complete "$datadir/$f" || { echo "$datadir/$f (all its shards)"; return; }
            done
            for f in t5_empty.npy clip_empty.npy; do
                [ -f "$datadir/empty_encodings/$f" ] || { echo "$datadir/empty_encodings/$f"; return; }
            done
            ;;
    esac
}

# Whether the runner can fill <benchmark>'s missing data: flux1 only, from
# MLPERF_FLUX1_SOURCE or with MLPERF_FLUX1_DOWNLOAD=1 (see the top).
perf_mlperf_can_fill() {
    [ "$1" = flux1 ] && { [ -n "$MLPERF_FLUX1_SOURCE" ] || [ "$MLPERF_FLUX1_DOWNLOAD" = 1 ]; }
}

# Fill <benchmark>'s missing data once, for this batch and the later ones.
# Returns the copy's or download's exit status.
perf_mlperf_fill_data() {
    local benchmark="$1" datadir scripts="$PRIMUS_PATH/examples/mlperf/$1/scripts"
    datadir=$(perf_mlperf_data_dirs "$benchmark")
    if [ -n "$MLPERF_FLUX1_SOURCE" ]; then
        echo "[INFO] mlperf/flux1: copying the dataset from $MLPERF_FLUX1_SOURCE to $datadir (once; resumable)"
        DATADIR="$MLPERF_FLUX1_SOURCE" FLUX_LOCAL_DATADIR="$datadir" bash "$scripts/stage_dataset_local.sh"
    else
        echo "[INFO] mlperf/flux1: downloading the dataset (2.4 TB) to $datadir (once)"
        PREPROCESSED_PATH="$datadir" bash "$scripts/download_ref_data.sh"
    fi
}

# The experiment YAML <benchmark>'s system config runs (its EXP default), relative to the checkout.
# The config sets it, or the config_common.sh it sources (flux1), as a path under ${PRIMUS_PATH}
# or under /workspace/code, where flux1's launcher mounts the recipe's folder.
perf_mlperf_exp() {
    local dir="$PRIMUS_PATH/examples/mlperf/$1" exp
    # shellcheck disable=SC2016  # the config's literal ${PRIMUS_PATH} / ${EXP:-...}
    exp=$(sed -n 's/^export EXP=["]*\(\${EXP:-\)*\(\${PRIMUS_PATH}\/[^}"]*\|\/workspace\/code\/[^}"]*\)}*["]*$/\2/p' \
        "$dir/config_$(perf_mlperf_dgxsystem "$1").sh" "$dir/config_common.sh" 2>/dev/null | head -1)
    case "$exp" in
        /workspace/code/*) echo "examples/mlperf/$1/${exp#/workspace/code/}" ;;
        *) echo "${exp#\$\{PRIMUS_PATH\}/}" ;;
    esac
}

# Checked before anything launches. Sets PERF_MLPERF_COUNT.
perf_mlperf_prepare() {
    local f benchmark bad=0 missing exp cfg rc to_fill=()
    PERF_MLPERF_COUNT=0
    for f in ${CONFIG_FILES[@]+"${CONFIG_FILES[@]}"}; do
        [ -n "$(perf_mlperf_benchmark "$f")" ] && PERF_MLPERF_COUNT=$((PERF_MLPERF_COUNT + 1))
    done
    [ "$PERF_MLPERF_COUNT" -gt 0 ] || return 0

    if ! perf_uses_containers; then
        echo "[ERROR] mlperf: the recipes start their own docker container, so they need PRIMUS_MODE=container (got '$PRIMUS_MODE')." >&2
        return 1
    fi
    if [ "${PERF_MULTINODE:-0}" = 1 ] || [ "$NNODES" != 1 ]; then
        echo "[ERROR] mlperf: single node only (NNODES=$NNODES)." >&2
        return 1
    fi
    if [ -z "$MLPERF_DATA_ROOT" ]; then
        MLPERF_DATA_ROOT="${PERF_DATA_PATH:-$PRIMUS_PATH/data}/mlperf"
    fi
    MLPERF_DATA_ROOT=$(realpath -m "$MLPERF_DATA_ROOT")
    if ! [[ "$MLPERF_SEED" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] MLPERF_SEED must be a non-negative integer (got '$MLPERF_SEED')." >&2
        return 1
    fi

    for f in ${CONFIG_FILES[@]+"${CONFIG_FILES[@]}"}; do
        benchmark=$(perf_mlperf_benchmark "$f")
        [ -n "$benchmark" ] || continue
        cfg="$PRIMUS_PATH/examples/mlperf/$benchmark/config_$(perf_mlperf_dgxsystem "$benchmark").sh"
        if [ ! -f "$PRIMUS_PATH/examples/mlperf/$benchmark/run_with_docker.sh" ] || [ ! -f "$cfg" ]; then
            echo "[ERROR] mlperf/$benchmark: needs examples/mlperf/$benchmark/run_with_docker.sh and $(basename "$cfg") (GPU=$GPU)." >&2
            bad=$((bad + 1))
            continue
        fi
        # The recipe runs its config's EXP; the catalog must name that YAML,
        # or the results would carry the wrong name.
        exp=$(perf_mlperf_exp "$benchmark")
        if [ "$exp" != "${f#"$PRIMUS_PATH"/}" ]; then
            echo "[ERROR] mlperf/$benchmark: the catalog lists ${f#"$PRIMUS_PATH"/}, but $(basename "$cfg") runs ${exp:-<no EXP found>}." >&2
            bad=$((bad + 1))
            continue
        fi
        if [ "$DRY_RUN" != 1 ]; then
            missing=$(perf_mlperf_missing_data "$benchmark")
            if [ -n "$missing" ] && perf_mlperf_can_fill "$benchmark"; then
                to_fill+=( "$benchmark" )
            elif [ -n "$missing" ]; then
                echo "[ERROR] mlperf/$benchmark: data not staged under MLPERF_DATA_ROOT=$MLPERF_DATA_ROOT: missing $missing" >&2
                [ "$benchmark" = flux1 ] &&
                    echo "        Set MLPERF_FLUX1_SOURCE=<a complete copy> to copy it there, or MLPERF_FLUX1_DOWNLOAD=1 to download it (2.4 TB), once." >&2
                bad=$((bad + 1))
            fi
        fi
    done
    [ "$bad" -eq 0 ] || return 1

    # The fills take minutes to hours: only once every other check passed.
    for benchmark in ${to_fill[@]+"${to_fill[@]}"}; do
        perf_mlperf_fill_data "$benchmark"
        rc=$?
        missing=$(perf_mlperf_missing_data "$benchmark")
        if [ "$rc" -ne 0 ] || [ -n "$missing" ]; then
            echo "[ERROR] mlperf/$benchmark: filling $(perf_mlperf_data_dirs "$benchmark") failed (exit $rc)${missing:+; still missing $missing}. The next batch tries again." >&2
            bad=$((bad + 1))
        fi
    done
    [ "$bad" -eq 0 ] || return 1
}

# After extract_config_fields: the config's own framework stays in
# MLPERF_FRAMEWORK, FRAMEWORK becomes mlperf and MODEL the benchmark.
perf_mlperf_fields() {
    local benchmark cfg v
    benchmark=$(perf_mlperf_benchmark "$1")
    [ -n "$benchmark" ] || return 1
    MLPERF_FRAMEWORK="$FRAMEWORK"
    FRAMEWORK="$PERF_MLPERF_BACKEND"
    MODEL="$benchmark"
    STEPS="to the quality target"
    # A YAML that takes its batch from the environment (flux1) leaves only its
    # fallback in MBS / GBS: the system config's LOCAL_BATCH_SIZE and
    # GLOBAL_BATCH_SIZE are the ones the recipe runs.
    cfg="$PRIMUS_PATH/examples/mlperf/$benchmark/config_$(perf_mlperf_dgxsystem "$benchmark").sh"
    # shellcheck disable=SC2016  # the config's literal ${LOCAL_BATCH_SIZE:-...}
    v=$(sed -n 's/^export LOCAL_BATCH_SIZE=\(\${LOCAL_BATCH_SIZE:-\)*\([0-9][0-9]*\)}*$/\2/p' "$cfg" 2>/dev/null | head -1)
    [ -n "$v" ] && MBS="$v"
    # shellcheck disable=SC2016
    v=$(sed -n 's/^export GLOBAL_BATCH_SIZE=\(\${GLOBAL_BATCH_SIZE:-\)*\([0-9][0-9]*\)}*$/\2/p' "$cfg" 2>/dev/null | head -1)
    [ -n "$v" ] && GBS="$v"
    return 0
}

# Where repetition <rep> of the current config keeps the recipe's LOGDIR.
perf_mlperf_logdir() {
    echo "$RESULT_DIR/mlperf/${name_safe}-rep${1}_${BATCH_TS}"
}

# LAUNCH_ARGV for repetition <rep> of mlperf config <config_file>. HF_TOKEN
# reaches the recipe through the environment.
perf_mlperf_launch_argv() {
    local config_file="$1" rep="${2:-1}" benchmark datadir modeldir name env=()
    benchmark=$(perf_mlperf_benchmark "$config_file")
    read -r datadir modeldir <<< "$(perf_mlperf_data_dirs "$benchmark")"
    name=$(sanitize "primus-perf-mlperf-$(id -un)-${BATCH_TS}-$$")
    env=( CONT="${DOCKER_IMAGE:-}" CONT_NAME="$name" CONT_LABEL="${PERF_LABEL_KEY}=${PERF_LABEL_VALUE}"
          PRIVILEGED="$MLPERF_PRIVILEGED" DGXSYSTEM="$(perf_mlperf_dgxsystem "$benchmark")" NEXP=1 SEED="$MLPERF_SEED"
          DATADIR="$datadir" LOGDIR="$(perf_mlperf_logdir "$rep")" DATESTAMP="$BATCH_TS"
          PRIMUS_HOST="$PRIMUS_PATH" PRIMUS_TURBO_REF= PRIMUS_REBUILD_RCCL=0
          RUN_RUNTIME_TUNABLES=0 CLEAR_CACHES=0 INTERACTIVE=0 CHECK_COMPLIANCE="$MLPERF_CHECK_COMPLIANCE" )
    [ -n "$modeldir" ] && env+=( MODELDIR="$modeldir" )
    LAUNCH_ARGV=( env "${env[@]}" bash "$PRIMUS_PATH/examples/mlperf/$benchmark/run_with_docker.sh" )
}

perf_mlperf_limits_text() {
    echo "max run ${MLPERF_MAX_RUN_SECONDS}s, max idle ${MLPERF_MAX_IDLE_SECONDS}s (MLPERF_MAX_*; 0 = no limit)"
}

# The trial's MLPerf log lines (":::MLLOG {...}").
perf_mlperf_mllog() {
    grep -h ':::MLLOG ' "$@" 2>/dev/null
}

# PERF_REASON_FN for these runs: why a trial that exited non-zero failed,
# from its MLLOG run_stop, e.g. "not_converged: run_stop status aborted".
perf_mlperf_failure_reason() {
    local status
    status=$(perf_mlperf_mllog "$1" | grep '"key": *"run_stop"' | tail -1 |
        sed -n 's/.*"status": *"\([^"]*\)".*/\1/p')
    if [ -n "$status" ] && [ "$status" != success ]; then
        echo "not_converged: run_stop status $status"
    fi
}

# PERF_SECTION_FN for these runs: the seed the runner asked for (the extractor
# fails a trial that logged another one: a recipe that ignores SEED), the
# trial's MLPerf log when its output has none (dlrm_v4 writes it to a file),
# and the compliance checker's verdict. Printed between the run output and the
# footer. PERF_MLPERF_LOGDIR is the trial's LOGDIR.
PERF_MLPERF_LOGDIR=""

perf_mlperf_section() {
    local result_file="$1" f
    echo "# MLPerf seed requested: $MLPERF_SEED"
    [ -d "$PERF_MLPERF_LOGDIR" ] || return 0
    if ! grep -q ':::MLLOG ' "$result_file"; then
        for f in "$PERF_MLPERF_LOGDIR"/mlperf_*.log "$PERF_MLPERF_LOGDIR"/mlperf_logging.out; do
            [ -f "$f" ] || continue
            echo "############################ Begin MLPerf Log ##################################"
            echo "# File: $f"
            grep ':::MLLOG ' "$f"
            echo "############################# End MLPerf Log ###################################"
            break
        done
    fi
    for f in "$PERF_MLPERF_LOGDIR"/compliance_*.out; do
        [ -f "$f" ] || continue
        echo "# MLPerf compliance ($(basename "$f")): $(grep -E 'SUCCESS|FAIL|ERROR' "$f" | tail -1 | sed 's/^[A-Z]* - *//')"
    done
}

# After a trial: the recipe's container writes as root into its LOGDIR, the
# benchmark folder of the checkout (llama3.1_8b, gpt_oss_20b: output/, logs/,
# train logs) and the checkout's output/ (llama2_70b's Primus workspace); hand
# those files back to the user. Only root-owned files change hands, and in
# output/ only those changed since <start> (epoch seconds), when the trial
# began. A trial that logged another seed than MLPERF_SEED, or did not
# converge, gets a warning in the batch summary (the extractor fails it).
perf_mlperf_finalize() {
    local result_file="$1" config_file="$2" start="$3" benchmark dir logged status mounts=()
    logged=$(perf_mlperf_mllog "$result_file" | grep -m1 '"key": *"seed"' |
        sed -n 's/.*"value": *\([0-9][0-9]*\).*/\1/p')
    if [ -n "$logged" ] && [ "$logged" != "$MLPERF_SEED" ]; then
        echo "                    [WARN] the trial logged seed $logged, not MLPERF_SEED=$MLPERF_SEED: the recipe ignores SEED" \
            | tee -a "$SUMMARY_FILE"
    fi
    # A trial that stops short of the target exits 0 (the recipe's RESULT line
    # comes anyway): say so next to its [ OK ].
    status=$(perf_mlperf_mllog "$result_file" | grep '"key": *"run_stop"' | tail -1 |
        sed -n 's/.*"status": *"\([^"]*\)".*/\1/p')
    if [ -n "$status" ] && [ "$status" != success ]; then
        echo "                    [WARN] did not converge: MLLOG run_stop status $status (results.csv: failed, not_converged)" \
            | tee -a "$SUMMARY_FILE"
    elif [ -z "$status" ] && grep -q '^# Exit code *: 0$' "$result_file"; then
        echo "                    [WARN] no MLLOG run_stop: the trial did not finish (results.csv: failed, no_metrics)" \
            | tee -a "$SUMMARY_FILE"
    fi

    benchmark=$(perf_mlperf_benchmark "$config_file")
    dir="$PRIMUS_PATH/examples/mlperf/$benchmark"
    [ -n "$(find "$PERF_MLPERF_LOGDIR" "$dir" -user 0 -print -quit 2>/dev/null)" ] ||
        [ -n "$(find "$PRIMUS_PATH/output" -user 0 -newermt "@$start" -print -quit 2>/dev/null)" ] || return 0
    [ -d "$PERF_MLPERF_LOGDIR" ] && mounts+=( -v "$PERF_MLPERF_LOGDIR:/perf/all/logdir" )
    mounts+=( -v "$dir:/perf/all/benchmark" )
    [ -d "$PRIMUS_PATH/output" ] && mounts+=( -v "$PRIMUS_PATH/output:/perf/since/output" )
    # shellcheck disable=SC2016
    if ! timeout -k 10 300 docker run --rm --label "${PERF_LABEL_KEY}=${PERF_LABEL_VALUE}" \
            --entrypoint /bin/bash "${mounts[@]}" "$DOCKER_IMAGE" \
            -c 'find /perf/all -user 0 -exec chown -h "$1:$2" {} +
                [ -d /perf/since ] && find /perf/since -user 0 -newermt "@$3" -exec chown -h "$1:$2" {} +
                exit 0' _ "$(id -u)" "$(id -g)" "$start" >/dev/null 2>&1; then
        perf_log "[WARN] mlperf: could not hand the recipe's root-owned files back to $(id -un)."
    fi
}

# The batch configuration lines for this backend.
perf_mlperf_config_lines() {
    [ "$PERF_MLPERF_COUNT" -gt 0 ] || return 0
    echo "# MLPerf       : $PERF_MLPERF_COUNT benchmark(s), ${GPU} ${NNODES}x${GPUS_PER_NODE}, seed $MLPERF_SEED, one trial per rep"
    echo "#   Data root  : $MLPERF_DATA_ROOT"
    echo "#   Run limits : $(perf_mlperf_limits_text)"
    echo "#   Container  : privileged=$MLPERF_PRIVILEGED, image's Primus-Turbo and RCCL, compliance check=$MLPERF_CHECK_COMPLIANCE"
}
