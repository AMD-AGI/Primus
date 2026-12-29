#!/bin/bash

LOG_INFO_NODE_RANK0() {
    if [ "$NODE_RANK" -eq 0 ]; then
        if [ "$*" = "" ]; then
            echo ""
        else
            echo "[NODE-$NODE_RANK($HOSTNAME)] [INFO] $*"
        fi
    fi
}

LOG_INFO_RANK0() {
    if [ "$RANK" -eq 0 ]; then
        if [ "$*" = "" ]; then
            echo ""
        else
            echo "[NODE-$NODE_RANK($HOSTNAME)] [INFO] $*"
        fi
    fi
}

# Capture the output from amd-smi and process it without quotes
mapfile -t BUS_ID < <(amd-smi list --csv | awk -F, 'NR>1 && $2!="" {print $2}')
LOG_INFO_RANK0 "BUS_IDs: ${BUS_ID[*]}"

# This rank's GPU in amd-smi's list: LOCAL_RANK indexes the visible devices, so map it through
# HIP_VISIBLE_DEVICES (or CUDA_VISIBLE_DEVICES), then ROCR_VISIBLE_DEVICES, which select from the GPUs
# below them. Without the mapping a rank on GPU 2 alone (HIP_VISIBLE_DEVICES=2) took GPU 0's node.
# Lists of UUIDs are not mapped.
# The GPU of a local rank in amd-smi's list.
gpu_of() {
    local gpu=$1 visible ids
    for visible in "${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "${ROCR_VISIBLE_DEVICES:-}"; do
        if [[ "${visible}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            IFS=, read -r -a ids <<<"${visible}"
            gpu=${ids[$gpu]:-$gpu}
        fi
    done
    echo "${gpu}"
}

# The NUMA node of a GPU, or nothing.
node_of() {
    local node=""
    if [[ -n "${BUS_ID[$1]:-}" ]]; then
        node=$(cat /sys/bus/pci/devices/"${BUS_ID[$1]}"/numa_node 2>/dev/null)
    fi
    [[ "${node}" =~ ^[0-9]+$ ]] && echo "${node}"
}

GPU=$(gpu_of "${LOCAL_RANK}")

# Access the NUMA node information for the specific bus ID. A GPU that amd-smi does not list, or one
# whose node the kernel reports as -1 (no NUMA affinity), leaves the rank unbound rather than failing.
NODE=$(node_of "${GPU}")
if [[ -z "${NODE}" ]]; then
    LOG_INFO_NODE_RANK0 "No NUMA node for local rank ${LOCAL_RANK} (GPU ${GPU}); running unbound"
fi

# This rank's own slice of its node's physical cores: one hardware thread per core, split evenly between the local
# ranks whose GPUs are on the node. A host-bound rank bound only to the node runs wherever the scheduler puts its
# threads, beside another rank's or on an SMT sibling, and its Python then ran ~10% slower at times. Too few cores
# for a slice of one keeps the node binding.
CPUS=""
if [[ -n "${NODE}" && -r /sys/devices/system/node/node${NODE}/cpulist ]]; then
    PHYS=()
    IFS=, read -r -a RANGES <"/sys/devices/system/node/node${NODE}/cpulist"
    for RANGE in "${RANGES[@]}"; do
        for ((CPU = ${RANGE%-*}; CPU <= ${RANGE#*-}; CPU++)); do
            SIBLINGS=$(cat /sys/devices/system/cpu/cpu${CPU}/topology/thread_siblings_list 2>/dev/null)
            FIRST=${SIBLINGS%%[,-]*}
            if [[ -z "${SIBLINGS}" || "${FIRST}" == "${CPU}" ]]; then
                PHYS+=("${CPU}")
            fi
        done
    done
    SHARERS=0
    MINE=0
    for ((R = 0; R < ${LOCAL_WORLD_SIZE:-${GPUS_PER_NODE:-1}}; R++)); do
        if [[ "$(node_of "$(gpu_of "${R}")")" == "${NODE}" ]]; then
            [[ ${R} -lt ${LOCAL_RANK} ]] && MINE=$((MINE + 1))
            SHARERS=$((SHARERS + 1))
        fi
    done
    PER=$((SHARERS > 0 ? ${#PHYS[@]} / SHARERS : 0))
    if [[ ${PER} -gt 0 ]]; then
        CPUS=$(IFS=,; echo "${PHYS[*]:$((MINE * PER)):${PER}}")
    fi
fi
if [[ -n "${CPUS}" ]]; then
    LOG_INFO_NODE_RANK0 "Binding local rank ${LOCAL_RANK} (GPU ${GPU}) to cores ${CPUS} of numa_node ${NODE}..."
elif [[ -n "${NODE}" ]]; then
    LOG_INFO_NODE_RANK0 "Starting binding local rank ${LOCAL_RANK} (GPU ${GPU}) to numa_node ${NODE}..."
fi

# If the first argument is a Python entrypoint (e.g. primus/cli/main.py) or a
# module invocation (e.g. -m primus.cli.main), it is not directly executable.
# In that case, run it via python3.
if [[ $# -gt 0 && ( "${1}" == *.py || "${1}" == "-m" ) ]]; then
    set -- python3 "$@"
fi

if [[ -n "${CPUS}" ]]; then
    numactl --physcpubind="$CPUS" --membind="$NODE" "$@"
elif [[ -n "${NODE}" ]]; then
    numactl --cpunodebind="$NODE" --membind="$NODE" "$@"
else
    "$@"
fi
