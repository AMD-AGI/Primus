#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# MiniMax-M3 proxy pretraining on one MI455X node.
#
#   bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh                         # on the host
#   PRIMUS_LAUNCHER=direct bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh  # in a container
#
# One GPU unless GPUS_PER_NODE is set; extra GPUs are data and expert parallel.
# From two expert-parallel ranks on, the experts run on Primus-Turbo's MegaMoE with
# the weight gradients accumulated straight into the gradient buffer (README.md); on
# one GPU they accumulate the same way where Primus-Turbo's FlyDSL grouped GEMM can.
# Settings are the environment variables below. Extra arguments are appended
# to the Primus command line.
###############################################################################
set -euo pipefail

# What the MI455X launch scripts share is in ../mi455x_launcher.sh: PRIMUS_LAUNCHER (container: re-run
# this script in a new container of DOCKER_IMAGE; direct: run in this container), TURBO_DIR (a
# Primus-Turbo checkout built in place for DOCKER_IMAGE, see README.md; empty: the image's
# primus_turbo), HIPBLASLT_TUNING_OVERRIDE_FILE and PATCH_TRITON_EXPERT_SCHEDULING.
# shellcheck source=examples/megatron/models/mi455x_launcher.sh
source "$(dirname "$(realpath "$0")")/../mi455x_launcher.sh"
mi455x_init

export EXP=${EXP:-examples/megatron/configs/MI455X/minimax_m3-BF16-pretrain.yaml}

# One GPU until the caller asks for more. Do not default to every device on a
# shared node.
export GPUS_PER_NODE=${GPUS_PER_NODE:-1}
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS_PER_NODE - 1)))}
export TRAIN_ITERS=${TRAIN_ITERS:-10}
export MBS=${MBS:-1}
export PRIMUS_TP=${PRIMUS_TP:-1}
export PRIMUS_PP=${PRIMUS_PP:-1}
export PRIMUS_TOTAL_LAYERS=${PRIMUS_TOTAL_LAYERS:-4}
export PRIMUS_SEQ_LENGTH=${PRIMUS_SEQ_LENGTH:-4096}
export PRIMUS_MAX_POSITION_EMBEDDINGS=${PRIMUS_MAX_POSITION_EMBEDDINGS:-${PRIMUS_SEQ_LENGTH}}
# flydsl or eager (the PyTorch reference)
export PRIMUS_MSA_BACKEND=${PRIMUS_MSA_BACKEND:-flydsl}
# 0: no recomputation. Every proxy shape the launcher allows fits without it (one GPU: 234 of 432 GB),
# and on M3.1-Flash the recomputed first layer is an MSA layer, so recomputing it repeats its
# whole forward (projections, indexer, MSA kernels) inside the backward.
export PRIMUS_RECOMPUTE_NUM_LAYERS=${PRIMUS_RECOMPUTE_NUM_LAYERS:-0}
# Primus-Turbo attention for the three dense layers. Empty: on with the flydsl backend when the
# Primus-Turbo in use has the gfx1250 head-dim-128 kernels (see README.md), off otherwise; decided in
# the container, below. The default backend fails in fmha_bwd here.
export USE_TURBO_ATTENTION=${USE_TURBO_ATTENTION:-}
export PRIMUS_TURBO_ATTN_BACKEND=${PRIMUS_TURBO_ATTN_BACKEND:-}
# Primus-Turbo grouped GEMM for the experts; False: TE's grouped GEMM (one hipBLASLt GEMM per expert)
export USE_TURBO_GROUPED_GEMM=${USE_TURBO_GROUPED_GEMM:-True}
# bf16:flydsl (Primus-Turbo's FlyDSL kernels; Primus raises their 64-expert weight-gradient cap to
# the 128 local experts of one GPU on gfx1250) or default (Primus-Turbo's choice: Triton). Empty:
# bf16:flydsl, or default with gradient accumulation fusion under MegaMoE or where FlyDSL's
# weight-gradient GEMM cannot accumulate (Primus-Turbo before 0.7.1); decided in the container, below.
export TURBO_GROUPED_GEMM_BACKEND=${TURBO_GROUPED_GEMM_BACKEND:-}
TURBO_GROUPED_GEMM_BACKEND=${TURBO_GROUPED_GEMM_BACKEND,,}
# MegaMoE (--use_turbo_mega_moe), Primus-Turbo's fused dispatch + expert + combine layer: True, False,
# or auto: on with 2 to 8 expert-parallel ranks when the Primus-Turbo in use has its gfx1250 kernels.
# One expert-parallel rank has no dispatch to fuse.
export USE_TURBO_MEGA_MOE=${USE_TURBO_MEGA_MOE:-auto}
# Weight gradients accumulated straight into the BF16 gradient buffer (--gradient_accumulation_fusion):
# True, False, or auto: on where the experts' weight-gradient kernel accumulates: MegaMoE's, and on one
# GPU the FlyDSL grouped GEMM's from Primus-Turbo 0.7.1. Before that the experts would need the Triton
# grouped GEMM for it, which costs more than the fusion saves.
export GRADIENT_ACCUMULATION_FUSION=${GRADIENT_ACCUMULATION_FUSION:-auto}
export MOCK_DATA=${MOCK_DATA:-True}
export PROFILE=${PROFILE:-False}
# hipBLASLt kernels tuned for this example's GEMMs (README.md), unless HIPBLASLT_TUNING_OVERRIDE_FILE
# names another file or is empty (hipBLASLt's own choice)
mi455x_hipblaslt_tuning "$(dirname "${SCRIPT}")/hipblaslt_tuning/minimax_m3-gfx1250-hipblaslt_e1e7fdcab9-rocm_10.2.0a20261011.txt"
# 1: Primus's HIP Adam applies the clip coefficient in-kernel and writes the BF16 parameters, so
# the step has no host sync, no separate grad scale and no parameter copy. Megatron then logs no
# grad norm. The other two need the first. The BF16 writeback needs separate FP32 master
# parameters, which the config's precision-aware optimizer (BF16 grads and moments) does not keep,
# so the default is 0. The M3.1-Flash experiments set them to 1, with
# PRIMUS_FUSED_ADAM_MCORE_MASTER for the FP32 masters, in their `env:` block, which replaces the
# values exported here.
export PRIMUS_FUSED_ADAM_CLIP=${PRIMUS_FUSED_ADAM_CLIP:-0}
export PRIMUS_FUSED_ADAM_BF16_WRITEBACK=${PRIMUS_FUSED_ADAM_BF16_WRITEBACK:-${PRIMUS_FUSED_ADAM_CLIP}}
export PRIMUS_STATIC_BF16_LOSS_SCALE_CPU=${PRIMUS_STATIC_BF16_LOSS_SCALE_CPU:-${PRIMUS_FUSED_ADAM_CLIP}}

case "${PRIMUS_MSA_BACKEND}" in
    flydsl | eager) ;;
    *)
        echo "PRIMUS_MSA_BACKEND must be flydsl or eager, not '${PRIMUS_MSA_BACKEND}'" >&2
        exit 2
        ;;
esac
case "${PRIMUS_TURBO_ATTN_BACKEND,,}" in
    "" | flydsl | triton) ;;
    *)
        echo "PRIMUS_TURBO_ATTN_BACKEND must be flydsl or triton, not '${PRIMUS_TURBO_ATTN_BACKEND}'" >&2
        exit 2
        ;;
esac
# The two switches may also come as arguments (--use_turbo_mega_moe, --gradient_accumulation_fusion),
# which then replace the variables: the last "--name value" or "--name=value" among the arguments.
arg_value() {
    local name=$1 value="" i
    shift
    for ((i = 1; i <= $#; i++)); do
        if [[ "${!i}" == "--${name}" && $i -lt $# ]]; then
            local next=$((i + 1))
            value=${!next}
        elif [[ "${!i}" == "--${name}="* ]]; then
            value=${!i#*=}
        fi
    done
    echo "${value}"
}
ARG_VALUE=$(arg_value use_turbo_mega_moe "$@")
USE_TURBO_MEGA_MOE=${ARG_VALUE:-${USE_TURBO_MEGA_MOE}}
ARG_VALUE=$(arg_value gradient_accumulation_fusion "$@")
GRADIENT_ACCUMULATION_FUSION=${ARG_VALUE:-${GRADIENT_ACCUMULATION_FUSION}}
for switch in USE_TURBO_MEGA_MOE GRADIENT_ACCUMULATION_FUSION; do
    case "${!switch,,}" in
        auto) declare "${switch}=auto" ;;
        true | 1 | yes) declare "${switch}=True" ;;
        false | 0 | no) declare "${switch}=False" ;;
        *)
            echo "${switch} must be True, False or auto, not '${!switch}'" >&2
            exit 2
            ;;
    esac
done
if [[ "${PRIMUS_TP}" != 1 ]]; then
    echo "MSA has no tensor parallel; PRIMUS_TP must be 1, not '${PRIMUS_TP}'" >&2
    exit 2
fi
if (( PRIMUS_TOTAL_LAYERS < 4 )); then
    echo "PRIMUS_TOTAL_LAYERS must be >= 4 so the first three layers stay dense (got ${PRIMUS_TOTAL_LAYERS})" >&2
    exit 2
fi
if (( GPUS_PER_NODE % PRIMUS_PP != 0 )); then
    echo "GPUS_PER_NODE=${GPUS_PER_NODE} is not divisible by PRIMUS_PP=${PRIMUS_PP}" >&2
    exit 2
fi
DP=$((GPUS_PER_NODE / PRIMUS_PP))
# expert parallel over the whole data-parallel group unless set
export PRIMUS_EP=${PRIMUS_EP:-${DP}}
if (( DP % PRIMUS_EP != 0 || 128 % PRIMUS_EP != 0 )); then
    echo "PRIMUS_EP=${PRIMUS_EP} must divide the data-parallel size ${DP} and the 128 experts" >&2
    exit 2
fi
export GBS=${GBS:-$((MBS * DP))}
if (( GBS % (MBS * DP) != 0 )); then
    echo "GBS=${GBS} must be divisible by MBS*DP=$((MBS * DP))" >&2
    exit 2
fi
# the yaml's moe_layer_freq, sparse_attention_freq and sparse_disable_index_value
export PRIMUS_LAYER_FREQ="([0]*3+[1]*$((PRIMUS_TOTAL_LAYERS - 3)))"

mi455x_experiment "minimax_m3_${GPUS_PER_NODE}gpu_ep${PRIMUS_EP}_$(date +%Y%m%d_%H%M%S)"

# PRIMUS_LAUNCHER=container: re-run in a container with the settings above, plus the single-node
# variables `primus-cli container` passes through
mi455x_launch minimax-m3-mi455x "${MI455X_FORWARD[@]}" TURBO_GROUPED_GEMM_BACKEND GRADIENT_ACCUMULATION_FUSION -- "$@"

# The flydsl backend needs Primus-Turbo's gfx1250 head-dim-128 kernels (README.md). Without them the
# first attention call raises ValueError, after the model and optimizer are built; stop here instead.
HAS_FLYDSL_ATTENTION=$(mi455x_turbo_has attention.flydsl.mha)
if [[ "${HAS_FLYDSL_ATTENTION}" == True ]]; then
    USE_TURBO_ATTENTION=${USE_TURBO_ATTENTION:-True}
    PRIMUS_TURBO_ATTN_BACKEND=${PRIMUS_TURBO_ATTN_BACKEND:-flydsl}
else
    USE_TURBO_ATTENTION=${USE_TURBO_ATTENTION:-False}
    PRIMUS_TURBO_ATTN_BACKEND=${PRIMUS_TURBO_ATTN_BACKEND:-triton}
    if [[ "${USE_TURBO_ATTENTION,,}" =~ ^(true|1|yes)$ && "${PRIMUS_TURBO_ATTN_BACKEND,,}" == flydsl ]]; then
        TURBO_PKG=$(mi455x_turbo_has --where)
        echo "PRIMUS_TURBO_ATTN_BACKEND=flydsl needs a Primus-Turbo with the gfx1250 FlyDSL attention kernels," \
            "which ${TURBO_PKG:-this Python environment} lacks. Set TURBO_DIR to such a checkout (README.md)" \
            "or PRIMUS_TURBO_ATTN_BACKEND=triton." >&2
        exit 2
    fi
fi
export USE_TURBO_ATTENTION PRIMUS_TURBO_ATTN_BACKEND

# Triton's gfx1250 expert scheduling off in the container's Triton, unless PATCH_TRITON_EXPERT_SCHEDULING=0
mi455x_patch_triton

# The Primus-Turbo package in use: named in the message below, and read for the accumulate gate
TURBO_PKG=$(mi455x_turbo_has --where)
# MegaMoE needs Primus-Turbo's gfx1250 kernels (tas-20261019's Primus-Turbo predates them) and 2 to 8
# expert-parallel ranks; Primus leaves the Megatron MoE layer in place otherwise.
if [[ "${USE_TURBO_MEGA_MOE}" == auto ]]; then
    USE_TURBO_MEGA_MOE=False
    if ((PRIMUS_EP >= 2 && PRIMUS_EP <= 8)) && [[ "$(mi455x_turbo_has mega_moe.bf16)" == True ]]; then
        USE_TURBO_MEGA_MOE=True
    fi
    echo "USE_TURBO_MEGA_MOE=auto: ${USE_TURBO_MEGA_MOE} (EP ${PRIMUS_EP}, Primus-Turbo at ${TURBO_PKG:-none})"
fi
# FlyDSL's expert weight-gradient GEMM adds into main_grad (beta=1), fp32 or BF16, from the Primus-Turbo
# whose accumulate gate takes out_dtype (0.7.1); with an older one gradient_accumulation_fusion needs
# TURBO_GROUPED_GEMM_BACKEND=default.
FLYDSL_WGRAD_ACCUM=False
if grep -A4 '^def grouped_gemm_bf16_variable_k_accum_supported(' \
    "${TURBO_PKG}/flydsl/grouped_gemm/grouped_gemm_bf16_kernel_gfx1250.py" 2>/dev/null | grep -q out_dtype; then
    FLYDSL_WGRAD_ACCUM=True
fi
if [[ "${GRADIENT_ACCUMULATION_FUSION}" == True && "${TURBO_GROUPED_GEMM_BACKEND}" == *flydsl* &&
    "${FLYDSL_WGRAD_ACCUM}" == False ]]; then
    echo "gradient accumulation fusion needs TURBO_GROUPED_GEMM_BACKEND=default with the Primus-Turbo at" \
        "${TURBO_PKG:-none}, not '${TURBO_GROUPED_GEMM_BACKEND}'" >&2
    exit 2
fi
if [[ "${GRADIENT_ACCUMULATION_FUSION}" == auto ]]; then
    GRADIENT_ACCUMULATION_FUSION=False
    if [[ "${USE_TURBO_MEGA_MOE}" == True ]]; then
        if [[ "${TURBO_GROUPED_GEMM_BACKEND}" != *flydsl* ]] && ((PRIMUS_EP >= 2 && PRIMUS_EP <= 8)); then
            GRADIENT_ACCUMULATION_FUSION=True
        fi
    # One GPU only: without MegaMoE on more, the fusion stays off (not measured there).
    elif [[ "${FLYDSL_WGRAD_ACCUM}" == True && "${USE_TURBO_GROUPED_GEMM,,}" =~ ^(true|1|yes)$ &&
        ("${TURBO_GROUPED_GEMM_BACKEND}" == "" || "${TURBO_GROUPED_GEMM_BACKEND}" == *flydsl*) ]] &&
        ((GPUS_PER_NODE == 1)); then
        GRADIENT_ACCUMULATION_FUSION=True
    fi
    echo "GRADIENT_ACCUMULATION_FUSION=auto: ${GRADIENT_ACCUMULATION_FUSION}"
fi
if [[ -z "${TURBO_GROUPED_GEMM_BACKEND}" ]]; then
    if [[ "${GRADIENT_ACCUMULATION_FUSION}" == True &&
        ("${USE_TURBO_MEGA_MOE}" == True || "${FLYDSL_WGRAD_ACCUM}" == False) ]]; then
        TURBO_GROUPED_GEMM_BACKEND=default
    else
        TURBO_GROUPED_GEMM_BACKEND=bf16:flydsl
    fi
fi

# ENV_ARGS: the MI455X options of `primus-cli direct`, with TURBO_DIR first on PYTHONPATH when set
# shellcheck disable=SC2119  # no further variables
mi455x_env_args

# The two switches are passed below from the variables resolved above. Their raw "--name value"
# tokens are dropped here, so that Primus does not read them a second time (it would take "no" as true).
strip_switches() {
    local skip=0 a
    for a in "$@"; do
        if ((skip)); then
            skip=0
            continue
        fi
        case "$a" in
            --use_turbo_mega_moe | --gradient_accumulation_fusion) skip=1 ;;
            --use_turbo_mega_moe=* | --gradient_accumulation_fusion=*) ;;
            *) printf '%s\0' "$a" ;;
        esac
    done
}
KEPT_ARGS=()
mapfile -d '' -t KEPT_ARGS < <(strip_switches "$@")

mi455x_log_dir
./primus-cli direct "${ENV_ARGS[@]}" -- train pretrain --config "${EXP}" \
    --train_iters "${TRAIN_ITERS}" \
    --micro_batch_size "${MBS}" \
    --global_batch_size "${GBS}" \
    --tensor_model_parallel_size "${PRIMUS_TP}" \
    --pipeline_model_parallel_size "${PRIMUS_PP}" \
    --expert_model_parallel_size "${PRIMUS_EP}" \
    --use_turbo_attention "${USE_TURBO_ATTENTION}" \
    --use_turbo_grouped_gemm "${USE_TURBO_GROUPED_GEMM}" \
    --turbo_grouped_gemm_backend "${TURBO_GROUPED_GEMM_BACKEND}" \
    --use_turbo_mega_moe "${USE_TURBO_MEGA_MOE}" \
    --gradient_accumulation_fusion "${GRADIENT_ACCUMULATION_FUSION}" \
    --mock_data "${MOCK_DATA}" \
    --profile "${PROFILE}" \
    --use_pytorch_profiler "${PROFILE}" \
    --profile_step_start 6 \
    --profile_step_end 8 \
    ${KEPT_ARGS[@]+"${KEPT_ARGS[@]}"} 2>&1 | tee "${LOG_DIR}/train.log"
