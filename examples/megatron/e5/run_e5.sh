#!/bin/bash
# E5: GPT-OSS-20B with the HPE MLPerf v6.0 setup on 4x MI455X (gfx1250); runs inside the MI455X container.
# Paths (defaults = the tested layout; the work dir is mounted at /w in the container):
#   E5_WORK (/w): runs/, logs/, cache/, triton_cache/, ws/, ckpt/, dose/ live here
#   E5_PRIMUS_DIR ($E5_WORK/Primus), E5_TURBO_DIR ($E5_WORK/Primus-Turbo), E5_DATA ($E5_WORK/data/c4_e4_3b),
#   E5_REF_ENV ($E5_WORK/ref_env_e5.txt; a copy is in this directory), E5_TRITON_MAIN (/ro/triton_main: Triton 3.9 package dir)
# usage: run_e5.sh <arm: mi_bf16|mi_mxfp8|mi_mxfp8_s3|mi_s3ref|mi_mxfp8_k8|envref> [train_iters (6144)]
#   env: E5_GRAD_EVERY (64: grads.jsonl), E5_EVAL_INTERVAL / E5_EVAL_ITERS (512 / 43; smokes only), E5_INJECT_K (8), E5_EVERY (512: wstats / router / probe cadence), E5_NONUMBUG=1 (no instrumentation), E5_TAG (name suffix), E5_NUM_LAYERS (24), E5_STOP_AT (exit after this many steps, data/LR schedule still for
#        train_iters), E5_EXTRA (extra Megatron args), NUMBUG_PROBE (1), E5_LOAD (checkpoint dir to load; cross-platform gate only)
# Layout TP1 PP1 EP1 DP4, MBS 3, GBS 24 (GA 2), seq 8192, seed 121. All model / optimizer / schedule values are in
# examples/megatron/configs/MI455X/gpt_oss_20B-E5-hpe.yaml (+ the E5_* "dump" overrides below).
set -uo pipefail
arm=$1; iters=${2:-6144}
W=${E5_WORK:-/w}
PRIMUS_DIR=${E5_PRIMUS_DIR:-$W/Primus}; TURBO_DIR=${E5_TURBO_DIR:-$W/Primus-Turbo}; TRITON_DIR=${E5_TRITON_MAIN:-/ro/triton_main}
name=${arm}_s121${E5_TAG:-}
OUT=$W/runs/$name
[ -e $OUT/DONE ] && { echo "refusing to overwrite finished run $OUT"; exit 2; }
SI=0   # no checkpoints (pilots and full runs); every run starts from step 0, a crash restarts from 0
CK=$W/ckpt/$name     # resumable: checkpoint every E5_SAVE_INTERVAL (512) steps; a restart resumes from the latest
RESUME=0; [ -s $CK/latest_checkpointed_iteration.txt ] && [ "$SI" != 0 ] && RESUME=1
if [ $RESUME = 0 ]; then rm -rf $OUT $CK; rm -f $W/logs/$name.log; fi
mkdir -p $OUT $W/logs $W/cache $W/triton_cache $W/ws
C4=${E5_DATA:-$W/data/c4_e4_3b}
TUNE=$PRIMUS_DIR/examples/megatron/models/gpt-oss/hipblaslt_tuning/gpt_oss-gfx1250-hipblaslt_e1e7fdcab9-rocm_10.2.0a20261011-v128k.txt
# kernel-only performance flags, identical in every arm (core attention: BF16 Triton sink kernels, all layers)
PERF="USE_ROCM_AITER_ROPE_BACKEND=0 PRIMUS_TRITON_RMSNORM=1 PRIMUS_ATTN_OUT_SWAP=1 PRIMUS_GPTOSS_SINK_ATTN=1 PRIMUS_GPTOSS_FLY_ATTN=0 ${E5_PERF:-}"
# MXFP8-recipe defaults pinned to the BF16 path so every arm runs the same training math
PIN="PRIMUS_OPTB_EMB_SUMSQ=0 PRIMUS_GRAD_NORM_FROM_NAN_CHECK=0 PRIMUS_MB_GNORM=0 PRIMUS_WGRAD_BETA0=0 PRIMUS_LM_HEAD_WGRAD_TORCH=0 PRIMUS_LM_HEAD_WGRAD_LAYOUT=nt PRIMUS_EMB_MAIN_GRAD=0 PRIMUS_GLUE_EMB_TOUCHED=0 PRIMUS_LAUNCH_EMB_SORT=0 PRIMUS_BUBBLE_LAG_LOG=0 PRIMUS_BUBBLE_SKIP_DP1_AG=0 PRIMUS_FUSE2_PREFETCH=0 PRIMUS_FUSE2_LOSS=0 PRIMUS_STATIC_BF16_LOSS_SCALE_CPU=0 PRIMUS_OVERLAP=0"
# values from the GB300 resolved config ("dump"); defaults = GPTModelProvider / TransformerConfig defaults
DUMP="E5_LN_EPS=${E5_LN_EPS:-1.0e-05} E5_QK_LN=${E5_QK_LN:-false} E5_INIT_STD=${E5_INIT_STD:-0.02} E5_VOCAB_DIV=${E5_VOCAB_DIV:-128} E5_ADAM_STEP0=${E5_ADAM_STEP0:-1}"
ARGS="--seed 121 --train_iters $iters --eval_interval ${E5_EVAL_INTERVAL:-512} --eval_iters ${E5_EVAL_ITERS:-43} --log_interval 1
 --train_data_path $C4/data/c4-train.en_6_sub_text_document --valid_data_path $C4/data/c4-validation-91205-samples.en_text_document
 --test_data_path $C4/data/c4-validation-91205-samples.en_text_document
 --moe_router_dtype ${E5_ROUTER_DTYPE:-None} --tokenizer_model $C4/tokenizer --data_cache_path $W/cache --gradient_accumulation_fusion True
 --use_turbo_grouped_gemm True --turbo_grouped_gemm_backend bf16:flydsl ${E5_EXTRA:-}"
FP8E="PRIMUS_TURBO_FP8_PAD=1 PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0 NUMBUG_MX_EXPERTS=1 NUMBUG_COUNT=1 NUMBUG_GA=2"
FP8A="--fp8 e4m3 --fp8_recipe mxfp8 --use_turbo_gemm True"
REF=${E5_REF_ENV:-$W/ref_env_e5.txt}; CHK=""
case $arm in
  envref)      AE=""; AA=""; CHK="NUMBUG_UNPIN=1" ;;
  mi_bf16)     AE=""; AA="" ;;
  mi_mxfp8)    AE="$FP8E"; AA="$FP8A" ;;
  mi_mxfp8_s3) AE="$FP8E NUMBUG_SCHEME=s3 NUMBUG_S3_FUSED=1"; AA="$FP8A" ;;
  mi_s3ref)    AE="$FP8E NUMBUG_SCHEME=s3"; AA="$FP8A" ;;
  # sensitivity arm: reference (unfused) s3 + optional output perturbation, k = E5_INJECT_K (8)
  mi_mxfp8_k8) G=$W/dose/inject_gamma_v3.json; [ -s $G ] || { echo "missing $G"; exit 2; }
               AE="$FP8E NUMBUG_SCHEME=s3 NUMBUG_INJECT=${E5_INJECT_K:-8} NUMBUG_INJECT_GAMMA=$G"; AA="$FP8A" ;;
  *) echo "bad arm $arm"; exit 2 ;;
esac
[ "$arm" = envref ] || [ -s $REF ] || { echo "missing $REF: run 'run_e5.sh envref 20' first"; exit 2; }
n=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null | tail -1)
[ "$n" = 4 ] || { echo "expected 4 visible GPUs, got '$n'"; exit 4; }
echo "arm=$arm iters=$iters stop_at=${E5_STOP_AT:-} layers=${E5_NUM_LAYERS:-24} start=$(date -u +%FT%TZ) host=$(hostname) resume=$RESUME$( [ $RESUME = 1 ] && echo " from_iter=$(cat $CK/latest_checkpointed_iteration.txt)")" >> $OUT/node.txt
SAVE=""   # no checkpoints at all (pilots and full runs); never --save
NBOUT=$OUT; [ "${E5_NONUMBUG:-0}" = 1 ] && NBOUT=""   # read-only check: no instrumentation
STOP=""; [ -n "${E5_STOP_AT:-}" ] && STOP="--exit_interval ${E5_STOP_AT}"
LOAD=""; [ -n "${E5_LOAD:-}" ] && LOAD="--load ${E5_LOAD} --no_load_optim True --no_load_rng True --finetune True"
cd $PRIMUS_DIR
ulimit -c 0
PP=$TRITON_DIR:$TURBO_DIR:$TURBO_DIR/build/pydeps:$PRIMUS_DIR:$PRIMUS_DIR/third_party/Megatron-LM
# Triton 3.8 expert scheduling off for gfx1250 (patched in this container's Triton, same as run_gpt_oss_mi455x.sh)
TAC="$(python -c 'import os, triton; print(os.path.join(os.path.dirname(triton.__file__), "backends", "amd", "compiler.py"))' 2>/dev/null | tail -1)"
if [ -f "$TAC" ] && grep -q '^def is_expert_scheduling_enabled(arch):' "$TAC" && ! grep -A1 '^def is_expert_scheduling_enabled(arch):' "$TAC" | grep -q '^    return False$'; then
  sed -i '/^def is_expert_scheduling_enabled(arch):/a\    return False' "$TAC"
fi
env MASTER_PORT=${MASTER_PORT:-23511} TRITON_MAIN=$TRITON_DIR TRITON_CACHE_DIR=$W/triton_cache \
  PRIMUS_GPU_MODEL=MI455X TRITON_HIP_USE_EXPERT_SCHEDULING=0 PRIMUS_TURBO_ATTN_BACKEND=triton HSA_COREDUMP_PATTERN=/dev/null \
  NNODES=1 GPUS_PER_NODE=4 HIP_VISIBLE_DEVICES=0,1,2,3 PRIMUS_TP=1 PRIMUS_PP=1 PRIMUS_EP=1 PRIMUS_TEAM=amd PRIMUS_USER=e5 \
  PRIMUS_WORKSPACE=$W/ws PRIMUS_EXP_NAME=$name PYTHONDONTWRITEBYTECODE=1 \
  HIPBLASLT_TUNING_OVERRIDE_FILE=$TUNE NUMBUG_REF_ENV=$REF NUMBUG_OUT=$NBOUT NUMBUG_SEED=121 E5_LOSSLOG=$OUT/losslog.jsonl E5_GRAD_EVERY=${E5_GRAD_EVERY:-64} E5_INSTR=${E5_INSTR:-1} \
  NUMBUG_PROBE=${NUMBUG_PROBE:-1} NUMBUG_PROBE_EVERY=${E5_EVERY:-512} NUMBUG_EVERY=${E5_EVERY:-512} NUMBUG_VAL_SEQS=0 NUMBUG_FINAL_SEQS=0 \
  NUMBUG_LOG_ITERS=${NUMBUG_LOG_ITERS:-1,1000} E5_NUM_LAYERS=${E5_NUM_LAYERS:-24} $DUMP \
  $PERF $PIN $AE $CHK \
  ./primus-cli direct --env "PYTHONPATH=$PP" --env PYTHONDONTWRITEBYTECODE=1 -- train pretrain --config examples/megatron/configs/MI455X/gpt_oss_20B-E5-hpe.yaml \
    --disable_wandb True --profile False --disable_tensorboard True $ARGS $AA $STOP $SAVE $LOAD >> $W/logs/$name.log 2>&1
rc=$?
echo "exit rc=$rc $(date -u +%FT%TZ)" >> $OUT/node.txt
if [ "$arm" = envref ] && [ $rc = 0 ]; then
  sed -n 's/^  \(PRIMUS_[A-Z0-9_]*=.*\)$/\1/p' $OUT/manifest.txt | grep -v '^PRIMUS_EXP_NAME=' > $REF
  echo "wrote $REF ($(wc -l < $REF) names)"
fi
[ $rc = 0 ] && [ -z "${E5_STOP_AT:-}" ] && touch $OUT/DONE
echo "== $name rc=$rc"; grep -aE "iteration +[0-9]+/" $W/logs/$name.log | tail -2 | cut -c1-300
exit $rc
