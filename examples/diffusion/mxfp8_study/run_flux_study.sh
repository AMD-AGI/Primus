#!/bin/bash
# FLUX.1-schnell (MLPerf recipe, data subset) on 4x MI455X (gfx1250): BF16 vs MXFP8 vs MXFP8 + Scheme 3.
# Runs INSIDE the container (yyq_flux: image amdprimus/amdprimus:tas-20261109; /f = ~/flux_mxfp8, /t = Primus-Turbo
# E5 build (read-only), /ro/triton_main = Triton 3.9 build (read-only)).
# GB300 (CUDA build of torch detected): container yyq_flux_gb (NGC PyTorch 26.11, TE 2.21; /f = shared flux_mxfp8 directory);
#   arms bf16 | te_mxfp8 (the same 228 block Linears as TE MXFP8 GEMMs, mxfp8_te_linear.py); no Turbo / Triton mounts.
# usage: run_flux_study.sh <arm: bf16|mxfp8|mxfp8_s3|mxfp8_s3ref|te_mxfp8> <max_steps> [tag]
#   FS_PORTABLE=1: FLUX_PORTABLE_INIT=1 FLUX_PORTABLE_NOISE=1 (portable_rng.py: same initial weights and noise on
#   MI455X and GB300); must be set alike on both platforms
#   mxfp8_s3ref = unfused reference Scheme 3 (smoke gate: must be bit-identical to mxfp8_s3)
# env (defaults = the study config; smokes override):
#   FS_MBS (32) FS_GA (1) FS_LR (1e-4) FS_WARMUP (800) FS_EVAL_EVERY (32768 samples) FS_SEED (10007)
#   FS_TRAIN_N (train subset size, must match the data) FS_EVAL_N (eval subset size) FS_ATTN (sdpa)
#   FS_TIMEOUT (outer timeout, s; default 6 h) FS_NGPU (4) FS_GPUS (0,1,2,3) FS_EXTRA_ENV (extra VAR=val ...)
#   FS_TRAIN_DIR (cc12m_subset) FS_PRIMUS (/f/Primus: tree to run) FS_CONFIG (study yaml, relative to FS_PRIMUS)
#   FS_NONUMBUG=1 (no NUMBUG_OUT instrumentation) FS_OBS=1 (read-only observer /f/scripts/obs, -> $OUT/obs)
#   FS_EVAL_DIR (coco_subset) FS_PP_PRE (directories prepended to PYTHONPATH, e.g. profiling hooks)
#   FS_DATA_FADVISE (1): FLUX_DATA_FADVISE, release each dataset shard from the host page cache after reading a sample
#   (keeps host memory free; streaming the full dataset otherwise fills the page cache and the resulting reclaim /
#   page migration evicts the GPU queues). FS_EVICT_LOG (1): FLUX_EVICT_LOG, per-step GPU queue eviction log
#   ($OUT/evict_rank<r>.jsonl)
#   FS_PERF=1 (MI455X only): performance settings: fused Triton RoPE, deferred loss readback, pinned H2D and Triton fast
#   relaunch (same results bit for bit); Turbo flash attention (different kernel, same precision), per-block
#   torch.compile of the BF16 glue with the MXFP8 Linears eager, FSDP2 units of 4 blocks (larger reduce-scatters):
#   these three change last-bit results
set -uo pipefail
arm=$1; steps=$2; tag=${3:-}
F=/f
name=${arm}_s${FS_SEED:-10007}${tag:+_$tag}
OUT=$F/runs/$name
[ -e $OUT/DONE ] && { echo "refusing to overwrite finished run $OUT"; exit 2; }
mkdir -p $OUT $F/logs $F/triton_cache $F/ws
D=$F/data
MBS=${FS_MBS:-32}; GA=${FS_GA:-1}; NG=${FS_NGPU:-4}
IS_CUDA=$(python3 -c "import torch; print(1 if torch.version.cuda else 0)" 2>/dev/null | tail -1)
if [ "$IS_CUDA" = 1 ]; then PLAT=GB300; VIS="CUDA_VISIBLE_DEVICES=${FS_GPUS:-0,1,2,3}"; else PLAT=MI455X; VIS="HIP_VISIBLE_DEVICES=${FS_GPUS:-0,1,2,3}"; fi
PORT=""; [ "${FS_PORTABLE:-0}" = 1 ] && PORT="FLUX_PORTABLE_INIT=1 FLUX_PORTABLE_NOISE=1"
TRAIN_N=${FS_TRAIN_N:?set FS_TRAIN_N to the exact train subset size}
EVAL_N=${FS_EVAL_N:?set FS_EVAL_N to the exact eval subset size}
(( TRAIN_N % (NG * MBS * GA) == 0 )) || { echo "FS_TRAIN_N=$TRAIN_N not a multiple of NG*MBS*GA"; exit 2; }
(( EVAL_N % (NG * MBS) == 0 )) || { echo "FS_EVAL_N=$EVAL_N not a multiple of NG*MBS"; exit 2; }
(( (MBS * 256) % 512 == 0 && MBS >= 4 )) || { echo "MBS must be even and >= 4 (dsv4up M constraint)"; exit 2; }

# MLPerf FLUX recipe values (config_MI355X_*.sh / flux.1_schnell_t2i-pretrain.yaml) with the study's schedule.
# Every MI355X performance flag is pinned OFF: they are gfx950 kernels (FlyDSL / aiter / A6W4 packers) and several of
# them bypass nn.Linear.forward, which would take GEMMs off the instrumented MXFP8 path.
COMMON="DATASET_PATH=$D/${FS_TRAIN_DIR:-cc12m_subset} EVAL_DATASET_PATH=$D/${FS_EVAL_DIR:-coco_subset} EMPTY_ENCODINGS_PATH=$D/empty_encodings
 LOCAL_BATCH_SIZE=$MBS GRADIENT_ACCUMULATION_STEPS=$GA EVAL_BATCH_SIZE=$MBS MAX_STEPS=$steps
 LR=${FS_LR:-1.0e-4} WARMUP_STEPS=${FS_WARMUP:-800} WEIGHT_DECAY=0.1 ADAM_BETA2=0.95 SEED=${FS_SEED:-10007}
 PROMPT_DROPOUT_PROB=0.1 IMG_SIZE=256 DP_REPLICATE=1
 MLPERF_ENABLE=true FLUX_PERFORMANCE_MODE=nemo_mlperf MLPERF_WARMUP_TRAIN_STEPS=0 MLPERF_WARMUP_VALIDATION_STEPS=0
 TARGET_ACCURACY=0 VAL_CHECK_INTERVAL=${FS_EVAL_EVERY:-32768} MLPERF_TRAIN_SAMPLES=$TRAIN_N MLPERF_EVAL_TOTAL_SAMPLES=$EVAL_N
 MLLOG_OUTPUT_FILE=$OUT/mlperf.log OUTPUT_DIR=$OUT/out LOG_FREQ=1 ENABLE_WANDB_LOGGER=false
 SAVE_STEPS=0 SAVE_STRATEGY=none CHECKPOINT_KEEP_LATEST=0 RESUME_FROM_CHECKPOINT=
 ATTENTION_BACKEND=${FS_ATTN:-sdpa} GRADIENT_CHECKPOINTING=false GRADIENT_CHECKPOINTING_RATIO=0
 COMPILE_TRANSFORMER_BLOCKS=false COMPILE_OUTPUT_HEAD=false FSDP2_RESHARD_AFTER_FORWARD=false FSDP2_REDUCE_DTYPE=fp32
 DATALOADER_NUM_WORKERS=8 EVAL_DATALOADER_NUM_WORKERS=8 PROFILE=false
 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
 MLLOG_CONFIG_FILENAME=config_${PLAT}_1x${NG}x${MBS}_flux_study.sh MLLOG_SUBMISSION_PLATFORM=$PLAT
 MLLOG_LOWEST_NUMERICAL_PRECISION_IN_ATTN=bfloat16 MLLOG_LOWEST_NUMERICAL_PRECISION_IN_COMM=bfloat16
 FLUX_DATA_FADVISE=${FS_DATA_FADVISE:-1} FLUX_EVICT_LOG=${FS_EVICT_LOG:-1}"
OFF="FLUX_FLOAT8_RECIPE= FLUX_FP8_GEMM_BACKEND= FLUX_FP4_PASSES=off FLUX_FP8_ALL_GATHER=0 FLUX_FP4_ALL_GATHER=0
 FLUX_FUSED_NORM_ROPE=0 FLUX_ATTN_REGION=0 FLUX_ATTN_FLYDSL=0 FLUX_FUSED_DGELU_LEGPACK=0 FLUX_FUSED_DGELU_MLP=0
 FLUX_FWD_GELU_PACK=0 FLUX_GATE_DGATE=0 FLUX_LN_MOD_BWD=0 FLUX_FP4_DEOSC=0 FLUX_FUSED_ADAMW=0 FLUX_LOCAL_ADAMW=0
 FLUX_BATCH_PREFETCH=0 FLUX_LIGHT_LOG=0 FLUX_STEP_TIMING=0 FLUX_TIMESTEP_NOSYNC=0 FLUX_FPROP_SWITCH_STEP=
 FSDP_ALL_GATHER_BACKEND=nccl PIN_FLUX_T5_STACK=0"
MX="PRIMUS_TURBO_MXQ_AMAX_FLOOR=${FS_MXQ_FLOOR:-0} MLLOG_LOWEST_NUMERICAL_PRECISION_IN_LINEAR=fp8 FLUX_MXFP8=1 FLUX_MXFP8_MOD=${FS_MOD:-bf16} PRIMUS_TURBO_FP8_BLOCK_KERNEL=dsv4up PRIMUS_TURBO_FP8_PAD=1
 PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0 PRIMUS_TURBO_MXFP8_WCACHE=0 PRIMUS_TURBO_FP8_WCACHE=0 NUMBUG_COUNT=1 NUMBUG_GA=$GA"
PERF=""
if [ "${FS_PERF:-0}" = 1 ] && [ "$IS_CUDA" != 1 ]; then
  PERF="PRIMUS_FLUX_TRITON_ROPE=1 FLUX_ATTN_TURBO=1 FLUX_PERF_ASYNC_LOG=1 FLUX_PERF_PIN_H2D=1
 COMPILE_TRANSFORMER_BLOCKS=true COMPILE_FULLGRAPH=false TORCHINDUCTOR_CACHE_DIR=$F/inductor_cache
 PRIMUS_TURBO_FAST_LAUNCH=1 FLUX_FSDP_GROUP=4"
fi
case $arm in
  bf16)        AE="FLUX_MXFP8=0 MLLOG_LOWEST_NUMERICAL_PRECISION_IN_LINEAR=bfloat16" ;;
  mxfp8)       AE="$MX" ;;
  mxfp8_s3)    AE="$MX NUMBUG_SCHEME=s3 NUMBUG_S3_FUSED=1" ;;
  mxfp8_s3ref) AE="$MX NUMBUG_SCHEME=s3" ;;
  mxfp8_s1)    AE="$MX NUMBUG_SCHEME=s1" ;;   # Scheme 1 alone (reference path), v15/scheme1_only study
  mxfp8_s4)    AE="$MX NUMBUG_SCHEME=s4" ;;   # Scheme 4 (tile sign in the GEMM main loop), v15/scheme4 study
  te_mxfp8)    AE="MLLOG_LOWEST_NUMERICAL_PRECISION_IN_LINEAR=fp8 FLUX_MXFP8=0 FLUX_TE_MXFP8=1 FLUX_MXFP8_MOD=bf16" ;;
  *) echo "bad arm $arm"; exit 2 ;;
esac
n=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null | tail -1)
[ "$n" = "$NG" ] || { echo "expected $NG visible GPUs, got '$n'"; exit 4; }
echo "arm=$arm steps=$steps start=$(date -u +%FT%TZ) host=$(hostname)" >> $OUT/node.txt
PR=${FS_PRIMUS:-$F/Primus}
CFG=${FS_CONFIG:-examples/diffusion/configs/MI455X/flux.1_schnell_t2i-mxfp8-study.yaml}
cd $PR
ulimit -c 0
# MI455X: Primus-Turbo = the FLUX-only copy ~/flux_mxfp8/Primus-Turbo-flux (branch flux-mxq-floor: the E5 build + the
# PRIMUS_TURBO_MXQ_AMAX_FLOOR switch); FS_TURBO overrides (e.g. /t = the read-only E5 build)
TB=${FS_TURBO:-$F/Primus-Turbo-flux}
PP=/ro/triton_main:$TB:$TB/build/pydeps:$PR; [ "$IS_CUDA" = 1 ] && PP=$PR
NB="NUMBUG_OUT=$OUT"; [ "${FS_NONUMBUG:-0}" = 1 ] && NB="NUMBUG_OUT="
[ -n "${FS_PP_PRE:-}" ] && PP=$FS_PP_PRE:$PP
OBS=""; [ "${FS_OBS:-0}" = 1 ] && { PP=$F/scripts/obs:$PP; OBS="FLUX_OBS_OUT=$OUT/obs"; }
echo "tree=$PR config=$CFG $NB $OBS" >> $OUT/node.txt
# Triton 3.8 expert scheduling off for gfx1250 (same in-container edit as run_e5.sh; this container is dedicated)
TAC="$(python -c 'import os, triton; print(os.path.join(os.path.dirname(triton.__file__), "backends", "amd", "compiler.py"))' 2>/dev/null | tail -1)"
if [ "$IS_CUDA" != 1 ] && [ -f "$TAC" ] && grep -q '^def is_expert_scheduling_enabled(arch):' "$TAC" && ! grep -A1 '^def is_expert_scheduling_enabled(arch):' "$TAC" | grep -q '^    return False$'; then
  sed -i '/^def is_expert_scheduling_enabled(arch):/a\    return False' "$TAC"
fi
# GB300: primus-cli's runner env is ROCm-specific (ensure_rocm_ld_library_path fails without /opt/rocm), so on CUDA the
# same entry point (primus/cli/main.py, torchrun, rank-0 log filter) is started directly.
if [ "$IS_CUDA" = 1 ]; then
  LAUNCH="env PYTHONPATH=$PP torchrun --nproc_per_node $NG --nnodes 1 --node_rank 0 --master_addr localhost
    --master_port ${MASTER_PORT:-23611} --local-ranks-filter 0 primus/cli/main.py train pretrain --config $CFG"
else
  LAUNCH="./primus-cli direct --env PYTHONPATH=$PP --env PYTHONDONTWRITEBYTECODE=1 -- train pretrain --config $CFG"
fi
timeout -s TERM ${FS_TIMEOUT:-21600} env MASTER_PORT=${MASTER_PORT:-23611} TRITON_CACHE_DIR=$F/triton_cache \
  TRITON_HIP_USE_EXPERT_SCHEDULING=0 HSA_COREDUMP_PATTERN=/dev/null PYTHONDONTWRITEBYTECODE=1 PRIMUS_SKIP_PIP=1 \
  NNODES=1 NODE_RANK=0 GPUS_PER_NODE=$NG $VIS \
  PRIMUS_TEAM=amd PRIMUS_USER=flux PRIMUS_WORKSPACE=$F/ws PRIMUS_EXP_NAME=$name \
  $NB $OBS $PORT NUMBUG_SEED=${FS_SEED:-10007} NUMBUG_EVERY=${FS_WSTATS_EVERY:-256} E5_GRAD_EVERY=${FS_GRAD_EVERY:-64} \
  NUMBUG_LOG_ITERS=${NUMBUG_LOG_ITERS:-1,1000} NUMBUG_HASH_STEPS=${NUMBUG_HASH_STEPS:-4} NUMBUG_HASH_EXTRA=${NUMBUG_HASH_EXTRA:-} \
  $COMMON $OFF $AE $PERF ${FS_EXTRA_ENV:-} \
  $LAUNCH >> $F/logs/$name.log 2>&1
rc=$?
echo "exit rc=$rc $(date -u +%FT%TZ)" >> $OUT/node.txt
[ $rc = 0 ] && touch $OUT/DONE
echo "== $name rc=$rc"; grep -aE "step=[0-9]+ loss=" $F/logs/$name.log | tail -2 | cut -c1-300
exit $rc
