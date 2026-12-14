#!/bin/bash
# E5 GB300 launcher: reproduces HPE run.sub (single node, no Slurm) inside `docker run`.
# usage: WORK=... GPU_UUIDS=... launch.sh <run_name> <mode: plain|instr> [VAR=value ...]   (extra env overrides, e.g. FP8=False MAX_STEPS=12288)
# - sources config_GB300_2x4x3xtp1pp1cp1ep1_mxfp8.sh and applies the user's exports, exactly as given
# - run.sub-derived vars: SEED = SEED_BASE - 1 + experiment_index(1) = SEED, NEMO_RESULTS_SUBDIR = DATESTAMP, NV_MLPERF_DEBUG=1
# - mounts as config_mounts.sh: LOGDIR:/results, NPY_INDEX_DIR:/npy_index, MEM_DUMP_DIR:/mem_dump,
#   tokenizer:/workspace/llm/nemo_tokenizer:ro, preproc data:/preproc_data:ro (train subset presented under the HPE name)
# - each rank runs ./run_and_time.sh (plain) or ./run_and_time_instr.sh (instr: same script, pretrain_instr.py wrapper)
#   via torchrun --no-python (sets RANK/LOCAL_RANK/WORLD_SIZE/LOCAL_WORLD_SIZE=4/MASTER_*; like srun + slurm2pytorch)
set -euo pipefail
RUN=$1; MODE=$2; shift 2
E=${WORK:?set WORK}                          # holds build_ctx/ (patched HPE impl), src/ (this directory), runs/
D=${DATA:-$WORK/data/c4_e4_3b}             # c4_e4_3b subset + MLPerf val + tokenizer (common/)
IMPL=$E/build_ctx
IMG=${IMG:-hpe-gptoss:ngc2604}              # docker build -t $IMG $WORK/build_ctx
UUIDS=${GPU_UUIDS:?set GPU_UUIDS to the 4 GPU UUIDs, comma-separated (nvidia-smi -L)}
RD=$E/runs/$RUN
LOCAL=${LOCAL_SCRATCH:-/var/tmp/e5}/$RUN          # npy index + mem_dump on local disk (run.sub default: under LOGDIR)
mkdir -p $RD/results $LOCAL/npy_index $LOCAL/mem_dump
DATESTAMP=$(date +'%y%m%d%H%M%S%N')

# --- environment exactly as the user's recipe (+ overrides), captured from a clean shell
env -i HOME=/tmp PATH=/usr/bin:/bin bash -c "
  set -a
  cd $IMPL
  source config_GB300_2x4x3xtp1pp1cp1ep1_mxfp8.sh
  export DGXNNODES=1 DGXNGPU=4 GLOBAL_BATCH_SIZE=24 MINIBS=6 MICRO_BATCH_SIZE=3
  export LOG_EVERY_N_STEPS=1 SEED=121
  export BINDCMD=/workspace/e5/bind_node.sh
  for kv in $*; do export \"\$kv\"; done
  SEED_BASE=\$SEED; export SEED=\$((SEED_BASE - 1 + 10#1))
  export DATESTAMP=$DATESTAMP NEMO_RESULTS_SUBDIR=$DATESTAMP LOGBASE=$DATESTAMP NV_MLPERF_DEBUG=1
  export MODEL_NAME=gpt_oss_\${MODEL_SIZE} MODEL_FRAMEWORK=pytorch _experiment_index=1 NEXP=1
  export MLPERF_RULESET=6.0.0 SHARE_RERUNS=0 MASTER_PORT=29500
  env
" | grep -v -E '^(PWD|OLDPWD|SHLVL|_|HOME|PATH|kv)=' > $RD/env.list
cp $RD/env.list $RD/results/host_env.list

docker rm -f e5_$RUN >/dev/null 2>&1 || true
# detached (no --rm, so a failed container can be inspected); the container tees all output to /results/console.log,
# and a host-side `docker logs -f` copy goes to $RD/docker.log (survives the ssh session: setsid nohup)
docker run -d --name e5_$RUN \
  --gpus "\"device=$UUIDS\"" --device /dev/nvidia-caps-imex-channels/channel0 \
  --ipc=host --network=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --env-file $RD/env.list -e CUDNN_PATH=/usr/lib/aarch64-linux-gnu -e E5_MODE=$MODE -e E5_UUIDS=$UUIDS \
  -v $RD/results:/results \
  -v $LOCAL/npy_index:/npy_index -v $LOCAL/mem_dump:/mem_dump \
  -v $D/tokenizer:/workspace/llm/nemo_tokenizer:ro \
  -v $D/data/c4-train.en_6_sub_text_document.bin:/preproc_data/c4-train.en_6_text_document.bin:ro \
  -v $D/data/c4-train.en_6_sub_text_document.idx:/preproc_data/c4-train.en_6_text_document.idx:ro \
  -v $D/data/c4-validation-91205-samples.en_text_document.bin:/preproc_data/c4-validation-91205-samples.en_text_document.bin:ro \
  -v $D/data/c4-validation-91205-samples.en_text_document.idx:/preproc_data/c4-validation-91205-samples.en_text_document.idx:ro \
  -v $E/src:/workspace/e5:ro \
  -w /workspace/llm $IMG bash -c '
    exec > >(tee -a /results/console.log) 2>&1
    set -e
    got=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort | paste -sd,)
    want=$(echo $E5_UUIDS | tr , "\n" | sort | paste -sd,)
    [ "$got" = "$want" ] || { echo "GPU UUID MISMATCH: $got"; exit 3; }
    echo "GPU UUIDs OK: $got"
    nvidia-smi --query-gpu=index,name,uuid,clocks.max.sm,power.limit --format=csv
    if [ "$E5_MODE" = instr ]; then
      sed "s#/workspace/llm/pretrain.py#/workspace/e5/pretrain_instr.py#" run_and_time.sh > /tmp/run_and_time_instr.sh
      chmod +x /tmp/run_and_time_instr.sh; S=/tmp/run_and_time_instr.sh
    else S=./run_and_time.sh; fi
    echo "E5 launching $S at $(date -u +%FT%TZ)"
    set +e
    torchrun --nproc_per_node=$DGXNGPU --nnodes=1 --master_addr=127.0.0.1 --master_port=$MASTER_PORT --no-python $S
    rc=$?; echo "E5 exit $rc at $(date -u +%FT%TZ)"; chown -R '"$(id -u):$(id -g)"' /results; exit $rc'
setsid nohup docker logs -f e5_$RUN > $RD/docker.log 2>&1 < /dev/null &
echo "started container e5_$RUN; console: $RD/results/console.log"
