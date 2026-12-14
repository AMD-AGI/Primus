# Launching the E5 MLPerf GPT-OSS-20B training runs (MI455X and GB300)

These are the training runs of the E5 comparison: GPT-OSS-20B with the HPE MLPerf Training v6.0 setup, identical on both platforms.

| Platform | Arms |
|---|---|
| MI455X | `mi_bf16`, `mi_mxfp8` (plain MXFP8), `mi_mxfp8_s3` (MXFP8 + Scheme 3) |
| GB300 | `gb_bf16`, `gb_mxfp8` |

Every arm uses:
- 1 node × 4 GPUs: TP1 PP1 EP1 DP4, micro-batch 3, global batch 24 (grad accumulation 2), sequence 8192;
- seed 121;
- **MAX_STEPS 6144** with an eval every 512 steps (43 × 24 sequences);
- **no checkpoints**;
- the same data, read **in index order** (training and validation).

All code is on two branches, both named `yyq/gptoss20b-e5-mlperf-20261214`:

| Repository | Commit | Contents |
|---|---|---|
| AMD-AGI/Primus | this branch | MI455X config, run scripts, instrumentation; GB300 files in `examples/megatron/e5/gb300/`; data scripts in `examples/megatron/e5/data/` |
| AMD-AGI/Primus-Turbo | `7b2b858e59e1787d5cea0b99d352cce60786928b` | MXFP8 kernels incl. fused Scheme 3; `E5_README.md` |

Below, `E5=<Primus checkout>/examples/megatron/e5`.

## 0. Data (both platforms, identical bytes)
Layout under `$DATA`, the same on both platforms:
```
$DATA/data/c4-train.en_6_sub_text_document.{bin,idx}               # 3B-token subset of MLPerf C4 en_6
$DATA/data/c4-validation-91205-samples.en_text_document.{bin,idx}   # MLPerf validation set
$DATA/tokenizer/                                                    # Llama-3.1 tokenizer (MLPerf)
```
Get it with `$E5/data/fetch_c4.py`, or copy it from a node that has it. Then check it: every line must say OK.
```bash
cd $DATA && md5sum -c $E5/data/data_md5.txt
```

## 1. MI455X

### 1.1 Code
The work directory is mounted at `/w` in the container. Keep this layout: the reference environment records `/w/Primus`.
```bash
W=$WORK
git clone -b yyq/gptoss20b-e5-mlperf-20261214 https://github.com/AMD-AGI/Primus $W/Primus
cd $W/Primus && git submodule update --init third_party/Megatron-LM          # Megatron-LM 4b4acac9 (core_v0.19.2)
git -C third_party/Megatron-LM apply ../../examples/megatron/e5/megatron_lm_4b4acac9_token_dispatcher.patch   # inactive in E5; keeps the tree identical

git clone -b yyq/gptoss20b-e5-mlperf-20261214 https://github.com/AMD-AGI/Primus-Turbo $W/Primus-Turbo
cd $W/Primus-Turbo && git submodule update --init 3rdparty/composable_kernel 3rdparty/hipify_torch 3rdparty/hipkittens

cp $W/Primus/examples/megatron/e5/ref_env_e5.txt $W/
mkdir -p $W/data && ln -s $DATA $W/data/c4_e4_3b
```

### 1.2 Triton 3.9 and the Turbo kernels
Image: `amdprimus/amdprimus:tas-20261109`.

**Triton 3.9.** The image's Triton 3.8 cannot be used: with it the MXFP8 dense GEMM kernels are switched off and other kernels run
instead, which changes numerics and speed. Install upstream Triton at a fixed commit (unpatched), built inside the same image (~20–30 min):
```bash
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v $TRITON_MAIN:/t amdprimus/amdprimus:tas-20261109 \
  pip install --no-deps --target /t "git+https://github.com/triton-lang/triton.git@83c92283294543e12a2e1ea8980b0a34b66dedd2"
```
`$TRITON_MAIN` then holds `triton/` (version `3.9.0+git83c92283`); it is mounted read-only at `/ro/triton_main`.

**Primus-Turbo kernels.** Build in place for gfx1250. The runs import Turbo from the source tree through `PYTHONPATH`, so no `pip install`.
```bash
cd $W/Primus-Turbo
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v $PWD:/src -w /src amdprimus/amdprimus:tas-20261109 bash -c \
  'PATH=$(tr : "\n" <<< "$PATH" | grep -v openmpi | paste -sd:) GPU_ARCHS=gfx1250 MAX_JOBS=32 python3 setup.py build_ext --inplace'
nm -D primus_turbo/lib/libprimus_turbo_kernels.so | grep primus_turbo_nb_    # must list primus_turbo_nb_set_sign and primus_turbo_nb_pending
```
- The `openmpi` PATH filter keeps rocSHMEM out of the build.
- A rebuild is not expected to be byte-identical to our binaries. The pilot checks in section 3 are the acceptance test.

### 1.3 Container
```bash
docker run -d --name e5_mi455 --ipc=host --shm-size 64g --group-add video \
  --security-opt seccomp=unconfined --device /dev/kfd \
  --device /dev/dri/renderD<N0> --device /dev/dri/renderD<N1> --device /dev/dri/renderD<N2> --device /dev/dri/renderD<N3> \
  -v $WORK:/w -v $TRITON_MAIN:/ro/triton_main:ro \
  amdprimus/amdprimus:tas-20261109 sleep infinity
```
- Pass only the 4 GPUs you use. Do **not** use `--privileged`: it exposes every GPU on the node.
- Inside the container, `python3 -c "import torch; print(torch.cuda.device_count())"` must print 4.
- Use a dedicated container: `run_e5.sh` edits the container's own Triton 3.8 `compiler.py` (it turns off expert scheduling for gfx1250).

### 1.4 Launch
Run one arm at a time; each uses all 4 GPUs. `run_e5.sh` holds every setting, so do not add or change flags. It refuses to run if the
resolved `PRIMUS_*` environment differs from `/w/ref_env_e5.txt`.
```bash
export CONTAINER=e5_mi455
J=$W/Primus/examples/megatron/e5/job.sh
bash $J E5_STOP_AT=512 -- mi_mxfp8_s3 6144     # pilot: stops after the step-512 eval, same data order and LR schedule
bash $J -- mi_mxfp8_s3 6144                    # full run
bash $J -- mi_bf16 6144
bash $J -- mi_mxfp8 6144                       # plain MXFP8 (no sign scheme)
```
- **Outputs:** `$W/runs/<arm>_s121/` (`steps.jsonl`, `val.jsonl`, `valids.jsonl`, `trainids.jsonl`, `wstats.jsonl`, `grads.jsonl`,
  `probe.jsonl`, `fp8health.jsonl`) and the log `$W/logs/<arm>_s121.log`.
- **Without the measurement code:** add `E5_INSTR=0`; training is bit-identical. Never use `E5_NONUMBUG=1` on an MXFP8 arm: it also
  changes the Scheme 3 sign keys.
- **Settings that must not change** (in the config and `run_e5.sh`): `dataloader_type: single` (Primus's default `cyclic` is a random
  sampler); `--seed 121 --train_iters 6144 --eval_interval 512 --eval_iters 43`; no `--save`, no `--load`.

## 2. GB300

### 2.1 Code and image
```bash
git clone https://github.com/mlcommons/training_results_v6.0 && cd training_results_v6.0 && git checkout eabf23a07b2a0c60a289ff871dc3a46fff0d0421
cp -a HPE/benchmarks/gpt_oss_20b/implementations/nemo_arm_ngc26.04 $WORK/build_ctx
cd $WORK/build_ctx && patch -p1 < $E5/gb300/hpe_e5.patch     # plumbing only: apt https + embedding_lib from NVIDIA's impl
docker build -t hpe-gptoss:ngc2604 $WORK/build_ctx
cp -a $E5/gb300/{src,run_arm.sh,env} $WORK/
```
- `src/bind_node.sh` replaces HPE's `bindpcie`, which fails without Slurm topology. It binds each rank to its GPU's NUMA node and sets
  SLURM_LOCALID/PROCID. Check the GPU-to-NUMA map in it against `nvidia-smi topo -m` on your node.
- `src/pretrain_instr.py` + `src/instr_extra.py`: the measurement wrapper (read-only) and the sequential-validation override (2.3).

### 2.2 Launch
`launch.sh`, called by `run_arm.sh`, sources `config_GB300_2x4x3xtp1pp1cp1ep1_mxfp8.sh` and applies exactly
`DGXNNODES=1 DGXNGPU=4 GLOBAL_BATCH_SIZE=24 MINIBS=6 MICRO_BATCH_SIZE=3 LOG_EVERY_N_STEPS=1 SEED=121`.
```bash
export WORK=... DATA=... GPU_UUIDS=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -4 | paste -sd,)
bash $WORK/run_arm.sh gb_mxfp8 pilot      # 512-step pilot
bash $WORK/run_arm.sh gb_mxfp8            # full run, 6144 steps
bash $WORK/run_arm.sh gb_bf16
```
- Run one at a time. Each starts a detached container `e5_<run>`; output goes to `$WORK/runs/<run>/results/console.log`.
- Compare `runs/<run>/env.list` with `env/<arm>.env.list` (our resolved environment).
- The console log must contain `[e5] validation sampler: cyclic -> single`.

### 2.3 Deviations from the HPE config as-is
Needed on 1 node × 4 GPUs or for a like-for-like comparison; none changes the training math:
- `CUDA_GRAPH_IMPLEMENTATION=none` with capacity factor 1.1: HPE's factor 2 with CUDA graphs runs out of memory at this size. With EP1
  the routing stays dropless.
- BF16 arm: `FP8=False` and capacity factor `null`, with FP8 router padding off (Megatron rejects it without FP8).
- `TARGET_LOG_PPL=0`: no early stop.
- **Validation read in order.** Megatron-Bridge hard-codes a shuffled (`cyclic`) sampler for the validation set
  (`megatron/bridge/data/loaders.py`, the two `val_dataloader_type = "cyclic"` lines). `instr_extra.install_val_sequential()` rebuilds
  it with the in-order sampler, so eval k reads validation samples [(k−1)·1032, k·1032), the same as MI455X. Training data is untouched.
  `INSTR_VAL_SEQUENTIAL=0` restores HPE's behavior.
- The GB300 backward pass is **not** bit-deterministic; the forward pass is. Two identical runs agree on steps 1–2 and then diverge slightly.

## 3. Is it running correctly?

| Check | Expected (both platforms) |
|---|---|
| Training data, step 1 (`trainids.jsonl`) | set_md5 `55e50b8e0c7c6bd807a4a2e685b8f50b`, first sample `33bf8a06ba0c993ed408df66613cf7f2` |
| Validation data, eval 1 at step 512 (`valids.jsonl`) | set_md5 `c98215639a16240c6ac5d5537640e2b3`, first sample `3e8eebc1614969b8386edce743a9de47` |
| Step 1 | lr = 0; loss ≈ 12.35–12.39 |
| No skipped steps, no NaN | `fp8health.jsonl` all zero |

Our step-512 values (one seed). MI455X: 512-step pilots. gb_mxfp8: the full run with in-order validation. gb_bf16: pilot with
HPE's shuffled validation set (not comparable; in-order value to follow).

| Arm | s/step | loss @512 | val @512 |
|---|---|---|---|
| mi_mxfp8_s3 | 1.556 | 5.0972 | 5.0665 |
| mi_bf16 | 1.891 | 5.0845 | 5.0552 |
| mi_mxfp8 | 1.569 | — | 5.0602 |
| gb_mxfp8 | 0.975 | — | 5.0264 |
| gb_bf16 | 1.688 | — | 5.0699 (shuffled val) |

On MI455X with the same build, a pilot's steps 1–512 are bit-identical to the full run. With a rebuilt Triton/Turbo, expect step-1 loss
equal to 4 decimals and val @512 within a few 1e-3 of ours.

**Full-run time** (6144 steps + 12 evals): gb_mxfp8 ≈ 1.7 h, gb_bf16 ≈ 2.9 h, mi_mxfp8_s3 ≈ 2.8 h, mi_bf16 ≈ 3.3 h, mi_mxfp8 ≈ 2.8 h.
