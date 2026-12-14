# GPT-OSS-20B E5 (HPE MLPerf setup) on MI455X: Primus

Branch `yyq/gptoss20b-e5-mlperf-20261214` holds the exact Primus sources used by the MI455X E5 training runs.
- **Model and setup:** GPT-OSS-20B, HPE MLPerf Training v6.0 setup.
- **Hardware:** 4x MI455X, TP1 PP1 EP1 DP4, MBS 3, GBS 24, sequence 8192.
- **Arms:** `mi_bf16`, `mi_mxfp8` and `mi_mxfp8_s3`.

The kernels are on the Primus-Turbo branch of the same name. Its `E5_README.md` also gives the Triton 3.9 and kernel build steps.
The full launch guide is the separate E5 `LAUNCH.md`, shipped with the launch bundle. This file does not repeat it.

| Commit | Content |
|---|---|
| `12a536485` (base, AMD-AGI/Primus) | GPT-OSS MI455X recipe support |
| base changes | `numbug_patches.py` training instrumentation (on only with `NUMBUG_OUT`), MXFP8 grouped experts (`NUMBUG_MX_EXPERTS`), opt-in `PRIMUS_BFS_*` fusions (off), hipBLASLt tuning file |
| fused Scheme 3 | expert-weight stash hand-off and DP-rank sign keys |
| E5 | `examples/megatron/configs/MI455X/gpt_oss_20B-E5-hpe.yaml`, per-expert biases in the Turbo grouped Linear, E5 logs, `examples/megatron/e5/` |

## Megatron-LM (submodule `third_party/Megatron-LM`)
The submodule is at `4b4acac9a1d28ea6829c8d4f566d75698a21249d` (core_v0.19.2), as pinned by the base. The tested tree had one
extra local change, in `megatron/core/transformer/moe/token_dispatcher.py`. That change only reads precomputed counts when
`PRIMUS_BFS_STATIC_ROUTE=1`, so it is inactive in E5. Apply it anyway, so the tree is byte-identical:
```bash
git submodule update --init third_party/Megatron-LM
git -C third_party/Megatron-LM apply ../../examples/megatron/e5/megatron_lm_4b4acac9_token_dispatcher.patch
```

## Image, Triton, kernels
- **Image:** `amdprimus/amdprimus:tas-20261109`.
- **Triton 3.9:** upstream `triton-lang/triton` at `83c92283294543e12a2e1ea8980b0a34b66dedd2`, unpatched, mounted at `/ro/triton_main`.
- **Primus-Turbo kernels:** `GPU_ARCHS=gfx1250 python3 setup.py build_ext --inplace`, run in the image.

The exact commands for Triton and the kernels are in the Primus-Turbo `E5_README.md`.

## Run scripts: `examples/megatron/e5/`
- **`run_e5.sh <arm> [train_iters=6144]`:** runs inside the container and holds every setting. It is the tested script; only paths became variables:
  - `E5_WORK`, default `/w`;
  - `E5_PRIMUS_DIR`, `E5_TURBO_DIR`, `E5_DATA` and `E5_REF_ENV`, defaults under `E5_WORK`;
  - `E5_TRITON_MAIN`, default `/ro/triton_main`.

  The script refuses to run if the resolved `PRIMUS_*` environment differs from `ref_env_e5.txt`. Copy that file to
  `$E5_WORK/ref_env_e5.txt`. The reference records `PRIMUS_IMPORT_ROOT=/w/Primus`, so keep the tested layout: work dir at `/w`
  and Primus at `/w/Primus`. Otherwise regenerate the reference with `run_e5.sh envref 20`.
  The script also turns off Triton 3.8 expert scheduling for gfx1250 by editing the container's own Triton `compiler.py`. Use a
  dedicated container.
- **`job.sh <VAR=val ...> -- <arm> 6144`:** host side; `docker exec` into `$CONTAINER`, default `e5_mi455`. `E5_LOCK_CMD` can
  prefix a GPU-reservation wrapper.
- **Pilot:** `job.sh E5_STOP_AT=512 -- <arm> 6144` stops after the step-512 eval. Data order and LR schedule are the same as in the full run.

**Required settings** (already in the config and the script; do not change them):
- `dataloader_type: single`: in-order sampler, as MLPerf/HPE use. Primus's default `cyclic` is a random sampler.
- `--seed 121`.
- `MAX_STEPS` 6144 (`--train_iters 6144`), `--eval_interval 512 --eval_iters 43`.
- No checkpoints: no `--save`, no `--load`.

**Arms** (environment set by `run_e5.sh`):

| Arm | Environment | Megatron args |
|---|---|---|
| `mi_bf16` | none | none |
| `mi_mxfp8` | `PRIMUS_TURBO_FP8_PAD=1 PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0 NUMBUG_MX_EXPERTS=1 NUMBUG_COUNT=1 NUMBUG_GA=2` | `--fp8 e4m3 --fp8_recipe mxfp8 --use_turbo_gemm True` |
| `mi_mxfp8_s3` | the `mi_mxfp8` environment plus `NUMBUG_SCHEME=s3 NUMBUG_S3_FUSED=1` | as `mi_mxfp8` |

The common environment of all arms is the `PERF`, `PIN` and `DUMP` lines of `run_e5.sh`. `E5_INSTR=0` turns the measurement
output off; training stays bit-identical. Never set `E5_NONUMBUG=1` on an MXFP8 arm: it also changes the Scheme 3 sign keys.
