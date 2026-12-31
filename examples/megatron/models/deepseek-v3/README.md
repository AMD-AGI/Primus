# DeepSeek-V3 proxy on MI455X

DeepSeek-V3 MoE proxy pretraining on one node of 4x MI455X (gfx1250): full DeepSeek-V3 layer shapes
(MLA, hidden 7168), 4 MoE layers of 128 experts, EP4, seq 4096, BF16, mock data, no activation
recompute. Attention and the expert grouped GEMMs run on Primus-Turbo's FlyDSL kernels. The config is
`examples/megatron/configs/MI455X/deepseek_v3-BF16-pretrain.yaml` and the launcher is
`run_deepseek_v3_proxy_mi455x.sh`: with `PRIMUS_LAUNCHER=container` (default) it starts a new container
of `DOCKER_IMAGE` from the host and re-runs itself inside it; with `PRIMUS_LAUNCHER=direct` it runs inside
the current container.

The default image, `amdprimus/amdprimus:tas-20261109`
(`sha256:5e287acb708c936ae3a29771c92ceeb2f17c03d686e9a6cb254a0d974a5346cb`), has ROCm 10.2.0a20261011,
PyTorch 2.14.0, FlyDSL 0.3.4.1, aiter 0.1.24.post1, hipBLASLt built from ROCm/rocm-libraries `develop`
e1e7fdcab, and Primus-Turbo as of AMD-AGI/Primus-Turbo#632 (FlyDSL MLA attention, the tuned gfx1250 BF16
grouped GEMM, and MegaMoE, whose expert wgrads accumulate into `main_grad`), built for gfx942, gfx950 and
gfx1250. `amdprimus/amdprimus:tas-20261019`, which other examples and the Reference tables below name,
differs from it only in its Primus-Turbo, that of AMD-AGI/Primus-Turbo#567 (FlyDSL MLA attention and the
tuned gfx1250 BF16 grouped GEMM, no MegaMoE): both images have the same hipBLASLt.

## Run

```bash
# On the host
bash examples/megatron/models/deepseek-v3/run_deepseek_v3_proxy_mi455x.sh

# Inside a container
docker run -d --name dsv3 --privileged --network host --ipc host --device /dev/kfd --device /dev/dri \
    --group-add video -v "$PWD:$PWD" -w "$PWD" amdprimus/amdprimus:tas-20261109 sleep infinity
docker exec -it dsv3 bash
PRIMUS_LAUNCHER=direct bash examples/megatron/models/deepseek-v3/run_deepseek_v3_proxy_mi455x.sh
```

**Settings** are environment variables:

- Parallelism and size: `GPUS_PER_NODE`, `HIP_VISIBLE_DEVICES`, `PRIMUS_TP`, `PRIMUS_PP`, `PRIMUS_EP`,
  `PRIMUS_TOTAL_LAYERS`, `PRIMUS_NUM_EXPERTS`, `PRIMUS_MOE_TOPK`.
- Training: `TRAIN_ITERS`, `MBS`, `GBS`, `PRIMUS_RECOMPUTE_LAYER_IDS` (layers to recompute, e.g. `0,3`;
  empty, the default, disables recompute).
- Feature switches: `USE_TURBO_ATTENTION`, `USE_TURBO_GROUPED_GEMM`, `USE_TURBO_DEEPEP`, `MOCK_DATA`, and
  `USE_TURBO_MEGA_MOE` (see MegaMoE below).
- Primus-Turbo backends: `PRIMUS_TURBO_ATTN_BACKEND` (`flydsl` or `triton`) and
  `TURBO_GROUPED_GEMM_BACKEND` (`bf16:flydsl`, or `default` for Primus-Turbo's own choice: Triton, or
  auto-tuning if `PRIMUS_TURBO_AUTO_TUNE=1` is exported). Primus sets `PRIMUS_TURBO_GROUPED_GEMM_BACKEND`
  from `TURBO_GROUPED_GEMM_BACKEND` unless that is `default`, so the script refuses an exported
  `PRIMUS_TURBO_GROUPED_GEMM_BACKEND`.
- `PROFILE=True` profiles iterations 6–7 (trace under `output/<team>/<user>/<exp>/tensorboard/`).
- `PATCH_TRITON_EXPERT_SCHEDULING` (default `1`): see Triton expert scheduling below.
- `HIPBLASLT_TUNING_OVERRIDE_FILE` (default: the file in `hipblaslt_tuning/`; empty: hipBLASLt's own
  kernel choice): see hipBLASLt tuning below.
- `ENABLE_NUMA_BINDING` (default `1`): bind each rank's CPU threads and host memory to the NUMA node of its
  GPU (`primus-cli direct --numa`); `0` leaves them unbound.
- `GPU_MAX_HW_QUEUES` (default `4`, Primus's default is 2): the hardware queues of each process.
- Config and output: `EXP` (the experiment yaml), and `PRIMUS_WORKSPACE` (default `output`), `PRIMUS_TEAM`,
  `PRIMUS_USER`, `PRIMUS_EXP_NAME`, which make up the output directory `<workspace>/<team>/<user>/<exp>`.

The defaults are in the script. Arguments to the script are appended to the Primus command line. The
1-GPU variant has the per-GPU shape of the 4-GPU run (4 layers, 32 experts, 8 micro-batches of 2):

```bash
GPUS_PER_NODE=1 PRIMUS_EP=1 PRIMUS_NUM_EXPERTS=32 GBS=16 \
    bash examples/megatron/models/deepseek-v3/run_deepseek_v3_proxy_mi455x.sh
```

**MegaMoE.** `USE_TURBO_MEGA_MOE=True` runs each MoE layer as Primus-Turbo's fused MegaMoE layer instead
of the token dispatcher and the grouped GEMM, at EP 2 to 8 (so not in the 1-GPU variant). It needs a
Primus-Turbo with the gfx1250 MegaMoE kernels (they come with AMD-AGI/Primus-Turbo#582), which the default
image has. The default, `auto`, turns MegaMoE on when the Primus-Turbo in use has them, and `False` keeps it
off. With MegaMoE, the yaml's `gradient_accumulation_fusion: true` covers the expert weights too: their
wgrads accumulate straight into `main_grad`.

**MXFP8.** `EXP=examples/megatron/configs/MI455X/deepseek_v3-MXFP8-pretrain.yaml` runs the proxy in MXFP8
(`fp8: e4m3`, `fp8_recipe: mxfp8`: E4M3 data, one E8M0 scale per 32 values along each GEMM's reduction
dimension), quantized by Primus-Turbo; TransformerEngine's autocast stays off on gfx1250 and the LM head
stays BF16. It needs a Primus-Turbo with the gfx1250 MXFP8 GEMMs (Primus-Turbo #668 or later), through
`TURBO_DIR` until the default image has one. It quantizes the MLA and shared-expert linears and the routed experts:

- MegaMoE (EP 2 to 8, so the 4-GPU defaults): the yaml's `turbo_mega_moe_precision: mxfp8`;
  `--turbo_mega_moe_precision bf16` keeps the routed experts BF16.
- Grouped GEMMs: `USE_TURBO_MEGA_MOE=False`; `--turbo_fused_grouped_gemm True` runs them as the fused MXFP8
  grouped MLP.
- One GPU: the 1-GPU variant with the fused grouped MLP, and the MoE permute fused into the experts'
  quantizer:

  ```bash
  EXP=examples/megatron/configs/MI455X/deepseek_v3-MXFP8-pretrain.yaml \
  GPUS_PER_NODE=1 PRIMUS_EP=1 PRIMUS_NUM_EXPERTS=32 GBS=16 USE_TURBO_MEGA_MOE=False \
      bash examples/megatron/models/deepseek-v3/run_deepseek_v3_proxy_mi455x.sh \
      --turbo_fused_grouped_gemm True --moe_permute_quant_fusion True \
      --moe_backward_permute_quant_fusion True
  ```

**Another Primus-Turbo checkout.** Build it in place for the image once (gfx1250 only, OpenMPI off the
paths so rocSHMEM is not linked), then pass it as `TURBO_DIR`; the launcher puts it first on `PYTHONPATH`:

```bash
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v /path/to/Primus-Turbo:/path/to/Primus-Turbo \
    -w /path/to/Primus-Turbo amdprimus/amdprimus:tas-20261109 bash -c \
    'PATH=$(tr : "\n" <<< "$PATH" | grep -v openmpi | paste -sd:) GPU_ARCHS=gfx1250 python3 setup.py build_ext --inplace'
TURBO_DIR=/path/to/Primus-Turbo bash examples/megatron/models/deepseek-v3/run_deepseek_v3_proxy_mi455x.sh
```

If that checkout pins a FlyDSL version other than the image's, install it with
`pip install --no-deps --target build/pydeps flydsl==<version>` in the checkout; `build/pydeps` is on the
`PYTHONPATH` as well.

**Output.** The console log is written to `output/<team>/<user>/<exp>/train.log`. From the host,
training runs as root in the new container, so the files it creates are owned by root. Inside a
container it runs as the container's user, which has to be root for the Triton patch.

**Triton expert scheduling.** Triton 3.8 turns on AMDGPU expert scheduling for gfx1250, which makes
Triton kernels fault or return NaN at random. The launcher sets `TRITON_HIP_USE_EXPERT_SCHEDULING=0`,
which Triton applies whenever it compiles a kernel. Inductor, however, also loads kernels from its own
cache without compiling them, so a container that ran without the variable can keep expert-mode kernels.
With `PATCH_TRITON_EXPERT_SCHEDULING=1` (the default) the launcher therefore also makes
`is_expert_scheduling_enabled()` in the container's Triton return `False`, like the GPT-OSS example; that
also invalidates Inductor's cache. The patch needs root and stays in a long-lived container; set
`PATCH_TRITON_EXPERT_SCHEDULING=0` to skip it.

**hipBLASLt tuning.** The launcher sets `HIPBLASLT_TUNING_OVERRIDE_FILE` to
`hipblaslt_tuning/deepseek_v3_proxy-gfx1250-hipblaslt_e1e7fdcab9-rocm_10.2.0a20261011.txt` (empty:
hipBLASLt's own choice), which gives 17 of the 27 hipBLASLt GEMM shapes of the 4-GPU run a faster kernel of
hipBLASLt's library. hipBLASLt uses a row only while its solution index still names the kernel it was tuned
with (the file name gives the hipBLASLt commit and ROCm version), so other builds and shapes fall back to its
default. A file of your own may be given relative to the current directory; the launcher checks that it can
be read and mounts it into the container. With Primus's own tuning flow (`PRIMUS_HIPBLASLT_TUNING=1`, see
`examples/README.md`) the launcher sets no default, so its stage 3 uses the stage-2 result unless the
variable is set. To remake the file with `hipblaslt-bench` (not in the image; build it from the same
rocm-libraries commit): log the example's GEMMs with `HIPBLASLT_LOG_MASK=32`, search each with
`HIPBLASLT_TUNING_FILE=<file> HIPBLASLT_TUNING_USER_MAX_WORKSPACE=33554432` and `--algo_method heuristic
--requested_solution -1 --rotating 512 --flush`, and keep the rows that are at least 3% faster when replayed
through `HIPBLASLT_TUNING_OVERRIDE_FILE`.

The directory also has the file of hipBLASLt 702906f4c (ROCm 10.4.0a20261215),
`hipblaslt_tuning/deepseek_v3_proxy-gfx1250-hipblaslt_702906f4c-rocm_10.4.0a20261215.txt`: 11 rows, the shapes
of a one-GPU run and of the file above for which a kernel other than that build's own choice is at least 3%
faster when the GEMM is benchmarked alone. On an image with that build Primus uses it in place of the
launcher's default (`hipblaslt_tuning_match_build`, `docs/03-configuration-reference/megatron-parameters.md`),
and the log line `[Patch:megatron.env.hipblaslt_tuning_match_build]` names it. One GPU, 4 layers, 32 experts,
MBS 2, against hipBLASLt's own choice: 92,294 -> 95,236 tokens/s/GPU (+3.2%) in BF16, 120,690 -> 121,773
(+0.9%) in MXFP8.

## Reference

What each step of the default configuration gains. ms/iter is Primus's average over iterations 3–10, the
mean of 2 runs (baseline: 3 runs of an earlier set), and the speedup is against the baseline. Peak memory is
the largest `hip mem usage` in the log, which Primus prints for the last rank in GiB (labelled GB) as the
device's total minus free memory. The tables were measured with an earlier image,
`amdprimus/amdprimus:tas-20261019`, and its Primus-Turbo, started from the host; the result of the default
image is under Default image below. Each row adds one step:

- Baseline: TE's unfused attention and Primus-Turbo's Triton grouped GEMM
  (`USE_TURBO_ATTENTION=False TURBO_GROUPED_GEMM_BACKEND=default`), hipBLASLt's own GEMM kernels
  (`HIPBLASLT_TUNING_OVERRIDE_FILE=`).
- FlyDSL: Primus-Turbo's FlyDSL attention and grouped GEMM.
- hipBLASLt tuning: the tuning file above.
- Other defaults: the yaml's `gradient_accumulation_fusion`, Triton router GEMMs, routing on TE's fused
  kernels with the expert bias and no dataloader attention mask, and the launcher's NUMA binding and 4
  hardware queues, with `USE_TURBO_MEGA_MOE=False` on 4 GPUs.
- MegaMoE: `USE_TURBO_MEGA_MOE=True` (4 GPUs).

The rows after hipBLASLt tuning ran inside a container of the image (`PRIMUS_LAUNCHER=direct`) with a newer
Primus-Turbo checkout (`TURBO_DIR`) that has the MegaMoE wgrad changes: part of their gain over the
hipBLASLt tuning row comes from that Primus-Turbo, not from the settings. With that Primus-Turbo the last
row of each table is the launcher's defaults.

**1 GPU** (the 1-GPU variant above: 4 layers, 32 experts, GBS 16)

| Variant | ms/iter | Speedup | Tokens/s/GPU | TFLOP/s/GPU | Peak memory/GPU | lm loss at iteration 10 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 1967 | 1.00x | 33,300 | 719 | 174.15 GiB | 5.49455 |
| + FlyDSL | 1010 | 1.95x | 64,900 | 1400 | 130.52 GiB | 5.49483 |
| + hipBLASLt tuning | 960 | 2.05x | 68,200 | 1473 | 130.53 GiB | 5.49473 |
| + other defaults (default) | 931 | 2.11x | 70,400 | 1519 | 129.18 GiB | 5.49463 |

**4 GPUs** (the launcher's defaults: EP4, 128 experts, GBS 64)

| Variant | ms/iter | Speedup | Tokens/s/GPU | TFLOP/s/GPU | Peak memory/GPU | lm loss at iteration 10 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 2139 | 1.00x | 30,600 | 661 | 215.21 GiB | 5.56290–5.56295 |
| + FlyDSL | 1200 | 1.78x | 54,600 | 1179 | 170.71 GiB | 5.56274 |
| + hipBLASLt tuning | 1132 | 1.89x | 57,900 | 1249 | 170.71 GiB | 5.56307 |
| + other defaults | 1061 | 2.02x | 61,800 | 1333 | 166.13 GiB | 5.56282–5.56296 |
| + MegaMoE (default) | 929 | 2.30x | 70,600 | 1523 | 152.06 GiB | 5.56298–5.56317 |

**Grad norms per iteration** of the other defaults. Their two runs gave the same values on 1 GPU; on 4 GPUs
they differed by up to 0.002 from iteration 5 on, and the table shows the first run.

| GPUs | Grad norms, iterations 1–10 |
| --- | --- |
| 1 | 5.292, 5.326, 5.587, 7.069, 12.977, 14.047, 13.663, 14.999, 13.477, 14.189 |
| 4 | 3.810, 3.777, 3.815, 5.138, 8.843, 10.093, 7.850, 7.170, 6.819, 6.650 |

**Default image.** The launcher's defaults on 4 GPUs with the default image and its Primus-Turbo (no
`TURBO_DIR`), inside a container (`PRIMUS_LAUNCHER=direct`), on another MI455X node than the tables above,
one run at a time, 2 runs:

| Variant | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Peak memory/GPU | lm loss at iteration 10 |
| --- | --- | --- | --- | --- | --- |
| Launcher defaults (MegaMoE) | 899.6 (900.8, 898.4) | 72,800 | 1572 | 151.96–152.82 GiB | 5.56301–5.56302 |

`USE_TURBO_MEGA_MOE=False USE_TURBO_DEEPEP=True` with `--turbo_deepep_num_cu 64` (Primus-Turbo's FlyDSL
DeepEP instead of MegaMoE) ran 894.3 ms/iter there, at 153.13 GiB and lm loss 5.56281.

## Known issues

- **Attention backends.** MLA (q/k 192, v 128) runs on Primus-Turbo FlyDSL (the default,
  `PRIMUS_TURBO_ATTN_BACKEND=flydsl`), Primus-Turbo Triton (`PRIMUS_TURBO_ATTN_BACKEND=triton`) or TE
  `UnfusedDotProductAttention` (`USE_TURBO_ATTENTION=False`). The FlyDSL kernels take BF16 causal MHA
  with sequence lengths that are multiples of 64, fixed-length batches (no varlen) and a q tensor of at
  most 1 GiB (`MBS` <= 5 at seq 4096 with 128 heads per GPU); with the backend set to `flydsl`, any other
  call raises `ValueError`. A Primus-Turbo without the gfx1250 FlyDSL MLA kernels (they come with
  AMD-AGI/Primus-Turbo#567) raises that `ValueError` at the first attention call; with such an image or
  `TURBO_DIR` checkout, set `PRIMUS_TURBO_ATTN_BACKEND=triton` or `USE_TURBO_ATTENTION=False`. Context
  parallelism (CP > 1) goes through Primus-Turbo's `flash_attn_usp_func`, which ignores
  `PRIMUS_TURBO_ATTN_BACKEND` and always uses aiter/CK, which has no gfx1250 kernels for these head dims, so
  CP > 1 does not run with Primus-Turbo attention on gfx1250.
- **FlyDSL grouped GEMM.** It takes at most 64 local experts; with the backend set to `bf16:flydsl`,
  other calls raise `ValueError`. It cannot accumulate its weight gradients into `main_grad`, so with
  `gradient_accumulation_fusion: true` (the yaml's setting) Primus leaves those to DDP's separate add,
  while the other layers accumulate in place. Primus-Turbo documents a rare,
  nondeterministic wrong result from these kernels, with no error or NaN: about 1 call in 130,000 in
  steady state on the largest shape, and much more often over a process's first few hundred calls.
  `TURBO_GROUPED_GEMM_BACKEND=default` uses the Triton grouped GEMM.
- **Expandable segments.** Primus warns that `use_turbo_grouped_gemm=True` runs without
  `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`. Here that setting (in the yaml's `env:`) lowered the
  peak device memory in use (`mem_info_vram_used`, sampled every second) by only 1–3 GiB per GPU, made the
  4-GPU FlyDSL run 0.6% slower and the 4-GPU baseline 4% slower (both without the tuning file), and left the
  loss and grad norms unchanged, so the example does not set it.
