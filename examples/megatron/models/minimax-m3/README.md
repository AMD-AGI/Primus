# MiniMax-M3 proxy on MI455X

MiniMax-M3 BF16 pretraining on MI455X (gfx1250), as a shallow proxy of the real 60-layer model: the
first three layers stay dense, and every later layer is one MSA (MiniMax Sparse Attention) layer plus
one MoE layer (128 experts, top-4, hidden 6144, 64 query / 4 KV heads of dim 128). The launcher's
default is 4 layers on one GPU; the baseline is 8 layers on four GPUs (see Baseline). Sequence length
4096, MBS 1, mock data, full recompute of the first layer. The config is
`examples/megatron/configs/MI455X/minimax_m3-BF16-pretrain.yaml` and the launcher is
`run_minimax_m3_mi455x.sh`: with `PRIMUS_LAUNCHER=container` (default) it starts a new container of
`DOCKER_IMAGE` from the host and re-runs itself inside it; with `PRIMUS_LAUNCHER=direct` it runs inside
the current container.

MSA is not Primus-Turbo attention. `msa_backend=flydsl` (the default) runs the kernels under
`primus/backends/megatron/core/transformer/minimax_m3/flydsl/`. On gfx950 those are the MFMA kernels.
On gfx1250 they are the wave32 WMMA kernels (`*_w32.py`); a tree without that port fails at compile
with `Cannot select: permlane32.swap`. `PRIMUS_MSA_BACKEND=eager` is the plain-PyTorch reference and
does not need those kernels. The experts use Primus-Turbo's grouped GEMM and RMSNorm uses
Primus-Turbo. DeepEP stays off by default (see Known issues). From two expert-parallel ranks on, the
launcher runs the MoE layers on Primus-Turbo's MegaMoE with gradient accumulation fusion (see MegaMoE
and gradient accumulation fusion). On one GPU it turns the fusion on by itself where Primus-Turbo's FlyDSL
grouped GEMM accumulates, from Primus-Turbo 0.7.1 (see Gradient accumulation fusion on one GPU).

The default image is `amdprimus/amdprimus:tas-20261109`,
`amdprimus/amdprimus@sha256:5e287acb708c936ae3a29771c92ceeb2f17c03d686e9a6cb254a0d974a5346cb`. It is
`amdprimus/amdprimus:tas-20261019` (see the DeepSeek-V3 example's README),
`amdprimus/amdprimus@sha256:d653324d124e218f43c92eaac3cfc5d05059bd45fb4abf5bdfb78b987af4af87`: torch
2.14.0 on ROCm 10.2.0a20261011, Triton 3.8.0, Transformer Engine 2.19.0.dev0 (bfe94fbe5), FlyDSL
0.3.4.1 and AITER 0.1.24.post1, with its Primus-Turbo 0.6.1.dev2 replaced by Primus-Turbo
`dev/mi455x_v4` 126a485b (0.6.1.dev31, Primus-Turbo PR #632), built as the base image builds it (gfx942,
gfx950 and gfx1250 in one build, OpenMPI off the paths so rocSHMEM is not linked). That Primus-Turbo has
the gfx1250 FlyDSL attention this example uses (see FlyDSL attention in the dense layers), the grouped
GEMM fix and tuning of tas-20261109 image below, and FlyDSL DeepEP. The default before it was
`amdprimus/amdprimus:tas-20261019-turbo-4c74631`,
`amdprimus/amdprimus@sha256:b471601ddc4736e5bfc1d2d69e9fc5b7f39d9a5496e50b6f0f4138453b2a82fc`, the same
base with Primus-Turbo `main` 4c74631 (0.6.1.dev16) built the same way.

Every run on this page before Primus-Turbo 4c74631 image used tas-20261019 and its own Primus-Turbo,
except the FlyDSL attention runs, which used a Primus-Turbo checkout through `TURBO_DIR`; the runs from
that section up to tas-20261109 image used the 4c74631 image. Every run
outside hipBLASLt tuning before that section used hipBLASLt's own kernels, which
`HIPBLASLT_TUNING_OVERRIDE_FILE=` restores, and every run before Expert grouped GEMM on FlyDSL used
Primus-Turbo's Triton grouped GEMM, which `TURBO_GROUPED_GEMM_BACKEND=default` restores. Every
multi-GPU run before MegaMoE and gradient accumulation fusion used Megatron's all-to-all dispatch
without the fusion, which `USE_TURBO_MEGA_MOE=False GRADIENT_ACCUMULATION_FUSION=False` restores.
Every M3.1-Flash run with BF16 gradients and Adam moments (Optimizer under Run) before HIP Adam on
M3.1-Flash used TE's Adam with Megatron's clip, which `PRIMUS_FUSED_ADAM_CLIP: "0"` in the
experiment's `env:` block restores; the earlier ones, with FP32 gradients, ran the launcher's default
of the time, the HIP Adam.

## Run

```bash
# On the host, 1 GPU (the default: 4 layers, EP1, GBS 1). Pick a free device on a shared node.
HIP_VISIBLE_DEVICES=1 bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh

# The baseline: 4 GPUs, 8 layers, EP4, GBS 32
GPUS_PER_NODE=4 PRIMUS_TOTAL_LAYERS=8 GBS=32 bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh

# The same with two samples per micro-batch, the fastest 4-GPU setting measured
GPUS_PER_NODE=4 PRIMUS_TOTAL_LAYERS=8 GBS=32 MBS=2 bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh

# Inside a container
PRIMUS_LAUNCHER=direct bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh

# MiniMax-M3.1-Flash (MSA in every layer, see MiniMax-M3.1-Flash), the baseline shape at MBS 2
EXP=examples/megatron/configs/MI455X/minimax_m3_1_flash-BF16-pretrain.yaml GPUS_PER_NODE=4 PRIMUS_TOTAL_LAYERS=8 GBS=32 MBS=2 \
    bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh

# MiniMax-M3.1-Flash with MXFP8 linears and experts on 1 GPU (see MXFP8 on M3.1-Flash)
EXP=examples/megatron/configs/MI455X/minimax_m3_1_flash-MXFP8-pretrain.yaml GBS=8 MBS=2 \
    DOCKER_IMAGE=amdprimus/amdprimus:tas-20261208 PRIMUS_SKIP_PIP=1 \
    bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh
```

Two runs at once on one node need different `MASTER_PORT`s.

**FlyDSL attention for the dense layers.** The launcher runs the three dense layers on Primus-Turbo's
FlyDSL attention when the Primus-Turbo in use has its gfx1250 kernels for head dim 128
(Primus-Turbo PR #580). The default image's Primus-Turbo
has them. That of `DOCKER_IMAGE=amdprimus/amdprimus:tas-20261019` predates them; to use them with that
image, build a Primus-Turbo checkout in place for it once (gfx1250 only, OpenMPI off the paths so
rocSHMEM is not linked) and pass it as `TURBO_DIR`; the launcher puts it first on `PYTHONPATH`:

```bash
git clone https://github.com/AMD-AGI/Primus-Turbo.git /path/to/Primus-Turbo
git -C /path/to/Primus-Turbo checkout ff4898e4  # dev/mi455x_v3, the commit measured below
git -C /path/to/Primus-Turbo submodule update --init --recursive
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v /path/to/Primus-Turbo:/path/to/Primus-Turbo \
    -w /path/to/Primus-Turbo amdprimus/amdprimus:tas-20261019 bash -c \
    'PATH=$(tr : "\n" <<< "$PATH" | grep -v openmpi | paste -sd:) GPU_ARCHS=gfx1250 python3 setup.py build_ext --inplace'
HIP_VISIBLE_DEVICES=1 DOCKER_IMAGE=amdprimus/amdprimus:tas-20261019 TURBO_DIR=/path/to/Primus-Turbo \
    bash examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh
```

ff4898e4 pins FlyDSL 0.3.4.1, the image's version. The gfx1250 MSA kernels use FlyDSL's Tensor Data
Mover ops (`flydsl.expr.rocdl.tdm_ops`), `SharedAllocator` and `ds_load_tr16_b128`, which 0.3.4.1
has; with a FlyDSL that lacks them, building an MSA layer stops with an `ImportError` that says so.

**Settings** are environment variables:

- Parallelism: `GPUS_PER_NODE` (default 1), `HIP_VISIBLE_DEVICES`, `PRIMUS_TP` (must be 1), `PRIMUS_PP`
  (default 1), `PRIMUS_EP` (default `GPUS_PER_NODE`). Expert parallel must divide both 128 and the
  data-parallel size. `GBS` defaults to `MBS` times that data-parallel size.
- Model depth: `PRIMUS_TOTAL_LAYERS` (default 4, minimum 4; 8 is the MI355X proxy and the baseline
  here, 60 is the full model). The launcher keeps the first three layers dense and sets
  `moe_layer_freq`, `sparse_attention_freq` and `sparse_disable_index_value` to the same length.
- Training: `TRAIN_ITERS` (default 10; at least 3, because the yaml warms the learning rate up over
  2), `MBS` (default 1), `GBS`, `PRIMUS_SEQ_LENGTH` (default 4096), `PRIMUS_MAX_POSITION_EMBEDDINGS`
  (default `PRIMUS_SEQ_LENGTH`; the preset would otherwise build the RoPE cache at 1,048,576),
  `PRIMUS_RECOMPUTE_NUM_LAYERS` (default 0, no recomputation). The yaml's
  `recompute_method: block` recomputes the first that many layers: dense layer 1 on M3, an MSA layer
  on M3.1-Flash, whose recomputation cost 2.7 ms a step on one GPU, where memory is not the limit.
- MSA: `PRIMUS_MSA_BACKEND`, `flydsl` (default) or `eager`.
- Experts: `USE_TURBO_GROUPED_GEMM` (default `True`; `False` is TE's grouped GEMM, one hipBLASLt GEMM
  per expert) and `TURBO_GROUPED_GEMM_BACKEND` (`default` is Triton here; gradient accumulation fusion
  needs it with a Primus-Turbo before 0.7.1, such as the default image's. Unset, it is `default` with
  the fusion under MegaMoE or with such a Primus-Turbo, and `bf16:flydsl` otherwise). See Expert
  grouped GEMM on FlyDSL.
- MegaMoE and the fusion: `USE_TURBO_MEGA_MOE` (`True`, `False`; default `auto`: on with 2 to
  8 expert-parallel ranks when the Primus-Turbo in use has `primus_turbo/flydsl/mega/gfx1250/`, as
  the default image's does) and `GRADIENT_ACCUMULATION_FUSION` (`True`, `False`; default `auto`: on
  with MegaMoE, unless `TURBO_GROUPED_GEMM_BACKEND` names FlyDSL, and on one GPU when the experts run
  on a FlyDSL grouped GEMM that accumulates, from Primus-Turbo 0.7.1). `--use_turbo_mega_moe` and
  `--gradient_accumulation_fusion` after the script name override them, and the launcher prints what
  `auto` became. With the default image both stay off on one GPU. See MegaMoE and gradient
  accumulation fusion, and Gradient accumulation fusion on one GPU.
- `TURBO_DIR` (default unset: the image's Primus-Turbo): a Primus-Turbo checkout built in place for
  the image, see above. A relative path is taken from the current directory.
- Dense layers: `USE_TURBO_ATTENTION` runs Primus-Turbo attention in the three dense layers, with
  `PRIMUS_TURBO_ATTN_BACKEND`, `flydsl` or `triton`. They default to `True` and `flydsl` when the
  Primus-Turbo in use (`TURBO_DIR`, else the image's) has the gfx1250 FlyDSL attention kernels for
  head dim 128 (`attention.flydsl.mha` in `primus_turbo.capabilities`; a Primus-Turbo that predates
  that module is asked the old way), as the default image's does, and to `False` and `triton` otherwise. Asking for `flydsl` without
  those kernels stops the launcher before training. Primus-Turbo's own default backend fails with
  `invalid argument for fmha_bwd` here. MSA layers are unaffected.
- Optimizer: the MI455X configs keep BF16 gradients and Adam moments
  (`use_precision_aware_optimizer`, `main_grads_dtype`, `exp_avg_dtype`, `exp_avg_sq_dtype`), as the
  MI455X DeepSeek-V3 recipe does. `PRIMUS_FUSED_ADAM_CLIP` (default `0`) at `1` runs Primus's HIP Adam,
  which applies the gradient-clip coefficient inside the kernel. `PRIMUS_FUSED_ADAM_BF16_WRITEBACK` and
  `PRIMUS_STATIC_BF16_LOSS_SCALE_CPU` (default: the value of `PRIMUS_FUSED_ADAM_CLIP`) also have it
  write the BF16 parameters and keep the loss scale on the host. Megatron then logs no grad norm. The
  HIP Adam steps separate FP32 master parameters, which the precision-aware optimizer does not keep
  (TE stores them as the BF16 parameter plus a 16-bit remainder), so `PRIMUS_FUSED_ADAM_CLIP=1` also
  needs one of two settings, which exclude each other: `PRIMUS_FUSED_ADAM_MCORE_MASTER=1`, which
  keeps Megatron's FP32 master shards under the precision-aware optimizer and stops the run when the
  optimizer config is built if that optimizer is off, or `--use_precision_aware_optimizer False`
  with `PRIMUS_FUSED_ADAM_MCORE_MASTER` unset. With neither, the run stops at the first step. The
  M3.1-Flash experiments set these switches, `PRIMUS_FUSED_ADAM_MCORE_MASTER` among them, in their
  `env:` block, which replaces values from the shell (see HIP Adam on M3.1-Flash), so
  `--use_precision_aware_optimizer False` there also needs that line of the block changed; the M3
  experiment has no block. At `0` the optimizer is Primus's
  `TritonFusedAdam` (`use_triton_fused_adam`, on by default), which runs TE's step when the Adam
  moments are BF16, as here, and `--use_triton_fused_adam False` keeps TE's FusedAdam.
- `HIPBLASLT_TUNING_OVERRIDE_FILE` (default: the file in `hipblaslt_tuning/`; empty: hipBLASLt's own
  kernel choice): see hipBLASLt tuning below. A file of your own may be given relative to the current
  directory; the launcher checks that it can be read and mounts it into the container.
- `MOCK_DATA` (default `True`). `PROFILE=True` profiles iterations 6–7 on rank 0 (trace under
  `output/<team>/<user>/<exp>/tensorboard/`, about 41 MB for the baseline); add
  `--profile_ranks '[0,1,2,3]'` for every rank. `PATCH_TRITON_EXPERT_SCHEDULING` (default `1`): see
  Triton expert scheduling below.
- Config and output: `EXP` (the experiment yaml; MiniMax-M3.1-Flash's is
  `examples/megatron/configs/MI455X/minimax_m3_1_flash-BF16-pretrain.yaml`), and `PRIMUS_WORKSPACE`
  (default `output`), `PRIMUS_TEAM`, `PRIMUS_USER`, `PRIMUS_EXP_NAME`, which make up the output
  directory `<workspace>/<team>/<user>/<exp>`.

The defaults are in the script. Arguments to the script are appended to the Primus command line, for
example `--use_turbo_autotune True`.

**Bitwise kernels.** The experiment yaml turns on kernels that replace an existing path with
bit-identical outputs and gradients: `fused_clamped_geglu` (the clamped quick-GEGLU of the dense MLPs
and the experts), `fused_probs_mul` (the experts' routing-probs multiply), `deferred_cross_entropy`
(TE's cross entropy with its gradient built in the backward), `bitwise_clip_scale` (the gradient-clip
scale of the BF16 gradients, which TE's `multi_tensor_scale_tensor` runs at a fifth of the memory
bandwidth), `embedding_rows_grad` (the word-embedding gradient is added into the gradient buffer for
the rows the micro-batch touches, not as a dense vocabulary-sized tensor), and around the MSA attention
`msa_fused_qk_norm_rope`, `msa_fused_indexer_loss` and `msa_fused_select_plan`, and inside the
gfx1250 MSA kernels `msa_shared_tile_staging` (the forward and dQ kernels run 4 / 2 adjacent tokens
per workgroup and stage a K/V tile they share once), and two launch cuts, `msa_shared_rope_tables` (the
cos / sin RoPE tables are kept per rotary `freqs` tensor, not recomputed in every layer call) and
`msa_fused_indexer_loss_scatter` (the indexer-loss backward writes the block-score gradient from
its last kernel, without the zero fill, clamp and `scatter_add_`; rows of up to 64 blocks, i.e.
sequences up to 8192), and two more launch cuts, `msa_fused_zero_centered_gamma` (the q / k and
indexer norm + RoPE kernels form a zero-centered norm's BF16 `1 + weight` themselves, without the
separate `weight + 1` launches) and `msa_fused_indexer_input_norm` (the indexer's input norm, an
FP32 `rms_norm` of the residual stream cast back to BF16, as one Triton launch in ATen's reduction
order instead of five launches). Each one compares
itself with the path it replaces on its first call and keeps that path, with a warning in the log,
if the bits differ (for example after a torch, Triton, Primus-Turbo or TE upgrade). On gfx1250,
`msa_fused_indexer_loss` and `msa_shared_tile_staging` also bring in kernel paths that sum the same
terms in another order (`msa_indexer_loss_one_pass` and `msa_aligned_block_walk`, below), so there
no setting reproduces the bits of the reference FlyDSL kernels; the unit tests compare every path
with the one it replaces.
`grad_accum_group` is off in the yaml (0). Set to 4, the gradient buffer takes the gradients of four
micro-batches in one pass, with the same additions and roundings in the same order, and holds up to
three extra BF16 gradients per parameter of the rank: on the 4-layer proxy at GBS 8, 358.4 -> 343.4 ms
per step for a peak of 116.7 -> 166.8 GB allocated and 125.6 -> 181.7 GB reserved. It pays only where
a rank runs several micro-batches per step and the gradients reach DDP's hook: with
`gradient_accumulation_fusion` on, the linear and expert weight gradients go straight into the buffer
and nothing is left to group or to hold. It was checked bit for bit on one GPU only (DP = EP = 1), so
leave it at 0 for multi-GPU runs until it is checked there.
`msa_fused_qk_norm_rope` and `embedding_rows_grad` also stay off for modules with hooks, such as DDP's
parameter all-gather under `overlap_param_gather` (`embedding_rows_grad` logs why), and
`embedding_rows_grad` stays off with multi-token prediction (`mtp_num_layers`), whose layers look
the embedding up again. `turbo_rmsnorm_bwd_config: [4, 2]` pins the kernel config of
Primus-Turbo's RMSNorm backward, whose step-1 autotune otherwise decides the gradient bits (delete
that line from the yaml to go back to the autotune). Pass `--<switch> False` to turn one of the others
off; apart from `msa_shared_tile_staging` and `msa_bwd_store_ds` (below) the FlyDSL MSA kernels
have no switch other than `PRIMUS_MSA_BACKEND=eager`.

**gfx1250 MSA kernel paths.** On gfx1250 the FlyDSL backend takes the following paths wherever a
shape is eligible (other GPUs never take them); each is decided before any work and named in the
log as below. All but two are compared with the path they replace on their first call for a shape,
and the run keeps that path on a mismatch: the bit-identical ones (and the aligned walk's table)
bit for bit, on that call's tensors; `msa_dq_from_ds`, `msa_indexer_loss_one_pass` and
`msa_index_dk_scatter`, which sum in another order, within stated tolerances and over two
identical runs, on seeded probe inputs of the call's shape, so that every rank and a resumed run
decide alike (running out of memory in one of these checks stops the run instead of turning the
path off). `msa_bounded_plan_chunks` (an integer rule for the plan's chunk sizes) and
`msa_ds_chunk_store` (a store inside `msa_dq_from_ds`'s comparison) rely on the unit tests. All
are deterministic: no atomics, fixed summation orders. Only `msa_bwd_store_ds` has a switch.

Bit-identical to the path they replace: `msa_lean_masks` (the forward, dQ and dK/dV kernels and the
indexer's scoring kernel skip the per-key causal compare and select on steps whose keys are all
visible, which is every step outside a token's own block, and the indexer's dK kernel reads the
zeros of its WMMA's unused half from a pad instead of selecting them per element; the skipped
selects would return their input); on the scoring kernel with `msa_lean_masks`, `msa_index_tile_major`
(a block's scores are formed tile by tile for all index heads instead of head by head, so the
tile's K operands die after use: the kernel takes 256 instead of 496 VGPRs and loses the
`s_set_vgpr_msb` mode switches that registers above v255 cost on gfx1250); with `msa_fused_select_plan`, `msa_select_plan_wide` (the
fused selection for more than 64 blocks, i.e. above 8k tokens) and `msa_select_skip_fill` (no fill
launches before the indexer's scoring kernel); with `msa_shared_tile_staging`, `msa_owner_carry`
(the forward keeps each step's tile owner in its loop state instead of re-reading the table) and
`msa_two_tile_slots` (the forward keeps one K and one V tile slot per wave instead of two of each:
a step's V tile is copied while the step works on K, the next step's K tile while it works on V;
a workgroup then takes 68 KB instead of 140 KB of LDS and four instead of two fit a compute unit);
`msa_walk_one_wave` (the aligned walk's Triton kernel with one wave per program, which removes the
workgroup barriers of its cross-wave reductions; the table it writes is the same integers); and
`msa_dkdv_two_token_steps` (the backward's dK/dV kernel with two tokens per step instead of four,
block size 128); and, on that kernel with `msa_lean_masks`, `msa_dkdv_direct_lse` (each lane loads
the LSE and delta values of its eight heads straight from their buffers instead of every thread
staging one value in an LDS table that every lane reads back: 80 instead of 88 LDS loads and no
LDS store per step, the dK/dV kernel is 8 to 10 % faster; the first call for a shape
compares every bit of the FP32 chunk partials and of the stored dS with the kernel without it and
keeps that one on a mismatch), and `msa_dkdv_k_in_regs` (the
same kernel keeps two of each wave's four K fragments in registers instead of re-reading them
from LDS every step: 76 instead of 80 LDS loads per step, the dK/dV kernel is about 4 % faster;
checked the same way).

The same terms summed in another order, so the last bits differ from the path they replace (same
error against an FP32 reference): with `msa_shared_tile_staging`, `msa_aligned_block_walk` (the
forward and dQ kernels walk each token's selected blocks in an order aligned with the token's
neighbours: groups of four consecutive tokens, a block that an earlier token of the group selected
is visited at that token's step, so the tokens of a workgroup meet a common block at the same step
and `msa_shared_tile_staging` copies its K/V tiles once; the block selection and the terms of every
sum are unchanged, the order of the sums over a token's blocks is not, so `o`, the attention mass
per slot and `dq` differ in their last bits); with `msa_fused_indexer_loss`,
`msa_indexer_loss_one_pass` (the slot mass and the sparse indexer KL of a layer in one Triton kernel
and their backward in one more, instead of about 15 small launches forward and 6 backward;
the same block-level KL, with the row sums, `exp` and `log` taken by Triton and, under
`msa_aligned_block_walk`, in walk order; its check requires the loss within 5e-7, the gradient
within 2e-5 and two identical runs); `msa_index_dk_scatter` (the indexer backward's dK
chunk kernel, a one-hot masked WMMA product over all 128 keys of a block, becomes a scatter: each
plan entry's `g * q` row is added in fp32 to its one winning key row, in plan order, one wave per
chunk, and the same fixed-order reduce follows; only for an index dimension of 128 and a
power-of-two top-k, the form that was compiled and run on the device, other shapes keep the WMMA
kernel); and `msa_bounded_plan_chunks` (the backward's block plan in chunks of 256 to 384 entries:
other groups of the same FP32 terms in dk, dv and d index k).

`msa_bwd_store_ds` (default true) stores the backward's `dS` instead of recomputing it
(`msa_dq_from_ds`): the dK/dV kernel already forms `dS = P * (dO V^T - delta)` for every token and
selected block as a BF16 operand, so it also writes it to a transient workspace (4 KB per token, KV
head and selected block: 1.1 GB per layer call at 4k, 8.6 GB at 32k; shapes above 16 GiB keep the
recomputing kernel and say so once in the log) and a slim dQ kernel forms `dQ = scale * dS K` from
it, without staging V or computing `S` and `dS` a second time; it runs four adjacent tokens per
workgroup wherever S allows, whatever `msa_shared_tile_staging` says. The terms are the same; `dS`
is the dK/dV kernel's instead of the dQ kernel's own and `delta` is summed in another order, so
`dq`, `dk` and `dv` differ in their last bits. Two bit-identical paths come with it:
`msa_ds_chunk_store` (the dK/dV kernel writes `dS` through one buffer descriptor per workgroup
instead of one per record, while a (batch, KV head) slice of the workspace is under 2 GiB, i.e.
below S 32768 at top-k 16) and `msa_dq_early_issue` (the slim dQ kernel issues the copies of the
next step before it waits for those of the current one, so two steps' copies are in flight). The
first call for a shape also runs the checks of the kernel paths: at S 32768 (MBS 1) one MSA layer
call (selection, forward and backward) then peaks 25.2 GiB above its inputs, against 10.8 GiB on
later calls. `--msa_bwd_store_ds False` keeps
the dQ kernel that recomputes `S` and `dS`, with no workspace; on the M3.1-Flash 1-GPU proxy (S
4096, MBS 1, GBS 8) the step then takes 356.8 ms instead of 351.4 ms with the same peak memory, and
one MSA layer at S 32768 (selection, forward and backward) 12.31 ms instead of 10.37 ms.

**Output.** The console log is written to `output/<team>/<user>/<exp>/train.log`. From the host,
training runs as root in the new container, so the files it creates are owned by root. Inside a
container it runs as the container's user, which has to be root for the Triton patch. Iterations 1–2
compile the FlyDSL and Triton kernels (iteration 1 takes about 30 s), so the ms/iter on this page is
Primus's average over iterations 3–10 (`log_avg_skip_iterations=2`). Memory is the logged
`hip mem usage`, which counts the whole device, other processes included. With
`PRIMUS_FUSED_ADAM_CLIP=1`, check that the log has `[Patch:megatron.optimizer.te_fused_adam_clip]
enabled`: when its HIP extension does not build, Primus logs the error and trains without it.

**Triton expert scheduling.** Triton 3.8 turns on AMDGPU expert scheduling for gfx1250, which makes
Triton kernels fault or return NaN at random. The launcher sets `TRITON_HIP_USE_EXPERT_SCHEDULING=0`,
which Triton applies whenever it compiles a kernel, and with `PATCH_TRITON_EXPERT_SCHEDULING=1` (the
default) also makes `is_expert_scheduling_enabled()` in the container's Triton return `False`, which
invalidates Inductor's cache of kernels compiled without the variable. The patch needs root and stays
in a long-lived container; set `PATCH_TRITON_EXPERT_SCHEDULING=0` to skip it. See the Llama-3.1-8B
README for the same note.

## Baseline

The four-GPU stand-in for MiniMax-M3 until a full node is available: EP4, 8 layers (three dense, five
MSA/MoE), MBS 1, GBS 32, sequence 4096, mock data, and the rest of the launcher's defaults, including
uniform routing (`moe_router_force_load_balancing: true`). EP4 uses Megatron's `alltoall` dispatcher.

- Eight layers fit with room to spare: 280 GB per GPU at EP4, and each further MSA/MoE layer adds
  about 33 GB.
- With four layers the 200k-token output layer and the three dense layers carry about 85% of the
  linear-layer FLOPs. With eight, the five MSA/MoE layers carry about half; in the full model, about
  91%.
- GBS 32 gives each rank 8 micro-batches per step, as in the MI355X 8-layer config (EP8, GBS 64), so
  the optimizer step is spread over 8 micro-batches instead of following every one.

What it leaves out: at EP4 each expert gets 512 tokens per micro-batch (1024 at EP8, more beyond); no
pipeline parallel; one node; uniform routing and mock data; sequence 4096 only.

The results in this section predate the kernel changes in the later sections. For the launcher's
current defaults, see Baseline with the current defaults.

Results on node A, one of the two shared 4x MI455X nodes these runs used, with this branch on
`dev/mi455x_v3` c19456f1, one run at a time on the four otherwise idle GPUs. Every run finished 10
iterations with 0 NaN.

| Layers | MBS / GBS | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 (baseline) | 1 / 32 | 1536.6 | 21,325 | 565.5 | 280.2 GB | 8.19595 |
| 8 | 1 / 4 | 247.6 | 16,545 | 438.8 | 280.2 GB | 9.11894 |
| 4 | 1 / 32 | 736.3 | 44,504 | 734.0 | 147.5 GB | 9.24521 |

- The baseline repeated at 1538.2 ms with the same loss.
- From GBS 4 to GBS 32, tokens/s per GPU rose 29% and memory did not change. The two 8-layer runs
  give 184 ms per micro-batch plus 64 ms per step that does not grow with the micro-batch count: the
  optimizer step and the gradient reduction.
- Each MSA/MoE layer adds about 200 ms per step at GBS 32, 25 ms per micro-batch.
- TFLOP/s per GPU falls from 734 with four layers to 565 with eight, because the MSA/MoE layers run
  less efficiently than the output layer and the dense layers. The full model will be lower still.
  Compare throughput only between runs of the same depth.

Where the baseline step goes: GPU kernel time of profiled iteration 7 on rank 0, in ms. Profiling
makes that step 1694 ms instead of 1537.

| Kernels | ms | Share |
| --- | --- | --- |
| hipBLASLt GEMMs: dense layers, attention projections, shared experts, output layer | 385.5 | 25.7% |
| FlyDSL MSA and indexer | 359.9 | 24.0% |
| elementwise and reductions | 223.3 | 14.9% |
| Primus-Turbo grouped GEMM (Triton), all expert GEMMs | 204.9 | 13.7% |
| TE unfused softmax in the three dense attention layers | 106.5 | 7.1% |
| RCCL collectives | 71.0 | 4.7% |
| copies and fills | 48.6 | 3.2% |
| norm, RoPE | 28.9 | 1.9% |
| optimizer: HIP Adam and the clipping l2norm | 28.2 | 1.9% |
| other: MoE permute and router, cross entropy, the rest | 43.0 | 2.9% |
| total kernel time / GPU span | 1499.7 / 1693.7 | |

- 105 ms of the elementwise time is 1024 fp32 `add_` kernels from Megatron's DDP gradient hook,
  which accumulate each micro-batch's gradients into the fp32 `main_grad`
  (`gradient_accumulation_fusion` is off).
- The GPU is idle for 194 ms of the profiled step; the profiler accounts for part of that.
- The trace also has 24 host-to-device copies of 32 KB, the input batch, on stream 0. Their 518 ms
  is almost all waiting behind the compute on stream 1, so they are not in the table.
- The four ranks differ by under 3% in MSA and expert GEMM time; routing is uniform.

Switches on the baseline, one run each:

| Switch | ms/iter | Tokens/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- |
| none (baseline) | 1536.6 | 21,325 | 280.2 GB | 8.19595 |
| `MBS=2` (4 micro-batches of 2 per rank) | 1384.4 | 23,669 | 301.6 GB | 8.14196 |
| `--overlap_grad_reduce True` | 1551.6 | 21,119 | 280.4 GB | 8.19586 |
| `--overlap_grad_reduce True --overlap_param_gather True` | 1555.3 | 21,068 | 280.4 GB | 8.19586 |
| `--gradient_accumulation_fusion True` | 1762.4 | 18,593 | 287.5 GB | 8.19598 |

- `MBS=2` gives 11% more tokens/s for 21 GB more memory. Each expert then gets 1024 tokens per
  micro-batch, as at EP8 with MBS 1.
- The overlaps stay about 1% slower with 8 micro-batches per step. The gradient reduction happens
  once per step, and all collectives together take 71 ms of the profiled step.
- `gradient_accumulation_fusion` is 15% slower, as on one GPU (14–16%); not profiled at EP4.

## Results on `dev/mi455x_v3` c19456f1

c19456f1 has Megatron-LM core_v0.19.2 (4b4acac9) and Primus's Triton AdamW. These runs use the
defaults (HIP fused Adam, NaN check off) on node B, the other shared 4x MI455X node, one
run at a time on an otherwise idle node. Every run finished 10 iterations with 0 NaN, and the fused
Adam patch logged that it was enabled.

| GPUs | Layers | MBS / GBS | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 1 / 1 | 142.4 | 28,757 | 474.4 | 237.7 GB | 10.98864 |
| 2 (EP2) | 4 | 1 / 2 | 130.1 | 31,493 | 519.7 | 177.9 GB | 10.31194 |
| 4 (EP4) | 4 | 1 / 4 | 121.6 | 33,684 | 555.8 | 147.3 GB | 9.66907 |
| 4 (EP4) | 8 | 1 / 4 | 254.9 | 16,068 | 426.1 | 280.0 GB | 9.11894 |

Repeats were within 0.4%: 142.4–142.9 ms on one GPU over three runs (two of them beside other runs on
the other GPUs), 130.1–130.2 ms on EP2, 121.6 ms twice at EP4 and 254.9–255.1 ms with 8 layers. On
the same node with the same defaults, the old base (a624bb95 plus this example, Megatron-LM d3528a21)
ran at 142.3, 130.5, 121.9 and 255.5 ms with the same losses to the last logged digit, and used 4–9 GB
more memory per GPU. The node matters more than the base: on node A the defaults
ran at 133.8 ms on one GPU and 126.8 ms on EP2 (old base), and 132.3 ms on one GPU (this branch merged
into `dev/mi455x_v3` db5fe1fd). Compare runs on one node.

Where the EP4 step goes: GPU kernel time of profiled iteration 7 on rank 0 (`PROFILE=True`), in ms.

| Kernels | EP4, 4 layers | EP4, 8 layers |
| --- | --- | --- |
| hipBLASLt GEMMs: dense layers, attention projections, shared experts, output layer | 39.7 | 50.7 |
| RCCL collectives | 17.0 | 25.4 |
| elementwise and reductions | 16.8 | 41.4 |
| TE unfused softmax in the three dense attention layers | 13.4 | 13.5 |
| FlyDSL MSA and indexer | 9.6 | 45.5 |
| optimizer: HIP Adam and the clipping l2norm | 8.7 | 33.0 |
| Primus-Turbo grouped GEMM (Triton), all expert GEMMs | 5.5 | 26.4 |
| copies and fills | 3.4 | 9.4 |
| norm, RoPE | 2.3 | 3.7 |
| other: MoE permute and router, cross entropy, the rest | 2.2 | 4.5 |
| total kernel time / GPU span | 118.6 / 123.1 | 253.4 / 276.3 |

The expert GEMMs are Primus-Turbo's Triton kernels (`_grouped_bf16_persistent_gemm_kernel` and
`_grouped_variable_k_gemm_kernel`, under `PrimusTurboColumnParallelGroupedLinear` and
`PrimusTurboRowParallelGroupedLinear`), not TE's grouped GEMM. In the trace every FlyDSL kernel is
named `k_fn_0`; the launching Python frame tells MSA forward, MSA backward and the indexer apart.

The three Adam paths, on the same node, with the FP32 gradients and Adam moments of the time (before
the BF16 recipe under Optimizer above). The runs in each column ran side by side: one GPU each on
separate GPUs, and EP2 on GPUs 0–1 and 2–3.

| Adam | Settings | 1 GPU | EP2 | lm loss, iteration 10 (1 GPU / EP2) |
| --- | --- | --- | --- | --- |
| Primus HIP fused Adam | `PRIMUS_FUSED_ADAM_CLIP=1` | 142.9 ms | 130.1 ms | 10.98864 / 10.31194 |
| Primus Triton AdamW | `PRIMUS_FUSED_ADAM_CLIP=0` | 157.5 ms | 138.5 ms | 10.98862 / 10.31211 |
| TE FusedAdam | `PRIMUS_FUSED_ADAM_CLIP=0 --use_triton_fused_adam False` | 157.9 ms | not run | 10.98837 / – |

Triton AdamW is 10% slower than the HIP Adam on one GPU and 6.5% slower on EP2, and on one GPU no faster
than TE's FusedAdam, so with FP32 gradients the default was `PRIMUS_FUSED_ADAM_CLIP=1`. Triton AdamW and TE FusedAdam
log the grad norm (10.378 and 10.379 at iteration 10 on one GPU); the HIP Adam does not.

The unit tests pass on gfx1250: `tests/unit_tests/backends/megatron/test_minimax_m3_*.py`,
`test_fused_adam_clip_patches.py` and `test_l2norm_large_tensor_patches.py`, 131 items, 43 of them
the FlyDSL tests (forward and backward against eager, the indexer, and the `MinimaxSparseAttention`
module).

## FlyDSL attention in the dense layers

One GPU of node A (4 layers, EP1, GBS 8, so 8 micro-batches per step as on the
baseline), this branch at 6ee53b2c, with the image's Primus-Turbo or Primus-Turbo `dev/mi455x_v3`
ff4898e4 through `TURBO_DIR`. The runs alternated, one at a time; every one finished 10 iterations
with 0 NaN.

| Dense attention | Primus-Turbo | ms/iter | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- |
| TE (unfused softmax) | image | 824.0 | 655.9 | 238.0 GB | 10.01469 |
| TE (unfused softmax) | ff4898e4 | 823.6, 822.8 | 656.2, 656.8 | 238.0 GB | 10.01467, 10.01467 |
| Primus-Turbo FlyDSL | ff4898e4 | 643.2, 644.6 | 840.3, 838.3 | 230.3 GB | 10.01465, 10.01455 |

- FlyDSL attention takes the step from 823 to 644 ms, 22% faster, and 7.7 GB less memory: no fp32
  score matrix and no separate softmax.
- Swapping the Primus-Turbo checkout alone changes nothing (824.0 against 823.6 ms).
- Its fused backward accumulates dQ with fp32 atomics, so runs are not bitwise identical; the losses
  agree to five digits over 10 iterations.
- During the first TE run on ff4898e4, short-lived processes of another user were on the same GPU
  before iteration 1 finished; the timed iterations 3–10 match the repeat.
- On the EP4 baseline it saves 191 ms per step, 18.7%, and 5.3 GB (Baseline with the current
  defaults): 106 ms of TE softmax and 90 ms of score and value GEMMs per profiled step become 21 ms.

## MSA backward: two tokens per dK/dV WMMA

On the baseline, MSA backward is the largest MSA cost: 41–42 ms of kernels per micro-batch on rank 0
(five layers, about 8.2 ms each, the indexer included) against 11.2–11.5 ms for the forward. The gfx1250
dK/dV kernel ran its dS and P contractions as a K=32 WMMA with only the low K=16 filled, one token at
a time, and read Q and dO from LDS one element per load. It now gives each lane half one of two
tokens, so they fill K=32, and keeps Q and dO transposed in LDS, where a lane's 16 rows of one column
are two 16-byte loads.

At the proxy layer shape (S=4096, B=1, 64 query / 4 KV heads, top-16 blocks of 128), CUDA events, 5
iterations after 2 warmups, one GPU, twice each:

| Op | before | after |
| --- | --- | --- |
| attention forward | 1.25 ms | 1.25 ms |
| attention backward | 7.35, 7.34 ms | 3.01, 3.01 ms |
| indexer forward | 0.34 ms | 0.32–0.34 ms |
| indexer backward | 0.81–0.88 ms | 0.79–0.86 ms |

End to end on one GPU with FlyDSL dense attention (as in the previous section: 4 layers, one of them
MSA, GBS 8), alternating:

| MSA backward | ms/iter | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- |
| before | 643.6, 643.5 | 230.3 GB | 10.01477, 10.01462 |
| two tokens per WMMA | 608.4, 608.6 | 230.3 GB | 10.01461, 10.01473 |

- 35 ms per step, 4.3 ms per MSA layer and micro-batch, as the operator timing predicts. On the
  baseline that would be about 175 ms per step (five MSA layers, 8 micro-batches). There, with the
  next two sections, MSA and indexer kernel time fell from 368 to 115 ms per profiled step (Baseline
  with the current defaults).
- The backward is now 2.4 times the forward. The losses differ in the fourth decimal between repeats
  of the same tree, as with FlyDSL dense attention alone (its dQ atomics); the MSA backward itself
  has no atomics.

## MSA forward and dQ: two key tiles per WMMA

The forward's PV and the backward dQ kernel's dS·K had the same pattern as dK/dV before: 16 keys a
step in the low half of a K=32 WMMA, the transposed operand read from LDS one element per load. They
now take 32 keys a step as two 16-key tiles, one per lane half, and keep V (forward) and K (dQ)
transposed in LDS.

Operator timing as in the previous section, against 6adec738, alternating, twice each:

| Op | before | after |
| --- | --- | --- |
| attention forward | 1.25, 1.25 ms | 0.72, 0.71 ms |
| attention backward | 3.01, 3.01 ms | 1.65, 1.65 ms |
| indexer forward | 0.32, 0.33 ms | 0.31, 0.34 ms |
| indexer backward | 0.83, 0.78 ms | 0.77, 0.71 ms |

End to end, one GPU, 4 layers, GBS 8, FlyDSL dense attention, alternating:

| MSA kernels | ms/iter | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- |
| 6adec738 | 608.9, 608.6 | 230.3 GB | 10.01466, 10.01473 |
| two key tiles per WMMA | 593.1, 593.8 | 230.3 GB | 10.01468, 10.01467 |

- 15 ms per step, 1.9 ms per MSA layer and micro-batch, as the operator timing predicts. On the
  baseline (five MSA layers, 8 micro-batches) the backward part alone would be about 54 ms per step;
  Baseline with the current defaults has the MSA changes together. The baseline's MSA forward is
  bound by kernel launches, so its share may not show.
- The indexer kernels are unchanged.

## hipBLASLt tuning

The launcher sets `HIPBLASLT_TUNING_OVERRIDE_FILE` to
`hipblaslt_tuning/minimax_m3-gfx1250-hipblaslt_e1e7fdcab9-rocm_10.2.0a20261011.txt` (empty: hipBLASLt's
own choice). It has one row for each of 97 hipBLASLt GEMM shapes: the 45 of a one-GPU run at MBS 1 and
sequence 4096, with and without `gradient_accumulation_fusion` into the FP32 `main_grad` of the time, and
43 added since: the 33 of MBS 2 (8192 tokens per micro-batch) with the fusion, the 9 MBS 1
weight-gradient GEMMs that the fusion runs with BF16 output and beta 1 now that `main_grad` is BF16, and
the output layer's weight gradient at MBS 2 without the fusion (6144 x 200192 x 8192, BF16, beta 0),
the only GEMM of the one-GPU default at MBS 2 that the others did not cover. The other 9, the last in
the file, are the output layer's GEMMs at the width it has with the model's tokenizer (200064; mock
data gives it 200192): copies of the 200192 rows, not searched or timed at 200064 (the end of this
section has the step time with them). The rows cover the dense layers,
the attention and indexer projections, the shared experts, the router and the output layer. The experts' grouped GEMM is
Primus-Turbo's and not in it. With TP 1 every rank of an EP run has the same shapes. hipBLASLt uses a row
only while its solution index still names the kernel it was tuned with (the file name gives the
hipBLASLt commit and ROCm version), so other builds and shapes fall back to its default. With Primus's
own tuning flow (`PRIMUS_HIPBLASLT_TUNING=1`, see `examples/README.md`) the launcher sets no default.

The directory also has the file of hipBLASLt 702906f4c (ROCm 10.4.0a20261215),
`hipblaslt_tuning/minimax_m3-gfx1250-hipblaslt_702906f4c-rocm_10.4.0a20261215.txt`: 28 rows, the shapes
of the file above for which a kernel other than that build's own choice is at least 3% faster when the
GEMM is benchmarked alone. Three of them are output-layer GEMMs at 200064 (the input and the weight
gradient at MBS 1, the weight gradient at MBS 2), benchmarked at that width with the candidates of the
200192 search, whose timing columns they keep; for the output layer's other GEMMs at 200064 none of those
candidates reached 3%. On an image with that build Primus uses the file in place of the launcher's
default (`hipblaslt_tuning_match_build`, `docs/03-configuration-reference/megatron-parameters.md`), and
the log line `[Patch:megatron.env.hipblaslt_tuning_match_build]` names it. One GPU, 4 layers, GBS 8,
against hipBLASLt's own choice, in tokens/s/GPU: MiniMax-M3 on mock data 105,007 -> 108,013 (+2.9%) in
BF16 and 122,376 -> 125,308 (+2.4%) in MXFP8; MiniMax-M3.1-Flash with the output layer 200064 wide (mock
data with `--vocab_size 200063`) 102,554 -> 106,291 (+3.6%) and 118,977 -> 122,990 (+3.4%), against
104,700 and 120,982 without the three 200064 rows.

The file was made by logging the GEMMs of a short one-GPU run with `HIPBLASLT_LOG_MASK=32`, once
without and once with `--gradient_accumulation_fusion True`, and searching them with
`examples/megatron/guides/offline_tune/offline_tune_gemm.py` and a `hipblaslt-bench` built as in the
GPT-OSS example.

One GPU, 4 layers, GBS 8, FlyDSL dense attention, with the dK/dV change but not the previous section's;
the runs alternated in the order of the rows, then the first two rows again:

| hipBLASLt kernels | `gradient_accumulation_fusion` | ms/iter | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- |
| hipBLASLt's own | off | 608.4, 609.3 | 888.2, 887.0 | 230.3 GB | 10.01459, 10.01463 |
| this file | off | 581.7, 580.3 | 929.1, 931.2 | 230.3 GB | 10.01475, 10.01476 |
| hipBLASLt's own | on | 823.8 | 656.0 | 235.2 GB | 10.01474 |
| this file | on | 803.1 | 672.9 | 235.2 GB | 10.01461 |

- 28 ms per step, 4.6%.
- `gradient_accumulation_fusion` stays off: its fp32-output weight-gradient GEMMs are slow even with
  the best kernel hipBLASLt has for them (for 6144 x 24576 x 4096 into fp32 with beta 1, about 590
  TFLOP/s against about 2300 for the bf16 output).
- On the EP4 baseline it saves 29 ms per step, 2.8% (Baseline with the current defaults).

The 42 rows for the fusion were logged and searched the same way from one-GPU runs at MBS 1 and 2 with
`GRADIENT_ACCUMULATION_FUSION=True`, which gives one GPU the hipBLASLt GEMMs of an EP run with MegaMoE;
the last row came from a run at MBS 2 without it. One GPU, 4 layers, MBS 2, GBS 8, that setting, with
the MSA kernels of #1552, with the 45 rows and with the first 87:

| Model | Rows | ms/iter | lm loss, iteration 10 |
| --- | --- | --- | --- |
| M3.1-Flash | 45 | 342.5, 342.4 | 10.46539, 10.46539 |
| M3.1-Flash | 87 | 316.4 | 10.46537 |
| M3 | 45 | 372.8 | 10.00650 |
| M3 | 87 | 348.2 | 10.00634 |

- 26 ms per step on M3.1-Flash (7.6%) and 25 ms on M3 (6.6%). The new rows' GEMMs run at 2.8–3.2
  PFLOP/s forward and 2.1–2.7 PFLOP/s for the weight gradients with beta 1.
- At EP4 all 88 rows take 40.2 ms (6.5%) off the M3.1-Flash step and 36.4 ms (5.9%) off the M3 step
  (EP4 with the MBS 2 tuning rows, the norm switch and the dK/dV paths).

M3.1-Flash on the same tree, image tas-20261109, one GPU, 4 layers, GBS 8, the file given by
`HIPBLASLT_TUNING_OVERRIDE_FILE`, one run each:

| MBS | `GRADIENT_ACCUMULATION_FUSION` | 45 rows | 88 rows | lm loss, iteration 10 (45 / 88 rows) |
| --- | --- | --- | --- | --- |
| 2 | True | 343.5 ms | 315.9 ms | 10.46539 / 10.46537 |
| 2 | False (the one-GPU default) | 327.9 ms | 301.4 ms | 10.46510 / 10.46543 |
| 1 | True | 383.1 ms | 383.4 ms | 10.47190 / 10.47190 |

- At MBS 2 the rows take 27.6 ms (8.0%) off the step with the fusion and 26.5 ms (8.1%) without it.
- At MBS 1 with the fusion they change neither the time nor a bit of the loss: on this base the 9
  MBS 1 rows end up on the kernels hipBLASLt picks without them (whether they are not matched or name
  the same kernels was not checked).
- Without the fusion the MBS 2 step is 14.5 ms shorter than with it (301.4 against 315.9 ms).

With image tas-20261201 (Primus-Turbo 0.7.1, `PRIMUS_SKIP_PIP=1`) the one-GPU default has the fusion on,
the experts included (Gradient accumulation fusion on one GPU). One GPU, 4 layers, GBS 8, the launcher's
defaults, the file given by `HIPBLASLT_TUNING_OVERRIDE_FILE`, ms/iter the mean of the last 8 of 12
iterations, one run each:

| Model | MBS | 45 rows | 88 rows | lm loss, iteration 12 (45 / 88 rows) |
| --- | --- | --- | --- | --- |
| M3.1-Flash | 2 | 312.7 ms | 287.5 ms | 9.89989 / 9.90030 |
| M3 | 2 | 313.3 ms | 288.9 ms | 9.38259 / 9.38259 |
| M3.1-Flash | 1 | 329.8 ms | 329.2 ms | 9.89953 / 9.89953 |

- At MBS 2 the rows take 25.2 ms (8.1%) off the M3.1-Flash step and 24.4 ms (7.8%) off the M3 step.
- At MBS 1 the loss is the same to the last digit in all 12 iterations, as with the older image.

With the model's tokenizer the output layer is 200064 wide, and the rows above have it at the 200192 of
mock data. The last 9 rows are those rows at 200064: the same solutions, copied with the vocabulary
dimension and the sizes derived from it changed, not searched again, their timing columns the 200192
rows'. One GPU, M3.1-Flash, 4 layers, MBS 2, GBS 8, fineweb-edu with the model's tokenizer, image
tas-20261208, the file given by `HIPBLASLT_TUNING_OVERRIDE_FILE`, ms/iter the mean of the last 8 of 100
iterations, the two files alternated:

| Linears | Rows | ms/iter | tokens/s/GPU | lm loss, iteration 20 / 100 |
| --- | --- | --- | --- | --- |
| MXFP8 (MXFP8 on M3.1-Flash) | 88 | 251.9, 252.2, 252.2 | 129,980 | 9.484242 / 6.805119 |
| MXFP8 (MXFP8 on M3.1-Flash) | 97 | 236.0, 237.9, 237.8 | 138,130 (+6.3%) | 9.484142 / 6.825761 |
| BF16 | 88 | 309.7 | 105,810 | 9.477986 / 6.819872 |
| BF16 | 97 | 294.4 | 111,300 (+5.2%) | 9.478143 / 6.825130 |

- The 9 rows take 14.9 ms off the step with the MXFP8 linears and 15.3 ms in BF16. A search at
  200064 may find faster kernels; none was run.
- The loss moves with the other kernels' rounding: by 0.001% (MXFP8) and 0.002% (BF16) at iteration
  20, and by 0.3% and 0.08% at iteration 100. The three runs of each MXFP8 side agree in every digit.
- No 1500-iteration run with these rows.

## Turbo RMSNorm in front of the QKV and dense fc1 GEMMs

The yaml sets `use_turbo_norm_te_linear`, as the M3.1-Flash yaml already did: the input norms of the
four QKV and three dense fc1 GEMMs run on Primus-Turbo's RMSNorm in front of TE's linear instead of
TE's fused LayerNormLinear. At hidden 6144 TE's backward of that norm is `rmsnorm_bwd_general_kernel`,
1.55 ms per call at MBS 2: 28 calls and 43.0 ms per profiled step. With the switch no TE normalization
kernel is left, and Primus-Turbo's RMSNorm kernels take 2.6 ms per profiled step for all 36 norms.

One GPU, 4 layers, MBS 2, GBS 8, `GRADIENT_ACCUMULATION_FUSION=False`, image
`amdprimus/amdprimus:tas-20261201`, 12 iterations, alternating:

| `use_turbo_norm_te_linear` | ms/iter (iterations 5–12) | Memory/GPU | lm loss, iteration 12 |
| --- | --- | --- | --- |
| False | 327.9, 327.7, 327.6 | 159.3 GB | 9.38227, 9.38233, 9.38226 |
| True | 295.6, 295.3, 295.7 | 159.3 GB | 9.38264, 9.38238, 9.38248 |

- 32 ms per step, 9.8%.
- A different norm kernel, so the loss is not bit-identical to TE's. The repeats of each setting
  already differ in the fifth decimal; the two settings differ by about 2e-4.
- At EP4 (8 layers, MBS 2, GBS 32) the switch takes 9.5 ms (1.6%) off the step: TE's backward kernel
  takes 0.26 ms per call there (EP4 with the MBS 2 tuning rows, the norm switch and the dK/dV paths).

## MSA forward: fewer kernel launches

In the baseline's profile the MSA forward is bound by kernel launches rather than by the GPU. Three
changes cut the PyTorch ops it launches, each with bitwise the same results:

- A layer's four RoPE calls (query, key, and the indexer's query and key) share one cos/sin table
  (`minimax_m3/rope.py`); Megatron's `_apply_rotary_pos_emb_bshd` recomputes it on every call.
- The indexer's forced-block ids depend on the shapes only and are cached.
- The sparse indexer loss fills its masks in place, on tensors no backward saves, and its `where`
  takes a scalar.

One MSA layer's training forward at the proxy shape on one GPU, timed without a sync from an idle GPU
(median of 30), twice each: 2.33, 2.30 ms against 2.07, 2.10 ms of CPU time, and 126 against 97 aten
ops that launch a kernel. The baseline runs 40 MSA layer forwards a step, so up to about 10 ms; the
one-GPU run's 8 are too few to show end to end.

## Expert grouped GEMM on FlyDSL

With the previous sections on one GPU, the expert GEMMs were 101.6 of 559.0 ms of kernel time in a
profiled step. Primus-Turbo's Triton kernels ran the weight gradients at 229–271 TFLOP/s and the
forward and data gradients at 650–700, against 2000–2900 for the hipBLASLt GEMMs. The launcher now
defaults to `TURBO_GROUPED_GEMM_BACKEND=bf16:flydsl`, Primus-Turbo's FlyDSL grouped GEMM.

Its weight-gradient backend declines more than 64 experts (`GroupedGEMMVariableKFlyDSLBackend.MAX_G`),
and Primus-Turbo raises when the backend it was told to use declines, so one GPU's 128 local experts
stopped at the first backward. Primus-Turbo's comment there gives 64 as a measured limit on gfx950 and
says the gfx1250 kernel was measured correct up to 160. The `megatron.turbo.flydsl_grouped_gemm_max_groups`
patch (`primus/backends/megatron/patches/turbo/flydsl_grouped_gemm_patches.py`) raises the cap to the
local expert count on gfx1250, up to 160, when the backend is FlyDSL. From EP2 on there are at most 64
local experts and it changes nothing. A Primus-Turbo that carries the gfx1250 cap itself
(`GroupedGEMMVariableKFlyDSLBackend.MAX_G_GFX1250`) needs no patch, and the patch then does nothing.

One MoE layer's fc1 (6144 to 6144) and fc2 (3072 to 6144), forward and backward, through
`primus_turbo.pytorch.ops.grouped_gemm` with balanced routing; CUDA events, one GPU, twice each:

| Backend | 128 experts x 128 rows (one GPU) | 32 experts x 512 rows (EP4) |
| --- | --- | --- |
| Triton (`default`) | 11.77, 11.79 ms | 6.55, 6.55 ms |
| hipBLASLt | 15.44, 15.45 ms | not run |
| FlyDSL | 5.46, 5.44 ms | 4.55, 4.58 ms |

The FlyDSL weight gradients run at 612–626 TFLOP/s at the one-GPU shape and the forward and data
gradients at 1330–1660. Against an fp32 reference all three backends have the same relative error,
1.7e-3, which is the bf16 rounding of the output.

End to end, one GPU, 4 layers, GBS 8, the launcher's defaults on 105e9f33 plus this change:

| Primus-Turbo | Expert grouped GEMM | ms/iter | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- |
| `TURBO_DIR` (FlyDSL dense attention) | Triton | 565.3 | 956.0 | 230.3 GB | 10.01476 |
| `TURBO_DIR` (FlyDSL dense attention) | FlyDSL | 513.1, 515.3, 513.5 | 1053.3, 1048.8, 1052.5 | 230.3 GB | 10.01468, 10.01467, 10.01470 |
| the image's (TE dense attention) | Triton | 743.5 | 726.9 | 238.0 GB | 10.01456 |
| the image's (TE dense attention) | FlyDSL | 692.0 | 780.9 | 238.0 GB | 10.01456 |

- 52 ms per step, 9%: 6.5 ms per MoE layer and micro-batch, as the operator timing predicts.
- With TE's dense attention the run has no atomics, and its loss is the same to the last logged digit
  with either kernel.
- FlyDSL compiles its kernels in iterations 1 and 2, which take about 6 and 3 s longer.
- `--gradient_accumulation_fusion True` needs `TURBO_GROUPED_GEMM_BACKEND=default` with this
  Primus-Turbo: its FlyDSL weight-gradient GEMM has no beta=1 epilogue, and Primus-Turbo would raise at
  the first backward. The launcher stops before training instead. From Primus-Turbo 0.7.1 it has one
  (Gradient accumulation fusion on one GPU).
- On the EP4 baseline it saves 75 ms per step, 7.3% (Baseline with the current defaults), about the
  80 ms the operator timing gives (2.0 ms per MoE layer and micro-batch, five layers, 8
  micro-batches). Expert GEMM kernel time there fell from 215 to 116 ms per profiled step.

## Primus-Turbo 4c74631 image

Until tas-20261109 image below, the launcher defaulted to
`amdprimus/amdprimus:tas-20261019-turbo-4c74631`, which needs no `TURBO_DIR` for FlyDSL dense attention.
One GPU of node B (4 layers, EP1, GBS 8), the
launcher's defaults on c7034e33 apart from the image, against dc23c84c, the tree before FlyDSL
attention in the dense layers. The runs alternated one at a time on one GPU, Triton experts last; the
c7034e33 runs with tas-20261019's own Primus-Turbo ran earlier the same day. Every run finished 10
iterations with 0 NaN.

| Tree | Image | Primus-Turbo | Dense attention | Experts | ms/iter | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dc23c84c | tas-20261019 | the image's | TE | Triton | 854.3, 854.8 | 632.6, 632.2 | 237.8 GB | 10.01467, 10.01467 |
| c7034e33 | tas-20261019 | the image's | TE | FlyDSL | 719.0, 718.5 | 751.6, 752.2 | 237.9 GB | 10.01456, 10.01456 |
| c7034e33 | tas-20261019 | ff4898e4 (`TURBO_DIR`) | FlyDSL | FlyDSL | 532.7, 532.2 | 1014.6, 1015.4 | 230.2 GB | 10.01469, 10.01467 |
| c7034e33 | tas-20261019-turbo-4c74631 | the image's | FlyDSL | FlyDSL | 527.2, 527.5 | 1025.1, 1024.6 | 230.2 GB | 10.01470, 10.01487 |
| c7034e33 | tas-20261019-turbo-4c74631 | the image's | FlyDSL | Triton | 590.2 | 915.7 | 230.2 GB | 10.01473 |

- The 4c74631 image runs 1.0% faster than ff4898e4 through `TURBO_DIR` (527.4 against 532.5 ms) with
  the same memory; the losses agree to five digits, as between repeats with FlyDSL dense attention.
- Against dc23c84c, c7034e33 takes 37.7% less time per step, as on node A
  (824.0 against 513–515 ms). This node is 3.6–3.7% slower on both trees; compare runs on one node.
- FlyDSL experts are 10.6% faster than Triton's on 4c74631 (527.4 against 590.2 ms).
- The unit tests in Results on `dev/mi455x_v3` c19456f1, with `test_flydsl_grouped_gemm_patches.py`,
  pass on both images: 149 items.

## Baseline with the current defaults

The baseline (EP4, 8 layers, GBS 32) on the four GPUs of node B: the launcher's
defaults on d6c953a9 (the 4c74631 image, FlyDSL dense attention and experts, the hipBLASLt tuning
file, and the MSA kernel changes above) against those of dc23c84c (tas-20261019, TE dense attention,
Triton experts, hipBLASLt's own kernels). One run at a time, each started only when no other process
was on the GPUs: the two trees alternated, then the switches on d6c953a9, one run each. Every run
finished 10 iterations with 0 NaN.

| Tree | Switch | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- | --- |
| dc23c84c | none | 1574.8, 1576.0 | 20,807, 20,792 | 551.8, 551.4 | 280.1 GB | 8.19595, 8.19595 |
| d6c953a9 | none | 1026.5, 1021.6 | 31,923, 32,074 | 846.5, 850.5 | 274.8 GB | 8.19573, 8.19577 |
| d6c953a9 | `USE_TURBO_ATTENTION=False` (TE dense attention) | 1215.1 | 26,968 | 715.1 | 280.1 GB | 8.19595 |
| d6c953a9 | `TURBO_GROUPED_GEMM_BACKEND=default` (Triton experts) | 1099.1 | 29,814 | 790.6 | 274.8 GB | 8.19566 |
| d6c953a9 | `HIPBLASLT_TUNING_OVERRIDE_FILE=` (hipBLASLt's own kernels) | 1053.2 | 31,114 | 825.0 | 274.8 GB | 8.19565 |

- d6c953a9 takes 35.0% less time per step than dc23c84c (1024.1 against 1575.4 ms), 1.54 times the
  tokens/s, and 5.3 GB less memory per GPU.
- Against d6c953a9, TE dense attention costs 191.1 ms per step (18.7%) and the 5.3 GB, Triton experts
  75.1 ms (7.3%; the operator timing predicted about 80), and hipBLASLt's own kernels 29.2 ms (2.8%).
  The other 256 ms of the 551 ms is the MSA kernel changes (two tokens per dK/dV WMMA, two key tiles
  per WMMA, fewer launches), for which the one-GPU runs predicted up to about 240 ms.
- With TE's dense attention, d6c953a9's loss is within 1e-6 of dc23c84c's (8.195952 against
  8.195951). With FlyDSL's, whose dQ uses fp32 atomics, the losses differ in the fifth decimal
  between repeats.
- dc23c84c is 2.5% slower here than on node A (1575.4 against 1537.4 ms,
  Baseline); compare runs on one node.
- During the first run of each tree, short-lived processes of another user were on the GPUs; those
  runs are within 0.5% of the second ones.

Where the step goes: GPU kernel time of profiled iteration 7 (`PROFILE=True --profile_ranks
'[0,1,2,3]'`), in ms, the mean of the four ranks. Profiling makes the step 1207 ms instead of 1024 on
d6c953a9 and 1739 instead of 1575 on dc23c84c.

| Kernels | dc23c84c | d6c953a9 |
| --- | --- | --- |
| hipBLASLt GEMMs: dense layers, attention and indexer projections, shared experts, router, output layer | 324.4 | 279.2 |
| elementwise and reductions | 241.8 | 233.2 |
| expert grouped GEMM: Primus-Turbo Triton (dc23c84c), FlyDSL (d6c953a9) | 214.7 | 116.0 |
| FlyDSL MSA and indexer | 368.0 | 115.2 |
| RCCL collectives | 90.3 | 102.1 |
| copies and fills | 49.1 | 45.1 |
| optimizer: HIP Adam and the clipping l2norm | 33.4 | 33.5 |
| norm, RoPE | 29.5 | 29.3 |
| stream memory operations (`__amd_rocclr_batchMemOp`) | 24.5 | 21.5 |
| dense attention: TE's unfused softmax (dc23c84c), Primus-Turbo FlyDSL (d6c953a9) | 106.1 | 20.9 |
| dense attention: TE's score and value GEMMs (`bmm`, `baddbmm`) | 90.0 | – |
| MoE permute and router | 18.1 | 18.5 |
| cross entropy, the rest | 7.2 | 7.5 |
| total kernel time / GPU span | 1597.1 / 1738.7 | 1022.1 / 1206.6 |

- MSA and the indexer take 14.4 ms per micro-batch instead of 46.0, and the three dense attention
  layers 2.6 ms instead of 24.5.
- The hipBLASLt GEMMs outside dense attention take 45 ms less. Of the changes, only the tuning file
  touches them, and it saves 29 ms end to end.
- The rest of the kernel time changed little, so it is now a larger share: 108 ms of the elementwise
  time is still the 1025 fp32 `add_` kernels of Megatron's DDP gradient hook (see Baseline), 10.6% of
  the kernel time.
- The ranks differ by up to 5% in the expert GEMMs and up to 3% in MSA and the hipBLASLt GEMMs;
  routing is uniform. They differ more in RCCL time (75–115 ms on either tree), stream memory
  operations and idle time, which include waiting for the other ranks; the least RCCL time on any
  rank is 74.8 ms on both trees.
- In d6c953a9's trace the Primus-Turbo FlyDSL kernels have names: `k_flash_attn_fwd`,
  `k_dkdv_fused_sp_0`, `k_delta_bshd_0`, `k_dq_cvt_0` and `k_redsp_0` for dense attention, and
  `kernel_grouped_nt_0` and `kernel_grouped_variable_k_0` for the experts. Primus's MSA kernels are
  still all `k_fn_0`.

## tas-20261109 image

The launcher defaults to `amdprimus/amdprimus:tas-20261109`, whose Primus-Turbo adds the gfx1250 grouped
GEMM tuning for 512 rows per expert (Primus-Turbo PR #627), M3's expert shapes at EP4. The baseline (EP4, 8
layers, GBS 32) and M3.1-Flash at the same shape, on the four GPUs of node C (another 4x MI455X node), with
the launcher's defaults apart from the image, inside a container (`PRIMUS_LAUNCHER=direct`), one run at a
time. The tree is this branch with Primus `main` merged in, which brings `main` PR #1370: it makes the
`msa_indexer_loss` reporting work again, whose all-reduce over the data-parallel group without context
parallel creates one more RCCL communicator, about 8.6 GB more memory per GPU than in the sections above at
the same speed and loss. Every run finished 10 iterations with 0 NaN.

| Model | Image | MoE dispatch | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | tas-20261019-turbo-4c74631 | all-to-all | 1013.9, 1003.6, 1018.1 | 32,319, 32,649, 32,186 | 857.0, 865.7, 853.5 | 283.25 GB | 8.19562, 8.19571, 8.19569 |
| M3 | tas-20261109 | all-to-all | 988.8, 986.9 | 33,139, 33,204 | 878.8, 880.4 | 283.26 GB | 8.19580, 8.19570 |
| M3 | tas-20261109 | DeepEP | 946.1 | 34,634 | 918.4 | 273.27 GB | 8.19581 |
| M3.1-Flash | tas-20261019-turbo-4c74631 | all-to-all | 1095.0 | 29,924 | 790.3 | 284.91 GB | 8.89782 |
| M3.1-Flash | tas-20261109 | all-to-all | 1069.7, 1074.6 | 30,634, 30,494 | 809.0, 805.4 | 284.92 GB | 8.89782, 8.89789 |
| M3.1-Flash | tas-20261109 | DeepEP | 1027.7 | 31,885 | 842.1 | 273.40 GB | 8.89797 |

- tas-20261109 takes 2.4% less time per step than the 4c74631 image on M3 (means: 987.9 against 1011.9
  ms) and 2.1% on M3.1-Flash (1072.2 against 1095.0 ms); Primus-Turbo PR #627 measured 2.0% for M3. The
  losses differ as between repeats.
- DeepEP is `--use_turbo_deepep True --turbo_deepep_num_cu 64` (Primus-Turbo's FlyDSL DeepEP, `flydsl_v2`,
  on 64 CUs), which the launcher does not set. Against all-to-all on the same image it takes 4.2% less
  time per step on M3 (946.1 against 987.9 ms) and 4.1% on M3.1-Flash (1027.7 against 1072.2 ms), with
  10.0 and 11.5 GB less memory per GPU.

## MiniMax-M3.1-Flash

[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)'s text config is M3's with
three changes: MSA in every layer (`sparse_attention_freq` and `sparse_disable_index_value` all 1; the
first three layers keep their dense MLPs), `rope_theta` 1e7 instead of 5e6, and no MTP fields. The
model preset `primus/configs/models/megatron/minimax_m3.1_flash.yaml` extends `minimax_m3.yaml`, and
`examples/megatron/configs/MI455X/minimax_m3_1_flash-BF16-pretrain.yaml` extends the M3 experiment,
so the launcher runs it with `EXP` set (see Run). With no dense attention layer, `USE_TURBO_ATTENTION`
has nothing to act on, and the recomputed first layer is an MSA layer.

The baseline shape (EP4, 8 layers, GBS 32) on node B, the launcher's defaults,
the two models alternating one at a time on the four otherwise idle GPUs. Every run finished 10
iterations with 0 NaN. These ran before the preset took its current file name in a79087ef; after the
rename, one GPU gives the same loss and grad norm at every iteration.

| Model | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- |
| M3 | 1024.2, 1025.1 | 31,995, 31,966 | 848.4, 847.6 | 274.8 GB | 8.19576, 8.19572 |
| M3.1-Flash | 1110.4, 1101.6 | 29,512, 29,747 | 779.4, 785.6 | 276.5 GB | 8.89782, 8.89782 |

- M3.1-Flash takes 81 ms (7.9%) more per step and 1.7 GB more memory: each of its three extra MSA
  layers costs 3.4 ms per micro-batch more than FlyDSL dense attention. On one GPU (4 layers, GBS 8)
  it ran at 602.9 ms against M3's 527.4 (Primus-Turbo 4c74631 image), 3.1 ms per extra MSA layer and
  micro-batch.
- At sequence 4096 an MSA query attends 1504.5 keys against 2048 for dense causal attention, so MSA
  saves little work there, and its kernels and indexer cost more than FlyDSL's dense attention. At
  32k it would be 1924.5 keys against 16384; not measured.
- M3.1-Flash's loss is higher at iteration 10 (8.898 against 8.196): its first layers also attend
  only the blocks an untrained indexer selects. With mock data and 10 iterations this says nothing
  about the released model. Without the dQ atomics of FlyDSL dense attention, its two runs have the
  same loss to the last digit.
- M3 ran within 0.1% of Baseline with the current defaults (1024.7 against 1024.1 ms).

Where the step goes: GPU kernel time of profiled iteration 7, in ms, the mean of the four ranks; M3's
is from Baseline with the current defaults (d6c953a9, the same code). Profiling makes M3.1-Flash's
step 1301 ms instead of 1106.

| Kernels | M3 | M3.1-Flash |
| --- | --- | --- |
| FlyDSL MSA and indexer | 115.2 | 190.9 |
| Primus-Turbo FlyDSL dense attention | 20.9 | – |
| elementwise and reductions | 233.2 | 249.0 |
| copies and fills | 45.1 | 56.8 |
| hipBLASLt GEMMs | 279.2 | 281.8 |
| expert grouped GEMM (FlyDSL) | 116.0 | 116.5 |
| RCCL collectives and stream memory operations | 123.6 | 147.8 |
| the rest: optimizer, norm and RoPE, MoE permute and router, cross entropy | 88.8 | 89.5 |
| total kernel time / GPU span | 1022.1 / 1206.6 | 1132.2 / 1301.2 |

- MSA kernels take 2.9–3.0 ms per layer and micro-batch on either model, the recomputed first layer
  included, so the three extra MSA layers add 75.7 ms of kernels for the 20.9 ms of dense attention
  they replace. Elementwise kernels and copies add another 27.5 ms.
- By module on rank 0, attention takes 278.5 ms against M3's 196.1 (82 ms more, of which 55 ms is
  the attention kernels): 34–35 ms per MSA layer per step against 9 per dense attention layer.
- RCCL and stream memory time differ by rank as on M3 (RCCL 91–138 ms); they include waiting for the
  other ranks.

## MegaMoE and gradient accumulation fusion

From two expert-parallel ranks on, the launcher turns on Primus-Turbo's MegaMoE
(`--use_turbo_mega_moe True`, `docs/04-technical-guides/mega-moe.md`) and
`--gradient_accumulation_fusion True` with it:

- MegaMoE replaces Megatron's all-to-all dispatcher and the grouped GEMM in the MoE layers with FlyDSL
  kernels that move the tokens between the ranks themselves: dispatch + fc1, the activation, and fc2 +
  combine. It takes 2 to 8 expert-parallel ranks, BF16, and a Primus-Turbo with
  `primus_turbo/flydsl/mega/gfx1250/`; `USE_TURBO_MEGA_MOE=auto` checks the first and the last, so one
  GPU and older images run as before.
- With the fusion each weight-gradient GEMM adds into `main_grad` instead of a separate `+=`.
  MegaMoE's weight-gradient kernel accumulates, which the FlyDSL grouped GEMM's does only from
  Primus-Turbo 0.7.1 (Gradient accumulation fusion on one GPU), and `main_grad` is BF16 in the MI455X
  configs (Settings), so hipBLASLt keeps its BF16 kernels with beta 1.
  `GRADIENT_ACCUMULATION_FUSION=auto` follows MegaMoE;
  `TURBO_GROUPED_GEMM_BACKEND`, which MegaMoE does not use for the experts, then defaults to
  `default`, and naming FlyDSL there keeps the fusion off (that pair with MegaMoE was not run).

`MBS` stays 1 by default; the fastest setting measured adds `MBS=2` (see Run).

M3.1-Flash and M3 at the baseline shape (EP4, 8 layers, GBS 32) on the four GPUs of a
fourth shared 4x MI455X node, image tas-20261109 and its Primus-Turbo, inside a container, one run at
a time on the four otherwise idle GPUs. "Before" is 81e2ed8e0, the tree before this section, with the
launcher's defaults of the time (all-to-all dispatch, FlyDSL grouped GEMM, no fusion). Every run
finished 10 iterations with 0 NaN.

| Model | Tree | MBS | MoE layers | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3.1-Flash | before | 1 | all-to-all, FlyDSL grouped GEMM | 734.4, 733.2 | 44,618, 44,691 | 1178.4, 1180.3 | 199.72 GB | 8.89776, 8.89776 |
| M3.1-Flash | before | 2 | all-to-all, FlyDSL grouped GEMM | 672.5 | 48,722 | 1286.8 | 210.11 GB | 8.85600 |
| M3.1-Flash | this | 1 | `USE_TURBO_MEGA_MOE=False GRADIENT_ACCUMULATION_FUSION=False` | 732.5 | 44,734 | 1181.5 | 199.72 GB | 8.89776 |
| M3.1-Flash | this | 1 | MegaMoE and fusion (the default) | 667.5 | 49,094 | 1296.6 | 193.67 GB | 8.89757 |
| M3.1-Flash | this | 2 | MegaMoE and fusion (the default) | 619.9, 620.1 | 52,864, 52,844 | 1396.1, 1395.6 | 199.50 GB | 8.85583, 8.85585 |
| M3.1-Flash | this | 2 | MegaMoE, fusion and `moe_router_triton_gemm` (now the yaml default) | 601.8, 603.4 | 54,453, 54,306 | 1438.1, 1434.3 | 199.50 GB | 8.85597, 8.85573 |
| M3.1-Flash | this | 2 | the yaml defaults alone (1bb730cb5, no flag on the command line) | 603.2 | 54,319 | 1434.5 | 199.50 GB | 8.85600 |
| M3.1-Flash | this | 2 | MegaMoE and fusion, both overlaps (`overlap_grad_reduce`, `overlap_param_gather`) | 667.9 | 49,060 | 1295.7 | 200.52 GB | 8.85585 |
| M3.1-Flash | this | 1 | `USE_TURBO_MEGA_MOE=False GRADIENT_ACCUMULATION_FUSION=False`, router Triton GEMM | 720.6 | 45,470 | 1200.9 | 199.72 GB | 8.89765 |
| M3 | before | 1 | all-to-all, FlyDSL grouped GEMM | 738.0 | 44,404 | 1177.4 | 199.82 GB | 8.19548 |
| M3 | this | 1 | MegaMoE and fusion (the default) | 671.8 | 48,776 | 1293.4 | 193.70 GB | 8.19543 |

- MegaMoE and the fusion take 9.1% off the step at MBS 1 (667.5 against 734.4 ms, with 6 GB less
  memory) and 7.8% at MBS 2 (619.9 against 672.5 ms, 10.6 GB less); M3 gains 9.0% (671.8 against
  738.0 ms). At MBS 2 with them the step is 15.6% under the MBS 1 step before: 18.5% more tokens/s
  per GPU in the same memory.
- With both switched off this tree repeats the tree before it: the same loss and grad norm at
  iteration 10 (8.897763, 6.864), at 732.5 ms.
- MegaMoE's loss differs from all-to-all's in the fourth decimal, and its runs differ from each other
  as much: the MBS 2 rows end at 8.85573 to 8.85597.
- `moe_router_triton_gemm` (the FP32 router GEMMs on Primus's Triton kernels, as in the DeepSeek-V3
  recipe) is now in the MI455X MiniMax-M3 yaml, and so in the M3.1-Flash yaml that extends it. On
  the MBS 2 default it takes 602.6 ms against 620.0 (two runs each, -2.8%; 603.2 ms when the yaml alone sets it). With MegaMoE and the
  fusion off, it changes the loss in the fifth decimal (8.897654 against 8.897763) and takes 720.6
  against 732.5 ms at MBS 1. It was measured on M3.1-Flash only.
- Two expert-parallel ranks (EP2, 2 GPUs, 4 layers, GBS 16, MBS 1, the baseline shape at half the
  ranks): 352.5 ms with MegaMoE and the fusion (92,969 tokens/s/GPU, 130.6 GB) against 370.7 ms
  before (88,401 tokens/s/GPU, 133.4 GB), -4.9%. The lm loss at iteration 10 is 9.964003 against
  9.963620.

Where the step goes on M3.1-Flash: GPU kernel time of profiled iteration 7 on all four ranks, in ms,
the mean of the ranks. Profiling makes the three steps 988, 727 and 661 ms.

| Kernels | before, MBS 1 | before, MBS 2 | MegaMoE and fusion, MBS 2 |
| --- | --- | --- | --- |
| MSA kernels, q/k norm and RoPE, indexer | 91.6 | 89.5 | 85.2 |
| hipBLASLt GEMMs | 287.7 | 306.9 | 315.1 |
| expert GEMMs: FlyDSL grouped GEMM, or MegaMoE's dispatch + fc1, activation and fc2 + combine kernels | 90.1 | 111.5 | 143.6 |
| router, permute and sort, MegaMoE's dispatch prologue | 79.1 | 37.0 | 19.9 |
| RCCL all-to-all of the MoE layers | 100.7 | 55.3 | – |
| RCCL gradient reduce-scatter and parameter all-gather | 16.8 | 16.5 | 16.4 |
| gradient `+=` into `main_grad` | 42.7 | 22.9 | 0.5 |
| the rest: optimizer, cross entropy, norms, embedding | 52.6 | 48.6 | 48.2 |
| total kernel time | 761.2 | 688.1 | 628.9 |
| kernel launches | 14,565 | 6,173 | 4,753 |

- Under the MoE layers' experts (GEMMs, dispatch and combine, all-to-all, permute) the kernel time
  goes from 254.3 ms to 193.7 with MBS 2 and to 153.4 with MegaMoE. MegaMoE's GEMM kernels include the
  transfer between the ranks and the wait for the other ranks, so their 143.6 ms is not GEMM time
  alone: 222.7 TFLOP in them is 1551 TFLOP/s, against 2472 for the FlyDSL grouped GEMM alone at MBS 1
  and 1996 at MBS 2.
- The fusion removes the `+=` kernels (22.9 ms at MBS 2) for 5 ms more in hipBLASLt's backward GEMMs
  (203.8 against 198.6 ms).
- MBS 2 halves the launches and the all-to-all time. Its hipBLASLt forward GEMMs are slower, 2087
  TFLOP/s against 2597 at MBS 1 (about 20 ms a step): the tuning file (hipBLASLt tuning) holds the
  shapes of a 4096-token micro-batch only, so the 8192-token GEMMs run hipBLASLt's own choice. Not
  tuned here.
- The MSA kernels (forward, dK/dV, dQ) take 63.4 ms for 38.8 TFLOP, 612 TFLOP/s, as before.

**Gradient reduce overlap.** With `--overlap_grad_reduce True`, MegaMoE used to stop the training on
gfx1250 within the first steps, all four GPUs busy and no progress: a rank whose reduce-scatter kernel
and MegaMoE backward kernel had started in the opposite order to its peers' waited for them and they
for it. Each MegaMoE backward stage now first finishes the reduce-scatters issued before it
(`megatron.turbo.mega_moe_grad_reduce_order`, `turbo_mega_moe_ordered_grad_reduce`, on by default on
gfx1250; see the guide above). With it, `--overlap_grad_reduce True --overlap_param_gather True` ran
M3.1-Flash at 752.6 ms at MBS 1 for 10 iterations (loss 8.89763), against 667.5 ms without them, and
667.9 ms at MBS 2, against 620.0. The yaml keeps both off. The runs of the overlap rows were
run with a debug patch in the container that makes MegaMoE's cross-rank flag wait give up after one
timeout (500 M cycles) instead of spinning forever, so a hang could not hold the GPUs; a give-up would
void the run. No wait gave up in these runs (no timeout message in the logs).

## Gradient accumulation fusion on one GPU

One GPU has no MegaMoE, so the experts' weight gradients come from Primus-Turbo's FlyDSL grouped GEMM
(`bf16:flydsl`). From Primus-Turbo 0.7.1 its variable-K weight-gradient kernel adds into a BF16 `out`
(`grouped_gemm_bf16_variable_k_accum_supported` takes `out_dtype`), and Primus hands it the expert
`main_grad` where that gate admits it (`_flydsl_bf16_wgrad_can_accumulate`); elsewhere the experts keep
DDP's separate `+=`. `GRADIENT_ACCUMULATION_FUSION=auto` is on for one GPU when the experts run on
that grouped GEMM; with an older Primus-Turbo, such as the default image's, the fusion stays off and
`--gradient_accumulation_fusion True` with FlyDSL still stops before training.

M3.1-Flash, image tas-20261201 (Primus-Turbo 0.7.1) with `PRIMUS_SKIP_PIP=1` (its requirements step
otherwise replaces the image's ROCm torch with a PyPI build), one GPU, 6 layers (three dense, three MoE),
MBS 2, GBS 8, the launcher's other defaults. ms/iter is the mean of the last 8 of 12 iterations; the
settings alternated, one run at a time, three runs each.

| Setting | ms/iter | Memory | lm loss, iteration 12 |
| --- | --- | --- | --- |
| `GRADIENT_ACCUMULATION_FUSION=False` | 449.7, 448.4, 448.7 | 301.3 GB | 9.404860 in all three |
| the default with this image (fusion on, the experts too) | 432.8, 432.8, 434.1 | 302.5 GB | 9.404891 in all three |

- The fusion takes 15.7 ms (3.5%) off the step for 1.2 GB more memory.
- For the experts, fusing the accumulation into the kernel replaces an overwriting weight-gradient
  GEMM plus a `+=` over all 128 experts' weights. The rest is the dense layers' and the output layer's.
- Each setting repeats its loss to the last digit. The fused accumulation rounds once instead of
  twice, so the loss moves in the fifth decimal.
- The variable-K kernel's tile pick for these shapes is not the fastest for a BF16 `out`: with
  `(128, 256, 64, 2, 2, 3)` the step ran at 430.7, 429.7 and 429.4 ms in the same alternation, the same
  loss to the last digit. It is a Primus-Turbo change, not made here.

## EP4 with the MBS 2 tuning rows, the norm switch and the dK/dV paths

The changes that the sections above measure on one GPU, at the baseline shape (EP4, 8 layers, GBS 32)
on the four GPUs of node A: the 43 tuning rows added to the 45 (hipBLASLt tuning),
`use_turbo_norm_te_linear` in the M3 yaml (Turbo RMSNorm in front of the QKV and dense fc1 GEMMs), and
the MSA paths `msa_dkdv_direct_lse`, `msa_dkdv_k_in_regs` and `msa_index_tile_major`. Image
tas-20261201 (Primus-Turbo 0.7.1) with `PRIMUS_SKIP_PIP=1`, inside a container, the launcher's
defaults (MegaMoE, the fusion and `moe_router_triton_gemm` on both trees), one run at a time on the
four otherwise idle GPUs, the trees alternating. "Before" is 46c6f66ab, the tree before these changes;
"this" is that tree with them. ms/iter is the mean of iterations 3–10. Every run finished its 10 iterations with
0 NaN.

| Model | MBS | Tree | ms/iter | Tokens/s/GPU | TFLOP/s/GPU | Memory/GPU | lm loss, iteration 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M3.1-Flash | 2 | before | 623.0, 624.5, 627.4 | 52,596, 52,474, 52,235 | 1389.1, 1385.8, 1379.5 | 199.53 GB | 8.855727 in all three |
| M3.1-Flash | 2 | this, with the 45 rows (`HIPBLASLT_TUNING_OVERRIDE_FILE`) | 621.4, 620.9 | 52,739, 52,780 | 1392.8, 1393.9 | 199.53, 199.37 GB | 8.855727 in both |
| M3.1-Flash | 2 | this | 580.2, 581.8, 580.8 | 56,473, 56,324, 56,416 | 1491.5, 1487.5, 1490.0 | 199.41, 199.38, 199.38 GB | 8.855812 in all three |
| M3.1-Flash | 1 | before | 666.1, 665.4 | 49,194, 49,249 | 1299.2, 1300.7 | 193.73, 193.71 GB | 8.897882 in both |
| M3.1-Flash | 1 | this | 666.9, 662.0 | 49,147, 49,501 | 1298.0, 1307.3 | 193.71 GB | 8.897882 in both |
| M3 | 2 | before | 631.6, 631.0, 632.6 | 51,883, 51,928, 51,804 | 1375.8, 1377.0, 1373.7 | 199.82 GB | 8.141586, 8.141558, 8.141696 |
| M3 | 2 | this, with the 45 rows | 619.9, 617.4 | 52,867, 53,080 | 1401.8, 1407.5 | 199.82 GB | 8.141760, 8.141736 |
| M3 | 2 | this, `--use_turbo_norm_te_linear False` | 592.0, 591.5 | 55,351, 55,401 | 1467.7, 1469.1 | 199.83 GB | 8.141604, 8.141615 |
| M3 | 2 | this | 582.9, 580.6, 583.1 | 56,218, 56,434, 56,206 | 1490.7, 1496.4, 1490.4 | 199.82 GB | 8.141839, 8.141950, 8.141864 |

- M3.1-Flash at MBS 2: 580.9 against 625.0 ms, 7.0% off the step and 7.6% more tokens/s per GPU in the
  same memory. The 43 rows take 40.2 ms of it (621.1 against 580.9 ms), the three MSA paths 3.8 ms.
- With the 45 rows this tree repeats the tree before it: the same lm loss, indexer loss and grad norm
  to the last printed digit at each of the 10 iterations. So the three MSA paths change no bit end to
  end. Rank 0 logs each of them as bit-identical to the path it replaces in every run, and the profiles
  below show the new kernels on all four ranks.
- The 43 rows move the lm loss by at most 2.3e-5 (relative) within the 10 iterations. Over 50
  iterations (629.9 against 587.9 ms for iterations 3–50, one run each) the two trees differ by at
  most 4.1e-4 and end at 0.329061 and 0.329063.
- At MBS 1 the rows change neither the time nor a bit of the loss, as on one GPU.
- M3 at MBS 2: 582.2 against 631.7 ms, 7.8%. The rows take 36.4 ms (618.6 against 582.2 ms) and
  `use_turbo_norm_te_linear` 9.5 ms (591.8 against 582.2 ms), 1.6% against the 9.8% of one GPU. Without
  the switch TE's normalization kernels take 17.8 ms of a profiled step here (132 calls;
  `rmsnorm_bwd_general_kernel` 0.26 ms per call, against 1.55 ms in the one-GPU profile), with it
  Primus-Turbo's take 4.9 ms for the same 11 norms. Why that kernel is six times slower per call in
  the one-GPU run was not looked into.
- M3's runs differ from each other in the fifth decimal (the dQ atomics of FlyDSL dense attention).
  Without the switch its loss stays in the range of the tree before; the switch moves it by about
  2.5e-4 at iteration 10.
- On both trees the step grows by about 1% over the first 15 iterations and then stays: the median of
  iterations 21–50 is 630.5 ms before and 587.7 ms with this tree.
- These numbers are not comparable with MegaMoE and gradient accumulation fusion's 602.6 ms: another
  node and image tas-20261109. The tree before, with the same defaults, takes 625.0 ms on node A with
  tas-20261201; how much of the difference is the node and how much the image was not measured.

Where the step goes: GPU kernel time of profiled iteration 7 on all four ranks, in ms, the mean of
the ranks, at MBS 2. Profiling makes the three steps 664, 626 and 622 ms.

| Kernels | M3.1-Flash, before | M3.1-Flash, this | M3, this |
| --- | --- | --- | --- |
| MSA kernels, q/k norm and RoPE, indexer, projection norms | 90.5 | 84.4 | 53.1 |
| of which the dK/dV kernel | 41.9 | 35.7 | 22.6 |
| Primus-Turbo FlyDSL dense attention with its q/k norm, RoPE and projection norms | – | – | 31.8 |
| hipBLASLt GEMMs | 287.0 | 250.0 | 249.0 |
| MegaMoE's dispatch + fc1, activation and fc2 + combine kernels | 153.6 | 151.6 | 151.0 |
| router, MegaMoE's dispatch prologue and copies | 25.7 | 24.9 | 25.4 |
| RCCL gradient reduce-scatter and parameter all-gather | 16.1 | 16.3 | 16.3 |
| the rest: optimizer, cross entropy, norms, embedding | 46.1 | 46.0 | 46.3 |
| total kernel time | 618.9 | 573.2 | 573.0 |
| kernel launches | 4,733 | 4,733 | 4,490 |

- The rows take 37.0 ms off hipBLASLt's GEMMs. Output layer, attention projections, dense FFN and
  shared expert (599 TFLOP a step) go from 2164 to 2440 TFLOP/s: forward 2280 to 2801, backward 2110
  to 2292. The indexer projections take 4.3 ms instead of 10.0.
- The dK/dV kernel takes 1.12 ms per layer call instead of 1.31 (14.7% less; on one GPU 0.91 against
  1.06 ms). The MSA kernels (forward, dK/dV, dQ) take 63.9 ms for 38.8 TFLOP, 606 TFLOP/s, against
  70.0 ms before. The indexer's scoring kernel is 1.09 against 1.13 ms a step at this sequence length.
- MegaMoE's kernels, the router, RCCL and the optimizer do not change. The GPUs are idle for 54 ms of
  the profiled step, against 47 ms before.

## MXFP8 on M3.1-Flash

`examples/megatron/configs/MI455X/minimax_m3_1_flash-MXFP8-pretrain.yaml` is the BF16 M3.1-Flash
experiment with `fp8: e4m3`, `fp8_recipe: mxfp8`, `use_turbo_gemm: true` and
`turbo_grouped_gemm_without_padding: true` (see Run). MXFP8 is E4M3 data with one E8M0 scale per 32
values. Primus-Turbo quantizes the inputs and weights of the linears and runs them on its gfx1250
MXFP8 GEMMs. Transformer Engine's MXFP8 does not run on gfx1250, so its FP8 autocast stays off and
the rest of the model is BF16:

- MXFP8: the attention, dense-MLP and shared-expert linears, and the routed experts on the grouped
  GEMM (one GPU, or MegaMoE off).
- BF16: the indexer's two projections, the LM head, the embedding, the router, the norms and the MSA
  kernels, and under MegaMoE (EP 2 to 8) the routed experts too. `turbo_mega_moe_precision: mxfp8`
  needs a Primus-Turbo whose gfx1250 MXFP8 MegaMoE computes this model's `swigluoai` activation; the
  images used here have none.
- The indexer's projections pick the blocks each query reads, so their error changes the selection
  instead of perturbing a value, and at their width (512 and 128 outputs) quantizing the input costs
  more than the GEMM saves. In this recipe on gfx1250 they stay Transformer Engine's linear, as in
  the BF16 run. Their input is detached, and TE's backward leaves out the input-gradient GEMM that
  Primus-Turbo's linear computes anyway.
- The dense and shared-expert MLPs keep the `fused_clamped_geglu` kernel of the BF16 run: with TE's
  autocast off, `linear_fc1` hands the activation a BF16 tensor.

The experiment needs a Primus-Turbo with the gfx1250 MXFP8 GEMMs. The tas-20261201 and tas-20261208
images have one; the default image was not run.

One GPU, image tas-20261208 (Primus-Turbo 0.7.1.dev70) with `PRIMUS_SKIP_PIP=1`, 4 layers, GBS 8,
mock data, the launcher's other defaults, 30 iterations. ms/iter is the mean of the last 8; the two
precisions alternated, one run at a time.

| MBS | Precision | ms/iter | Tokens/s/GPU | Memory | lm loss, iteration 30 |
| --- | --- | --- | --- | --- | --- |
| 2 | BF16 | 289.3, 289.9 | 113,252, 113,027 | 159.4 GB | 4.531038 in both |
| 2 | MXFP8 | 235.0, 234.9 | 139,468, 139,505 | 206.2 GB | 4.617343 in both |
| 1 | BF16 | 330.4 | 99,184 | 156.5 GB | 4.536699 |
| 1 | MXFP8 | 277.5 | 118,094 | 203.0 GB | 4.623917 |

- MXFP8 takes 54.7 ms (18.9%) off the step at MBS 2 and 52.9 ms (16.0%) at MBS 1: 23.3% and 19.1%
  more tokens/s, for 46.8 and 46.5 GB more memory.
- Each precision repeats its loss to the last digit. After 30 iterations of mock data MXFP8's loss is
  0.086 above BF16's; the convergence runs below compare the two on real data.
- With Megatron's eager activation in the dense and shared-expert MLPs and the indexer's projections
  in MXFP8, the MBS 2 step takes 249.8, 249.2 ms and 211.3 GB. The fused activation alone makes it
  236.5, 236.8 ms and 206.3 GB, with the loss unchanged to the last digit (4.619335).
- With the indexer's projections in BF16 on Primus-Turbo's linear, the MBS 2 step takes 236.9,
  236.7 ms and 210.8 GB, and 278.9 ms at MBS 1, with the losses of the table: of their 4.0 ms a
  step there, 1.9 ms are the input-gradient GEMMs. On TE's linear they take 2.0 ms, as in the BF16
  run (2.1 ms); in MXFP8 they took 3.6 ms with their quantization.

Where the step goes: GPU kernel time of one profiled iteration at MBS 2, in ms. The unprofiled
iterations of the two profiling runs took 286 and 231 ms. BF16's profile is a day older, on the same
image and on this tree before the two MXFP8 changes above, which a BF16 run does not take.

| Kernels | BF16 | MXFP8 |
| --- | --- | --- |
| hipBLASLt GEMMs | 176.1 | 82.8 |
| Primus-Turbo MXFP8 dense GEMMs | – | 36.1 |
| expert grouped GEMM (FlyDSL) | 26.9 | 19.9 |
| MXFP8 quantization | – | 6.4 |
| torch elementwise kernels, copies and fills | 8.2 | 7.9 |
| FlyDSL MSA and indexer | 32.5 | 31.1 |
| optimizer | 17.8 | 17.6 |
| the other Primus-Turbo and TE kernels | 17.6 | 17.1 |
| total kernel time | 279.1 | 219.0 |

- The 82.8 ms left on hipBLASLt are the LM head's three GEMMs (80.8 ms) and the indexer's
  projections (2.0 ms). The other linears' 90.0 ms become 36.1 ms of MXFP8 GEMMs.
- The experts' forward and input-gradient GEMMs take 5.5 ms instead of 12.3. Their weight-gradient
  GEMM, which accumulates into the BF16 `main_grad`, takes 14.3 ms instead of 14.6.
- Quantization costs 6.4 ms in 162 launches; the torch kernels are BF16's 822 launches. The GPU is
  idle for 31.7 ms of the profiled step against 19.2.

Convergence on real data: fineweb-edu tokenized with the model's tokenizer, real routing, learning
rate 1.5e-4 with warmup and cosine decay, gradient clipping 1.0, 1500 iterations, 4 layers, MBS 2,
GBS 8, validation over 16 iterations. The second BF16 run has gradient accumulation fusion off: the
same model and data on different arithmetic, the spread MXFP8's difference is judged against.

| Validation loss at iteration | 500 | 1000 | 1500 |
| --- | --- | --- | --- |
| BF16 | 5.4508 | 4.8357 | 4.5901 |
| MXFP8 | 5.4478 | 4.8252 | 4.6040 |
| BF16, gradient accumulation fusion off | 5.4288 | 4.8013 | 4.5705 |

- MXFP8 ends 0.014 above BF16, and the two BF16 runs end 0.020 apart.
- The MXFP8 run had the indexer's BF16 projections on Primus-Turbo's linear. On TE's linear the
  30-iteration losses of the table above are the same to the last digit, so it was not repeated.
- With the indexer's projections in MXFP8 and Megatron's eager activation, on the kernels of PR
  #1619 before its merge and image tas-20261201, MXFP8 read 5.4486, 4.8300 and 4.6054, and the two
  BF16 runs 4.5900 and 4.5704 at iteration 1500.
- On more than one GPU the launcher turns MegaMoE on, so this experiment runs the linears in MXFP8
  and the routed experts in BF16. HIP Adam on M3.1-Flash has EP4 runs of it on mock data; no
  convergence run was made there.

## HIP Adam on M3.1-Flash

`minimax_m3_1_flash-BF16-pretrain.yaml` has an `env:` block, which the MXFP8 experiment inherits,
with `PRIMUS_FUSED_ADAM_CLIP`, `PRIMUS_FUSED_ADAM_MCORE_MASTER`, `PRIMUS_FUSED_ADAM_BF16_GRAD`,
`PRIMUS_FUSED_ADAM_BF16_WRITEBACK` and `PRIMUS_STATIC_BF16_LOSS_SCALE_CPU` at `1`: Primus's HIP Adam
as the Kimi K3.1 Pro MI455X config runs it, without that config's expert gradient scale and with the
loss scale kept on the host, which that config does not set
(`docs/03-configuration-reference/environment-variables.md` describes the switches). The Adam kernel
applies the gradient-clip coefficient, reads the BF16 gradient shards and writes the BF16
parameters, so the step has no clip pass over the gradients, no host sync for the norm and no
parameter copy. The block replaces values set in the shell; `PRIMUS_FUSED_ADAM_CLIP: "0"` in the
file runs TE's Adam with Megatron's clip again. In the MXFP8 experiment the patch
`megatron.optimizer.precision_aware_turbo_mxfp8` leaves the master weights to TE, as in a BF16 run;
with `PRIMUS_FUSED_ADAM_MCORE_MASTER` the HIP Adam's patch, which is applied after it, puts
Megatron's FP32 master shards back, so both experiments step the same kind of master weights.

One GPU, image tas-20261208 with `PRIMUS_SKIP_PIP=1`, 4 layers, GBS 8, MBS 2, mock data, the
launcher's other defaults, 50 iterations. ms/iter is the mean of the last 8. Three runs without the
block and three with it, alternating, one run at a time.

| Precision | Adam | ms/iter | Memory | lm loss, iteration 50 |
| --- | --- | --- | --- | --- |
| BF16 | TE's, Megatron's clip | 291.4, 291.2, 291.2 | 159.4 GB | 1.063464 in all three |
| BF16 | HIP Adam | 287.9, 287.6, 287.3 | 179.7 GB | 1.063310 in all three |
| MXFP8 | TE's, Megatron's clip | 236.0, 235.3, 235.8 | 206.2 GB | 1.091456, 1.091456, 1.090415 |
| MXFP8 | HIP Adam | 231.9, 232.4, 231.9 | 229.6 GB | 1.090904 in all three |

- The HIP Adam takes 3.7 ms (1.3%) off the BF16 step and 3.6 ms (1.5%) off the MXFP8 step.
- It needs 20.3 GB more in BF16: `PRIMUS_FUSED_ADAM_MCORE_MASTER` keeps an FP32 master shard where
  TE keeps a 16-bit remainder, 2 bytes more for each of the 10.9 B parameters. That is 21.8e9
  bytes, the 20.3 GB of the log, whose GB are 2^30 bytes. MXFP8 needs 23.4 GB more; the other
  3.1 GB were not traced.
- The loss at iteration 50 moves by 0.01% in BF16 and 0.05% in MXFP8. No convergence run was made.
  Megatron logs no grad norm.
- The third MXFP8 run without the block left the loss sequence of the other two at iteration 3; the
  cause is not known.
- Not run on real data.

Four GPUs, the same image, measured the same way: 8 layers, EP4 on MegaMoE with BF16 experts, MBS 2,
GBS 32 (32,768 tokens per GPU and step), mock data, 50 iterations. `dev/mi455x_v10` without the block
against this tree with it, alternating; the BF16 side with the block ran once.

| Precision | Adam | ms/iter | Tokens/s/GPU | Memory/GPU | lm loss, iteration 50 |
| --- | --- | --- | --- | --- | --- |
| MXFP8 | TE's, Megatron's clip | 499.2, 498.2, 500.7 | 65,620 | 204.6 GB | 0.3389699 in all three |
| MXFP8 | HIP Adam | 495.2, 497.7, 495.9 | 66,030 | 224.8 GB | 0.3392088 in all three |
| BF16 | TE's, Megatron's clip | 592.1, 590.9, 589.6 | 55,460 | 199.8 GB | 0.3290630, 0.3290630, 0.3290713 |
| BF16 | HIP Adam | 585.6 | 55,960 | 218.6 GB | 0.3290723 |

- The HIP Adam takes 3.1 ms (0.6%) off the MXFP8 step and 5.3 ms (0.9%) off the BF16 step, the
  latter from its one run. The three runs of either MXFP8 side spread over 2.5 ms, so that gain is
  near the run-to-run spread.
- It needs 20.2 GB more per GPU in MXFP8 and 18.8 GB in BF16. Memory is that of the one rank the
  log prints.
- 0 NaN iterations. The loss at iteration 50 moves by 0.07% in MXFP8 and 0.003% in BF16.
  `PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE`, which the Kimi K3.1 Pro config adds for its
  expert-parallel ranks, is not set.
- The third BF16 run without the block left the loss sequence of the other two at iteration 20; the
  cause is not known.
- With the MegaMoE experts in MXFP8 too (`--turbo_mega_moe_precision mxfp8`, on the branch of
  Primus-Turbo PR #840), two runs with the block took 428.3 and 428.6 ms/iter (76,480
  tokens/s/GPU) and 244.6 GB, with 0 NaN iterations and one loss sequence. They were not alternated
  with runs without the block.
- Not run at GPU counts other than 1 and 4.

## How the defaults were chosen

On the older bases dad0a081 and a624bb95 (Megatron-LM d3528a21), one GPU unless noted, with TE's
FusedAdam and the NaN check on unless noted, on node A. Every run finished with
0 NaN.

**Optimizer.** Megatron's step reads and writes the FP32 gradients and parameters (10.9 B on the
1-GPU proxy) several times: a norm over every gradient for the NaN check, the 1/DP gradient scale,
the clipping l2norm, the clip scale, Adam, and the BF16 parameter copy. At EP4 with 8 layers, these
passes, the gradient accumulation and zeroing took about 77 of the 281 ms of kernel time.
Cumulative, on a624bb95:

| Change | ms/iter |
| --- | --- |
| none: TE FusedAdam, NaN check on | 156.0 |
| `check_for_nan_in_loss_and_grad: false` | 150.6 |
| `PRIMUS_FUSED_ADAM_CLIP=1` | 140.2 |
| `PRIMUS_FUSED_ADAM_BF16_WRITEBACK=1`, `PRIMUS_STATIC_BF16_LOSS_SCALE_CPU=1` (the defaults) | 133.8 |

EP2 went from 138.2 to 126.8 ms. Iteration-10 losses moved from 10.98863 to 10.98864 on one GPU and
from 10.31213 to 10.31194 on EP2, because the clip coefficient is computed in FP32 on the device
rather than in Python. Profiled, Adam is one 27.6 ms kernel for both parameter groups and the
clipping l2norm 2.7 ms; the scale passes, the NaN-check norm and the parameter copy are gone.

**Training settings** (TE's grouped GEMM for the first two):

- `manual_gc_interval`. Megatron's `manual_gc` with interval 1 calls `gc.collect()` every step. With
  about 583,000 tracked Python objects after startup that takes about 280 ms, more than the step, and
  frees nothing. Interval 1 to 100: 463.9 to 183.6 ms on one GPU, 545.1 to 150.7 ms on EP2. The yaml
  uses 100. The MI355X M3 yamls use 1; their effect there was not measured.
- `overlap_grad_reduce` and `overlap_param_gather` on to off: 183.6 to 167.4 ms on one GPU, 150.7 to
  142.6 ms on EP2. The yaml turns them off. On the EP4 baseline they are about 1% slower (Baseline).
- `gradient_accumulation_fusion: true`: 183.6 to 209.8 ms with TE's grouped GEMM (overlap on), 158.2
  to 184.3 ms with Primus-Turbo's. The fusion is not what costs; the fp32 output is. With it, each
  dense weight gradient is a bf16 x bf16 GEMM written straight into the fp32 `main_grad` with beta 1.
  For that hipBLASLt on gfx1250 picks a `BSS` MT256x128x64 kernel: 35.4 ms a step, in place of about
  9.6 ms of the bf16-output kernels. The Triton expert weight-gradient GEMM goes from 7.0 to 16.5 ms
  with its fp32 accumulate epilogue. The fp32 `+=` it saves is 8.6 ms (profiled iteration 7, 163.9
  to 191.9 ms). Into a bf16 `main_grad` (`--main_grads_dtype bf16`, see Switches on one GPU)
  hipBLASLt keeps the same bf16 kernels (+0.6 ms for beta 1), the Triton GEMM adds 2.3 ms, the bf16
  `+=` saves 4.2 ms, and the step goes from 134.0 to 132.8 ms. The yaml leaves it off. Tuning
  hipBLASLt for the fp32-output shapes does not change that (hipBLASLt tuning).

**Expert grouped GEMM.** Primus-Turbo's grouped GEMM (Triton) against TE's (`USE_TURBO_GROUPED_GEMM=False`,
128 hipBLASLt launches per GEMM): 158.2 against 167.4 ms on one GPU, 139.0 against 142.6 ms on EP2,
and 337.4 against 368.8 ms on EP2 with 8 layers, losses within 0.001. It keeps a layer's experts in
one weight, which needs the `te_l2norm_large_tensor` patch (Known issues). At EP2,
`TURBO_GROUPED_GEMM_BACKEND=bf16:flydsl` ran at 136.3 ms, bit-identical to Triton over 10 iterations;
a standalone run at the EP2 shapes shows it does run the FlyDSL forward and weight-gradient kernels.

**MSA and indexer only**, at the proxy layer shape (S=4096, B=1, 64 query / 4 KV heads, top-16
blocks of 128, 4 index heads of dim 128). CUDA events, 5 iterations after 2 warmups, one GPU.
Eager backward is (forward+backward) minus a separately timed forward. Peak is allocator memory for
that call, not the training step's `hip mem usage`.

| Op | flydsl | eager |
| --- | --- | --- |
| attention forward | 1.26 ms, 0.36 GiB | 17.68 ms, 21.50 GiB |
| attention backward | 7.40 ms, 0.61 GiB | 20.30 ms, 24.89 GiB |
| indexer forward | 0.30 ms | 0.57 ms |
| indexer backward | 0.72 ms | 1.32 ms |

Attention forward+backward is 8.65 ms versus 37.98 ms. End to end, FlyDSL takes the step from 189.8 to
158.2 ms and saves 16 GB on the 4-layer proxy, where one of the four layers is MSA.

### Switches on one GPU

Each switch on top of the defaults of the time (TE FusedAdam, NaN check on), one GPU, 10 iterations.
The defaults ran at 157.7 ms again during this sweep, so differences under 1% are noise.

| Switch | ms/iter | Memory | lm loss, iteration 10 |
| --- | --- | --- | --- |
| none (defaults) | 158.2 | 241.5 GB | 10.989 |
| `--use_precision_aware_optimizer True --main_grads_dtype bf16 --exp_avg_dtype bf16 --exp_avg_sq_dtype bf16` | 134.0 | 159.5 GB | 10.989 |
| the same and `--gradient_accumulation_fusion True` | 132.8 | 161.9 GB | 10.989 |
| `--use_precision_aware_optimizer True --exp_avg_dtype bf16 --exp_avg_sq_dtype bf16` | 146.0 | 179.8 GB | 10.989 |
| `PRIMUS_RECOMPUTE_NUM_LAYERS=0` | 151.2 | 241.5 GB | 10.989 |
| `USE_TURBO_ATTENTION=True` | 151.3 | 233.8 GB | 10.989 |
| `--use_turbo_autotune True` | 155.8 | 241.5 GB | 10.989 |
| `--use_turbo_norm_te_linear True` | 157.1 | 241.5 GB | 10.989 |
| `--use_turbo_cross_entropy True` | 157.2 | 240.7 GB | 10.989 |
| `--use_turbo_gemm True` | 157.4 | 241.5 GB | 10.989 |
| `--moe_shared_expert_overlap True` | 159.0 | 241.8 GB | 11.002 |
| `--fp8 hybrid` (delayed scaling) | 164.8 | 244.6 GB | 11.389 |
| `USE_TURBO_GROUPED_GEMM=False` | 167.4 | 245.5 GB | 10.989 |
| `--fp8 hybrid --fp8_recipe tensorwise` | 168.4 | 248.3 GB | 11.024 |
| `--gradient_accumulation_fusion True` | 184.3 | 243.0 GB | 10.989 |
| `PRIMUS_MSA_BACKEND=eager` | 189.8 | 257.9 GB | 10.988 |

- The precision-aware optimizer keeps exact FP32 master weights, stored as the BF16 parameter plus a
  16-bit remainder (Megatron's `store_param_remainders`). That and BF16 Adam moments save 62 GB and
  12 ms; a BF16 `main_grad` saves another 20 GB and 12 ms. Profiled with all three, the time comes
  out of TE's Adam (27.8 to 18.7 ms), the gradient `+=` (10.4 to 5.0 ms), the parameter copy after
  the step (5.0 to 0.5 ms) and zeroing the gradient buffer. The losses agree over 10 iterations,
  which says nothing about convergence, and a BF16 `main_grad` also accumulates micro-batches and
  reduces across data-parallel ranks in BF16. Not the default.
- `PRIMUS_RECOMPUTE_NUM_LAYERS=0` does not move the peak on the 4-layer proxy: the recomputed layer
  is dense layer 1, whose activations at sequence 4096 are small next to the weights and optimizer.
- `USE_TURBO_ATTENTION=True` replaces TE's unfused softmax in the three dense layers.
- `--use_turbo_autotune` takes iteration 1 from 28 to 35 s.
- `--moe_shared_expert_overlap` has no dispatch to overlap with on one GPU.
- `--use_turbo_norm_te_linear True` was noise on those bases. With the tas-20261109 image's TE, the
  RMSNorm backward of TE's fused LayerNormLinear (`rmsnorm_bwd_general_kernel`) takes 0.9 ms per call
  at hidden 6144 against about 0.03 ms for Primus-Turbo's: 6.3 ms a step on the 4-layer M3.1-Flash
  proxy (four qkv and three dense fc1 input norms), so the M3.1-Flash experiment sets it. On M3 at
  MBS 2 it saves 32 ms a step and the M3 yaml sets it too (see Turbo RMSNorm in front of the QKV and
  dense fc1 GEMMs). A different norm kernel, so the loss is not bit-identical to TE's.
- FP8: with the default `delayed` recipe only TE's dense linears run FP8, and Primus-Turbo logs
  `Primus-Turbo FP8 delayed not work since Primus-Turbo not support delayed scaling`, so the experts
  stay BF16. With `tensorwise` that warning is gone and Primus-Turbo's FP8 path covers the experts too.
  Both are slower than BF16 here and start with a higher loss; neither was profiled.
- `MBS=2` ran at 230.0 ms for twice the tokens: 35,623 tokens/s against 25,887, at 248.5 GB.
- Combined, on a624bb95 (defaults 156.0 ms there): `USE_TURBO_ATTENTION=True`,
  `PRIMUS_RECOMPUTE_NUM_LAYERS=0` and `--use_turbo_autotune True` ran at 145.2 ms, 233.8 GB, loss
  10.989. Adding the precision-aware optimizer with BF16 `main_grad` and moments and
  `--gradient_accumulation_fusion True` gave 122.0 ms and 172.3 GB, loss 10.988.

Accepted, but they do nothing on this model (loss identical to the defaults):

- `--use_turbo_fused_qk_rmsnorm_rope True` (158.6 ms): the fused op takes full, non-interleaved RoPE
  only, and M3's `rotary_percent: 0.5` falls back to Megatron's path.
- `--use_turbo_mega_moe True` (158.5 ms): applies only at EP 2 to 8 (Known issues).
- `turbo_sync_free_moe_stage: 1`: sets `moe_use_fused_router_with_aux_score` and `moe_permute_fusion`,
  which the yaml already sets.

Do not run:

- `--turbo_fused_grouped_gemm True` and `--use_turbo_fused_act_with_probs True` assert
  `glu_linear_offset == 0`; M3's `swigluoai` uses 1.0. The second also rules out sync-free stage 3.
- `--gradient_accumulation_fusion True` with `TURBO_GROUPED_GEMM_BACKEND=bf16:flydsl` and a
  Primus-Turbo before 0.7.1, such as the default image's: the launcher stops; see Gradient
  accumulation fusion on one GPU.
- `--fp8 e4m3 --fp8_recipe blockwise` and `--fp8_recipe mxfp8` on their own stopped at TE's arch
  check when this was measured (`Device arch gfx94x or gfx95x is required for FP8 block scaling
  execution.`, `Device arch gfx95x or newer is required for MXFP8 execution.`). TE 2.19.0.dev0 leaves
  gfx1250 as a TODO until its GEMM is available. For MXFP8 use the MXFP8 experiment, which runs the
  linears on Primus-Turbo's GEMMs (see MXFP8 on M3.1-Flash).
- `--use_turbo_deepep True` and sync-free stages 2 and 3: Known issues.
- Primus-Turbo attention with its default backend: `invalid argument for fmha_bwd`, so the launcher
  always sets `PRIMUS_TURBO_ATTN_BACKEND`.
- `moe_use_legacy_grouped_gemm`, `PRIMUS_TP` above 1, context parallel, a dataloader attention mask,
  and a BF16 router: Known issues.
- `PRIMUS_TOTAL_LAYERS=8` on one GPU, where it does not fit. At EP2 it has 22.4 B parameters per GPU,
  about 380 GB of weights, gradients and Adam state before activations, and fills the device (337.4
  ms); recomputing all 8 layers was 14% slower and did not make room.

## Not yet measured

- Sequence 16384 and 32768. MSA's cost stays on the selected blocks; dense attention does not.
- Pipeline parallel. The launcher allows `PRIMUS_PP`, but no PP run has been done. Tensor parallel
  and context parallel are not implemented for MSA.
- EP8 and more than one node.
- MXFP8 on more than one GPU beyond the EP4 runs on mock data in HIP Adam on M3.1-Flash, and MXFP8
  experts in MegaMoE beyond the two runs there.
- DeepEP beyond one run per model at EP4 on 64 CUs (tas-20261109 image), and MegaMoE at EP8, where
  the launcher turns it on as well. At EP2 it is measured on 4 layers only (MegaMoE section).
- `moe_router_triton_gemm` on the 3-dense-layer M3 experiment, at EP4 and at EP2.
- A real dataset and real routing. These runs are mock data with uniform routing.
- The full 60-layer model. From the proxy's ~18 bytes/parameter (BF16 weights, FP32 gradients and
  Adam state), a training step at MBS 1, seq 4096 wants on the order of 40 MI455X GPUs (EP8 x PP5).
- The gfx950 MFMA kernels. This node cannot execute them.

## Known issues

- **TE l2norm and tensors of 2^31 elements.** TE's `multi_tensor_l2norm` reads out of bounds when it
  is given more than one tensor and one of them has 2^31 or more elements. Megatron's grad norm
  passes all gradients in one call, and the Primus-Turbo grouped GEMM keeps a layer's experts in one
  weight: fc1 is 128 x 6144 x 6144 = 4.8e9 elements on one GPU and 2.4e9 at EP2. Without a fix the
  first optimizer step faults (`HSA_STATUS_ERROR_MEMORY_FAULT` in `custom_multi_tensor_l2norm_kernel`),
  or, when the stray address happens to be mapped, training runs with a wrong grad norm (11.365
  instead of 11.406 at iteration 1). The `megatron.optimizer.te_l2norm_large_tensor` patch
  (`primus/backends/megatron/patches/te_patches/l2norm_large_tensor_patches.py`) splits such tensors
  into views of 2^30 elements for the norm. TE's Adam and scale kernels handle these sizes. From EP4
  on, M3's stacked expert weights stay under 2^31.
- **DeepEP.** The C++ DeepEP of tas-20261019's Primus-Turbo is written for MI355X (wave64) and has not
  been ported to gfx1250's wave32: with that image, `--use_turbo_deepep True` on EP2 stops in the first
  step with `DeepEP error: CPU recv timeout`; with TE's grouped GEMM it hung there instead. The default
  image's Primus-Turbo runs its FlyDSL DeepEP (`flydsl_v2`) on gfx1250 instead, with the correctness
  fixes of Primus-Turbo PRs #602 and #623; at EP4 on 64 CUs it runs M3 and M3.1-Flash (see tas-20261109
  image). The launcher keeps DeepEP off. Sync-free MoE
  stages 2 and 3 (`turbo_sync_free_moe_stage`) turn DeepEP on and have not been run. Stage 1's two
  settings, `moe_use_fused_router_with_aux_score` and `moe_permute_fusion`, are already in the yaml.
- **FlyDSL expert GEMM with 64 rows or fewer per expert.** In the previous default image, Primus-Turbo
  4c74631's gfx1250 FlyDSL grouped GEMM forward raises `ValueError: head_pipe=0 leaves too few deferred
  matrix ops for the head reads` when the experts average 64 rows or fewer (32 and 64 rows tried: 128
  experts with K and N from 1024 to 6144, and 8 experts at 1024); 128 rows and more run. It picks its kernel by the
  average, which is MBS x sequence x EP / 32 rows here (4 of 128 experts per token), whatever the
  routing: 128 on one GPU and 512 at EP4 at sequence 4096. One GPU at `PRIMUS_SEQ_LENGTH=2048` or
  less stops in the first forward; use `TURBO_GROUPED_GEMM_BACKEND=default` there. tas-20261019's
  Primus-Turbo runs 64-row experts, and so does the default image's: Primus-Turbo PR #611 fixed it
  (one GPU at `PRIMUS_SEQ_LENGTH=2048` ran 77.5 ms/iter with Primus-Turbo `dev/mi455x_v4` 24e989fd, which
  has #611, through `TURBO_DIR`).
- **MegaMoE.** `--use_turbo_mega_moe True` takes effect only at EP 2 to 8. With tas-20261019's
  Primus-Turbo, its FlyDSL `dispatch_prologue_kernel` does not build for gfx1250 at EP2 (`lld
  invocation failed`, then `All autotune configs failed`) in the first forward. The Primus-Turbo of
  the 4c74631 image and of the default image has the gfx1250 BF16 MegaMoE kernels (Primus-Turbo #582),
  and the launcher uses them from EP2 on (MegaMoE and gradient accumulation fusion). With
  `overlap_grad_reduce` they need the `megatron.turbo.mega_moe_grad_reduce_order` patch, on by default
  on gfx1250; without it the training stops making progress within the first steps.
- **gfx1250 MSA kernels.** `msa_backend=flydsl` on gfx1250 needs the wave32 WMMA port. It does not
  use `v_permlane32_swap`, MFMA, or `ds_read_tr16`. gfx950 still uses the original kernels; only the
  dispatch changed. The kernels address buffers with 32-bit offsets, so each tensor must stay under
  2 GiB. The gfx1250 dK/dV backward stages 8 waves of 16 keys, so gfx1250 takes `sparse_block_size`
  128 (M3's) only; building an MSA layer with another size stops.
- **Eager MSA memory.** Eager materialises the `[batch, heads, seq, seq]` fp32 score matrix and the
  indexer's `[batch, 4, seq, seq]` scores. At seq 4096 that is about 21 GiB for attention forward
  alone. FlyDSL does not.
- **No tensor parallel, context parallel, or dataloader mask.** `PRIMUS_TP` must be 1. FlyDSL rejects
  a dataloader attention mask (`create_attention_mask_in_dataloader: false`). Packed sequences are
  not supported.
- **Router dtype.** With 128 experts, BF16 router logits NaN on the first step
  (`found NaN in local grad norm for bucket #0`). `moe_router_dtype: fp32` is set in the yaml. With
  `overlap_grad_reduce: false` all gradients are in one bucket, so that message does not name a
  parameter.
- **Layer pattern.** `num_layers`, `moe_layer_freq`, `sparse_attention_freq` and
  `sparse_disable_index_value` must be the same length. The launcher writes all four. The first three
  layers are dense attention and a dense FFN (intermediate 12288); later layers are MSA plus MoE
  (expert intermediate 3072, one shared expert). Do not set `moe_use_legacy_grouped_gemm`: the
  activation is `quick_geglu` (`swigluoai`), which the legacy grouped MLP refuses.
- **RoPE cache.** Leave `max_position_embeddings` at the run's sequence length.
