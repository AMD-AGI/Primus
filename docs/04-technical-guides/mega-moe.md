# MegaMoE

MegaMoE is a **FlyDSL**-based fused MoE layer that replaces Megatron's native `MoELayer`. It fuses
the expert-parallel all-to-all communication into the grouped GEMMs via two fused kernels:

- **dispatch grouped GEMM** (`dispatch_grouped_gemm`): fuses token dispatch (all-to-all) into the
  L1 grouped GEMM.
- **grouped GEMM combine** (`grouped_gemm_combine`): fuses the L2 grouped GEMM into combine
  (all-to-all) + weighted reduce.

Together with a **fused router** (score function + group-limited top-k + aux score) and the
intermediate SwiGLU, the full expert path is `dispatch_grouped_gemm → SwiGLU → grouped_gemm_combine`;
the load-balancing aux loss is computed internally and returned. Runtime target is **EP-only
(TP=1) + bf16**.

## Prerequisites

- **Runtime**: ROCm ≥ 7.0, Python ≥ 3.10, PyTorch ≥ 2.6.0 (ROCm build); gfx950. The DeepEP
  baseline additionally needs the optional **rocSHMEM**. Image `rocm/primus:v26.3` is recommended.
- **Primus-Turbo with MegaMoE**: MegaMoE requires Primus-Turbo
  (`https://github.com/AMD-AGI/Primus-Turbo.git`) at commit
  **`e2d9f1d7285f3e77e9f02bdc2ad802f9322ab5f0` or newer** on `main`. The default image does not ship
  this kernel, so Primus-Turbo must be rebuilt from source. See upstream
  [main README](https://github.com/AMD-AGI/Primus-Turbo/blob/main/README.md) and
  [MegaMoE doc](https://github.com/AMD-AGI/Primus-Turbo/blob/main/docs/README_Mega_MoE.md)
  for build details. Install it via the rebuild hook:

**Primus rebuild hook (build from source).** The system hook
`runner/helpers/hooks/00_rebuild_primus_turbo.sh` clones + builds + installs the given ref before
the training command; each node builds in a node-local dir so multi-node runs avoid shared-fs
conflicts. Point it at a commit for reproducibility, or at `main` to track the latest code:

```bash
export REBUILD_PRIMUS_TURBO=1                       # trigger the hook
export PRIMUS_TURBO_REF=e2d9f1d7285f3e77e9f02bdc2ad802f9322ab5f0   # min required commit (or main)
export GPU_ARCHS="gfx950"                           # build only target arch (multiple: semicolon-separated)
# Optional: custom build dir (default /tmp/primus_turbo_<hostname>)
# export PRIMUS_TURBO_BUILD_DIR=/tmp/primus_turbo_build
```

## Design: two stages + weight modules (for DDP overlap)

The expert path could be exposed as a *single* fused op taking both `w1` and `w2`
(`fused_mega_moe(x, topk_idx, topk_weights, w1, w2, group)` still exists in Primus-Turbo). Primus
instead drives it as **two stages**, each owning one weight, wrapped in **two tiny weight modules**
(`primus/backends/megatron/core/extensions/mega_moe.py`):

```
MegaMoEExperts
├── fc1_weight : MegaMoEWeightModule   # w1 [g, 2I, H] gate+up ; forward() -> w1
└── fc2_weight : MegaMoEWeightModule   # w2 [g, H, I]  down    ; forward() -> w2


FORWARD (in order)                          BACKWARD (in order)
──────────────────────────────────────      ──────────────────────────────────────
w1 = fc1_weight()                           stage2.backward  ->  dW2
  hook: all-gather(w1), wait
                                            hook on fc2_weight
stage1: dispatch + GEMM1        <──┐          -> reduce-scatter(dW2)  ──┐
                                   │ overlap                            │ overlap
w2 = fc2_weight()                  │        stage1.backward  ->  dW1  ──┘
  hook: all-gather(w2)  ───────────┘
                                            hook on fc1_weight
stage2: SwiGLU + GEMM2 + combine              -> reduce-scatter(dW1)
  (waits for w2 here)                         (overlaps the next layer)
```

`MegaMoEWeightModule` holds a single `torch.nn.Parameter` and its `forward()` just returns it. It
computes nothing — its only job is to be a **hook site** for the two collectives Megatron's
distributed optimizer wants to overlap, both of which are driven at module / parameter granularity:

- **Parameter all-gather** (`overlap_param_gather`) rides the *forward pre-hook*, which is per
  module. With a single call site taking `(w1, w2)` both gathers must land before any compute; split,
  `w2`'s gather is issued at `fc2_weight` and overlaps stage1.
- **Gradient reduce-scatter** (`overlap_grad_reduce`) rides the *grad hook*, which fires when a
  parameter's `.grad` appears. One fused autograd node emits `dW1` and `dW2` together at the end of
  the layer backward; split, `dW2` lands early and its reduce-scatter hides under stage1's backward.

The split is purely at the Python/autograd level — the kernels are unchanged.

On gfx1250 each MegaMoE backward stage first waits for the reduce-scatters issued before
it (`turbo_mega_moe_ordered_grad_reduce`, on by default there; no effect with `overlap_grad_reduce`
off). A stage's kernels wait for the other ranks while each of their workgroups keeps 278528 B of its
compute unit's 320 KiB of LDS, which leaves no room for an RCCL workgroup (85472 B) on that GPU. A
reduce-scatter still queued when a stage starts can therefore not run beside it, and whether a
rank's GPU starts the stage or the reduce-scatter first depends on how the runtime shares its
hardware queues between the streams, which differs from rank to rank: one rank spinning in the stage
and another one in the reduce-scatter wait for each other forever. The wait costs no time (the two
cannot share the GPU anyway), and reduce-scatters issued after a stage still overlap the backward.

## Configuration

Enable the fused MegaMoE layer in the training config:

```yaml
enable_primus_turbo: true
use_turbo_mega_moe: true   # MegaMoE layer replacement (EP-only / TP=1 / bf16)
```

The patch is applied only when **all** of these hold: `enable_primus_turbo=True`,
`use_turbo_mega_moe=True`, `tensor_model_parallel_size==1`, `params_dtype==bf16`, and an EP process
group exists.

### Expert precision

```yaml
turbo_mega_moe_precision: mxfp8   # bf16 (default) | mxfp8; read only when use_turbo_mega_moe is on
```

`mxfp8` runs the two expert stages in MXFP8 (dispatch + fc1, SwiGLU, fc2 + combine, and the dW1/dW2
wgrads). This is deliberately **not** wired to Megatron's `--fp8`, which selects a TE fp8 recipe for
the dense layers and has no path to this fused op — keeping them separate lets the MoE be A/B'd on
its own, and avoids a TE recipe change silently altering MoE behaviour it does not describe.

Parameters stay bf16, so initialization, checkpointing and the optimizer see nothing new. The op
maintains the mxfp8 weight quant in an internal cache keyed on `w._version`, and the
`megatron.turbo.mega_moe_weight_generation` patch drops that cache once per optimizer step — the
key alone is not enough, because the precision-aware optimizer updates the weights without ever
bumping `_version`.

Not supported on the fp8 path: CUDA-graph capture, which the op itself rejects — the replayed
forward runs while the op still holds a live symmetric buffer and a cross-rank spin-wait handshake.
On gfx1250 the mxfp8 experts compute SiLU-SwiGLU without a `glu_linear_offset`: a SiLU config with no
`activation_func_clamp_value` that sets one raises a `ValueError` when the layer is built.

The following model settings are **required** — MegaMoE asserts on anything else:

```yaml
tensor_model_parallel_size: 1           # EP-only, TP=1
add_bias_linear: false                  # no bias in linear layers
# gated activation: SwiGLU (SiLU), or quick_geglu (MiniMax-M3's swigluoai)
```

`moe_latent_size` works as in Megatron's `MoELayer`: the layer builds the same duplicated
`fc1_latent_proj` / `fc2_latent_proj`, the router and the shared experts see the full hidden state,
and the experts run at `moe_latent_size` between the two projections. It takes bf16 experts only
(`turbo_mega_moe_precision: mxfp8` raises `NotImplementedError`).

Kimi K3 (`model_type: kimi_k3`) keeps `MoELayer` and builds `KimiK3MegaMoE` from its own MoE spec
instead: the Stable Latent MoE (latent projections and the routed-expert norm before the up
projection) with `situ` experts. It needs a Primus-Turbo whose MegaMoE computes `situ`
(`GLUActivation.situ`), bf16 experts (`turbo_mega_moe_precision: bf16`), `use_te_activation_func: true`
(as the Kimi K3 recipes set it, so the grouped experts compute `situ` too), bf16 and
`1 < expert_model_parallel_size <= 8`; otherwise building the model raises.

MegaMoE checkpoints the routed experts as one `experts.fc1_weight.weight` and one
`experts.fc2_weight.weight` tensor, sharded on the expert axis, whereas the grouped experts of the
DeepEP / alltoall path save a `linear_fc1` / `linear_fc2` weight per expert. A checkpoint saved with
`use_turbo_mega_moe` on does not load with it off, or the other way round (Kimi K3 included).

Routing features (the load-balancing loss type, z-loss, input jitter, aux-loss-free expert bias) are
left to the router, as in Megatron's `MoELayer`; of these the layer rejects only sinkhorn load
balancing (`moe_router_load_balancing_type: sinkhorn`).

### In-kernel expert balance (`turbo_mega_moe_balance`)

```yaml
turbo_mega_moe_balance: true          # default false
turbo_mega_moe_balance_slots: 4       # weight slots per EP rank and layer (default 4)
turbo_mega_moe_balance_max_lend: 8    # experts one rank lends per step at most (default 8)
```

With skewed routing the busiest EP rank sets every MoE layer's time. The in-kernel balance of
Primus-Turbo's fused MegaMoE op lends that rank's hot experts to weight slots on ranks with spare time,
which then compute part of those experts' tokens inside the same launch (no extra all-to-all). Each
layer plans once per optimizer step, from every rank's expert counts on the step's first micro-batch,
and pushes the lent weights once; later micro-batches split their rows by that plan. A plan that does
not lower the busiest rank by at least 10% of the mean rank load lends nothing (Primus-Turbo's
`min_gain_permille` default), so near-balanced layers lend nothing. It helps when routing is skewed,
a few hot experts loading one rank more than the others. With balanced routing, for example under
`moe_router_force_load_balancing`, it has nothing to lend and costs a little: training forwards still
run the single fused op, which gives up the two stages' overlap and wgrad-accumulation fusion (below),
about 1-2% of the step time in DeepSeek-V3 proxy runs on 4 GPUs.

How Primus drives it:

- Training forwards with grad run the single fused op (`fused_mega_moe`) instead of the two stages,
  so the stage-split overlap of `w2`'s all-gather and `dW2`'s reduce-scatter described above does
  not apply to them, nor does `turbo_mega_moe_wgrad_accum_fusion`: the op returns dW and DDP adds it
  to `main_grad`. Evaluation and the first (no-grad) forward of activation recompute keep the
  two stages.
- Every MoE layer must gather the lent experts' gradients back to their owners once per step,
  before the gradient reduction and before the next weight generation. Each layer counts its
  training forwards and marks the step's last micro-batch (`get_num_microbatches()`), whose
  backward gathers the layer's gradient slots into the owners' `main_grad` before it returns dW,
  that is before DDP's grad hook reduces it. Under activation recompute the replayed forward is the
  one that counts. A complete pass leaves the count at 0; as a safeguard every
  `forward_backward_func` call of a training step restarts it, with a warning if a previous pass
  stopped early.
- The `megatron.turbo.mega_moe_weight_generation` patch advances the weight generation after every
  optimizer step, which starts a new plan, and Primus-Turbo raises there if a layer left its
  gradient slots ungathered.
- The PP warmup's fake micro-batch does not count toward a step: the warmup restarts each layer's
  count and gathers its gradient slots before it zeroes the gradients, then starts a new weight
  generation, so the first step plans from its own routing.
- The balance keeps its state per layer number, once per process: MTP layers use their layer number
  plus `num_layers` (as Megatron's router does), and building a second model with the balance in the
  same process while the first is alive raises.

Requirements, checked at argument validation: `use_turbo_mega_moe`, `bf16`, bf16 experts
(`turbo_mega_moe_precision: bf16`), `enable_primus_turbo`, `1 < expert_model_parallel_size <= 8`,
`tensor_model_parallel_size: 1`, no `add_bias_linear`, not `model_type: deepseek_v4`, no CUDA graphs,
no `delay_wgrad_compute`, no `patch_zero_bubble` or `patch_primus_pipeline`, no `enable_odc_lb_mini`
(it runs a rank-local micro-batch count), a gfx1250 GPU,
`turbo_mega_moe_balance_slots >= 1` and `turbo_mega_moe_balance_max_lend >= 0`. Building the layer
also needs a Primus-Turbo with the in-kernel balance (`BalanceConfig`).
Primus-Turbo limits it to at most 8 ranks and 512 experts per EP group. It applies to the MegaMoE
layer (Kimi K3's included); DeepSeek-V4's MoE builds its MegaMoE experts itself, so the option is
rejected there.

### Router force load balancing (`moe_router_force_load_balancing_type`)

The benchmark config sets `moe_router_force_load_balancing: true`, which discards the real router
decision and forces every expert to receive a similar number of tokens — this removes run-to-run
expert-imbalance noise so throughput numbers are comparable. `moe_router_force_load_balancing_type`
selects *how* the balancing is done (it only has an effect when force load balancing is on):

| value | behavior |
| --- | --- |
| `even` (Primus default) | Deterministic round-robin `(token_idx * topk + k) % num_experts`. Per-expert token counts are exactly equal **and identical every step**, so the grouped-GEMM shapes (`M_total`, per-expert `M`) never change. |
| `uniform` | Megatron-LM's original behavior: the logits are replaced with random values before routing, so token counts are balanced only *statistically* and fluctuate step to step, like real routing. |

**Use `uniform` for benchmarking.** `even` produces perfectly constant, aligned per-expert shapes
that the non-fused (DeepEP / grouped-GEMM) baseline benefits from disproportionately — no autotune
or shape-recompile churn, no padding waste — while MegaMoE is designed to absorb ragged, varying
token counts. Measuring under `even` therefore understates MegaMoE's gain; `uniform` keeps the
balancing (for reproducibility) but preserves the step-to-step shape variation of real training.

The examples below use the rebuild hook (`REBUILD_PRIMUS_TURBO=1
PRIMUS_TURBO_REF=e2d9f1d7285f3e77e9f02bdc2ad802f9322ab5f0`) to build Primus-Turbo from source.

### Example 1 — single-node EP8, 4 layers (`primus-cli direct`)

1 node × 8 GPUs, `TP=1 / PP=1 / EP=8`, DeepSeek-V3 BF16, `GBS = MBS*GPUS*GA = 2*8*64 = 1024`.
Minimal fused-MegaMoE run from `Primus/`:

```bash
#!/bin/bash
set -e

# Model config
export EXP=examples/megatron/configs/MI355X/deepseek_v3-BF16-pretrain.yaml
# Build Primus-Turbo from source before training (hook)
export REBUILD_PRIMUS_TURBO=1
export PRIMUS_TURBO_REF=e2d9f1d7285f3e77e9f02bdc2ad802f9322ab5f0
export GPU_ARCHS=gfx950

# Parallelism (EP-only) + fused MegaMoE
./primus-cli direct -- train pretrain --config "$EXP" \
  --num_layers 4 \
  --micro_batch_size 2 \
  --global_batch_size 1024 \
  --tensor_model_parallel_size 1 \
  --pipeline_model_parallel_size 1 \
  --expert_model_parallel_size 8 \
  --moe_layer_freq 1 \
  --moe_shared_expert_intermediate_size None \
  --pipeline_model_parallel_layout null \
  --recompute_granularity null \
  --recompute_num_layers 0 \
  --recompute_layer_ids null \
  --moe_router_force_load_balancing_type uniform \
  --enable_primus_turbo True \
  --use_turbo_mega_moe True \
  --mock_data True
```


### Example 2 — single-node EP8 with full CUDA graph

Same geometry as Example 1, plus TE full-scope CUDA graph capture
(`--external_cuda_graph True` maps to `cuda_graph_impl="transformer_engine"`; scope `full` is
normalized to `[]` by Megatron, i.e. capture the whole layer).

> **Not supported with current Primus-Turbo.** Newer Primus-Turbo builds (0.6.1.dev27, shipped in
> the 2026-12 Primus images) read the dispatched row count back to the host in the MegaMoE dispatch
> prologue (`.item()`; the source notes that this "keeps the op out of CUDA graphs"). With them,
> this example fails at capture with `hipErrorStreamCaptureUnsupported` ("operation not permitted
> when stream is capturing"), and so do `cuda_graph_impl` `local` and `full_iteration`. See
> [CUDA graphs](./cuda-graphs.md#4-moe-models).

```bash
#!/bin/bash
set -e

export EXP=examples/megatron/configs/MI355X/deepseek_v3-BF16-pretrain.yaml
export REBUILD_PRIMUS_TURBO=1
export PRIMUS_TURBO_REF=e2d9f1d7285f3e77e9f02bdc2ad802f9322ab5f0
export GPU_ARCHS=gfx950

./primus-cli direct -- train pretrain --config "$EXP" \
  --num_layers 4 \
  --micro_batch_size 2 \
  --global_batch_size 1024 \
  --train_iters 15 \
  --tensor_model_parallel_size 1 \
  --pipeline_model_parallel_size 1 \
  --expert_model_parallel_size 8 \
  --moe_layer_freq 1 \
  --moe_shared_expert_intermediate_size None \
  --pipeline_model_parallel_layout null \
  --recompute_granularity null \
  --recompute_num_layers 0 \
  --recompute_layer_ids null \
  --moe_router_force_load_balancing_type uniform \
  --external_cuda_graph True \
  --cuda_graph_scope full \
  --cuda_graph_warmup_steps 3 \
  --enable_primus_turbo True \
  --use_turbo_mega_moe True \
  --mock_data True
```

### Example 3 — 8-node EP8/PP8

8 nodes × 8 GPUs = 64 GPU, `TP=1 / PP=8 / EP=8` → `DP = 64/(TP*PP) = 8`,
`GBS = MBS*DP*GA = 2*8*64 = 1024`.

```bash
set -e

# Cluster geometry (8 nodes x 8 GPUs = 64 GPUs)
export NNODES=8

export USING_AINIC=1

# Toggle the fused MegaMoE layer + model config
export EXP=examples/megatron/configs/MI355X/deepseek_v3-BF16-pretrain.yaml

# USING_AINIC / REBUILD_PRIMUS_TURBO / GPU_ARCHS are forwarded into the container
# by the default env whitelist in runner/.primus.yaml, and PRIMUS_TURBO_REF by the
# automatic PRIMUS_* passthrough, so none of them need an explicit --env.
./primus-cli slurm srun -N "$NNODES" -- container \
  -- train pretrain --config "$EXP" \
  --train_iters 15 \
  --micro_batch_size 2 \
  --global_batch_size 1024 \
  --tensor_model_parallel_size 1 \
  --pipeline_model_parallel_size 8 \
  --pipeline_model_parallel_layout "Ett|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttt|tttL" \
  --expert_model_parallel_size 8 \
  --moe_shared_expert_intermediate_size None \
  --mtp_num_layers 0 \
  --recompute_granularity full \
  --recompute_method uniform \
  --recompute_num_layers 1 \
  --recompute_layer_ids null \
  --moe_router_force_load_balancing_type uniform \
  --enable_primus_turbo True \
  --use_turbo_mega_moe True \
  --mock_data True
```
