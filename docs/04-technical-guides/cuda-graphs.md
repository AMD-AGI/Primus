# CUDA graphs (HIP graphs) for Megatron training

A CUDA graph records a sequence of GPU kernel launches once and then replays it with a single
launch, which removes most of the CPU cost of launching kernels one by one. On ROCm, PyTorch's
CUDA graph API (`torch.cuda.CUDAGraph`, `torch.cuda.graph`) is backed by **HIP graphs**, so every
`cuda_graph_*` option below produces HIP graphs on AMD GPUs; there is no separate HIP-specific
switch.

Primus uses Megatron-LM's CUDA graph support (Primus runs Megatron's own `pretrain()` loop), so
the options are Megatron's; a few Primus features change behavior under graphs (Section 5). This guide covers how to turn them on from Primus, what they
do, when they help, and what does not work with them. Every number and failure below was measured
on one MI355X node; see [Section 9](#9-how-these-results-were-measured).

> **In one line:** graphs help when the GPU waits on the CPU to launch kernels: small micro-batches,
> short sequences, FP8, and MoE attention. They give nothing on compute-bound runs, and they do not
> work with MoE layers that synchronize with the host (DeepEP dropless dispatch, MegaMoE).

---

## 1. Quick start

Add these overrides to a Megatron pretrain config (or pass them as `--key value` to `primus-cli`):

```yaml
# Recommended first try: one graph for the whole forward-backward pass.
cuda_graph_impl: full_iteration
check_for_nan_in_loss_and_grad: false   # required by full_iteration
```

```yaml
# Per-layer graphs from Transformer Engine (works where full_iteration cannot, e.g. MoE attention only).
cuda_graph_impl: transformer_engine
cuda_graph_scope: null                  # required whenever you set cuda_graph_modules (see 2.3)
cuda_graph_modules: [attn]              # omit (or []) to capture whole layers
```

Then check the log (see [Section 6](#6-checking-that-graphs-are-active)) and compare the
steady-state `elapsed time per iteration` against a run without graphs. Graphs are off by default.

---

## 2. Options

### 2.1 `cuda_graph_impl`: which implementation

| Value | What is captured | Captured when |
|---|---|---|
| `none` (default) | Nothing. | — |
| `local` | Megatron's own per-layer graphs (`CudaGraphManager`), forward and backward of each selected layer. | After `cuda_graph_warmup_steps` calls of each layer. |
| `transformer_engine` | Per-layer graphs built with TE's `make_graphed_callables()` (`TECudaGraphHelper`). | Once, after `cuda_graph_warmup_steps` training iterations; the log prints the capture time. |
| `full_iteration` | One graph for the whole forward-backward pass of an iteration (all micro-batches), **excluding the optimizer step** (`FullCudaGraphWrapper`). Batch data is copied into static buffers first. | After `cuda_graph_warmup_steps` iterations. |

`full_iteration` requires `check_for_nan_in_loss_and_grad: false` and an empty `cuda_graph_modules`;
Megatron refuses to start otherwise.

<a id="22-cuda_graph_modules-what-a-per-layer-graph-covers"></a>

### 2.2 `cuda_graph_modules`: what a per-layer graph covers

Only read by `local` and `transformer_engine`. An empty list (the default) captures **whole
transformer layers**. Otherwise a list of:

| Module | Captures |
|---|---|
| `attn` | `TransformerLayer._forward_attention()` |
| `mlp` | The MLP of a **dense** layer (rejected if every layer is MoE). |
| `moe` | The whole MoE MLP. **Only for drop-and-pad MoE** (`moe_expert_capacity_factor` set and `moe_pad_expert_input_to_capacity: true`). Cannot be combined with `moe_router`. |
| `moe_router` | The MoE layer up to and including the router (and shared experts when they are not overlapped). |
| `moe_preprocess` | `MoELayer.preprocess()`. Requires `moe_router`. Not allowed with the `alltoall` dispatcher when it has host syncs (capacity factor or FP8 router padding). With `local`, `moe_router` and `moe_preprocess` always switch on together. |
| `mamba` | Mamba layers. |

Lists can be given in YAML (`cuda_graph_modules: [attn, mlp]`) or on the command line as a Python
literal: `--cuda_graph_modules "['attn','mlp']"`.

### 2.3 Primus caveat: `cuda_graph_scope` vs `cuda_graph_modules`

Megatron renamed `cuda_graph_scope` to `cuda_graph_modules`. The old name still works: Megatron
converts it (`cuda_graph_scope: attn` becomes `cuda_graph_modules: [attn]`). But Primus's
`trainer_base.yaml` still sets `cuda_graph_scope: full`, and Megatron refuses to have both set:

```
AssertionError: cuda_graph_scope and cuda_graph_modules cannot be set together.
```

So in Primus, **whenever you set `cuda_graph_modules`, also set `cuda_graph_scope: null`**
(`--cuda_graph_scope None` on the command line). Alternatively, keep using the old name alone
(`cuda_graph_scope: attn`), which still works but prints a deprecation warning.

Megatron's printed argument table is misleading here: with `cuda_graph_scope: attn` it shows
`cuda_graph_modules ... []`, yet the model is built with `[attn]`. The value that counts is the
one in the model's `TransformerConfig`.

### 2.4 Other options

| Option | Default | Notes |
|---|---|---|
| `cuda_graph_warmup_steps` | `3` | Eager iterations (TE, `full_iteration`) or layer calls (`local`) before capture. `1` also worked in our tests and captures two iterations earlier; it only changes startup. |
| `optimizer_cuda_graph` | `false` | Also graphs the optimizer step. Measured: no gain on its own (62.8 vs 62.4 ms) or on top of `full_iteration` (46.4 vs 45.8 ms). |
| `cuda_graph_use_single_mempool` | `true` | `full_iteration` and optimizer graphs share one memory pool. |
| `cuda_graph_retain_backward_graph` | `false` | Captures backward with `retain_graph=True`, for modules that are not fully graph-safe. |
| `enable_cuda_graph` | `false` | **Deprecated** alias for `cuda_graph_impl: local` (verified). Cannot be combined with `cuda_graph_impl`. |
| `external_cuda_graph` | `false` | **Deprecated** alias for `cuda_graph_impl: transformer_engine` (verified). Cannot be combined with `cuda_graph_impl`. |

---

## 3. When graphs help: measurements

All runs: 1 node, 8 × MI355X, TP=PP=1, data parallel 8 (EP 8 for MoE), mock data, mean of the
steady-state iterations (see [Section 9](#9-how-these-results-were-measured)). "Change" is the
iteration time relative to the same run without graphs; negative is faster. Repeated runs without
graphs differed by at most 1.1%.

### 3.1 Dense models

| Model, shape (per GPU) | No graphs | `transformer_engine` | `local` | `full_iteration` |
|---|---|---|---|---|
| Llama 3.2 1B BF16, seq 2048, micro-batch 1 | 61.8 ms | 49.4 ms (−20%) | 49.3 ms (−20%) | **45.8 ms (−26%)** |
| same, 8 micro-batches per iteration | 317.0 ms | 248.6 ms (−22%) | | |
| same, seq 4096 | 78.2 ms | 72.7 ms (−7%) | | |
| same, seq 8192 | 131.6 ms | 130.4 ms (−1%) | | |
| same, seq 2048, micro-batch 4 | 101.5 ms | 100.6 ms (−1%) | | |
| Llama 3.2 1B **FP8** (hybrid), seq 2048, micro-batch 1 | 81.8 ms | 59.1 ms (−28%) | | **45.1 ms (−45%)** |
| Llama 3.1 8B BF16, seq 2048, micro-batch 1 | 217.0 ms | 225.8 ms (**+4%**) | 220.0 ms (+1%) | **191.6 ms (−12%)** |
| same, `overlap_param_gather: false` | 230.4 ms | 228.6 ms (−1%) | | |
| Llama 3.1 8B BF16, stock config (seq 8192, micro-batch 4, 8 micro-batches) | 11,783 ms | 11,920 ms (+1.2%) | 11,848 ms (+0.6%) | 11,743 ms (−0.3%) |

What this shows:

- **The gain depends on how much work each kernel launch carries.** At 2,048 tokens per
  micro-batch, kernel launches dominate a 1B model's step and graphs remove 20–26% of it. At 8,192
  tokens, or 4 sequences per micro-batch, the GPU is busy anyway and graphs change nothing.
- **Gradient accumulation keeps the gain.** With 8 micro-batches of the same small shape the
  saving (−22%) is the same as with one.
- **FP8 gains the most**, because FP8 adds many small scaling and casting kernels per layer.
- **`full_iteration` is the fastest when it works.** It also removes the launches between layers
  and around the loss, which per-layer graphs leave in place.
- **Per-layer TE graphs can be slower** than no graphs (8B at seq 2048: +4%), where
  `full_iteration` is 12% faster. The two `overlap_param_gather` rows show why: without graphs,
  overlapping the distributed optimizer's parameter all-gather with the forward pass saves 13 ms
  (230.4 → 217.0 ms), but with whole-layer TE graphs it saves only 2.8 ms (228.6 → 225.8 ms).
  For graphed layers Megatron disables DDP's forward pre-hook and calls it through manual hooks
  around each graph instead (`TECudaGraphHelper.cuda_graph_set_manual_hooks`), which is the likely
  cause. Capturing only attention (`[attn]`) was 1% faster than no graphs (214.8 ms). Measure
  before adopting.
- **On compute-bound production shapes graphs are noise** (8B stock config: −0.3% to +1.2%).

### 3.2 Which part of the layer to capture

Llama 3.2 1B BF16, seq 2048, micro-batch 1 (no graphs: 61.8 ms):

| Capture | Time | Change |
|---|---|---|
| TE, `[attn]` | 51.4 ms | −17% |
| TE, `[attn, mlp]` | 49.6 ms | −20% |
| TE, whole layer | 49.4–50.0 ms | −19 to −20% |
| `local`, `[attn]` | 49.4 ms | −20% |
| `local`, whole layer | 48.9–49.3 ms | −20 to −21% |

Capturing attention alone gets most of the benefit. That matters for MoE models, where attention is
often the only part that can be captured (Section 4).

### 3.3 Memory and startup

- **Peak memory**: unchanged with TE and `full_iteration` (8B stock config: 224.5 GB without
  graphs, 224.5 GB TE, 226.3 GB `full_iteration`). **`local` used 42.5 GB more** (267.1 GB) on the
  same run; on the small-batch 1B and 8B runs the difference was 0.6–0.9 GB.
- **Startup**: the capture iteration is slower (TE capture took 0.4–3.9 s on 1B and 9.1 s on 8B
  with 32 layers). Later iterations do not pay it again.
- **Loss**: in every run that completed, the last-step loss with graphs was within 0.4% of the run
  without graphs. Two runs without graphs of the same 8B configuration differed by 1.1%, so this is
  run-to-run noise; graphs did not change convergence.

---

## 4. MoE models

MoE layers are where graph capture most often fails, because dropless token dispatch needs the
number of tokens per expert on the host, and a host synchronization is not allowed inside a graph.

| Setup | Capture | Result |
|---|---|---|
| DeepSeek-V2-Lite, Turbo DeepEP (dropless, `turbo_sync_free_moe_stage: 1`), micro-batch 2, seq 4096 | TE `[attn]` | **Works: 321.6 → 284.7 ms (−11.5%)**, same loss |
| same, stock config (micro-batch 13, seq 4096) | TE `[attn]` | Works, no gain: 4,733 → 4,767 ms (+0.7%) |
| same | TE `[attn, moe_router, moe_preprocess]` | **Fails** in the first iteration: `assert topk_idx is not None` in Primus-Turbo's DeepEP dispatcher |
| same | TE whole layer | **Fails** at capture: `DeepEP error: CPU recv timeout` |
| same | `local` `[attn]` | **Fails** in the first iteration: `DeepEP error: CPU recv timeout` |
| GPT-OSS-120B, Turbo DeepEP with the combined-1F1B MoE overlap (`overlap_moe_expert_parallel_comm: true`), PP 1, 64 MI355X (`examples/megatron/configs/MI355X/gpt_oss_120B-FP8-tensorwise-64gpu-tuned-deep.yaml`) | `local` `[attn]` | **Works**: on the combined-1F1B path the schedule runs each layer's attention as its own callable, so only attention is captured and the DeepEP dispatch and combine run eagerly; 100-iteration trainings with the loss within the reference's seed-to-seed spread |
| DeepSeek-V2-Lite, drop-and-pad (`moe_token_dispatcher_type: alltoall`, `moe_expert_capacity_factor: 1.0`, `moe_pad_expert_input_to_capacity: true`), **TE grouped GEMM** (`use_turbo_grouped_gemm: false`), micro-batch 2, seq 4096 | TE whole layer / TE `[attn, moe]` / `local` / `full_iteration` | **All work**: 367.3 ms without graphs → 340.4 (−7%) / 341.1 (−7%) / 338.0 (−8%) / **322.5 ms (−12%)** |
| same, but with Primus-Turbo grouped GEMM (the config default) | TE whole layer, TE `[attn, moe]`, `local` | **Fails** at capture: `Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned` (the Turbo grouped-GEMM module copies the host-side `m_splits` to the GPU) |
| same | `full_iteration` | **Fails** at capture: `capturing stream has unjoined work` (`hipErrorStreamCaptureUnjoined`) |
| DeepSeek-V3 4 layers, MegaMoE (`use_turbo_mega_moe: true`), EP 8 | TE, `local` or `full_iteration` | **Fails** at capture: `hipErrorStreamCaptureUnsupported` ("operation not permitted when stream is capturing") in MegaMoE's dispatch prologue. The Primus-Turbo in the test image (0.6.1.dev27) reads the dispatched row count to the host (`.item()`), and its source says the sync "keeps the op out of CUDA graphs". |

In short:

- With **Turbo DeepEP** (the default in the MI355X MoE configs), capture **attention only** with
  `transformer_engine`; with the combined-1F1B MoE overlap (`overlap_moe_expert_parallel_comm`), `local`
  `[attn]` works as well. On the same shape this was also the fastest MoE setup measured: 284.7 ms,
  against 322.5 ms for drop-and-pad with a full-iteration graph.
- **Drop-and-pad** MoE can be captured completely, but only with TE's grouped GEMM
  (`use_turbo_grouped_gemm: false`) and with `use_turbo_fused_act_with_probs: false` (Turbo's fused
  activation requires the per-expert token counts on the GPU, which the `alltoall` dispatcher does
  not provide; this fails without graphs too).
- **MegaMoE** cannot be captured with the Primus-Turbo version in the current images.

---

## 5. What else changes or breaks with graphs

### 5.1 Checks in Megatron (refuse to start)

- `full_iteration` needs `check_for_nan_in_loss_and_grad: false` and empty `cuda_graph_modules`.
- `enable_cuda_graph` / `external_cuda_graph` cannot be combined with `cuda_graph_impl`, or with
  each other.
- CPU offloading (`cpu_offloading`) only works with `full_iteration`.
- Full activation recompute (`recompute_granularity: full`) only works with `full_iteration`.
  Selective recompute works, but the recomputed module must be fully inside or fully outside the
  graph; `moe` recompute is not allowed with a `moe_router` graph under `transformer_engine`;
  dropout in a graphed, recomputed `core_attn` or `mlp` is not allowed.
- The `cuda_graph_modules` rules in [Section 2.2](#22-cuda_graph_modules-what-a-per-layer-graph-covers).

### 5.2 Primus features that switch off or change under graphs

| Feature | Behavior with graphs | Source |
|---|---|---|
| Pipeline forward-prefix prefetch (`pipeline_forward_prefix_layers`), early expert param gather (`early_expert_param_gather`) | **Error**: "Pipeline prefetches require eager, non-interleaved Megatron DDP training." | `primus/backends/megatron/patches/parallelism/forward_prefix_patches.py` |
| FP8 expert gradient reduce-scatter (`expert_grad_reduce_fp8`), deferred expert wgrad (`turbo_fused_grouped_gemm_delay_wgrad`), combined-1F1B head and tail (`combined_1f1b_head_prefix_layers`, `combined_1f1b_tail_defer_wgrad`) | **Error** unless `cuda_graph_impl` is `none`, or `local` with `cuda_graph_modules: [attn]` (their side streams, held DDP hooks and reordered passes run eagerly). | `primus/core/utils/cuda_graph_scope.py` |
| Turbo grad-buffer ownership | Not applied (ownership recording is not replayed by graphs). | `patches/turbo/grad_buffer_ownership_patches.py` |
| Router grad merge | Not applied when `cuda_graph_impl` is not `none`, except on the combined-1F1B layer callables (`overlap_moe_expert_parallel_comm`) with `cuda_graph_impl: local` and `cuda_graph_modules: [attn]`, where the router and the MoE layer run outside the graph. | `core/extensions/router_grad_merge.py` |
| Streamed `zero_grad_buffer` (installed by the delayed-FP8-scaling patches) | With `transformer_engine`, does not reset `param.grad_added_to_main_grad`. | `patches/delayed_fp8_scaling_patches.py` |
| DDP overlap / grouped grad accumulation patches | Fall back to the upstream hook while a graph is being captured. | `patches/ddp_overlap_compile_patches.py`, `patches/grouped_grad_accum_patches.py` |
| Deferred cross entropy | Uses TE cross entropy while capturing. | `patches/te_patches/cross_entropy_deferred_patches.py` |
| MegaMoE grad reduce | `finish_issued_grad_reduce` is skipped during capture. | `patches/turbo/mega_moe_patches.py` |
| RCCL SDMA grad reduce-scatter | Waits on each graph's wgrad-ready event before reduce-scatter. | `patches/parallelism/rccl_sdma_grad_reduce_scatter_patches.py` |
| MuseSpark softcap-in-loss | Off under `full_iteration`. | `core/models/muse_spark/muse_spark_model.py` |
| Inkling MoE | Partial capture raises `NotImplementedError`. | `core/transformer/inkling/moe.py` |

### 5.3 Known gaps

- **FLUX (diffusion)** layers still read the old fields. With `enable_cuda_graph: true`, FLUX
  replaces each layer's graph manager with its own (`share_cudagraph_io_buffers=False`,
  `core/models/diffusion/flux/layer_spec.py`); with `cuda_graph_impl: local` alone, the layers keep
  the manager that Megatron's `TransformerLayer` creates. The NeMo-compatible seed restore in
  `flux_pretrain_trainer.py` picks the graph-safe RNG from `args.enable_cuda_graph`, which Megatron
  removes during argument validation. FLUX graphs were not tested for this guide.
- **Hybrid and Mamba models** (Zebra-Llama, the GDN / KDA / Mamba configs, HyLo hybrids) cannot
  use `cuda_graph_impl: local` (or `enable_cuda_graph: true`). Their blocks
  (`core/models/hybrid/hybrid_block.py`, `core/models/mamba/mamba_block.py`) test
  `CudaGraphScope.full_iteration not in config.cuda_graph_scope` on every forward pass, and
  Megatron now sets `cuda_graph_scope` to `None`, so the first forward pass raises `TypeError`,
  in training as well. `transformer_engine` and `full_iteration` do not reach that test. Found by
  reading the code; not run.
- `torch.compile` graphs (Inductor `cudagraphs`) are a separate mechanism. FLUX turns them off for
  TE FP8 (`torch_compile_disable_inductor_cudagraphs`), and several Primus kernels compile with
  `mode="max-autotune-no-cudagraphs"`.

---

## 6. Checking that graphs are active

Megatron's argument table shows `cuda_graph_impl`, but (see 2.3) not always the effective
`cuda_graph_modules`. Look for these instead:

- **`transformer_engine`**: `Rank 0: <N> graphable layers.`, then `Start CUDA Graphs capture...`
  and `Time spent in CUDA Graphs capture on rank 0: <s>s` at iteration `cuda_graph_warmup_steps + 1`.
  That iteration is visibly slower.
- **`local`**: a `create cuda graphs | mem: alloc ... | <n>/<N>` progress bar right after warm-up,
  with one forward and one backward graph per captured layer (32 for a 16-layer model).
- **`full_iteration`**: `Capture CUDA graph for training!!!` and
  `CUDA graph capture done for training!!!` (from `full_cuda_graph.py`); that iteration is slower.
- In all cases, compare the steady-state `elapsed time per iteration` with a run without graphs.
  The first two or three iterations of every run are slow (compilation and autotuning) and say
  nothing about graphs.

---

## 7. Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `cuda_graph_scope and cuda_graph_modules cannot be set together.` | `cuda_graph_modules` set while Primus's default `cuda_graph_scope: full` is still set. | Add `cuda_graph_scope: null`. |
| `--no-check-for-nan-in-loss-and-grad should be set with --cuda-graph-impl=full_iteration` | NaN check is on. | `check_for_nan_in_loss_and_grad: false`. |
| `DeepEP error: CPU recv timeout` | Graph capture around DeepEP dispatch (whole MoE layer, or `local` without the combined-1F1B overlap). | Capture `[attn]` only, with `transformer_engine` (or `local` with `overlap_moe_expert_parallel_comm`). |
| `assert topk_idx is not None` (Primus-Turbo token dispatcher) | `moe_router` / `moe_preprocess` captured with Turbo DeepEP. | Leave `moe_router` and `moe_preprocess` out. |
| `hipErrorStreamCaptureUnsupported` / `operation not permitted when stream is capturing` | A host sync (`.item()`, D2H copy) inside the captured region, e.g. MegaMoE dispatch. | Do not capture that module. |
| `Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned` | A module copies a host tensor to the GPU inside the graph, e.g. Primus-Turbo grouped GEMM with the `alltoall` dispatcher. | `use_turbo_grouped_gemm: false`, or leave the MoE MLP out of the graph. |
| `capturing stream has unjoined work` | Work launched on a side stream inside the captured region was not joined back before capture ended. | Leave the module out of the graph (we saw it with drop-and-pad MoE and Turbo grouped GEMM under `full_iteration`). |
| `TypeError: argument of type 'NoneType' is not iterable` in `hybrid_block.py` or `mamba_block.py` | `cuda_graph_impl: local` on a hybrid or Mamba model (Section 5.3). | Use `transformer_engine` or `full_iteration`. |
| `moe cuda graph is only supported with drop-padding MoE.` | `moe` in `cuda_graph_modules` with dropless MoE. | Use `moe_router` (where supported) or `attn` only. |

---

## 8. Relation to other docs

- [MegaMoE](./mega-moe.md): MegaMoE with the Primus-Turbo in the current images cannot be graph
  captured (Section 4).
- [MoE training deep-dive](./moe-training.md): sync-free MoE stages remove host syncs from the MoE
  path, which is what graph capture of MoE layers needs.
- [Megatron parameters](../03-configuration-reference/megatron-parameters.md): option reference.

---

## 9. How these results were measured

- **Hardware**: 1 node, 8 × AMD Instinct MI355X (Crusoe).
- **Software**: Primus `main` at `388f3b62e` (2026-12-03) with Megatron-LM `4b4acac9` (the pinned
  submodule), in a Primus CI image built 2026-12-02: PyTorch 2.16.0a0 (ROCm 10.3, HIP 7.18),
  Transformer Engine 2.21.0.dev0, Primus-Turbo 0.6.1.dev27.
- **Runs**: `primus-cli direct -- train pretrain --config examples/megatron/configs/MI355X/<model>.yaml`
  with mock data and the overrides in the tables; 30–60 iterations for 1B, 40–50 for 8B, 14–30 for
  MoE. The MegaMoE runs are cut at 14 iterations because, independently of graphs, the MegaMoE
  dispatch in this image hung at iteration 17 in a 25-iteration run (`flag wait timeout`).
- **Metric**: mean `elapsed time per iteration` from iteration 11 on (iteration 8 for the 14-step
  MegaMoE runs), i.e. after warm-up and capture. The standard deviation was at most 3.1% of the
  mean. Peak memory is the `rocm max mem usage` that Primus logs.
- **Effective settings**: read from the model's `TransformerConfig` after `__post_init__`, not from
  the printed argument table.
