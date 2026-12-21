# DeepEP expert parallelism for JAX MaxText

Primus can run the MoE layers of MaxText models with [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo)'s DeepEP
dispatch/combine kernels instead of XLA's `ragged_all_to_all`. Each token is sent once to every GPU that holds one of
its experts. The expert outputs are summed per token there before they go back. This guide covers when DeepEP helps,
the recipes, the configuration keys, and the known limitations. Implementation details are in the
[backend patch notes](../06-developer-guide/backend-patch-notes.md) (`maxtext.moe.turbo_deepep`).

---

## 1. When to use it

DeepEP replaces weight traffic (FSDP gathers every expert's weights to every GPU) with token traffic (each GPU keeps
its experts and receives the tokens routed to them). It pays off when a model's weights are mostly experts:

| Model (bf16, MI325X) | Total / active params | Layout | DeepEP | FSDP | DeepEP / FSDP |
|---|---|---|---|---|---|
| Qwen3-235B-A22B, 2 nodes | 235B / 22B (128 experts, top-8) | EP8 x FSDP2 | 1,162 | 1,009 | +15% |
| Qwen3-235B-A22B, 4 nodes | | EP8 x FSDP4 | 1,124 | 947 | +19% |
| Mixtral-8x22B, 2 nodes | 141B / 39B (8 experts, top-2) | EP8 x FSDP2 | 1,460 | 1,470 | tie |

Tokens/s/device, synthetic data. On a C4 convergence run (Qwen3-235B, 2 nodes, 3,000 steps), DeepEP matched FSDP's
loss (final 3.994 vs 3.991, validation 3.999 vs 3.992) and processed 25% more real tokens per second.

On a single node, the small-active-parameter models (DeepSeek-V2-16B, Qwen3-30B-A3B, Mixtral-8x7B) are still faster
with FSDP 8; Mixtral-8x22B fp8 is faster with DeepEP. The single-node recipes' headers list both numbers.

## 2. Recipes

| Recipes | Hardware | Layout |
|---|---|---|
| `examples/maxtext/configs/MI355X/*-deepep-pretrain.yaml` (DeepSeek-V2-16B, Qwen3-30B-A3B, Gemma4-26B, Mixtral-8x7B, Mixtral-8x22B; bf16 and fp8) | 1 node | EP8 |
| `examples/maxtext/configs/MI355X/*-deepep-balanced-pretrain.yaml` | 1 node | EP8 with forced balanced routing (benchmark against Megatron's MoE recipes; changes the model's routing) |
| `examples/maxtext/configs/MI325X/qwen3_235B_A22B-bf16-deepep-{2,4}nodes-pretrain.yaml` | 2 / 4 nodes | EP8 in each node x FSDP across nodes |

Run them like any MaxText recipe:

```bash
./primus-cli direct -- train pretrain --config examples/maxtext/configs/MI355X/qwen3_30B_A3B-bf16-deepep-pretrain.yaml
```

With `use_turbo_deepep_dispatch: true`, `primus-cli` starts one process per GPU under torchrun. For several nodes, start
the same command on every node with `NNODES`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` set (for example from Slurm), and
set your cluster's RCCL network variables (`NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`, `NCCL_SOCKET_IFNAME`, ...).

**Requirements**
- A Primus-Turbo built for JAX with the JAX DeepEP features: sized receive buffers (`moe_dispatch(num_worst_tokens=...)`),
  MoE permute/unpermute, the named dispatch handle and, for the fp8 recipes, `moe_dispatch_fp8`. Images built before these
  landed fail at startup (import error, or `requires a primus_turbo package that provides it`). Use a newer image, or
  rebuild Primus-Turbo in the container (`REBUILD_PRIMUS_TURBO=1`).
- MaxText with `route()` / `_moe_body()` in `RoutedMoE`: the `third_party/maxtext` pinned by Primus.
  `rocm/jax-training:maxtext-v26.11` carries that commit (`57de8f3d`) at `/workspace/maxtext`. The MaxText fork in
  earlier `rocm/jax-training` images lacks them, so with those leave `MAXTEXT_PATH` unset or point it at
  `third_party/maxtext`.

## 3. Configuration keys

| Key | Default | What it does |
|---|---|---|
| `use_turbo_deepep_dispatch` | `false` | DeepEP dispatch/combine for the MoE layers. Needs `sparse_matmul: true`, bf16 `dtype`, `ici_expert_parallelism` >= 2, no tensor parallelism. |
| `ici_expert_parallelism` | | 8 (one node). Across nodes: 8 with `ici_fsdp_parallelism` = the number of nodes, `num_slices: 1`, every axis in `ici_*`. |
| `turbo_deepep_num_cu` | `64` | CUs for the DeepEP kernels. The single-node recipes use 128-160. DeepEP across nodes (EP16/EP32): at most 32. |
| `ragged_buffer_factor` | | Grouped-GEMM rows per GPU as a multiple of the balanced (token, expert) pairs. Pairs over it are dropped before the dispatch. `<= 0`: worst case, never drops. |
| `turbo_deepep_fp8_dispatch` | `false` | Tokens travel as fp8 (1x128 block scales); gradients stay bf16. The fp8 recipes turn it on. |
| `remat_extra_saved_names` | `[]` | Add `deepep_dispatch` to keep the dispatch outputs for the backward pass. Otherwise every remat policy runs the dispatch a second time in the backward pass. |
| `log_required_ragged_buffer_factor` | `false` | Logs, per step and MoE layer, the factor the busiest GPU needed. Use it to size `ragged_buffer_factor` for real routing. |
| `expert_balance` | `false` | Forced balanced routing, for benchmarks only. |

## 4. Multi-node notes

- **Async collectives.** The single-node DeepEP recipes run XLA's collectives synchronously
  (`--xla_gpu_disable_async_collectives=...`); with little FSDP traffic on one node that is faster. Do not copy that
  flag into multi-node configs: with FSDP across nodes it exposes all cross-node weight traffic (Qwen3-235B, 4 nodes:
  850 instead of 1,124 tokens/s/device). The multi-node recipes use async, combined and pipelined collectives.
- **RCCL protocol on MI325X.** With `rocm/jax-training:maxtext-v26.10`, multi-node MaxText training hangs in its first step
  with RCCL's LL/LL128 protocols over GPU-direct RDMA. The MI325X recipes set `NCCL_PROTO: "Simple"`.
- **DeepEP across nodes (EP16, EP32), experimental.** DeepEP can also span nodes over RDMA (rocSHMEM), but:
  - it needs a Primus-Turbo built with rocSHMEM (`ROCSHMEM_HOME`, `MPI_HOME`); `rocm/jax-training:maxtext-v26.11` has one,
    earlier released images compile it out;
  - rocSHMEM's GPU-direct backend works on mlx5 NICs (`ROCSHMEM_GDA_PROVIDER=mlx5`), but not with the ionic and bnxt_re
    drivers we tested;
  - its kernels must stay at <= 32 CUs.

  It trains correctly, but on MI325X it was slower than EP8 x FSDP (Qwen3-235B, 4 nodes: 640 vs 1,124
  tokens/s/device), mostly because the busiest GPU sets the pace under real routing. With perfectly balanced routing,
  EP16 ran 73% faster.

## 5. Limitations and tips

- **Load imbalance.** Under real routing some GPUs receive several times their balanced share of tokens early in
  training. `ragged_buffer_factor` caps the work per GPU, but pairs over it are dropped; check
  `log_required_ragged_buffer_factor` on your data before lowering it.
- **Data packing.** With one process per GPU, each data loader packs only its own sequences. In the Qwen3-235B C4 run,
  DeepEP's batches held 7.7% fewer real tokens than FSDP's. MaxText's `Tokens/s/device` counts padding; compare
  `total_weights` (non-padding tokens) per second instead.
- **Attention numerics.** The DeepEP recipes use fp32 atomics for the attention backward (`NVTE_CK_IS_V3_ATOMIC_FP32: "1"`).
  With bf16 atomics, a DeepSeek-V2 run went NaN after 641 steps on real data.
- **Overriding model keys.** Keys set by the MaxText model file (for example `load_balance_loss_weight` for Qwen3) are
  not overridden by Primus YAML or CLI overrides. Use `override_model_config: true` plus the environment variable
  `M_<KEY>` (for example `M_LOAD_BALANCE_LOSS_WEIGHT=0.01`), and check the `Config param <key>:` line in the log.

## Related documentation

- [MoE training deep-dive](moe-training.md): MoE optimizations for the Megatron backend.
- [Multi-node networking](multi-node-networking.md).
- [Backend patch notes](../06-developer-guide/backend-patch-notes.md): every MaxText patch and config key in detail.
