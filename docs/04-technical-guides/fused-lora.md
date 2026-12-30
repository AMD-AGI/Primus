# Fused LoRA (Megatron SFT)

`lora.use_fused_lora` is an opt-in path for Megatron-native LoRA fine-tuning that runs the adapter
side branch in two kernels instead of five. It follows the kernel half of LoRAFusion
([EuroSys '26](https://doi.org/10.1145/3767295.3769331), [arXiv 2510.00206](https://arxiv.org/abs/2510.00206)).
The adapter weights, the state dict and the checkpoint format do not change: only the forward and
backward of each adapted linear do.

On MI355X it cuts the step time of Llama 3.1 8B LoRA SFT by about 10% and of Llama 3.1 70B by 5 to 7%,
with the loss staying with the native run (see [Measured on MI355X](#measured-on-mi355x)).

## Enabling it

```yaml
lora:
  enabled: true
  dim: 16
  alpha: 32
  dropout: 0.05
  dropout_position: pre
  use_fused_lora: true
```

The flag applies to dense, non-expert adapters at tensor-parallel size 1 with dropout before the adapter
(`dropout_position: pre`). Data and pipeline parallelism are fine. Every other adapter keeps the stock
path (see [Fallbacks](#fallbacks)).

| Environment variable | Effect |
|---|---|
| `PRIMUS_FUSED_LORA_DROPOUT_GEMM` | `0` / `false` / `off` / `no` keeps dropout out of the Triton GEMMs: `dropout(x)` is materialised on the torch path instead, the rest of the fused path stays on. For debugging and A/B runs. Read at import. Default: on. |

Example configs live in `examples/megatron/configs/fused_lora_ab/`:

| Config | Model / data | Differs only in |
|---|---|---|
| `xsum_llama3.1_8B_native.yaml`, `xsum_llama3.1_8B_fused.yaml` | Llama 3.1 8B on XSum, rank 16, dropout 0.05, packed, 100 steps | `use_fused_lora` |
| `ab_base.yaml`, `ab_fused.yaml`, `ab_base_do05.yaml`, `ab_fused_do05.yaml` | Llama 3 8B on Alpaca, rank 32, packed | `use_fused_lora`, `dropout` (0 or 0.05) |

```bash
GPUS_PER_NODE=1 bash runner/primus-cli direct -- train posttrain \
  --config examples/megatron/configs/fused_lora_ab/xsum_llama3.1_8B_fused.yaml
```

## What it changes

A LoRA linear computes `Y = XW + (alpha / r) * dropout(X) A B` with the frozen weight `W` (`K x N`) and the
trainable `A` (`K x r`) and `B` (`r x N`). The stock `LoRALinear` runs the side branch as five ops, each a
round trip of a full activation through memory: dropout (writes `x_hat` and a mask), the down projection,
the up projection (writes a `T x N` tensor), the scale, and the add. The adapter adds well under 1% of the
layer's FLOPs (about 0.65% at rank 16 for Llama 3.1 8B `linear_qkv`), but these memory-bound passes make
LoRA layers noticeably slower than the frozen linear they wrap.

The fused path cuts the graph at `S = dropout(X) A`, the only small (`T x r`) tensor in the chain:

* **Kernel A** (Triton) reads `X` once and computes dropout and the down projection together. The keep
  mask is a hash of `(seed, element index)`, so no mask and no `x_hat` is stored.
* **Kernel B** is one GEMM with `beta = 1` that reads the frozen layer's output `Y0` and writes
  `Y0 + (alpha / r) * S B`: no `T x N` intermediate, no scale pass, no add pass. The result goes in place
  into `Y0` when autograd allows that (a plain tensor or an ordinary view). Transformer Engine's linear
  layers return their output as a view that autograd does not let callers modify in place, so with TE
  base layers the result goes to a new `T x N` tensor; the memory traffic is the same either way.
* **Backward**: the scale is folded into the rank-`r` tensors, so `dY` is read by two skinny GEMMs and
  never rewritten; `dA` and `dX` regenerate the dropout mask from the seed. Nothing of size `T x K` is
  saved for dropout; backward only needs `X`, which the frozen layer keeps anyway.

For Llama 3.1 8B `linear_qkv` at 8192 tokens a byte-count model (no caches) puts the forward traffic of
the side branch at about 839 MB for the stock path and 269 MB fused. The end-to-end gain is smaller
because the frozen GEMMs are unchanged. The frozen GEMM itself stays in Transformer Engine or
Primus-Turbo, so this path does not change the FP8 or MXFP4 base GEMM; the price is one extra
read and write of `Y`. Only FP8 was validated end to end.

There is no multi-adapter scheduler (LoRAFusion's second half): Primus trains one adapter per job.

### Dropout mask

The mask is a pure function of `(seed, flat element index)`; the Triton kernels and the torch fallback
compute the same 32-bit hash, so they produce bit-identical masks. A new seed is drawn for every call on
the device RNG stream and handed to the kernels through a pointer, so under CUDA/HIP graphs every replay
gets a fresh mask, and the torch fallback does not synchronise with the host. Activation recompute
redraws the same seed because torch and Megatron checkpointing restore the device RNG state.

The mask is a different random stream from `nn.Dropout`'s, so a fused run is not bit-identical to a
native run with the same seed; the loss differs at noise level (see the tables below).

## Fallbacks

| When | What happens |
|---|---|
| At model build: expert (MoE) adapter, tensor-parallel size > 1, a2a or sequence-parallel adapter communication, a non-identity adapter activation, CPU offloading, a dropout module other than `nn.Dropout`, `dropout_position: post` with dropout > 0 | The layer keeps the stock `LoRALinear`. |
| At model build: the Transformer Engine op fuser is on (`use_transformer_engine_op_fuser`) | The layer keeps `TEFusedLoRALinear`; a warning says `use_fused_lora` is ignored. |
| Per call: dtype mismatch between input, output and adapter, a non-contiguous base output, a dropout p too close to 1 for the 24-bit threshold (p > 1 - 2^-25) | That call runs the stock adapter math. |
| Per call: rank > 256, fp32 activations, non-contiguous input, more than 2^31 - 2^14 elements, no Triton tile config fits the GPU, or `PRIMUS_FUSED_LORA_DROPOUT_GEMM=0` | Dropout runs on the torch path (`dropout(x)` is materialised, so the memory saving is smaller); the fused epilogue and backward stay. |

The Triton tile sizes are chosen once per (rank bucket, dtype, GPU) by launching each kernel on a tiny
problem with a list of candidate tiles, largest first, until one compiles and fits. The first candidates
are the ones a sweep picked on MI355X (160 KB of LDS per CU). On MI300X (64 KB) ranks up to 64 use the
same tiles, ranks 65 to 128 use a smaller K tile in the forward kernel, and ranks 129 to 256 use smaller
forward and weight-gradient tiles. Only out-of-resources and compilation errors move on to the next
candidate; other errors are raised. Inside a graph capture an unprobed bucket takes the torch dropout
path, since probing is not allowed there.

After the first forward pass each rank logs one line, for example:

```
[LoRA-AUDIT] fused LoRA runtime summary (first forward of every fused-eligible adapter): wrappers=128 paths={'triton_dropout': 128} static_fallbacks(not wrapped as fused)={}
```

`paths` counts the sub-path each adapter took (`p0`: no dropout, `triton_dropout`, `torch_dropout`, or
`fallback:<reason>`). The per-layer decisions are logged at DEBUG level.

## Measured on MI355X

Setup: `rocm/primus:v26.11`, one node of MI355X, LoRA rank 16, alpha 32, dropout 0.05 on `linear_qkv`,
`linear_proj`, `linear_fc1` and `linear_fc2`, bf16, packed sequences, Primus-Turbo on, turbo attention off,
TP = PP = 1, 100 steps. Llama 3.1 8B uses micro-batch 2 (global batch 2 on one GPU, 16 on eight GPUs);
Llama 3.1 70B uses micro-batch 1, global batch 8 and full activation recompute. Step time is the mean of
steps 10 to 100. "Faster" is the step-time reduction `(native - fused) / native`. These runs used the
first version of the fused kernels; later revisions changed the mask hash (same number of operations) and
the tile selection (same tiles on MI355X) and were not re-timed end to end.

Llama 3.1 8B, one GPU:

| Dataset | Seq | Native ms | Fused ms | Faster | Native ktok/s | Fused ktok/s | Final loss native / fused |
|---|---|---|---|---|---|---|---|
| Alpaca | 1024 | 104 | 94 | 10.1% | 19.7 | 21.9 | 1.225 / 1.226 |
| Alpaca | 2048 | 164 | 147 | 10.7% | 24.9 | 27.9 | 1.035 / 1.035 |
| Alpaca | 4096 | 318 | 286 | 10.0% | 25.7 | 28.6 | 1.265 / 1.266 |
| Alpaca | 8192 | 678 | 614 | 9.6% | 24.2 | 26.7 | 1.166 / 1.167 |
| XSum | 1024 | 105 | 95 | 9.7% | 19.5 | 21.6 | 1.190 / 1.193 |
| XSum | 2048 | 165 | 148 | 10.4% | 24.9 | 27.8 | 1.490 / 1.469 |
| XSum | 4096 | 322 | 287 | 11.1% | 25.4 | 28.6 | 1.551 / 1.545 |
| XSum | 8192 | 683 | 613 | 10.3% | 24.0 | 26.7 | 1.396 / 1.393 |

Llama 3.1 8B, eight GPUs (data parallel 8):

| Dataset | Seq | Native ms | Fused ms | Faster | Final loss native / fused |
|---|---|---|---|---|---|
| Alpaca | 1024 | 111 | 100 | 9.7% | 1.219 / 1.219 |
| Alpaca | 2048 | 170 | 152 | 10.6% | 1.205 / 1.205 |
| Alpaca | 4096 | 328 | 295 | 10.2% | 1.138 / 1.138 |
| Alpaca | 8192 | 693 | 624 | 9.9% | 1.116 / 1.116 |
| XSum | 1024 | 107 | 101 | 6.1% | 1.276 / 1.279 |
| XSum | 2048 | 167 | 150 | 10.4% | 1.172 / 1.170 |
| XSum | 4096 | 333 | 304 | 8.9% | 1.196 / 1.193 |
| XSum | 8192 | 681 | 613 | 10.0% | 1.265 / 1.262 |

Llama 3.1 70B, eight GPUs (data parallel 8, full recompute; sequence 8192 was not run):

| Dataset | Seq | Native ms | Fused ms | Faster | Final loss native / fused |
|---|---|---|---|---|---|
| Alpaca | 1024 | 478 | 455 | 4.9% | 1.222 / 1.222 |
| Alpaca | 2048 | 843 | 789 | 6.4% | 1.172 / 1.170 |
| Alpaca | 4096 | 1673 | 1568 | 6.3% | 1.188 / 1.188 |
| XSum | 1024 | 477 | 457 | 4.2% | 1.162 / 1.177 |
| XSum | 2048 | 836 | 784 | 6.2% | 1.087 / 1.094 |
| XSum | 4096 | 1662 | 1549 | 6.8% | 1.062 / 1.066 |

Reading the numbers:

* The gain is smaller at 70B because LoRA is a smaller share of a wider layer: the adapter adds
  `r * (d_in + d_out)` work against `d_in * d_out` for the frozen GEMM. At Alpaca, sequence 4096, fusion
  removes 25.6 us per token at 70B against 3.9 us at 8B, but a 70B step costs 10.5x more per token.
* Full activation recompute dilutes the gain where LoRA is a large share: at 8B (XSum, sequence 1024) it
  drops from 9.7% to 4.3%, because the second forward pass is almost all frozen GEMM. At 70B turning
  recompute off speeds the step up by about 30% but leaves the gain near 5% (4.2% to 5.2%).
* The final-step loss differs by at most 0.021 (one-GPU XSum, two sequences per step) and by 0.003 or
  less on the eight-GPU Alpaca runs; over steps 81 to 100 the mean absolute gap stays under 0.012 except
  in the 8B recompute ablation (0.024). The masks come from different random streams (see
  [Dropout mask](#dropout-mask)).

A whole-step `rocprofv3` trace (Llama 3 8B, rank 32, dropout 0.05, one GPU, measured on a pre-release
ROCm 10.3 / PyTorch 2.15 stack) shows where the time goes: the LoRA side branch drops from 1663 kernels
and 68.6 ms to 1151 kernels and 36.2 ms per step (GEMM, attention, norm and RoPE kernels are unchanged),
GPU kernel time per step falls 9.8%, DRAM read+write traffic falls by 190 GiB per step, and peak allocated
memory falls from 68.8 to 56.4 GiB (no change at dropout 0, where nothing is saved for dropout anyway).

On MI300X (`tasimage/primus` weekly image) the kernel benchmark below gives 1.09x for the adapter forward +
backward of the four Llama 3 8B linears at 4096 tokens, rank 16, dropout 0.05 (7.49 ms stock, 6.90 ms
fused, adapter overhead over the frozen linears 35.5% -> 24.7%). End-to-end training has not been timed on
MI300X.

## Limitations

* **MoE**: expert adapters always take the stock path. On Qwen3-30B-A3B there is no steady-state speedup
  (about 0.99x). Fused runs with dropout > 0 showed a one-time stall of about 4 s in one step, traced to a
  lazy load of a hipBLASLt GEMM code object inside `te_general_grouped_gemm`; native runs pay the same
  cost in their first steps, so 60-step totals were equal.
* **Tensor parallelism**: TP > 1 takes the stock path (no speedup, same numerics).
* **Not bit-identical to native**: see [Dropout mask](#dropout-mask).
* End-to-end performance was measured on MI355X only (MI300X: kernel benchmark only).

## Kernel benchmarks and tests

```bash
# adapter forward + backward, stock vs fused, per Llama-3-8B linear
python benchmark/kernel/lora/bench_fused_lora.py --tokens 8192 --rank 16 --dropout 0.05
# the three dropout GEMM kernels against their torch composition
python benchmark/kernel/lora/bench_dropout_gemm.py --tokens 8192 --rank 16 --dropout 0.05
# unit tests (the kernel tests need Triton and a ROCm GPU; the wiring tests need Megatron and TE)
python -m pytest tests/unit_tests/megatron/peft/
```

Both benchmarks check the fused results against the stock math before timing, and time every arm the
same way (CUDA graphs, or eagerly for all arms if a capture fails).

## References

* Zhu et al., *LoRAFusion: Efficient LoRA Fine-Tuning for LLMs*, EuroSys '26.
  [doi:10.1145/3767295.3769331](https://doi.org/10.1145/3767295.3769331)
* Reference implementation: [CentML/lorafusion](https://github.com/CentML/lorafusion)
* Code: `primus/backends/megatron/peft/fused_lora.py`, `FusedLoRALinear` in
  `primus/backends/megatron/peft/lora_layers.py`, the `use_fused_lora` branch of `LoRA.transform` in
  `primus/backends/megatron/peft/lora.py`.
