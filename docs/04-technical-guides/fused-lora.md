# Fused LoRA on Primus (Megatron PEFT)

Opt-in fused LoRA path for Primus Megatron SFT, based on the LoRAFusion paper
ideas (kernel fusion of memory-bound LoRA ops) and validated on AMD Instinct MI355X.

| Item | Value |
|---|---|
| Feature branch (author) | `feat/lora_fusion` |
| Config flag | `lora.use_fused_lora: true` |
| Core module | `primus/backends/megatron/peft/fused_lora.py` |
| A/B configs | `examples/megatron/configs/fused_lora_ab/` |
| Unit tests | `tests/unit_tests/megatron/peft/test_fused_lora*.py` |

## 1. Why fused LoRA?

LoRA adds &lt;1% parameters but can still cost ~40% throughput, because the skinny
LoRA projections repeatedly touch large activations (memory-bandwidth bound).
The LoRAFusion paper (EuroSys '26) shows that fusing those memory-bound ops
cuts DRAM traffic ~34–37% and can give ~1.2–1.4× kernel speedups; multi-LoRA
scheduling is a separate layer (not in this Primus path yet).

Primus implements the **kernel-fusion** half: fuse dropout + skinny GEMMs on the
LoRA branch while leaving the large frozen base GEMM alone.

## 2. What this PR includes

### Author branch (`feat/lora_fusion`)

1. Opt-in fused LoRA adapter (`lora.use_fused_lora`).
2. Triton path that fuses dropout into skinny LoRA GEMMs.
3. Kernel micro-benchmarks under `benchmark/kernel/lora/`.
4. Native/fused A/B YAML configs, including XSum Llama-3.1-8B pairs.
5. XSum dataset formatter for SFT A/B runs.

### Validation patch (v2, on top of `3cd969ab`)

Fixes found while verifying the author implementation on **8× MI355X**
(torch 2.15 + ROCm 10.3 rc, Triton 3.9, TE 2.21.dev, primus-turbo 0.8.1.dev5):

| Issue | Symptom | Fix |
|---|---|---|
| Rank 129–256 + dropout &gt; 0 | Triton `OutOfResources` (shared mem) | Narrow-tile Triton for 129–256; torch fallback above 256 |
| CUDA/HIP graph replay | Dropout mask frozen (host seed baked into graph) | Device-side seed tensor + in-kernel scramble |
| Weak mask hash | Serial correlation in keep-mask | Extra xorshift/multiply mix round |
| Audit log | Static, not path-accurate | Runtime `[LoRA-AUDIT]` with fallback reasons |
| Huge token counts | Peak memory blow-up on torch path | Chunked torch fallback |

## 3. MI355X results (exclusive runs)

Llama-3-8B, r=32, mbs=4, gbs=4, seq=2048 unless noted. Speedup = native / fused step time.

| Setup | Speedup |
|---|---|
| Core, dropout p=0.05 | **1.117×** (310.0 → 277.5 ms) |
| Core, p=0 | 1.084× |
| FP8 hybrid / e4m3 | 1.140× / 1.129× |
| PP=2 | 1.112× |
| TP=2 | 0.993× (fused path falls back: `tp>1`) |
| seq 8192 / 16384 | 1.081× / 1.080× |
| Other dense (random init) | Mistral-7B 1.108× … Qwen2.5-14B 1.074× |
| Llama-3.1-70B (DP4, recompute, seq 1024) | ~1.038× |
| MoE Qwen3-30B-A3B | ~0.99× (expert adapters fall back) |

rocprofv3 (Llama-3-8B, p=0.05): GPU kernel time −9.8%; LoRA-branch kernels
1663→1151; DRAM traffic −189.9 GiB/step; `max_memory_allocated` 68.84→56.44 GiB
when p&gt;0.

Correctness: 106 unit tests pass after applying v2; 216-case rank×p×dtype sweep
has 0 crashes (unpatched had 60). Graph mask witness: native/v2 refresh every
step; unpatched fused freezes under TE graphs.

## 4. How to enable

```yaml
# in SFT trainer / peft config
lora:
  use_fused_lora: true
```

A/B example configs:

```bash
# native baseline
examples/megatron/configs/fused_lora_ab/ab_base.yaml
examples/megatron/configs/fused_lora_ab/xsum_llama3.1_8B_native.yaml

# fused
examples/megatron/configs/fused_lora_ab/ab_fused.yaml
examples/megatron/configs/fused_lora_ab/xsum_llama3.1_8B_fused.yaml
```

Run unit tests:

```bash
python -m pytest -q tests/unit_tests/megatron/peft/
# expect: existing fused_lora tests + test_fused_lora_v2.py (106 total on the
# validated tree that includes both suites)
```

## 5. Known limitations

- **MoE**: expert adapters fall back (`moe_expert`); no steady-state speedup.
  Fused runs with p&gt;0 may show a one-time ~4 s stall from lazy hipBLASLt GEMM
  load inside `te_general_grouped_gemm` (native pays the same in early steps;
  60-step totals match).
- **TP &gt; 1**: fused path falls back; parity preserved, no speedup.
- **CUDA graph**: use the v2 device-seed path; do not ship the unpatched host-seed
  fused kernel under graphs.
- Validated on **MI355X only**. Gains are largest when compute ≫ memory bandwidth.
- End-to-end Primus `load=` resume for LoRA was already broken on native; only
  module-level resume was checked.

## 6. Mapping to the LoRAFusion paper (share notes)

Paper claim (NVIDIA H100, multi-LoRA system): up to **1.96×** E2E vs Megatron,
**1.39×** fused kernel alone. Primus today ships the fused-kernel idea on ROCm;
measured E2E on MI355X for a single-adapter SFT step is ~**1.08–1.14×** for dense
8B-class models—consistent with “kernel-only” gains, not the paper’s full
multi-LoRA scheduler stack.

For a plain-language briefing of the paper itself, see the Chinese paper PDF /
PPT used in the validation package (not checked into this repo).

## 7. References

- LoRAFusion paper: https://doi.org/10.1145/3767295.3769331 / arXiv:2510.00206
- Upstream code artifact: https://github.com/CentML/lorafusion
- Author Primus branch: `feat/lora_fusion` @ `3cd969ab`
- Results checked into this repo:
  [`fused-lora-results/`](./fused-lora-results/) — `ROUND3_SUMMARY_en.md`,
  core timing summary, and the author’s sweep PPT (EN/ZH)
