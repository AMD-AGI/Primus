# Round 3 summary (English)

See `ROUND3_REPORT_en.md` for details; all numbers are identical to the Chinese version.

## Patch v2 (`fused_lora_opt_v2.patch`, base `3cd969ab5`, includes v1)
* New: the device seed is saved as a tensor for recompute (A1); runtime-accurate `[LoRA-AUDIT]` with fallback reasons (A2); rank 129-256 runs on narrow-tile Triton, retaining 2-4 MiB/adapter (v1 fallback path 66 MiB, stock 98-100 MiB) (A3); p>=1 fallback, int32 margin, chunked torch path for huge T (A6); **fix of the old hash's weak serial correlation** (one more mixing round; final code: 0 of 108 ACF tests with |z|>4) (A5).
* Tests: v2 tree 106 passed (52 old + 54 new); a fresh apply to `3cd969ab5` also passes 106; the unpatched tree fails 9 (rank 129/255/256 crashes 6, graph mask frozen 2, hash serial correlation 1), the v1-patched tree fails 1.

## Performance (exclusive, n>=4, Llama-3-8B r32 mbs4 gbs4)
| item | result |
|---|---|
| core p=0.05 | native 310.0 -> v1 276.7 (1.120x) / v2 277.5 (1.117x) |
| core p=0 | 295.9 -> 272.9 (1.084x) / 273.0 (1.084x) |
| p scan (2-way) | p=0 1.065x; 0.05/0.1/0.2/0.3/0.5: 1.096/1.094/1.097/1.094/1.098x (a step, no slope) |
| FP8 | hybrid 1.140x, e4m3-tensorwise 1.129x |
| TP=2 / PP=2 | 0.993x (static fallback, parity) / 1.112x |
| long sequence | 8192: 1.081x; 16384: 1.080x |
| rank x alpha | 1.057-1.115x; alpha=r is faster (`scale==1` skips small kernels) |
| other models (random init) | Mistral-7B 1.108x, Qwen2.5-14B 1.074x, Qwen2.5-7B 1.102x, Llama-3.2-3B 1.100x, Llama-3.2-1B 1.086x, Phi-3-mini (no turbo) 1.019x, Qwen3-32B (no turbo) 1.024x |
| rocprofv3 (single adapter fwd+bwd) | kernels 21.0->19.1 (r16) / 22.0->20.1 (r128); busy -11.3% / -8.7%; read traffic -19.6% / -17.8%; write traffic -38.4% / -35.3% |

## Key findings
* **CUDA graph**: the unpatched fused path freezes the mask under TE graphs (only 4 distinct masks in 40 steps), v2 refreshes every step (38); loss over 400 steps / 4 seeds shows no difference.
* **MoE 4 s stall root cause**: a one-time lazy load of a hipBLASLt GEMM code object (inside `te_general_grouped_gemm`, HSA loader/comgr); native pays the same cost in steps 1-2, fused moves it to a random step, 60-step totals are equal (net cost 0).
* **Phi-3 / Qwen3-32B crashes**: native crashes with turbo-attention as well, unrelated to fusion; both run with turbo-attention off.

## Open / unverified
e2e resume training (Primus itself is broken for LoRA), `_MAX_TRITON_NUMEL` e2e, repro on small MoEs and the warm-up mitigation, reason for the 3-way vs 2-way table difference, mechanism ablation for B7.

## PR advice
Merge v2 + tests; document that the gain comes from fewer kernels / less memory traffic; do not advertise MoE speed-ups and mention the one-off stall; file the turbo-attention crashes separately; CUDA graph requires v2.
