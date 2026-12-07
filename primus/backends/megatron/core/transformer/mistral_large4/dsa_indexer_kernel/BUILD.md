# DSA indexer kernels: sources and build

Two code objects for gfx950 (MI355X), each assembled from text that a generator in this directory emits. The
generators are deterministic, import only the standard library and read no file; the model never runs them.

| Code object | Kernel | Source | Generator | Launch |
|---|---|---|---|---|
| `k1v0.co` | `k1v0_score` | `k1v0.s` | `gen_k1v0.py` | grid (s/256, s/64), 256 threads, 131,840 bytes of LDS |
| `k1c2_select.co` | `k1c2_select` | `k1c2_select.s` | `gen_k1c2_select.py` | grid (s), 64 threads, no LDS |

`k1v0_score` writes the fp32 causal score matrix `sum_h relu(q_h . k) * w_h` (`-inf` past each query's position)
into the shared workspace; `k1c2_select` picks each row's top 2048 into the int32 output. `kernel.py` launches both
on the current stream with nothing allocated between them.

Rebuild (ROCm's LLVM; nothing here runs on a GPU):

```bash
set -e
cd primus/backends/megatron/core/transformer/mistral_large4/dsa_indexer_kernel
LLVM=${ROCM_PATH:-/opt/rocm}/llvm/bin
sha256sum -c SHA256SUMS                 # the shipped files are the ones recorded
for k in k1v0 k1c2_select; do
  python3 gen_$k.py | cmp - $k.s        # the source is what its generator emits
  $LLVM/clang -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx950 -c $k.s -o /tmp/$k.o
  $LLVM/ld.lld -shared /tmp/$k.o -o /tmp/$k.co
done
```

The rebuilt `/tmp/$k.co` are not byte-equal to the shipped ones: every section is, except `.comment`, which names
the toolchain (the shipped objects were assembled with AMD's LLVM 24, `AMD LLD 24.0.0`), and the ELF header's flags
(the target ID) are equal. The test below compares them that way; the training image's ROCm LLVM was checked.
`tests/unit_tests/backends/megatron/mistral_large4/test_mistral_large4_dsa_indexer_kernel.py` runs this rebuild
where the LLVM is present and compares the sections.

## Provenance and licence

- `gen_k1v0.py`, `k1v0.s`, `k1v0.co`: the tile's mechanics (argument loads and work split, buffer descriptors, the
  LDS-DMA load and fragment reads, the MFMA groups, the kernel descriptor block) are adapted from the schedule of
  AITER's kernel `bf16gemm_bf16_tn_256x256`; both texts carry AITER's MIT notice (Copyright © Advanced Micro
  Devices, Inc.).
- `gen_k1c2_select.py`, `k1c2_select.s`, `k1c2_select.co`, `kernel.py`: written for this work.
- Everything here is under Primus's licence (MIT, `LICENSE` at the repository's root).
