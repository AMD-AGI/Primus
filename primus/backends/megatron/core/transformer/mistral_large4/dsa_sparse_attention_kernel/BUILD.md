# Top-k sparse attention kernels: sources and build

Four code objects for gfx950 (MI355X), built with FlyDSL from the Python kernel sources in this directory. The model
loads the shipped objects (`kernel.py`); nothing here is compiled at run time.

| Code object | Role | Source |
|---|---|---|
| `k2v0_mask.co` | the top-k indices as a per-row bitmask of the keys | `k2v0_mask.py` |
| `k2v0_fwd.co` | the forward: attention over the masked keys, the output and the log-sum-exp | `k2v0_fwd.py`, `k2v0_qo.py`, `k2v0_attn_helper.py` |
| `k2v0_delta.co` | the backward's row term (output · output gradient) | `k2v0_bwd.py` |
| `k2v0_kvqo.co` | the backward: dk and dv (key-outer workgroups), then dq (query-outer) | `k2v0_kvqo.py`, `k2v0_bwd.py` |

`k2v0_abi.py` is the launch layout `kernel.py` packs each kernel's arguments by; `check_abi.py` holds it to each
built object's own notes.

## Rebuild

Needs FlyDSL 0.3.4.1 (its Python package) and ROCm's LLVM, and five unchanged files of AMD-AGI/Primus-Turbo at commit
`d7ae81a26d04fd6044be44cbd640e3a812e02f6b`, which the adapted sources import at build time:

```bash
cd primus/backends/megatron/core/transformer/mistral_large4/dsa_sparse_attention_kernel
git clone https://github.com/AMD-AGI/Primus-Turbo /tmp/pt && git -C /tmp/pt checkout d7ae81a26d04fd6044be44cbd640e3a812e02f6b
mkdir -p /tmp/seed/primus_turbo/flydsl/{attention,utils}
for f in attention/flash_attn_fwd_stock.py attention/flash_attn_bwd_stock.py utils/attn_helper_stock.py \
         utils/buffer_ops.py utils/prims.py; do cp /tmp/pt/primus_turbo/flydsl/$f /tmp/seed/primus_turbo/flydsl/$f; done
K2V0_SEED_ROOT=/tmp/seed K2V0_COMPILER_PYTHON=<python with FlyDSL 0.3.4.1> ROCMLLVM=${ROCM_PATH:-/opt/rocm}/llvm \
  bash BUILD.sh /tmp/k2-build
```

`BUILD.sh` compiles on the CPU only (FlyDSL's compile-only mode, a no-op runtime library from
`k2v0_noop_runtime.c`), checks each object against `k2v0_abi.py`, and records the compiler's and toolchain's
versions with every object's sha256 in `/tmp/k2-build/BUILD_RECORD.txt`. The shipped objects were built with FlyDSL
0.3.4.1 and AMD LLVM 24 (`AMD LLD 24.0.0`). The rebuild is not run in CI: FlyDSL is not in the training image.

## Provenance and licences

- `k2v0_fwd.py`, `k2v0_bwd.py`, `k2v0_qo.py`, `k2v0_attn_helper.py` are adapted from Primus-Turbo's FlyDSL attention
  kernels (themselves adapted from FlyDSL), at the commit above; each keeps its Apache-2.0 header (Copyright © Advanced
  Micro Devices, Inc.; FlyDSL Project Contributors) and lists what was changed. The code objects built from them are
  derived from them too. `LICENSE-APACHE` is that licence's text.
- `kernel.py`, `k2v0_mask.py`, `k2v0_kvqo.py`, `k2v0_abi.py`, `build_kernels.py`, `check_abi.py`,
  `k2v0_seedload.py`, `k2v0_noop_runtime.c`, `k2v0_noop_runtime.map` and `BUILD.sh` were written for this work and are
  under Primus's licence (MIT, `LICENSE` at the repository's root).
