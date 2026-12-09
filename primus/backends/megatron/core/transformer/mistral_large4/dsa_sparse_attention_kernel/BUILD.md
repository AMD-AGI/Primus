# Top-k sparse attention kernels: sources and build

Four code objects for gfx950 (MI355X), built with FlyDSL from the Python kernel sources in this directory. The model
loads the shipped objects (`kernel.py`); nothing here is compiled at run time.

| Code object | Role | Source |
|---|---|---|
| `k2v0_mask.co` | the top-k indices as a per-row bitmask of the keys | `k2v0_mask.py` |
| `k2v0_fwd.co` | the forward: attention over the masked keys, the output and the log-sum-exp | `k2v0_fwd.py`, `k2v0_attn_helper.py` |
| `k2v0_delta.co` | the backward's row term (output · output gradient) | `k2v0_bwd.py` |
| `k2v0_kvqo.co` | the backward: dk and dv (key-outer workgroups), then dq (query-outer) | `k2v0_kvqo.py`, `k2v0_bwd.py`, `k2v0_qo.py`, `k2v0_attn_helper.py` |

`k2v0_abi.py` is the launch layout `kernel.py` packs each kernel's arguments by; `check_abi.py` holds it to each
built object's own notes.

## Rebuild

Needs FlyDSL 0.5 (its Python package; built and checked with 0.5.5), ROCm's LLVM tools (`clang`, `llvm-nm`,
`llvm-objdump`, `llvm-readelf`) and two unchanged files of AMD-AGI/Primus-Turbo at commit
`badfdfaefd100a1644062734724c5a32013c287c` (Primus's Primus-Turbo pin), which the adapted sources import at build
time. The training image has all three: `BUILD.sh` takes the interpreter `python3`, the LLVM under
`$ROCM_PATH/llvm` (or `$ROCM_PATH/lib/llvm`, `/opt/rocm/llvm`, the ROCm SDK's `_rocm_sdk_devel/lib/llvm` in the
interpreter's packages), and the installed `primus_turbo` package's own files when that package was built from the
commit above. `K2V0_COMPILER_PYTHON`, `ROCMLLVM` and `K2V0_SEED_ROOT` override each. A job in the image rebuilds the
four objects, from the repository's root, into a new directory `$OUT`:

```bash
P=$(mktemp -d) && git -C "$P" init -q && \
  git -C "$P" fetch -q --depth 1 https://github.com/AMD-AGI/Primus-Turbo badfdfaefd100a1644062734724c5a32013c287c && \
  git -C "$P" checkout -q FETCH_HEAD && \
  K2V0_SEED_ROOT="$P" bash primus/backends/megatron/core/transformer/mistral_large4/dsa_sparse_attention_kernel/BUILD.sh "$OUT"
```

(Without `K2V0_SEED_ROOT` the build uses the installed `primus_turbo` when it was built from that commit, and stops
otherwise.) `BUILD.sh` compiles on the CPU only (FlyDSL's compile-only mode, which links each code object in
process; a no-op runtime library from `k2v0_noop_runtime.c` for the compiler's launch library), stops if a kernel
calls anything but a device intrinsic (so no device library is linked) or widens a value with a fast-math flag,
checks each object against `k2v0_abi.py`, and records the compiler's and toolchain's versions with every object's
sha256 in `$OUT/BUILD_RECORD.txt`. The new objects replace the four here, with their `SHA256SUMS` lines.

The objects shipped here were built in the training image with Primus-Turbo `badfdfae`: FlyDSL 0.5.5, linked in
process, with the ROCm SDK's LLVM (AMD clang 23.0.0git) as the toolchain, from these sources and `BUILD.sh` as they
stand, seeded from the image's installed Primus-Turbo. A build of the same sources outside the image with FlyDSL
0.5.5 gives byte-identical objects. The port from FlyDSL 0.3.4.1 changed what FlyDSL 0.5 needs and nothing of the
kernels' tiling, launch layout or outputs:

- FlyDSL 0.5 gives a conversion without a fast-math flag the module's fast-math hint (0.3 left it unflagged).
  The two-term packs (`k2v0_bwd.py`, `k2v0_qo.py`) take `value - widen(round(value))`; with a flagged widening the
  backend folded that difference away (and the key-outer body spilled 75 registers). Their widening is now an exact
  `fpext`, as it was under 0.3, and `build_kernels.py` refuses a flagged one.
- The binary stage is FlyDSL's own `fly-emit-gpu-binary` (in-process LLD, no `ld.lld`), with the device libraries
  bundled in the wheel: the empty bitcode directory the 0.3 build pointed the compiler at is gone.
- The compiler's launch library binds 28 runtime symbols (22 before); `BUILD.sh` checks the no-op library against it.
- The seed's two imported files changed only by additions (`buffer_ops.py`: an optional base offset;
  `prims.py`: `atomic_max`); the three files the sources were adapted from changed by features they do not take.

What FlyDSL 0.5's LLVM does differently with the same kernels, seen in the CPU build: the forward spills 31 scalar
registers into vector-register lanes (no scratch memory), and FlyDSL 0.5 ignores the `lsr-drop-solution` option
the sources set (that LLVM has no such option; FlyDSL warns). The rebuilt objects' speed is measured on the GPU.

## Provenance and licences

- `k2v0_fwd.py`, `k2v0_bwd.py`, `k2v0_qo.py`, `k2v0_attn_helper.py` are adapted from Primus-Turbo's FlyDSL attention
  kernels (themselves adapted from FlyDSL) at commit `d7ae81a26d04fd6044be44cbd640e3a812e02f6b` and ported to the
  commit above; each keeps its Apache-2.0 header (Copyright © Advanced Micro Devices, Inc.; FlyDSL Project
  Contributors) and lists what was changed. The code objects built from them are
  derived from them too. `LICENSE-APACHE` is that licence's text.
- `kernel.py`, `k2v0_mask.py`, `k2v0_kvqo.py`, `k2v0_abi.py`, `build_kernels.py`, `check_abi.py`,
  `k2v0_seedload.py`, `k2v0_noop_runtime.c`, `k2v0_noop_runtime.map` and `BUILD.sh` were written for this work and are
  under Primus's licence (MIT, `LICENSE` at the repository's root).
