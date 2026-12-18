# Primus JAX / MaxText environment in a venv (no docker, no sudo) — v26.11

Reproduces the Primus **v26.11 JAX training Dockerfile**
([`Dockerfile.jax-v26.11`](../../.github/workflows/docker-release/Dockerfile.jax-v26.11))
in a Python virtual environment. Same package pins as the Dockerfile, adapted for
a bare-metal host with no root and no containers.

This is the JAX/MaxText counterpart to `tools/installation/` (the PyTorch /
Megatron / TorchTitan stack). Use this one if you want to run the **JAX MaxText**
training backend of Primus.

## Why it differs from the Dockerfile

| Constraint | Dockerfile | Here |
|---|---|---|
| ROCm | pip `rocm-sdk-*` 10.3.0rc0 → `/opt/venv/.../_rocm_sdk_devel` | same wheels → in-venv `_rocm_sdk_devel` (**no sudo**) |
| GPU arch | gfx942 + gfx950 | **auto-detected** from the host (`rocminfo`/KFD sysfs) for the device wheels and TE runtime; the JAX plugin, TE and Primus-Turbo source builds compile both, as the image does |
| Build dir | container FS | venv on **`$PRIMUS_JAX_BASE`** (persistent); transient sources on `$SRC_DIR` |
| System deps | `apt install ...` | **skipped** (no sudo); documented in the guide's Section 2 |
| MaxText setup | `setup.sh TF=true` (runs `apt`, prompts for a venv) | Python steps only, with the same TF extras (apt is a one-time root action; venv already made) |
| Installer | `uv pip` | `pip` (MaxText's own requirements still go through `uv`) |
| MaxText | commit `57de8f3d…` on `rocm-main`, fetched exactly | same commit, cloned into `$MAXTEXT_DIR` |
| Primus | cloned at commit `b19432de…` (on `release/v26.11`) | same commit, cloned into `$WORKSPACE_DIR/Primus` |
| UCX + OpenMPI | built into `/workspace/ucx-1.18.0`, `/ompi-4.1.6` | same versions, built into `$PRIMUS_JAX_BASE/ucx`, `$PRIMUS_JAX_BASE/ompi` |
| Primus-Turbo | commit `fb5bd77a…` on `main`, built for JAX with rocSHMEM | same commit and build, cloned into `$WORKSPACE_DIR/Primus-Turbo` |
| `LD_LIBRARY_PATH` | blanked at the end of the image | blanked at runtime (`PRIMUS_JAX_KEEP_ROCM_LD=1` for RCCL/TE source builds) |

The key reason no sudo is required: the `rocm-sdk-devel` pip wheel ships a full
ROCm toolchain inside the venv, so we don't depend on system ROCm or apt.

> **Python 3.12+ required (3.12 preferred).** MaxText requires Python ≥ 3.12 (the
> PyTorch recipe works on 3.10; this one does not). 3.12 is preferred because it
> is what the image uses and what this environment is validated on. You do
> **not** need `sudo` or a PPA:
> - The scripts use `python3.12` (preferred) or `python3.13` if on PATH.
> - Otherwise, if [`uv`](https://docs.astral.sh/uv/) is installed, `env.sh`
>   auto-detects a uv-managed `>= 3.12` interpreter and `setup.sh` runs
>   `uv python install 3.12` for you when none exists yet.
> - No `uv`? Install it once (no root) and re-run:
>   `python3 -m pip install --user uv` (or `curl -LsSf https://astral.sh/uv/install.sh | sh`).
> - To force a specific interpreter: `export PRIMUS_PYTHON=/path/to/python3.12`.
>
> On Ubuntu 22.04, `apt install python3.12` fails (jammy has no such package) —
> use the `uv` path above instead.

> **Host OS: Ubuntu 22.04 or 24.04.** The TE native code ships as
> `transformer_engine_rocm10`, a `manylinux_2_28` wheel, so the prebuilt path
> works on **glibc ≥ 2.28** — Ubuntu 22.04 (2.35) included. The `te` stage checks
> the host glibc and only falls back to the from-source build below 2.28. Check
> with `ldd --version`.

> **ROCm is a release candidate; TE is a nightly.** v26.11 pins ROCm `10.3.0rc0`
> from `rc.repo.amd.com`. No TransformerEngine build for 10.3.0rc0 is published
> yet, so the image takes the newest 10.3-line TE nightly
> (`2.21.0.dev0+rocm10.3.0a20261203.ce0c960`) from the frameworks-nightlies
> staging index, and so does this. Nightly indexes are pruned; if the TE pin stops
> resolving, the release Dockerfile is the reference for a replacement.

## Run it

```bash
cd tools/installation-jax
# PRIMUS_JAX_BASE is REQUIRED (no default). Point it at a directory you can write
# to with tens of GB free — the venv, ROCm SDK, and checkouts all live here:
export PRIMUS_JAX_BASE=/some/big/disk/primus-jax-env
bash setup.sh                 # all default stages
```

If any stage fails the script stops immediately and prints which stage failed;
fix the cause and re-run just that stage. Stages are idempotent:

```bash
bash setup.sh --list          # show stages
bash setup.sh te              # reinstall just TransformerEngine
bash setup.sh venv rocm jax   # venv + ROCm + JAX only
```

## Use the environment afterward

```bash
# Set the SAME PRIMUS_JAX_BASE you built with (required — env.sh errors without it)
export PRIMUS_JAX_BASE=/some/big/disk/primus-jax-env
source tools/installation-jax/env.sh   # activates venv + sets ROCm / NVTE / XLA env vars
python -c "import jax; print(jax.devices())"

# Primus is checked out at $WORKSPACE_DIR/Primus; MaxText at $MAXTEXT_DIR.
cd "$WORKSPACE_DIR/Primus"
./primus-cli direct -- train pretrain \
  --config examples/maxtext/configs/MI300X/llama2_7B-bf16-pretrain.yaml
```

`env.sh` exports `MAXTEXT_PATH=$MAXTEXT_DIR`, so Primus runs the same MaxText
checkout we installed the dependencies for. Configs for MI325X live in
`examples/maxtext/configs/MI325X/`, and for MI350X/MI355X in `MI355X/`.

## Stages (default order, v26.11)

`venv` → `rocm` → `maxtext` → `tf_source` → `jax` → `te` → `primus`
→ `jaxreqs` → `ucx` → `openmpi` → `turbo` → `manifest`

- **venv** — create the venv (Python ≥ 3.12) and bootstrap `cmake`/`ninja`/`uv`
  and the `msgpack==1.2.3` / `urllib3==2.8.0` CVE pins.
- **rocm** — pip-install TheRock `rocm-sdk-*` `10.3.0rc0` (core/devel/libraries
  + per-arch device wheels) from `rc.repo.amd.com/rocm/whl-next`, run
  `rocm-sdk init`, and apply the image's `libamd_comgr.so.3` link (one copy for
  `rocm-sdk-core` and `rocm-sdk-devel`).
- **maxtext** — clone ROCm/MaxText at the commit the image pins (`57de8f3d…`,
  fetched exactly, since `rocm-main` is force-pushed) and install its deps (the
  Python part of MaxText's `setup.sh`, with `--with-tf` as the image's `TF=true`)
  + the editable MaxText package.
- **tf_source** — build **tensorflow-cpu 2.21 from source** (bazel); fixes the
  ROCm-vs-TF LLVM symbol clash (SIGSEGV) and drops bundled NCCL. See the note on
  the LLVM archive below.
- **jax** — `jax`/`jaxlib` 0.12.1 from PyPI + `jax_rocm10_pjrt` / `jax_rocm10_plugin`
  `0.12.1+rocm10.3.0rc0` **built from source**, as the image does since v26.11:
  ROCm/jax `164f60f3` and ROCm/xla `d3283a39` (the XLA that JAX's `MODULE.bazel`
  pins, which the stage checks as the image does), with JAX's
  `wsl_vmm_large_allocations.patch` applied to XLA. This is a long XLA build with
  bazel; the wheels are kept in `$PRIMUS_JAX_BASE/wheels/jax`, so
  re-running the stage reinstalls them without rebuilding (delete that directory
  to force a rebuild). Installed after MaxText to override its stock jax.
- **te** — prebuilt `transformer_engine_rocm_jax` and `transformer-engine-rocm10`
  `2.21.0.dev0+rocm10.3.0a20261203.ce0c960` (+ `flax==0.12.10`, `pydantic`, ...);
  auto-falls-back to a from-source build (`te_source`) on glibc < 2.28 hosts.
- **primus** — clone Primus at `b19432de…`, the commit the image pins (on
  `release/v26.11`), init the `third_party/maxtext` submodule, drop the stale
  `dataclasses` backports. `release/v26.11` has moved since (through `233e054b`,
  2026-12-12: MLPerf and DLRM fixes and the perf catalog); to take those commits,
  check out the branch instead (recommended): `export PRIMUS_COMMIT=release/v26.11`.
- **jaxreqs** — install Primus' `requirements-jax.txt` and the image's CVE-fix
  pins, re-pinning `jax`/`jaxlib` as the image does.
- **ucx** / **openmpi** — build UCX 1.18.0 (with ROCm) and OpenMPI 4.1.6 (with
  UCX) from the release tarballs into `$PRIMUS_JAX_BASE/ucx/install` and
  `$PRIMUS_JAX_BASE/ompi/install` (`UCX_INSTALL_DIR` / `MPI_HOME` in `env.sh`), as
  the image does. Since v26.11 Primus-Turbo is built against this OpenMPI.
- **turbo** — clone Primus-Turbo at the commit the image pins (`fb5bd77a…` on
  `main`), build its JAX extension for gfx942 and gfx950 (`--no-deps`, editable,
  kept in `$WORKSPACE_DIR/Primus-Turbo`) with rocSHMEM (`ROCSHMEM_HOME` = the
  in-venv ROCm, `MPI_HOME`, and `libhsakmt` from the ROCm wheels on the link
  line), add `flydsl==0.3.4.1`, and make the image's checks: `import
  primus_turbo.jax.lax`, and rocSHMEM compiled in. This is MaxText's grouped-GEMM
  path for dropless MoE (`use_turbo_grouped_gemm: true`) and DeepEP expert
  parallelism (`use_turbo_deepep_dispatch: true`).
- **manifest** — dump `pip list` / `env` for reproducibility.

Optional / alternative stages:

- **rccl** — build **RCCL from source** into `$ROCM_PATH/lib`. Not part of the
  default flow since v26.7: the pip ROCm SDK ships RCCL (2.32.7 in the v26.11
  image) and the published image does not override it. Run this only to
  reproduce v26.6, or on a host that needs the `rocm-systems` net-ib fix
  (ROCM-27881).
- **te_source** — force the from-source TransformerEngine build regardless of
  glibc, at the commit the wheel's local label names (`ce0c960`). Normally
  unnecessary: the default `te` stage builds from source only when glibc < 2.28.
  Heavy build (~30–60 min, compiles CK fused-attention kernels).
- **tf_cpu_fix** — lighter alternative to `tf_source`: `pip install tensorflow-cpu`
  instead of the bazel build (avoids the bundled-NCCL clash; may still hit the
  LLVM-symbol SIGSEGV in Grain workers).

```bash
# To skip the heavy tf_source bazel build, swap in tf_cpu_fix:
bash setup.sh venv rocm maxtext tf_cpu_fix jax te primus jaxreqs ucx openmpi turbo manifest
```

> **rocSHMEM is required by default, as in the image.** The image's build stops
> when rocSHMEM did not get compiled into Primus-Turbo, and so does the `turbo`
> stage. rocSHMEM needs the OpenMPI from the `openmpi` stage and the host's
> RDMA libraries: Primus-Turbo links `libibverbs`, `libmlx5` and `libionic` for
> rocSHMEM's GPU-direct backends (`rdma-core`/`libibverbs-dev` and the AINIC
> `libionic` packages, the guide's Section 2.3/2.4). On a host without them, export
> `PRIMUS_TURBO_REQUIRE_ROCSHMEM=0` (the image's own switch) to accept a build
> without it: internode DeepEP is then unavailable, while DeepEP inside a node
> (EP8) and the grouped GEMM do not need rocSHMEM.

> **MaxText, Primus and Primus-Turbo are pinned by commit,** as in the image.
> Override `MAXTEXT_COMMIT`, `PRIMUS_COMMIT` or `PRIMUS_TURBO_COMMIT` only if you
> deliberately need a different revision.

## What is SKIPPED (needs sudo / apt — not reproducible here)

- **System packages** (`numactl`, `gcsfuse`, RDMA/verbs libs, and the build
  basics): a one-time root action, documented in Section 2 of the guide. The
  RDMA libraries are needed for the default `turbo` stage (rocSHMEM, above).
- **AINIC** (`add-apt-repository`, `libionic-dev`): apt-only. Skipped; Section 2.4
  of the guide.
- **gcsfuse**: only needed to mount GCS buckets for data; not required for
  synthetic-data or local-data runs.
- **MaxDiffusion** (the image's last stage, which also installs `torch`,
  `torchvision` and downgrades `transformers` to 4.57.3): not part of the
  MaxText training path.

## Notes / gotchas vs. the Dockerfile

- **Stage order matters:** `maxtext` → `tf_source` → `jax` → `te`. MaxText's
  `setup.sh` pulls in a stock `jax`/`tensorflow`; TF is then rebuilt from source and
  the ROCm JAX/plugin is installed after (overriding MaxText's), and TE must come
  after JAX or `jaxlib` gets clobbered. `turbo` comes after `openmpi`, or
  rocSHMEM is compiled out. The stage order enforces this.
- **The JAX plugin pair is built, not downloaded.** Since v26.11 the image's
  `jax_builder` stage compiles `jax-rocm-plugin` and `jax-rocm-pjrt` from ROCm/jax
  and ROCm/xla at pinned commits instead of installing them from an index, so the
  `jax` stage does the same, with the same flags (no remote build execution). It
  fetches bazelisk into `$PRIMUS_JAX_BASE/bin` (as `tf_source` does) and keeps
  bazel's output tree under `$SRC_DIR`. It is a long, memory-hungry build; lower
  `MAX_JOBS` on small hosts.
- **The LLVM source archive TF needs is fetched and verified up front.** TF pins
  the LLVM tarball by sha256, but its `mirror.tensorflow.org` copy is gone (404)
  and GitHub generates the `.tar.gz` on the fly with an unstable gzip stream: the
  same commit has come back under two different hashes, with identical contents.
  The image therefore feeds Bazel a frozen copy through `--distdir`. `tf_source`
  does the same where it can: it downloads from GitHub, re-gzips the (identical)
  tar the ways `git archive` does, and retries until the bytes match the pinned
  hash. The image's frozen copy comes from a private registry, so when no public
  copy matches (as for v26.9), `tf_source` fetches the pinned LLVM commit itself (git
  verifies the objects against the commit id), builds the archive with
  `git archive`, and re-pins `LLVM_SHA256` to it in the temporary TensorFlow
  checkout only, logging both hashes. The source stays pinned, by the commit id
  instead of the tarball hash. Before any of this, `tf_source` makes the image's
  own check that the TF branch still pins the expected LLVM archive hash, and
  stops if it does not. To use a known-good copy instead, export
  `PRIMUS_TF_LLVM_ARCHIVE=/path/to/<commit>.tar.gz`, or use `tf_cpu_fix`.
- **The TF build needs no host clang.** TF 2.21 uses Bazel's hermetic C++
  toolchain by default; on Ubuntu 22.04 with no `clang` installed the build ran
  end to end (about 13 minutes on 120 cores). It does need `unzip`/`zip`.
- **MaxText, Primus and Primus-Turbo are fetched by commit, as in the image.**
  The image fetches each pinned commit before checking it out (a plain clone may
  not contain it once a branch is force-pushed), with no fallback; the
  `maxtext`, `primus` and `turbo` stages do the same.
- **`CPLUS_INCLUDE_PATH` points at `$ROCM_PATH/include/hipccl`.** hipcub in ROCm
  ≥ 10.3.0a20261125 needs libhipcxx, which `rocm-sdk-devel` ships there but not on
  the default include path; the image sets this, Primus-Turbo's build fails
  without it, and `env.sh` sets it too.
- **The image's CVE step re-resolves everything; this one does not.** The final
  `uv pip install --upgrade <pins>` in the Dockerfile re-resolves *every*
  installed package (uv's `--upgrade` semantics), so the v26.11 image floats numpy
  to 2.5.5, scipy to 1.18.1 and protobuf to 7.x. `jaxreqs` uses pip, whose
  `--upgrade` touches only the named packages, so those stay at MaxText's own
  pins. Training was unaffected when this was validated for v26.10; it is the
  largest difference between the two package sets.
- **TE's `rocm10` core-package patch is normally a no-op.** The Dockerfile
  seds `transformer-engine-rocm10` into TE's core-package list; wheels since
  `2.18.0.dev0` already name it (the image then lists it twice), so
  `stage_te` patches only when the name is missing.
- **bazelisk is the upstream release binary.** The image rebuilds bazelisk from
  source with a current Go toolchain to clear CVEs in the prebuilt binary's Go
  dependencies; launcher behaviour is identical, and bare metal needs no Go
  toolchain for it.
- **Runtime `LD_LIBRARY_PATH` is empty**, matching the image's TE + JAX segfault
  fix. RCCL/TE source builds set `PRIMUS_JAX_KEEP_ROCM_LD=1`.
- **TE from source always compiles gfx942+gfx950.** TE's HipKittens GEMM
  fails to link if CMake only sees gfx942. The `turbo` stage builds both as well,
  as the image does.
- **MaxDiffusion pins are not applied.** The image's MaxDiffusion stage pins
  `transformers==4.57.3` and `datasets==5.0.1`; bare metal skips that stage (see
  above), so both come from MaxText's and Primus' requirements.
- **No FlashAttention/aiter/torch stack.** The JAX MaxText path does not build the
  PyTorch kernel libraries; attention fusion comes from `transformer_engine_rocm_jax`
  + XLA.
- **Two MaxText checkouts** (`$MAXTEXT_DIR` and `Primus/third_party/maxtext`) are
  collapsed here: we install deps from one checkout and point `MAXTEXT_PATH` at it.
- **Runtime-validated for v26.10.** The v26.10 pins' default flow (prebuilt `te`,
  `tf_source`, `turbo`) ran end to end on **MI325X (gfx942) / Ubuntu 24.04 /
  Python 3.12**, followed by single-node 8-GPU MaxText pretraining
  (`llama2_7B-bf16-pretrain.yaml` and `mixtral_8x7B-bf16-pretrain.yaml` from
  `examples/maxtext/configs/MI325X/`). Earlier releases also exercised a 2-node
  run over the JAX distributed coordinator + RCCL, with no UCX/OpenMPI; that was
  not repeated for v26.10.

Treat the reference `Dockerfile` as the authoritative, tested version
combination; if you bump one pin you may need to bump the others.
