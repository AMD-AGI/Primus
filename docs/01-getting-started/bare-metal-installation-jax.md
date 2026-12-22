# Bare-metal installation (JAX / MaxText): build the Primus JAX training stack from source (no Docker)

This guide explains how to build the **Primus JAX / MaxText training software
stack directly on a host machine**, without using the AMD published JAX training
Docker image. It is intended for users who, for policy or operational reasons,
cannot run containers and need to reproduce the same environment on bare metal.

It is derived from the official JAX training Dockerfile
([`Dockerfile.jax-v26.11`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.jax-v26.11)) and
installs the same components and versions. Wherever possible, everything is
installed **inside a Python virtual environment and without `sudo`**. The only
steps that require root are a small set of OS-level system libraries (installed
with `apt`), and a couple of optional networking packages used for multi-node
training.

> **Looking for the PyTorch/Megatron/TorchTitan stack instead?** See
> [bare-metal-installation.md](bare-metal-installation.md). This document is the
> JAX **MaxText** counterpart. It is leaner than the PyTorch stack — no Flash
> Attention / AITER / FBGEMM builds — but v26.11 still compiles the **ROCm JAX
> plugin pair (with XLA)** and **TensorFlow (CPU)** from source, UCX and OpenMPI,
> and Primus-Turbo's JAX extension with rocSHMEM (and TransformerEngine from
> source on hosts with glibc < 2.28), so it is not build-free.

> **Python 3.12+ required.** MaxText requires Python ≥ 3.12 (the reference image
> is built on Ubuntu 24.04). Unlike the PyTorch recipe, Python 3.10 is **not**
> sufficient here.

> **Host OS: Ubuntu 22.04 or 24.04.** The TransformerEngine native code ships as
> `transformer_engine_rocm10`, a `manylinux_2_28` wheel (since v26.7), so the
> prebuilt path works on **glibc ≥ 2.28** — Ubuntu 22.04 (2.35) included. v26.6's
> wheels were built against the Dockerfile's `ubuntu:24.04` base and needed
> **`glibc ≥ 2.38`**; on 22.04 the TE shared library failed to load with
> `version 'GLIBC_2.38' not found`, and the launcher swallowed it silently so
> training exited right after JAX initialised the GPUs. Check your host with
> `ldd --version`.

> **v26.11 takes ROCm from a release candidate.** The image pins ROCm `10.3.0rc0`
> from `rc.repo.amd.com`. No TransformerEngine build for 10.3.0rc0 is published
> yet, so it takes the newest 10.3-line TE nightly (`2.21.0.dev0`, built against
> ROCm `10.3.0a20261203`) from the frameworks-nightlies staging index. Nightly
> indexes are pruned, so the TE pin can stop resolving; the release Dockerfile is
> the reference for a replacement.
>
> **`setup.sh` still guards this:** its `te` stage reads the host glibc and only
> falls back to the from-source build below 2.28, so `bash setup.sh` works on both
> 22.04 and 24.04.

---

## Quick path: automated install scripts

If you just want the environment built for you, use the helper scripts in
[tools/installation-jax/](https://github.com/AMD-AGI/Primus/tree/main/tools/installation-jax).
They automate everything in Section 3 (Python venv) of this guide — venv
creation, the ROCm pip SDK, MaxText and its dependencies, TensorFlow
(built from source), JAX + the ROCm PJRT/plugin (built from source),
TransformerEngine, Primus itself, UCX + OpenMPI (Section 4), and Primus-Turbo
(JAX) — and provide a single `env.sh` to activate the environment before each
job. Read the rest of this document if you want to understand or customize what
they do. The system packages of Section 2, including the RDMA/AINIC libraries,
still need root and are not installed by the scripts.

There are two files:

- **env.sh** — defines the install location and exports every environment
  variable the build and runtime need (ROCm paths, `NVTE_*` flags, `XLA_FLAGS`,
  `MAXTEXT_PATH`, cache locations, etc.). Source it both during the build and
  every time you use the environment.
- **setup.sh** — runs the install in re-runnable **stages**. It sources `env.sh`
  automatically.

### Choose where it installs (important)

Everything lives under `PRIMUS_JAX_BASE` (venv, kept checkouts), with transient
build sources on `SRC_DIR` (defaults to local `/tmp` for fast I/O).
**`PRIMUS_JAX_BASE` is required — there is no default**, so set it to a directory
you can write to that has tens of GB free (`env.sh` errors out if it is unset):

```bash
export PRIMUS_JAX_BASE=/path/to/big/disk/primus-jax-env   # venv + checkouts (persistent)
export SRC_DIR=/tmp/primus-jax-build                      # transient sources (optional override)
```

The scripts **auto-detect your GPU architecture** (`env.sh` reads `rocminfo`, or
falls back to the kernel KFD sysfs `gfx_target_version` when no ROCm is
installed yet), and install the matching device wheels — `gfx942` (MI300X/MI325X),
`gfx950` (MI350X/MI355X), or both. To force a target, export it before running:

```bash
export PYTORCH_ROCM_ARCH="gfx942;gfx950"
```

> `PYTORCH_ROCM_ARCH` is the variable name the ROCm SDK and TransformerEngine
> read to select gfx targets — it applies to the JAX build too, despite the name.

**If your default `python3` is older than 3.12** (e.g. Ubuntu 22.04 ships 3.10),
you do **not** need `sudo` or a PPA. The scripts use [`uv`](https://docs.astral.sh/uv/)
to provide Python 3.12:

- If `uv` is already installed, `env.sh` auto-detects a uv-managed
  `>= 3.12` interpreter, and `setup.sh` runs `uv python install 3.12`
  automatically when none is present yet. Just run `bash setup.sh`.
- If `uv` is not installed, install it once (no root) and re-run:

  ```bash
  python3 -m pip install --user uv      # or: curl -LsSf https://astral.sh/uv/install.sh | sh
  bash setup.sh                          # setup.sh will fetch Python 3.12 via uv
  ```

To force a specific interpreter instead, export it before running:

```bash
export PRIMUS_PYTHON=/path/to/python3.12
```

### Build the environment

```bash
cd tools/installation-jax

bash setup.sh            # run all default stages, in order
bash setup.sh --list     # list available stages
bash setup.sh te         # re-run a single stage (e.g. reinstall TransformerEngine)
bash setup.sh venv rocm jax  # run a subset of stages
```

Stages are idempotent and re-runnable, so if a step fails you can fix the cause
and re-run just that stage. On failure the script stops immediately and prints
which stage failed.

Default stages (v26.11):

```
venv → rocm → maxtext → tf_source → jax → te → primus → jaxreqs → ucx → openmpi → turbo → manifest
```

This mirrors the v26.11 image, which **builds the ROCm JAX PJRT/plugin pair from
source** (`jax`, Section 3.6) and **TensorFlow (2.21 CPU) from source**
(`tf_source`). Both are heavy bazel builds: the JAX one compiles XLA, and the TF
one takes roughly 15–60 min depending on core count (about 13 min on 120 cores).
The image also builds UCX and OpenMPI (`ucx`, `openmpi`, Section 4) and then
Primus-Turbo's JAX extension with rocSHMEM against that OpenMPI (`turbo`,
Section 3.10). RCCL is not rebuilt — the pip ROCm SDK ships RCCL 2.32.7 and the
image uses it as-is, so `rccl` is an optional stage (Section 3.11).
Lighter/alternative stages:

- `tf_cpu_fix` — pip `tensorflow-cpu` instead of the `tf_source` bazel build.
- `te_source` — force the from-source TransformerEngine build regardless of
  glibc. You normally don't need to pass this: the default `te` stage
  **auto-falls-back** to a from-source build on glibc < 2.28 hosts (not Ubuntu
  22.04), where the prebuilt wheel won't load (see the host-OS note above and
  Section 3.7). Heavy (~30–60 min).

```bash
# Ubuntu 22.04 is covered by the prebuilt TE wheel, so plain `bash setup.sh`
# works there. If you also want to skip the heavy tf_source bazel build, swap
# in the lighter tf_cpu_fix:
bash setup.sh venv rocm maxtext tf_cpu_fix jax te primus jaxreqs ucx openmpi turbo manifest
```

> **The `turbo` stage requires rocSHMEM by default, as the image's build does.**
> rocSHMEM needs the OpenMPI from the `openmpi` stage and the RDMA libraries of
> Sections 2.3 and 2.4. On a host without them, export
> `PRIMUS_TURBO_REQUIRE_ROCSHMEM=0` (the image's own switch) to accept a build
> without it: internode DeepEP is then unavailable, while DeepEP inside a node and
> the grouped GEMM still work.

### Use the environment for a training job

Do this in a **fresh shell**. `env.sh` honours any `VENV_DIR`, `WORKSPACE_DIR`
and `MAXTEXT_PATH` already exported, so a shell that previously sourced the
PyTorch `tools/installation/env.sh` (or a different `PRIMUS_JAX_BASE`) keeps
those stale paths and the run fails later with
`Backend path not found for 'maxtext'`.

```bash
# Use the SAME PRIMUS_JAX_BASE you built with
export PRIMUS_JAX_BASE=/path/to/big/disk/primus-jax-env
source tools/installation-jax/env.sh    # activates the venv + sets ROCm/NVTE/XLA vars

# Sanity check: both must point inside $PRIMUS_JAX_BASE
echo "$VIRTUAL_ENV" "$MAXTEXT_PATH"
python -c "import jax; print('devices:', jax.devices())"

# Primus is checked out under $WORKSPACE_DIR
cd "$WORKSPACE_DIR/Primus"
./primus-cli direct -- train pretrain \
  --config examples/maxtext/configs/MI300X/llama2_7B-bf16-pretrain.yaml
```

Running from your own Primus checkout instead of `$WORKSPACE_DIR/Primus` works
too, as long as the JAX venv is active. In that case also set
`export PRIMUS_USER=$USER` if `output/amd/root/` in that checkout is left over
from container runs — it is root-owned and the logger cannot write into it.

> Pick the config directory that matches your GPU: `examples/maxtext/configs/MI300X/`
> for MI300X, `MI325X/` for MI325X (both **gfx942**), and `MI355X/` for
> **gfx950** (MI350X/MI355X), e.g.
> `--config examples/maxtext/configs/MI355X/llama2_7B-bf16-pretrain.yaml`.

### What the scripts do NOT do

- **System (`apt`) packages** (Section 2): skipped — they need root. A C++
  compiler (`g++`/`make`), `git`, and the build basics must already be present,
  along with the small extra set MaxText expects (`numactl`, `curl`, `lsb-release`, …).
  The RDMA libraries (Section 2.3) and AMD AINIC `libionic` (Section 2.4) are
  `apt` packages too; the default `turbo` stage needs them for rocSHMEM (see the
  note above). UCX and OpenMPI (Section 4) *are* built by the scripts.
- **gcsfuse**: only needed to mount Google Cloud Storage buckets for data. Not
  required for synthetic-data or local-data runs.

The scripts also adapt a few host-specific details beyond the Dockerfile (the
Python part of MaxText's `setup.sh` is run directly to skip its `apt`/interactive
steps, the ROCm/MaxText/Primus checkouts are collapsed onto a single
`MAXTEXT_PATH`, UCX and OpenMPI install under `PRIMUS_JAX_BASE`, and installs go
through `pip` rather than `uv`). See
[tools/installation-jax/README.md](https://github.com/AMD-AGI/Primus/blob/main/tools/installation-jax/README.md)
for the full rationale.

---

## 0. The key idea: ROCm comes from pip, not from a system install

This build **does not require a system-wide ROCm installation**. ROCm is
delivered as **TheRock pip wheels** (`rocm-sdk-devel` 10.3.0rc0 from
`rc.repo.amd.com/rocm/whl-next` in v26.11) that land inside the virtual
environment — no `/opt/rocm`, no root:

- `rocm`, `rocm-sdk-core`, `rocm-sdk-devel`, `rocm-sdk-libraries` and the
  per-arch `rocm-sdk-device-gfx*` packages provide the ROCm toolchain (HIP,
  hipBLASLt, compilers, headers, libraries) **inside the venv**. `ROCM_PATH`
  points at `_rocm_sdk_devel`.
- `jax` + `jaxlib` 0.12.1 plus `jax_rocm10_pjrt` / `jax_rocm10_plugin`
  `0.12.1+rocm10.3.0rc0`, **built from source** against that in-venv ROCm as the
  image does (Section 3.6), provide GPU-accelerated JAX.

> RCCL comes from this ROCm tree as shipped; the image does not override it (see
> Section 3.11 if you need the from-source build).
> At runtime `LD_LIBRARY_PATH` is left empty so TE + JAX resolve ROCm via
> RPATH — matching the image's gfx950 CK-JIT fix.

This means almost the entire stack can be installed **without root** into a
venv. The only host-level requirements from the system administrator are:

- The **AMD GPU kernel driver (amdgpu / ROCm KMD)** must already be installed and
  loaded (`/dev/kfd` and `/dev/dri` must exist, and the user must be in the
  `video` and `render` groups).
- A small set of **build/runtime system libraries** (see Section 2).

---

## 1. Required software stack for JAX MaxText training

The complete environment is composed of the following layers:


| Layer                   | Component                                                          | Source                    | Needs root?               |
| ----------------------- | ----------------------------------------------------------------- | ------------------------- | ------------------------- |
| Kernel / hardware       | AMD GPU driver (amdgpu KMD), GPU device access                    | OS / admin                | Yes (one-time, by admin)  |
| OS libraries            | Build toolchain + runtime libs (`g++`, `git`, `numactl`, RDMA, …) | `apt`                     | Yes (one-time)            |
| ROCm user-space         | TheRock `rocm-sdk-*` (HIP, hipBLASLt, compilers, libs)           | pip wheels (venv)         | No (venv)           |
| Deep learning framework | JAX (`jax`, `jaxlib`) + ROCm `jax_rocm10_pjrt` / `jax_rocm10_plugin`| pip (upstream) + build from source (bazel) | No (venv)  |
| Accelerated kernels     | TransformerEngine (JAX) — prebuilt ROCm wheel (or from source)   | pip (staging index) / build | No (venv)               |
| Training framework      | MaxText (ROCm fork) + its Python deps                             | git + pip (`uv`)          | No (venv)                 |
| Collectives fix         | `tensorflow-cpu` 2.21 (built from source; no bundled NCCL/LLVM)   | build from source (bazel) | No (venv)                 |
| Collectives lib         | RCCL (from the pip ROCm SDK; optional source rebuild)            | pip wheels / build        | No (venv)                 |
| Multi-node comms        | UCX, OpenMPI, RDMA libraries, AMD AINIC (libionic)                | build from source / apt   | Mostly no (RDMA/AINIC need root) |
| Primus                  | Primus + `third_party/maxtext` submodule                         | git + pip                 | No (venv)                 |
| MoE grouped GEMM, DeepEP | Primus-Turbo (JAX extension, with rocSHMEM) + `flydsl`          | build from source / pip   | No (venv)                 |


### 1.1 Version requirements (pins and host prerequisites)

These are the exact versions the v26.11 reference `Dockerfile` pins. The install
scripts use the same pins; change one and you may have to change the others.

| Component                         | Pinned version / source                                                 | Notes |
| --------------------------------- | ----------------------------------------------------------------------- | ----- |
| ROCm (TheRock pip wheels)         | `rocm-sdk-*==10.3.0rc0`                                                 | Release candidate, from `rc.repo.amd.com/rocm/whl-next`. |
| JAX / jaxlib                      | `0.12.1`                                                                | Upstream PyPI. |
| ROCm PJRT / plugin                | `jax_rocm10_pjrt` / `jax_rocm10_plugin` `0.12.1+rocm10.3.0rc0`          | Built from source: ROCm/jax `164f60f31dd5005bd427c6481406c7c151ab22c7` and ROCm/xla `d3283a39b10daf509d62dd16eeb1770ab702bed2` (the XLA that JAX's `MODULE.bazel` pins), plus JAX's `wsl_vmm_large_allocations.patch` on XLA. |
| TransformerEngine (JAX)           | `transformer_engine_rocm_jax` + `transformer-engine-rocm10` `2.21.0.dev0+rocm10.3.0a20261203.ce0c960` | From the frameworks-nightlies staging index (no 10.3.0rc0 TE build is published yet). Prebuilt wheel needs **glibc ≥ 2.28**; else `te_source` (commit `ce0c960`). |
| TensorFlow (CPU, from source)     | ROCm `tensorflow-upstream` branch `upstream-v2.21.0`                    | Built with bazelisk `v1.29.0` and Bazel's hermetic toolchain. The image checks that the branch pins LLVM archive sha256 `3f986184…`. |
| RCCL (optional, from source)      | `rocm-systems` @ `9e5e4084a4b8e1e86551b0eb054725c62354a926`            | Only for the optional `rccl` stage. Needs host `clang-18`/`lld-18`. |
| MaxText (ROCm fork)               | `57de8f3d78df8b1ec1226fe4203a7ac68cb316cc` (on `rocm-main`)              | The commit the image fetches (`MAXTEXT_COMMIT`), installed with its TensorFlow extras (`TF=true`). |
| Primus                            | `b19432de537ccf3370dfc4a4b2adca3ff7017a90` (on `release/v26.11`)         | The commit the image clones (`PRIMUS_COMMIT`). |
| UCX / OpenMPI                     | `1.18.0` / `4.1.6`                                                      | Built from the release tarballs (UCX with ROCm, OpenMPI with UCX). |
| Primus-Turbo (JAX)                | `fb5bd77a28d297d646ff6921595f4cf9c1a84fb8` (on `main`) + `flydsl==0.3.4.1` | Built from source for gfx942 and gfx950, `--no-deps`, with rocSHMEM. MaxText's grouped GEMM for dropless MoE and DeepEP expert parallelism. |
| scipy                             | `1.16`                                                                  | |
| Build front-end                   | `cmake 3.31.6`, `ninja 1.11.1.3`, `wheel 0.46.2`, `packaging 25.0`, `setuptools 80.10.2`, `msgpack 1.2.3`, `urllib3 2.8.0` | Plus `uv` (used by MaxText's dep install). |
| TE deps                           | `pybind11 3.0.4`, `importlib-metadata 8.7.1`, `pydantic 2.13.4`, `flax 0.12.10` | |

**Host prerequisites** (independent of the pins above):

| Requirement            | Minimum / recommended                          | Why |
| ---------------------- | ---------------------------------------------- | --- |
| **Python**             | **≥ 3.12** — **3.12 recommended/pinned**       | MaxText requires ≥ 3.12; 3.12 is what the image uses and what this is validated on. `uv` provides 3.12 with no root. |
| **glibc**              | **≥ 2.28** for the prebuilt TE wheel           | Ubuntu 22.04 (2.35) and 24.04 both qualify. Older hosts: the `te` stage auto-falls-back to a from-source build. Check with `ldd --version`. `glibc` cannot be side-loaded via `LD_LIBRARY_PATH`. |
| **C/C++ toolchain**    | `g++` with C++17; `unzip`/`zip` for the TF build | TF 2.21 builds with Bazel's hermetic clang. Only the optional `rccl` source build wants a host `clang-18`/`lld-18`. |
| **GPU arch**           | AMD Instinct **gfx942** (MI300/MI325) or **gfx950** (MI350/MI355) | The pinned ROCm wheels + JAX plugin target these. Other archs (e.g. gfx90a/MI250) need matching wheels not pinned here. |
| **GPU driver (KMD)**   | amdgpu / ROCm kernel driver loaded             | `/dev/kfd` + `/dev/dri` present; user in `video`/`render` groups. |

> **Validated for v26.10:** the v26.10 pins' default flow (prebuilt `te`,
> `tf_source`, `turbo`) ran end-to-end on **MI325X (gfx942) / Ubuntu 24.04 /
> Python 3.12**, followed by single-node 8-GPU MaxText pretraining
> (`llama2_7B-bf16-pretrain.yaml`, `mixtral_8x7B-bf16-pretrain.yaml` from
> `examples/maxtext/configs/MI325X/`), compared against the
> `rocm/jax-training:maxtext-v26.10` container.

For a **distributed (multi-node) JAX MaxText job** specifically, beyond JAX and
ROCm you additionally need:

- **RCCL** (AMD's collective library) — shipped in the pip ROCm SDK; Section 3.11
  covers the optional source rebuild. This is what MaxText's collectives run over.
- **AMD AINIC / RDMA stack** (`libibverbs`, `rdma-core`, `libionic`) — for
  high-performance networking on AMD Pensando NICs, and for Primus-Turbo's
  rocSHMEM (below).
- Correct GPU/NIC device permissions and (often) hugepages / `ulimit -l unlimited`.
- **UCX + OpenMPI** (Section 4) — MaxText does not launch through them, but since
  v26.11 Primus-Turbo is built against this OpenMPI (see the note in Section 4).

> MaxText does not launch via `mpirun`. JAX forms its process group through the
> **JAX distributed coordinator** (`JAX_COORDINATOR_IP`, which Primus sets from
> `MASTER_ADDR`) and runs collectives over **RCCL**. Since v26.11 the image
> compiles **rocSHMEM** into Primus-Turbo (from the `rocm-sdk-devel` wheel and
> OpenMPI) for DeepEP expert parallelism across nodes
> (`use_turbo_deepep_dispatch: true`); DeepEP inside a node does not need it.

---

## 2. System packages (require `sudo` / administrator, one-time)

These are OS-level libraries needed to *build* the rest of the stack and to run
MaxText / RDMA networking. They must be installed by someone with root, but this
is a **one-time** action; everything afterward is done unprivileged in a venv.

> If you genuinely cannot get root at all, these packages must already be present
> on the host. The remainder of the guide (Sections 3+) then runs entirely
> without root.

### 2.1 Build toolchain and core libraries

```bash
sudo apt update
sudo apt install -y \
    gfortran git git-lfs ninja-build g++ pkg-config xxd patchelf \
    automake libtool flex ccache \
    python3-venv python3-dev python3-pip python-is-python3 \
    libegl1-mesa-dev liblzma-dev libdw1 libdrm-dev \
    wget unzip zip
```

> **Optional: LLVM 18 toolchain for the `rccl` source build.** TensorFlow 2.21
> builds with Bazel's hermetic clang, so `tf_source` does not need a host clang
> (validated on an Ubuntu 22.04 host with none installed). Only the optional
> `rccl` source build (Section 3.11) wants a host `clang-18`/`lld-18`:
>
> ```bash
> echo 'deb http://apt.llvm.org/jammy/ llvm-toolchain-jammy-18 main' | sudo tee /etc/apt/sources.list.d/llvm.list
> wget -O - https://apt.llvm.org/llvm-snapshot.gpg.key | sudo apt-key add -
> sudo apt update && sudo apt install -y clang-18 lld-18 llvm-18-dev llvm-18-tools
> ```
>
> (Use `jammy` for Ubuntu 22.04, `noble` for 24.04.)

> **Python 3.12+**: MaxText needs Python ≥ 3.12. Ubuntu 24.04 ships 3.12 by
> default. On Ubuntu 22.04 (which ships 3.10) `apt install python3.12` fails
> because jammy has no such package — do **not** rely on it. Two options:
>
> - **Recommended, no sudo — `uv`** (this is what the automated scripts use):
>   ```bash
>   python3 -m pip install --user uv    # or: curl -LsSf https://astral.sh/uv/install.sh | sh
>   uv python install 3.12              # downloads a standalone CPython 3.12 (no root)
>   export PRIMUS_PYTHON="$(uv python find '>=3.12')"
>   ```
>   The manual venv step below then uses `"$PRIMUS_PYTHON" -m venv ...`.
> - **Alternative — deadsnakes PPA** (needs sudo, and the PPA must be reachable
>   from your network):
>   ```bash
>   sudo add-apt-repository ppa:deadsnakes/ppa
>   sudo apt update
>   sudo apt install -y python3.12 python3.12-venv python3.12-dev
>   export PRIMUS_PYTHON=python3.12
>   ```

### 2.2 Extra packages MaxText's setup expects

MaxText's own `setup.sh` installs these via `apt`; on bare metal, pre-install
them once:

```bash
sudo apt install -y \
    numactl lsb-release gnupg curl net-tools iproute2 procps lsof ethtool
```

Optional — only if you read training data from Google Cloud Storage:

```bash
# gcsfuse (mount GCS buckets)
export GCSFUSE_REPO=gcsfuse-$(lsb_release -c -s)
echo "deb https://packages.cloud.google.com/apt $GCSFUSE_REPO main" | \
    sudo tee /etc/apt/sources.list.d/gcsfuse.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
sudo apt update && sudo apt install -y gcsfuse
```

### 2.3 RDMA / networking libraries (needed for multi-node training)

```bash
sudo apt install -y \
    rdma-core libibverbs-dev ibverbs-utils infiniband-diags \
    ethtool kmod dpkg-dev jq xz-utils \
    libevent-dev libhwloc-dev libmunge-dev \
    software-properties-common
```

### 2.4 AMD AINIC library (optional, for AMD Pensando NICs)

This pulls a vendor `.deb` from the AMD radeon repository. Skip it if you are
not using AMD AINIC networking.

```bash
# Pin to the version used by the reference image
AINIC_BUNDLE_VERSION="1.117.5-a-196"

sudo add-apt-repository -y \
  "deb https://repo.radeon.com/amdainic/pensando/ubuntu/${AINIC_BUNDLE_VERSION} noble main"
sudo apt update --allow-insecure-repositories
sudo apt install -y --allow-unauthenticated libionic-dev libionic1
```

---

## 3. Build the Python environment (no `sudo` from here on)

Everything below runs as a regular user inside a virtual environment.

### 3.1 Create and activate the virtual environment

```bash
# Pick a stable location, e.g. ~/primus-jax-env. MaxText needs Python >= 3.12.
# On Ubuntu 22.04, get a 3.12 interpreter via uv first (see the Python 3.12+
# note in Section 2.1): export PRIMUS_PYTHON="$(uv python find '>=3.12')"
"${PRIMUS_PYTHON:-python3.12}" -m venv ~/primus-jax-env
source ~/primus-jax-env/bin/activate

# Build/runtime knobs (match the Dockerfile)
export MAX_JOBS=128                              # lower this if you have fewer CPU cores / less RAM
export PYTORCH_ROCM_ARCH="gfx942;gfx950"         # MI300/MI325 = gfx942, MI350/MI355 = gfx950
export ROCM_AMDGPU_TARGETS="gfx942,gfx950"
```

### 3.2 Bootstrap build tooling

```bash
pip install --upgrade pip
pip uninstall -y wheel
pip install \
    cmake==3.31.6 \
    ninja==1.11.1.3 \
    wheel==0.46.2 \
    packaging==25.0 \
    setuptools==80.10.2 \
    msgpack==1.2.3 \
    urllib3==2.8.0 \
    uv
```

### 3.3 Workaround environment variables

```bash
# Avoids HSA_STATUS_ERROR_OUT_OF_RESOURCES on some configurations
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0
export HSA_NO_SCRATCH_RECLAIM=1

# Fix the ROCm profiler hang issue
export ROCPROFILER_QUEUE_INTERPOSITION=0
export DEBUG_HIP_DYNAMIC_QUEUES=0
```

### 3.4 Install ROCm from TheRock pip wheels

This step replaces a system ROCm install. v26.11 uses **pip `rocm-sdk-*` wheels**
(the `10.3.0rc0` release candidate)—no `/opt/rocm`, no root.

```bash
THE_ROCK_VERSION=10.3.0rc0
python -m pip install \
    --index-url https://rc.repo.amd.com/rocm/whl-next --pre \
    rocm==${THE_ROCK_VERSION} \
    rocm-bootstrap \
    rocm-sdk-core==${THE_ROCK_VERSION} \
    rocm-sdk-devel==${THE_ROCK_VERSION} \
    rocm-sdk-libraries==${THE_ROCK_VERSION} \
    rocm-sdk-device-gfx942==${THE_ROCK_VERSION} \
    rocm-sdk-device-gfx950==${THE_ROCK_VERSION}

rocm-sdk init

# The image's workaround: rocm-sdk-core and rocm-sdk-devel both ship
# libamd_comgr.so.3, and loading both copies aborts (LLVM static constructors
# registered twice). Point the core copy at the devel one:
SITE=$(python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')
ln -sf $SITE/_rocm_sdk_devel/lib/libamd_comgr.so.3 $SITE/_rocm_sdk_core/lib/libamd_comgr.so.3
```

> Install only the `rocm-sdk-device-gfx*` package matching your GPU for a smaller
> install. The automated scripts detect the arch and do that.

### 3.5 Export ROCm paths

Point the rest of the build at the in-venv ROCm. **`ROCM_PATH` / HIP vars must be
set for source builds**; at **runtime** leave `LD_LIBRARY_PATH` empty (TE +
JAX RPATH fix). Section 5 shows how to make them persistent (the automated
`env.sh` does all of this for you).

```bash
export ROCM_PATH=$(python -c 'import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))')
export ROCM_HOME=$ROCM_PATH
export HIP_PLATFORM=amd
export HIP_PATH=$ROCM_PATH
export HIP_CLANG_PATH=$ROCM_PATH/llvm/bin
export HIP_INCLUDE_PATH=$ROCM_PATH/include
export HIP_LIB_PATH=$ROCM_PATH/lib
export HIP_DEVICE_LIB_PATH=$ROCM_PATH/lib/llvm/amdgcn/bitcode
export PATH="$ROCM_PATH/bin:$HIP_CLANG_PATH:$PATH"
export LIBRARY_PATH="$HIP_LIB_PATH:$ROCM_PATH/lib:$ROCM_PATH/lib64"
export CPATH=$HIP_INCLUDE_PATH
# hipcub in ROCm >= 10.3.0a20261125 needs libhipcxx, shipped under include/hipccl
# (the image sets this; Primus-Turbo's build fails without it):
export CPLUS_INCLUDE_PATH=$ROCM_PATH/include/hipccl
export PKG_CONFIG_PATH="$ROCM_PATH/lib/pkgconfig"
# Runtime (match the image): do not prepend ROCM_PATH to LD_LIBRARY_PATH.
export LD_LIBRARY_PATH=""
```

Quick check before continuing:

```bash
hipcc --version
```

### 3.6 Install MaxText, then JAX + the ROCm PJRT/plugin

> **Order matters.** The subsections below are numbered for reference,
> but the correct install order is: **MaxText deps (§3.8) → TensorFlow from
> source (§3.9) → ROCm JAX/PJRT/plugin (§3.6, right here) → TransformerEngine
> (§3.7) → Primus (§3.10) → UCX and OpenMPI (§4) → Primus-Turbo (§3.10)**, and
> the optional RCCL source build (§3.11) last. MaxText's `setup.sh`
> pulls in a stock `jax`/`tensorflow`, so the ROCm JAX must be installed *after*
> MaxText (to override it) and *before* TE (or a later step overwrites
> `jaxlib`). The automated `setup.sh` enforces this ordering for you.

MaxText install is in Section 3.8 (deps) below. `jax` and `jaxlib` come from
PyPI. Since v26.11 the image **builds the ROCm PJRT/plugin pair from source**
instead of installing it from an index: ROCm/jax and ROCm/xla at pinned commits
(both on the `rocm-jaxlib-v0.12.1` branch; the XLA commit is the one JAX's
`MODULE.bazel` pins), with JAX's `wsl_vmm_large_allocations.patch` applied to
XLA, using ROCm/jax's release-wheel flags. Do the same; it is a long bazel build
of XLA, so budget time and memory for it (lower `MAX_JOBS` on small hosts).
bazelisk is fetched as in Section 3.9.

```bash
JAX_VERSION=0.12.1
JAX_COMMIT=164f60f31dd5005bd427c6481406c7c151ab22c7
XLA_COMMIT=d3283a39b10daf509d62dd16eeb1770ab702bed2

git init -q jax && git -C jax fetch -q --depth 1 https://github.com/ROCm/jax.git $JAX_COMMIT \
    && git -C jax checkout -q FETCH_HEAD
git init -q xla && git -C xla fetch -q --depth 1 https://github.com/ROCm/xla.git $XLA_COMMIT \
    && git -C xla checkout -q FETCH_HEAD

# The image's check: the XLA built must be the one JAX's MODULE.bazel pins.
grep -q $XLA_COMMIT jax/MODULE.bazel
git -C xla apply ../jax/third_party/xla/wsl_vmm_large_allocations.patch

cd jax
python build/build.py build \
    --wheels=jax-rocm-plugin,jax-rocm-pjrt \
    --python_version=3.12 \
    --bazel_startup_options=--output_user_root=/tmp/primus-jax-build/bazel-jax \
    --bazel_startup_options=--bazelrc=build/rocm/rocm.bazelrc \
    --bazel_options=--config=rocm_release_wheel \
    --bazel_options=--repo_env=ROCM_PATH=$(rocm-sdk path --root) \
    --bazel_options=--repo_env=ML_WHEEL_TYPE=release \
    --bazel_options=--repo_env=ML_WHEEL_VERSION_SUFFIX=+rocm10.3.0rc0 \
    --bazel_options=--//jaxlib/tools:jaxlib_git_hash=$(git rev-parse HEAD) \
    --bazel_options=--override_repository=xla=$PWD/../xla \
    --bazel_options=--override_module=xla=$PWD/../xla \
    --verbose \
    --output_path=$PWD/../jax-wheels
cd ..

pip install jax==${JAX_VERSION} jaxlib==${JAX_VERSION} scipy==1.16
pip install jax-wheels/*.whl    # jax_rocm10_pjrt / jax_rocm10_plugin 0.12.1+rocm10.3.0rc0
```

jaxlib (since 0.11.1) knows the `jax_rocm10_*` plugin names, so the in-place rename that
v26.7 needed (`patch_installed_jax_rocm_plugin_names.py`) is gone.

### 3.7 Install TransformerEngine (JAX) from the prebuilt ROCm wheel

TransformerEngine is installed as two prebuilt ROCm wheels, both from
[the frameworks-nightlies staging index](https://rocm.frameworks-nightlies.amd.com/whl-multi-arch-staging/):
the JAX flavour and the `transformer-engine-rocm10` native core. The
`transformer_engine` meta package v26.7 also installed is gone.

```bash
TE_VERSION=2.21.0.dev0+rocm10.3.0a20261203.ce0c960

pip install \
    pybind11==3.0.4 \
    importlib-metadata==8.7.1 \
    pydantic==2.13.4 \
    flax==0.12.10

pip install \
    --index-url https://rocm.frameworks-nightlies.amd.com/whl-multi-arch-staging/ \
    --pre \
    --no-build-isolation \
    transformer_engine_rocm_jax==${TE_VERSION} \
    transformer-engine-rocm10==${TE_VERSION}
```

The Dockerfile follows this with a `sed` that adds `transformer-engine-rocm10` to
TE's core-package list in `transformer_engine/common/__init__.py`. Wheels since
`2.18.0.dev0` already list it, so the step normally changes nothing; the
automated `te` stage applies it only when the name is missing.

> **The prebuilt wheel needs `glibc ≥ 2.28`.** Verify it actually loads before
> continuing:
>
> ```bash
> python -c "import transformer_engine.jax; print('TE JAX OK')"
> ```
>
> If you see `OSError: ... version 'GLIBC_2.xx' not found`, the wheel is
> incompatible with your host. **Build TransformerEngine from source instead**
> so it links against your host's glibc.
> This is exactly what the automated `te_source` stage does
> (`bash setup.sh ... te_source ...`); the manual equivalent is:
>
> ```bash
> pip uninstall -y transformer_engine_rocm10 transformer_engine_rocm_jax
> export USE_ROCM=1 NVTE_FRAMEWORK=jax NVTE_USE_ROCM=1
> export NVTE_ROCM_ARCH="gfx942;gfx950" CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS}
> git clone --recursive https://github.com/ROCm/TransformerEngine.git
> cd TransformerEngine
> git checkout ce0c960   # commit the TE_VERSION local label refers to
> git submodule update --init --recursive
> python3 setup.py bdist_wheel && pip install dist/*.whl
> cd ..
> ```
>
> If you only hit a `GLIBCXX_3.4.32` (libstdc++) error but glibc is new enough,
> you can instead side-load a newer `libstdc++.so.6` (e.g. extracted from a
> newer distro's `libstdc++6` package) via `LD_LIBRARY_PATH` — no rebuild needed.

### 3.8 Install MaxText and its dependencies

Clone the ROCm MaxText fork and install its Python dependencies. The reference
image runs MaxText's `src/dependencies/scripts/setup.sh TF=true`; on bare metal we
run the **Python portion** of that script directly (the `apt`/`gcsfuse` steps are
the one-time root action from Section 2, and the venv already exists).
`release/v26.8` made the TensorFlow, TFDS, seqio, and JetStream extras opt-in;
`TF=true` (`--with-tf` below) is what the image uses.

> **MaxText `57de8f3d`, on `rocm-main`.** The image pins this commit and fetches
> it exactly, because `rocm-main` is force-pushed and a plain clone may no longer
> contain it. Override `MAXTEXT_COMMIT` for `setup.sh` only if you deliberately
> need a different MaxText revision.

```bash
cd ~/primus-jax-env   # or your $WORKSPACE_DIR
git clone https://github.com/ROCm/maxtext.git
cd maxtext
git fetch origin 57de8f3d78df8b1ec1226fe4203a7ac68cb316cc
git checkout 57de8f3d78df8b1ec1226fe4203a7ac68cb316cc   # the commit Dockerfile.jax-v26.11 pins

# MaxText installs its deps with uv. The default (tpu) requirements set contains
# the framework-agnostic Python deps WITHOUT any CUDA packages, which is what the
# ROCm image uses.
pip install -U setuptools wheel uv
python -m uv pip install --resolution=lowest \
    -r src/dependencies/requirements/generated_requirements/tpu-requirements.txt
python -m src.dependencies.scripts.install_pre_train_extra_deps --with-tf
python -m uv pip install --no-deps -e .
cd ..
```

> This pulls in the full `tensorflow` package (via `tensorflow-text`); the next
> step swaps it for the CPU build. It may also nudge `jax`/`jaxlib`/`scipy`
> within their allowed ranges — the ROCm PJRT/plugin installed in 3.6 remain in
> place.

### 3.9 Build TensorFlow (CPU) from source

The image rebuilds TensorFlow 2.21 (CPU) from ROCm's fork. The stock PyPI TF wheel
bundles an LLVM whose symbols collide with ROCm's `libLLVM` in Grain "spawn"
workers → **SIGSEGV on `import tensorflow` after `import jax`**. A CPU build has
correct symbol visibility and no bundled NCCL (so it also preserves the XLA→RCCL
collective fix). This is a **heavy bazel build** (about 13 min on 120 cores,
longer on smaller hosts). It uses Bazel's hermetic clang, so it needs only
`unzip`/`zip` from the host (Section 2).

TF pins its LLVM source archive by sha256, but the `mirror.tensorflow.org` copy
is gone and GitHub generates the `.tar.gz` on the fly with an unstable gzip
stream — the same commit has come back under two different hashes, with
identical contents. The image therefore hands Bazel a frozen copy through
`--distdir`. Do the same: download the archive and check it against the pinned
hash before building, and re-download if it does not match.

```bash
# bazelisk (to a user-writable location) auto-picks the bazel version TF pins.
wget -O ~/primus-jax-env/bin/bazel \
    https://github.com/bazelbuild/bazelisk/releases/download/v1.29.0/bazelisk-linux-amd64
chmod +x ~/primus-jax-env/bin/bazel
export PATH="$HOME/primus-jax-env/bin:$PATH"

git clone --depth 1 --branch upstream-v2.21.0 https://github.com/ROCm/tensorflow-upstream.git
cd tensorflow-upstream

# The image's check: the branch must still pin the LLVM archive it was built with.
BZL=third_party/xla/third_party/llvm/workspace.bzl
grep -q 3f986184ee126677dbd77edb16d6b82c057ec869fefd7a9871979941e52e837a $BZL

# Fetch the LLVM archive TF pins, and verify it (repeat the curl if sha256sum fails).
LLVM_COMMIT=$(sed -n 's/^ *LLVM_COMMIT = "\([0-9a-f]*\)".*/\1/p' $BZL)
LLVM_SHA256=$(sed -n 's/^ *LLVM_SHA256 = "\([0-9a-f]*\)".*/\1/p' $BZL)
mkdir -p /tmp/primus-jax-build/bazel_distdir
curl -fsSL -o /tmp/primus-jax-build/bazel_distdir/$LLVM_COMMIT.tar.gz \
    https://github.com/llvm/llvm-project/archive/$LLVM_COMMIT.tar.gz
echo "$LLVM_SHA256  /tmp/primus-jax-build/bazel_distdir/$LLVM_COMMIT.tar.gz" | sha256sum -c

bazel --output_user_root=/tmp/primus-jax-build/bazel build //tensorflow/tools/pip_package:wheel \
    --distdir=/tmp/primus-jax-build/bazel_distdir \
    --repo_env=WHEEL_NAME=tensorflow_cpu \
    --repo_env=HERMETIC_PYTHON_VERSION=3.12
pip uninstall -y tensorflow tensorflow-cpu tensorflow_cpu
pip install --no-deps bazel-bin/tensorflow/tools/pip_package/wheel_house/tensorflow_cpu-2.21.0-cp312-cp312-linux_x86_64.whl
cd ..
```

> **Lighter alternative:** if you don't want the bazel build, `pip install
> --no-deps tensorflow-cpu==$(pip show tensorflow | awk '/^Version:/{print $2}')`
> installs a CPU wheel that avoids the bundled-NCCL clash. It may still hit the
> LLVM-symbol SIGSEGV in Grain workers — the from-source build is the robust fix.
> The automated recipe exposes this as the `tf_cpu_fix` stage.

### 3.10 Install Primus and Primus-Turbo

The v26.11 image clones Primus at commit `b19432de` on `release/v26.11` (the
build commit). Check out the same commit to match the image. `release/v26.11`
has gained cherry-picks since the image was built (through `233e054b`,
2026-12-12: MLPerf and DLRM fixes and the perf catalog); to take them, check out
`release/v26.11` instead, which is recommended (`export
PRIMUS_COMMIT=release/v26.11` for `setup.sh`).

```bash
cd ~/primus-jax-env   # or your $WORKSPACE_DIR
git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
cd Primus
git fetch origin b19432de537ccf3370dfc4a4b2adca3ff7017a90
git checkout b19432de537ccf3370dfc4a4b2adca3ff7017a90   # the commit Dockerfile.jax-v26.11 pins
git submodule update --init third_party/maxtext/

# The JAX path does not install Primus' torch-oriented requirements.txt.
# Remove stale dataclasses backports that conflict on modern Python:
pip uninstall -y dataclasses dataclasses_json
```

Then Primus' JAX requirements and the image's CVE-fix pins:

```bash
# Primus' JAX runtime deps (also installed by the MaxText pre-train hook at
# launch time):
pip install -r requirements-jax.txt

# CVE-fix pins from the image, with jax/jaxlib re-pinned as a guardrail:
pip install --upgrade \
    pillow==13.0.0 starlette==1.3.1 pyasn1==0.6.5 cryptography==50.0.0 \
    httplib2==0.32.0 aiohttp==3.14.4 urllib3==2.8.0 virtualenv==21.14.13 \
    filelock==4.2.4 black==26.10.1 msgpack==1.2.3 setuptools==80.10.2 \
    flax==0.12.10 keras==3.15.0 nltk==3.10.4 oauthlib==4.0.1 \
    jax==0.12.1 jaxlib==0.12.1
cd ..
```

> The image runs this last step with `uv pip install --upgrade`, which re-resolves
> *every* installed package, so the v26.11 image ends up with newer numpy (2.5.5),
> scipy (1.18.1), and protobuf (7.x). pip's `--upgrade` only touches the packages
> named, so a bare-metal install keeps MaxText's own pins. This is the largest
> difference between the two package sets; training was unaffected when this was
> validated for v26.10.

If you already have a local Primus checkout (e.g. this repository), you can skip
the clone and just run the `git submodule update`, `pip uninstall`, and
`pip install -r requirements-jax.txt` steps from its root.

The image then builds **Primus-Turbo's JAX extension**, which provides MaxText's
grouped GEMM for dropless MoE (`use_turbo_grouped_gemm: true`) — hipBLASLt on
gfx942, FlyDSL and hipBLASLt on gfx950 — and, new in v26.11, DeepEP expert
parallelism (`use_turbo_deepep_dispatch: true`). It is built for both
architectures and installed with `--no-deps` so the JAX pins stay; `flydsl` is
its only extra dependency (inert on gfx942).

Since v26.11 it is built **after UCX and OpenMPI (Section 4)**, with rocSHMEM:
Primus-Turbo compiles rocSHMEM in, for DeepEP across nodes, only when it finds
both `librocshmem.a` (in the `rocm-sdk-devel` wheel) and `MPI_HOME`. The static
library also needs `libhsakmt` (from the ROCm wheels) on the link line, and the
RDMA libraries of Sections 2.3 and 2.4 (`libibverbs`, `libmlx5`, `libionic`).
The image's build stops if rocSHMEM did not get compiled in; set
`PRIMUS_TURBO_REQUIRE_ROCSHMEM=0` to accept a build without it (DeepEP inside a
node does not need rocSHMEM).

```bash
export MPI_HOME=$HOME/primus-jax-env/ompi/install   # the OpenMPI prefix of Section 4.2
HSAKMT=$(find "$(python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')" \
    -name 'libhsakmt*.so*' -o -name 'libhsakmt*.a' | head -1)
test -n "$HSAKMT"

git clone --recurse-submodules https://github.com/AMD-AGI/Primus-Turbo.git
cd Primus-Turbo
git fetch origin fb5bd77a28d297d646ff6921595f4cf9c1a84fb8
git checkout fb5bd77a28d297d646ff6921595f4cf9c1a84fb8   # the commit Dockerfile.jax-v26.11 pins
git submodule update --init --recursive
PRIMUS_TURBO_FRAMEWORK=JAX GPU_ARCHS="gfx942;gfx950" MAX_JOBS=$(nproc) \
    ROCSHMEM_HOME=$ROCM_PATH MPI_HOME=$MPI_HOME \
    LDFLAGS="-L$(dirname $HSAKMT) -Wl,-rpath,$(dirname $HSAKMT) -Wl,--no-as-needed -lhsakmt -Wl,--as-needed" \
    pip install --no-build-isolation --no-deps -e ".[jax]"
pip install --no-deps flydsl==0.3.4.1
python -c "import primus_turbo.jax.lax as l; print('primus_turbo.jax OK')"
# The image's check that rocSHMEM is compiled in (internode DeepEP):
python -c "from primus_turbo.jax._C import deep_ep as d; print('rocSHMEM:', d.has_rocshmem())"
cd ..
```

> **Which MaxText does Primus run?** At launch, Primus resolves the MaxText
> backend from the `MAXTEXT_PATH` environment variable, falling back to its own
> `third_party/maxtext` submodule. Set `MAXTEXT_PATH` to the checkout you
> installed dependencies into (Section 3.8) so the code and the installed deps
> match — the automated `env.sh` does this for you.

### 3.11 Build RCCL from source (optional, into the ROCm tree)

> **Not needed for v26.11.** The pip ROCm SDK ships RCCL 2.32.7, which is what
> `rocm/jax-training:maxtext-v26.11` uses, so skip this section unless you are
> reproducing v26.6 or your fabric needs the `rocm-systems` net-ib fix
> (ROCM-27881).

This rebuilds RCCL from `rocm-systems` and drops the libraries into the ROCm tree
so JAX/XLA collectives use it, replacing the `librccl*` symlinks that
`rocm-sdk-libraries` installs. Requires the ROCm toolchain (`hipcc`) from
Section 3.4.

```bash
git clone https://github.com/ROCm/rocm-systems.git
cd rocm-systems
git checkout 9e5e4084a4b8e1e86551b0eb054725c62354a926
cd projects/rccl
./install.sh -l --prefix build/ --amdgpu_targets="${PYTORCH_ROCM_ARCH}"
        && rm -f "$ROCM_PATH"/lib/librccl* \
        && cp -r build/release/librccl* "$ROCM_PATH/lib/"
cd ../../..
```

---

## 4. Multi-node communication stack (UCX, OpenMPI)

These build from source and install into user-writable prefixes (no root
needed, except the RDMA and AINIC packages already handled in Sections 2.3 and
2.4). The automated `ucx` and `openmpi` stages do this, into
`$PRIMUS_JAX_BASE/ucx/install` and `$PRIMUS_JAX_BASE/ompi/install`.

> **Does JAX MaxText need UCX/OpenMPI?** MaxText does not launch through them —
> JAX forms its process group through the **JAX distributed coordinator**
> (`JAX_COORDINATOR_IP`/`JAX_COORDINATOR_PORT`, which Primus sets from
> `MASTER_ADDR`/`MASTER_PORT`) and runs collectives over **RCCL**; there is no
> `mpirun` launch. But since v26.11 the image builds **Primus-Turbo against this
> OpenMPI** (`MPI_HOME`), which is what compiles rocSHMEM, and so internode
> DeepEP, into it (Section 3.10). Build this section **before Primus-Turbo**. If
> you skip it, build Primus-Turbo with `PRIMUS_TURBO_REQUIRE_ROCSHMEM=0`:
> internode DeepEP is then unavailable, and the rest of MaxText pretraining is
> unaffected.

> **Multi-node: make all local GPUs visible to each process.** On each node,
> every rank/process must see all local GPUs, otherwise JAX enumerates only a
> single device per node. Export `CUDA_VISIBLE_DEVICES` covering every local GPU
> (the ROCm PJRT plugin honors the CUDA-named variable) before launching:
>
> ```bash
> export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPUS_PER_NODE - 1)))   # e.g. 0,1,2,3,4,5,6,7
> ```
>
> Add it to your activation script (Section 5) or your job launcher. It is
> intentionally **not** hard-coded in `env.sh`, since the right value depends on
> how ranks are pinned to GPUs on your host/scheduler.

### 4.1 UCX

```bash
cd ~/primus-jax-env
UCX_VERSION="1.18.0"
wget https://github.com/openucx/ucx/releases/download/v${UCX_VERSION}/ucx-${UCX_VERSION}.tar.gz
mkdir -p ucx-${UCX_VERSION}
tar -zxf ucx-${UCX_VERSION}.tar.gz -C ucx-${UCX_VERSION} --strip-components=1
cd ucx-${UCX_VERSION}
mkdir build && cd build
../configure --prefix=$HOME/primus-jax-env/ucx/install --with-rocm=${ROCM_PATH}
make -j 16 && make install
cd ../..

export UCX_INSTALL_DIR=$HOME/primus-jax-env/ucx/install
```

### 4.2 OpenMPI

```bash
MPI_VERSION="4.1.6"
wget https://download.open-mpi.org/release/open-mpi/v$(echo "${MPI_VERSION}" | cut -d. -f1-2)/openmpi-${MPI_VERSION}.tar.gz
mkdir -p ompi-${MPI_VERSION}
tar -zxf openmpi-${MPI_VERSION}.tar.gz -C ompi-${MPI_VERSION} --strip-components=1
cd ompi-${MPI_VERSION}
mkdir build && cd build
# Install to a user-writable prefix instead of /opt to avoid sudo
../configure --prefix=$HOME/primus-jax-env/ompi/install --with-ucx=${UCX_INSTALL_DIR} \
    --disable-oshmem --disable-mpi-fortran
make -j 16 && make install
cd ../..

export MPI_HOME=$HOME/primus-jax-env/ompi/install   # Primus-Turbo builds rocSHMEM against it
```

> The Dockerfile installs UCX under `/workspace/ucx-<version>` and OpenMPI under
> `/ompi-<version>`, and sets `UCX_INSTALL_DIR` and `MPI_HOME` to them; it puts
> neither on `PATH` or `LD_LIBRARY_PATH`. The `$HOME/...` prefixes above keep it
> unprivileged. Add `$MPI_HOME/bin` to `PATH` only if you launch other workloads
> with `mpirun`.

---

## 5. Make the environment reproducible (activation script)

Many of the variables above (especially the ROCm paths and the `NVTE_*` / `XLA_*`
runtime flags) must be present in **every** shell that runs training. Append them
to the venv's activation script so they're set whenever you
`source ~/primus-jax-env/bin/activate`:

```bash
cat >> ~/primus-jax-env/bin/activate <<'EOF'

# ---- Primus JAX host environment ----
export PYTORCH_ROCM_ARCH="gfx942;gfx950"
export ROCM_AMDGPU_TARGETS="gfx942,gfx950"
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0
export HSA_NO_SCRATCH_RECLAIM=1
export ROCPROFILER_QUEUE_INTERPOSITION=0
export DEBUG_HIP_DYNAMIC_QUEUES=0

# ROCm lives in the pip SDK (Section 3.4).
export ROCM_PATH=$(python -c 'import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))')
export ROCM_HOME=$ROCM_PATH
export HIP_PLATFORM=amd
export HIP_PATH=$ROCM_PATH
export HIP_CLANG_PATH=$ROCM_PATH/llvm/bin
export HIP_INCLUDE_PATH=$ROCM_PATH/include
export HIP_LIB_PATH=$ROCM_PATH/lib
export HIP_DEVICE_LIB_PATH=$ROCM_PATH/lib/llvm/amdgcn/bitcode
export PATH="$ROCM_PATH/bin:$HIP_CLANG_PATH:$PATH"
# The image blanks LD_LIBRARY_PATH so TE + JAX use RPATH.
export LD_LIBRARY_PATH=""
export LIBRARY_PATH="$HIP_LIB_PATH:$ROCM_PATH/lib64"
export CPATH=$HIP_INCLUDE_PATH
export CPLUS_INCLUDE_PATH=$ROCM_PATH/include/hipccl
export PKG_CONFIG_PATH="$ROCM_PATH/lib/pkgconfig"

# UCX + OpenMPI (Section 4), as the image's UCX_INSTALL_DIR / MPI_HOME
export UCX_INSTALL_DIR=$HOME/primus-jax-env/ucx/install
export MPI_HOME=$HOME/primus-jax-env/ompi/install

# Point Primus at the MaxText checkout whose deps we installed
export MAXTEXT_PATH=$HOME/primus-jax-env/maxtext

# TransformerEngine (ROCm) runtime flags for JAX
export NVTE_ROCM_ARCH="$PYTORCH_ROCM_ARCH"
export NVTE_USE_ROCM=1
export NVTE_USE_HIPBLASLT=1
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export NVTE_FUSED_ATTN=1
export NVTE_CK_USES_BWD_V3=1
export NVTE_CK_USES_FWD_V3=1
export NVTE_CK_IS_V3_ATOMIC_FP32=1
export NVTE_CK_HOW_V3_BF16_CVT=2

# AMD GPU runtime knobs
export GPU_MAX_HW_QUEUES=2
export HIP_FORCE_DEV_KERNARG=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export NCCL_DEBUG=VERSION
# Bare-metal only: force RCCL to use its built-in ROCm IB/RoCE transport. On a
# host, /usr/local/lib/librccl-net.so is on the default loader path and is
# ABI-incompatible with the from-source RCCL (undefined symbol
# ncclNetPlugin_v11/_v10 -> falls back to v9 -> segfault at clique init). The
# image ships no librccl-net.so, so this matches it.
export NCCL_NET_PLUGIN=none

# XLA / JAX runtime settings (the image uses .9)
export XLA_PYTHON_CLIENT_MEM_FRACTION=.9
export XLA_FLAGS="--xla_gpu_memory_limit_slop_factor=95 --xla_gpu_reduce_scatter_combine_threshold_bytes=8589934592 --xla_gpu_enable_latency_hiding_scheduler=True --xla_gpu_all_gather_combine_threshold_bytes=8589934592 --xla_gpu_enable_triton_gemm=False --xla_gpu_enable_cublaslt=True --xla_gpu_autotune_level=0 --xla_gpu_enable_all_gather_combine_by_dim=FALSE --xla_gpu_enable_command_buffer=''"
# ---- end Primus JAX host environment ----
EOF
```

> The automated `tools/installation-jax/env.sh` sets all of the above (and
> auto-detects the GPU arch); prefer sourcing it over hand-editing `activate`.

---

## 6. Verify the installation

```bash
source ~/primus-jax-env/bin/activate   # or: source tools/installation-jax/env.sh

# GPUs visible to ROCm?
rocm-smi || ls -l /dev/kfd /dev/dri

# JAX sees the GPUs?
python -c "import jax; print('jax', jax.__version__); \
print('backend:', jax.default_backend()); \
print('devices:', jax.devices())"

# Key libraries import cleanly? (import transformer_engine.jax — this actually
# loads TE's shared lib, which is what fails on glibc < 2.28 with the prebuilt wheel)
python -c "import jax, jaxlib, flax, transformer_engine.jax; print('JAX/flax/TE OK')"

# Run a Primus MaxText training directly (no container). Use the config dir that
# matches your GPU: MI300X/ or MI325X/ for gfx942, MI355X/ for gfx950 (MI350X/MI355X).
cd ~/primus-jax-env/Primus   # or your Primus checkout
./primus-cli direct -- train pretrain \
  --config examples/maxtext/configs/MI300X/llama2_7B-bf16-pretrain.yaml
  # gfx950: --config examples/maxtext/configs/MI355X/llama2_7B-bf16-pretrain.yaml
```

`jax.default_backend()` should report `gpu` (ROCm), and `jax.devices()` should
list your AMD GPUs. Use `primus-cli direct` (not `container`) since you are
running on bare metal with everything installed in your environment.

---

## 7. Other important considerations

- **Python version**: MaxText requires Python ≥ 3.12. If your venv is older, the
  build will fail; get a 3.12 interpreter with `uv` (no sudo — see Section 2.1)
  and recreate it. The automated `setup.sh` does this for you (it provisions
  Python 3.12 via `uv` and recreates a too-old venv automatically).
- **GPU device access without root**: the user running training must be able to
  read/write `/dev/kfd` and `/dev/dri/*` — usually via membership in the `video`
  and `render` groups (`sudo usermod -aG video,render $USER`, then re-login).
- **Hugging Face access**: for gated models/tokenizers, export your token
  (`export HF_TOKEN=hf_xxx` and/or `huggingface-cli login`).
- **Install order is load-bearing**: MaxText → TensorFlow (from source)
  → ROCm JAX/PJRT/plugin → TransformerEngine → Primus → UCX/OpenMPI →
  Primus-Turbo. MaxText's `setup.sh` pulls in a stock `jax`/`tensorflow`, so the
  ROCm JAX must be installed *after* MaxText (to override it) and *before* TE (or
  `jaxlib` gets clobbered), and Primus-Turbo must come after OpenMPI or rocSHMEM
  is compiled out. The automated `setup.sh` stage order enforces this.
- **RDMA / multi-node limits**: high-performance networking typically requires
  `ulimit -l unlimited` and possibly hugepages, configured in
  `/etc/security/limits.conf` (admin help). Verify NICs with `ibv_devinfo` /
  `ibstat`. JAX uses the distributed coordinator (`JAX_COORDINATOR_IP` /
  `JAX_COORDINATOR_PORT`), which Primus sets from `MASTER_ADDR` / `MASTER_PORT`.
- **Version drift**: the ROCm SDK wheels, the JAX version and the ROCm/jax and
  ROCm/xla commits, the TransformerEngine wheel, the TensorFlow source revision,
  and the MaxText, Primus and Primus-Turbo commits are all pinned to one release
  (see the table in Section 1.1). v26.11 pins a TransformerEngine nightly, and
  nightly indexes are pruned. If you change one, you may need to update the
  others. The Docker image is the authoritative, tested combination — match its
  `Dockerfile` ARGs when in doubt.
- **Automated scripts**: the manual steps in Sections 3 and 4 are automated by
  [tools/installation-jax/](https://github.com/AMD-AGI/Primus/tree/main/tools/installation-jax)
  (see *Quick path* above). The system packages of Section 2 still need root.

---

## 8. Quick reference: minimal vs. full install

If you only need **single-node MaxText pretraining**, you can skip the
multi-node components:


| Component                                              | Needed for                          |
| ------------------------------------------------------ | ----------------------------------- |
| ROCm (pip SDK), JAX + PJRT/plugin, TransformerEngine (JAX) | Core MaxText training (install these) |
| MaxText + its deps, TensorFlow (from source)            | Core MaxText training (install these) |
| Primus + `third_party/maxtext`                         | Running MaxText via Primus          |
| Primus-Turbo (JAX) + `flydsl`                          | MoE configs with `use_turbo_grouped_gemm: true` or `use_turbo_deepep_dispatch: true` (as in the image) |
| gcsfuse                                                | Reading data from GCS buckets only  |
| UCX, OpenMPI, RDMA libraries, AINIC                     | Multi-node distributed training, and Primus-Turbo's rocSHMEM (internode DeepEP; build them before Primus-Turbo) |


Install the core rows first, validate with Section 6, then add the optional
components as your workload requires.
