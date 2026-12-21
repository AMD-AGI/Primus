# Bare-metal installation: build the Primus training stack from source (no Docker)

This guide explains how to build the **full Primus training software stack directly on a host machine**, without using the AMD published training Docker image. It is intended for users who, for policy or operational reasons, cannot run containers and need to reproduce the same environment on bare metal.

It is derived from the official training Dockerfile — currently
[`Dockerfile.primus-v26.11`](https://github.com/AMD-AGI/Primus/blob/main/.github/workflows/docker-release/Dockerfile.primus-v26.11) — and installs the same components and versions. Wherever possible, everything is installed **inside a Python virtual environment and without `sudo`**. The only steps that require root are a small set of OS-level system libraries (installed with `apt`), and a couple of optional networking packages used for multi-node training.

> **Important**: This is a long, build-heavy process. A full from-source build (TransformerEngine, Flash Attention, aiter, Primus-Turbo) can take **several hours** and needs a machine with many CPU cores, plenty of RAM, and tens of GB of free disk. The Docker image remains the recommended and best-supported path. Use this guide only when containers are not an option.

> **Python 3.12 is used throughout.** It is what the image uses and what every source build here is validated against. Ubuntu 22.04 ships 3.10; the automated scripts provision a private CPython 3.12 for you without root, and for a manual build you supply one yourself. See [Section 4.1](#41-create-the-virtual-environment-python-312).

> **Using the JAX MaxText backend instead?** This guide builds the PyTorch stack (Megatron-LM / TorchTitan). For the JAX / MaxText backend, follow the leaner [JAX bare-metal installation guide](bare-metal-installation-jax.md) instead.

---

## 0. The key idea: ROCm comes from pip, not from a system install

The most important thing to understand is that this stack **does not require a system-wide ROCm installation**. ROCm is delivered as Python wheels (AMD "TheRock" multi-arch wheels; in v26.11 the ROCm 10.3 release candidate `10.3.0rc0`):

- `rocm-sdk-devel`, `rocm-sdk-device-gfx942`, `rocm-sdk-device-gfx950` provide the ROCm toolchain (HIP, hipBLASLt, compilers, headers, libraries) **inside the virtual environment**.
- `torch`, `torchvision`, `torchaudio` and the `amd-*-device-gfx*` packages provide a ROCm-enabled PyTorch built against those wheels.

This means almost the entire stack can be installed **without root** into a venv. The only host-level requirements from the system administrator are:

- The **AMD GPU kernel driver (amdgpu / ROCm KMD)** must already be installed and loaded on the host (`/dev/kfd` and `/dev/dri` must exist, and the user must have permission to access them — typically by being in the `video` and `render` groups).
- A small set of **build/runtime system libraries** (see [Section 3](#3-system-packages-need-root-one-time)).

You do **not** need to install the full ROCm user-space stack system-wide.

---

## 1. Recommended path: the automated scripts

The helper scripts in [tools/installation/](https://github.com/AMD-AGI/Primus/tree/main/tools/installation) build the entire single-node environment for you: the Python 3.12 interpreter, the venv, the ROCm/PyTorch wheels, every source-built kernel library, and Primus itself. They are the maintained path and are kept in sync with the reference Dockerfile — prefer them over the manual reference in [Section 4](#4-manual-build-reference).

There are two files:

- **`env.sh`** — defines the install location and exports every environment variable the build and runtime need (ROCm paths, `NVTE_*` flags, cache locations). Source it both during the build and every time you use the environment.
- **`setup.sh`** — runs the install in re-runnable **stages**. It sources `env.sh` automatically.

### 1.1 Before you start

- System packages from [Section 3](#3-system-packages-need-root-one-time) must already be present (a C++ compiler, `git`, `make` and the build basics). These need root, so the scripts do not install them.
- The GPU driver must be loaded and your user must be able to access `/dev/kfd` and `/dev/dri/*`.
- Python 3.12 is handled for you: if no suitable interpreter is found, `setup.sh` fetches a standalone CPython 3.12 with [`uv`](https://docs.astral.sh/uv/). No root, no `apt`.
- **`uv` itself is optional to pre-install.** If it is missing, `setup.sh` downloads it into `$PRIMUS_BASE/bin` from `astral.sh`. Install it yourself if that download is blocked, or if you prefer not to pipe a script into a shell — see [Installing `uv`](#installing-uv).

### 1.2 Choose where it installs (required)

`PRIMUS_BASE` **has no default and must be exported.** The right location is site-specific, so the scripts refuse to guess and stop with an error if it is unset. Point it at a directory you can write to with tens of GB free; it holds the venv, the provisioned interpreter, and the kept checkouts.

```bash
export PRIMUS_BASE="$HOME/envs/primus-env"   # venv + interpreter + checkouts (persistent)
export SRC_DIR=/tmp/primus-build             # transient build sources (optional override)
```

The scripts detect your GPU architecture automatically and build only for it — `gfx942` (MI300X/MI325X) or `gfx950` (MI350X/MI355X) — which keeps the build as short as possible. Override it with `export PYTORCH_ROCM_ARCH="gfx942;gfx950"` only if you need a different target, such as one environment shared across both.

### 1.3 Build the environment

```bash
cd tools/installation

bash setup.sh            # run all default stages, in order
bash setup.sh --list     # list available stages (works without PRIMUS_BASE)
bash setup.sh te         # re-run a single stage (e.g. rebuild TransformerEngine)
bash setup.sh venv torch # run a subset of stages
```

Expect hours rather than minutes. Running it detached avoids losing the build to a dropped connection:

```bash
nohup bash setup.sh > ~/primus-setup.log 2>&1 &
tail -f ~/primus-setup.log
```

Stages are idempotent, so if a build fails you can fix the cause and re-run just that stage — exporting the same `PRIMUS_BASE` again, since that is how it finds the venv. On failure the script stops immediately and prints which stage failed.

Default stages (single-node training path):

```
venv → torch → te → flash_attn → torchtune → torchao → pydeps
     → grouped_gemm → causal_conv1d → mamba → primus → aiter → turbo
     → boto → cleanup → manifest
```

Optional: `torchrec` (DLRM / recommendation stack).

Order matters if you cherry-pick: `te` and `flash_attn` are built against the installed torch (`--no-build-isolation`), so `torch` must have run first.

### 1.4 Use the environment for a training job

```bash
# Use the SAME PRIMUS_BASE you built with
export PRIMUS_BASE="$HOME/envs/primus-env"
source tools/installation/env.sh    # activates the venv + sets all ROCm/NVTE vars

python -c "import torch; print('gpu:', torch.cuda.is_available())"

# Primus is checked out under $WORKSPACE_DIR
cd "$WORKSPACE_DIR/Primus"
./primus-cli direct -- train pretrain \
  --config examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml
```

Use `primus-cli direct` (not `container`), since you are running on bare metal with everything installed in your environment.

### 1.5 What the scripts do NOT do

- **System (`apt`) packages** ([Section 3](#3-system-packages-need-root-one-time)): skipped — they need root.
- **Multi-node networking** ([Section 5](#5-multi-node-communication-stack-ucx-and-openmpi)): UCX, OpenMPI and AMD AINIC are not built. Single-node training works without them.
- **FBGEMM / DLRM benchmarks**: not built (`torchrec` is an optional stage; FBGEMM additionally needs apt `libtbb-dev`).
- **MLPerf logging (AMD `mlperf-common`, formerly `primus_mllog`)**: not part of the core training path and not installed; the MLPerf `run_with_docker.sh` launchers install it.

### 1.6 Where the scripts deliberately differ from the Dockerfile

A handful of places diverge on purpose, because copying the Dockerfile exactly produces an environment that does not work outside the container — several of its floating (unpinned) dependencies have since drifted to versions that break. The short list:

- **`apex` is pinned** to the exact build the image resolved, because the Dockerfile installs it unpinned.
- **`flydsl` is pinned to the version the image resolves** (0.5.5 in v26.11), restated because Primus-Turbo is installed with `--no-deps`. `setup.sh` then checks for the symbol AITER's CK/HIP kernels need (`flydsl.expr.vector`, which 0.3.0 removed) and, if it is missing, warns that AITER runs Triton-only rather than stopping: the image ships the same flydsl.
- **`filelock==4.2.1` is re-pinned with `--no-deps` after Primus' requirements**, which cap it below 4; the image forces the same version with `uv pip install --override`, which pip lacks.
- **The CUDA-only `nvidia-cutlass-dsl` / `quack-kernels` that mamba pulls in are uninstalled.** Their MLIR bindings share a process-wide registry with FlyDSL's, so whichever loads second aborts ([#955](https://github.com/AMD-AGI/Primus/issues/955)); no ROCm path can run those kernels anyway.
- **torchtune is installed with `huggingface-hub<2`.** The image capped it in its Flux stage until v26.10 removed that stage, and its resolve still lands below 2; without the cap pip backtracks `tokenizers` to an sdist that cannot build without Rust.
- **Installs go through `pip`, not `uv`.** The scripts rely on pip's constraint file (below) to protect the ROCm torch/triton.
- **`NVTE_CK_IS_V3_ATOMIC_FP32=1` on gfx942** instead of the Dockerfile's `0`: without fp32 atomics the CK v3 backward attention kernel produces `Inf` gradients on MI300X/MI325X at the first training step. This matches the MI300X/MI325X block in [training recipes](../02-user-guide/end-to-end-training-recipes.md); gfx950 keeps the Dockerfile value.
- **pip is constrained** so no later install can replace the ROCm `torch`/`triton` with upstream CUDA builds.

Each one is documented with the exact failure it avoids in
[tools/installation/README.md](https://github.com/AMD-AGI/Primus/blob/main/tools/installation/README.md). Read that before "correcting" any of them back.

---

## 2. Required software stack for distributed LLM training

The complete environment is composed of the following layers:

| Layer                   | Component                                                                                   | Source                  | Needs root?                      |
| ----------------------- | ------------------------------------------------------------------------------------------- | ----------------------- | -------------------------------- |
| Kernel / hardware       | AMD GPU driver (amdgpu KMD), GPU device access                                              | OS / admin              | Yes (one-time, by admin)         |
| OS libraries            | Build toolchain + runtime libs (`g++`, `git`, RDMA, hwloc, etc.)                            | `apt`                   | Yes (one-time)                   |
| Python                  | CPython 3.12 (matches the image)                                                            | `uv` / standalone build | No                               |
| ROCm user-space         | `rocm-sdk-devel` + device packages                                                          | pip (TheRock wheels)    | No (venv)                        |
| Deep learning framework | PyTorch ROCm (`torch`, `torchvision`, `torchaudio`, `apex`)                                 | pip (TheRock wheels)    | No (venv)                        |
| Accelerated kernels     | Flash Attention, TransformerEngine, aiter, grouped_gemm, Primus-Turbo, causal-conv1d, mamba | pip / build from source | No (venv)                        |
| Training frameworks     | torchtune, torchao, torchrec, FBGEMM                                                        | build from source / pip | No (venv)                        |
| Multi-node comms        | UCX, OpenMPI, AMD AINIC (libionic)                                                          | build from source / apt | Mostly no (AINIC libs need root) |
| Primus                  | Primus + submodules (Megatron-LM, TorchTitan, etc.)                                         | git + pip               | No (venv)                        |
| Python deps             | datasets, transformers, accelerate, trl, wandb, etc.                                        | pip                     | No (venv)                        |

For a **distributed (multi-node) training job** specifically, beyond PyTorch and ROCm you additionally need:

- **RCCL** (AMD's collective library) — provided by the ROCm SDK wheels.
- **UCX + OpenMPI** — point-to-point transport and the MPI launcher.
- **AMD AINIC / RDMA stack** (`libibverbs`, `rdma-core`, `libionic`) — for high-performance networking on AMD Pensando NICs.
- Correct GPU/NIC device permissions and (often) hugepages / `ulimit -l unlimited` for RDMA.

---

## 3. System packages (need root, one-time)

These are OS-level libraries needed to *build* the rest of the stack and to run RDMA networking. They must be installed by someone with root, but this is a **one-time** action; everything afterward is done unprivileged in a venv. On a shared/managed host, ask your administrator to install them once.

> If you genuinely cannot get root at all, these packages must already be present on the host. There is no supported way to install system `.deb` packages without root. The remainder of the guide then runs entirely without root.

### 3.1 Build toolchain and core libraries

```bash
sudo apt update
sudo apt install -y \
    gfortran git git-lfs ninja-build g++ pkg-config xxd patchelf \
    automake libtool autoconf flex ccache \
    python3-venv python3-dev python3-pip python-is-python3 \
    libegl1-mesa-dev liblzma-dev libdw1 libdrm-dev libz3-dev \
    wget xz-utils ffmpeg numactl pciutils
```

`libtbb-dev` is additionally required if you intend to build FBGEMM.

### 3.2 RDMA / networking libraries (needed for multi-node training)

```bash
sudo apt install -y \
    rdma-core libibverbs-dev ibverbs-utils infiniband-diags \
    ethtool kmod dpkg-dev jq \
    libevent-dev libhwloc-dev libmunge-dev \
    software-properties-common
```

### 3.3 AMD AINIC library (optional, for AMD Pensando NICs)

This pulls a vendor `.deb` from the AMD radeon repository. Skip it if you are not using AMD AINIC networking.

```bash
# Pin to the version used by the reference image
AINIC_BUNDLE_VERSION="1.117.5-a-196"

sudo add-apt-repository -y \
  "deb https://repo.radeon.com/amdainic/pensando/ubuntu/${AINIC_BUNDLE_VERSION} noble main"
sudo apt update --allow-insecure-repositories
sudo apt install -y --allow-unauthenticated libionic-dev libionic1
```

---

## 4. Manual build reference

This section is **reference material**, not a maintained walkthrough: it records the exact versions and the non-obvious build steps so you can audit or adapt the process. For an actual install, use the scripts in [Section 1](#1-recommended-path-the-automated-scripts) — they encode everything below plus the workarounds listed in [Section 1.6](#16-where-the-scripts-deliberately-differ-from-the-dockerfile).

The authoritative source of versions is always the reference Dockerfile.

### 4.1 Create the virtual environment (Python 3.12)

Use Python 3.12, which matches the image and is what the source builds are validated against. Ubuntu 22.04 has 3.10, and installing 3.12 with `apt` needs root — the no-root option is a standalone build, which is what `uv` provides.

#### Installing `uv`

Either method works and neither needs root. `setup.sh` performs the second one automatically when `uv` is missing, so you only need to do this by hand for a manual build, or if the `astral.sh` download is blocked on your network.

```bash
# A. via pip, using whatever Python you already have.
#    --user puts it in ~/.local/bin, one of the locations setup.sh searches.
python3 -m pip install --user uv

# B. via the standalone installer (what setup.sh uses)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Make sure the result is on your `PATH` (`uv --version` should work). If you cannot install `uv` at all, supply your own 3.12 interpreter instead and skip it entirely — the scripts accept `PRIMUS_PYTHON=/path/to/python3.12`, and for a manual build just point `PY312` at it below.

#### Create the venv

```bash
uv python install 3.12
PY312="$(uv python find 3.12)"

"$PY312" -m venv ~/primus-env
source ~/primus-env/bin/activate
python --version          # must report 3.12.x

# Build/runtime knobs (match the Dockerfile)
export MAX_JOBS=128                              # lower if you have fewer cores / less RAM
export PYTORCH_ROCM_ARCH="gfx942;gfx950"         # MI300/MI325 = gfx942, MI350/MI355 = gfx950
export ROCM_AMDGPU_TARGETS="gfx942,gfx950"
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0        # avoids HSA_STATUS_ERROR_OUT_OF_RESOURCES
export HSA_NO_SCRATCH_RECLAIM=1
```

> Set `PYTORCH_ROCM_ARCH` to only the architecture(s) you actually have to speed up source builds (e.g. `"gfx942"` for MI300X-only).

### 4.2 Bootstrap build tooling

```bash
pip install --upgrade pip
pip install \
    pybind11 typeguard \
    wheel==0.46.2 cmake==3.31.6 ninja==1.11.1.3 \
    packaging==25.0 setuptools==80.10.2
```

### 4.3 Install ROCm + PyTorch from the TheRock multi-arch wheels

This replaces a system ROCm install. Install the base deps first — `apex` declares `cxxfilt`, `pytest` and `ninja` requirements that the ROCm index does not serve, so they must be present before the torch resolve.

```bash
pip install \
    cxxfilt==0.3.0 tqdm==4.67.3 pyyaml==6.0.3 pytest==9.0.3 \
    matplotlib==3.10.9 pandas==2.3.3 py-cpuinfo==9.0.0 build==1.5.0 \
    filelock==4.2.1 sympy==1.14.0 networkx==3.6.1 jinja2==3.1.6 fsspec==2026.6.0

# One coherent ROCm build, pinned as the image pins it: the ROCm 10.3 release
# candidate. ROCm core and the torch set live on two separate rc.repo.amd.com indexes.
ROCM_SDK="10.3.0rc0"
ROCM_BUILD="rocm${ROCM_SDK}"

python -m pip uninstall -y torch
python -m pip install \
    --index-url https://rc.repo.amd.com/rocm/core/whl-next \
    --extra-index-url https://rc.repo.amd.com/rocm/pytorch/whl-next --pre \
    rocm==${ROCM_SDK} \
    rocm-bootstrap \
    rocm-sdk-core==${ROCM_SDK} \
    rocm-sdk-devel==${ROCM_SDK} \
    rocm-sdk-libraries==${ROCM_SDK} \
    torch==2.15.0+${ROCM_BUILD} \
    amd-torch-device-gfx942==2.15.0+${ROCM_BUILD} \
    amd-torch-device-gfx950==2.15.0+${ROCM_BUILD} \
    rocm-sdk-device-gfx942==${ROCM_SDK} \
    rocm-sdk-device-gfx950==${ROCM_SDK} \
    torchaudio==2.11.1+${ROCM_BUILD} \
    torchvision==0.29.2+${ROCM_BUILD} \
    amd-torchvision-device-gfx942==0.29.2+${ROCM_BUILD} \
    amd-torchvision-device-gfx950==0.29.2+${ROCM_BUILD} \
    apex==1.15.0+${ROCM_BUILD}   # unpinned in the Dockerfile; the build the image resolved

# apex JIT-compiles its fused wgrad kernel at run time with a hardcoded
# -std=c++17, which hits a C++20 #error; the image flips it to C++20.
sed -i 's/-std=c++17/-std=c++20/g' \
    "$(python -c 'import os, sysconfig; print(os.path.join(sysconfig.get_paths()["purelib"], "apex/op_builder/builder.py"))')"

# torch 2.16's ROCm hipify warning calls source.endswith(), which crashes on the
# pathlib.Path sources Primus-Turbo passes; the image coerces them to str. A no-op
# on torch 2.15, kept because the image applies it.
sed -i 's/if source\.endswith((/if str(source).endswith((/' \
    "$(python -c 'import os, sysconfig; print(os.path.join(sysconfig.get_paths()["purelib"], "torch/utils/cpp_extension.py"))')"
```

> Install only the `*-gfx942` **or** `*-gfx950` device packages matching your hardware for a smaller install.
>
> torchvision must match torch's minor (`0.29` ↔ torch `2.15`), or `torchvision::nms` fails to register at runtime. If a pin stops resolving, replace the set as a whole—`torch`, `amd-torch-device-*`, `rocm-sdk-*`, `torchaudio`, `torchvision`, and `amd-torchvision-device-*` must all target the same ROCm build. `apex` is the one package the image leaves unpinned; in v26.11 it resolved to the same ROCm build.

### 4.4 Initialize the ROCm SDK and export ROCm paths

`rocm-sdk init` materializes the ROCm toolchain inside the venv. The variables below point the rest of the build at that in-venv ROCm and **must be set every time you use the environment** — see [Section 6](#6-make-the-environment-reproducible).

```bash
rocm-sdk init

export ROCM_PATH=$(python -c 'import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))')
export ROCM_HOME=$ROCM_PATH          # Primus uses ROCM_HOME; set both
# hipcub in this ROCm requires libhipcxx, which rocm-sdk-devel ships off the default
# include path; without it Primus-Turbo fails with "libhipcxx could not be found".
export CPLUS_INCLUDE_PATH=$ROCM_PATH/include/hipccl
export HIP_PLATFORM=amd
export HIP_PATH=$ROCM_PATH
export HIP_CLANG_PATH=$ROCM_PATH/llvm/bin
export HIP_INCLUDE_PATH=$ROCM_PATH/include
export HIP_LIB_PATH=$ROCM_PATH/lib
export HIP_DEVICE_LIB_PATH=$ROCM_PATH/lib/llvm/amdgcn/bitcode
export PATH="$ROCM_PATH/bin:$HIP_CLANG_PATH:$PATH"
export LD_LIBRARY_PATH="$HIP_LIB_PATH:$ROCM_PATH/lib:$ROCM_PATH/lib64:$ROCM_PATH/llvm/lib:$ROCM_PATH/lib/host-math/lib:$ROCM_PATH/lib/rocm_sysdeps/lib"
export LIBRARY_PATH="$HIP_LIB_PATH:$ROCM_PATH/lib:$ROCM_PATH/lib64"
export CPATH=$HIP_INCLUDE_PATH
export PKG_CONFIG_PATH="$ROCM_PATH/lib/pkgconfig"
```

> The Dockerfile hardcodes `ROCM_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel`. The `python -c ...` form derives it from the venv instead, so it works wherever you put the environment.

Quick check before continuing:

```bash
hipcc --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 4.5 Source-built components and their pins

Build these against your in-venv ROCm and selected `PYTORCH_ROCM_ARCH`, in a scratch directory:

```bash
export GPU_ARCHS="${PYTORCH_ROCM_ARCH}"   # cross-compile during builds; see Section 6 for runtime
mkdir -p ~/primus-build && cd ~/primus-build
```

For every pin below that is a commit, run `git fetch origin <commit>` before `git checkout <commit>`, as the image does: a clone only has the commits still on a branch, so this keeps a pin buildable after an upstream force-push.

| Component | Repository | Pin | Install command | Notes |
|---|---|---|---|---|
| Flash Attention | `ROCm/flash-attention` | `5301a359f59ef8fa10f211618d9f7a69716a8898` (tag `v2.8.4.1-cktile`) | `FLASH_ATTENTION_FORCE_BUILD=TRUE pip install --no-build-isolation .` | clone `--recursive`. Built from the fork since v26.8: PyPI `flash-attn` compiles the full CK-tile instance set, which OOM-kills a translation unit |
| grouped_gemm | `caaatch22/grouped_gemm` | branch `rocm` | `pip install --no-build-isolation .` | MoE models; first `sed -i 's/-std=c++17/-std=c++20/g' setup.py` |
| causal-conv1d | `Dao-AILab/causal-conv1d` | `e940ead2fd962c56854455017541384909ca669f` | `pip install --no-build-isolation .` | needs `CAUSAL_CONV1D_FORCE_BUILD=TRUE`, `HIP_ARCHITECTURES=gfx942,gfx950`; same C++20 `sed` on `setup.py` |
| mamba | `AndreasKaratzas/mamba` | branch `enable-primus-hybrid-models` | `pip install --no-build-isolation .` | see note below |
| aiter | `ROCm/aiter` | `42154d8ee0a79aebe95ca621e9dbeac515eb36d5` | `PREBUILD_KERNELS=3 pip install --no-cache-dir --use-pep517 .` | clone `--recursive`; `pip uninstall aiter amd-aiter` first |
| Primus-Turbo | `AMD-AGI/Primus-Turbo` | `cbb354061c93073e26daba37179549cddaadf42a` | `pip install -r requirements.txt` then `PRIMUS_TURBO_FRAMEWORK=PYTORCH pip install --no-build-isolation --no-deps . -v` | needs `HCC_AMDGPU_TARGET="gfx942,gfx950"`; see the following note |
| torchtune | `pytorch/torchtune` | `b4c98ac2a37f0397d64c22579aed415ce7264db6` | `pip install . "huggingface-hub<2"` | patch first: `sed -i 's/use_grouped_mm = True/use_grouped_mm = False/g' torchtune/modules/moe/utils.py`. The hub cap keeps pip from backtracking `tokenizers` to an sdist that needs Rust |
| torchao | `pytorch/ao` | `e9c7bead90b840b280f97374308255957108ce47` | `pip install --no-build-isolation .` | two patches: `pad_inner_dim` → `True` in `torchao/float8/config.py`, and `if defined(HIPBLASLT_VEC_EXT)` → `if false` in `torchao/csrc/rocm/swizzle/swizzle.cpp` |

**mamba.** Install with `pip`, **not** `python setup.py install`: the legacy `easy_install` path ignores pip-installed packages and re-fetches the newest release of every unpinned dependency as `.egg`s, which clobbers the pins. Pin `apache-tvm-ffi==0.1.11` and `nvidia-cuda-nvdisasm==13.3.73` beforehand. Before building, apply the image's source edits: the `uninitialized_copy.cuh` CUDA-namespace fixes, `-std=c++20` in `setup.py`, and removal of the complex-valued `selective_scan` backward kernels—the ROCm/TheRock LLVM crashes (`Cannot select: f32 = Constant<-1>`) when LTO-linking them, and real-valued Mamba/Mamba-2 do not use them. The exact `sed` lines are in `stage_mamba` in `tools/installation/setup.sh`. Afterward, uninstall the CUDA-only `nvidia-cutlass-dsl*` / `quack-kernels` that come along, which break `import mamba_ssm`. `mamba_ssm` also pulls in `tilelang`, which the image uninstalls again once everything is built.

**Primus-Turbo.** Up to v26.7 its `setup.py` hard-pinned upstream `triton==3.7.0`, which conflicts with the ROCm `triton` that `torch` requires; installing it replaces the ROCm build and then segfaults on import, because the ROCm HIP runtime already loads its own LLVM. Since v26.8 it asks for `triton>=3.7.0`, but installing with `--no-deps` and supplying `scipy` and `flydsl==0.5.5` (the version the image resolves) yourself remains the tested path. Before installing, apply the image's guarded edit for Triton 3.9, which rejects autotune keys that are not kernel arguments: delete the `"BLOCK_DMODEL",` line from `primus_turbo/triton/attention/attention_kernel.py`. After installing, the same applies to fla's stale `'BT'` key in `fla/ops/cp/chunk_delta_h.py` (see `patch_fla_autotune_key` in `tools/installation/setup.sh`). Primus-Turbo also probes for rocSHMEM and mistakes the pip ROCm SDK for one; set `ROCSHMEM_HOME` to a non-existent path to make the probe fail cleanly and disable internode DeepEP.

### 4.6 TransformerEngine

v26.11 builds TE from source at commit `ce0c960184144a715a19bf1959823bf1570703d4` of `ROCm/TransformerEngine` (it reports itself as `2.21.0.dev0+ce0c96018`). TE's QoLA tool first checks out the AITER commit pinned in TE's manifest into a separate tree; CK fused attention is then JIT-compiled from it at runtime. Keep that tree—the image keeps it at `/workspace/deps/te-aiter`—and point `NVTE_AITER_SOURCE_DIR` at it.

```bash
pip install psutil
TE_AITER=~/primus-build/deps/te-aiter
git clone --recursive https://github.com/ROCm/TransformerEngine.git
cd TransformerEngine
git fetch origin ce0c960184144a715a19bf1959823bf1570703d4
git checkout ce0c960184144a715a19bf1959823bf1570703d4
git submodule update --init --recursive
# ROCm LLVM 24 lld (>= a20261004) rejects the quoted typeinfo patterns in QoLA's
# export script when they match nothing; dropping them keeps the exports identical.
sed -i '/"typeinfo for qola::\*";/d; /"typeinfo name for qola::\*";/d' \
    3rdparty/QoLA/qola/cpp_itfs/qola_exports.lds
# Newer torch builds no longer ship the legacy c10d/ProcessGroupNCCL.hpp; guard its
# include and its one use in comm.cpp (skipped where the file does not exist).
[ ! -f transformer_engine/pytorch/csrc/extensions/comm.cpp ] || sed -i \
    -e 's|^#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>$|#if __has_include(<torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>)\n#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>\n#define NVTE_HAS_LEGACY_NCCL_PG 1\n#endif|' \
    -e '/dynamic_cast<c10d::ProcessGroupNCCL\*>(backend.get())/{i #ifdef NVTE_HAS_LEGACY_NCCL_PG' -e 'n;n;a #endif' -e '}' \
    transformer_engine/pytorch/csrc/extensions/comm.cpp
PYTHONPATH="$PWD/3rdparty/QoLA:$PYTHONPATH" python -m qola.cli checkout \
    --manifest transformer_engine/common/ck_fused_attn/qola_manifest.toml \
    --aiter-root "$TE_AITER"

# The image's other three source patches:
sed -i 's/hipFuncSetAttribute(/(void)hipFuncSetAttribute(/g' \
    transformer_engine/common/gemm/kittens/cdna3/blockwise_fp8_gemm.cpp
printf '#include "../kittens_common.h"\nBlockwiseGemmBackend *BlockwiseGemmBackend::get_cdna4() { return nullptr; }\n' \
    > transformer_engine/common/gemm/kittens/cdna4/blockwise_fp8_gemm.cpp
sed -i '\|#include "common/util/cuda_nvml.h"|d' \
    transformer_engine/common/comm_gemm_overlap/userbuffers/userbuffers-host.cpp

CXXFLAGS="-Wno-error=unused-value" HIPFLAGS="-Wno-error -Wno-unused-value" \
NVTE_FRAMEWORK=pytorch NVTE_USE_ROCM=1 NVTE_USE_HIPBLASLT=1 \
NVTE_ROCM_ARCH="${PYTORCH_ROCM_ARCH}" \
NVTE_FUSED_ATTN_AOTRITON=0 NVTE_FUSED_ATTN_CK=1 NVTE_CK_JIT=1 NVTE_CK_FUSED_ATTN_PATH="" \
NVTE_AITER_SOURCE_DIR="$TE_AITER" NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD=1 \
NVTE_BUILD_MAX_JOBS=${MAX_JOBS} CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS} CU_NUM=304 \
    pip install --no-build-isolation .
cd ..
```

> **The `NVTE_*` variables above are build-time switches** read by TE's CMake; you do not need them at run time. The one exception kept in the runtime environment is `NVTE_AITER_SOURCE_DIR` ([Section 6](#6-make-the-environment-reproducible)).
>
> **On gfx950 (MI350X/MI355X)**, the image also installs a numerically validated backward-attention kernel into the aiter tree before building: it assembles `kernels/bwd_d64_v3_causal_opt_16x32.s` from `mawad-amd/bwd-attn-asm` at `9b9fb6444f3fee388617f62432c3faea74079377`, renames the kernel symbol, and installs the result as `$TE_AITER/hsa/gfx950/fmha_v3_bwd/bwd_hd64_bf16_causal_a16_rtne.co`. See `build_bwd_attn_payload` in `tools/installation/setup.sh` for the exact commands. It is unused on gfx942.

TE's `ck_jit_compile.sh` already tolerates a lost `mv -n` race between concurrent CK JIT compiles (`mv -n ... || [ -f "$OUTPUT" ]`), so the `sed` that v26.6 applied is no longer needed.

### 4.7 Training-framework Python dependencies

```bash
pip install \
    datasets==5.0.1 av==16.0.1 transformers==5.10.0 optree==0.18.0 sympy==1.14.0 \
    accelerate==1.9.0 trl==0.21.0 tensorboard==2.20.0 peft scipy einops \
    flask-restful nltk pytest pytest-cov pytest_mock pytest-csv \
    pytest-random-order sentencepiece wrapt \
    zarr==2.18.7 numcodecs==0.12.1 xarray wandb==0.28.2 tensorstore==0.1.45 \
    pybind11 tiktoken pynvml "huggingface_hub[cli]"

python3 -m nltk.downloader punkt_tab

# Video decoding for the diffusion backend (Wan, Mochi, HunyuanVideo)
pip install decord==0.6.0

# AWS SDK (used by some data pipelines)
pip install boto3==1.35.42 botocore==1.35.99
pip install cryptography==50.0.0 diffusers==0.38.0 jaraco.context==6.1.0 pyarrow==23.0.1 hydra-core==1.3.8
pip install --no-deps mlflow==3.18.0 mlflow-skinny==3.18.0 mlflow-tracing==3.18.0 \
    python-multipart==0.0.34
```

The image installs these CVE pins after Primus (Section 4.8) and Primus-Turbo; run them last if you follow its order exactly.

### 4.8 Install Primus and its submodules

```bash
cd ~/primus-build
# Required to resolve a post-v26.2 attention backend issue
export NVTE_FLASH_ATTN=0
export NVTE_FUSED_ATTN=1
export PRIMUS_FLA_MLA_ATTN=1

git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
cd Primus
# The commit Dockerfile.primus-v26.11 pins (the release/v26.11 tip of 2026-12-10).
# release/v26.11 has one newer commit, an MLPerf launcher fix that passes HF_TOKEN
# to the containers by name; `git checkout release/v26.11` instead to take it.
git fetch origin a613be30db1bb30dca04eada3697862651f0249a
git checkout a613be30db1bb30dca04eada3697862651f0249a
git submodule update --init --recursive
# The image appends nvidia-modelopt==0.48.0 to requirements.txt; pass it alongside instead.
pip install -r requirements.txt nvidia-modelopt==0.48.0
# The image overrides multi-storage-client's filelock<4 cap to keep the CVE-fixed
# 4.2.1; pip has no --override, so re-pin it without dependencies.
pip install --no-deps filelock==4.2.1

# Megatron's dataset indexing needs a compiled pybind11 extension, or training
# fails with "MockGPTDataset failed to build as a mock data generator".
# Pass LIBEXT explicitly: the Makefile reads it from `python3-config`, which a
# venv does not provide, so it otherwise emits a filename 3.12 will never import.
EXT=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
make -C third_party/Megatron-LM/megatron/core/datasets LIBEXT="$EXT"
```

If you already have a local Primus checkout, run the same `pip install -r requirements.txt nvidia-modelopt==0.48.0` and `pip install --no-deps filelock==4.2.1` from its root and skip the clone — but still build `helpers_cpp` in *that* checkout, since it is the one you will launch training from.

### 4.9 Optional: torchrec + FBGEMM (DLRM / recommendation workloads)

```bash
pip install --no-deps torchrec==1.9.2   # pinned as the image pins it
pip install tensordict iopath torchmetrics==1.0.3 \
    git+https://github.com/mlperf/logging.git \
    --extra-index-url https://rc.repo.amd.com/rocm/core/whl-next \
    --extra-index-url https://rc.repo.amd.com/rocm/pytorch/whl-next

# FBGEMM (GPU) — needs apt libtbb-dev
export BUILD_ROCM_VERSION='7.15'

git clone https://github.com/pytorch/FBGEMM.git
cd FBGEMM
git fetch origin 80bd3c077dc41b55cd16ed4dcad15cf7c1c1d76a
git checkout 80bd3c077dc41b55cd16ed4dcad15cf7c1c1d76a
cd fbgemm_gpu
git clean -dfx && git submodule sync && git submodule update --init --recursive
# The image also applies fbgemm_native_hip.patch from its own build context (not in
# this repository), which builds FBGEMM's libraries with CMake's native HIP language:
# from ROCm 10.3.0a20261031 on, FindHIP's hip_add_library() passes HIP options to
# every source. Its three inline source patches (unused-value warnings, and CUB's CTA_SYNC):
sed -i 's/-Wno-error=attributes)/-Wno-error=attributes\n    -Wno-error=unused-value)/' ../cmake/modules/CppLibrary.cmake
sed -i 's/-Wno-unused-result)/-Wno-unused-result\n    -Wno-unused-value)/' ../cmake/modules/RocmSetup.cmake
sed -i 's/cub::CTA_SYNC()/__syncthreads()/g' src/sparse_ops/sparse_async_batched_cumsum.cu
pip install -r requirements.txt
# scikit-build 1.0 no longer accepts the -D options below; the image pins the last
# version this build worked with.
pip install setuptools==80.10.2 scikit-build==0.19.1
python setup.py install \
    --build-variant=rocm \
    --build-target=default \
    -DAMDGPU_TARGETS=$PYTORCH_ROCM_ARCH \
    -DHIP_ROOT_DIR=$ROCM_PATH \
    -DCMAKE_C_FLAGS="-DTORCH_USE_HIP_DSA -Wno-unused-value" \
    -DCMAKE_CXX_FLAGS="-DTORCH_USE_HIP_DSA -Wno-unused-value"
cd ../..
```

> The DLRM (`DLRMBenchmark`) repo in the Dockerfile is a benchmark workload, not a core training dependency. Clone it only if you need that benchmark.

---

## 5. Multi-node communication stack (UCX and OpenMPI)

These are only needed for **multi-node distributed** training. They build from source into user-writable prefixes (no root needed, except the AINIC `.deb` already handled in [Section 3.3](#33-amd-ainic-library-optional-for-amd-pensando-nics)).

### 5.1 UCX

```bash
cd ~/primus-build
UCX_VERSION="1.18.0"
wget https://github.com/openucx/ucx/releases/download/v${UCX_VERSION}/ucx-${UCX_VERSION}.tar.gz
mkdir -p ucx-${UCX_VERSION}
tar -zxf ucx-${UCX_VERSION}.tar.gz -C ucx-${UCX_VERSION} --strip-components=1
cd ucx-${UCX_VERSION}
mkdir build && cd build
../configure --prefix=$HOME/primus-build/ucx-${UCX_VERSION}/install --with-rocm=${ROCM_PATH}
make -j 16 && make install
cd ../..

export UCX_INSTALL_DIR=$HOME/primus-build/ucx-${UCX_VERSION}/install
```

### 5.2 OpenMPI

```bash
MPI_VERSION="4.1.6"
wget https://download.open-mpi.org/release/open-mpi/v$(echo "${MPI_VERSION}" | cut -d. -f1-2)/openmpi-${MPI_VERSION}.tar.gz
mkdir -p ompi-${MPI_VERSION}
tar -zxf openmpi-${MPI_VERSION}.tar.gz -C ompi-${MPI_VERSION} --strip-components=1
cd ompi-${MPI_VERSION}
mkdir build && cd build
# Install to a user-writable prefix instead of /opt to avoid sudo
../configure --prefix=$HOME/primus-build/openmpi --with-ucx=${UCX_INSTALL_DIR} \
    --disable-oshmem --disable-mpi-fortran
make -j 16 && make install
cd ../..

export PATH="$HOME/primus-build/openmpi/bin:${PATH}"
export LD_LIBRARY_PATH="$HOME/primus-build/openmpi/lib:${LD_LIBRARY_PATH}"
```

> The Dockerfile installs OpenMPI to `/opt/openmpi` (needs root). The `$HOME/primus-build/openmpi` prefix above keeps it unprivileged. Use `/opt/openmpi` only if you have root and want to match the image exactly.

---

## 6. Make the environment reproducible

The ROCm paths and `NVTE_*` flags must be present in **every** shell that runs training.

If you used the scripts, this is already handled — `source tools/installation/env.sh` sets everything (and refuses to run if `PRIMUS_BASE` is unset). For a manual install, append the equivalent to the venv's activation script:

```bash
cat >> ~/primus-env/bin/activate <<'EOF'

# ---- Primus host environment ----
export PYTORCH_ROCM_ARCH="gfx942;gfx950"
export ROCM_AMDGPU_TARGETS="gfx942,gfx950"
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0
export HSA_NO_SCRATCH_RECLAIM=1
# Device (AQL) queue path, enabled by the image since v26.8
export GPU_USE_DEVICE_QUEUE=1
export DEBUG_CLR_AQL_DEV_QUEUE=1
# Set by the image since v26.9 to resolve memory issues
export TORCH_DIST_USE_NCCL2=0

export ROCM_PATH=$(python -c 'import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))')
export ROCM_HOME=$ROCM_PATH
export CPLUS_INCLUDE_PATH=$ROCM_PATH/include/hipccl   # libhipcxx for hipcub (Section 4.4)
export HIP_PLATFORM=amd
export HIP_PATH=$ROCM_PATH
export HIP_CLANG_PATH=$ROCM_PATH/llvm/bin
export HIP_INCLUDE_PATH=$ROCM_PATH/include
export HIP_LIB_PATH=$ROCM_PATH/lib
export HIP_DEVICE_LIB_PATH=$ROCM_PATH/lib/llvm/amdgcn/bitcode
export PATH="$ROCM_PATH/bin:$HIP_CLANG_PATH:$HOME/primus-build/openmpi/bin:$PATH"
export LD_LIBRARY_PATH="$HIP_LIB_PATH:$ROCM_PATH/lib:$ROCM_PATH/lib64:$ROCM_PATH/llvm/lib:$ROCM_PATH/lib/host-math/lib:$ROCM_PATH/lib/rocm_sysdeps/lib:$HOME/primus-build/openmpi/lib"
export LIBRARY_PATH="$HIP_LIB_PATH:$ROCM_PATH/lib:$ROCM_PATH/lib64"
export CPATH=$HIP_INCLUDE_PATH
export PKG_CONFIG_PATH="$ROCM_PATH/lib/pkgconfig"

# TransformerEngine: the aiter tree TE was built against (Section 4.6)
export NVTE_AITER_SOURCE_DIR=$HOME/primus-build/deps/te-aiter

# TransformerEngine: attention backend selection used by Primus
export NVTE_FLASH_ATTN=0
export NVTE_FUSED_ATTN=1
export PRIMUS_FLA_MLA_ATTN=1

# TransformerEngine: CK performance knobs
export NVTE_USE_CAST_TRANSPOSE_TRITON=1
export NVTE_CK_USES_FWD_V3=1
export NVTE_CK_USES_BWD_V3=1
export CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=2
export NVTE_CK_HOW_V3_BF16_CVT=2
# gfx942 (MI300X/MI325X) needs fp32 atomics for the CK v3 backward kernel: with
# the Dockerfile's 0 it produces Inf gradients at the first step. Use 0 on gfx950.
export NVTE_CK_IS_V3_ATOMIC_FP32=1

# Runtime: let aiter detect the local GPU architecture.
# NOTE: this is the runtime value. If you rebuild any source kernel later,
#       re-export GPU_ARCHS="$PYTORCH_ROCM_ARCH" first, then set it back to native.
export GPU_ARCHS=native

# Multi-node comms (only if built)
export UCX_HOME=$HOME/primus-build/ucx-1.18.0/install
export MPI_HOME=$HOME/primus-build/openmpi
# ---- end Primus host environment ----
EOF
```

---

## 7. Verify the installation

```bash
# Scripts: export the same PRIMUS_BASE and source env.sh
# Manual:  source ~/primus-env/bin/activate

# GPUs visible to ROCm?
rocm-smi || ls -l /dev/kfd /dev/dri

# PyTorch sees the GPUs?
python -c "import torch; print('torch', torch.__version__); \
print('gpu available:', torch.cuda.is_available()); \
print('device count:', torch.cuda.device_count()); \
print('device 0:', torch.cuda.get_device_name(0))"

# Key kernel libs import cleanly?
python -c "import transformer_engine, flash_attn, aiter, primus_turbo, mamba_ssm; print('kernels OK')"

# Run a Primus benchmark / training directly (no container)
cd "$WORKSPACE_DIR/Primus"   # or your Primus checkout
./primus-cli direct -- benchmark gemm -M 4096 -N 4096 -K 4096
./primus-cli direct -- train pretrain \
  --config examples/megatron/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml \
  --train_iters 10
```

A healthy run reports a decreasing `lm loss`, `number of nan iterations: 0`, and a steady `throughput per GPU (TFLOP/s/GPU)` after the first couple of iterations. The first iterations are slower because Transformer Engine JIT-compiles its CK attention kernels on first use (`[CK-JIT] JIT-compiling blob: ...` in the log); they are cached for later runs.

> **Validated for v26.10:** the scripts' default flow ran end-to-end on **MI325X (`gfx942`) / Python 3.12**, followed by four MI325X recipes for 10 iterations each on 8 GPUs (Megatron-LM Llama 3.1 8B BF16 and FP8, Mixtral 8x7B BF16, and TorchTitan Llama 3.1 8B BF16), all with a finite loss and throughput in line with `rocm/primus:v26.10` on the same cluster. The MI325X recipes are tuned to use nearly all of the GPU's memory; if anything else holds GPU memory on the node, lower `--micro_batch_size` to fit.

Use `primus-cli direct` (not `container`) since you are running on bare metal with everything installed in your environment.

---

## 8. Other important considerations

- **GPU device access without root**: the user running training must be able to read/write `/dev/kfd` and `/dev/dri/*`. This usually means membership in the `video` and `render` groups (`sudo usermod -aG video,render $USER`, then re-login). This is a one-time admin action.
- **Hugging Face access**: if your config downloads weights or tokenizers from the Hub, export your token: `export HF_TOKEN=hf_xxx` (and/or `huggingface-cli login`). The token is needed for gated models like Llama.
- **RDMA / multi-node limits**: high-performance networking typically requires locked-memory limits raised (`ulimit -l unlimited`) and possibly hugepages. These are configured in `/etc/security/limits.conf` and need admin help. Verify NICs with `ibv_devinfo` and `ibstat`.
- **Disk and time**: source builds of TransformerEngine, Flash Attention, aiter, Primus-Turbo and FBGEMM are large and slow. Reserve plenty of disk and expect a multi-hour first build. Lower `MAX_JOBS` if the build runs out of memory.
- **`ccache`**: installed in [Section 3.1](#31-build-toolchain-and-core-libraries); it dramatically speeds up rebuilds, with no extra configuration needed for a basic speedup.
- **Architecture pinning**: building for only your actual GPU arch (e.g. `gfx942` for MI300X/MI325X, `gfx950` for MI350X/MI355X) significantly reduces build time and binary size versus building both. The scripts already do this automatically; it only needs stating explicitly for a manual build.
- **Version drift is the main hazard.** The ROCm wheels and source commits are a tested combination; several of the Dockerfile's *unpinned* transitive dependencies have since released versions that break the build or silently disable kernels. The scripts pin those explicitly — see [Section 1.6](#16-where-the-scripts-deliberately-differ-from-the-dockerfile). Treat the reference `Dockerfile` as the source of truth for versions, and the scripts as the source of truth for the workarounds.

---

## 9. Quick reference: minimal vs. full install

If you only need **single-node Megatron/TorchTitan LLM pretraining**, you can skip several optional components:

| Component                                               | Needed for                           |
| ------------------------------------------------------- | ------------------------------------ |
| Flash Attention, TransformerEngine, aiter, Primus-Turbo | Core LLM training (install these)    |
| grouped_gemm                                            | MoE models                           |
| causal-conv1d, mamba                                    | Hybrid / Mamba-family models         |
| torchtune, torchao                                      | Post-training (SFT/LoRA), fp8        |
| torchrec, FBGEMM, DLRM                                  | Recommendation (DLRM) workloads only |
| decord                                                  | Diffusion video models (Wan, Mochi, HunyuanVideo) |
| UCX, OpenMPI, AINIC                                     | Multi-node distributed training      |

Install the core rows first, validate with [Section 7](#7-verify-the-installation), then add the optional components as your workload requires.
