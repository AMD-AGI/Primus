ARG BASE_IMAGE=docker.io/rocm/primus:v26.8
FROM ${BASE_IMAGE}

ARG PRIMUS_TURBO_COMMIT
ARG PRIMUS_TURBO_AITER_COMMIT
ARG PRIMUS_TURBO_FRAMEWORK
ARG UCCL_COMMIT
ARG TRITON_COMMIT
# Non-interactive APT
ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------------------------
# Install build dependencies
# ---------------------------------------------------------------------------
RUN apt-get update && \
    apt-get install -y rdma-core libibverbs-dev libnuma-dev numactl libgoogle-glog-dev && \
    apt-get install -y --reinstall binutils

RUN rm -rf /var/lib/apt/lists/*
# ---------------------------------------------------------------------------
# Enviroment variables
# ---------------------------------------------------------------------------
ENV PRIMUS_TURBO_FRAMEWORK=${PRIMUS_TURBO_FRAMEWORK}

ENV GPU_ARCHS="gfx942;gfx950"
ENV PYTORCH_ROCM_ARCH="gfx942;gfx950"
ENV HCC_AMDGPU_TARGET="gfx942,gfx950"

# v26.8, like v26.5, exposes rocSHMEM through the pip-installed ROCm SDK under
# $ROCM_PATH instead of exporting a standalone $ROCSHMEM_HOME. Primus-Turbo
# auto-detects that library and builds its optional odc_rocshmem_* extensions.
# The v26.4 team-symbol shim is no longer needed: the static library links and
# imports cleanly.

# ---------------------------------------------------------------------------
# Install Primus-Turbo
# ---------------------------------------------------------------------------

# pip uninstall leaves the modules aiter JIT-built into its package directory, and
# aiter loads an existing module without checking which version built it, so the
# base image's leftovers are removed before the pinned version goes in.
# AITER_USE_SYSTEM_TRITON=1: with torch >= 2.9.1, aiter's setup.py otherwise
# replaces the installed Triton with its own build; Triton is pinned below.
RUN pip3 uninstall aiter amd-aiter -y || true && \
    SITE_PACKAGES=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") && \
    rm -rf "${SITE_PACKAGES}/aiter" "${SITE_PACKAGES}/aiter_meta" && \
    cd /opt && \
    git clone --filter=blob:none https://github.com/ROCm/aiter.git && \
    cd aiter && \
    git checkout -f ${PRIMUS_TURBO_AITER_COMMIT} && \
    git submodule sync && \
    git submodule update --init --recursive --depth 1 --filter=blob:none && \
    AITER_USE_SYSTEM_TRITON=1 PREBUILD_KERNELS=3 pip install --no-cache-dir --use-pep517 .

RUN cd /opt && \
    git clone --filter=blob:none https://github.com/AMD-AGI/Primus-Turbo.git && \
    cd Primus-Turbo && \
    git checkout ${PRIMUS_TURBO_COMMIT} && \
    git submodule update --init --recursive --depth 1 --filter=blob:none && \
    pip3 install -r requirements.txt && \
    pip3 install --no-build-isolation . -v

RUN rm -rf /opt/Primus-Turbo

# ---------------------------------------------------------------------------
# Remove the CUDA-only CUTLASS DSL stack
# ---------------------------------------------------------------------------
# The base image's mamba-ssm pins quack-kernels, which pulls nvidia-cutlass-dsl.
# Its MLIR Python bindings and the FlyDSL ones installed with Primus-Turbo above
# share one process-wide nanobind type registry, so whichever loads second aborts
# (AMD-AGI/Primus#955). No ROCm path can run these CUDA-only kernels. Done in
# this layer because the base image is already published carrying them; names
# that are not installed are skipped instead of failing the build.
RUN pip3 uninstall -y quack-kernels nvidia-cutlass-dsl \
    nvidia-cutlass-dsl-libs-base nvidia-cutlass-dsl-libs-core \
    nvidia-cutlass-dsl-libs-cu12 nvidia-cutlass-dsl-libs-cu13

# ---------------------------------------------------------------------------
# Install Triton
# ---------------------------------------------------------------------------
RUN cd /opt && \
    git clone --filter=blob:none https://github.com/triton-lang/triton.git && \
    cd triton && \
    git checkout ${TRITON_COMMIT} && \
    pip3 install -r python/requirements.txt && \
    MAX_JOBS=96 pip3 install --no-build-isolation --force-reinstall --no-deps .

RUN rm -rf /opt/triton

# torch's dist-info still pins the base image's stock triton build; without this,
# any later "pip install" (e.g. CI unit tests) sees torch's triton requirement as
# unsatisfiable and silently upgrades torch from PyPI, dragging in a CUDA stack.
RUN TORCH_META=$(python3 -c "import importlib.metadata as m; print(m.distribution('torch')._path / 'METADATA')") && \
    TRITON_VER=$(python3 -c "import importlib.metadata as m; print(m.version('triton'))") && \
    sed -i -E "s/^Requires-Dist: triton==.*/Requires-Dist: triton==${TRITON_VER}/" "${TORCH_META}"

# ---------------------------------------------------------------------------
# Install UCCL-EP (skip for JAX framework)
# ---------------------------------------------------------------------------
RUN if [ "$PRIMUS_TURBO_FRAMEWORK" != "JAX" ]; then \
    cd /opt && \
    git clone --filter=blob:none https://github.com/uccl-project/uccl.git && \
    cd uccl && \
    git checkout ${UCCL_COMMIT} && \
    cd ep && TORCH_CUDA_ARCH_LIST="gfx942,gfx950" python3 setup.py build && cd .. && \
    cp ep/build/**/*.so uccl && \
    pip3 install --no-build-isolation . -v && \
    cd ep/deep_ep_wrapper && pip3 install --no-build-isolation . -v && \
    rm -rf /opt/uccl; \
    fi

# Install origami (rocm-libraries@223648a). The v26.8 base image ships no
# origami at all. primus_turbo's MoE grouped-gemm kernel selection tolerates
# its absence (falls back to a heuristic, no measurable perf loss on gfx942),
# but Primus's performance-projection tool (primus projection performance)
# hard-depends on origami as its only supported GEMM simulation backend and
# has no fallback (see primus/core/projection/simulation_backends/factory.py)
# — dropping this install broke TestProjectionSimulate::* outright. Skipped
# for JAX, where the projection tool isn't used. -Bsymbolic keeps the extension
# off ROCm 10.1's ABI-incompatible liborigami.so.1 (SIGFPE in rank_configs).
RUN if [ "$PRIMUS_TURBO_FRAMEWORK" != "JAX" ]; then \
    rm -rf /tmp/rocm-libraries && \
    git clone --filter=blob:none --no-checkout https://github.com/ROCm/rocm-libraries.git /tmp/rocm-libraries && \
    cd /tmp/rocm-libraries && \
    git sparse-checkout init --cone && \
    git sparse-checkout set shared/origami && \
    git checkout 223648a26928ebed7f3dd0ccdc044c09f1dccf9b && \
    (pip uninstall -y origami || true) && \
    LDFLAGS="-Wl,-Bsymbolic" pip install --no-cache-dir ./shared/origami/python && \
    rm -rf /tmp/rocm-libraries; \
    fi

# ---------------------------------------------------------------------------
# Hugging Face packages for the diffusers backend
# ---------------------------------------------------------------------------
# Temporary: delete this block once BASE_IMAGE ships these versions. The v26.8 base
# carries diffusers 0.38, torchao 0.15 (dev build) and peft 0.21.2, which are too old
# for primus/backends/diffusion/diffusers. The pins below satisfy that directory's
# requirements.txt (diffusers==0.43.0, torchao>=0.16.0, peft>=0.22.0); that file lands
# with the diffusers backend and is not in the docker build context, so keep the two
# in step. Installed here: diffusers==0.43.0, torchao v0.18.0 (TORCHAO_COMMIT),
# peft==0.22.0. The base already ships transformers 5.10. --no-deps keeps torch,
# triton, aiter and Primus-Turbo as installed above; huggingface_hub, accelerate and
# safetensors come from the base image.
# torchao is built from source, as in the release image: the PyPI wheel carries CUDA
# extensions that do not load on ROCm. The two sed edits are the release image's
# (fp8 pad_inner_dim default; hipBLASLt vector-extension path off); each is followed
# by a grep that fails the build if the expected text is not there, so a different
# TORCHAO_COMMIT cannot silently ship without the pad_inner_dim edit. The swizzle edit
# and its greps run only when swizzle.cpp exists at that commit: if a later commit moves
# the file, both are skipped and the build does not fail, so re-check that edit when
# TORCHAO_COMMIT changes. Skipped for JAX, which has no torch.
# TORCHAO_COMMIT is the commit of the v0.18.0 tag of pytorch/ao.
ARG TORCHAO_COMMIT=5f2baf9d575cf732362594c998c399902942531f
RUN if [ "$PRIMUS_TURBO_FRAMEWORK" != "JAX" ]; then \
    cd /opt && \
    git clone --filter=blob:none https://github.com/pytorch/ao.git && \
    cd ao && \
    git checkout -f ${TORCHAO_COMMIT} && \
    sed -i 's/pad_inner_dim: bool = False/pad_inner_dim: bool = True/g' torchao/float8/config.py && \
    grep -q 'pad_inner_dim: bool = True' torchao/float8/config.py && \
    if [ -f torchao/csrc/rocm/swizzle/swizzle.cpp ]; then \
        grep -q 'if defined(HIPBLASLT_VEC_EXT)' torchao/csrc/rocm/swizzle/swizzle.cpp && \
        sed -i 's/if defined(HIPBLASLT_VEC_EXT)/if false/g' torchao/csrc/rocm/swizzle/swizzle.cpp && \
        ! grep -q 'if defined(HIPBLASLT_VEC_EXT)' torchao/csrc/rocm/swizzle/swizzle.cpp; \
    fi && \
    pip3 install --no-cache-dir --no-build-isolation --no-deps . && \
    cd /opt && rm -rf /opt/ao && \
    pip3 install --no-cache-dir --no-deps "diffusers==0.43.0" "peft==0.22.0" && \
    python3 -c "import torch, torchao, diffusers, transformers, peft; import diffusers.models.modeling_utils; from torchao.quantization import FqnToConfig; print(torch.__version__, torchao.__version__, diffusers.__version__, transformers.__version__, peft.__version__)"; \
    fi

# GPU_ARCHS above lists both targets for the builds. At run time aiter reads it to
# tell which GPU it is on, and from a list it takes the last entry, so an MI300X
# would be treated as gfx950 (gfx950 attention backward settings, bf16 atomics).
# "native" makes aiter detect the GPU, as in the release images.
ENV GPU_ARCHS=native

# Set the default working directory
WORKDIR /opt

# check the installed Primus-Turbo package
RUN python3 -m pip show primus-turbo || true
