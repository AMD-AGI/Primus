# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Shared pytest fixtures for Megatron backend tests.

Provides reusable fixtures for parallel state initialization used across
optimizer, diffusion, and other Megatron test suites.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from primus.core.utils import logger


@pytest.fixture(autouse=True, scope="session")
def setup_logger():
    """Initialize the Primus logger for megatron tests that use log_rank_0.

    The Primus ``_logger`` global is ``None`` until configured, so tests that
    log (e.g. test_warmup_convergence.py) raise ``AttributeError`` when run
    without a prior logger-init. This session-scoped autouse fixture removes
    that ordering dependency. Subdirectories may override it with an identically
    named fixture (see diffusion/training/conftest.py).
    """
    logger_cfg = logger.LoggerConfig(
        exp_root_path=os.environ.get("UT_LOG_PATH", "ut_out"),
        work_group="develop",
        user_name="root",
        exp_name="unittest",
        module_name="UT-training",
        file_sink_level="DEBUG",
        stderr_sink_level="INFO",
        node_ip="localhost",
        rank=os.environ.get("RANK", 0),
        world_size=os.environ.get("WORLD_SIZE", 1),
    )
    logger.setup_logger(logger_cfg, is_head=False)


def _is_mxfp4_supported():
    if not torch.cuda.is_available():
        return False
    try:
        from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

        supported, _ = check_mxfp4_support()
        return supported
    except ImportError:
        return False


requires_mxfp4 = pytest.mark.skipif(
    not _is_mxfp4_supported(),
    reason="Requires gfx950+ (MI355X) for MXFP4 support",
)


def _is_gfx1250():
    if not torch.cuda.is_available():
        return False
    return getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx1250")


@pytest.fixture
def require_bitwise():
    """``require_bitwise(ok, what)`` with the result of a bitwise kernel's self-check.

    The bitwise kernels are verified on gfx1250 (MI455X), where a failed check fails the test.
    Elsewhere bit identity depends on the GPU and the installed torch / Triton / TE / Turbo,
    and the runtime keeps the original path when the check fails, so the test is skipped."""

    def require(ok: bool, what: str) -> None:
        if ok:
            return
        if _is_gfx1250():
            pytest.fail(f"{what}: the self-check fails on gfx1250")
        pytest.skip(
            f"{what} is not bit-identical on this GPU / these versions; the runtime keeps the original path"
        )

    return require


def _is_mxfp6_supported():
    if not torch.cuda.is_available():
        return False
    try:
        from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
            check_mxfp6_support,
        )

        supported, _ = check_mxfp6_support()
        return supported
    except ImportError:
        return False


requires_mxfp6 = pytest.mark.skipif(
    not _is_mxfp6_supported(),
    reason="Requires gfx950 (MI355X) and a Primus-Turbo with the MXFP6 op layer",
)


@pytest.fixture(scope="function")
def init_parallel_state(tmp_path):
    """
    Initialize Megatron parallel state for tests that need it.

    This fixture initializes the parallel state with no actual parallelism
    (tensor_model_parallel_size=1), which allows tensor parallel layers to
    function in single-GPU unit tests.

    The fixture is function-scoped so each test gets a clean parallel state.
    It rendezvouses through a per-test FileStore, so tests running in parallel
    never compete for a TCP port.

    Yields:
        None

    Example:
        @pytest.fixture(autouse=True)
        def setup_parallel(self, init_parallel_state):
            '''Auto-use parallel state for this test class.'''
            pass
    """
    from megatron.core import parallel_state as ps

    # Initialize torch.distributed if not already initialized
    if not torch.distributed.is_initialized():
        try:
            torch.distributed.init_process_group(
                backend="nccl" if torch.cuda.is_available() else "gloo",
                store=torch.distributed.FileStore(str(tmp_path / "store"), 1),
                world_size=1,
                rank=0,
            )
        except Exception as e:
            pytest.skip(f"Could not initialize distributed: {e}")

    # Check if model parallel already initialized
    if ps.model_parallel_is_initialized():
        ps.destroy_model_parallel()

    # Initialize with minimal parallelism (TP=1, PP=1, EP=1, CP=1)
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        context_parallel_size=1,
    )

    # Initialize RNG states for tensor parallel operations
    # This is required for:
    # 1. ColumnParallelLinear and other tensor parallel layers that use get_cuda_rng_tracker().fork()
    # 2. CUDA graph support in layers (enable_cuda_graph=True)
    from megatron.core.tensor_parallel import random as tp_random

    if torch.cuda.is_available():
        # Initialize RNG tracker with CUDA graph support BEFORE calling model_parallel_cuda_manual_seed
        # Try Transformer Engine RNG tracker first (best for CUDA graphs, used by Megatron's own tests)
        try:
            tp_random.initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        except (ImportError, AssertionError):
            # Fallback to native PyTorch CUDA graph RNG support if TE not available
            tp_random.initialize_rng_tracker(use_cudagraphable_rng=True, force_reset=True)

        tp_random.model_parallel_cuda_manual_seed(42)

    # Initialize Megatron global args with minimal defaults required by
    # PrimusTurboLocalAttention and PrimusTorchFullyShardedDataParallel
    from megatron.training.global_vars import set_args

    set_args(
        SimpleNamespace(
            enable_turbo_attention_float8=False,
            data_parallel_replicate_degree=1,
        )
    )

    yield

    # Cleanup after test
    if ps.model_parallel_is_initialized():
        ps.destroy_model_parallel()

    # Reset Megatron global args
    import megatron.training.global_vars as gvars

    gvars._GLOBAL_ARGS = None

    # Cleanup torch.distributed for single-process tests
    # (In multi-process torchrun tests, the process group persists across tests)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


_MISSING = object()


def _energon_patch_targets():
    """The Energon classes and modules ``install_picklable_energon`` rewrites or adds names to."""
    from megatron.energon.flavors import crude
    from megatron.energon.flavors.webdataset import default_generic_webdataset as dgw
    from megatron.energon.worker import WorkerConfig

    return [crude, crude.CrudeWebdataset, dgw, dgw.DefaultGenericWebdatasetFactory, WorkerConfig]


def _restore_namespace(obj, saved):
    """Put back ``obj``'s own attributes as they were in ``saved`` (a copy of ``vars(obj)``)."""
    current = vars(obj)
    for name in [name for name in current if name not in saved]:
        delattr(obj, name)
    for name, value in saved.items():
        if current.get(name, _MISSING) is not value:
            setattr(obj, name, value)


@pytest.fixture
def forkserver_workers():
    """Start Energon's workers with forkserver, as ``dataloader_mp_context: forkserver`` runs them.

    In a pytest session where earlier tests built Megatron's parallel state on the GPU, a forked DataLoader
    worker dies with SIGSEGV, so these tests would pass alone and fail in the full unit suite. The forkserver
    daemon is a fresh process. Energon's datasets are made picklable for it (``energon_fork_patches``).
    Afterwards Energon's classes and modules, DataLoader and the start method are restored, so the rest of
    the session (including the no-fork patch's own tests) sees an unpatched Energon. The forkserver daemon is
    started with torch preloaded, as the ``dataloader_mp_context: forkserver`` patch starts it, because later
    tests reuse it.
    """
    import multiprocessing

    from torch.utils.data import DataLoader

    from primus.backends.megatron.data import (
        energon_dataset_provider as provider_module,
    )
    from primus.backends.megatron.patches import dataloader_patch, energon_fork_patches

    saved_energon = [(obj, dict(vars(obj))) for obj in _energon_patch_targets()]
    stock_init = DataLoader.__init__
    previous = multiprocessing.get_start_method(allow_none=True)
    try:
        assert energon_fork_patches.install_picklable_energon() or energon_fork_patches.is_energon_picklable()
        dataloader_patch._preload_forkserver_torch()
        dataloader_patch._install_dataloader_monkeypatch("forkserver")
        provider_module.pin_start_method_for_workers("forkserver")
        # _install_dataloader_monkeypatch keeps an earlier patch of DataLoader.__init__, whatever its context.
        context = DataLoader(range(2), num_workers=1).multiprocessing_context
        assert context is not None and context.get_start_method() == "forkserver", context
        yield
    finally:
        DataLoader.__init__ = stock_init
        multiprocessing.set_start_method(previous, force=True)
        for obj, saved in saved_energon:
            _restore_namespace(obj, saved)


@pytest.fixture
def pretend_gfx950(monkeypatch):
    """A pretend gfx950 for Primus-Turbo's MXFP6 plan, which resolves its dispatcher's backend on placeholder operands
    (CPU tests): every Turbo backend's ``can_handle`` accepts only a gfx950 device. A no-op on a Turbo without the plan.
    """
    try:
        from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl
    except ImportError:
        yield
        return
    if not hasattr(impl, "clear_mxfp6_plan_cache"):
        yield
        return
    monkeypatch.setattr(impl, "is_gfx950_device", lambda device: True)
    impl.clear_mxfp6_plan_cache()
    yield
    impl.clear_mxfp6_plan_cache()


@pytest.fixture
def hybrid_opt_in(monkeypatch):
    """The recipe's opt-in (``mxfp6_default_backend: flydsl_hybrid``): Turbo's FLYDSL_HYBRID backend as the default of
    the MXFP6 linears (``primus_turbo_mxfp6_local._DEFAULT_BACKEND``). A no-op on a Turbo without that backend.
    """
    import primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local as mx

    try:
        from primus_turbo.pytorch.core.backend import BackendType

        backend = BackendType.FLYDSL_HYBRID
    except (ImportError, AttributeError):
        yield None
        return
    monkeypatch.setattr(mx, "_DEFAULT_BACKEND", backend)
    yield backend


@pytest.fixture
def hybrid_plan(pretend_gfx950, hybrid_opt_in):
    """Both: the tilescale layout is planned where the hybrid backend is the resolved one (opted in), on a pretend
    gfx950 for the CPU tests. Real gfx950 tests use the same opt-in."""
