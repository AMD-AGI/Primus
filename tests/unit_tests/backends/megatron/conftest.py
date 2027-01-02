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


@pytest.fixture(autouse=True)
def setup_logger():
    """Give megatron tests a Primus logger for the ``*_rank_0`` helpers, and take it away afterwards.

    The Primus ``_logger`` global is ``None`` until configured. Without a
    logger ``debug``, ``log``, ``log_kv``, ``info``, ``warning``, ``error``,
    ``debug_with_caller`` and ``log_kv_with_caller`` raise ``AttributeError``
    (so a test that reaches ``log_kv_rank_0``, e.g.
    muse_spark/test_muse_spark_cpu.py::test_layer_patterns_patch_normalizes_backend_args_and_checks_them,
    fails), while ``info_with_caller``, ``warning_with_caller`` and
    ``error_with_caller`` degrade to stdout. This fixture removes that ordering
    dependency without leaking. It sets the ``_logger`` global and leaves
    loguru's sinks, the root logging handlers and the root level alone.
    ``logger.setup_logger`` becomes a no-op for the test: the real one is a
    once-per-process call that replaces the root handlers, sets the root level
    to NOTSET and adds a loguru stderr sink and file sinks, so tests that read
    ``capsys`` / ``caplog`` could fail when they run later in the same process,
    and it asserts that ``_logger`` is None, which no longer holds here. Both
    are put back after each test. They are patched through the fixture's own
    ``MonkeyPatch``, so a test that calls ``monkeypatch.undo()`` does not remove
    them. Do not call the real ``logger.setup_logger`` from this fixture or a
    subdirectory override.

    ``PrimusUT.setUpClass`` (tests/utils.py) runs before function-scoped
    fixtures and still calls the real ``logger.setup_logger``, so a ``PrimusUT``
    class leaves those handlers in place for the rest of its process.
    """
    from loguru import logger as loguru_logger

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(logger, "setup_logger", lambda *args, **kwargs: None)
        mp.setattr(
            logger,
            "_logger",
            loguru_logger.bind(
                team="develop",
                user="root",
                exp="unittest",
                module_name="UT-training",
                node_ip="localhost",
                rank=os.environ.get("RANK", 0),
                world_size=os.environ.get("WORLD_SIZE", 1),
            ),
        )
        yield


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
