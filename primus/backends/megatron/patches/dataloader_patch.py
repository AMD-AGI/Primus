###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
DataLoader multiprocessing start-method patch.

PyTorch's ``DataLoader`` defaults to ``fork`` on Linux, which is unsafe
once the main process has initialized fork-hostile native state (HIP/CUDA
runtimes, RDMA MRs with MADV_DONTFORK, long-running pthreads, CUDA/HIP IPC
handles, ...). Workers forked in that state typically SIGSEGV.

This patch monkey-patches ``DataLoader.__init__`` during the ``setup``
phase and injects ``multiprocessing_context=<value>`` when the caller has
``num_workers > 0`` and either did not pass a context of its own or asked
for ``fork``.

Overriding an explicit ``fork`` matters because the callers that most need
this do not leave the choice open: Megatron-Energon hardcodes
``multiprocessing_context = "fork"`` in both of its dataloader classes, so
only injecting into callers that passed nothing would skip exactly the
dataloader that segfaults. A caller that deliberately asked for ``spawn``
or ``forkserver`` is left alone, and so is one that passed the context
positionally, where replacing it would collide with the positional
argument. ``energon_fork_patches`` makes Energon's datasets picklable so
they survive the switch.

Config (YAML module param, mirrors PyTorch's DataLoader argument):
    dataloader_mp_context: "forkserver" | "spawn" | "fork" | null

``null`` leaves PyTorch's default behavior untouched.

With ``forkserver`` the patch also starts the forkserver daemon (with torch
preloaded) during initialization instead of at the first worker launch, and
can let worker processes start concurrently (see
``_install_concurrent_forkserver_launch``; opt-in because it replaces CPython's
private ``popen_forkserver.Popen._launch`` for the whole process):
    dataloader_concurrent_worker_start: true | false   (default false)
"""

import threading

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

# Guard against double-patching (e.g. when the patch system runs twice in tests).
_PATCHED_ATTR = "_primus_dataloader_mp_context_patched"

_PARAM_NAME = "dataloader_mp_context"


def _get_mp_context(ctx: PatchContext):
    """Return the configured multiprocessing_context, or None."""
    try:
        args = get_args(ctx)
    except AssertionError:
        return None
    return getattr(args, _PARAM_NAME, None)


def _enabled(ctx: PatchContext) -> bool:
    return _get_mp_context(ctx) is not None


def _preload_forkserver_torch() -> None:
    """Preload ``torch`` in the forkserver daemon and start the daemon now.

    multiprocessing starts the forkserver lazily, at the first worker launch, so
    without the explicit start the daemon (and its torch import) would come up
    inside the first data-loader iteration. Starting it here moves that process
    set-up into initialization; no dataset file is touched.

    The daemon also preloads ``primus.core.utils.torch_jit_script_preload`` so
    that forked workers have ``torch.jit.script`` (dropped by newer torch builds)
    before unpickling their dataset imports ``megatron.core``."""
    try:
        import torch.multiprocessing as tmp

        tmp.get_context("forkserver").set_forkserver_preload(
            ["torch", "primus.core.utils.torch_jit_script_preload"]
        )
        from multiprocessing import forkserver

        forkserver.ensure_running()
    except Exception:
        pass


# Errors from the background writes of ``_install_concurrent_forkserver_launch``,
# raised by the next launch in this process.
_LAUNCH_ERRORS: list = []
_LAUNCH_ERRORS_LOCK = threading.Lock()

# The line of CPython's ``popen_forkserver.Popen._launch`` (3.10 to 3.13) that
# blocks until the child has read its pickled process object.
_STOCK_LAUNCH_WRITE = "f.write(buf.getbuffer())"


def _install_concurrent_forkserver_launch() -> bool:
    """Let DataLoader worker processes start concurrently under ``forkserver``.

    ``popen_forkserver.Popen._launch`` writes the pickled process object (for a
    DataLoader worker: the dataset, collate function and queues) into the new
    child's pipe and only returns once the write has completed. A pickle larger
    than the pipe buffer is consumed while the child unpickles it, so every
    ``Process.start()`` waits for that child to finish unpickling, and
    DataLoader, which starts its workers in a loop, ends up unpickling them one
    after another. This replacement is the same function with the write moved to
    a background thread, so the children unpickle concurrently. The child's pid
    comes from the forkserver right after the fork, independently of the write.

    Stock ``_launch`` raises from ``Process.start()`` when the write fails, which
    happens when the child dies before reading its process object (the write then
    gets ``BrokenPipeError``). Here the write finishes after ``start()`` has
    returned, so the writer thread records the error instead of dying with a thread
    traceback, and the next ``_launch`` in this process raises it, as the stock
    ``start()`` of the failed worker would have. If that worker was the last one
    started, DataLoader's own worker-death check reports it.

    Installed only where the stock ``_launch`` has the shape it reproduces;
    returns whether it is installed.
    """
    import inspect
    import io
    import os

    try:
        from multiprocessing import forkserver, popen_forkserver, spawn, util
        from multiprocessing.context import reduction, set_spawning_popen
    except ImportError:
        return False
    if getattr(popen_forkserver.Popen._launch, _PATCHED_ATTR, False):
        return True
    try:
        stock_source = inspect.getsource(popen_forkserver.Popen._launch)
    except (OSError, TypeError):
        return False
    if _STOCK_LAUNCH_WRITE not in stock_source or "read_signed(self.sentinel)" not in stock_source:
        return False

    def _launch(self, process_obj):
        with _LAUNCH_ERRORS_LOCK:
            failed = _LAUNCH_ERRORS.pop(0) if _LAUNCH_ERRORS else None
        if failed is not None:
            raise failed
        prep_data = spawn.get_preparation_data(process_obj._name)
        buf = io.BytesIO()
        set_spawning_popen(self)
        try:
            reduction.dump(prep_data, buf)
            reduction.dump(process_obj, buf)
        finally:
            set_spawning_popen(None)

        self.sentinel, w = forkserver.connect_to_new_process(self._fds)
        # Keep a duplicate of the data pipe's write end as a sentinel of the
        # parent process used by the child process.
        _parent_w = os.dup(w)
        self.finalizer = util.Finalize(self, util.close_fds, (_parent_w, self.sentinel))
        data = buf.getbuffer()

        def _write():
            try:
                with open(w, "wb", closefd=True) as f:
                    f.write(data)
            except OSError as exc:
                with _LAUNCH_ERRORS_LOCK:
                    _LAUNCH_ERRORS.append(exc)

        self._primus_launch_writer = threading.Thread(target=_write, name="forkserver-launch", daemon=True)
        self._primus_launch_writer.start()
        self.pid = forkserver.read_signed(self.sentinel)

    setattr(_launch, _PATCHED_ATTR, True)
    popen_forkserver.Popen._launch = _launch
    return True


def _caller_context_is_fork(value) -> bool:
    """True when the caller's ``multiprocessing_context`` resolves to fork.

    ``None`` counts: it asks for the default, and the default on Linux is fork,
    which is the case this patch exists to fix.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return value == "fork"
    get_start_method = getattr(value, "get_start_method", None)
    if callable(get_start_method):
        try:
            return get_start_method() == "fork"
        except Exception:
            return False
    # Some other context object we cannot interpret; assume it was deliberate.
    return False


_MEGATRON_WORKER_INIT_QUALNAME = "build_pretraining_data_loader.<locals>.worker_init_fn"


def _megatron_worker_init(_worker_id, exit_signal=None) -> None:
    """Picklable copy of the local ``worker_init_fn`` Megatron-core 0.19+ always install."""
    import os

    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}").startswith("/dev/nvidia"):
                os.close(int(fd))
        except OSError:
            pass
    if exit_signal is not None:
        from megatron.training.dist_signal_handler import DistributedSignalHandler

        DistributedSignalHandler(exit_signal).__enter__()


def _picklable_worker_init_fn(worker_init_fn):
    """Spawn and forkserver pickle ``worker_init_fn``; swap out Megatron's local one."""
    if getattr(worker_init_fn, "__qualname__", None) != _MEGATRON_WORKER_INIT_QUALNAME:
        return worker_init_fn
    import functools

    from megatron.training import get_args as get_megatron_args

    margs = get_megatron_args()
    exit_signal = margs.exit_signal if getattr(margs, "exit_signal_handler", False) else None
    return functools.partial(_megatron_worker_init, exit_signal=exit_signal)


def _install_dataloader_monkeypatch(mp_context) -> None:
    """Patch ``DataLoader.__init__`` to inject ``multiprocessing_context``
    when the caller has ``num_workers > 0`` and did not set one or asked for fork."""
    import inspect

    from torch.utils.data import DataLoader

    if getattr(DataLoader.__init__, _PATCHED_ATTR, False):
        log_rank_0("[Patch:megatron.dataloader_mp_context] DataLoader.__init__ " "already patched; skipping.")
        return

    original_init = DataLoader.__init__
    sig = inspect.signature(original_init)

    def patched_init(self, *args, **kwargs):
        # Resolve args against the real signature to stay version-agnostic.
        bound = sig.bind_partial(self, *args, **kwargs)
        if int(bound.arguments.get("num_workers", 0)) > 0:
            switched = False
            if "multiprocessing_context" not in bound.arguments:
                kwargs["multiprocessing_context"] = mp_context
                switched = True
                log_rank_0(f"Setting DataLoader multiprocessing_context='{mp_context}'.")
            elif "multiprocessing_context" in kwargs and _caller_context_is_fork(
                kwargs["multiprocessing_context"]
            ):
                requested = kwargs["multiprocessing_context"]
                kwargs["multiprocessing_context"] = mp_context
                switched = True
                log_rank_0(
                    f"Overriding DataLoader multiprocessing_context={requested!r} with '{mp_context}'."
                )
            if switched and mp_context != "fork" and "worker_init_fn" in kwargs:
                kwargs["worker_init_fn"] = _picklable_worker_init_fn(kwargs["worker_init_fn"])
        return original_init(self, *args, **kwargs)

    setattr(patched_init, _PATCHED_ATTR, True)
    DataLoader.__init__ = patched_init


@register_patch(
    "megatron.dataloader_mp_context",
    backend="megatron",
    phase="before_train",
    priority=50,  # Must run before any DataLoader is built.
    description=(
        "Set DataLoader.multiprocessing_context from the "
        "'multiprocessing_context' module param to avoid SIGSEGV caused by "
        "fork()-hostile native state (RDMA MRs, HIP runtime, IPC handles). "
        "Also overrides callers that hardcode fork, such as Energon."
    ),
    condition=_enabled,
)
def patch_dataloader(ctx: PatchContext) -> None:
    mp_context = _get_mp_context(ctx)
    if mp_context is None:
        return

    log_rank_0(
        f"[Patch:megatron.dataloader_mp_context] "
        f"Setting DataLoader multiprocessing_context='{mp_context}'."
    )

    if mp_context == "forkserver":
        _preload_forkserver_torch()
        if getattr(get_args(ctx), "dataloader_concurrent_worker_start", False):
            if _install_concurrent_forkserver_launch():
                log_rank_0("[Patch:megatron.dataloader_mp_context] forkserver workers start concurrently.")
    _install_dataloader_monkeypatch(mp_context)
