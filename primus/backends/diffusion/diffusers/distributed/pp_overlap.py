###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# Adapted from TorchTitan (Meta Platforms, Inc. and affiliates), torchtitan/distributed/dual_pipe_v.py (``HookCoordinator``,
# ``SyncHook`` and ``overlap_callback``; commit 73a0e6979), BSD 3-Clause License, https://github.com/pytorch/torchtitan
# Modified by Advanced Micro Devices, Inc.: the hook points are placed by the expert-parallel dispatch of the diffusers backend
# (``ep_token_choice`` and ``ep``) and not by a wrapper of the expert-parallel plan; a failure on either thread is re-raised on the
# schedule thread and unblocks the other one (TorchTitan's backward thread loses its exception); the hooks are in the graph only
# while the engine's step has installed them; the backward thread's skip of its first hook is a flag of its own (a race of TorchTitan's
# layer count, found by the forced-interleave test); the FSDP unshard waits of both stages happen before the backward thread starts;
# the device and stream selection of the backward thread and its autocast state and grad mode (copied from the schedule thread) are
# added, and so are the asynchronous all-to-alls of the expert-parallel dispatch, issued on a stream of their own that waits only for the
# point before the hook's barrier, with their waits at the next hook point and the side-stream host read of the token-choice count
# exchange (TorchTitan relies on its collectives being asynchronous already).
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# BSD 3-Clause License
#
# (c) Meta Platforms, Inc. and affiliates.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,this list
# of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this
# list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may
# be used to endorse or promote products derived from this software without specific
# prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
# SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
# DAMAGE.

"""``primus_diffusion_pp.overlap: threaded``: DualPipeV's ``OVERLAP_F_B`` action with a forward thread and a backward thread.

``schedule: dualpipev`` pairs the forward of one micro-batch with the backward of another in one ``OVERLAP_F_B`` action. Torch's own
runtime runs the two sub-actions one after the other (``overlap: sequential``, the default). With ``overlap: threaded`` the schedule
registers :func:`overlap_callback` for that action: the forward runs on the schedule thread and the backward on a second thread, and
the two meet at the hook points the expert-parallel dispatch puts around its all-to-alls, so that one of them communicates while the
other computes::

    forward   A  [dispatch all-to-all]  B  [experts]  C  [combine all-to-all]  D
    backward  D' [combine backward]     C' [experts backward]  B' [dispatch backward]  A'

(``ep_token_choice.TokenChoiceExperts`` brackets its count exchange plus dispatch and its combine, ``ep.PrimusEpExperts`` its dispatch
and combine, with :func:`sync_hook`.) A barrier of two parties sits at every hook, and the backward thread skips its first hook (the
``D'`` of the stage's last MoE layer), so the pairs are ``(A, C')``, ``(B, B')``, ``(C, A')``, ``(D, D'' of the next layer)``: each pair
releases one thread to communicate and the other to compute. At most one thread is inside an expert-parallel collective at any time,
so every expert-parallel rank issues its collectives in the same order whatever the relative speed of the threads. The coordination covers the
smaller of the two stages' MoE layer counts and then switches itself off; a stage without a MoE layer is not coordinated at all.

Asynchronous all-to-alls. Under the coordinator (the hooks are in the graph) the dispatch and the combine all-to-alls, in
the forward and in the backward, are issued with ``async_op=True`` (:class:`ep._OverlappedEqualSplitAllToAll`,
:class:`ep_token_choice._OverlappedSplitAllToAll`) and recorded with :meth:`HookCoordinator.submit`; the thread waits for them
(:meth:`HookCoordinator.wait_pending`) right after the **next** hook it passes, that is, after the barrier of that hook, once the other thread's
compute of the same window has been enqueued::

    forward   A  [issue dispatch]  B  wait  [experts]  C  [issue combine]  D  wait
    backward  D' [issue combine backward]  C' wait  [experts backward]  B' [issue dispatch backward]  A' wait

so on an accelerator the collective runs on the process group's own stream while the other thread's kernels run on the compute stream,
and the compute stream waits for the collective only where the data is first needed (``Work.wait`` blocks the thread's current stream,
not the host). Which stream the collective waits for at its start matters as much: c10d makes the group's stream wait for an event
recorded on the *issuing thread's current stream*, which is the compute stream both threads share, so a collective issued on it could
not start before every kernel queued there at the moment of the issue, the other thread's kernels of the same window included. So
every hook point records an event on the compute stream **before** its barrier (:meth:`HookCoordinator.mark_ready`: the other thread
has queued nothing of the new window yet, only what both threads queued before it), and the collective is issued on a stream of its
own (:meth:`HookCoordinator.issue_scope`) that waits only for that event; the contiguous copy of the input and the output buffer are
made there too (the buffer is recorded on the compute stream, which reads it later). The input of a hooked collective is the hook's own
output, produced before the event. The token-choice count exchange is issued the same way and its host read (:func:`read_after`) waits
for that exchange alone, on a side stream. Everything that is not under the coordinator (no overlap, ``overlap: sequential``, a forward outside a threaded step) takes the synchronous
path unchanged: the overlapped autograd functions are separate classes that only the hooked call sites select.
What a CPU run cannot show (streams, events, whether the collective really overlaps) is listed in the guide.

Stream priority. The overlap needs the collectives' streams and the compute stream on different hardware queues, and the HIP runtime only keeps a queue
pool per priority when ``DEBUG_HIP_IGNORE_STREAM_PRIORITY`` is ``0`` (its default is ``1`` from HIP 7.17 on: every stream then draws from one
pool, and the compute stream can land on the queue a high-priority stream holds). The setting belongs in the run YAML's ``env:`` block;
:func:`warn_if_stream_priority_ignored` only reads the variable, once per process, and warns when it is not ``0``.

Why the forward stays on the schedule thread: the engine's autocast state is thread-local, and so is the grad mode; the forward needs
the engine's. The backward thread is given the same state (the autocast of the schedule thread's device type and its grad mode, and
the schedule thread's device and stream): autograd replays the dtypes the forward recorded, but the backward ops that autograd
formulas and custom functions issue are still dispatched with the thread's own autocast state, and the forced-interleave test
(bf16 autocast) differs from the sequential run in every gradient when the backward thread runs without it.

Not coordinated: the hooks are identity functions that are in the autograd graph only between :meth:`HookCoordinator.install`
and its end (the engine's step with ``overlap: threaded``), so every other path (no overlap, no pipeline, expert parallelism with
sequential overlap) builds exactly the graph it built before. Inside the step they are in the graph of every forward, also of the
forwards that run outside an ``OVERLAP_F_B`` action, because their backward may run inside one and must find its partner hooks in
every graph; the barrier is a no-op while no action has enabled it.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from typing import Any, Callable, Dict, Optional

import torch

BACKWARD_THREAD_NAME = "primus-dualpipev-backward"
_LOG = logging.getLogger(__name__)


class _ThreadState:
    """What the coordinator keeps for one thread: its in-flight asynchronous collectives and the event of its last hook point."""

    __slots__ = ("items", "ready")

    def __init__(self) -> None:
        self.items: list = []  #: ``[(work, kept tensors)]``, oldest first
        self.ready: Any = None  #: the event ``mark_ready`` recorded before the thread's last barrier


class _IssueScope:
    """What :meth:`HookCoordinator.issue_scope` yields: the copy of a collective's input and the allocation of its output buffer on the
    issue stream."""

    def __init__(self, compute: Any, issue: Any = None) -> None:
        self.compute = compute  #: the compute stream that reads the buffer after the collective's wait (``None`` on the CPU)
        self.issue = issue  #: the issue stream the copy runs on (``None`` on the CPU)

    def contiguous(self, x: torch.Tensor) -> torch.Tensor:
        """``x.contiguous()``. A copy is a kernel on the issue stream that reads a tensor the compute stream allocated: the use is
        recorded on the issue stream, so that the allocator does not hand the block to a compute kernel (once ``x`` is released) before
        the copy has run. The copy itself is allocated on the issue stream and released after the compute stream's wait for the
        collective (c10d lets go of its stash at ``Work.wait``, which orders the compute stream only), so it is recorded on the compute
        stream too: the issue stream's next allocation, the other thread's copy of the next window included, cannot reuse the block
        before the compute stream is past that wait. A contiguous ``x`` is passed to the collective as it is (c10d keeps it until the wait).
        """
        if self.issue is not None and not x.is_contiguous():
            _record_stream(x, self.issue)
        y = x.contiguous()
        if y is not x and self.compute is not None:
            _record_stream(y, self.compute)
        return y

    def empty(self, shape: Any, like: torch.Tensor) -> torch.Tensor:
        """``torch.empty(shape)`` of ``like``'s dtype and device. On an accelerator it is allocated on the issue stream, whose pool no
        kernel of the other thread is queued against, and recorded on the compute stream, so that the allocator keeps the block from
        the issue stream's next use until the compute stream's kernels that read it have run."""
        out = torch.empty(shape, dtype=like.dtype, device=like.device)
        if self.compute is not None:
            _record_stream(out, self.compute)
        return out


class HookCoordinator:
    """The hook points' shared state. One process-wide instance, :data:`COORDINATOR`."""

    def __init__(self) -> None:
        self.installed = False  #: the hooks are in the graph (the engine's threaded step is running)
        self._enabled = False  #: an ``OVERLAP_F_B`` action is coordinating its two threads
        self._barrier = threading.Barrier(2)
        self._cycle_count = 0  #: MoE layers whose forward has passed their D hook (forward thread only)
        self._num_layers = 0
        self._backward_started = (
            False  #: the backward thread has passed its first (unpaired) hook (backward thread only)
        )
        self._local = threading.local()  #: each thread's :class:`_ThreadState`
        self._states: list = []  #: ``(thread, state)``; all empty at the start and at the end of a step
        self._in_flight = 0  #: all threads' in-flight asynchronous collectives (a step must end with none)
        self._flight_lock = threading.Lock()

    # ------------------------------------------------------------------ the step
    @contextlib.contextmanager
    def install(self):
        """Put the hooks in the graph for the duration of the block (a schedule step). The in-flight state of every thread is dropped on
        entry (what a failed earlier step left on a thread that outlives it, such as autograd's device thread) and on exit.
        """
        if self.installed:
            raise RuntimeError("the DualPipeV overlap hooks are already installed")
        self.installed = True
        self._drop_state()
        try:
            yield self
            self.assert_no_pending()
        finally:
            self._drop_state()
            self.disable()
            self.installed = False

    def _drop_state(self) -> None:
        """Forget the in-flight collectives and the ready events of every thread (not waited for: only a failed step leaves any)."""
        with self._flight_lock:
            for _, state in self._states:
                state.items.clear()
                state.ready = None
            self._states[:] = [(t, state) for t, state in self._states if t.is_alive()]
            self._in_flight = 0

    # ------------------------------------------------------------------ one OVERLAP_F_B action
    def enable(self, num_layers: int) -> None:
        """Coordinate the two threads of one action over ``num_layers`` MoE layers (nothing to coordinate for ``num_layers <= 0``)."""
        self._cycle_count = 0
        self._backward_started = False
        if num_layers <= 0:
            self._enabled = False
            return
        self._barrier = threading.Barrier(2)
        self._num_layers = num_layers
        self._enabled = True

    def disable(self) -> None:
        """End the coordination: a thread that waits at the barrier is released."""
        self._enabled = False
        self._cycle_count = 0
        self._barrier.abort()

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------ asynchronous collectives
    def _state(self) -> "_ThreadState":
        state = getattr(self._local, "state", None)
        if state is None:
            state = self._local.state = _ThreadState()
            with self._flight_lock:
                self._states.append((threading.current_thread(), state))
        return state

    def pending(self) -> list:
        """The calling thread's in-flight asynchronous collectives, ``[(work, kept tensors)]``, oldest first."""
        return self._state().items

    def mark_ready(self, device: torch.device) -> None:
        """On an accelerator: record an event on the calling thread's current stream, the point the collectives this thread issues after
        the hook point it is passing have to wait for (:meth:`issue_scope`). Called **before** the hook's barrier: the other thread has
        queued nothing of the new window yet, so the collective does not wait for it. Nothing on the CPU (no streams).
        """
        if not _on_accelerator(device):
            return
        module = _accelerator(device)
        event = module.Event()
        event.record(module.current_stream(device))
        self._state().ready = event

    @contextlib.contextmanager
    def issue_scope(self, device: torch.device):
        """The block in which an overlapped collective is issued: on an accelerator the calling thread's current stream is a stream of
        its own (:func:`_own_stream`) that first waits for the event :meth:`mark_ready` recorded before the thread's last barrier, and
        for nothing else. c10d makes the process group's stream wait for an event recorded on the issuing thread's current stream, and
        on the compute stream that includes every kernel the other thread has queued by then (its whole expert compute of the same
        window, for the token-choice dispatch). Issue the ``.contiguous()`` copy (:meth:`_IssueScope.contiguous`), the output allocation (:meth:`_IssueScope.empty`) and
        the collective inside. A thread that has passed no hook point yet gets an event now (correct, and as serial as the compute
        stream). On the CPU there are no streams: nothing changes."""
        if not _on_accelerator(device):
            yield _IssueScope(None)
            return
        module = _accelerator(device)
        compute = module.current_stream(device)
        state = self._state()
        ready = state.ready
        if ready is None:
            ready = module.Event()
            ready.record(compute)
        issue = _own_stream(module, device, "issue")
        with module.stream(issue):
            issue.wait_event(ready)
            yield _IssueScope(compute, issue)

    def submit(self, work: Any, *keep: torch.Tensor) -> None:
        """Record ``work`` (a collective the calling thread has just issued with ``async_op=True``) as in flight. The next hook point
        this thread passes waits for it (:meth:`wait_pending`), after its barrier. ``keep`` are the tensors the collective reads and
        writes: they are held until then, whatever the process group does with them."""
        self.pending().append((work, keep))
        with self._flight_lock:
            self._in_flight += 1

    def wait_pending(self) -> None:
        """Wait for every collective the calling thread has in flight (``Work.wait``: on an accelerator the thread's current stream waits
        for the collective's end event, the host does not block)."""
        items = self.pending()
        while items:
            work, keep = items.pop(0)
            with self._flight_lock:
                self._in_flight -= 1
            work.wait()
            del keep

    def assert_no_pending(self) -> None:
        """A step ends with no collective in flight on any thread: an un-waited one would hand its result to the next reader unfinished."""
        if self._in_flight:
            raise RuntimeError(
                f"{self._in_flight} asynchronous all-to-all(s) were not waited for by a hook point: every overlapped "
                "all-to-all must be followed by a sync_hook"
            )

    def _wait(self) -> None:
        if not self._enabled:
            return
        try:
            self._barrier.wait()
        except threading.BrokenBarrierError:
            pass  # the coordination ended (the smaller stage has no more layers) or the other thread failed

    # ------------------------------------------------------------------ the two sides of a hook
    def forward_hook(self, hook: str) -> None:
        if self._enabled and hook == "D":
            # the end of a MoE layer's forward: the last one of the coordinated layers is not paired (nothing follows it)
            self._cycle_count += 1
            if self._cycle_count >= self._num_layers:
                self.disable()
                return
        self._wait()

    def backward_hook(self, hook: str) -> None:
        # the backward's first hook (the D of the stage's last MoE layer) is not paired: the forward's A pairs with the backward's C.
        # The backward thread keeps its own flag for it: TorchTitan reads the forward thread's layer count, which the forward thread has
        # not advanced yet when it is slow (it is still in the combine all-to-all) and the backward thread is already at the D of the
        # next layer: that D would count as the first, the pairs would shift by one and both threads would be inside an all-to-all
        if hook == "D" and not self._backward_started:
            self._backward_started = True
            return
        self._backward_started = True
        self._wait()


#: the process-wide coordinator (the hooks of the expert-parallel modules and the overlap callback share it)
COORDINATOR = HookCoordinator()


class _SyncHook(torch.autograd.Function):
    """Identity in both directions; each direction meets the other thread at the coordinator's barrier."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, hook: str) -> torch.Tensor:
        ctx.hook = hook
        # before the barrier: the point the collectives issued after it wait for (and no later)
        COORDINATOR.mark_ready(x.device)
        COORDINATOR.forward_hook(hook)
        COORDINATOR.wait_pending()  # the all-to-all this thread issued before this hook: waited for after the hook, not before it
        # not ``x`` itself: autograd would return a view of it, and FSDP2 warns about a wrapped module that returns a view
        # (the experts are FSDP units); the detached alias shares the storage and the version counter
        return x.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        COORDINATOR.mark_ready(grad_output.device)
        COORDINATOR.backward_hook(ctx.hook)
        COORDINATOR.wait_pending()
        return grad_output, None


def sync_hook(x: torch.Tensor, hook: str) -> torch.Tensor:
    """The hook point ``hook`` (``"A"``..``"D"``) on ``x``: the tensor itself, unless the threaded overlap is installed. Called by the
    expert-parallel dispatch modules (see the module docstring for the four points)."""
    if not COORDINATOR.installed:
        return x
    return _SyncHook.apply(x, hook)


def count_hooked_layers(module: torch.nn.Module) -> int:
    """The number of expert-parallel layers of ``module`` that bracket their all-to-alls with :func:`sync_hook` (an expert module with
    ``_ep_group`` set and more than one expert-parallel rank)."""
    return sum(
        1
        for m in module.modules()
        if getattr(m, "overlap_hooks", False)
        and getattr(m, "_ep_group", None) is not None
        and getattr(m, "_ep_size", 1) > 1
    )


# --------------------------------------------------------------------------------------------- the host read of the count exchange

_OWN_STREAMS: Dict[Any, Any] = {}
_OWN_LOCK = threading.Lock()


def _on_accelerator(device: torch.device) -> bool:
    """Whether ``device`` has streams (a seam: the CPU test of the call sequence makes a CPU tensor an accelerator one)."""
    return device.type != "cpu"


def _accelerator(device: torch.device) -> Any:
    """``torch.cuda`` (also on ROCm) for an accelerator device; a seam for the CPU test of the call sequence."""
    return getattr(torch, device.type)


def _record_stream(tensor: torch.Tensor, stream: Any) -> None:
    """``tensor.record_stream(stream)`` (a seam for the CPU test of the call sequence)."""
    tensor.record_stream(stream)


def _own_stream(module: Any, device: torch.device, role: str) -> Any:
    """The stream of ``role`` (``"issue"``: the overlapped collectives' ready-event wait and copies; ``"side"``: the count exchange's
    host reads) on ``device``, one per device and role, shared by both threads. High priority: torch's default-priority stream pool is
    the one c10d takes the process groups' streams from (round-robin), so a default-priority stream could be the very stream of a
    collective; torch has no API for a stream that is no pool member. The high-priority pool is shared too: FSDP2 takes three streams
    per root from it, and c10d does under ``TORCH_NCCL_HIGH_PRIORITY=1``. Each pool has 32 streams per priority, handed out round-robin,
    so a collision takes more than 32 high-priority streams on the device (about 8 here; the GPU check compares the stream ids).
    """
    key = (role, device.type, device.index)
    with _OWN_LOCK:
        stream = _OWN_STREAMS.get(key)
        if stream is None:
            stream = _OWN_STREAMS[key] = module.Stream(device=device, priority=-1)
        return stream


def read_after(work: Any, device: torch.device, make: Callable[[], torch.Tensor]) -> list:
    """``make()``, a tensor computed from what ``work`` (an ``async_op=True`` collective) produces, as a host list, waiting for ``work``
    alone. The ``.tolist()`` of a device tensor synchronises the stream it is issued on: on the shared compute stream that is the
    other thread's kernels as well, and the overlap this module exists for is lost. So on an accelerator the wait, ``make()`` and the
    host copy run on a side stream: ``Work.wait`` makes the side stream wait for the collective's own end event, which the process group
    ordered after the collective's input; the host then blocks on the side stream only. Afterwards the thread's own stream waits for
    the collective too (already complete: the host read has finished), so what it computes from the collective's output is ordered
    after it. On the CPU there are no streams: wait, then read."""
    if not _on_accelerator(device):
        work.wait()
        return make().tolist()
    module = _accelerator(device)
    side = _own_stream(module, device, "side")
    with module.stream(side):
        work.wait()
        host = make().tolist()
    work.wait()
    return host


# --------------------------------------------------------------------------------------------- stream priority

#: the HIP runtime variable that decides whether stream priorities are honoured (``0``) or ignored (``1``). An existing runtime variable, read
#: here only to warn: the setting itself comes from the run YAML's ``env:`` block, which the runtime exports before any device work
PRIORITY_ENV = "DEBUG_HIP_IGNORE_STREAM_PRIORITY"
_PRIORITY_WARNED = False  #: the warning has been logged in this process


def _on_hip() -> bool:
    """Whether this process runs on a ROCm device (a seam: the CPU test makes it true)."""
    return bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available()


def _warn_rank_0(message: str) -> None:
    """A warning on rank 0 through the Primus logger; the module's logger when that is not available (never both, never a failure)."""
    try:
        from primus.core.utils.module_utils import warning_rank_0

        warning_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail a step
        _LOG.warning(message)


def warn_if_stream_priority_ignored() -> bool:
    """Log, once per process and on rank 0, that the threaded overlap is running with the HIP stream priority ignored; ``True`` when it
    logged. The condition is the one the runtime's variable gives: a ROCm device and ``DEBUG_HIP_IGNORE_STREAM_PRIORITY`` unset or anything
    but ``0`` (from HIP 7.17 on the runtime ignores priorities unless it is ``0``). A warning, not a refusal: the run is correct either way
    and the sequential path does not care; only the overlap is lost. Called where the threaded step is entered, so the sequential
    overlap and every other schedule never reach it."""
    global _PRIORITY_WARNED
    if _PRIORITY_WARNED or not _on_hip():
        return False
    value = os.environ.get(PRIORITY_ENV)
    if value is not None and value.strip() == "0":
        return False
    _PRIORITY_WARNED = True
    now = "unset" if value is None else f"{value!r}"
    _warn_rank_0(
        f"primus_diffusion_pp.overlap: threaded needs the HIP runtime to honour stream priorities, so that the expert-parallel all-to-all "
        f"streams stay off the compute stream's hardware queue, and {PRIORITY_ENV} is {now} here (HIP 7.17 and later ignore stream priorities "
        f"unless it is 0): the all-to-alls may then run on the compute queue and not overlap it. Set it in the run YAML: "
        f'env: {{{PRIORITY_ENV}: "0"}} (see the pipeline-parallel guide).'
    )
    return True


# --------------------------------------------------------------------------------------------- the OVERLAP_F_B callback


def _adopt_device(device: torch.device, stream: Any) -> None:
    """Make the calling thread use ``device`` and ``stream`` (a new thread starts on device 0 and its default stream)."""
    if device.type == "cpu":
        return
    module = getattr(torch, device.type)
    if device.index is not None:
        module.set_device(device.index)
    module.set_stream(stream)


@contextlib.contextmanager
def _replay_thread_state(grad_enabled: bool, autocast: Optional[tuple]):
    """Enter, on the calling thread, the grad mode and the autocast state captured on the schedule thread (``autocast`` is
    ``(device_type, dtype)`` or ``None``). The autocast cache is off: its memo is shared by the threads, and the backward casts no
    weight."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.set_grad_enabled(grad_enabled))
        if autocast is not None:
            device_type, dtype = autocast
            stack.enter_context(torch.autocast(device_type, dtype=dtype, cache_enabled=False))
        yield


def _capture_autocast(device: torch.device) -> Optional[tuple]:
    """``(device_type, dtype)`` of the autocast the calling thread runs under for ``device``, ``None`` when it is off."""
    if not torch.is_autocast_enabled(device.type):
        return None
    return device.type, torch.get_autocast_dtype(device.type)


def overlap_callback(action: Any, ctx: Any) -> None:
    """The ``OVERLAP_F_B`` action run with a forward thread and a backward thread (registered with
    ``schedule.register_custom_function(OVERLAP_F_B, overlap_callback)``). The compute of each sub-action is torch's own, as its runtime
    performs a ``FORWARD`` and a ``FULL_BACKWARD`` (``_PipelineScheduleRuntime._step_microbatches``); only the two threads and the
    hooks are added."""
    from torch.distributed.pipelining.schedules import (
        FORWARD,
        FULL_BACKWARD,
        _PipelineScheduleRuntime,
        _wait_batch_p2p,
    )

    schedule = ctx.schedule_ref
    if not isinstance(schedule, _PipelineScheduleRuntime):
        raise TypeError(
            f"the overlap callback needs a _PipelineScheduleRuntime schedule, got {type(schedule).__name__}"
        )
    stages = {stage.stage_index: stage for stage in schedule._stages}
    if action.sub_actions is None or len(action.sub_actions) != 2:
        raise ValueError(f"OVERLAP_F_B needs a forward and a backward sub-action, got {action}")
    fwd_action, bwd_action = action.sub_actions
    if (fwd_action.computation_type, bwd_action.computation_type) != (FORWARD, FULL_BACKWARD):
        # the callback runs a FORWARD and a FULL_BACKWARD (what torch's runtime does with the pair): a split backward in the pair
        # (BACKWARD_INPUT) would be run as a full one here and its W action would add the weight gradient a second time
        raise ValueError(
            f"OVERLAP_F_B pairs a FORWARD with a FULL_BACKWARD, got {fwd_action.computation_type} and {bwd_action.computation_type}"
        )
    fwd_stage_index, fwd_mb = fwd_action.stage_index, fwd_action.microbatch_index
    bwd_stage_index, bwd_mb = bwd_action.stage_index, bwd_action.microbatch_index
    if fwd_mb is None or bwd_mb is None or fwd_stage_index == bwd_stage_index:
        raise ValueError(f"OVERLAP_F_B pairs two micro-batches of two different stages, got {action}")
    fwd_stage, bwd_stage = stages[fwd_stage_index], stages[bwd_stage_index]
    arg_mbs, kwarg_mbs = ctx.arg_mbs, ctx.kwarg_mbs
    if arg_mbs is None or kwarg_mbs is None:
        raise ValueError("OVERLAP_F_B without micro-batch inputs")
    fwd_next_here = (
        fwd_stage_index + 1 in stages
    )  # [Note: V-schedule special case]: adjacent stages of a rank hand over directly
    fwd_prev_here = fwd_stage_index - 1 in stages
    bwd_next_here = bwd_stage_index + 1 in stages
    bwd_prev_here = bwd_stage_index - 1 in stages

    # the receives of both sub-actions, as torch's FORWARD and FULL_BACKWARD wait for them
    if not fwd_stage.is_first and not fwd_prev_here:
        if (fwd_stage_index, fwd_mb) not in schedule.fwd_recv_ops:
            raise AssertionError(f"Computing {action=} before receiving input")
        _wait_batch_p2p(schedule.fwd_recv_ops.pop((fwd_stage_index, fwd_mb)))
    if not bwd_stage.is_last and not bwd_next_here:
        if (bwd_stage_index, bwd_mb) not in schedule.bwd_recv_ops:
            raise AssertionError(f"Attempted to run compute {action=} before receiving input")
        _wait_batch_p2p(schedule.bwd_recv_ops.pop((bwd_stage_index, bwd_mb)))
    # the unshards of both stages are waited for here, on one thread (the runtime's bookkeeping of them is not thread-safe)
    schedule._assert_unsharded(fwd_stage)
    schedule._assert_unsharded(bwd_stage)

    device = torch.device(fwd_stage.device)
    stream = None if device.type == "cpu" else getattr(torch, device.type).current_stream(device)
    grad_enabled, autocast = torch.is_grad_enabled(), _capture_autocast(device)
    failure: Dict[str, BaseException] = {}

    def run_backward() -> None:
        try:
            _adopt_device(device, stream)
            with _replay_thread_state(grad_enabled, autocast):
                loss = schedule._maybe_get_loss(bwd_stage, bwd_mb)
                schedule.backward_counter[bwd_stage_index] += 1
                last_backward = schedule.backward_counter[bwd_stage_index] == schedule._n_microbatches
                bwd_stage.backward_one_chunk(
                    bwd_mb, loss=loss, full_backward=True, last_backward=last_backward
                )
                if bwd_prev_here:
                    stages[bwd_stage_index - 1].set_local_bwd_input(
                        bwd_stage.get_local_bwd_output(bwd_mb), bwd_mb
                    )
        except BaseException as exc:  # noqa: BLE001 - re-raised on the schedule thread
            failure["backward"] = exc
            COORDINATOR.disable()  # the forward thread must not wait for a partner that is gone

    def run_forward() -> None:
        output = fwd_stage.forward_one_chunk(fwd_mb, arg_mbs[fwd_mb], kwarg_mbs[fwd_mb])
        schedule._maybe_compute_loss(fwd_stage, output, ctx.target_mbs, fwd_mb)
        if fwd_next_here:
            stages[fwd_stage_index + 1].set_local_fwd_input(output, fwd_mb)

    COORDINATOR.enable(min(count_hooked_layers(fwd_stage.submod), count_hooked_layers(bwd_stage.submod)))
    thread = threading.Thread(target=run_backward, name=BACKWARD_THREAD_NAME, daemon=True)
    thread.start()
    try:
        run_forward()
    except (
        BaseException
    ) as exc:  # noqa: BLE001 - re-raised below, after the other thread is released and joined
        failure["forward"] = exc
        COORDINATOR.disable()
    finally:
        thread.join()
        COORDINATOR.disable()
    if "forward" in failure:
        raise failure["forward"]
    if "backward" in failure:
        raise failure["backward"]
