###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Deferred weight gradients of the token-choice experts (``primus_diffusion_pp.defer_wgrad``), for the zero-bubble V and DualPipeV.

Torch's input / weight backward split cannot split Primus-Turbo's ``grouped_gemm``: its backward computes the input and the weight
gradient in one call, so the split would run it twice (the V schedules refuse ``expert_backend: grouped_mm`` for that reason). With
``defer_wgrad: true`` the grouped GEMM is called with ``wgrad_sink=<sink>``: its backward computes the input gradient only and hands a
task (:class:`WgradTask` of Primus-Turbo, duck-typed here: ``compute()`` and ``release()``) to the sink, which returns the weight
gradient later. The stage's ``dw_builder`` (:func:`wgrad_stage_class`) takes the tasks right after each backward and runs them in the
``W`` action (:meth:`DeferredWgradStore.run`), or right away in DualPipeV's whole backward.

What a task's result is fed to. Primus-Turbo takes the weight as a **leaf** (its guard: a view, a cast or a ``to_local`` of a
parameter has no accumulator a gradient could be fed to) and the expert weight of the in-tree backend is not one: it is the cast of the
local shard of an expert-parallel ``DTensor`` parameter. So the call is made on a throwaway leaf ``alias = w.detach().requires_grad_(True)``
and the real ``w`` (the tensor the immediate path differentiates through: cast, ``to_local``, the parameter's accumulator) is what the
result belongs to. The store keeps ``w``'s **gradient edge** (``get_gradient_edge(w)``), not ``w``: the edge is all the executor needs, and the store holds no
tensor of the forward through it. It does not free the cast copy early, though: Primus-Turbo's task keeps its ``params`` (here ``alias``,
which shares the storage of ``w``) until the task is dropped after the W step, so with fp32 gathers, where ``w`` is a bf16 cast of the
local experts, that copy is held from the input backward to the W step (under ``bf16_all_gather`` the cast is a no-op: there is no copy).
Freeing it earlier needs a task that does not keep ``params`` after the push (a change in Primus-Turbo, not here). The executor feeds each
result to its edge with one ``torch.autograd.backward`` per task (a weight has one task per micro-batch), so the chain the immediate path runs
(the cast back to the parameter's dtype, ``from_local`` with the parameter's placement, the parameter's own gradient accumulator and its
post-accumulate hooks) runs once per parameter and micro-batch, with the same values. A task is released as soon as its gradient is fed,
before the next task computes (the ``W`` step holds one task's operands and one gradient, not the whole micro-batch's). Primus-Turbo needs no change and keeps its guard: a weight whose path runs a collective
is never deferred behind its back.

The V schedules refuse resharded chunks, so the unsharded parameters the gradients are accumulated into are stable until the stage's
``REDUCE_GRAD``. Every task pushed must have been run (or discarded after a failure) by then and at the end of the schedule:
:meth:`DeferredWgradStore.assert_all_run` raises unless the store is empty and ``pushed == ran + discarded``, a count that also catches a
task that was taken for a ``W`` action that never ran, or a gradient would be lost silently.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

_STAGE_CLASS: Optional[type] = None


class _Target:
    """The ``wgrad_sink`` of one grouped GEMM call: ``push(task)`` stores the task with the gradient edge of the real weight ``w`` the
    result belongs to (``None`` for a weight that needs no gradient: its task is released, not computed)."""

    __slots__ = ("store", "edge")

    def __init__(self, store: "DeferredWgradStore", weight: torch.Tensor) -> None:
        self.store = store
        self.edge = torch.autograd.graph.get_gradient_edge(weight) if weight.requires_grad else None

    def push(self, task: Any) -> None:
        self.store.push(task, self.edge)


class DeferredWgradStore:
    """The deferred weight-gradient tasks of one stage chunk. ``push`` is called from the autograd engine thread (inside the backward:
    the schedule thread on the CPU, a device thread on an accelerator, the backward thread of the overlapped action); ``take`` and
    ``run`` run on the thread that runs the stage's backward and W, so the list is guarded by a lock."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._entries: List[Tuple[Any, Any]] = []  #: pushed and not taken: (task, the weight's gradient edge)
        self._outstanding: List[List[Tuple[Any, Any]]] = []  #: taken, W action not run (or failed) yet
        self._lock = threading.Lock()
        self.pushed = 0  #: tasks pushed over the store's life (counters: tests and logs)
        self.ran = 0  #: tasks whose gradient was fed to its weight
        self.discarded = 0  #: tasks released without their gradient fed (a failed run, discard)
        self.checks: Dict[str, int] = {}  #: checks that passed (assert_empty, assert_all_run), by kind

    # ------------------------------------------------------------------ the sink side
    def target(self, weight: torch.Tensor) -> _Target:
        """The sink for a call whose weight gradient belongs to ``weight`` (the real, non-leaf weight; its gradient edge is kept)."""
        return _Target(self, weight)

    def push(self, task: Any, edge: Any) -> None:
        with self._lock:
            self._entries.append((task, edge))
            self.pushed += 1

    # ------------------------------------------------------------------ the stage side
    def take(self) -> List[Tuple[Any, Any]]:
        """The pushed tasks, in push order, and an empty store. The list is outstanding until :meth:`run` has run (or failed) it."""
        with self._lock:
            entries, self._entries = self._entries, []
            if entries:
                self._outstanding.append(entries)
        return entries

    def build_dw(self) -> Callable[[], None]:
        """The stage's ``dw_builder``: called right after a backward, it takes that backward's tasks and returns the runner of the ``W``
        action (torch calls it at once for a whole backward)."""
        entries = self.take()
        return lambda: self.run(entries)

    def run(self, entries: List[Tuple[Any, Any]]) -> None:
        """Run the tasks in push order, one after the other: compute a task's weight gradient (the task's own wrapper call), feed it with
        one ``torch.autograd.backward`` to its weight's gradient edge, and release the task (its saved operands) before the next one
        computes, so the ``W`` step holds one task's operands and one gradient at a time, as the immediate path does. A weight has one
        task per micro-batch, so each parameter's gradient is the same sum the immediate path accumulates, bitwise. Every task is
        released also when one of them fails (the ones after it are released, not computed); the tasks fed before the failure count as
        run and the others as discarded.
        """
        if not entries:
            return
        ran = released = 0
        try:
            for task, edge in entries:
                released += 1  # counted before the release: a release that raises is not repeated below
                try:
                    if edge is not None:  # a weight that needs no gradient: nothing to compute
                        result = task.compute()
                        if len(result) != 1:
                            raise RuntimeError(
                                f"deferred weight gradient of {self.label}: a task returned {len(result)} gradients for one weight"
                            )
                        torch.autograd.backward([edge], [result[0]])
                        del result
                    ran += 1
                finally:
                    task.release()
        finally:
            with self._lock:
                self._outstanding[:] = [lst for lst in self._outstanding if lst is not entries]
                self.ran += ran
                self.discarded += len(entries) - ran
            for task, _ in entries[released:]:
                task.release()

    def assert_all_run(self, where: str, kind: Optional[str] = None) -> None:
        """Raise unless every pushed task was run (or discarded after a failure): the store is empty, no taken list is waiting for a ``W``
        action that has not run, and ``pushed == ran + discarded``. A task left behind is a weight gradient that has not been
        accumulated, and one that arrives after the stage's gradient reduction would be lost silently. ``kind`` (default ``where``) names
        the check in :attr:`checks`."""
        with self._lock:
            waiting = sum(len(lst) for lst in self._outstanding)
            left = len(self._entries)
            if not left and not waiting and self.pushed == self.ran + self.discarded:
                self.checks[kind or where] = self.checks.get(kind or where, 0) + 1
                return
            pushed, ran, discarded = self.pushed, self.ran, self.discarded
        raise RuntimeError(
            f"deferred weight gradients of {self.label}: at {where} {left} task(s) not taken and {waiting} taken but not run "
            f"(pushed {pushed}, run {ran}, discarded {discarded}): a weight gradient that would not reach its parameter"
        )

    def assert_empty(self, where: str, kind: Optional[str] = None) -> None:
        """Raise unless every pushed task has been taken (the ones taken for a ``W`` action that has not run yet are another matter:
        :meth:`assert_all_run`): what is left would belong to another micro-batch's backward. ``kind`` (default ``where``) names the
        check in :attr:`checks`."""
        with self._lock:
            left = [getattr(task, "label", repr(task)) for task, _ in self._entries]
            if not left:
                self.checks[kind or where] = self.checks.get(kind or where, 0) + 1
                return
        raise RuntimeError(
            f"deferred weight gradients of {self.label}: {len(left)} task(s) not taken at {where} (a weight gradient that "
            f"would not reach its parameter): {left[:4]}{' ...' if len(left) > 4 else ''}"
        )

    def discard(self) -> None:
        """The step failed: release what is pending, the tasks not taken and the ones taken for a ``W`` action that will not run (nothing
        is accumulated); they count as discarded."""
        with self._lock:
            pending = list(self._entries)
            self._entries = []
            for lst in self._outstanding:
                pending.extend(lst)
            self._outstanding = []
            self.discarded += len(pending)
        for task, _ in pending:
            task.release()


def attach_wgrad_store(chunk: torch.nn.Module, label: str) -> DeferredWgradStore:
    """A store for ``chunk`` (one pipeline stage), set as ``wgrad_store`` of every token-choice expert module of it that runs the
    grouped GEMM backend. The sink is a module attribute, not thread-local state: the backward runs on another thread (autograd's device
    thread, DualPipeV's backward thread)."""
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceExperts,
    )

    store = DeferredWgradStore(label)
    for module in chunk.modules():
        if isinstance(module, TokenChoiceExperts) and module.backend == "grouped_mm":
            module.wgrad_store = store
    return store


def wgrad_stage_class() -> type:
    """``PipelineStage`` with the store as its ``dw_builder`` and the two guards: the store is empty before a backward starts (what is
    left would belong to another micro-batch) and every task is run at ``REDUCE_GRAD`` (the weight gradients are all accumulated before
    the stage's gradients are reduced: nothing left in the store, none taken for a ``W`` action that did not run). The runtime's ``REDUCE_GRAD`` action calls ``start_gradient_reduction`` for an FSDP stage and
    ``perform_reduce_grad`` for another one (older torch calls the latter for both, which calls the former): both are guarded, once per
    action."""
    global _STAGE_CLASS
    if _STAGE_CLASS is None:
        from torch.distributed.pipelining import PipelineStage

        class WgradStage(PipelineStage):
            #: ``perform_reduce_grad`` has checked the store and is running (the ``start_gradient_reduction`` it calls need not)
            _in_reduce_grad = False

            def __init__(self, *args: Any, store: DeferredWgradStore, **kwargs: Any) -> None:
                super().__init__(*args, dw_builder=store.build_dw, **kwargs)
                self.wgrad_store = store

            def backward_one_chunk(
                self,
                bwd_chunk_id: int,
                loss: Any = None,
                full_backward: bool = True,
                last_backward: bool = False,
            ):
                self.wgrad_store.assert_empty(
                    f"the start of the backward of micro-batch {bwd_chunk_id}", kind="before a backward"
                )
                return super().backward_one_chunk(
                    bwd_chunk_id, loss=loss, full_backward=full_backward, last_backward=last_backward
                )

            def perform_reduce_grad(self, grad_scale_factor: int):
                self.wgrad_store.assert_all_run("REDUCE_GRAD")
                self._in_reduce_grad = True
                try:
                    return super().perform_reduce_grad(grad_scale_factor)
                finally:
                    self._in_reduce_grad = False

            def start_gradient_reduction(self, *args: Any, **kwargs: Any):
                if not self._in_reduce_grad:
                    self.wgrad_store.assert_all_run("REDUCE_GRAD")
                return super().start_gradient_reduction(*args, **kwargs)

        _STAGE_CLASS = WgradStage
    return _STAGE_CLASS
