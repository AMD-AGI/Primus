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
# a test-only perturbation seam (``HookCoordinator.perturb``), the device and stream selection of the backward thread and its autocast
# state and grad mode (copied from the schedule thread) are added.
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
import threading
from typing import Any, Callable, Dict, Optional

import torch

BACKWARD_THREAD_NAME = "primus-dualpipev-backward"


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
        #: test-only seam: ``perturb(role, hook, index)`` is called at every hook of either thread (``role`` is ``"forward"`` or
        #: ``"backward"``, ``hook`` is ``"A"``..``"D"``, ``index`` the ordinal of the hook on its thread in the action) before the
        #: barrier; a test uses it to delay one thread at a seeded set of points. ``None`` in production.
        self.perturb: Optional[Callable[[str, str, int], None]] = None
        self._seen: Dict[str, int] = {"forward": 0, "backward": 0}

    # ------------------------------------------------------------------ the step
    @contextlib.contextmanager
    def install(self):
        """Put the hooks in the graph for the duration of the block (a schedule step)."""
        if self.installed:
            raise RuntimeError("the DualPipeV overlap hooks are already installed")
        self.installed = True
        try:
            yield self
        finally:
            self.disable()
            self.installed = False

    # ------------------------------------------------------------------ one OVERLAP_F_B action
    def enable(self, num_layers: int) -> None:
        """Coordinate the two threads of one action over ``num_layers`` MoE layers (nothing to coordinate for ``num_layers <= 0``)."""
        self._cycle_count = 0
        self._backward_started = False
        self._seen = {"forward": 0, "backward": 0}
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

    def _wait(self) -> None:
        if not self._enabled:
            return
        try:
            self._barrier.wait()
        except threading.BrokenBarrierError:
            pass  # the coordination ended (the smaller stage has no more layers) or the other thread failed

    # ------------------------------------------------------------------ the two sides of a hook
    def _note(self, role: str, hook: str) -> None:
        if self.perturb is not None and self._enabled:
            index = self._seen[role]
            self._seen[role] = index + 1
            self.perturb(role, hook, index)

    def forward_hook(self, hook: str) -> None:
        if self._enabled and hook == "D":
            # the end of a MoE layer's forward: the last one of the coordinated layers is not paired (nothing follows it)
            self._cycle_count += 1
            if self._cycle_count >= self._num_layers:
                self.disable()
                return
        self._note("forward", hook)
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
        self._note("backward", hook)
        self._wait()


#: the process-wide coordinator (the hooks of the expert-parallel modules and the overlap callback share it)
COORDINATOR = HookCoordinator()


class _SyncHook(torch.autograd.Function):
    """Identity in both directions; each direction meets the other thread at the coordinator's barrier."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, hook: str) -> torch.Tensor:
        ctx.hook = hook
        COORDINATOR.forward_hook(hook)
        # not ``x`` itself: autograd would return a view of it, and FSDP2 warns about a wrapped module that returns a view
        # (the experts are FSDP units); the detached alias shares the storage and the version counter
        return x.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        COORDINATOR.backward_hook(ctx.hook)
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
