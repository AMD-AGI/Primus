###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Add the gradients of several micro-batches, or of many small parameters, into ``main_grad`` in one pass.

Opt-in: ``grad_accum_group: K`` (0 or 1 = off, the default; capped at 8) and / or
``grad_accum_batch_small: true`` (off by default); with K, ``grad_accum_first_write: true`` (off by default).

``grad_accum_batch_small``: the hook also holds the gradient of a small parameter (norm weights,
residual gates: at most ``MAX_SMALL`` elements, BF16 or FP32 gradient), and every small
parameter that is due (each micro-batch without K; the K-th or last one with it) is added with
one launch per dtype pair (``flush_many``) at the end of the backward pass (an autograd final
callback) or before a bucket starts its reduction (``_ParamAndGradBucketGroup.start_grad_sync``,
which ``register_grad_ready`` calls inside Megatron's hook under ``overlap_grad_reduce``),
whichever comes first. Its memory cost is nil (the held tensors are a few KB); outside a backward
pass (no final callback to queue) the gradient is added at once.

Megatron DDP's backward hook runs ``param.main_grad.add_(param.grad)`` for every parameter in
every micro-batch. With this patch the hook keeps ``param.grad`` of up to K-1 micro-batches
and, at the K-th, adds them all with one kernel (``core/fusions/grouped_grad_accum.py``): the
same additions, each rounded to the buffer's dtype, in the same order, so ``main_grad`` is
bit-identical. Whatever is still held is added before anything reads the buffer:
``start_grad_sync``, ``finish_grad_sync`` and ``scale_gradients`` flush first, and under
``overlap_grad_reduce`` the hook adds the held gradients together with the current one in the
last micro-batch (``is_last_microbatch``), before Megatron's hook registers the parameter for
its bucket's reduction.

What stays as it is: the gradient buffer, its zeroing, every addition and its rounding, the
reduction across ranks. The step's micro-batch count and the rank count do not matter: a
group is whatever arrived when the K-th gradient, the last micro-batch or a flush comes.

Cost, and the reason this is opt-in: up to K-1 extra gradient tensors per parameter (one BF16
copy of the rank's parameters per held micro-batch) stay alive across the following
micro-batches.

Only the addition is taken over, and only in the hook's plain case: a gradient in
``param.grad`` that is not already in ``main_grad`` (``grad_added_to_main_grad``, as under
``gradient_accumulation_fusion``: those parameters never reach this path), no CUDA graph
capture, a layout the kernel covers. Megatron's hook still runs for everything else it does
(its asserts, ``param.grad = None``, ``register_grad_ready``): it is called with
``grad_added_to_main_grad`` set for the duration of the call, which is Megatron's own way of
saying "do not add this one". Every other case flushes the parameter's held gradients and
runs Megatron's hook unchanged.

``grad_accum_first_write`` (with K, under Primus-Turbo's gradient-buffer ownership contract,
``PRIMUS_TURBO_GRAD_OWNERSHIP=1``): the step's first pass over a parameter of at least 2**20 elements
stores its sum instead of adding it to ``main_grad``, and the ownership patch leaves that slice
uncleared from the next step on: no clear and no read of the buffer for it, the same bits
(``core/fusions/grad_first_write.py``, ``grouped_grad_accum.py``). The hook sees every micro-batch of a
parameter, so a slice that got any addition this hook does not make (a fused writer's, or Megatron's
``add_``) is added to for the rest of the step, and a slice left uncleared is cleared before such an
addition. A fused writer outside Primus that only adds, on a parameter whose gradient came through
this hook in the step before, is caught by the ownership patch's check before the reduction (an
error, not a wrong gradient), and so is a parameter that gets no gradient in a step after one in
which it got one: the reason this stays opt-in.

A held gradient is autograd's tensor, not a copy. A Function that returns a reused buffer as a
weight gradient would overwrite a held one, so the hook raises when a new gradient shares its
storage address with a held one.
"""

import torch

from primus.backends.megatron.core.fusions import grad_first_write
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_PATCH_KEY = "megatron.ddp.grouped_grad_accum"
_PENDING = "_primus_pending_grads"
_warned_drop = []
# Small parameters whose held gradients go in at the next flush (grad_accum_batch_small), in
# arrival order, and whether that flush is queued at the end of the running backward pass.
_due = {}
_callback_queued = [False]


def group_size(args) -> int:
    try:
        k = int(getattr(args, "grad_accum_group", 0) or 0)
    except (TypeError, ValueError):
        return 0
    return k if k >= 2 else 0


def batch_small(args) -> bool:
    return bool(getattr(args, "grad_accum_batch_small", False))


def first_write(args) -> bool:
    return bool(getattr(args, "grad_accum_first_write", False))


def _other_write(param, grad) -> None:
    """``param.main_grad`` gets an addition this hook does not make: a fused writer's, already in
    (``grad_added_to_main_grad``), or Megatron's ``add_``, which follows. For ``grad_accum_first_write``: a
    slice the ownership patch left uncleared is cleared before Megatron's ``add_``, and no later pass of
    this step replaces the slice. Behind a fused writer nothing is cleared, also where Megatron adds as well
    (a shared weight, ``zero_out_wgrad``): its addition is in the slice already."""
    main = getattr(param, "main_grad", None)
    if grad is None or main is None or not grad_first_write.enabled():
        return
    if not param.grad_added_to_main_grad:
        grad_first_write.clear_if_left(main)
    grad_first_write.note_added(main)


def flush_due() -> None:
    """Add the held gradients of every due small parameter, one launch per dtype pair."""
    if not _due:
        return
    from primus.backends.megatron.core.fusions.grouped_grad_accum import flush_many

    params = list(_due)
    _due.clear()
    flush_many(params)


def _end_of_backward() -> None:
    _callback_queued[0] = False
    flush_due()


def _mark_due(param) -> bool:
    """Add ``param``'s held gradients at the end of the running backward pass (or at an earlier
    flush); False outside a backward pass."""
    if not _callback_queued[0]:
        try:
            torch.autograd.Variable._execution_engine.queue_callback(_end_of_backward)
        except RuntimeError:  # no backward pass running
            return False
        _callback_queued[0] = True
    _due[param] = None
    return True


def flush_pending(ddp) -> None:
    """Add every held gradient into its ``main_grad``, in micro-batch order."""
    flush_due()
    pending = getattr(ddp, _PENDING, None)
    if not pending or not any(pending.values()):
        return
    from primus.backends.megatron.core.fusions.grouped_grad_accum import flush_many

    flush_many(pending)


def drop_pending(ddp) -> None:
    """Forget held gradients (the buffer is about to be zeroed)."""
    _due.clear()
    _callback_queued[0] = False
    pending = getattr(ddp, _PENDING, None)
    if not pending:
        return
    if any(pending.values()) and not _warned_drop:
        _warned_drop.append(True)
        warning_rank_0(
            f"[Patch:{_PATCH_KEY}] the gradient buffer is zeroed while gradients are still held "
            "(a step that never reduced them); dropping them, as the zeroing drops their sums"
        )
    for held in pending.values():
        held.clear()


def make_hook_factory(original_factory, group: int, is_graph_capturing, small: bool = False):
    """``DistributedDataParallel._make_backward_post_hook`` whose hooks hold up to ``group - 1``
    gradients per parameter, and with ``small`` the gradients of small parameters until the next
    flush."""

    def _make_backward_post_hook(self, param: torch.nn.Parameter):
        original_hook = original_factory(self, param)

        def hook(*unused):
            pending = self.__dict__.setdefault(_PENDING, {})
            held = pending.get(param)
            grad = param.grad
            # Eligibility before any work: the case in which Megatron's hook adds param.grad.
            plain = (
                grad is not None
                and not is_graph_capturing()
                and param in self.param_to_bucket_group
                and not param.grad_added_to_main_grad
                and not getattr(param, "zero_out_wgrad", False)
            )
            if not plain and not held:
                _other_write(param, grad)
                return original_hook(*unused)
            # Imported here: only a run with the switch on needs Triton.
            from primus.backends.megatron.core.fusions.grouped_grad_accum import (
                HELD,
                MAX_GRADS,
                accumulate_,
                can_batch,
                can_fuse,
                flush_held,
            )

            new = grad.data if plain else None
            batched = plain and small and can_batch(param.main_grad, (held or []) + [new])
            if not batched and not (plain and group >= 2 and can_fuse(param.main_grad, new)):
                # this addition goes Megatron's way: the held ones come first (behind a fused
                # writer's addition of this micro-batch, which they must not replace)
                if not plain:
                    _other_write(param, grad)
                flush_held(param)
                if plain:
                    _other_write(param, grad)
                return original_hook(*unused)
            if held is None:
                held = pending[param] = []
                setattr(param, HELD, held)
            if any(g.data_ptr() == new.data_ptr() for g in held):
                raise RuntimeError(
                    f"[Patch:{_PATCH_KEY}] a gradient of shape {tuple(new.shape)} arrived in the storage "
                    "of one still held from an earlier micro-batch: some autograd Function reuses its "
                    "weight-gradient buffer, which this patch cannot hold. Set grad_accum_group: 0 and "
                    "grad_accum_batch_small: false."
                )
            held.append(new)
            # Under overlap_grad_reduce the bucket's reduction may start inside Megatron's hook
            # in the last micro-batch (register_grad_ready), so nothing may stay held past it.
            # Without it the reduction starts in start_grad_sync / finish_grad_sync, which flush.
            last = (
                self.ddp_config.overlap_grad_reduce and self.param_to_bucket_group[param].is_last_microbatch
            )
            if batched:
                # due: added with the other small parameters at the end of the backward pass, or
                # before Megatron's hook below starts the bucket's reduction (start_grad_sync flushes)
                if (len(held) >= max(group, 1) or last or len(held) >= MAX_GRADS) and not _mark_due(param):
                    flush_held(param)
            elif len(held) >= group or last:
                accumulate_(param.main_grad, held)
                held.clear()
            # The rest of Megatron's hook (asserts, param.grad = None, register_grad_ready), with
            # its addition switched off the way Megatron switches it off.
            param.grad_added_to_main_grad = True
            try:
                return original_hook(*unused)
            finally:
                param.grad_added_to_main_grad = False

        return hook

    return _make_backward_post_hook


def _flush_first(original):
    def method(self, *args, **kwargs):
        flush_pending(self)
        return original(self, *args, **kwargs)

    method.__name__ = getattr(original, "__name__", "method")
    method.__doc__ = getattr(original, "__doc__", None)
    return method


# A named function, not a lambda: test_defer_embedding_wgrad_patch_wiring reads the
# register_patch call of every patch module that touches start_grad_sync from its source,
# where the keyword values have to be literals or module-level names.
def _is_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return group_size(args) >= 2 or batch_small(args)


def _flush_due_first(original):
    def method(self, *args, **kwargs):
        flush_due()
        return original(self, *args, **kwargs)

    method.__name__ = getattr(original, "__name__", "method")
    method.__doc__ = getattr(original, "__doc__", None)
    return method


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description=(
        "Accumulate K micro-batch gradients (grad_accum_group) and / or small parameters' gradients "
        "(grad_accum_batch_small) into main_grad in one pass"
    ),
    condition=_is_enabled,
    # The bucket's start_grad_sync flush: outside rccl_sdma_grad_reduce_scatter (60) and
    # grad_buffer_ownership (70), which reduce / validate the bucket; inside
    # defer_embedding_wgrad (80), whose drain is independent.
    priority=75,
)
def patch_grouped_grad_accum(ctx: PatchContext) -> None:
    from megatron.core.distributed.distributed_data_parallel import (
        DistributedDataParallel as DDP,
    )
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
    from megatron.core.transformer.cuda_graphs import is_graph_capturing

    from primus.backends.megatron.core.fusions.grouped_grad_accum import (
        MAX_GRADS,
        MAX_SMALL,
    )

    if getattr(DDP, "_primus_grouped_grad_accum", False):
        return
    args = get_args(ctx)
    group = min(group_size(args), MAX_GRADS)
    small = batch_small(args)
    original_zero = DDP.zero_grad_buffer

    def zero_grad_buffer(self, *args, **kwargs):
        drop_pending(self)
        return original_zero(self, *args, **kwargs)

    DDP._make_backward_post_hook = make_hook_factory(
        DDP._make_backward_post_hook, group, is_graph_capturing, small=small
    )
    DDP.start_grad_sync = _flush_first(DDP.start_grad_sync)
    DDP.finish_grad_sync = _flush_first(DDP.finish_grad_sync)
    DDP.scale_gradients = _flush_first(DDP.scale_gradients)
    DDP.zero_grad_buffer = zero_grad_buffer
    if small:
        _ParamAndGradBucketGroup.start_grad_sync = _flush_due_first(_ParamAndGradBucketGroup.start_grad_sync)
    DDP._primus_grouped_grad_accum = True
    if group:
        log_rank_0(
            f"[Patch:{_PATCH_KEY}] main_grad accumulation grouped over {group} micro-batches "
            f"(holds up to {group - 1} extra gradients per parameter)"
        )
    if small:
        log_rank_0(
            f"[Patch:{_PATCH_KEY}] gradients of parameters of up to {MAX_SMALL} elements added into "
            "main_grad with one launch per backward pass"
        )
    if group and first_write(args):
        from primus.backends.megatron.core.fusions.grouped_grad_accum import (
            FIRST_WRITE_MIN,
        )

        if grad_first_write.enable():
            log_rank_0(
                f"[Patch:{_PATCH_KEY}] the step's first pass over a parameter of at least {FIRST_WRITE_MIN} "
                "elements replaces main_grad where the gradient-buffer ownership patch runs "
                "(PRIMUS_TURBO_GRAD_OWNERSHIP=1)"
            )
        else:
            warning_rank_0(
                f"[Patch:{_PATCH_KEY}] grad_accum_first_write needs a Primus-Turbo whose gradient-buffer "
                "ownership log has first-write producers; every pass adds"
            )
