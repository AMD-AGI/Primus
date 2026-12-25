###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Defer the output layer's weight-gradient product to the step's end.

Without gradient-accumulation fusion, the output layer's backward computes two products per
micro-batch: the input gradient ``grad_output @ W`` and the weight gradient
``grad_output.T @ input``; the DDP backward hook then adds the weight gradient into
``W.main_grad``. On the last pipeline stage the weight-gradient product is on the step's
path once per micro-batch.

With ``defer_output_wgrad_compute`` the output layer of the last stage keeps each
micro-batch's two operands (the layer's input and the gradient of its output, by
reference) and returns a placeholder weight gradient, as Megatron's fused path does. When
the schedule starts the stage's gradient reductions (after the last backward's send), the
EXPERT bucket groups' reduces are issued first, then the kept products run, micro-batch by
micro-batch in their original order, each added into ``W.main_grad``, then the dense bucket
groups' reduces (which hold the output weight) are issued.

Nothing on the step's path waits for the device or allocates: each product is written into
one preallocated output and added from it, and the placeholder weight gradient is a view of
one preallocated tensor of zeros.

Memory. Each deferred micro-batch keeps its output gradient and the layer's input until the
step's end: ``sequence x micro-batch size x (vocabulary + hidden)`` elements of the model's
dtype per micro-batch, on the last stage. ``defer_output_wgrad_microbatches: k`` keeps only
the last k micro-batches' (the others take the default path), trading gain for memory. The
bytes kept are logged once, at the first drain.

Equality with the default path's gradient. The same two tensors go through the same call
(``grad_output.T.matmul(input)`` on the 2-D contiguous views) and the same in-place add into
the same accumulator, in the same micro-batch order; nothing else writes ``W.main_grad``
between a micro-batch's backward and the drain (the dense reduce, its scaling and its NaN
check all start after the drain). So the accumulated gradient is BIT-IDENTICAL to the default
path's, provided the product is a deterministic function of its operands. When only the last
k micro-batches are deferred the order is unchanged, because the micro-batches that are not
deferred are the first ones. Deferring any other subset would reorder the additions: the
result would then differ by rounding, within (n - 1) * eps * sum_i |g_i| per element for n
micro-batches (eps = 2**-8 for a BFloat16 accumulator): that mode is not offered.

It does not use Megatron's ``defer_embedding_wgrad_compute`` (which needs
``gradient_accumulation_fusion``, refused by the FP8 linear layers) and does not need the
fused weight-gradient kernel.

Steps. A site's step begins when its DDP's gradient buffers are zeroed and ends at its
drain. Operands still kept when a step begins belong to a backward whose step was abandoned
before its gradient reductions started (a retried or failed step): they are dropped with a
warning, never added into the next step's gradient.

Nothing in this module runs unless ``patches/parallelism/output_wgrad_deferral_patches.py``
installed it, and its wrappers pass straight through while ``STATE.enabled`` is false.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from primus.core.utils.bit_compare import first_difference
from primus.core.utils.module_utils import log_rank_all, warning_rank_all

TAG = "[output-wgrad-deferral]"


# ---------------------------------------------------------------------------
# Arithmetic (no Megatron): unit-tested on CPU.
# ---------------------------------------------------------------------------
def as_2d(grad_output: torch.Tensor, layer_input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The 2-D operands of the weight-gradient product, as Megatron's
    ``prepare_input_tensors_for_wgrad_compute`` forms them."""
    grad_output = grad_output.contiguous()
    layer_input = layer_input.contiguous()
    if grad_output.dim() == 3:
        grad_output = grad_output.view(grad_output.shape[0] * grad_output.shape[1], grad_output.shape[2])
        layer_input = layer_input.view(layer_input.shape[0] * layer_input.shape[1], layer_input.shape[2])
    return grad_output, layer_input


def weight_gradient(
    grad_output: torch.Tensor, layer_input: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """The default path's product, as ``LinearWithGradAccumulationAndAsyncCommunication.backward``
    computes it after the 2-D reshape. With ``out`` the same product is written into a given
    tensor instead of a new one."""
    grad_output, layer_input = as_2d(grad_output, layer_input)
    if out is None:
        return grad_output.t().matmul(layer_input)
    return torch.matmul(grad_output.t(), layer_input, out=out)


def should_defer(microbatch_index: int, num_microbatches: int, keep_last: int) -> bool:
    """Defer every micro-batch (keep_last == 0) or only the last ``keep_last``."""
    if keep_last <= 0 or keep_last >= num_microbatches:
        return True
    return microbatch_index >= num_microbatches - keep_last


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class _Site:
    """One model chunk's output layer on the last stage."""

    def __init__(self, ddp, weight, name):
        self.ddp, self.weight, self.name = ddp, weight, name
        self.kept: List[Tuple[torch.Tensor, torch.Tensor]] = []  # (grad_output, input), in order
        self.backwards = 0  # backward calls since the step began
        self.step = 1  # 1-based index of the step in progress
        self.drained = False  # this step's products have been added
        self.ref: Optional[torch.Tensor] = None  # self-check: the default path's accumulator, built beside
        self.product: Optional[torch.Tensor] = None  # one preallocated output for the deferred products
        self.placeholder: Optional[torch.Tensor] = None  # one preallocated placeholder weight gradient
        self.reported_bytes = False


class _State:
    def __init__(self):
        self.reset()

    def reset(self, enabled: bool = False, check_steps: int = 0, keep_last: int = 0) -> None:
        """Forget every site (a new training in the same process starts clean)."""
        self.enabled = enabled
        self.check_steps = check_steps
        self.keep_last = keep_last
        self.rank = -1
        self.sites: List[_Site] = []

    def checking(self, site: _Site) -> bool:
        """The self-check covers the site's first ``check_steps`` steps."""
        return site.step <= self.check_steps


STATE = _State()


def _rank() -> int:
    if STATE.rank < 0:
        STATE.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return STATE.rank


def begin_step(site: _Site) -> None:
    """A new step for the site: nothing kept, nothing counted. Operands still kept here were
    never added (their step was abandoned before its reductions started): drop them."""
    if site.kept:
        warning_rank_all(
            f"{TAG} rank={_rank()} step={site.step}: {len(site.kept)} kept weight-gradient operand pair(s) "
            "of a backward whose step never started its gradient reductions are dropped."
        )
        site.kept = []
    if site.drained:
        site.step += 1
    site.drained = False
    site.backwards = 0
    site.ref = None


# ---------------------------------------------------------------------------
# The output layer: same forward, same input gradient, the weight gradient kept for later.
# ---------------------------------------------------------------------------
def _dummy_wgrad(site: _Site, dtype) -> torch.Tensor:
    """A placeholder weight gradient, so the DDP hook on the weight's gradient accumulator runs
    on the main thread (Megatron's fused path returns one for the same reason). A fresh VIEW
    of one preallocated tensor of zeros: nothing is allocated per micro-batch, and because the
    view has no other holder the accumulator takes it as the gradient without copying it (a
    tensor held elsewhere would be cloned, a weight-sized copy every micro-batch). The hook
    drops it at once and does not add it (``grad_added_to_main_grad``); it is zeros so that a
    reader of ``.grad`` never sees uninitialised memory."""
    if site.placeholder is None or site.placeholder.dtype != dtype:
        site.placeholder = torch.zeros(site.weight.shape, dtype=dtype, device=site.weight.device)
    return site.placeholder.view(site.placeholder.shape)


def make_function(site: _Site):
    class OutputLinearDeferredWgrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, layer_input, weight):
            ctx.save_for_backward(layer_input, weight)
            return torch.matmul(layer_input, weight.t())

        @staticmethod
        def backward(ctx, grad_output):
            layer_input, weight = ctx.saved_tensors
            st = STATE
            # unchanged: the input gradient of LinearWithGradAccumulationAndAsyncCommunication
            grad_input = grad_output.matmul(weight)
            from megatron.core.num_microbatches_calculator import get_num_microbatches

            if site.drained:
                # A backward after this step's drain: a new step whose gradient buffers were
                # zeroed without this module seeing it.
                begin_step(site)
            index = site.backwards
            site.backwards += 1
            defer = should_defer(index, get_num_microbatches(), st.keep_last)
            checking = st.checking(site)
            reference = None
            if checking or not defer:
                reference = weight_gradient(grad_output, layer_input)
            if checking:
                if site.ref is None:
                    site.ref = weight.main_grad.detach().clone()
                site.ref.add_(reference)
            if not defer:
                # The default path for this micro-batch: the hook adds the product into main_grad.
                return grad_input, reference
            # By reference, detached: the storage is kept, not the micro-batch's autograd graph.
            site.kept.append((grad_output.detach(), layer_input.detach()))
            weight.grad_added_to_main_grad = True
            return grad_input, _dummy_wgrad(site, layer_input.dtype)

    return OutputLinearDeferredWgrad


def make_forward_impl(site: _Site):
    fn = make_function(site)

    def _forward_impl(
        input,
        weight,
        bias=None,
        gradient_accumulation_fusion=False,
        allreduce_dgrad=False,
        sequence_parallel=False,
        grad_output_buffer=None,
        wgrad_deferral_limit=None,
        tp_group=None,
        gtp_remat_size=1,
    ):
        if (
            not STATE.enabled
            or weight is not site.weight
            or not weight.requires_grad
            or not torch.is_grad_enabled()
            or not hasattr(weight, "main_grad")
        ):
            # Switched off, evaluation, a frozen or foreign weight: Megatron's own path.
            return site.original_forward_impl(
                input,
                weight,
                bias=bias,
                gradient_accumulation_fusion=gradient_accumulation_fusion,
                allreduce_dgrad=allreduce_dgrad,
                sequence_parallel=sequence_parallel,
                grad_output_buffer=grad_output_buffer,
                wgrad_deferral_limit=wgrad_deferral_limit,
                tp_group=tp_group,
                gtp_remat_size=gtp_remat_size,
            )
        if (
            bias is not None
            or gradient_accumulation_fusion
            or allreduce_dgrad
            or sequence_parallel
            or grad_output_buffer is not None
            or (gtp_remat_size or 1) > 1
        ):
            raise RuntimeError(
                f"{TAG} {site.name}: the weight gradient is deferred only for a bias-free "
                "output layer without tensor parallelism, sequence parallelism, gradient-accumulation "
                "fusion, Megatron's own deferral or weight rematerialisation."
            )
        return fn.apply(input, weight)

    return _forward_impl


def install(ddp) -> None:
    """After a model chunk's DDP wrapper is built: find its output layer, if it has one."""
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    st = STATE
    holder = ddp.module
    layer = None
    while holder is not None:
        if getattr(holder, "output_layer", None) is not None:
            layer = holder.output_layer
            break
        holder = getattr(holder, "module", None)
    if layer is None:
        # A stage without an output layer (every stage but the last): nothing to do.
        return
    if (
        not isinstance(layer, ColumnParallelLinear)
        or type(layer)._forward_impl is not ColumnParallelLinear._forward_impl
        or getattr(layer, "weight", None) is None
    ):
        raise RuntimeError(
            f"{TAG} the output layer is {type(layer).__name__} (weight "
            f"{'absent' if getattr(layer, 'weight', None) is None else 'present'}); the deferral handles "
            "Megatron's ColumnParallelLinear with its own weight."
        )
    weight = layer.weight
    if weight not in ddp.param_to_bucket_group or any(
        weight in group.params for group in ddp.expert_parallel_bucket_groups
    ):
        raise RuntimeError(f"{TAG} the output weight is not in a dense bucket group of this model chunk.")
    site = _Site(ddp, weight, "output_layer.weight")
    site.original_forward_impl = layer._forward_impl
    layer._forward_impl = make_forward_impl(site)
    st.sites.append(site)
    log_rank_all(
        f"{TAG} installed rank={_rank()} weight={tuple(weight.shape)} {weight.dtype} "
        f"defer={'all micro-batches' if st.keep_last <= 0 else 'the last %d' % st.keep_last} "
        f"check_steps={st.check_steps}"
    )


# ---------------------------------------------------------------------------
# The drain and the order of the reduces
# ---------------------------------------------------------------------------
@torch.no_grad()
def drain(site: _Site) -> Optional[str]:
    """Add the kept products into the accumulator, in the micro-batches' own order, once a
    step. Returns the description of a difference found by the self-check, or None. A second
    call in the same step (the stage's entry after the bucket group's safety net, or the
    reverse) finds nothing kept and does nothing."""
    st = STATE
    if site.drained and not site.kept:
        return None
    kept, site.kept = site.kept, []
    main_grad = site.weight.main_grad
    if kept and not site.reported_bytes:
        # Host arithmetic on shapes: nothing is asked of the device.
        site.reported_bytes = True
        nbytes = sum(t.numel() * t.element_size() for pair in kept for t in pair)
        log_rank_all(
            f"{TAG} rank={_rank()} keeps the operands of {len(kept)} micro-batch(es) until the step's end: "
            f"{nbytes / 2**30:.2f} GiB (defer_output_wgrad_microbatches bounds this)."
        )
    if kept and (site.product is None or site.product.dtype != kept[0][1].dtype):
        site.product = torch.empty(site.weight.shape, dtype=kept[0][1].dtype, device=site.weight.device)
    while kept:  # the micro-batches' own order; each pair is released as soon as it is used
        grad_output, layer_input = kept.pop(0)
        main_grad.add_(weight_gradient(grad_output, layer_input, out=site.product))
        del grad_output, layer_input
    mismatch = None
    if st.checking(site):
        if site.ref is None:
            raise RuntimeError(f"{TAG} self-check: no reference accumulator at the drain")
        where_diff = first_difference(main_grad, site.ref)
        if where_diff is not None:
            diff = (main_grad.float() - site.ref.float()).abs()
            mismatch = (
                f"step={site.step} rank={_rank()} tensor=output_layer.weight.main_grad "
                f"first_differing_element={where_diff} differing={int((diff > 0).sum().item())} of "
                f"{main_grad.numel()} max_abs_difference={float(diff.max().item()):.6g} "
                f"(max |reference| {float(site.ref.float().abs().max().item()):.6g})"
            )
    site.ref = None
    site.drained = True
    return mismatch


def _raise_on_mismatch(mismatches: List[Optional[str]]) -> None:
    bad = [m for m in mismatches if m]
    if bad:
        raise RuntimeError(f"{TAG} MISMATCH {bad[0]}")


def make_ddp_init(original):
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if STATE.enabled:
            install(self)

    __init__._primus_output_wgrad_deferral = True
    return __init__


def make_ddp_zero_grad_buffer(original):
    """The step's beginning for the DDP's sites (Megatron zeroes the gradient buffers at the
    beginning of each training iteration, and of each retry of one)."""

    def zero_grad_buffer(self, *args, **kwargs):
        if STATE.enabled:
            for site in STATE.sites:
                if site.ddp is self:
                    begin_step(site)
        return original(self, *args, **kwargs)

    zero_grad_buffer._primus_output_wgrad_deferral = True
    return zero_grad_buffer


def make_ddp_start_grad_sync(original):
    """On a DDP with an output layer this REPLACES the method instead of wrapping it: the
    wrapped method starts the dense bucket groups' reduces before the expert ones, and the
    order wanted here (expert reduces, the drain, dense reduces) cannot be had by calling it.
    A wrapper of this method installed earlier would therefore not run on that DDP; the
    patch refuses to install over one."""

    def start_grad_sync(self, *unused):
        sites = [s for s in STATE.sites if s.ddp is self] if STATE.enabled else []
        if not sites:
            return original(self, *unused)
        # The expert reduces first: they run on the communication stream beside the products.
        for bucket_group in self.expert_parallel_bucket_groups:
            bucket_group.start_grad_sync()
        mismatches = [drain(site) for site in sites]
        for bucket_group in self.bucket_groups:
            bucket_group.start_grad_sync()
        _raise_on_mismatch(mismatches)
        return None

    start_grad_sync._primus_output_wgrad_deferral = True
    return start_grad_sync


def make_group_start_grad_sync(original):
    """Safety net: whoever starts the reduce of the bucket group that holds the output weight
    (a backward hook in the last micro-batch, ``finish_grad_sync`` when the reduce was not
    started before it), the kept products are added first. Reached only if the DDP-level
    entry did not run first; the gradient is then still complete, but the expert reduce was
    not issued before the products."""

    def start_grad_sync(self, *args, **kwargs):
        if STATE.enabled:
            pending = [s for s in STATE.sites if s.kept and s.weight in self.params]
            if pending:
                _raise_on_mismatch([drain(site) for site in pending])
        return original(self, *args, **kwargs)

    start_grad_sync._primus_output_wgrad_deferral = True
    return start_grad_sync


def make_ddp_finish_grad_sync(original):
    """A kept product must never outlive its step. The wrapped method runs first: if it is
    what starts the dense bucket group's reduce, the safety net above adds the products there.
    Products still kept after it were never added and the gradient was reduced without them."""

    def finish_grad_sync(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if STATE.enabled and any(s.kept for s in STATE.sites if s.ddp is self):
            raise RuntimeError(
                f"{TAG} the stage's gradient reductions have finished while weight-gradient "
                "products of the output layer are still kept: they were never added. Refusing to go on."
            )
        return result

    finish_grad_sync._primus_output_wgrad_deferral = True
    return finish_grad_sync
