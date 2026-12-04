###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Defer the output layer's weight-gradient product to the step's end.

Today, without gradient-accumulation fusion, the output layer's backward computes two
products per micro-batch: the input gradient ``grad_output @ W`` and the weight gradient
``grad_output.T @ input``; the DDP backward hook then adds the weight gradient into
``W.main_grad``. On the last pipeline stage the weight-gradient product is on the step's
path eight times a step.

With ``defer_output_wgrad_compute`` the output layer of the last stage keeps each
micro-batch's two operands (the layer's input and the gradient of its output, by
reference) and returns a placeholder weight gradient, as Megatron's fused path does. When
the schedule starts the stage's gradient reductions (after the last backward's send), the
EXPERT bucket groups' reduces are issued first, then the kept products run, micro-batch by
micro-batch in their original order, each added into ``W.main_grad``, then the dense bucket
groups' reduces (which hold the output weight) are issued.

Nothing on the step's path waits for the device or allocates: each product is written into
one preallocated output and added from it, and the placeholder weight gradient is a view of
one preallocated tensor.

Equality with today's gradient. The same two tensors go through the same call
(``grad_output.T.matmul(input)`` on the 2-D contiguous views) and the same in-place add into
the same accumulator, in the same micro-batch order; nothing else writes ``W.main_grad``
between a micro-batch's backward and the drain (the dense reduce, its scaling and its NaN
check all start after the drain). So the accumulated gradient is BIT-IDENTICAL to today's,
provided the product is a deterministic function of its operands. When only the last k
micro-batches are deferred (``defer_output_wgrad_microbatches: k``) the order is still
today's, because the micro-batches that are not deferred are the first ones. Deferring any
other subset would reorder the additions: the result would then differ by rounding, within
(n - 1) * eps * sum_i |g_i| per element for n micro-batches (eps = 2**-8 for a BFloat16
accumulator): that mode is not offered.

It does not use Megatron's ``defer_embedding_wgrad_compute`` (which needs
``gradient_accumulation_fusion``, refused by this plan's FP8 linear layers) and does not need
the fused weight-gradient kernel.

Nothing in this module runs unless ``patches/parallelism/output_wgrad_deferral_patches.py``
installed it.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

TAG = "[output-wgrad-deferral]"


# ---------------------------------------------------------------------------
# Arithmetic (no Megatron): unit-tested on CPU.
# ---------------------------------------------------------------------------
def as_2d(grad_output: torch.Tensor, layer_input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Megatron's prepare_input_tensors_for_wgrad_compute (core/utils.py:1205-1222)."""
    grad_output = grad_output.contiguous()
    layer_input = layer_input.contiguous()
    if grad_output.dim() == 3:
        grad_output = grad_output.view(grad_output.shape[0] * grad_output.shape[1], grad_output.shape[2])
        layer_input = layer_input.view(layer_input.shape[0] * layer_input.shape[1], layer_input.shape[2])
    return grad_output, layer_input


def weight_gradient(
    grad_output: torch.Tensor, layer_input: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Today's product, as tensor_parallel/layers.py:725 computes it after the 2-D reshape.
    With ``out`` the same product is written into a given tensor instead of a new one."""
    grad_output, layer_input = as_2d(grad_output, layer_input)
    if out is None:
        return grad_output.t().matmul(layer_input)
    return torch.matmul(grad_output.t(), layer_input, out=out)


def first_difference(a: torch.Tensor, b: torch.Tensor) -> Optional[int]:
    """Flat index of the first element whose bits differ, or None."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return 0
    if a.element_size() == 2:
        ia, ib = a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    elif a.element_size() == 4:
        ia, ib = a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    else:
        ia, ib = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    if torch.equal(ia, ib):
        return None
    return int((ia.reshape(-1) != ib.reshape(-1)).nonzero()[0].item())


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

    def __init__(self, ddp, layer, weight, name):
        self.ddp, self.layer, self.weight, self.name = ddp, layer, weight, name
        self.kept: List[Tuple[torch.Tensor, torch.Tensor]] = []  # (grad_output, input), in order
        self.backwards = 0  # backward calls since the last drain
        self.ref: Optional[torch.Tensor] = None  # self-check: today's accumulator, built beside
        self.product: Optional[torch.Tensor] = None  # one preallocated output for the deferred products
        self.placeholder: Optional[torch.Tensor] = None  # one preallocated placeholder weight gradient


class _State:
    def __init__(self):
        self.enabled = False
        self.check_steps = 0
        self.keep_last = 0
        self.step = 1
        self.rank = -1
        self.sites: List[_Site] = []

    def checking(self) -> bool:
        return self.check_steps > 0 and self.step <= self.check_steps


STATE = _State()


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def _rank() -> int:
    if STATE.rank < 0:
        STATE.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return STATE.rank


# ---------------------------------------------------------------------------
# The output layer: same forward, same input gradient, the weight gradient kept for later.
# ---------------------------------------------------------------------------
def _dummy_wgrad(site: _Site, dtype) -> torch.Tensor:
    """A placeholder weight gradient, so the DDP hook on the weight's gradient accumulator runs
    on the main thread (tensor_parallel/layers.py:690-720 does the same for the fused path).
    A fresh VIEW of one preallocated tensor: nothing is allocated, and because the view has no
    other holder the accumulator takes it as the gradient without copying it (a tensor held
    elsewhere would be cloned, 1.1 GiB a micro-batch). The hook drops it at once."""
    if site.placeholder is None or site.placeholder.dtype != dtype:
        site.placeholder = torch.empty(site.weight.shape, dtype=dtype, device=site.weight.device)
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
            grad_input = grad_output.matmul(weight)  # unchanged: tensor_parallel/layers.py:626
            from megatron.core.num_microbatches_calculator import get_num_microbatches

            index = site.backwards
            site.backwards += 1
            defer = should_defer(index, get_num_microbatches(), st.keep_last)
            reference = None
            if st.checking() or not defer:
                reference = weight_gradient(grad_output, layer_input)
            if st.checking():
                if site.ref is None:
                    site.ref = weight.main_grad.detach().clone()
                site.ref.add_(reference)
            if not defer:
                # Today's path for this micro-batch: the hook adds the product into main_grad.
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
            weight is not site.weight
            or not weight.requires_grad
            or not torch.is_grad_enabled()
            or not hasattr(weight, "main_grad")
        ):
            # Evaluation, a frozen or foreign weight: Megatron's own path.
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
    module = ddp.module
    holder = module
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
    site = _Site(ddp, layer, weight, "output_layer.weight")
    site.original_forward_impl = layer._forward_impl
    layer._forward_impl = make_forward_impl(site)
    st.sites.append(site)
    _log(
        f"installed rank={_rank()} weight={tuple(weight.shape)} {weight.dtype} "
        f"defer={'all micro-batches' if st.keep_last <= 0 else 'the last %d' % st.keep_last} "
        f"check_steps={st.check_steps}"
    )


# ---------------------------------------------------------------------------
# The drain and the order of the reduces
# ---------------------------------------------------------------------------
@torch.no_grad()
def drain(site: _Site) -> Optional[str]:
    """Add the kept products into the accumulator, in the micro-batches' own order. Returns
    the description of a difference found by the self-check, or None."""
    st = STATE
    kept, site.kept = site.kept, []
    main_grad = site.weight.main_grad
    if kept and (site.product is None or site.product.dtype != kept[0][1].dtype):
        site.product = torch.empty(site.weight.shape, dtype=kept[0][1].dtype, device=site.weight.device)
    while kept:  # the micro-batches' own order; each pair is released as soon as it is used
        grad_output, layer_input = kept.pop(0)
        main_grad.add_(weight_gradient(grad_output, layer_input, out=site.product))
        del grad_output, layer_input
    mismatch = None
    if st.checking():
        if site.ref is None:
            raise RuntimeError(f"{TAG} self-check: no reference accumulator at the drain")
        where_diff = first_difference(main_grad, site.ref)
        if where_diff is not None:
            diff = (main_grad.float() - site.ref.float()).abs()
            mismatch = (
                f"step={st.step} rank={_rank()} tensor=output_layer.weight.main_grad "
                f"first_differing_element={where_diff} differing={int((diff > 0).sum().item())} of "
                f"{main_grad.numel()} max_abs_difference={float(diff.max().item()):.6g} "
                f"(max |reference| {float(site.ref.float().abs().max().item()):.6g})"
            )
    site.ref = None
    site.backwards = 0
    return mismatch


def _finish_step(mismatches: List[Optional[str]]) -> None:
    STATE.step += 1
    bad = [m for m in mismatches if m]
    if bad:
        raise RuntimeError(f"{TAG} MISMATCH {bad[0]}")


def make_ddp_init(original):
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        install(self)

    return __init__


def make_ddp_start_grad_sync(original):
    def start_grad_sync(self, *unused):
        sites = [s for s in STATE.sites if s.ddp is self]
        if not sites:
            return original(self, *unused)
        # The expert reduces first: they run on the communication stream beside the products.
        for bucket_group in self.expert_parallel_bucket_groups:
            bucket_group.start_grad_sync()
        mismatches = [drain(site) for site in sites]
        for bucket_group in self.bucket_groups:
            bucket_group.start_grad_sync()
        _finish_step(mismatches)

    start_grad_sync._primus_output_wgrad_deferral = True
    return start_grad_sync


def make_group_start_grad_sync(original):
    """Safety net: whoever starts the reduce of the bucket group that holds the output weight,
    the kept products are added first. Reached only if the DDP-level entry was bypassed; the
    gradient is then still complete, but the expert reduce was not issued first."""

    def start_grad_sync(self, *args, **kwargs):
        pending = [s for s in STATE.sites if s.kept and s.weight in self.params]
        if pending:
            _finish_step([drain(site) for site in pending])
        return original(self, *args, **kwargs)

    start_grad_sync._primus_output_wgrad_deferral = True
    return start_grad_sync


def make_ddp_finish_grad_sync(original):
    """A kept product must never outlive its step: the gradient would be reduced without it."""

    def finish_grad_sync(self, *args, **kwargs):
        if any(s.kept for s in STATE.sites if s.ddp is self):
            raise RuntimeError(
                f"{TAG} the stage's gradient reductions are being finished while weight-gradient "
                "products of the output layer are still kept: they were never added. Refusing to go on."
            )
        return original(self, *args, **kwargs)

    return finish_grad_sync
