###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Combined-1F1B at PP1 with packed edges: a forward prefix of micro-batch 1 in the head, and the
next-to-last micro-batch's expert wgrads in the last, unpaired backward.

Today (``megatron.core.pipeline_parallel.combined_1f1b.combined_1f1b_schedule_for_no_pipelining``),
for N micro-batches: F0 | (F1,B0) ... (F(N-1),B(N-2)) | B(N-1).

- ``head_layers = k``: F0 runs layer by layer together with the first ``k`` layers of F1 (layer l
  of mb0, then layer l of mb1). The pair (F1,B0) resumes mb1 at layer ``k``.
- ``tail_layers = m``: the pair (F(N-1),B(N-2)) holds the ``mlp`` node's ``backward_dw`` (the
  experts' weight gradient) of the ``m`` layers it runs last (layers ``0 .. m-1``). B(N-1) runs
  each held one right after it issues the layer's combine backward, under ``no_sync`` as in the
  pair, and before its own ``mlp`` backward of that layer.

Every layer pass and every wgrad is the same call on the same inputs; each ``main_grad`` still gets
micro-batch N-2's wgrad before N-1's, and every forward of a module still sees micro-batch 0 first.
So the loss and every ``main_grad`` are those of Megatron's schedule, bit for bit.

The runners below are Megatron's ``TransformerModelChunkSchedulePlan.run``,
``TransformerLayerSchedulePlan.run`` and ``combined_forward_backward_step`` for PP1 (no FSDP, no
P2P callbacks), with the resume point and the held wgrads added.
"""

import contextlib

import torch
from megatron.core.pipeline_parallel.utils import (
    ScheduleNode,
    get_comp_stream,
    set_streams,
)
from megatron.core.utils import get_attr_wrapped_model, nvtx_range_pop, nvtx_range_push


def _run_layer(
    f_layer, b_layer, f_input=None, b_grad=None, is_last_layer_in_bwd=False, hold_dw=False, pending_dw=None
):
    """``TransformerLayerSchedulePlan.run``, with two additions.

    ``hold_dw``: do not run ``b_layer.mlp.backward_dw``; return the node so it can run later.
    ``pending_dw``: a held ``mlp`` node of the same layer (earlier micro-batch), run on the compute
    stream once the combine backward is issued, before this layer's ``mlp`` backward.
    """
    held = None
    if b_layer is not None:
        b_grad = b_layer.mtp_post_process.backward(b_grad)
        b_grad = b_layer.moe_combine.backward(b_grad)
        if pending_dw is not None:
            pending_dw()

    if f_layer is not None:
        with f_layer.get_low_precision_context():
            f_input = f_layer.pre_dispatch_computation.forward(f_input)

    if b_layer is not None:
        b_grad = b_layer.mlp.backward(b_grad)

    if f_layer is not None:
        with f_layer.get_low_precision_context():
            f_input = f_layer.moe_dispatch.forward(f_input)

    if b_layer is not None:
        if hold_dw:
            held = b_layer.mlp
        else:
            b_layer.mlp.backward_dw()
        b_grad = b_layer.moe_dispatch.backward(b_grad)

    if b_layer is not None and b_layer.config.ep_overlap_early_attn_memory_release:
        b_grad = b_layer.pre_dispatch_computation.backward(b_grad)

    if f_layer is not None:
        with f_layer.get_low_precision_context():
            f_input = f_layer.mlp.forward(f_input)

    if f_layer is not None:
        with f_layer.get_low_precision_context():
            f_input = f_layer.moe_combine.forward(f_input)

    if b_layer is not None and not b_layer.config.ep_overlap_early_attn_memory_release:
        b_grad = b_layer.pre_dispatch_computation.backward(b_grad)

    if f_layer is not None:
        with f_layer.get_low_precision_context():
            f_input = f_layer.mtp_post_process.forward(f_input)

    if b_layer is not None and not is_last_layer_in_bwd:
        b_layer.pre_dispatch_computation.backward_dw()

    return f_input, b_grad, held


def _run_chunk(f_plan, b_plan, b_grad=None, f_input=None, f_start=0, hold_below=0, held=None, run_held=None):
    """``TransformerModelChunkSchedulePlan.run`` at PP1.

    ``f_start``/``f_input``: resume ``f_plan``'s forward at layer ``f_start`` from ``f_input``
    (its pre-process and first layers ran in the head).
    ``hold_below``: hold the ``mlp`` wgrad of backward layers with index < ``hold_below`` into
    ``held`` (index -> node). ``run_held(node)``: how a held node from ``held`` runs, at the same
    layer of ``b_plan``.
    """
    if f_plan is not None:
        if f_start > 0:
            # f_input comes from the head's last combine on the communication stream.
            f_plan.wait_current_stream()
        f_plan.record_current_stream()
        if f_start == 0:
            f_input = f_plan.pre_process.forward()

    if b_plan is not None:
        b_plan.record_current_stream()
        assert b_grad is not None
        if b_plan.post_process is not None:
            b_grad = b_plan.post_process.backward(b_grad)

    f_num_layers = f_plan.num_layers() if f_plan is not None else 0
    b_num_layers = b_plan.num_layers() if b_plan is not None else 0
    f_layers = list(range(f_start, f_num_layers))
    overlapped = min(len(f_layers), b_num_layers)

    def backward_args(i):
        index = b_plan.num_layers() - 1  # the layer pop_layer() returns
        pending = held.pop(index, None) if run_held is not None else None
        return (
            dict(
                is_last_layer_in_bwd=(i == b_num_layers - 1),
                hold_dw=index < hold_below,
                pending_dw=None if pending is None else (lambda: run_held(pending)),
            ),
            index,
        )

    b_layer = None
    for i in range(overlapped):
        f_layer = f_plan.get_layer(f_layers[i])
        kwargs, index = backward_args(i)
        b_layer = b_plan.pop_layer()
        nvtx_msg = f"layer_{f_layers[i]}f-layer_{index}b"
        nvtx_range_push(nvtx_msg)
        f_input, b_grad, node = _run_layer(f_layer, b_layer, f_input=f_input, b_grad=b_grad, **kwargs)
        if node is not None:
            held[index] = node
        if i < b_num_layers - 1:
            b_layer.release_state()
        nvtx_range_pop(nvtx_msg)

    for i in range(overlapped, b_num_layers):
        kwargs, index = backward_args(i)
        b_layer = b_plan.pop_layer()
        nvtx_msg = f"layer_{index}b"
        nvtx_range_push(nvtx_msg)
        _, b_grad, node = _run_layer(None, b_layer, b_grad=b_grad, **kwargs)
        if node is not None:
            held[index] = node
        if i < b_num_layers - 1:
            b_layer.release_state()
        nvtx_range_pop(nvtx_msg)

    for i in range(overlapped, len(f_layers)):
        nvtx_msg = f"layer_{f_layers[i]}f"
        nvtx_range_push(nvtx_msg)
        f_input, _, _ = _run_layer(f_plan.get_layer(f_layers[i]), None, f_input=f_input)
        nvtx_range_pop(nvtx_msg)

    if b_num_layers > 0:
        b_layer.pre_dispatch_computation.backward_dw()
        b_layer.release_state()

    if f_plan is not None and f_plan.post_process is not None:
        f_input = f_plan.post_process.forward(f_input)
    if b_plan is not None:
        b_plan.pre_process.backward(b_grad)

    if f_plan is not None:
        f_plan.wait_current_stream()
    if b_plan is not None:
        b_plan.wait_current_stream()
        b_plan.release_state()
    return f_input


def _check_plan(plan):
    """The runners here copy Megatron's chunk and layer runners; a plan with others is refused."""
    from megatron.core.models.common.model_chunk_schedule_plan import (
        TransformerLayerSchedulePlan,
        TransformerModelChunkSchedulePlan,
    )

    assert type(plan).run is TransformerModelChunkSchedulePlan.run, f"{type(plan).__name__} has its own run()"
    for i in range(plan.num_layers()):
        assert (
            type(plan.get_layer(i)).run is TransformerLayerSchedulePlan.run
        ), f"layer {i}: {type(plan.get_layer(i)).__name__} has its own run()"


class _Step:
    """What ``combined_forward_backward_step`` does around the chunk runner, at PP1."""

    def __init__(
        self,
        forward_step_func,
        data_iterator,
        model,
        num_microbatches,
        forward_data_store,
        config,
        collect_non_loss_data,
    ):
        self.forward_step_func = forward_step_func
        self.data_iterator = data_iterator
        self.model = model
        self.num_microbatches = num_microbatches
        self.forward_data_store = forward_data_store
        self.config = config
        self.collect_non_loss_data = collect_non_loss_data

    def autocast(self):
        if self.config.enable_autocast:
            return torch.autocast("cuda", dtype=self.config.autocast_dtype)
        return contextlib.nullcontext()

    def run_context(self):
        """What Megatron's ``combined_forward_backward_step`` enters around the chunk runner: its
        ``with context_manager and outer_fp8_context`` enters the delayed-FP8 context only."""
        from megatron.core.enums import Fp8Recipe
        from megatron.core.fp8_utils import get_fp8_context

        if self.config.fp8 and self.config.fp8_recipe == Fp8Recipe.delayed:
            return get_fp8_context(self.config)
        return contextlib.nullcontext()

    def set_microbatch(self, microbatch):
        from megatron.core.pipeline_parallel.schedules import set_current_microbatch

        set_current_microbatch(self.model, microbatch)

    def start_timer(self):
        # Stopped by forward_step_calc_loss, as in Megatron's schedule.
        if self.config.timers is not None:
            self.config.timers("forward-compute", log_level=2).start()

    def build(self, microbatch, is_first_microbatch):
        """The forward's schedule plan and loss function (the forward preprocess)."""
        if is_first_microbatch and hasattr(self.model, "set_is_first_microbatch"):
            self.model.set_is_first_microbatch()
        self.set_microbatch(microbatch)
        get_attr_wrapped_model(self.model, "set_input_tensor")([None])
        with self.autocast():
            unwrapped = get_attr_wrapped_model(self.model, "build_schedule_plan", return_model_obj=True)
            plan, loss_func = self.forward_step_func(self.data_iterator, unwrapped, return_schedule_plan=True)
        _check_plan(plan)
        return plan, loss_func

    def backward_input(self, b_output_tensor):
        """The backward's plan and the loss gradient; the loss node's inputs to release after."""
        if b_output_tensor is None:
            return None, None, None
        plan = b_output_tensor.schedule_plan
        b_output_tensor.schedule_plan = None
        loss_node = b_output_tensor.loss_func
        b_output_tensor.loss_func = None
        if self.config.grad_scale_func is not None:
            b_output_tensor = self.config.grad_scale_func(b_output_tensor)
        torch.autograd.backward(b_output_tensor, grad_tensors=None)
        grad = loss_node.get_grad()
        release = loss_node.inputs
        loss_node._release_state()
        return plan, grad, release

    def loss(self, plan, loss_func, output_tensor):
        """The forward postprocess: the loss, and the plan and loss node kept for the backward."""
        from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss

        loss_node = ScheduleNode(loss_func, get_comp_stream, plan.event, name="loss_func")
        output_tensor, num_tokens = forward_step_calc_loss(
            self.model,
            output_tensor,
            loss_node.forward,
            self.config,
            None,
            self.collect_non_loss_data,
            self.num_microbatches,
            self.forward_data_store,
        )
        output_tensor.schedule_plan = plan
        output_tensor.loss_func = loss_node
        return output_tensor, num_tokens

    def run(self, f, b_output_tensor, **chunk_kwargs):
        """One call of the chunk runner: forward ``f = (microbatch, plan, loss_func)`` or None,
        backward of ``b_output_tensor`` or None. Returns the forward's output tensor and tokens."""
        from megatron.core.pipeline_parallel.combined_1f1b import (
            _release_tensor_storage,
        )

        b_plan, b_grad, release = self.backward_input(b_output_tensor)
        f_plan = None
        if f is not None:
            microbatch, f_plan, loss_func = f
            self.set_microbatch(microbatch)
        with self.run_context():
            output = _run_chunk(f_plan, b_plan, b_grad=b_grad, **chunk_kwargs)
        _release_tensor_storage(release)
        if f_plan is None:
            return None, None
        return self.loss(f_plan, loss_func, output)


def _head(step, k, check_first_val_step):
    """F0 with the first ``k`` layers of F1 interleaved. Returns mb0's output and tokens, and mb1's
    plan, loss function and hidden state after layer ``k``."""
    step.start_timer()
    plan0, loss0 = step.build(0, check_first_val_step(True))
    plan1, loss1 = step.build(1, check_first_val_step(False))
    with step.run_context():
        x = []
        for microbatch, plan in ((0, plan0), (1, plan1)):
            step.set_microbatch(microbatch)
            plan.record_current_stream()
            x.append(plan.pre_process.forward())
        for layer in range(plan0.num_layers()):
            for microbatch, plan in ((0, plan0), (1, plan1)):
                if microbatch == 1 and layer >= k:
                    continue
                step.set_microbatch(microbatch)
                nvtx_msg = f"layer_{layer}f-mb{microbatch}"
                nvtx_range_push(nvtx_msg)
                x[microbatch], _, _ = _run_layer(plan.get_layer(layer), None, f_input=x[microbatch])
                nvtx_range_pop(nvtx_msg)
        step.set_microbatch(0)
        if plan0.post_process is not None:
            x[0] = plan0.post_process.forward(x[0])
        plan0.wait_current_stream()
    output_tensor, num_tokens = step.loss(plan0, loss0, x[0])
    return output_tensor, num_tokens, (1, plan1, loss1), x[1]


def combined_1f1b_edges_schedule(
    forward_step_func,
    data_iterator,
    model,
    num_microbatches,
    input_tensor,
    output_tensor_grad,
    forward_data_store,
    config,
    collect_non_loss_data,
    first_val_step,
    forward_only,
    no_sync_func,
    total_num_tokens,
    check_first_val_step,
    *,
    head_layers=0,
    tail_layers=0,
):
    """``combined_1f1b_schedule_for_no_pipelining`` with the head prefix and the tail wgrad hold.

    ``tail_layers``: how many of the pair (F(N-1),B(N-2))'s last-run layers hold their ``mlp``
    wgrad; ``None`` = all of them.
    """
    from megatron.core.distributed.fsdp.src.megatron_fsdp.utils import (
        find_megatron_fsdp,
    )

    assert find_megatron_fsdp(model) is None, "combined-1F1B edges do not support Megatron FSDP"
    assert input_tensor is None and output_tensor_grad is None
    set_streams(high_priority=config.high_priority_a2a_comm_stream)
    step = _Step(
        forward_step_func,
        data_iterator,
        model,
        num_microbatches,
        forward_data_store,
        config,
        collect_non_loss_data,
    )
    n = num_microbatches
    head = head_layers if n >= 2 else 0
    hold = (10**9 if tail_layers is None else tail_layers) if n >= 2 else 0

    resume = None
    if head:
        output_tensor, num_tokens, f1, x1 = _head(step, head, check_first_val_step)
        resume = dict(f_start=head, f_input=x1)
    else:
        step.start_timer()
        f0 = step.build(0, check_first_val_step(True))
        output_tensor, num_tokens = step.run((0,) + f0, None)

    held = {}
    with no_sync_func():
        for i in range(n - 1):
            total_num_tokens += num_tokens
            step.start_timer()
            if i == 0 and resume is not None:
                f, kwargs = f1, resume
            else:
                f, kwargs = (i + 1,) + step.build(i + 1, check_first_val_step(False)), {}
            if i == n - 2 and hold:
                kwargs = dict(kwargs, hold_below=hold, held=held)
            output_tensor, num_tokens = step.run(f, output_tensor, **kwargs)
    total_num_tokens += num_tokens

    def run_held(node):
        # As in the pair it was taken from: inside no_sync, so its grad-ready hooks do not count.
        with no_sync_func():
            node.backward_dw()

    step.run(None, output_tensor, held=held, run_held=run_held)
    assert not held, f"held wgrads of layers {sorted(held)} were not run"
    return forward_data_store, total_num_tokens
