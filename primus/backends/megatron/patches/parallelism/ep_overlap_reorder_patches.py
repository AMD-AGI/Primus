# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""The a2a overlap schedule (``overlap_moe_expert_parallel_comm``) with the backward's post-process launched
after the forward's first dispatch.

Megatron's ``TransformerModelChunkSchedulePlan.run`` launches the backward micro-batch's post-process (output
layer and loss backward) before the forward micro-batch's first layer. Its first pre-dispatch and dispatch then
queue behind it, and so does the host's wait, in the MLP forward, for the dispatch's per-expert counts
(DeepEP with worst-case receive). Here the first layer pair launches the forward's pre-dispatch and dispatch
first, then the post-process backward, then the pair's usual backward and forward stages. Only the launch order
of independent work changes: the results are bit-identical.

The output layer's dgrad (a persistent GEMM with one workgroup per CU) then waits for that dispatch on the
compute stream. Without the wait it starts while the dispatch kernel holds CUs: its workgroups on those CUs start
only when the dispatch ends, and the dispatch, waiting for peers in the same state, ends late. The loss and logit
backward before the dgrad still overlap the dispatch.
"""

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

# event of the forward's first dispatch, set while the backward's post-process runs
_dispatch_done = []


def _wait_for_dispatch(grad):
    if _dispatch_done:
        torch.cuda.current_stream().wait_event(_dispatch_done[0])


def _hook_logits(module, args, output):
    logits = output[0] if isinstance(output, tuple) else output
    if isinstance(logits, torch.Tensor) and logits.requires_grad and not torch.compiler.is_compiling():
        logits.register_hook(_wait_for_dispatch)


def post_process_after_dispatch_event(post_process_backward, comm_stream, event):
    """``post_process_backward`` with ``event`` recorded on ``comm_stream`` (the dispatch just launched there):
    the output layer's dgrad waits for it (``_hook_logits``)."""

    def backward(grad):
        event.record(comm_stream)
        _dispatch_done.append(event)
        try:
            return post_process_backward(grad)
        finally:
            _dispatch_done.clear()

    return backward


def run_post_process_after_dispatch(f_layer, b_layer, b_post_process, f_input, b_grad, is_last_layer_in_bwd):
    """``TransformerLayerSchedulePlan.run`` for both layers, with ``b_post_process`` (the backward's post-process)
    launched after the forward layer's pre-dispatch and dispatch."""
    with f_layer.get_low_precision_context():
        f_input = f_layer.pre_dispatch_computation.forward(f_input)
        f_input = f_layer.moe_dispatch.forward(f_input)

    b_grad = b_post_process(b_grad)
    b_grad = b_layer.mtp_post_process.backward(b_grad)
    b_grad = b_layer.moe_combine.backward(b_grad)
    b_grad = b_layer.mlp.backward(b_grad)
    b_layer.mlp.backward_dw()
    b_grad = b_layer.moe_dispatch.backward(b_grad)

    if b_layer.config.ep_overlap_early_attn_memory_release:
        b_grad = b_layer.pre_dispatch_computation.backward(b_grad)

    with f_layer.get_low_precision_context():
        f_input = f_layer.mlp.forward(f_input)
        f_input = f_layer.moe_combine.forward(f_input)

    if not b_layer.config.ep_overlap_early_attn_memory_release:
        b_grad = b_layer.pre_dispatch_computation.backward(b_grad)

    with f_layer.get_low_precision_context():
        f_input = f_layer.mtp_post_process.forward(f_input)

    if not is_last_layer_in_bwd:
        b_layer.pre_dispatch_computation.backward_dw()

    return f_input, b_grad


@register_patch(
    "megatron.pp.ep_overlap_post_process_after_dispatch",
    backend="megatron",
    phase="before_train",
    description="a2a overlap: launch the backward's post-process after the forward's first dispatch",
    condition=lambda ctx: bool(getattr(get_args(ctx), "overlap_moe_expert_parallel_comm", False)),
)
def patch_ep_overlap_post_process_after_dispatch(ctx: PatchContext):
    from megatron.core.models.common import model_chunk_schedule_plan as plan
    from megatron.core.pipeline_parallel.utils import get_comm_stream

    model_plan = plan.TransformerModelChunkSchedulePlan
    layer_plan = plan.TransformerLayerSchedulePlan
    if getattr(model_plan.run, "_primus_post_process_after_dispatch", False):
        return
    model_run = model_plan.run
    layer_run = layer_plan.run
    dispatch_event = []

    def run(f_schedule_plan, b_schedule_plan, b_grad=None, *args, **kwargs):
        post_process = getattr(b_schedule_plan, "post_process", None) if b_schedule_plan else None
        if (
            not f_schedule_plan
            or post_process is None
            or min(f_schedule_plan.num_layers(), b_schedule_plan.num_layers()) == 0
        ):
            return model_run(f_schedule_plan, b_schedule_plan, b_grad, *args, **kwargs)
        # the model-level run calls post_process.backward before the layers: let the grad through there and
        # run the real one inside the first layer pair
        output_layer = getattr(post_process.model, "output_layer", None)
        if output_layer is not None and not getattr(output_layer, "_primus_dispatch_wait_hook", False):
            output_layer.register_forward_hook(_hook_logits)
            output_layer._primus_dispatch_wait_hook = True
        if not dispatch_event:
            dispatch_event.append(torch.cuda.Event())
        pending = [
            post_process_after_dispatch_event(post_process.backward, get_comm_stream(), dispatch_event[0])
        ]
        post_process.backward = lambda grad: grad

        def first_pair_run(f_layer, b_layer, f_input=None, b_grad=None, is_last_layer_in_bwd=False):
            if pending and f_layer is not None and b_layer is not None:
                return run_post_process_after_dispatch(
                    f_layer, b_layer, pending.pop(), f_input, b_grad, is_last_layer_in_bwd
                )
            return layer_run(
                f_layer, b_layer, f_input=f_input, b_grad=b_grad, is_last_layer_in_bwd=is_last_layer_in_bwd
            )

        layer_plan.run = staticmethod(first_pair_run)
        try:
            output = model_run(f_schedule_plan, b_schedule_plan, b_grad, *args, **kwargs)
        finally:
            layer_plan.run = staticmethod(layer_run)
            del post_process.backward
        assert not pending, "the first layer pair did not run the backward's post-process"
        return output

    run._primus_post_process_after_dispatch = True
    model_plan.run = staticmethod(run)
    log_rank_0(
        "[Patch:megatron.pp.ep_overlap_post_process_after_dispatch] a2a overlap: the backward's post-process "
        "runs after the forward's first dispatch, its output-layer dgrad waits for that dispatch"
    )
