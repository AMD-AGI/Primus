###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``defer_output_wgrad_compute``: the last stage's output-layer weight-gradient products run
at the step's end, after the expert gradient reduce has been issued.

Off by default; when the option is off nothing here is installed. See
``core/pipeline_parallel/output_wgrad_deferral.py`` for what it does and why the accumulated
gradient is bit-identical to today's.

``defer_output_wgrad_microbatches: k`` defers only the last k micro-batches (0: all), which
bounds the memory kept (one micro-batch's output gradient is seq x batch x vocab elements).
``defer_output_wgrad_check: N`` (tests only): for the first N steps today's product is also
computed in each backward and accumulated beside; at the drain the two accumulators are
compared bit for bit, and a difference raises.
"""

from primus.core.patches import PatchContext, get_args, get_param, register_patch
from primus.core.utils.module_utils import log_rank_0


def _is_enabled(ctx: PatchContext) -> bool:
    # A named function, not a lambda: test_defer_embedding_wgrad_patch_wiring reads the
    # register_patch call of every patch module that touches start_grad_sync from its source.
    return bool(get_param(ctx, "defer_output_wgrad_compute", False))


def _grad_accum_group(args) -> int:
    try:
        return int(getattr(args, "grad_accum_group", 0) or 0)
    except (TypeError, ValueError):
        return 0


def validate_output_wgrad_deferral(args):
    if not getattr(args, "defer_output_wgrad_compute", False):
        if getattr(args, "defer_output_wgrad_check", 0) or getattr(
            args, "defer_output_wgrad_microbatches", 0
        ):
            raise ValueError(
                "defer_output_wgrad_check and defer_output_wgrad_microbatches need defer_output_wgrad_compute."
            )
        return
    problems = [
        text
        for bad, text in (
            (getattr(args, "pipeline_model_parallel_size", 1) < 2, "at least two pipeline stages"),
            (
                any(
                    getattr(args, name, False)
                    for name in (
                        "virtual_pipeline_model_parallel_size",
                        "num_layers_per_virtual_pipeline_stage",
                        "patch_zero_bubble",
                        "patch_primus_pipeline",
                        "enable_cuda_graph",
                        "external_cuda_graph",
                        "use_megatron_fsdp",
                        "use_torch_fsdp2",
                    )
                )
                or getattr(args, "cuda_graph_impl", "none") != "none",
                "eager, non-interleaved Megatron DDP training",
            ),
            (
                getattr(args, "defer_embedding_wgrad_compute", False),
                "no defer_embedding_wgrad_compute (Megatron's own deferral)",
            ),
            (
                getattr(args, "gradient_accumulation_fusion", False),
                "no gradient_accumulation_fusion (the output layer then accumulates in its backward)",
            ),
            (
                _grad_accum_group(args) >= 2,
                "no grad_accum_group (its held gradients are added in DistributedDataParallel.start_grad_sync, "
                "which this option replaces on the last stage: the expert reduce would start without them)",
            ),
            # sequence_parallel is not tested here: the configured value may be true while Megatron
            # turns it off at tensor parallel size 1; the layer refuses at run time if it is on.
            (getattr(args, "tensor_model_parallel_size", 1) != 1, "tensor parallel size 1"),
            (
                not (
                    getattr(args, "overlap_grad_reduce", False) and getattr(args, "align_grad_reduce", False)
                ),
                "overlap_grad_reduce with align_grad_reduce (the last stage starts its reduces after its "
                "last backward; otherwise the dense reduce starts inside it)",
            ),
            (getattr(args, "fp8_output_proj", False), "a BFloat16 output layer (no fp8_output_proj)"),
            (
                bool(getattr(args, "mtp_num_layers", None)),
                "no multi-token prediction (it reuses the output layer)",
            ),
            (
                not getattr(args, "untie_embeddings_and_output_weights", False),
                "an output weight of its own (untie_embeddings_and_output_weights)",
            ),
        )
        if bad
    ]
    if problems:
        raise ValueError("defer_output_wgrad_compute requires: " + "; ".join(problems) + ".")
    for name in ("defer_output_wgrad_check", "defer_output_wgrad_microbatches"):
        value = getattr(args, name, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")


@register_patch(
    "megatron.pp.output_wgrad_deferral",
    backend="megatron",
    phase="before_train",
    # Wraps start_grad_sync outside the reduce-scatter backends (60, 70) and inside
    # defer_embedding_wgrad_grad_sync (80), which test_defer_embedding_wgrad_patch_wiring requires
    # to stay the outermost; this option excludes defer_embedding_wgrad_compute, so the two
    # wrappers never both act.
    priority=75,
    condition=_is_enabled,
    description="Defer the last stage's output-layer weight-gradient products to the step's end, "
    "after the expert gradient reduce is issued",
)
def patch_output_wgrad_deferral(ctx: PatchContext):
    from megatron.core.distributed.distributed_data_parallel import (
        DistributedDataParallel as DDP,
    )
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup

    from primus.backends.megatron.core.pipeline_parallel import (
        output_wgrad_deferral as impl,
    )

    if getattr(DDP.start_grad_sync, "_primus_output_wgrad_deferral", False):
        return
    validate_output_wgrad_deferral(get_args(ctx))
    impl.STATE.enabled = True
    impl.STATE.check_steps = int(get_param(ctx, "defer_output_wgrad_check", 0) or 0)
    impl.STATE.keep_last = int(get_param(ctx, "defer_output_wgrad_microbatches", 0) or 0)

    DDP.__init__ = impl.make_ddp_init(DDP.__init__)
    DDP.start_grad_sync = impl.make_ddp_start_grad_sync(DDP.start_grad_sync)
    DDP.finish_grad_sync = impl.make_ddp_finish_grad_sync(DDP.finish_grad_sync)
    _ParamAndGradBucketGroup.start_grad_sync = impl.make_group_start_grad_sync(
        _ParamAndGradBucketGroup.start_grad_sync
    )
    log_rank_0(
        "Enabled output-layer weight-gradient deferral: "
        f"micro-batches deferred={'all' if impl.STATE.keep_last <= 0 else 'last %d' % impl.STATE.keep_last}, "
        f"self-check steps={impl.STATE.check_steps}"
    )
