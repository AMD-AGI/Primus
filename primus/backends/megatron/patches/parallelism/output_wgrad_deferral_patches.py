###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``defer_output_wgrad_compute``: the last stage's output-layer weight-gradient products run
at the step's end, after the expert gradient reduce has been issued.

Off by default; when the option is off nothing here is installed. See
``core/pipeline_parallel/output_wgrad_deferral.py`` for what it does and why the accumulated
gradient is bit-identical to the default path's.

``defer_output_wgrad_microbatches: k`` defers only the last k micro-batches (0: all), which
bounds the memory kept (each deferred micro-batch keeps seq x micro-batch size x
(vocabulary + hidden) elements until the step's end).
``defer_output_wgrad_check: N`` (tests only): for the first N steps the default path's product
is also computed in each backward and accumulated beside; at the drain the two accumulators
are compared bit for bit, and a difference raises.
"""

import os
import sys

from primus.core.patches import PatchContext, get_args, get_param, register_patch
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.pp.output_wgrad_deferral"
_IMPL = "primus.backends.megatron.core.pipeline_parallel.output_wgrad_deferral"
_OPTIONS = ("defer_output_wgrad_compute", "defer_output_wgrad_check", "defer_output_wgrad_microbatches")


def _installed_and_on() -> bool:
    impl = sys.modules.get(_IMPL)
    return impl is not None and bool(impl.STATE.enabled)


def _needs_patch(ctx: PatchContext) -> bool:
    """Run when the option or one of its side options is set (a side option without the option is
    refused, not ignored), or when an earlier training of this process left the deferral on (it is
    then switched off). A named function, not a lambda: test_defer_embedding_wgrad_patch_wiring
    reads the register_patch call of every patch module that touches start_grad_sync from its
    source."""
    return any(get_param(ctx, name, None) for name in _OPTIONS) or _installed_and_on()


def is_megatron_method(method, cls, name: str) -> bool:
    """Whether ``method`` is ``cls``'s own ``name``, with no wrapper around it."""
    return (
        getattr(method, "__wrapped__", None) is None
        and getattr(method, "__qualname__", "") == f"{cls.__qualname__}.{name}"
        and getattr(method, "__module__", "") == cls.__module__
    )


def _fused_linear_ce(args) -> bool:
    """The chunked linear + cross-entropy (fused_linear_ce_patches), by its option or its variable."""
    return (
        bool(getattr(args, "enable_fused_linear_ce", False)) or os.environ.get("FUSED_LINEAR_CE", "0") == "1"
    )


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
            ((getattr(args, "pipeline_model_parallel_size", 1) or 1) < 2, "at least two pipeline stages"),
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
                _grad_accum_group(args) >= 2 or bool(getattr(args, "grad_accum_batch_small", False)),
                "no grad_accum_group or grad_accum_batch_small (its held gradients are added in DistributedDataParallel.start_grad_sync, "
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
                _fused_linear_ce(args),
                "no fused linear cross-entropy (enable_fused_linear_ce / FUSED_LINEAR_CE=1: it computes the "
                "output projection itself, without the output layer's forward, so nothing would be deferred)",
            ),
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
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    # Wraps start_grad_sync outside the reduce-scatter backends (60, 70) and inside
    # defer_embedding_wgrad_grad_sync (80), which test_defer_embedding_wgrad_patch_wiring requires
    # to stay the outermost; this option excludes defer_embedding_wgrad_compute, so the two
    # wrappers never both act.
    priority=75,
    condition=_needs_patch,
    description="Defer the last stage's output-layer weight-gradient products to the step's end, "
    "after the expert gradient reduce is issued",
)
def patch_output_wgrad_deferral(ctx: PatchContext):
    # ``run_patches`` logs an exception raised by a patch and goes on (the runtime calls it
    # without stop_on_error), so a refused configuration would train anyway, without the option
    # or with what an earlier training of this process left installed. A refusal must stop the
    # run: like mla_rope_qk_norm_patches and qk_clip_hybrid_patches, escalate to ``SystemExit``,
    # a ``BaseException`` that ``run_patches`` does not catch. The same validation also runs
    # from ``validate_args_on_rocm``, where an exception propagates by itself.
    try:
        _install_output_wgrad_deferral(ctx)
    except Exception as exc:
        if _IMPL in sys.modules:
            sys.modules[_IMPL].STATE.reset(enabled=False)
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc


def _install_output_wgrad_deferral(ctx: PatchContext):
    args = get_args(ctx)
    # Always, before anything else: also on a second training in one process, and for a side
    # option set without the option.
    validate_output_wgrad_deferral(args)
    if not getattr(args, "defer_output_wgrad_compute", False):
        # Off in this training but installed by an earlier one of this process: the wrappers
        # stay and pass straight through.
        if _IMPL in sys.modules:
            sys.modules[_IMPL].STATE.reset(enabled=False)
        return

    from megatron.core.distributed.distributed_data_parallel import (
        DistributedDataParallel as DDP,
    )
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup

    from primus.backends.megatron.core.pipeline_parallel import (
        output_wgrad_deferral as impl,
    )

    installed = getattr(DDP.start_grad_sync, "_primus_output_wgrad_deferral", False)
    if not installed and not is_megatron_method(DDP.start_grad_sync, DDP, "start_grad_sync"):
        # On the last stage the method is replaced, not wrapped (the reduces' order cannot be
        # had by calling it), so a wrapper already around it would silently not run there.
        raise ValueError(
            "defer_output_wgrad_compute: DistributedDataParallel.start_grad_sync is already wrapped by "
            f"{getattr(DDP.start_grad_sync, '__module__', '?')}.{getattr(DDP.start_grad_sync, '__qualname__', '?')}; "
            "this option replaces that method on the last pipeline stage and the wrapper would not run there."
        )
    # A new training starts clean: no site of an earlier model, its own options.
    impl.STATE.reset(
        enabled=True,
        check_steps=int(get_param(ctx, "defer_output_wgrad_check", 0) or 0),
        keep_last=int(get_param(ctx, "defer_output_wgrad_microbatches", 0) or 0),
    )
    if not installed:
        DDP.__init__ = impl.make_ddp_init(DDP.__init__)
        DDP.zero_grad_buffer = impl.make_ddp_zero_grad_buffer(DDP.zero_grad_buffer)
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
