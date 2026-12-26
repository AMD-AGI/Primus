###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_grad_reduce_fp8``: reduce-scatter the expert gradients as FP8 bytes, summed in FP32.

Off by default; when the option is off nothing here is installed. See
``core/distributed/expert_grad_reduce_fp8.py`` for what it does. Only the expert bucket groups
take the 8-bit path; dense bucket groups, ``finish_grad_sync`` and the optimizer's shard views are
unchanged.

``expert_grad_reduce_fp8_all_buckets`` (tests only, not in the module config): every bucket group
takes the 8-bit path, the dense ones too. On one GPU Megatron puts the experts in the dense buckets
(expert parallel size 1), so this is how a one-GPU run gets the 8-bit rounding into its gradients.
"""

import sys

from primus.core.patches import PatchContext, get_args, get_param, register_patch
from primus.core.utils.cuda_graph_scope import refuse_graphs_beyond_attention
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.ddp.expert_grad_reduce_fp8"
_IMPL = "primus.backends.megatron.core.distributed.expert_grad_reduce_fp8"
_FORMATS = ("e4m3", "e5m2")


def _installed_and_on() -> bool:
    impl = sys.modules.get(_IMPL)
    return impl is not None and bool(impl.STATE.enabled)


def _needs_patch(ctx: PatchContext) -> bool:
    """Run when the option is set, or when an earlier training of this process left it on (it is
    then switched off). A named function: test_defer_embedding_wgrad_patch_wiring reads the
    register_patch call of every patch module that touches start_grad_sync from its source."""
    return bool(get_param(ctx, "expert_grad_reduce_fp8", None)) or _installed_and_on()


def validate_expert_grad_reduce_fp8(args):
    if not getattr(args, "expert_grad_reduce_fp8", False):
        return
    problems = [
        text
        for bad, text in (
            (not getattr(args, "num_experts", None), "a model with experts"),
            (
                (getattr(args, "expert_model_parallel_size", 1) or 1) < 2,
                "expert_model_parallel_size >= 2 (with 1, Megatron keeps the experts in the dense buckets)",
            ),
            (not getattr(args, "use_distributed_optimizer", False), "the distributed optimizer"),
            (getattr(args, "num_distributed_optimizer_instances", 1) != 1, "one optimizer instance"),
            (
                getattr(args, "ddp_reduce_scatter_with_fp32_accumulation", False),
                "no ddp_reduce_scatter_with_fp32_accumulation",
            ),
            (
                getattr(args, "use_megatron_fsdp", False) or getattr(args, "use_torch_fsdp2", False),
                "no FSDP",
            ),
        )
        if bad
    ]
    if problems:
        raise ValueError("expert_grad_reduce_fp8 requires: " + "; ".join(problems) + ".")
    # The FP8 reduce-scatter runs on side streams with persistent slot buffers: not capturable.
    refuse_graphs_beyond_attention(args, "expert_grad_reduce_fp8")
    fmt = getattr(args, "expert_grad_reduce_fp8_format", "e4m3")
    if fmt not in _FORMATS:
        raise ValueError(f"expert_grad_reduce_fp8_format must be one of {_FORMATS}, not {fmt!r}.")
    fold = getattr(args, "expert_grad_reduce_fp8_fold_scale", False)
    if not isinstance(fold, bool):
        raise ValueError(f"expert_grad_reduce_fp8_fold_scale must be true or false, not {fold!r}.")
    block = getattr(args, "expert_grad_reduce_fp8_block", 1024)
    # The fused GPU kernels take a power of two of at least 16; any other block would run the
    # PyTorch reference loop on the GPU, slowly and with host synchronizations.
    if type(block) is not int or block < 16 or block & (block - 1):
        raise ValueError(
            f"expert_grad_reduce_fp8_block must be a power of two of at least 16, not {block!r}."
        )


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    # Inside the other start_grad_sync wrappers, so their checks and drains run first:
    # rccl_sdma_grad_reduce_scatter (60) passes the expert groups this option takes through to
    # here, so with MEGATRON_GRAD_REDUCE_BACKEND=rccl_sdma only the dense groups use the copy
    # engine.
    priority=55,
    condition=_needs_patch,
    description="Reduce-scatter expert gradients as FP8 bytes with per-block FP32 scales, summed in FP32",
)
def patch_expert_grad_reduce_fp8(ctx: PatchContext):
    # A refused configuration must stop the run: run_patches only logs an Exception and goes on,
    # so re-raise it as SystemExit.
    try:
        _install(ctx)
    except Exception as exc:
        if _IMPL in sys.modules:
            sys.modules[_IMPL].STATE.reset(enabled=False)
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc


def _install(ctx: PatchContext):
    args = get_args(ctx)
    validate_expert_grad_reduce_fp8(args)
    if not getattr(args, "expert_grad_reduce_fp8", False):
        if _IMPL in sys.modules:
            sys.modules[_IMPL].STATE.reset(enabled=False)
        return

    from megatron.core.distributed import param_and_grad_buffer as pgb

    from primus.backends.megatron.core.distributed import expert_grad_reduce_fp8 as impl

    fmt = getattr(args, "expert_grad_reduce_fp8_format", "e4m3")
    block = getattr(args, "expert_grad_reduce_fp8_block", 1024)
    all_buckets = bool(getattr(args, "expert_grad_reduce_fp8_all_buckets", False))
    fold_scale = bool(getattr(args, "expert_grad_reduce_fp8_fold_scale", False))
    impl.STATE.reset(enabled=True, fmt=fmt, block=block, all_buckets=all_buckets, fold_scale=fold_scale)
    group_cls = pgb._ParamAndGradBucketGroup
    # A class-level marker: the wrappers installed after this one (priority above 55) hide this
    # one's mark on the method, and a later training of the process must not wrap it again.
    if not group_cls.__dict__.get("_primus_expert_grad_reduce_fp8_patched", False):
        group_cls.start_grad_sync = impl.make_start_grad_sync(group_cls.start_grad_sync)
        group_cls._primus_expert_grad_reduce_fp8_patched = True
    log_rank_0(
        f"Enabled expert FP8 gradient reduce-scatter: format={fmt}, block={block}, fold_scale={fold_scale}"
        + (", ALL bucket groups (tests only)" if all_buckets else "")
    )
