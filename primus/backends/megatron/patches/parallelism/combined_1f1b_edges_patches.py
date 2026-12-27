###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``combined_1f1b_head_prefix_layers`` and ``combined_1f1b_tail_defer_wgrad``: the PP1 combined-1F1B
schedule with packed edges (``core/pipeline_parallel/combined_1f1b_edges.py``).

Replaces ``combined_1f1b_schedule_for_no_pipelining`` where ``forward_backward_no_pipelining`` calls
it (``megatron.core.pipeline_parallel.schedules``). Both options off: the patch does not apply.
"""

from functools import partial

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.cuda_graph_scope import refuse_graphs_beyond_attention
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.pp.combined_1f1b_edges"
HEAD = "combined_1f1b_head_prefix_layers"
TAIL = "combined_1f1b_tail_defer_wgrad"


def tail_layers(value):
    """``combined_1f1b_tail_defer_wgrad`` as a layer count: 0 off, None all layers."""
    if value is True:
        return None
    if value is False or value is None:
        return 0
    return value


def validate_combined_1f1b_edges(args) -> None:
    head = getattr(args, HEAD, 0) or 0
    tail = getattr(args, TAIL, False)
    if not head and not tail:
        return
    if type(head) is not int or head < 0 or head >= args.num_layers:
        raise ValueError(f"{HEAD} must be an integer in [0, num_layers); got {head!r}.")
    if not (type(tail) is bool or (type(tail) is int and 0 <= tail <= args.num_layers)):
        raise ValueError(f"{TAIL} must be true, false or a layer count in [0, num_layers]; got {tail!r}.")
    if not getattr(args, "overlap_moe_expert_parallel_comm", False):
        raise ValueError(f"{HEAD}/{TAIL} require overlap_moe_expert_parallel_comm=True.")
    if args.pipeline_model_parallel_size != 1:
        raise ValueError(f"{HEAD}/{TAIL} apply to the PP1 combined-1F1B schedule only.")
    if tail and not (
        getattr(args, "turbo_fused_grouped_gemm_delay_wgrad", False)
        or getattr(args, "delay_wgrad_compute", False)
    ):
        raise ValueError(
            f"{TAIL} needs a deferred expert wgrad: turbo_fused_grouped_gemm_delay_wgrad or delay_wgrad_compute."
        )
    if args.hidden_dropout or args.attention_dropout:
        raise ValueError(
            f"{HEAD}/{TAIL} reorder the layer passes, so they need hidden/attention dropout of 0."
        )
    if getattr(args, "fp8", None) and str(getattr(args, "fp8_recipe", None)).endswith("delayed"):
        raise ValueError(
            f"{HEAD}/{TAIL} do not support the delayed FP8 recipe (its amax history follows the forward order)."
        )
    if getattr(args, "moe_input_jitter_eps", None):
        raise ValueError(f"{HEAD}/{TAIL} need moe_input_jitter_eps unset (its RNG draws would change order).")
    # transformer_engine graphs capture the layers in the default schedule's order; local graphs
    # beyond attention would capture the held wgrad and the reordered passes.
    refuse_graphs_beyond_attention(args, f"{HEAD}/{TAIL}")
    for refused in (
        "use_megatron_fsdp",
        "use_torch_fsdp2",
        "fine_grained_activation_offloading",
        "moe_paged_stash",
        "patch_zero_bubble",
        "patch_primus_pipeline",
    ):
        if getattr(args, refused, False):
            raise ValueError(f"{HEAD}/{TAIL} do not support {refused}=True.")


_ORIGINAL = []  # Megatron's schedule, kept by the first install so a later training can switch back


def install(head_layers: int, tail_value) -> None:
    from megatron.core.pipeline_parallel import schedules

    from primus.backends.megatron.core.pipeline_parallel.combined_1f1b_edges import (
        combined_1f1b_edges_schedule,
    )

    if not _ORIGINAL:
        _ORIGINAL.append(schedules.combined_1f1b_schedule_for_no_pipelining)
    schedules.combined_1f1b_schedule_for_no_pipelining = partial(
        combined_1f1b_edges_schedule, head_layers=head_layers, tail_layers=tail_layers(tail_value)
    )


def uninstall() -> None:
    """Megatron's schedule again (a later training in the process with both options off)."""
    if _ORIGINAL:
        from megatron.core.pipeline_parallel import schedules

        schedules.combined_1f1b_schedule_for_no_pipelining = _ORIGINAL.pop()


def _is_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return bool(getattr(args, HEAD, 0) or getattr(args, TAIL, False))


def _needs_patch(ctx: PatchContext) -> bool:
    return _is_enabled(ctx) or bool(_ORIGINAL)


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="PP1 combined 1F1B: micro-batch 1's first layers in the head, held expert wgrads in the tail",
    condition=_needs_patch,
)
def patch_combined_1f1b_edges(ctx: PatchContext) -> None:
    if not _is_enabled(ctx):
        uninstall()
        log_rank_0(f"[Patch:{_PATCH_KEY}] off: Megatron's combined 1F1B schedule restored")
        return
    args = get_args(ctx)
    # A refused configuration must stop the run: run_patches only logs an Exception and goes on,
    # so re-raise it as SystemExit.
    try:
        validate_combined_1f1b_edges(args)
        install(getattr(args, HEAD, 0) or 0, getattr(args, TAIL, False))
    except Exception as exc:
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc
    log_rank_0(
        f"[Patch:{_PATCH_KEY}] head prefix layers={getattr(args, HEAD, 0)}, tail defer wgrad={getattr(args, TAIL, False)}"
    )
