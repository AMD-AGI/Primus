###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fused_grouped_gemm_delay_wgrad``: the routed experts' fused FP8 wgrad in ``mlp.backward_dw``.

Off by default. With it, on the combined-1F1B path (``overlap_moe_expert_parallel_comm``), the
``mlp`` schedule node's backward runs the fused grouped MLP's dgrad chain only, and the node's
``backward_dw`` (which the layer plan calls right after it, before ``moe_dispatch.backward``) runs
the two wgrad GEMMs and then the experts' DDP grad-ready hooks. See
``core/transformer/deferred_expert_wgrad.py``.

Two pieces:

- ``TransformerLayerNode.backward`` / ``backward_dw`` of the ``mlp`` node arm the experts' deferral
  around the backward and run it at the start of ``backward_dw``, on the node's stream; Megatron's
  ``backward_dw`` then runs as before (a no-op without ``delay_wgrad_compute``).
- ``DistributedDataParallel._make_backward_post_hook``: the hook of an expert weight whose wgrad
  is pending is held and fired by the deferral after the wgrad, with the same arguments.
"""

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.cuda_graph_scope import refuse_graphs_beyond_attention
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.moe.turbo_fused_grouped_gemm_delay_wgrad"
_PATCHED = "_primus_deferred_expert_wgrad"
DEFERRAL_ATTR = "_primus_expert_wgrad_deferral"


def validate_turbo_fused_grouped_gemm_delay_wgrad(args) -> None:
    option = "turbo_fused_grouped_gemm_delay_wgrad"
    if not getattr(args, option, False):
        return
    for required in ("turbo_fused_grouped_gemm", "overlap_moe_expert_parallel_comm"):
        if not getattr(args, required, False):
            raise ValueError(f"{option}=True requires {required}=True.")
    # The fused grouped MLP defers its wgrad only on its FP8 tensorwise (current scaling) op.
    if not getattr(args, "fp8", None) or getattr(args, "fp8_recipe", None) != "tensorwise":
        raise ValueError(
            f"{option}=True requires fp8 with fp8_recipe: tensorwise (the fused FP8 grouped MLP)."
        )
    # These schedules run the layer plan without mlp.backward_dw.
    for refused in ("patch_zero_bubble", "patch_primus_pipeline"):
        if getattr(args, refused, False):
            raise ValueError(f"{option}=True does not support {refused}=True.")
    # The deferral holds DDP hooks and Python state across the node's backward: not capturable.
    refuse_graphs_beyond_attention(args, option)


def _experts_deferral(node):
    if node.name != "mlp":
        return None
    for module in node.bwd_dw_callables or ():
        deferral = getattr(getattr(module, "experts", None), "wgrad_deferral", None)
        if deferral is not None:
            return deferral
    return None


def hold_while_pending(hook, deferral):
    """A DDP grad-ready hook of an expert weight: held while ``deferral`` has a wgrad to run."""

    def held_hook(*args):
        if not deferral.hold_hook(hook, args):
            return hook(*args)

    return held_hook


def wrap_node_backward(original):
    def backward(self, *output_grad):
        deferral = _experts_deferral(self)
        if deferral is None:
            return original(self, *output_grad)
        deferral.armed = True
        try:
            return original(self, *output_grad)
        finally:
            deferral.armed = False

    return backward


def wrap_node_backward_dw(original):
    def backward_dw(self):
        deferral = _experts_deferral(self)
        if deferral is not None and deferral.pending:
            import torch

            # The stream the backward ran on; no event is recorded, so the dispatch-backward on the
            # communication stream waits for the dgrad only.
            with torch.cuda.stream(self.stream):
                deferral.run()
        return original(self)

    return backward_dw


def _install() -> None:
    from megatron.core.distributed.distributed_data_parallel import (
        DistributedDataParallel as DDP,
    )
    from megatron.core.models.common.utils import TransformerLayerNode

    if getattr(TransformerLayerNode, _PATCHED, False):
        return
    original_hook_factory = DDP._make_backward_post_hook

    def _make_backward_post_hook(self, param):
        hook = original_hook_factory(self, param)
        deferral = getattr(param, DEFERRAL_ATTR, None)
        return hook if deferral is None else hold_while_pending(hook, deferral)

    TransformerLayerNode.backward = wrap_node_backward(TransformerLayerNode.backward)
    TransformerLayerNode.backward_dw = wrap_node_backward_dw(TransformerLayerNode.backward_dw)
    DDP._make_backward_post_hook = _make_backward_post_hook
    setattr(TransformerLayerNode, _PATCHED, True)


def _is_enabled(ctx: PatchContext) -> bool:
    return bool(getattr(get_args(ctx), "turbo_fused_grouped_gemm_delay_wgrad", False))


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Run the fused FP8 grouped MLP's wgrad GEMMs in the combined-1F1B mlp.backward_dw",
    condition=_is_enabled,
)
def patch_turbo_fused_grouped_gemm_delay_wgrad(ctx: PatchContext) -> None:
    # A refused configuration must stop the run: run_patches only logs an Exception and goes on,
    # so re-raise it as SystemExit.
    try:
        validate_turbo_fused_grouped_gemm_delay_wgrad(get_args(ctx))
        _install()
    except Exception as exc:
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc
    log_rank_0(f"[Patch:{_PATCH_KEY}] expert wgrad GEMMs run in the mlp node's backward_dw")
