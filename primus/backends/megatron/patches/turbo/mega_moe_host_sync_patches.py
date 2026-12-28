###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Cut MegaMoE host-sync / GPU-idle bubbles on gfx1250 image Turbo.

Two sources from the case-23 gap report (~+3.39 s/iter of non-kernel idle):

1. ``at::native::bitonicSortKVInPlace`` from ``probs.topk`` in ``MegaMoE.forward``.
   Turbo's fused router already computed ``output_topk_indices`` but discarded them.
   ``PRIMUS_MEGA_MOE_SKIP_RE_TOPK=1`` (default) attaches those indices to the routing
   map so MegaMoE can gather weights without a second top-k.

2. ``num_tokens_per_expert_prefix[-1].item()`` in gfx1250
   ``dispatch_prologue_flydsl_kernel`` — a D2H sync every layer that stalls CPU
   lookahead. ``PRIMUS_MEGA_MOE_DISPATCH_NO_D2H=1`` (default) keeps the worst-case
   pool span (same as the bf16 prologue path) so no host wait is needed; live
   tiles stay bounded on device by ``num_tile_blocks``.
"""

from __future__ import annotations

import os

from primus.backends.megatron.patches.turbo.mega_moe_patches import (
    _is_turbo_mega_moe_can_patch,
)
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

# Shared with muse_spark.moe so a map stamped there is also consumed by MegaMoE.
DISPATCH_TOPK_ATTR = "_primus_dispatch_topk"


def _skip_re_topk_enabled() -> bool:
    return os.environ.get("PRIMUS_MEGA_MOE_SKIP_RE_TOPK", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _dispatch_no_d2h_enabled() -> bool:
    return os.environ.get("PRIMUS_MEGA_MOE_DISPATCH_NO_D2H", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _host_sync_patch_enabled(ctx: PatchContext) -> bool:
    return _is_turbo_mega_moe_can_patch(ctx) and (
        _skip_re_topk_enabled() or _dispatch_no_d2h_enabled()
    )


def _patch_fused_router_attach_indices() -> bool:
    """Stamp fused-router top-k indices onto the routing map."""
    try:
        from primus_turbo.pytorch.kernels.moe.fused_moe_router_impl import (
            fused_moe_router_fwd,
        )
        from primus_turbo.pytorch.ops.moe import fused_moe_router as router_mod
    except ImportError as exc:
        warning_rank_0(
            f"[Patch:megatron.turbo.mega_moe_host_sync] fused router unavailable: {exc}"
        )
        return False

    fn_cls = router_mod.FusedGroupTopkRoutingWithAuxScoreFunction
    if getattr(fn_cls, "_primus_attach_topk_indices", False):
        return True

    import torch

    @staticmethod
    def forward(
        ctx,
        logits,
        topk: int,
        groups: int,
        selected_groups: int,
        score_function: str = "sigmoid",
        scaling_factor=1.0,
    ):
        s, e = logits.shape
        if groups is None:
            groups = 1
            selected_groups = 1
        assert (groups & (groups - 1)) == 0
        assert selected_groups <= groups
        assert e % groups == 0, "experts must be divisible by groups"
        if scaling_factor is None:
            scaling_factor = 1.0

        (
            output_scores,
            output_topk_indices,
            raw_topk_logits,
            output_probs,
            output_routing_map,
        ) = fused_moe_router_fwd(
            logits, s, e, groups, topk, selected_groups, score_function, scaling_factor
        )

        ctx.save_for_backward(
            logits,
            output_scores,
            output_topk_indices,
            output_probs,
            raw_topk_logits,
            output_routing_map,
        )
        ctx.logit_shape = logits.shape
        ctx.scaling_factor = scaling_factor
        ctx.score_function = score_function
        routing_map = output_routing_map.bool()
        # MegaMoE / MuseSpark consume (asc, order, weights) or (indices,).
        setattr(routing_map, DISPATCH_TOPK_ATTR, (output_topk_indices,))
        return output_scores, output_probs, routing_map

    fn_cls.forward = forward
    fn_cls._primus_attach_topk_indices = True
    return True


def _patch_dispatch_prologue_no_d2h() -> bool:
    """Replace gfx1250 prologue's `.item()` trim with the worst-case pool span."""
    try:
        import torch
        from primus_turbo.flydsl.mega.gfx1250 import dispatch_prologue_kernel as dpk
    except ImportError as exc:
        warning_rank_0(
            f"[Patch:megatron.turbo.mega_moe_host_sync] gfx1250 prologue unavailable: {exc}"
        )
        return False

    if getattr(dpk, "_primus_dispatch_no_d2h", False):
        return True

    orig = dpk.dispatch_prologue_flydsl_kernel
    BLOCK_M = dpk.BLOCK_M
    DispatchHandle = dpk.DispatchHandle
    get_scratch = dpk.get_dispatch_prologue_scratch
    compiled = dpk._compiled_dispatch_prologue

    def dispatch_prologue_flydsl_kernel(symm, topk_idx, topk_weight):
        if not _dispatch_no_d2h_enabled():
            return orig(symm, topk_idx, topk_weight)
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"topk_idx must be int32 or int64, got {topk_idx.dtype}")
        num_tokens, num_topk = topk_idx.shape
        topk_idx_flat = topk_idx.contiguous().view(-1)
        dev = topk_idx.device
        num_experts = symm.num_experts
        num_experts_per_rank = num_experts // symm.num_ranks
        num_max_pool_tokens = symm.num_max_pool_tokens
        scratch = get_scratch(num_experts, device=dev)

        expert_send_dst_rank = torch.empty(num_experts, dtype=torch.int32, device=dev)
        expert_send_count = torch.empty(num_experts, dtype=torch.int32, device=dev)
        expert_send_offset = torch.empty(num_experts, dtype=torch.int32, device=dev)
        tile_to_expert = torch.empty(num_max_pool_tokens // BLOCK_M, dtype=torch.int32, device=dev)
        dispatched_token_idx = torch.empty(num_tokens * num_topk, dtype=torch.int32, device=dev)
        num_tokens_per_expert = torch.empty(num_experts_per_rank, dtype=torch.int64, device=dev)
        num_tokens_per_expert_prefix = torch.empty(
            num_experts_per_rank + 1, dtype=torch.int64, device=dev
        )
        num_tile_blocks = torch.empty(1, dtype=torch.int32, device=dev)
        combine_recv_dst_rank = torch.empty(num_experts, dtype=torch.int32, device=dev)
        combine_recv_start_row = torch.empty(num_experts, dtype=torch.int32, device=dev)
        combine_recv_fold_count = torch.empty(num_experts, dtype=torch.int32, device=dev)
        if topk_weight is not None:
            topk_weight_flat = topk_weight.to(torch.float32).contiguous().view(-1)
        else:
            topk_weight_flat = torch.zeros(
                num_tokens * num_topk, dtype=torch.float32, device=dev
            )

        compiled(
            topk_idx_flat=topk_idx_flat,
            scratch=scratch,
            sym_buffer=symm.get_sym_buffer(),
            expert_send_dst_rank=expert_send_dst_rank,
            expert_send_count=expert_send_count,
            expert_send_offset=expert_send_offset,
            tile_to_expert=tile_to_expert,
            dispatched_token_idx=dispatched_token_idx,
            topk_weight_flat=topk_weight_flat,
            num_tokens_per_expert=num_tokens_per_expert,
            num_tokens_per_expert_prefix=num_tokens_per_expert_prefix,
            num_tile_blocks=num_tile_blocks,
            combine_recv_dst_rank=combine_recv_dst_rank,
            combine_recv_start_row=combine_recv_start_row,
            combine_recv_fold_count=combine_recv_fold_count,
            num_tokens=num_tokens,
            num_topk=num_topk,
            num_experts=num_experts,
            num_ranks=symm.num_ranks,
            rank=symm.rank,
            num_experts_per_rank=num_experts_per_rank,
            block_m=BLOCK_M,
            num_max_pool_tokens=num_max_pool_tokens,
            hidden=symm.hidden,
            num_max_tokens_per_rank=symm.num_max_tokens_per_rank,
            stream=torch.cuda.current_stream(),
        )
        # Worst-case pool (bf16 prologue style): no D2H. Live tiles still use
        # device-side num_tile_blocks / prefix tables.
        rows = num_max_pool_tokens
        handle = DispatchHandle(
            expert_send_dst_rank=expert_send_dst_rank,
            expert_send_count=expert_send_count,
            expert_send_offset=expert_send_offset,
            dispatched_token_idx=dispatched_token_idx,
            tile_to_expert=tile_to_expert,
            num_tokens_per_expert=num_tokens_per_expert,
            num_tokens_per_expert_prefix=num_tokens_per_expert_prefix,
            num_tile_blocks=num_tile_blocks,
            combine_recv_dst_rank=combine_recv_dst_rank,
            combine_recv_start_row=combine_recv_start_row,
            combine_recv_fold_count=combine_recv_fold_count,
            pool_row_to_route=symm.pool_row_to_route[:rows].clone(),
            pool_row_to_recv_token=symm.pool_row_to_recv_token[: rows + BLOCK_M].clone(),
            recv_token_to_pool_rows=symm.recv_token_to_pool_rows.clone(),
        )
        return handle, symm.weight_recv_buf[:rows].clone()

    dpk.dispatch_prologue_flydsl_kernel = dispatch_prologue_flydsl_kernel
    dpk._primus_dispatch_no_d2h = True
    dpk._primus_dispatch_prologue_orig = orig
    return True


@register_patch(
    "megatron.turbo.mega_moe_host_sync",
    backend="megatron",
    phase="before_train",
    description="Skip MegaMoE re-topk bitonicSort and gfx1250 dispatch_prologue .item() D2H",
    condition=_host_sync_patch_enabled,
)
def patch_mega_moe_host_sync(ctx: PatchContext):
    attached = False
    no_d2h = False
    if _skip_re_topk_enabled():
        attached = _patch_fused_router_attach_indices()
    if _dispatch_no_d2h_enabled():
        no_d2h = _patch_dispatch_prologue_no_d2h()
    log_rank_0(
        "[Patch:megatron.turbo.mega_moe_host_sync] "
        f"skip_re_topk={'on' if attached else 'off'} "
        f"dispatch_no_d2h={'on' if no_d2h else 'off'}"
    )
