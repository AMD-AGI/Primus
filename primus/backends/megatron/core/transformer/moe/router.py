###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Tuple

import os as _os

import torch
from megatron.core.transformer.moe.moe_utils import apply_router_token_dropping
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training import get_args

from primus.backends.megatron.core.extensions.logits_processor import fused_softcap


class PrimusTopKRouter(TopKRouter):
    """Balanced route each token to the top-k experts."""

    def __init__(self, config: TransformerConfig, *args, **kwargs) -> None:
        super().__init__(config=config, *args, **kwargs)

    def fused_router_and_auxiliary_loss(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            import primus_turbo.pytorch as pt
        except ImportError as e:
            raise ImportError("Failed to import 'primus_turbo'. Please make sure it is installed. ") from e

        seq_length, bsz = logits.shape[:2]
        logits = logits.view(-1, self.config.num_moe_experts)

        # Apply Z-Loss
        logits = self.apply_z_loss(logits)

        scores_for_aux_loss, probs, routing_map = pt.ops.fused_group_topk_routing_with_aux_score(
            logits,
            self.config.moe_router_topk,
            self.config.moe_router_num_groups,
            self.config.moe_router_group_topk,
            self.config.moe_router_score_function,
            self.config.moe_router_topk_scaling_factor,
        )

        routing_map = routing_map.bool()

        # Apply token dropping to probs and routing_map.
        if self.config.moe_expert_capacity_factor is not None:
            probs, routing_map = apply_router_token_dropping(
                probs,
                routing_map,
                router_topk=self.topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                drop_policy=self.config.moe_token_drop_policy,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            )

        if self.training and torch.is_grad_enabled() and self.is_aux_loss_enabled():
            # todo: fuse the following logic into the turbo fused_group_topk_routing_with_aux_score OP
            # (the routing_map here differs from the one in the OP output is regarding less of group limit)
            if self.config.moe_router_num_groups is None or self.config.moe_router_num_groups <= 1:
                routing_map_for_aux_loss = routing_map
            else:
                _, top_indices_for_aux_loss = torch.topk(scores_for_aux_loss, k=self.topk, dim=1)
                routing_map_for_aux_loss = (
                    torch.zeros_like(logits).int().scatter(1, top_indices_for_aux_loss, 1).bool()
                )
            probs = self._apply_aux_loss(probs, scores_for_aux_loss, routing_map_for_aux_loss)
            probs = self._apply_seq_aux_loss(
                probs, scores_for_aux_loss, routing_map_for_aux_loss, seq_length, bsz
            )
            probs = self._apply_global_aux_loss(probs, scores_for_aux_loss, routing_map_for_aux_loss)
        # Update expert bias and tokens_per_expert
        # Prevent extra local tokens accumulation on evaluation or activation recomputation
        if self.enable_expert_bias and torch.is_grad_enabled():
            with torch.no_grad():
                self.local_tokens_per_expert += routing_map.sum(dim=0)
        return probs, routing_map

    def routing(self, logits: torch.Tensor, **kwargs):
        args = get_args()

        if args.router_logit_softcapping is not None and args.router_logit_softcapping > 0.0:
            # grok2 router logit softcapping
            fused_softcap(logits, args.router_logit_softcapping)

        if args.enable_primus_turbo and args.moe_use_fused_router_with_aux_score:
            scores, routing_map = self.fused_router_and_auxiliary_loss(logits)
        else:
            scores, routing_map = super().routing(logits, **kwargs)

        assert routing_map.dtype == torch.bool, "routing_map should be boolean"

        # NOTE on ``moe_router_force_load_balancing``:
        #
        # The previous implementation overwrote ``routing_map`` here with a
        # deterministic ``(token_idx * topk + k) % num_experts`` cycle while
        # leaving ``scores`` (the sparse top-k routing probabilities from
        # ``topk_routing_with_score_function``) untouched. Because ``scores``
        # is non-zero only on the *real* top-k experts, the deterministic
        # routing_map rarely overlapped with those non-zero positions, so the
        # MoE combine step multiplied almost every expert output by zero. On
        # a pretrained MoE checkpoint (e.g. DeepSeek-V2-Lite SFT) this
        # collapsed the MoE layer output to essentially just the shared
        # expert path, inflated iter-1 loss by several nats compared to
        # Megatron-Bridge, and broke Native-vs-Bridge A/B loss comparison.
        #
        # The correct (and Bridge-parity) way to do force-load-balancing is
        # to replace the *logits* with random values BEFORE routing, so that
        # both ``scores`` and ``routing_map`` are derived from the same
        # random logits and stay mutually consistent. That replacement is
        # already done in the upstream ``TopKRouter.forward`` via
        # ``apply_random_logits(logits)`` (see
        # third_party/Megatron-LM/megatron/core/transformer/moe/router.py),
        # so by the time we get here ``logits`` is already random when
        # ``args.moe_router_force_load_balancing`` is True. There is nothing
        # extra to do.
        # ``moe_router_force_load_balancing_type`` selects the balancing mode
        # (only relevant when ``moe_router_force_load_balancing`` is on):
        #   * "even"    -> deterministic round-robin so per-expert counts are
        #                  constant every step (constant M_total, no autotune/
        #                  recompile churn); handled by ``_force_even_routing``.
        #                  This must run with DeepEP too: its "even" token_indices
        #                  gather from ``scores``, which are zero off the real
        #                  top-k, and MegaMoE re-derives its top-k from them.
        #   * "uniform" -> Megatron-LM original random-logits balancing (already
        #                  applied upstream in ``TopKRouter.forward``; nothing to
        #                  do here).
        force_load_balancing_type = getattr(args, "moe_router_force_load_balancing_type", "uniform")
        if args.moe_router_force_load_balancing and force_load_balancing_type == "even":
            scores, routing_map = self._force_even_routing(scores, routing_map)

        return scores, routing_map

    def _force_even_routing(
        self, scores: torch.Tensor, routing_map: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministically assign each token's top-k slots to experts in a
        round-robin cycle ``(token_idx * topk + k) % num_experts`` so per-expert
        token counts are exactly balanced and step-invariant (constant M_total).

        The original top-k probability magnitudes are carried over to the new
        expert positions (per-slot), keeping ``scores`` and ``routing_map``
        mutually consistent so the MoE combine weights stay correct.
        """
        num_tokens = routing_map.shape[0]
        num_experts = self.config.num_moe_experts
        topk = self.topk
        device = routing_map.device

        # slot[t, k] = deterministic destination expert for token t's k-th slot.
        # topk consecutive experts per token -> distinct while topk <= num_experts.
        # slot and the routing map depend only on the shapes: built once and cached (read-only downstream). Building
        # them per layer cost two bool fills of [tokens, experts] / [tokens, topk] (~0.1 ms each on gfx1250).
        key = (num_tokens, topk, num_experts, device, routing_map.dtype)
        cached = _EVEN_ROUTING_CACHE.get(key)
        if cached is None:
            slot = (
                torch.arange(num_tokens * topk, device=device).view(num_tokens, topk) % num_experts
            )  # [num_tokens, topk], int64
            new_routing_map = torch.zeros_like(routing_map)
            new_routing_map.scatter_(1, slot, torch.ones_like(slot, dtype=routing_map.dtype))
            cached = _EVEN_ROUTING_CACHE[key] = (slot, new_routing_map)
            if _BFS_STATIC_ROUTE:
                # PRIMUS_BFS_STATIC_ROUTE=1 (bfsmall): the cached map never changes, so everything derived from it
                # alone is built once here and read by the dispatcher / permutation / grouped GEMM: tokens per
                # expert, the TE row_id_map (lazily, by the permute op) and the grouped GEMM offsets. Same values
                # as recomputing them every layer. The tensors live as long as this cache (the whole run).
                new_routing_map._bfs_static = True
                new_routing_map._bfs_tpe = new_routing_map.sum(dim=0).long()
                new_routing_map._bfs_tpe._bfs_static = True
                new_routing_map._bfs_tpe._bfs_rows = num_tokens * topk
        slot, new_routing_map = cached
        if _os.environ.get("PRIMUS_OSS_MOE_VK_KWIN_EVEN", "0") == "1":
            _note_even(num_tokens, topk, num_experts)

        # Carry the real per-token top-k probability magnitudes to the new slots.
        # scores is non-zero only on the real top-k, so topk() extracts exactly them.
        topk_vals, _ = torch.topk(scores, topk, dim=1)  # [num_tokens, topk]
        if (
            _BFS_EVEN_PROBS
            and getattr(new_routing_map, "_bfs_static", False)
            and num_experts % topk == 0
            and num_tokens % (num_experts // topk) == 0
        ):
            # PRIMUS_BFS_EVEN_PROBS=1 (bfsmall): hand the [num_tokens, topk] top-k values to the permutation
            # directly (primus TE permutation.moe_permute_with_probs lays them out in permuted order) instead of
            # scattering them into dense [num_tokens, num_experts] scores that the permute gathers back. Same
            # values in the same permuted rows; the backward hands topk() the same gradient.
            topk_vals._bfs_even_topk = True
            return topk_vals, new_routing_map
        if _EVEN_TOPK_DIRECT and getattr(get_args(), "use_turbo_mega_moe", False):
            # Only MegaMoE consumes _primus_even_topk; any other dispatcher needs the scattered new_scores below.
            # PRIMUS_OSS_EVEN_TOPK_DIRECT=1 (atsmall): MegaMoE takes (topk_vals, slot) as its sparse top-k directly
            # instead of re-deriving them with probs.topk() from the dense scattered scores (zeros_like + scatter_ +
            # topk here, zeros + scatter + gather in the backward). topk_vals is sorted descending and slot[t] is
            # ascending, so probs.topk(K) of the scattered row returns exactly (topk_vals[t], slot[t]): same values,
            # same indices, same gradient (the scatter / gather pair is an identity on topk_vals' grad).
            self._primus_even_topk = (topk_vals, slot)
            return scores, new_routing_map
        new_scores = torch.zeros_like(scores)
        new_scores.scatter_(1, slot, topk_vals.to(scores.dtype))

        return new_scores, new_routing_map


_EVEN_ROUTING_CACHE = {}
_BFS_STATIC_ROUTE = _os.environ.get("PRIMUS_BFS_STATIC_ROUTE", "0") == "1"
_BFS_EVEN_PROBS = _BFS_STATIC_ROUTE and _os.environ.get("PRIMUS_BFS_EVEN_PROBS", "0") == "1"
_EVEN_TOPK_DIRECT = _os.environ.get("PRIMUS_OSS_EVEN_TOPK_DIRECT", "0") == "1"
if _EVEN_TOPK_DIRECT:
    # same flag: the force-load-balancing RandomSTE draws its random logits into an empty tensor instead of a clone
    # of the logits that normal_() overwrites entirely (same Philox stream, same values; one copy kernel less)
    from megatron.core.transformer.moe import moe_utils as _mu

    def _random_ste_fwd(ctx, logits):
        with _mu.get_cuda_rng_tracker().fork(_mu.get_expert_parallel_rng_tracker_name()):
            return torch.empty_like(logits).normal_()

    _mu.RandomSTE.forward = staticmethod(_random_ste_fwd)
_EVEN_NOTED = set()


def _note_even(num_tokens, topk, num_experts):
    """PRIMUS_OSS_MOE_VK_KWIN_EVEN (ossnext): tell the padded MegaMoE op that (tokens, top-k, experts) is routed
    exactly evenly, so its expert wgrad can size kwin_max from the static per-expert window."""
    key = (num_tokens, topk, num_experts)
    if key in _EVEN_NOTED:
        return
    _EVEN_NOTED.add(key)
    try:
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk_pad import note_even_routing
    except ImportError:
        return
    note_even_routing(*key)


def primus_topk_router_for(router):
    """``PrimusTopKRouter`` if ``router`` is Megatron's ``TopKRouter`` class, else ``router`` unchanged.

    The swap rule of the ``megatron.moe.primus_topk_router`` patch, shared with MegaMoE. Matching the
    class by name also catches a ``TopKRouter`` that a module bound before the patch ran; subclasses
    such as ``InferenceTopKRouter`` and builders such as a ``functools.partial`` are left alone.
    """
    if isinstance(router, type) and router.__name__ == "TopKRouter":
        return PrimusTopKRouter
    return router
