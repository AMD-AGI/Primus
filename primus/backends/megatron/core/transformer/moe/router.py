###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple

import torch
from megatron.core.transformer.moe.moe_utils import apply_router_token_dropping
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training import get_args

from primus.backends.megatron.core.extensions.logits_processor import fused_softcap
from primus.core.utils.module_utils import warning_rank_0

# Score functions Primus-Turbo's fused_group_topk_routing_with_aux_score implements. Its kernel
# has two branches, sigmoid and "everything else" (softmax), so any other name is run as softmax.
FUSED_ROUTER_SCORE_FUNCTIONS = ("softmax", "sigmoid")

_warned_fused_router_fallbacks = set()


def fused_router_unsupported_reason(config) -> Optional[str]:
    """Why the fused Primus-Turbo router cannot reproduce Megatron's routing for ``config``
    (``PrimusTopKRouter.routing`` then uses Megatron's router), or None if it can.

    Not covered here: ``moe_router_enable_expert_bias`` (the op takes no expert bias).
    """
    score_function = config.moe_router_score_function
    if score_function not in FUSED_ROUTER_SCORE_FUNCTIONS:
        return (
            f"moe_router_score_function={score_function!r} is not implemented by the fused op "
            f"(only {', '.join(FUSED_ROUTER_SCORE_FUNCTIONS)}; it would be computed as softmax)"
        )
    if score_function == "sigmoid" and config.moe_router_topk == 1:
        return (
            "with moe_router_score_function='sigmoid' and moe_router_topk=1 Megatron keeps the raw "
            "sigmoid score as the weight, the fused op normalises it to a constant"
        )
    grouped = (config.moe_router_num_groups or 1) > 1
    if grouped and not config.moe_router_group_topk:
        return (
            "moe_router_num_groups is set without moe_router_group_topk: Megatron then does a plain "
            "top-k, the fused op requires both"
        )
    if score_function == "softmax" and not config.moe_router_pre_softmax:
        if grouped or config.moe_router_group_topk:
            return (
                "with moe_router_pre_softmax=False Megatron picks the expert groups "
                "(moe_router_num_groups / moe_router_group_topk) by their logits, the fused op by "
                "their softmax scores, which selects different experts"
            )
    return None


def post_softmax_topk_probs(
    logits: torch.Tensor, routing_map: torch.Tensor, scaling_factor: Optional[float]
) -> torch.Tensor:
    """Megatron's ``moe_router_pre_softmax=False`` weights for the experts in ``routing_map``.

    The fused op has no pre/post-softmax switch: for softmax it returns, on each token's top-k
    experts, the softmax over *all* experts (``moe_router_pre_softmax=True``). Megatron's default
    is the softmax over the top-k logits only, so that each token's weights sum to 1. The op
    selects the same experts (softmax is monotonic), so only the weights are recomputed here,
    the way ``topk_routing_with_score_function`` does: in fp32, cast back to the logits' dtype.

    ``logits`` and ``routing_map`` are ``[num_tokens, num_experts]``; the result is zero off
    the top-k.
    """
    probs = torch.softmax(logits.masked_fill(~routing_map, float("-inf")), dim=-1, dtype=torch.float32)
    if scaling_factor:
        probs = probs * scaling_factor
    return probs.type_as(logits)


class PrimusTopKRouter(TopKRouter):
    """Balanced route each token to the top-k experts."""

    def __init__(self, config: TransformerConfig, *args, **kwargs) -> None:
        super().__init__(config=config, *args, **kwargs)

    def _post_softmax_topk(self) -> bool:
        """Softmax over the selected top-k logits (``moe_router_pre_softmax: false``), e.g. Mixtral, Qwen3."""
        return self.config.moe_router_score_function == "softmax" and not self.config.moe_router_pre_softmax

    def _fused_router_unsupported_reason(self) -> Optional[str]:
        """``fused_router_unsupported_reason`` for this router's config, which is static: computed once."""
        try:
            return self.__dict__["_fused_router_reason"]
        except KeyError:
            reason = fused_router_unsupported_reason(self.config)
            self.__dict__["_fused_router_reason"] = reason
            return reason

    def _fused_router_supported(self) -> bool:
        return self._fused_router_unsupported_reason() is None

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

        if self._post_softmax_topk():
            # The op returns moe_router_pre_softmax=True weights (softmax over all experts). Megatron's
            # are the softmax over the selected logits; see post_softmax_topk_probs.
            # TODO: a use_pre_softmax argument on the Primus-Turbo op would avoid this recompute.
            probs = post_softmax_topk_probs(logits, routing_map, self.config.moe_router_topk_scaling_factor)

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

        use_fused_router = args.enable_primus_turbo and args.moe_use_fused_router_with_aux_score
        if use_fused_router and not self._fused_router_supported():
            use_fused_router = False
            reason = self._fused_router_unsupported_reason()
            if reason not in _warned_fused_router_fallbacks:
                _warned_fused_router_fallbacks.add(reason)
                warning_rank_0(
                    "moe_use_fused_router_with_aux_score (set directly or by "
                    f"turbo_sync_free_moe_stage >= 1) is ignored, using Megatron's router: {reason}."
                )

        if use_fused_router:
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
        slot = (
            torch.arange(num_tokens * topk, device=device).view(num_tokens, topk) % num_experts
        )  # [num_tokens, topk], int64

        new_routing_map = torch.zeros_like(routing_map)
        new_routing_map.scatter_(1, slot, torch.ones_like(slot, dtype=routing_map.dtype))

        # Carry the real per-token top-k probability magnitudes to the new slots.
        # scores is non-zero only on the real top-k, so topk() extracts exactly them.
        topk_vals, _ = torch.topk(scores, topk, dim=1)  # [num_tokens, topk]
        new_scores = torch.zeros_like(scores)
        new_scores.scatter_(1, slot, topk_vals.to(scores.dtype))

        return new_scores, new_routing_map


def primus_topk_router_for(router):
    """``PrimusTopKRouter`` if ``router`` is Megatron's ``TopKRouter`` class, else ``router`` unchanged.

    The swap rule of the ``megatron.moe.primus_topk_router`` patch, shared with MegaMoE. Matching the
    class by name also catches a ``TopKRouter`` that a module bound before the patch ran; subclasses
    such as ``InferenceTopKRouter`` and builders such as a ``functools.partial`` are left alone.
    """
    if isinstance(router, type) and router.__name__ == "TopKRouter":
        return PrimusTopKRouter
    return router
