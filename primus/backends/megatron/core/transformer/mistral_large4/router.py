###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 MoE router: Megatron's top-k softmax router, with the expert selection done on
the reference's values.

The reference (``MistralLarge4TextTopkRouter``) takes ``softmax`` over all experts in fp32, picks
the top-k of those probabilities, and renormalises the k weights to sum to 1. Megatron with
``moe_router_pre_softmax: false`` picks the top-k of the raw logits and takes the softmax over the
k logits. In exact arithmetic both give the same experts and the same weights. In fp32 they do not
always: two logits 1e-7 apart can round to the same fp32 probability (the softmax is monotone,
so it never reverses their order), and ``topk`` then breaks the tie by its own order, which can
differ from the raw-logit top-k. The released model has such near-ties, and one changed expert
noticeably changes later tokens' log-probabilities.

``MistralLarge4TopKRouter`` keeps Megatron's routing (``TopKRouter``) (``pre_softmax`` false: the weights are the
softmax over the selected logits, the reference's renormalised probabilities up to fp32 rounding,
which only matters for the selection) and changes
only which experts are selected: the top-k of ``softmax(logits)`` in fp32, as the reference
selects them. The selection reaches Megatron's ``topk_routing_with_score_function`` through its
``router_replay`` hook (``get_replay_topk``). Without routing replay the hook is this module's
``_ReferenceSelection``, which only supplies the top-k indices (nothing is recorded or replayed
across steps). With ``moe_enable_routing_replay``, Megatron's own
``RouterReplay`` stays the hook and records (or, with no action, selects) the reference's
top-k; a replayed step uses the recorded indices, as Megatron's replay does.
"""

from __future__ import annotations

import functools
import inspect

import torch
from megatron.core.transformer.moe import moe_utils
from megatron.core.transformer.moe import router as _megatron_router

from primus.core.utils.flag_utils import config_flag

# Megatron's own TopKRouter, also after the megatron.moe.primus_topk_router patch has bound
# PrimusTopKRouter (a subclass) to that name
TopKRouter = next(
    (
        c
        for c in _megatron_router.TopKRouter.__mro__
        if c.__name__ == "TopKRouter" and c.__module__ == _megatron_router.__name__
    ),
    None,
)
if TopKRouter is None:
    raise ImportError(
        f"Mistral Large 4: no TopKRouter of {_megatron_router.__name__} in the MRO of the class bound to "
        f"{_megatron_router.__name__}.TopKRouter ({_megatron_router.TopKRouter!r}); the router subclasses Megatron's own"
    )

__all__ = ["MistralLarge4TopKRouter", "reference_topk"]


def reference_topk(logits: torch.Tensor, topk: int):
    """``(logits at the selected experts, indices)`` [tokens, topk]: the experts the reference
    selects, the top-k of the fp32 softmax over all experts."""
    if logits.dim() != 2:
        raise ValueError(f"reference_topk: logits must be [tokens, experts], got {tuple(logits.shape)}")
    # only the indices are kept: no autograd graph for the fp32 softmax
    probs = torch.softmax(logits.detach().float(), dim=-1)
    idx = torch.topk(probs, k=topk, dim=-1, sorted=True).indices
    return torch.gather(logits, -1, idx), idx


class _ReferenceSelection:
    """The ``router_replay`` object on which ``topk_routing_with_score_function`` calls
    ``get_replay_topk`` for the top-k (a stand-in
    for ``RouterReplay``, not registered with it: never recorded or replayed). In the pinned
    Megatron, ``router_replay`` is read only by ``TopKRouter.set_layer_number`` (layer_number) and
    passed to ``topk_routing_with_score_function``, which calls ``get_replay_topk``; the global
    replay controls (``RouterReplay.global_router_replay_instances``) never see it, so routing
    replay stays off. ``_check_replay_hook`` checks those signatures at build time."""

    layer_number = None

    def get_replay_topk(self, scores, topk, num_groups=None, group_topk=None, default_compute_topk=None):
        # expert groups: at most one group, a no-op (the release's n_group 1); more are refused
        # in MistralLarge4TopKRouter.__init__
        return reference_topk(scores, topk)


def _balancing_types(config) -> set:
    """``moe_router_load_balancing_type`` as a set of names (Megatron types it ``str`` or a list)."""
    value = getattr(config, "moe_router_load_balancing_type", None)
    if value is None:
        return set()
    return {value} if isinstance(value, str) else {str(v) for v in value}


class MistralLarge4TopKRouter(TopKRouter):
    """Megatron's ``TopKRouter`` selecting the experts as the Mistral Large 4 reference does. Not
    ``PrimusTopKRouter``: its additions (router logit softcapping, Turbo's fused router, forced load
    balancing) are not this model's, and the fused router selects on its own values."""

    def __init__(self, config, *args, **kwargs) -> None:
        # checked before the base class builds the router weight and (with routing replay)
        # registers a RouterReplay globally: a refused config leaves nothing behind
        scaling = getattr(config, "moe_router_topk_scaling_factor", None)
        # (setting, refused when true): each names what the reference router does not do
        checks = (
            ("moe_router_score_function (softmax)", config.moe_router_score_function != "softmax"),
            ("moe_router_pre_softmax (false)", config_flag(config, "moe_router_pre_softmax", False)),
            ("moe_router_num_groups (unset or 1)", (config.moe_router_num_groups or 1) > 1),
            ("moe_router_group_topk (unset or 1)", (config.moe_router_group_topk or 1) > 1),
            ("moe_router_fusion (off)", config_flag(config, "moe_router_fusion", False)),
            ("moe_router_dtype (fp32)", getattr(config, "moe_router_dtype", None) != "fp32"),
            (
                "moe_router_enable_expert_bias (false)",
                config_flag(config, "moe_router_enable_expert_bias", False),
            ),
            ("moe_router_topk_scaling_factor (1)", scaling is not None and float(scaling) != 1.0),
            (
                "moe_router_force_load_balancing (false)",
                config_flag(config, "moe_router_force_load_balancing", False),
            ),
            ("moe_router_force_biased (unset)", getattr(config, "moe_router_force_biased", None) is not None),
            (
                "moe_router_load_balancing_type (not sinkhorn / quantile_balancing)",
                bool(_balancing_types(config) & {"sinkhorn", "quantile_balancing"}),
            ),
            (
                "moe_expert_capacity_factor (unset)",
                getattr(config, "moe_expert_capacity_factor", None) is not None,
            ),
            ("moe_input_jitter_eps (unset)", getattr(config, "moe_input_jitter_eps", None) is not None),
            (
                "moe_pad_expert_input_to_capacity (false)",
                config_flag(config, "moe_pad_expert_input_to_capacity", False),
            ),
        )
        refused = [name for name, bad in checks if bad]
        if refused:
            raise ValueError(
                "MistralLarge4TopKRouter: the reference router is a softmax over all experts with top-k "
                "renormalised weights on fp32 logits, without expert groups, bias, scaling, forced routing, "
                "sinkhorn / quantile balancing, input jitter or token dropping; refused setting(s), with the value it "
                f"needs: {', '.join(refused)}"
            )
        _check_replay_hook()
        _check_routing_binding()
        super().__init__(config, *args, **kwargs)
        if self.router_replay is None:
            self.router_replay = _ReferenceSelection()
        else:
            # moe_enable_routing_replay: Megatron's RouterReplay (registered globally) records and
            # replays the indices; what it records, and what it selects with no replay action, is
            # the reference selection, not the raw-logit top-k
            _select_with_reference(self.router_replay)


@functools.lru_cache(maxsize=1)
def _check_replay_hook() -> None:
    """A signature check of the private Megatron hooks this router plugs into (names only, not
    call semantics): ``moe_utils.topk_routing_with_score_function`` has a ``router_replay``
    parameter and ``RouterReplay.get_replay_topk`` has the pinned parameter names (the pinned
    non-fused path calls ``router_replay.get_replay_topk(scores, topk, num_groups, group_topk,
    compute_topk)``; the parity tests check the selection itself). A Megatron that changes either,
    or has no ``router_replay`` module, raises RuntimeError here, at build time, instead of
    selecting experts another way. Run once per process (cached); the binding of the routing
    function is checked at every build by ``_check_routing_binding``."""
    try:
        from megatron.core.transformer.moe.router_replay import RouterReplay
    except ImportError as e:
        raise RuntimeError(
            "MistralLarge4TopKRouter: this Megatron has no moe.router_replay (RouterReplay); the reference "
            "expert selection cannot be installed"
        ) from e

    routing = inspect.signature(moe_utils.topk_routing_with_score_function).parameters
    replay = list(inspect.signature(RouterReplay.get_replay_topk).parameters)
    want = ["self", "scores", "topk", "num_groups", "group_topk", "default_compute_topk"]
    if "router_replay" not in routing or replay != want:
        raise RuntimeError(
            "MistralLarge4TopKRouter: Megatron's router replay hook changed (topk_routing_with_score_function "
            f"router_replay: {'router_replay' in routing}; RouterReplay.get_replay_topk{replay}, expected {want}); "
            "the reference expert selection cannot be installed"
        )


def _check_routing_binding() -> None:
    """Checked at each router build (not cached): ``TopKRouter.routing`` calls the name bound in
    Megatron's router module, which must still be ``moe_utils.topk_routing_with_score_function``
    (the function whose ``router_replay`` hook this router uses). A patch that rebinds it after an
    earlier build is caught at the next build."""
    if (
        getattr(_megatron_router, "topk_routing_with_score_function", None)
        is not moe_utils.topk_routing_with_score_function
    ):
        raise RuntimeError(
            "MistralLarge4TopKRouter: megatron.core.transformer.moe.router.topk_routing_with_score_function is not "
            "moe_utils.topk_routing_with_score_function (rebound by another patch?); the reference expert "
            "selection cannot be installed"
        )


def _reference_compute_topk(scores, topk, *_args, **_kwargs):
    """``reference_topk`` with the signature of Megatron's ``default_compute_topk`` (expert-group
    arguments ignored: at most one group, checked in ``MistralLarge4TopKRouter.__init__``)."""
    return reference_topk(scores, topk)


@functools.lru_cache(maxsize=None)
def _reference_replay_class(base):
    """A subclass of ``base`` (Megatron's ``RouterReplay``) whose ``get_replay_topk`` computes the
    top-k with ``reference_topk`` wherever ``base`` would call ``default_compute_topk``."""

    class ReferenceTopkReplay(base):
        _mistral_large4_reference = True

        def get_replay_topk(self, scores, topk, num_groups=None, group_topk=None, default_compute_topk=None):
            return super().get_replay_topk(
                scores, topk, num_groups, group_topk, default_compute_topk=_reference_compute_topk
            )

        def __reduce_ex__(self, protocol):
            # the class is built at run time (no module attribute of its name): a copy or pickle
            # rebuilds it from ``base`` with the instance's own state
            return (_rebuild_reference_replay, (base, dict(self.__dict__)))

    ReferenceTopkReplay.__name__ = ReferenceTopkReplay.__qualname__ = f"MistralLarge4{base.__name__}"
    return ReferenceTopkReplay


def _rebuild_reference_replay(base, state):
    """Unpickle / copy target of a replay made by ``_select_with_reference``: an instance of
    ``base`` with ``state`` (not registered again: as for a copy of Megatron's own object), with
    the reference override."""
    obj = base.__new__(base)
    obj.__dict__.update(state)
    obj.__class__ = _reference_replay_class(base)
    return obj


def _select_with_reference(replay) -> None:
    """Make ``replay`` (Megatron's ``RouterReplay``, registered globally by its constructor) compute
    its top-k with ``reference_topk`` wherever it would call Megatron's ``default_compute_topk``
    (record, and no action). The instance's class becomes a subclass overriding
    ``get_replay_topk`` (it stays the registered object): idempotent, and a copy or pickle of it
    keeps the override and its own state."""
    if getattr(type(replay), "_mistral_large4_reference", False):
        return
    replay.__class__ = _reference_replay_class(type(replay))
