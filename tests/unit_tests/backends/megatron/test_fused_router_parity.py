###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``PrimusTopKRouter`` with the fused Primus-Turbo router must route like Megatron.

``turbo_sync_free_moe_stage >= 1`` sets ``moe_use_fused_router_with_aux_score``, which sends
``PrimusTopKRouter.routing`` through ``fused_group_topk_routing_with_aux_score``. That op has
no ``moe_router_pre_softmax`` argument (for softmax it returns the softmax over all experts
on the top-k, and picks expert groups by those scores) and only knows softmax and sigmoid.
The reference in every test is Megatron's own routing code.

Every test that goes through the op runs twice: on CPU with a pure-torch stand-in that has
the op's contract, and with the real Triton op (skipped without CUDA / primus_turbo).
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from megatron.core.transformer.moe.moe_utils import (
    apply_router_token_dropping,
    compute_routing_scores_for_aux_loss,
    group_limited_topk,
    topk_routing_with_score_function,
)
from megatron.core.transformer.moe.router import TopKRouter

import primus.backends.megatron.core.transformer.moe.router as router_mod

NUM_TOKENS, NUM_EXPERTS, TOPK = 256, 128, 4
NUM_GROUPS, GROUP_TOPK = 8, 4

SCORE_FUNCTIONS = [("softmax", False), ("softmax", True), ("sigmoid", False)]
# moe_router_pre_softmax=False with expert groups is not run through the fused op (see
# test_fallback_to_megatron_router).
GROUPED_SCORE_FUNCTIONS = [("softmax", True), ("sigmoid", False)]

# bf16 has 8 significand bits: neighbouring values differ by 2**-8 .. 2**-7 relative (one ulp).
BF16_ULP = 2.0**-7


def _router(score_function, pre_softmax, scaling_factor=None, topk=TOPK, **config):
    router = object.__new__(router_mod.PrimusTopKRouter)
    router.config = SimpleNamespace(
        num_moe_experts=NUM_EXPERTS,
        moe_router_topk=topk,
        moe_router_num_groups=None,
        moe_router_group_topk=None,
        moe_router_score_function=score_function,
        moe_router_pre_softmax=pre_softmax,
        moe_router_topk_scaling_factor=scaling_factor,
        moe_expert_capacity_factor=None,
        moe_token_drop_policy="probs",
        moe_pad_expert_input_to_capacity=False,
        moe_z_loss_coeff=None,
    )
    vars(router.config).update(config)
    router.topk = topk
    router.training = False
    router.enable_expert_bias = False
    return router


def _use_fused_router(monkeypatch):
    """Args as ``turbo_sync_free_moe_stage: 1`` leaves them (rocm_arg_validation)."""
    args = SimpleNamespace(
        router_logit_softcapping=None,
        enable_primus_turbo=True,
        moe_use_fused_router_with_aux_score=True,
        moe_router_force_load_balancing=False,
    )
    monkeypatch.setattr(router_mod, "get_args", lambda: args)


def _logits(device, scale=1.0, dtype=torch.float32):
    logits = scale * torch.randn(NUM_TOKENS, NUM_EXPERTS, generator=torch.Generator().manual_seed(0))
    return logits.to(device).to(dtype)


def _megatron(
    logits, score_function, pre_softmax, scaling_factor=None, num_groups=None, group_topk=None, topk=TOPK
):
    return topk_routing_with_score_function(
        logits,
        topk,
        use_pre_softmax=pre_softmax,
        num_groups=num_groups,
        group_topk=group_topk,
        scaling_factor=scaling_factor,
        score_function=score_function,
    )


def _route(router, logits):
    return router.routing(logits.view(NUM_TOKENS, 1, NUM_EXPERTS))


def _turbo_op_stand_in(logits, topk, groups, selected_groups, score_function, scaling_factor):
    """The contract of primus_turbo's fused_group_topk_routing_with_aux_score: computed in
    fp32 and returned in the logits' dtype; sigmoid scores are normalised over the top-k;
    anything else is softmax over all experts, returned as is on the top-k; expert groups
    are picked by the scores."""
    num_tokens, num_experts = logits.shape
    if score_function == "sigmoid":
        scores = torch.sigmoid(logits.float())
    else:
        scores = torch.softmax(logits.float(), dim=-1)
    if selected_groups:
        vals, idx = group_limited_topk(scores, topk, num_tokens, num_experts, groups, selected_groups)
    else:
        vals, idx = torch.topk(scores, topk, dim=1)
    if score_function == "sigmoid":
        vals = vals / (vals.sum(dim=1, keepdim=True) + 1e-20)
        scores = scores / (scores.sum(dim=1, keepdim=True) + 1e-20)
    probs = torch.zeros_like(scores).scatter(1, idx, (scaling_factor or 1.0) * vals)
    routing_map = torch.zeros_like(scores, dtype=torch.int32).scatter(1, idx, 1)
    return scores.type_as(logits), probs.type_as(logits), routing_map


def _real_turbo_available():
    if not torch.cuda.is_available():
        return False
    try:
        import primus_turbo.pytorch  # noqa: F401
    except Exception:
        return False
    return True


@pytest.fixture(
    params=[
        "stand_in",
        pytest.param(
            "real",
            marks=pytest.mark.skipif(not _real_turbo_available(), reason="needs CUDA and primus_turbo"),
        ),
    ]
)
def fused_op(request, monkeypatch):
    """Route through the fused op (stand-in on CPU / real op on GPU) and count its calls."""
    _use_fused_router(monkeypatch)
    if request.param == "real":
        import primus_turbo.pytorch as pt

        op, device = pt.ops.fused_group_topk_routing_with_aux_score, "cuda"
    else:
        pt = ModuleType("primus_turbo.pytorch")
        pt.ops = SimpleNamespace()
        package = ModuleType("primus_turbo")
        package.pytorch = pt
        monkeypatch.setitem(sys.modules, "primus_turbo", package)
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch", pt)
        op, device = _turbo_op_stand_in, "cpu"

    calls = []

    def counting_op(*args):
        calls.append(args)
        return op(*args)

    monkeypatch.setattr(pt.ops, "fused_group_topk_routing_with_aux_score", counting_op, raising=False)
    return SimpleNamespace(calls=calls, device=device)


@pytest.mark.parametrize("logit_scale", [0.02, 1.0, 4.0])
@pytest.mark.parametrize("scaling_factor", [None, 2.5])
@pytest.mark.parametrize(("score_function", "pre_softmax"), SCORE_FUNCTIONS)
def test_fused_router_matches_megatron(fused_op, score_function, pre_softmax, scaling_factor, logit_scale):
    """fp32 router logits (``moe_router_dtype: fp32``): expert selection, weights and the
    gradient w.r.t. the logits."""
    weights = torch.randn(NUM_TOKENS, NUM_EXPERTS, generator=torch.Generator().manual_seed(1))
    weights = weights.to(fused_op.device)

    logits = _logits(fused_op.device, logit_scale).requires_grad_()
    probs, routing_map = _route(_router(score_function, pre_softmax, scaling_factor), logits)
    (probs * weights).sum().backward()

    ref_logits = _logits(fused_op.device, logit_scale).requires_grad_()
    ref_probs, ref_map = _megatron(ref_logits, score_function, pre_softmax, scaling_factor)
    (ref_probs * weights).sum().backward()

    assert len(fused_op.calls) == 1  # the fused path ran
    assert torch.equal(routing_map, ref_map)
    torch.testing.assert_close(probs, ref_probs, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize(
    ("score_function", "pre_softmax", "topk"),
    [
        ("softmax", False, 1),
        ("softmax", True, 1),
        ("softmax", False, 2),
        ("softmax", True, 2),
        ("sigmoid", False, 2),
    ],
)
def test_fused_router_matches_megatron_small_topk(fused_op, score_function, pre_softmax, topk):
    """``moe_router_topk`` 1 and 2 (sigmoid with top-k 1 is not run through the op, see
    test_fallback_to_megatron_router)."""
    logits = _logits(fused_op.device)
    probs, routing_map = _route(_router(score_function, pre_softmax, topk=topk), logits)
    ref_probs, ref_map = _megatron(logits, score_function, pre_softmax, topk=topk)

    assert len(fused_op.calls) == 1
    assert torch.equal(routing_map, ref_map)
    torch.testing.assert_close(probs, ref_probs, rtol=1e-4, atol=1e-6)


def test_post_softmax_weights_sum_to_one(fused_op):
    """Megatron's default (pre_softmax false): the top-k weights are a distribution."""
    probs, _ = _route(_router("softmax", False), _logits(fused_op.device, scale=0.02))
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(NUM_TOKENS, device=fused_op.device))


@pytest.mark.parametrize("logit_scale", [0.02, 1.0, 4.0])
@pytest.mark.parametrize("scaling_factor", [None, 2.5])
@pytest.mark.parametrize(("score_function", "pre_softmax"), SCORE_FUNCTIONS)
def test_fused_router_matches_megatron_bf16(
    fused_op, score_function, pre_softmax, scaling_factor, logit_scale
):
    """bf16 router logits (``moe_router_dtype: null`` in a bf16 run).

    bf16 logits and scores have exact ties, which Megatron's and the op's top-k break
    differently (a fraction of a percent of the tokens here), so the comparison is on each
    token's sorted top-k weights rather than on the routing map. Both sides compute in fp32
    and round to bf16, so they may differ by one bf16 ulp where the fp32 values straddle a
    rounding boundary.
    """
    logits = _logits(fused_op.device, logit_scale, torch.bfloat16)
    probs, routing_map = _route(_router(score_function, pre_softmax, scaling_factor), logits)
    ref_probs, ref_map = _megatron(logits, score_function, pre_softmax, scaling_factor)

    assert probs.dtype == torch.bfloat16
    assert torch.equal(routing_map.sum(dim=1), ref_map.sum(dim=1))
    assert torch.equal(probs != 0, routing_map)
    assert (routing_map == ref_map).all(dim=1).float().mean() > 0.95

    top_weights = torch.topk(probs.float(), TOPK, dim=1).values
    ref_top_weights = torch.topk(ref_probs.float(), TOPK, dim=1).values
    torch.testing.assert_close(top_weights, ref_top_weights, rtol=BF16_ULP, atol=0)


@pytest.mark.parametrize(("score_function", "pre_softmax"), SCORE_FUNCTIONS)
def test_token_dropping_matches_megatron(fused_op, score_function, pre_softmax):
    """``moe_expert_capacity_factor``: which assignments are dropped depends on the weights."""
    logits = _logits(fused_op.device)
    router = _router(score_function, pre_softmax, moe_expert_capacity_factor=1.0)
    probs, routing_map = _route(router, logits)

    ref_probs, ref_map = _megatron(logits, score_function, pre_softmax)
    kept_probs, kept_map = apply_router_token_dropping(
        ref_probs, ref_map, router_topk=TOPK, capacity_factor=1.0, drop_policy="probs", pad_to_capacity=False
    )

    assert kept_map.sum() < ref_map.sum()  # something was dropped
    assert torch.equal(routing_map, kept_map)
    torch.testing.assert_close(probs, kept_probs, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize(("score_function", "pre_softmax"), SCORE_FUNCTIONS)
def test_aux_loss_inputs_match_megatron(monkeypatch, fused_op, score_function, pre_softmax, grouped):
    """The load-balancing losses see Megatron's scores (over all experts) and top-k map,
    whatever is done to the routing weights."""
    if grouped and (score_function, pre_softmax) not in GROUPED_SCORE_FUNCTIONS:
        pytest.skip("not routed through the fused op")
    seen = []

    def capture(self, probs, scores_for_aux_loss, routing_map_for_aux_loss, *args):
        seen.append((scores_for_aux_loss, routing_map_for_aux_loss))
        return probs

    monkeypatch.setattr(router_mod.PrimusTopKRouter, "is_aux_loss_enabled", lambda self: True)
    for name in ("_apply_aux_loss", "_apply_seq_aux_loss", "_apply_global_aux_loss"):
        monkeypatch.setattr(router_mod.PrimusTopKRouter, name, capture)

    groups = dict(moe_router_num_groups=NUM_GROUPS, moe_router_group_topk=GROUP_TOPK) if grouped else {}
    router = _router(score_function, pre_softmax, **groups)
    router.training = True
    logits = _logits(fused_op.device)
    _route(router, logits)

    ref_map, ref_scores = compute_routing_scores_for_aux_loss(logits, TOPK, score_function)
    assert len(seen) == 3
    for scores, routing_map in seen:
        assert torch.equal(routing_map, ref_map)
        torch.testing.assert_close(scores, ref_scores, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("logit_scale", [0.02, 1.0, 4.0])
@pytest.mark.parametrize(("score_function", "pre_softmax"), GROUPED_SCORE_FUNCTIONS)
def test_group_limited_fused_router_matches_megatron(fused_op, score_function, pre_softmax, logit_scale):
    """``moe_router_num_groups`` / ``moe_router_group_topk`` where the op picks the groups
    the way Megatron does (by the scores)."""
    logits = _logits(fused_op.device, logit_scale)
    router = _router(
        score_function, pre_softmax, moe_router_num_groups=NUM_GROUPS, moe_router_group_topk=GROUP_TOPK
    )
    probs, routing_map = _route(router, logits)
    ref_probs, ref_map = _megatron(
        logits, score_function, pre_softmax, num_groups=NUM_GROUPS, group_topk=GROUP_TOPK
    )

    assert len(fused_op.calls) == 1
    assert torch.equal(routing_map, ref_map)
    torch.testing.assert_close(probs, ref_probs, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    ("config", "in_warning"),
    [
        (dict(score_function="sqrtsoftplus", pre_softmax=False), "sqrtsoftplus"),
        (
            dict(
                score_function="softmax",
                pre_softmax=False,
                moe_router_num_groups=NUM_GROUPS,
                moe_router_group_topk=GROUP_TOPK,
            ),
            "moe_router_group_topk",
        ),
        (
            dict(score_function="softmax", pre_softmax=False, moe_router_num_groups=NUM_GROUPS),
            "without moe_router_group_topk",
        ),
        (
            dict(score_function="sigmoid", pre_softmax=True, moe_router_num_groups=NUM_GROUPS),
            "without moe_router_group_topk",
        ),
        (dict(score_function="sigmoid", pre_softmax=False, topk=1), "moe_router_topk=1"),
    ],
)
def test_fallback_to_megatron_router(monkeypatch, fused_op, config, in_warning):
    """What the op cannot reproduce is routed by Megatron's router, with one warning."""
    warnings = []
    monkeypatch.setattr(router_mod, "warning_rank_0", warnings.append)
    monkeypatch.setattr(router_mod, "_warned_fused_router_fallbacks", set())
    sentinel = (torch.zeros(NUM_TOKENS, NUM_EXPERTS), torch.zeros(NUM_TOKENS, NUM_EXPERTS, dtype=torch.bool))
    monkeypatch.setattr(TopKRouter, "routing", lambda self, logits, **kwargs: sentinel)

    router = _router(**config)
    for _ in range(2):
        scores, routing_map = _route(router, _logits(fused_op.device))
        assert scores is sentinel[0] and routing_map is sentinel[1]

    assert fused_op.calls == []
    assert len(warnings) == 1  # warned once, not per call
    assert in_warning in warnings[0] and "Megatron's router" in warnings[0]
    assert "set directly or by turbo_sync_free_moe_stage" in warnings[0]


@pytest.mark.parametrize(
    ("score_function", "pre_softmax", "topk", "num_groups", "group_topk", "falls_back"),
    [
        # no expert groups
        ("softmax", False, 4, None, None, False),
        ("softmax", True, 4, None, None, False),
        ("softmax", False, 1, None, None, False),
        ("sigmoid", False, 4, None, None, False),
        ("sigmoid", True, 2, None, None, False),
        ("sigmoid", False, 1, None, None, True),
        ("sqrtsoftplus", False, 4, None, None, True),
        ("sqrtsoftplus", True, 4, None, None, True),
        # expert groups
        ("softmax", True, 4, 8, 4, False),
        ("sigmoid", False, 4, 8, 4, False),
        ("softmax", False, 4, 8, 4, True),
        ("softmax", False, 4, None, 4, True),
        ("softmax", False, 4, 1, None, False),
        ("softmax", True, 4, 8, None, True),
        ("sigmoid", False, 4, 8, None, True),
    ],
)
def test_fused_router_unsupported_reason(
    score_function, pre_softmax, topk, num_groups, group_topk, falls_back
):
    config = SimpleNamespace(
        moe_router_score_function=score_function,
        moe_router_pre_softmax=pre_softmax,
        moe_router_topk=topk,
        moe_router_num_groups=num_groups,
        moe_router_group_topk=group_topk,
    )
    assert (router_mod.fused_router_unsupported_reason(config) is not None) == falls_back


def test_fused_router_unsupported_reason_is_computed_once(monkeypatch):
    calls = []
    monkeypatch.setattr(router_mod, "fused_router_unsupported_reason", lambda config: calls.append(config))
    router = _router("softmax", False)
    assert router._fused_router_supported() and router._fused_router_supported()
    assert len(calls) == 1
