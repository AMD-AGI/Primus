###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark controls for like-for-like Megatron comparisons (CPU only)."""

import pytest

from primus.backends.deepspeed.argument_builder import build_deepspeed_args

torch = pytest.importorskip("torch")

QWEN_128E = {"model_type": "qwen3_moe", "num_experts": 128}


def _params(**kw):
    p = dict(train_iters=50, micro_batch_size=4, global_batch_size=512, seq_length=4096, lr=1e-5,
             hf_config=dict(QWEN_128E), autoep_enabled=True, expert_parallel_size=8, zero_stage=1)
    p.update(kw)
    return p


# --------------------------------------------------------------------------- #
# argument validation
# --------------------------------------------------------------------------- #
def test_controls_off_by_default():
    a = build_deepspeed_args(_params(), world_size=8)
    assert a.moe_routing_stats is False and a.moe_router_force_load_balancing is False
    assert a.mock_data_replay_dir is None


def test_controls_parsed_from_strings():
    a = build_deepspeed_args(_params(moe_routing_stats="true", moe_router_force_load_balancing="True"), world_size=8)
    assert a.moe_routing_stats is True and a.moe_router_force_load_balancing is True
    assert a.moe_router_force_load_balancing_type == "uniform"


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"moe_router_force_load_balancing": True, "moe_router_force_load_balancing_type": "random"}, "'uniform' or 'even'"),
        ({"moe_routing_stats": True, "autoep_enabled": False, "expert_parallel_size": 1}, "requires autoep_enabled"),
        ({"moe_router_force_load_balancing": True, "autoep_enabled": False, "expert_parallel_size": 1}, "requires autoep_enabled"),
        ({"mock_data_replay_dir": "/x"}, "mock_data_eod_token"),
    ],
)
def test_controls_validation(kw, match):
    with pytest.raises(ValueError, match=match):
        build_deepspeed_args(_params(**kw), world_size=8)


# --------------------------------------------------------------------------- #
# routing stats math (shared with the Megatron patch)
# --------------------------------------------------------------------------- #
def test_stats_metrics_balanced_and_skewed():
    from primus.core.utils.moe_routing_stats import MoERoutingStats

    s = MoERoutingStats(num_experts=8, ep_size=4, log_fn=lambda *_: None)
    t = torch.zeros(1, 2, 8, dtype=torch.float64)
    t[0, 0] = 10.0  # perfectly balanced layer
    t[0, 1] = torch.tensor([40, 0, 0, 0, 10, 10, 10, 10], dtype=torch.float64)  # rank0 = 40, others 0/20/20
    m = s.metrics(t)
    assert m["micro_steps"] == 1 and m["layers"] == 2
    # layer1: expert mean 10, max 40 -> 4.0; rank loads [40,0,20,20], mean 20 -> 2.0
    assert m["expert_imbalance_max"] == pytest.approx(4.0)
    assert m["rank_imbalance_max"] == pytest.approx(2.0)
    assert m["rank_imbalance_mean"] == pytest.approx((1.0 + 2.0) / 2)
    assert m["expert_imbalance_mean"] == pytest.approx((1.0 + 4.0) / 2)


def test_stats_record_and_step_without_distributed():
    from primus.core.utils.moe_routing_stats import MoERoutingStats

    logs = []
    s = MoERoutingStats(num_experts=4, ep_size=2, log_fn=logs.append)
    for _micro in range(3):  # 3 micro-steps x 2 layers
        s.record("L0", torch.tensor([1, 1, 1, 1]))
        s.record("L1", torch.tensor([4, 0, 0, 0]))
    assert s.step_end() is None  # metrics of step 1 are produced on the next call (async reduce)
    m = s.flush()
    assert m["step"] == 1 and m["micro_steps"] == 3 and m["layers"] == 2
    assert m["expert_imbalance_max"] == pytest.approx(4.0)
    assert m["rank_imbalance_max"] == pytest.approx(2.0)
    assert len(logs) == 1 and "rank_imbalance" in logs[0]


def test_stats_rejects_wrong_count_length():
    from primus.core.utils.moe_routing_stats import MoERoutingStats

    s = MoERoutingStats(num_experts=4, ep_size=2, log_fn=lambda *_: None)
    with pytest.raises(ValueError):
        s.record("L0", torch.tensor([1, 2, 3]))


# --------------------------------------------------------------------------- #
# forced uniform routing == Megatron RandomSTE semantics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("with_bias", [False, True])
def test_random_logits_hook_is_fp32_straight_through(with_bias):
    gate = torch.nn.Linear(16, 8, bias=False).to(torch.bfloat16)
    gen = torch.Generator().manual_seed(0)
    bias = torch.arange(8, dtype=torch.float32) if with_bias else None

    from primus.backends.deepspeed.deepspeed_pretrain_trainer import _RandomSTE

    def _random_logits(_mod, _inp, out):  # same body as the trainer hook (CPU generator here)
        r = torch.randn(out.shape, generator=gen, dtype=torch.float32)
        if bias is not None:
            r = r + bias
        return _RandomSTE.apply(out, r)

    gate.register_forward_hook(_random_logits)
    x = torch.randn(5, 16, dtype=torch.bfloat16)
    out = gate(x)
    assert out.dtype == torch.float32  # no bf16 rounding of the draws (top-k ties)
    ref = torch.randn(5, 8, generator=torch.Generator().manual_seed(0)) + (bias if bias is not None else 0)
    assert torch.equal(out.detach(), ref)  # exactly the fp32 draws (+ Megatron bias)
    g = torch.randn(5, 8)
    out.backward(g)
    expected = (g.to(torch.bfloat16).t().float() @ x.float())
    assert torch.allclose(gate.weight.grad.float(), expected, rtol=2e-2, atol=2e-2)  # identity STE backward
    assert gate.weight.grad.dtype == torch.bfloat16


def test_bias_dir_requires_forced_routing():
    with pytest.raises(ValueError, match="requires moe_router_force_load_balancing"):
        build_deepspeed_args(_params(moe_router_force_bias_dir="/x"), world_size=8)


# --------------------------------------------------------------------------- #
# "even" forced routing (Primus Megatron _force_even_routing) and TE fused loss
# --------------------------------------------------------------------------- #
def test_even_and_loss_impl_validation():
    a = build_deepspeed_args(_params(moe_router_force_load_balancing=True,
                                     moe_router_force_load_balancing_type="even", loss_impl="te_fused"), world_size=8)
    assert a.moe_router_force_load_balancing_type == "even" and a.loss_impl == "te_fused"
    assert build_deepspeed_args(_params(), world_size=8).loss_impl == "hf"
    with pytest.raises(ValueError, match="loss_impl"):
        build_deepspeed_args(_params(loss_impl="liger"), world_size=8)
    with pytest.raises(ValueError, match="cannot be combined"):
        build_deepspeed_args(_params(moe_router_force_load_balancing=True, moe_router_force_load_balancing_type="even",
                                     moe_router_force_bias_dir="/x"), world_size=8)


def test_even_routing_hook_pattern_counts_and_grad():
    from primus.backends.deepspeed.deepspeed_pretrain_trainer import _force_even_routing_hook

    T, K, E, EP = 64, 8, 128, 8
    scores = torch.rand(T, K, requires_grad=True)
    selected = torch.randint(0, E, (T, K), dtype=torch.int64)
    counts = torch.bincount(selected.reshape(-1), minlength=E).to(torch.int32)
    vals, slot, new_counts = _force_even_routing_hook(None, None, (scores, selected, counts))
    # Primus formula: slot[t, k] = (t*K + k) % E
    assert torch.equal(slot, (torch.arange(T * K).view(T, K) % E))
    # all K experts of a token on one EP rank (E/EP = 16 experts per rank)
    assert torch.all((slot // (E // EP)).eq((slot // (E // EP))[:, :1]))
    # perfectly balanced experts (T*K = 512 assignments over 128 experts -> 4 each)
    assert new_counts.dtype == counts.dtype and torch.all(new_counts == T * K // E)
    # magnitudes carried over, descending per token, and the router still gets gradients
    assert torch.allclose(vals, torch.sort(scores, dim=1, descending=True).values)
    vals.sum().backward()
    assert torch.allclose(scores.grad, torch.ones_like(scores))
