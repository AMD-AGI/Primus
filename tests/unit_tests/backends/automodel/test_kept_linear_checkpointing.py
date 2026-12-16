###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for keeping chosen Wan linears' outputs through full activation checkpointing.

WHY THIS TEST EXISTS:
  Routing a linear through primus_automodel::kept_linear must leave the math alone,
  and under the keep-self-attention policy the routed linear must run once per
  step instead of twice. A routing that the policy does not see is just full AC,
  and one that breaks the linear's backward trains differently, so the tests
  count the routed forwards and compare gradients with an unrouted model, eager
  and with the block compiled inside its checkpoint wrapper (as AutoModel's
  per-layer compile does). A traceable FP8 linear is routed to the FP8 ops
  (their numerics are checked on GPU in test_fp8_linear_traceable.py).

CPU only; needs torch and AutoModel's activation-checkpointing module.
"""

import pytest

torch = pytest.importorskip("torch")
helpers = pytest.importorskip("nemo_automodel.components.distributed.activation_checkpointing")

from torch import nn  # noqa: E402

from primus.backends.automodel.distributed import (  # noqa: E402
    activation_checkpointing as ac,
)
from primus.backends.automodel.models.wan import kept_linear  # noqa: E402

CALLS = {"linear": 0}


class _GeluProj(nn.Module):
    """diffusers' GELU activation module: a projection, then the activation."""

    def __init__(self, dim, inner):
        super().__init__()
        self.proj = nn.Linear(dim, inner)

    def forward(self, x):
        return torch.nn.functional.gelu(self.proj(x), approximate="tanh")


class _Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.to_qkv = nn.Linear(dim, 3 * dim)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        return self.to_out(torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1) @ v)


class _FeedForward(nn.Module):
    def __init__(self, dim, inner):
        super().__init__()
        self.net = nn.ModuleList([_GeluProj(dim, inner), nn.Identity(), nn.Linear(inner, dim)])

    def forward(self, x):
        for layer in self.net:
            x = layer(x)
        return x


class _Block(nn.Module):
    """The attribute layout kept_linear.install looks for: attn1.to_qkv and ffn.net[0].proj."""

    def __init__(self, dim=16, inner=32):
        super().__init__()
        self.attn1 = _Attention(dim)
        self.ffn = _FeedForward(dim, inner)

    def forward(self, x):
        x = x + self.attn1(x)
        return x + self.ffn(x)


class _Model(nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.blocks = nn.ModuleList(_Block() for _ in range(n))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@pytest.fixture(autouse=True)
def _count(monkeypatch):
    original = kept_linear._linear

    def counted(x, weight, bias):
        CALLS["linear"] += 1
        return original(x, weight, bias)

    monkeypatch.setattr(kept_linear, "_linear", counted)
    CALLS["linear"] = 0


def _run(model):
    torch.manual_seed(1)
    x = torch.randn(2, 12, 16, requires_grad=True)
    CALLS["linear"] = 0
    model(x).square().sum().backward()
    return CALLS["linear"], [x.grad] + [p.grad for p in model.parameters()]


def _models():
    torch.manual_seed(0)
    reference = _Model()
    full, keep = _Model(), _Model()
    full.load_state_dict(reference.state_dict())
    keep.load_state_dict(reference.state_dict())
    for model in (full, keep):
        assert kept_linear.install(model, ffn_up=True, qkv=True, log_prefix="[test]") == 4
    helpers.apply_full_layer_checkpointing_to_layers(full, list(full.blocks))
    ac.apply_keeping_self_attention(
        helpers,
        keep,
        ("blocks",),
        log_prefix="[test]",
        extra_ops=kept_linear.routed_ops(keep),
        reuse_safe_ops=kept_linear.REUSE_SAFE_OPS,
    )
    return reference, full, keep


def test_routed_linears_run_once_with_unchanged_gradients():
    reference, full, keep = _models()
    calls_ref, grads_ref = _run(reference)
    calls_full, grads_full = _run(full)
    calls_keep, grads_keep = _run(keep)
    # Two blocks with two routed linears each: full AC runs them in the forward and again in the recompute.
    assert (calls_ref, calls_full, calls_keep) == (0, 8, 4)
    for g_ref, g_keep, g_full in zip(grads_ref, grads_keep, grads_full):
        torch.testing.assert_close(g_keep, g_ref)
        torch.testing.assert_close(g_full, g_ref)


def test_compiled_block_keeps_the_routed_linears():
    """The compiled block calls the op through the dispatcher, so the policy keeps its output, with no graph break."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    reference, _, keep = _models()
    for block in keep.blocks:
        block._checkpoint_wrapped_module.compile()
    _, grads_ref = _run(reference)
    calls_keep, grads_keep = _run(keep)
    assert counters["stats"]["unique_graphs"] >= 1
    assert not counters["graph_break"]
    assert calls_keep == 4
    for g_ref, g_keep in zip(grads_ref, grads_keep):
        torch.testing.assert_close(g_keep, g_ref)


def test_only_plain_linears_are_routed():
    class _Subclass(nn.Linear):
        pass

    assert kept_linear.route(nn.Linear(4, 4))
    assert not kept_linear.route(_Subclass(4, 4))
    assert not kept_linear.route(nn.Identity())


def test_kept_linear_matches_linear_without_bias():
    torch.manual_seed(2)
    x = torch.randn(3, 5, 8, requires_grad=True)
    weight = torch.randn(6, 8, requires_grad=True)
    y = torch.ops.primus_automodel.kept_linear(x, weight, None)
    y.square().sum().backward()
    gx, gw = x.grad.clone(), weight.grad.clone()
    x.grad = weight.grad = None
    torch.nn.functional.linear(x, weight).square().sum().backward()
    torch.testing.assert_close(gx, x.grad)
    torch.testing.assert_close(gw, weight.grad)


def test_a_routed_linear_under_autocast_matches_nn_linear():
    """Under bf16 autocast an fp32 routed linear computes in bf16, as nn.Linear does, and its backward runs."""
    torch.manual_seed(3)
    ref = nn.Linear(8, 6)
    routed = nn.Linear(8, 6)
    routed.load_state_dict(ref.state_dict())
    assert kept_linear.route(routed)
    x = torch.randn(4, 8)
    outs, grads = [], []
    for lin in (ref, routed):
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = lin(xi)
        y.float().square().sum().backward()
        outs.append(y)
        grads.append([xi.grad, lin.weight.grad, lin.bias.grad])
    assert outs[0].dtype == outs[1].dtype == torch.bfloat16
    torch.testing.assert_close(outs[1], outs[0], rtol=1e-2, atol=1e-2)
    for a, b in zip(grads[1], grads[0]):
        assert a.dtype == b.dtype
        torch.testing.assert_close(a, b, rtol=1e-2, atol=1e-2)


def _traceable_fp8_linear(delayed_scaling):
    """A TraceableFloat8Linear as far as routing reads it (the class and delayed_scaling); the constructor needs
    Primus-Turbo, which queries the device when it is imported."""
    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        TraceableFloat8Linear,
    )

    linear = TraceableFloat8Linear.__new__(TraceableFloat8Linear)
    nn.Module.__init__(linear)
    linear.delayed_scaling = delayed_scaling
    return linear


def test_traceable_fp8_linears_are_routed_to_the_fp8_ops():
    dynamic, delayed = _traceable_fp8_linear(False), _traceable_fp8_linear(True)
    assert kept_linear.route(dynamic)
    assert kept_linear.route(delayed)
    assert dynamic.forward.__func__ is kept_linear._kept_fp8_forward
    assert delayed.forward.__func__ is kept_linear._kept_fp8_delayed_forward


_BF16_OP = "primus_automodel::kept_linear.default"
_FP8_OP = "primus_automodel::kept_fp8_linear.default"
_FP8_DELAYED_OP = "primus_automodel::kept_fp8_linear_delayed.default"


@pytest.mark.parametrize(
    "ffn_up, want, keep_safe",
    [
        ("bf16", (_BF16_OP,), False),
        ("fp8", (_BF16_OP, _FP8_OP), True),
        ("fp8_delayed", (_BF16_OP, _FP8_OP, _FP8_DELAYED_OP), True),
    ],
)
def test_the_policy_gets_only_the_ops_the_routed_linears_call(ffn_up, want, keep_safe):
    """A BF16 run passes only the op declared safe from Inductor's reuse, so its blocks compile with Inductor's
    settings; routed FP8 linears add their ops, which are not declared safe, so the blocks compile keep-safe. A
    delayed-scaling linear's eval forwards call the dynamic op, so it adds both."""
    model = _Model()
    assert kept_linear.routed_ops(model) == ()
    if ffn_up != "bf16":
        for block in model.blocks:
            block.ffn.net[0].proj = _traceable_fp8_linear(ffn_up == "fp8_delayed")
    assert kept_linear.install(model, ffn_up=True, qkv=True, log_prefix="[test]") == 4
    assert kept_linear.routed_ops(model) == want
    ac.apply_keeping_self_attention(
        helpers,
        model,
        ("blocks",),
        log_prefix="[test]",
        extra_ops=kept_linear.routed_ops(model),
        reuse_safe_ops=kept_linear.REUSE_SAFE_OPS,
    )
    assert ["compile" in vars(block._checkpoint_wrapped_module) for block in model.blocks] == [keep_safe] * 2


def test_every_kept_op_is_registered_for_the_policy():
    assert len(ac.resolve_ops(kept_linear.KEPT_LINEAR_OPS)) == len(kept_linear.KEPT_LINEAR_OPS)
