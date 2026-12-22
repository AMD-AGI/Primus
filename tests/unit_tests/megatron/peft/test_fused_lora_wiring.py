###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``LoRA.transform`` wiring of ``use_fused_lora`` and ``FusedLoRALinear.forward`` against ``LoRALinear``.

Imports the real ``primus.backends.megatron.peft.lora`` (needs Megatron and Transformer Engine).  The
parallel adapter and the Megatron helpers that need an initialised model-parallel state are replaced by small
stand-ins with the same interface.
"""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytest.importorskip("transformer_engine")
pytest.importorskip("megatron.core")

from primus.backends.megatron.peft import lora as lora_mod  # noqa: E402
from primus.backends.megatron.peft.fused_lora import FUSED_LORA_STATS  # noqa: E402
from primus.backends.megatron.peft.lora_layers import (  # noqa: E402
    FusedLoRALinear,
    LoRALinear,
    TEFusedLoRALinear,
)

K, N, R = 48, 80, 8


class _Adapter(nn.Module):
    """Stand-in for ``ParallelLinearAdapter`` at TP=1: dropout -> linear_in -> linear_out -> * alpha / dim."""

    def __init__(
        self, in_features, out_features, dim, *, dropout=0.0, dropout_position="pre", alpha=None, **_
    ):
        super().__init__()
        self.dim = dim
        self.alpha = alpha if alpha is not None else dim
        self.linear_in = nn.Linear(in_features, dim, bias=False)
        self.linear_out = nn.Linear(dim, out_features, bias=False)
        nn.init.normal_(self.linear_out.weight, std=0.05)  # non-zero so the adapter contributes
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.dropout_position = dropout_position
        self.activation = nn.Identity()
        self.use_a2a = False
        self.disable_sequence_parallel_comm = True

    def forward(self, x):
        if self.dropout_position == "pre":
            x = self.dropout(x)
        out = self.linear_out(self.linear_in(x)) * (self.alpha / self.dim)
        if self.dropout_position == "post":
            out = self.dropout(out)
        return out


class _Base(nn.Module):
    """Frozen base linear with Megatron's ``(output, bias)`` return convention."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(N, K) * 0.05, requires_grad=False)

    def forward(self, x):
        return x @ self.weight.t(), None


@pytest.fixture
def env(monkeypatch):
    FUSED_LORA_STATS.reset()
    state = SimpleNamespace(tp=1, expert=False)
    attrs = SimpleNamespace(
        in_features=K,
        out_features=N,
        input_is_parallel=False,
        disable_tensor_parallel_comm=True,
        disable_sequence_parallel_comm=True,
        base_linear_is_parallel=True,
    )
    monkeypatch.setattr(lora_mod, "ParallelLinearAdapter", _Adapter)
    monkeypatch.setattr(lora_mod, "get_adapter_attributes_from_linear", lambda m, is_expert=False: attrs)
    monkeypatch.setattr(lora_mod, "is_expert_linear", lambda name: state.expert)
    monkeypatch.setattr(lora_mod.parallel_state, "get_tensor_model_parallel_world_size", lambda: state.tp)
    monkeypatch.setattr(lora_mod, "_FUSED_LORA_IGNORED_WARNED", False)
    yield state
    FUSED_LORA_STATS.reset()


def _transform(base=None, **lora_kw):
    lora = lora_mod.LoRA(dim=R, alpha=2 * R, **lora_kw)
    return lora.transform(base or _Base(), name="linear_qkv", prefix="decoder.layers.0.self_attention")


def test_flag_off_keeps_the_stock_wrapper(env):
    wrapped = _transform(use_fused_lora=False)
    assert type(wrapped) is LoRALinear
    assert FUSED_LORA_STATS.summary()["registered_fused_wrappers"] == 0


def test_flag_on_wraps_eligible_layers_and_registers_them(env):
    wrapped = _transform(use_fused_lora=True, dropout=0.1)
    assert type(wrapped) is FusedLoRALinear
    assert wrapped in FUSED_LORA_STATS.registered
    assert FUSED_LORA_STATS.pending(wrapped)


@pytest.mark.parametrize(
    "setup,kw,reason",
    [
        (dict(tp=2), {}, "tp>1"),
        (dict(expert=True), {}, "moe_expert"),
        ({}, dict(dropout=0.1, dropout_position="post"), "dropout_position=post"),
    ],
)
def test_ineligible_layers_keep_the_stock_wrapper(env, setup, kw, reason):
    for key, value in setup.items():
        setattr(env, key, value)
    wrapped = _transform(use_fused_lora=True, **kw)
    assert type(wrapped) is LoRALinear
    assert FUSED_LORA_STATS.static_fallbacks == {reason: 1}
    assert FUSED_LORA_STATS.summary()["registered_fused_wrappers"] == 0


def test_te_op_fuser_takes_precedence_and_warns_once(env, caplog):
    def fuser_base():
        base = _Base()
        base.config = SimpleNamespace(use_transformer_engine_op_fuser=True, cpu_offloading=False)
        return base

    with caplog.at_level(logging.WARNING, logger=lora_mod.logger.name):
        first = _transform(fuser_base(), use_fused_lora=True)
        second = _transform(fuser_base(), use_fused_lora=True)
    assert type(first) is TEFusedLoRALinear and type(second) is TEFusedLoRALinear
    assert FUSED_LORA_STATS.static_fallbacks == {"te_op_fuser": 2}
    assert sum("use_fused_lora is ignored" in r.message for r in caplog.records) == 1


def _pair(dropout=0.0):
    """A stock and a fused wrapper around the same base layer and the same adapter weights."""
    base = _Base()
    adapter = _Adapter(K, N, R, dropout=dropout, alpha=2 * R)
    stock = LoRALinear(base, adapter)
    fused = FusedLoRALinear(base, adapter)
    return stock, fused, adapter


def _fwd_bwd(module, x, adapter):
    x = x.clone().requires_grad_(True)
    out, bias = module(x)
    assert bias is None
    out.float().pow(2).sum().backward()
    grads = [x.grad.clone(), adapter.linear_in.weight.grad.clone(), adapter.linear_out.weight.grad.clone()]
    adapter.zero_grad(set_to_none=True)
    return out.detach(), grads


@pytest.mark.parametrize("training", [True, False])
def test_fused_forward_matches_stock(env, training):
    stock, fused, adapter = _pair(dropout=0.0 if training else 0.3)  # eval mode: dropout is off
    stock.train(training)
    fused.train(training)
    x = torch.randn(6, 4, K)
    ref_out, ref_grads = _fwd_bwd(stock, x, adapter)
    out, grads = _fwd_bwd(fused, x, adapter)
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    for g, r in zip(grads, ref_grads):
        torch.testing.assert_close(g, r, rtol=1e-4, atol=1e-5)


def test_disabled_adapter_returns_the_base_output(env):
    stock, fused, adapter = _pair()
    fused.disable_adapter_layers()
    x = torch.randn(5, K)
    out, _ = fused(x)
    torch.testing.assert_close(out, x @ fused.to_wrap.weight.t())


class _NonContiguousBase(_Base):
    """Returns a transposed (non-contiguous) output: the fused path cannot write into it and falls back."""

    def forward(self, x):
        return (x @ self.weight.t()).t().contiguous().t(), None


def test_runtime_fallback_matches_stock_and_is_reported(env):
    base = _NonContiguousBase()
    adapter = _Adapter(K, N, R, alpha=2 * R)
    stock, fused = LoRALinear(base, adapter), FusedLoRALinear(base, adapter)
    FUSED_LORA_STATS.register(fused, "layer")
    x = torch.randn(5, K)
    out, _ = fused(x)
    ref, _ = stock(x)
    torch.testing.assert_close(out, ref)
    assert FUSED_LORA_STATS.reported
    assert FUSED_LORA_STATS.summary()["first_forward_paths"] == {"fallback:y_not_contiguous": 1}


def test_state_dict_layout_matches_the_stock_wrapper(env):
    stock, fused, _ = _pair()
    assert list(stock.state_dict().keys()) == list(fused.state_dict().keys())
