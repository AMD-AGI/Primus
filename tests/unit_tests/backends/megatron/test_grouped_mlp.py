###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import sys
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.core.transformer.experts import PrimusGroupedMLP


def _grouped_mlp_state(**overrides):
    values = {
        "config": SimpleNamespace(fp8="e4m3", fp4=False),
        "moe_router_padding_for_quantization": False,
        "turbo_grouped_gemm_without_padding": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(fp8="e4m3", fp4=False),
        SimpleNamespace(fp8=None, fp4="e2m1"),
    ],
)
def test_turbo_grouped_gemm_without_padding_skips_explicit_padding_for_low_precision(config):
    mlp = _grouped_mlp_state(config=config)

    assert not PrimusGroupedMLP._use_explicit_quantization_padding(mlp)


def test_disabled_turbo_grouped_gemm_without_padding_keeps_explicit_padding():
    mlp = _grouped_mlp_state(turbo_grouped_gemm_without_padding=False)

    assert PrimusGroupedMLP._use_explicit_quantization_padding(mlp)


@pytest.mark.parametrize(
    "overrides",
    [
        {"config": SimpleNamespace(fp8=None, fp4=False)},
        {"moe_router_padding_for_quantization": True},
    ],
)
def test_explicit_padding_is_not_duplicated(overrides):
    mlp = _grouped_mlp_state(**overrides)

    assert not PrimusGroupedMLP._use_explicit_quantization_padding(mlp)


class _FakeGroupedLinear(torch.nn.Module):
    def __init__(self, name, events):
        super().__init__()
        self.name = name
        self.events = events
        self.register_forward_pre_hook(lambda module, _inputs: events.append(f"{module.name}.pre_hook"))

    def prepare_weights(self, x, turbo_op, weight_role):
        self.events.append(f"{self.name}.prepare_weights({turbo_op}, {weight_role})")
        return x, f"{self.name}.weight", "pattern"


def test_fused_grouped_mlp_runs_linear_pre_hooks_before_preparing_weights():
    events = []
    mlp = SimpleNamespace(
        linear_fc1=_FakeGroupedLinear("fc1", events),
        linear_fc2=_FakeGroupedLinear("fc2", events),
    )
    x = torch.zeros(2, 4)

    out = PrimusGroupedMLP._prepare_fused_grouped_mlp_weights(mlp, x)

    assert events == [
        "fc1.pre_hook",
        "fc2.pre_hook",
        "fc1.prepare_weights(grouped_mlp, fc1)",
        "fc2.prepare_weights(grouped_mlp, fc2)",
    ]
    assert out == (x, "fc1.weight", "fc2.weight", "pattern")


def _fused_mlp_state(events):
    mlp = SimpleNamespace(
        linear_fc1=_FakeGroupedLinear("fc1", events),
        linear_fc2=_FakeGroupedLinear("fc2", events),
        turbo_fused_grouped_gemm=True,
        activation_func=torch.nn.functional.silu,
        activation_recompute=False,
        config=SimpleNamespace(gated_linear_unit=True, activation_func_clamp_value=None),
    )
    mlp._prepare_fused_grouped_mlp_weights = lambda x: PrimusGroupedMLP._prepare_fused_grouped_mlp_weights(
        mlp, x
    )
    return mlp


def test_the_forward_takes_the_weights_prepared_before_the_permute(monkeypatch):
    """prepared_before_permute runs the hooks and prepare_weights on the dispatched tokens; the fused forward inside
    the block hands those weights to the op without preparing again, and one after the block prepares as before.
    """
    from primus.backends.megatron.core.transformer import experts as experts_mod

    calls, events = [], []
    manager = SimpleNamespace(
        is_turbo_fp8_enabled=lambda: True, get_turbo_quant_config=lambda: SimpleNamespace(data=lambda: "cfg")
    )

    def op(x, w1, w2, lens, **kw):
        calls.append((x, w1, w2, kw["fuse_wgrad_accum_pattern"]))
        return x

    monkeypatch.setitem(
        sys.modules,
        "primus.backends.megatron.core.extensions.primus_turbo",
        SimpleNamespace(PrimusTurboLowPrecisionGlobalStateManager=manager),
    )
    monkeypatch.setitem(
        sys.modules, "primus_turbo.pytorch.ops.grouped_mlp_fp8", SimpleNamespace(grouped_mlp_fp8=op)
    )
    monkeypatch.setattr(experts_mod, "is_turbo_fused_grouped_mlp_supported", lambda: (True, None))
    mlp = _fused_mlp_state(events)
    dispatched, permuted, lens = torch.zeros(3, 4), torch.ones(5, 4), torch.tensor([2, 3])
    prepared = [
        "fc1.pre_hook",
        "fc2.pre_hook",
        "fc1.prepare_weights(grouped_mlp, fc1)",
        "fc2.prepare_weights(grouped_mlp, fc2)",
    ]

    with PrimusGroupedMLP.prepared_before_permute(mlp, dispatched) as tokens:
        assert tokens is dispatched
        assert events == prepared
        events.clear()
        PrimusGroupedMLP._forward_with_turbo_fused_grouped_mlp(mlp, permuted, lens, None)
        assert events == [] and calls == [(permuted, "fc1.weight", "fc2.weight", "pattern")]
    assert experts_mod._PREPARED_BEFORE_PERMUTE not in vars(mlp)
    PrimusGroupedMLP._forward_with_turbo_fused_grouped_mlp(mlp, permuted, lens, None)
    assert events == prepared and len(calls) == 2


def test_the_prepared_weights_must_be_taken_inside_the_block_and_never_outlive_it(monkeypatch):
    """prepared_before_permute fails when the experts' forward did not take the weights (it ran unfused, or not at
    all), when an earlier block's weights were left behind, and clears them on any exit, an exception included.
    """
    from primus.backends.megatron.core.transformer import experts as experts_mod

    monkeypatch.setattr(experts_mod, "is_turbo_fused_grouped_mlp_supported", lambda: (True, None))
    mlp = _fused_mlp_state([])
    attr = experts_mod._PREPARED_BEFORE_PERMUTE
    x = torch.zeros(3, 4)

    with pytest.raises(RuntimeError, match="did not take the weights"):
        with PrimusGroupedMLP.prepared_before_permute(mlp, x):
            assert isinstance(vars(mlp)[attr], experts_mod._WeightsPreparedBeforePermute)
    assert attr not in vars(mlp)

    with pytest.raises(ValueError, match="dispatch failed"):
        with PrimusGroupedMLP.prepared_before_permute(mlp, x):
            raise ValueError("dispatch failed")
    assert attr not in vars(mlp)

    vars(mlp)[attr] = experts_mod._WeightsPreparedBeforePermute("w1", "w2", None)
    with pytest.raises(RuntimeError, match="never taken"):
        with PrimusGroupedMLP.prepared_before_permute(mlp, x):
            pass


@pytest.mark.parametrize(
    "fused, supported, choice",
    [
        (False, (True, None), (False, None)),
        (True, (True, None), (True, None)),
        (True, (False, "no"), (False, "no")),
    ],
)
def test_the_fused_path_choice_is_shared(monkeypatch, fused, supported, choice):
    from primus.backends.megatron.core.transformer import experts as experts_mod

    monkeypatch.setattr(experts_mod, "is_turbo_fused_grouped_mlp_supported", lambda: supported)
    assert experts_mod._turbo_fused_grouped_mlp_choice(fused) == choice


@pytest.mark.parametrize("fused, supported", [(False, True), (True, False)])
def test_nothing_is_prepared_before_the_permute_without_the_fused_op(monkeypatch, fused, supported):
    from primus.backends.megatron.core.transformer import experts as experts_mod

    events = []
    monkeypatch.setattr(experts_mod, "is_turbo_fused_grouped_mlp_supported", lambda: (supported, None))
    mlp = _fused_mlp_state(events)
    mlp.turbo_fused_grouped_gemm = fused
    x = torch.zeros(3, 4)

    with PrimusGroupedMLP.prepared_before_permute(mlp, x) as tokens:
        assert tokens is x
    assert events == [] and experts_mod._PREPARED_BEFORE_PERMUTE not in vars(mlp)


class _ProbsFusingActivation:
    """An activation that reports whether it folds the router probability in, and records which entry ran."""

    def __init__(self, fuses_probs):
        self.fuses_probs = fuses_probs
        self.calls = []

    def __call__(self, x):
        self.calls.append("plain")
        return 2 * x

    def forward_with_probs(self, x, probs):
        self.calls.append("with_probs")
        return 3 * x * probs


def _bias_act_state(activation):
    return SimpleNamespace(config=SimpleNamespace(use_te_activation_func=True), activation_func=activation)


def test_bias_act_func_hands_the_probs_to_an_activation_that_fuses_them():
    act = _ProbsFusingActivation(fuses_probs=True)
    x, probs = torch.ones(4, 8), torch.full((4, 1), 0.5)

    out = PrimusGroupedMLP.bias_act_func(_bias_act_state(act), x, None, probs)

    assert act.calls == ["with_probs"]
    torch.testing.assert_close(out, 3 * x * probs)


@pytest.mark.parametrize(
    "fuses_probs, with_bias, with_probs",
    [(False, False, True), (True, True, True), (True, False, False)],
)
def test_bias_act_func_keeps_the_unfused_path(fuses_probs, with_bias, with_probs):
    act = _ProbsFusingActivation(fuses_probs=fuses_probs)
    x = torch.ones(4, 8)
    bias = torch.ones(8) if with_bias else None
    probs = torch.full((4, 1), 0.5) if with_probs else None

    out = PrimusGroupedMLP.bias_act_func(_bias_act_state(act), x, bias, probs)

    assert act.calls == ["plain"]
    expected = 2 * (x + bias if with_bias else x)
    torch.testing.assert_close(out, expected * probs if with_probs else expected)
