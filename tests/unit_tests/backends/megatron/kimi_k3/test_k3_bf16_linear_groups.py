###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_gemm_k3_bf16_linears``: which K3 linear groups stay on the TE linears under ``use_turbo_gemm``."""

from types import SimpleNamespace

import pytest

from tests.utils import skip_if_no_cuda

pytest.importorskip("megatron.core")
pytest.importorskip("transformer_engine")
# the provider's import chain initializes the GPU (as in test_turbo_fp8_weight_cache_pad.py)
skip_if_no_cuda()

from megatron.core.extensions.transformer_engine import (  # noqa: E402
    TEColumnParallelLinear,
    TELinear,
    TERowParallelLinear,
)

from primus.backends.megatron.core.extensions.transformer_engine_spec_provider import (  # noqa: E402
    KimiK3SpecProvider,
    _k3_bf16_linear_groups,
)
from primus.backends.megatron.core.models.kimi_k3 import (  # noqa: E402
    kimi_k3_layer_specs,
)
from primus.backends.megatron.core.transformer.kimi_k3.moe import (  # noqa: E402
    k3_moe_specs,
)


def _provider(**cfg):
    provider = KimiK3SpecProvider()
    provider.cfg = SimpleNamespace(**cfg)
    return provider


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, frozenset()),
        ("", frozenset()),
        ("attn", frozenset({"attn"})),
        ("attn, mlp", frozenset({"attn", "mlp"})),
        (["mlp"], frozenset({"mlp"})),
        ([], frozenset()),
    ],
)
def test_groups_parse(raw, expected):
    assert _k3_bf16_linear_groups(SimpleNamespace(turbo_gemm_k3_bf16_linears=raw)) == expected


def test_groups_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown group"):
        _k3_bf16_linear_groups(SimpleNamespace(turbo_gemm_k3_bf16_linears="attn,router"))


@pytest.mark.parametrize("raw", [False, 0, ["attn", 1], {"attn": True}])
def test_groups_other_types_raise(raw):
    with pytest.raises(ValueError, match="list of group names or a comma-separated string"):
        _k3_bf16_linear_groups(SimpleNamespace(turbo_gemm_k3_bf16_linears=raw))


def test_default_is_the_provider_itself():
    provider = _provider(use_turbo_gemm=True)
    assert provider.k3_linears("attn") is provider
    assert provider.k3_linears("mlp") is provider


def test_without_turbo_gemm_nothing_changes():
    provider = _provider(use_turbo_gemm=False, turbo_gemm_k3_bf16_linears="attn")
    with pytest.warns(UserWarning, match="changes nothing"):
        assert provider.k3_linears("attn") is provider


def test_listed_group_gets_te_linears_and_the_original_is_untouched():
    provider = _provider(use_turbo_gemm=True, turbo_gemm_k3_bf16_linears="attn", use_turbo_attention=False)
    bf16 = provider.k3_linears("attn")
    assert bf16 is not provider
    assert bf16.cfg.use_turbo_gemm is False
    assert provider.cfg.use_turbo_gemm is True
    assert bf16.column_parallel_linear() is TEColumnParallelLinear
    assert bf16.row_parallel_linear() is TERowParallelLinear
    assert bf16.linear() is TELinear
    assert provider.k3_linears("mlp") is provider


def test_unknown_slot_group_raises():
    with pytest.raises(ValueError, match="unknown K3 linear group"):
        _provider(use_turbo_gemm=True).k3_linears("router")


class _Linears:
    """Linear classes tagged with the group that handed them out."""

    def __init__(self, tag):
        self.column = type(f"{tag}Column", (), {})
        self.row = type(f"{tag}Row", (), {})
        self.plain = type(f"{tag}Linear", (), {})

    def column_parallel_linear(self):
        return self.column

    def row_parallel_linear(self):
        return self.row

    def linear(self):
        return self.plain

    def core_attention(self):
        return _Other

    def layer_norm(self, rms_norm=True, for_qk=False):
        return _Other


class _Other:
    def __init__(self, *args, k_channels=None, **kwargs):
        pass


class _RoutingProvider(_Linears):
    """A provider whose ``k3_linears`` groups hand out their own classes, to see which slot takes which group."""

    def __init__(self):
        super().__init__("ungrouped")
        self.groups = {group: _Linears(group) for group in ("attn", "mlp")}

    def k3_linears(self, group):
        return self.groups[group]

    def column_parallel_linear_with_gather_output(self):
        return _Other

    def k3_mlp_activation_func(self):
        return None

    def k3_grouped_mlp_modules(self, **kwargs):
        return _Other, None

    def k3_norm_module(self):
        return _Other


def test_kda_projections_take_the_attn_group():
    provider = _RoutingProvider()
    attn = provider.groups["attn"]

    sub = kimi_k3_layer_specs._build_kda_spec(config=None, provider=provider).submodules

    assert {sub.q_proj, sub.k_proj, sub.v_proj, sub.f_b_proj, sub.b_proj, sub.g_proj} == {attn.column}
    assert sub.o_proj is attn.row
    # gather_output needs Megatron's own column-parallel linear, outside the groups
    assert sub.f_a_proj is _Other


def test_mla_projections_take_the_attn_group():
    provider = _RoutingProvider()
    attn = provider.groups["attn"]
    config = SimpleNamespace(normalization="RMSNorm", mla_use_output_gate=True)

    sub = kimi_k3_layer_specs._build_full_attention_spec(config=config, provider=provider).submodules

    assert {sub.linear_q_proj, sub.linear_q_up_proj, sub.linear_kv_up_proj, sub.linear_o_gate} == {
        attn.column
    }
    assert sub.linear_q_down_proj is attn.plain
    assert sub.linear_kv_down_proj is attn.plain
    assert sub.linear_proj is attn.row


def test_dense_mlp_takes_the_mlp_group():
    provider = _RoutingProvider()
    mlp = provider.groups["mlp"]

    sub = kimi_k3_layer_specs._build_dense_mlp_spec(config=None, provider=provider).submodules

    assert (sub.linear_fc1, sub.linear_fc2) == (mlp.column, mlp.row)


def test_shared_experts_take_the_mlp_group(monkeypatch):
    monkeypatch.setattr(k3_moe_specs, "_mega_moe_requested", lambda: False)
    provider = _RoutingProvider()
    mlp = provider.groups["mlp"]

    spec = k3_moe_specs.build_stable_latent_moe_spec(
        config=SimpleNamespace(moe_grouped_gemm=True), provider=provider
    )

    shared = spec.submodules.shared_experts.submodules
    assert (shared.linear_fc1, shared.linear_fc2) == (mlp.column, mlp.row)
