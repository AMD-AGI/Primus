###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_gemm_k3_bf16_linears``: which K3 linear groups stay on the TE linears under ``use_turbo_gemm``."""

from types import SimpleNamespace

import pytest

pytest.importorskip("megatron.core")
pytest.importorskip("transformer_engine")

from megatron.core.extensions.transformer_engine import (  # noqa: E402
    TEColumnParallelLinear,
    TELinear,
    TERowParallelLinear,
)

from primus.backends.megatron.core.extensions.transformer_engine_spec_provider import (  # noqa: E402
    KimiK3SpecProvider,
    _k3_bf16_linear_groups,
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
