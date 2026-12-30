###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Building Kimi K3's MoE on the fused MegaMoE layer (``k3_mega_moe.py``), without a GPU.

``use_turbo_mega_moe`` makes ``build_stable_latent_moe_spec`` pick ``KimiK3MegaMoE``, which must
run the experts in latent space with ``situ``, the routed-expert norm between them and the up
projection, and the router and shared experts at full width. The Turbo ops and ``TELinear`` are
stubbed: the experts' stages pass their input through.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip(
    "megatron.core.transformer.module",
    reason="megatron.core is not importable in this environment",
)

import megatron.training  # noqa: E402
from megatron.core.transformer.mlp import MLP  # noqa: E402
from megatron.core.transformer.spec_utils import ModuleSpec  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402

from primus.backends.megatron.core.transformer.kimi_k3.moe.k3_stable_latent_moe import (  # noqa: E402
    StableLatentMoE,
    StableLatentMoESubmodules,
)

HIDDEN, LATENT, FFN, EXPERTS = 32, 16, 8, 4
_LOADED = (
    "primus.backends.megatron.core.extensions.mega_moe",
    "primus.backends.megatron.core.transformer.kimi_k3.moe.k3_mega_moe",
)


class _GLUActivation(dict):
    @classmethod
    def situ(cls, beta=4.0, linear_beta=25.0):
        return cls(situ=(beta, linear_beta))


class _TELinear(torch.nn.Linear):
    def __init__(self, input_size, output_size, **kwargs):
        super().__init__(input_size, output_size, bias=kwargs["bias"], dtype=torch.bfloat16)

    def forward(self, x):
        return super().forward(x), None


@pytest.fixture
def k3_mega_moe(monkeypatch):
    """``k3_mega_moe`` imported with the Turbo ops and ``TELinear`` stubbed, dropped again afterwards."""
    for name in (
        "primus_turbo",
        "primus_turbo.pytorch",
        "primus_turbo.pytorch.ops",
        "primus_turbo.pytorch.ops.moe",
    ):
        if name not in sys.modules:
            package = ModuleType(name)
            package.__path__ = []
            monkeypatch.setitem(sys.modules, name, package)
    ops = ModuleType("primus_turbo.pytorch.ops.moe.fused_mega_moe")
    ops.GLUActivation = _GLUActivation
    ops.fused_mega_moe_stage1 = lambda x, *args, **kwargs: (x, None, None)
    ops.fused_mega_moe_stage2 = lambda l1_out, *args, **kwargs: l1_out
    fp8_ops = ModuleType("primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8")
    fp8_ops.fused_mega_moe_fp8_stage1 = fp8_ops.fused_mega_moe_fp8_stage2 = None
    te = ModuleType("megatron.core.extensions.transformer_engine")
    te.TELinear = _TELinear
    for module in (ops, fp8_ops, te):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    # the stubbed modules are dropped again, from sys.modules and from their packages, so a later
    # import of mega_moe gets the real one
    for name in _LOADED:
        monkeypatch.delitem(sys.modules, name, raising=False)
        package, _, attr = name.rpartition(".")
        monkeypatch.delattr(importlib.import_module(package), attr, raising=False)

    from primus.backends.megatron.core.transformer.kimi_k3.moe import k3_mega_moe

    yield k3_mega_moe
    for name in _LOADED:
        sys.modules.pop(name, None)
        package, _, attr = name.rpartition(".")
        if hasattr(sys.modules[package], attr):
            delattr(sys.modules[package], attr)


@pytest.fixture
def args(monkeypatch):
    args = SimpleNamespace(
        enable_primus_turbo=True,
        use_turbo_mega_moe=True,
        turbo_mega_moe_precision="bf16",
        disable_primus_topk_router=False,
    )
    monkeypatch.setattr(megatron.training, "get_args", lambda: args)
    return args


def _config():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=2,
        num_moe_experts=EXPERTS,
        moe_ffn_hidden_size=FFN,
        moe_router_topk=2,
        moe_shared_expert_intermediate_size=FFN,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        use_cpu_initialization=True,
    )
    # KimiK3TransformerConfig's fields
    config.routed_expert_hidden_size = LATENT
    config.latent_moe_use_norm = True
    config.activation_situ_beta = 4.0
    config.activation_situ_linear_beta = 25.0
    config.use_te_activation_func = True  # the K3 recipes' setting: situ in the grouped experts
    return config


def _build(k3_mega_moe, config=None, **submodules):
    submodules = StableLatentMoESubmodules(
        experts=None, shared_experts=_shared_experts, router=_Router, **submodules
    )
    return k3_mega_moe.KimiK3MegaMoE(
        config=config or _config(), submodules=submodules, pg_collection=SimpleNamespace(ep=_EPGroup())
    )


class _Router(torch.nn.Module):
    topk = 2

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, hidden_states, padding_mask=None, **kwargs):
        assert hidden_states.shape[-1] == HIDDEN  # the router scores the full-width hidden state
        return torch.rand(hidden_states.shape[0] * hidden_states.shape[1], EXPERTS), None

    def set_layer_number(self, layer_number):
        self.layer_number = layer_number


class _UnitNorm(torch.nn.Module):
    """A norm that a linear layer cannot commute with, so its place before fc2 shows."""

    widths = []

    def __init__(self, config, hidden_size, eps):
        super().__init__()
        self.widths.append(hidden_size)

    def forward(self, x):
        return x / x.float().norm(dim=-1, keepdim=True).to(x.dtype)


def _shared_experts(**kwargs):
    return torch.nn.Identity()


class _EPGroup:
    def size(self):
        return 1

    def rank(self):
        return 0


def _spec(ep_size):
    from primus.backends.megatron.core.transformer.kimi_k3.moe.k3_moe_specs import (
        build_stable_latent_moe_spec,
    )

    provider = SimpleNamespace(
        k3_grouped_mlp_modules=lambda **kwargs: (torch.nn.Identity, None),
        column_parallel_linear=lambda: torch.nn.Identity,
        row_parallel_linear=lambda: torch.nn.Identity,
        k3_mlp_activation_func=lambda: None,
        k3_norm_module=lambda: _UnitNorm,
    )
    # no groups listed: every K3 linear group is the provider itself
    provider.k3_linears = lambda group: provider
    config = _config()
    config.moe_grouped_gemm = True
    config.expert_model_parallel_size = ep_size
    return build_stable_latent_moe_spec(config=config, provider=provider)


@pytest.mark.parametrize("requested", [True, False])
def test_spec_picks_mega_moe_under_use_turbo_mega_moe(k3_mega_moe, args, requested):
    args.use_turbo_mega_moe = requested
    assert _spec(4).module is (k3_mega_moe.KimiK3MegaMoE if requested else StableLatentMoE)


@pytest.mark.parametrize("ep_size", [1, 16])
def test_spec_refuses_what_the_mega_moe_patches_skip(k3_mega_moe, args, ep_size):
    """The grad-reduce-order and mxfp8 weight-generation patches only apply at 1 < EP <= 8."""
    with pytest.raises(ValueError, match="expert_model_parallel_size"):
        _spec(ep_size)


def test_layer_runs_situ_experts_in_latent_space(k3_mega_moe, args, monkeypatch):
    monkeypatch.setattr(_UnitNorm, "widths", [])
    layer = _build(k3_mega_moe, latent_norm=ModuleSpec(module=_UnitNorm))

    assert layer.experts.fc1_weight.weight.shape == (EXPERTS, 2 * FFN, LATENT)
    assert layer.experts.activation == _GLUActivation.situ(4.0, 25.0)
    assert _UnitNorm.widths == [LATENT]

    hidden_states = torch.randn(5, 3, HIDDEN, dtype=torch.bfloat16)
    out, _ = layer(hidden_states)
    latent = layer.fc1_latent_proj(hidden_states.reshape(15, HIDDEN))[0]
    expected = layer.fc2_latent_proj(layer.routed_expert_norm(latent))[0]
    torch.testing.assert_close(out, expected.reshape(5, 3, HIDDEN) + hidden_states)


def test_checkpoint_has_the_latent_projections_and_the_norm(k3_mega_moe, args, monkeypatch):
    mega_moe = sys.modules["primus.backends.megatron.core.extensions.mega_moe"]
    monkeypatch.setattr(mega_moe, "ensure_metadata_has_dp_cp_group", lambda metadata: metadata or {})
    monkeypatch.setattr(k3_mega_moe, "ensure_metadata_has_dp_cp_group", lambda metadata: metadata or {})
    monkeypatch.setattr(mega_moe.parallel_state, "get_expert_data_parallel_rank", lambda: 0)
    # Megatron's default delegation needs initialized process groups; record which module goes where
    for module in (mega_moe, k3_mega_moe):
        monkeypatch.setattr(module, "sharded_state_dict_default", lambda m, prefix, *args: {prefix: m})
    layer = _build(k3_mega_moe, latent_norm=ModuleSpec(module=_UnitNorm))
    layer.router.sharded_state_dict = lambda prefix, *args: {}
    layer.shared_experts.sharded_state_dict = lambda prefix, *args: {}

    sd = layer.sharded_state_dict("mlp.")
    assert sd["mlp.fc1_latent_proj."] is layer.fc1_latent_proj
    assert sd["mlp.fc2_latent_proj."] is layer.fc2_latent_proj
    assert sd["mlp.routed_expert_norm."] is layer.routed_expert_norm
    assert {"mlp.experts.fc1_weight.weight", "mlp.experts.fc2_weight.weight"} <= set(sd)


def test_layer_refuses_a_turbo_without_situ(k3_mega_moe, args, monkeypatch):
    monkeypatch.delattr(_GLUActivation, "situ")
    with pytest.raises(RuntimeError, match="GLUActivation.situ"):
        _build(k3_mega_moe)


def test_layer_refuses_silu_grouped_experts(k3_mega_moe, args):
    """Without use_te_activation_func the grouped experts run silu, so MegaMoE's situ would differ."""
    config = _config()
    config.use_te_activation_func = False
    with pytest.raises(ValueError, match="use_te_activation_func"):
        _build(k3_mega_moe, config)


def test_layer_refuses_mxfp8_experts(k3_mega_moe, args):
    args.turbo_mega_moe_precision = "mxfp8"
    with pytest.raises(ValueError, match="turbo_mega_moe_precision"):
        _build(k3_mega_moe)


def test_kimi_k3_layer_builds_mega_moe_as_an_moe_layer(k3_mega_moe, args):
    """``KimiK3Layer`` finds the MegaMoE layer class by its module name (importing the module imports Primus-Turbo);
    were the name stale, ``KimiK3MegaMoE`` would be built as a dense FFN without the expert-parallel group."""
    from primus.backends.megatron.core.models.kimi_k3 import kimi_k3_block

    assert kimi_k3_block._MEGA_MOE_MODULE == k3_mega_moe.PrimusTurboMegaMoELayer.__module__
    assert kimi_k3_block._is_moe_layer_class(k3_mega_moe.KimiK3MegaMoE)
    assert kimi_k3_block._is_moe_layer_class(StableLatentMoE)
    assert not kimi_k3_block._is_moe_layer_class(MLP)

    submodules = StableLatentMoESubmodules(
        experts=None, shared_experts=_shared_experts, router=_Router, latent_norm=ModuleSpec(module=_UnitNorm)
    )
    pg_collection = SimpleNamespace(ep=_EPGroup())
    owner = SimpleNamespace(config=_config(), is_mtp_layer=True, layer_number=3)
    mlp = kimi_k3_block.KimiK3Layer._build_mlp(
        owner,
        ModuleSpec(module=k3_mega_moe.KimiK3MegaMoE, submodules=submodules),
        pg_collection=pg_collection,
    )
    assert mlp.ep_group is pg_collection.ep
    assert mlp.is_mtp_layer
    assert mlp.layer_number == mlp.router.layer_number == 3


@pytest.mark.parametrize("model_type, patched", [("kimi_k3", False), ("deepseek_v3", True)])
def test_moe_layer_patch_skips_kimi_k3(monkeypatch, model_type, patched):
    """Rebinding ``MoELayer`` would turn ``StableLatentMoE`` into a MegaMoE subclass once imported after it."""
    from primus.backends.megatron.patches.turbo import mega_moe_patches

    args = SimpleNamespace(
        model_type=model_type, use_turbo_mega_moe=True, bf16=True, expert_model_parallel_size=4
    )
    monkeypatch.setattr(mega_moe_patches, "get_args", lambda ctx: args)
    monkeypatch.setattr(mega_moe_patches, "is_primus_turbo_can_patch", lambda ctx: True)
    assert mega_moe_patches._is_turbo_mega_moe_layer_patched(None) is patched
    assert mega_moe_patches._is_turbo_mega_moe_can_patch(None)  # the other MegaMoE patches still apply
