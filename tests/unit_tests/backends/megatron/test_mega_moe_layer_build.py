# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""Building ``PrimusTurboMegaMoELayer`` the way Megatron builds an MoE layer, without a GPU.

``tests/unit_tests/megatron/moe/test_mega_moe.py`` checks the layer's numerics, but it needs 8 gfx950
GPUs and so never runs in CI. This covers what the constructor and the router call do with
Megatron-core 0.19's MoE spec and with the extra arguments Megatron-LM main passes. The Turbo kernels
are stubbed out: nothing here reaches them.
"""

import collections
import functools
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import megatron.training
import pytest
import torch
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.transformer.moe.moe_layer import MoESubmodules
from megatron.core.transformer.moe.router import InferenceTopKRouter
from megatron.core.transformer.spec_utils import ModuleSpec, get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig

from primus.backends.megatron.core.transformer.moe.router import PrimusTopKRouter

# Megatron's own class: the router patch rebinds the name ``TopKRouter`` inside Megatron's modules.
TopKRouter = PrimusTopKRouter.__bases__[0]

_MEGA_MOE = Path(__file__).resolve().parents[4] / "primus/backends/megatron/core/extensions/mega_moe.py"


def _stub_turbo_packages(mp):
    for name in (
        "primus_turbo",
        "primus_turbo.pytorch",
        "primus_turbo.pytorch.ops",
        "primus_turbo.pytorch.ops.moe",
    ):
        if name not in sys.modules:
            package = ModuleType(name)
            package.__path__ = []
            mp.setitem(sys.modules, name, package)


@pytest.fixture(scope="module")
def mega_moe():
    """``mega_moe.py`` loaded under a private name, with the two Turbo op modules it imports stubbed."""
    with pytest.MonkeyPatch.context() as mp:
        _stub_turbo_packages(mp)
        ops = ModuleType("primus_turbo.pytorch.ops.moe.fused_mega_moe")
        ops.GLUActivation = dict  # records the fields the experts pass
        ops.fused_mega_moe_stage1 = ops.fused_mega_moe_stage2 = None
        fp8_ops = ModuleType("primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8")
        fp8_ops.fused_mega_moe_fp8_stage1 = fp8_ops.fused_mega_moe_fp8_stage2 = None
        mp.setitem(sys.modules, ops.__name__, ops)
        mp.setitem(sys.modules, fp8_ops.__name__, fp8_ops)

        spec = importlib.util.spec_from_file_location("mega_moe_under_test", _MEGA_MOE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def args(monkeypatch):
    """The Megatron args MegaMoE reads; the layer imports ``get_args`` when it needs it."""
    args = SimpleNamespace(turbo_mega_moe_precision="bf16", disable_primus_topk_router=False)
    monkeypatch.setattr(megatron.training, "get_args", lambda: args)
    return args


class _RouterCalled(Exception):
    """Raised by the stub router so ``forward`` stops before the (stubbed) kernels."""


def _stub_router(record):
    class StubRouter(torch.nn.Module):
        topk = 2

        def __init__(self, **kwargs):
            super().__init__()
            record["router"] = kwargs

        def forward(self, hidden_states, padding_mask=None, **kwargs):
            record["route"] = (padding_mask, kwargs)
            raise _RouterCalled

    return StubRouter


def _stub_shared_experts(record):
    def build(**kwargs):
        record["shared_experts"] = kwargs
        return torch.nn.Identity()

    return build


def _config(shared_expert=True, **overrides):
    return TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_ffn_hidden_size=8,
        moe_router_topk=2,
        moe_shared_expert_intermediate_size=8 if shared_expert else None,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        use_cpu_initialization=True,
        **overrides,
    )


class _EPGroup:
    def size(self):
        return 1

    def rank(self):
        return 0


_PG_COLLECTION = SimpleNamespace(ep=_EPGroup())


def _build(mega_moe, submodules, config=None, **kwargs):
    # how Megatron's TransformerLayer builds its MLP: a builder called with keywords only
    builder = functools.partial(mega_moe.PrimusTurboMegaMoELayer, submodules=submodules)
    return builder(config=config or _config(), pg_collection=_PG_COLLECTION, is_mtp_layer=False, **kwargs)


@pytest.mark.parametrize("disable", [False, True], ids=["primus_router", "disable_primus_topk_router"])
def test_router_follows_the_router_patch(mega_moe, args, disable):
    args.disable_primus_topk_router = disable
    # Megatron-core 0.19's GPT MoE spec is a functools.partial whose router is left at the default
    submodules = get_submodules(get_gpt_layer_local_spec(num_experts=4).submodules.mlp)
    for router in (TopKRouter, submodules.router):
        assert mega_moe.mega_moe_router(router) is (router if disable else PrimusTopKRouter)
    for router in (PrimusTopKRouter, InferenceTopKRouter, functools.partial(TopKRouter)):
        assert mega_moe.mega_moe_router(router) is router


@pytest.mark.parametrize("name", ["decoder.layers.3.mlp", None])
def test_build_with_core_v019_layer_arguments(mega_moe, args, name):
    record = {}
    submodules = MoESubmodules(
        experts=None, shared_experts=_stub_shared_experts(record), router=_stub_router(record)
    )
    config = _config()
    layer = _build(mega_moe, submodules, config, name=name)

    assert record["router"] == dict(config=config, pg_collection=_PG_COLLECTION, is_mtp_layer=False)
    expected_name = None if name is None else name + ".shared_experts"
    assert record["shared_experts"] == dict(
        config=config, pg_collection=_PG_COLLECTION, gate=False, name=expected_name
    )
    assert layer.experts.fc1_weight.weight.shape == (4, 2 * 8, 32)  # [experts, 2 * ffn, hidden]


def test_module_spec_shared_experts_are_built_without_a_name(mega_moe, args):
    record = {}

    class SharedExperts(torch.nn.Identity):
        def __init__(self, **kwargs):
            super().__init__()
            record["shared_experts"] = kwargs

    submodules = MoESubmodules(
        experts=None, shared_experts=ModuleSpec(module=SharedExperts), router=_stub_router(record)
    )
    _build(mega_moe, submodules, name="decoder.layers.3.mlp")
    assert "name" not in record["shared_experts"]


def test_shared_experts_builder_required(mega_moe, args):
    submodules = MoESubmodules(experts=None, router=_stub_router({}))
    with pytest.raises(AssertionError, match="Shared experts builder"):
        _build(mega_moe, submodules)
    _build(mega_moe, submodules, config=_config(shared_expert=False))


@pytest.mark.parametrize("threshold", [None, 2])
def test_megatron_main_hash_moe_layer_threshold(mega_moe, args, threshold):
    # Megatron-LM main's TransformerLayer passes it to every MLP builder, None unless hash routing is on
    record = {}
    submodules = MoESubmodules(
        experts=None, shared_experts=_stub_shared_experts(record), router=_stub_router(record)
    )
    _build(mega_moe, submodules, hash_moe_layer_threshold=threshold)
    assert record["router"].get("hash_moe_layer_threshold") == threshold
    assert ("hash_moe_layer_threshold" in record["router"]) == (threshold is not None)


def test_router_gets_only_the_routing_inputs_it_is_given(mega_moe, args):
    record = {}
    submodules = MoESubmodules(
        experts=None, shared_experts=_stub_shared_experts(record), router=_stub_router(record)
    )
    layer = _build(mega_moe, submodules)
    hidden_states = torch.zeros(5, 3, 32, dtype=torch.bfloat16)  # [seq, batch, hidden]
    padding_mask = torch.zeros(3, 5, dtype=torch.bool)  # [batch, seq]

    # Megatron-core 0.19 passes only padding_mask, which the layer hands over sequence-first
    with pytest.raises(_RouterCalled):
        layer(hidden_states, padding_mask=padding_mask)
    routed_mask, router_kwargs = record["route"]
    assert routed_mask.shape == (5, 3) and router_kwargs == {}

    # Megatron-LM main adds the token ids (hash routing) and the packed-sequence params
    input_ids, packed_seq_params = torch.zeros(3, 5, dtype=torch.long), object()
    with pytest.raises(_RouterCalled):
        layer(
            hidden_states, padding_mask=padding_mask, input_ids=input_ids, packed_seq_params=packed_seq_params
        )
    router_kwargs = record["route"][1]
    assert set(router_kwargs) == {"input_ids", "packed_seq_params"}
    assert router_kwargs["input_ids"] is input_ids
    assert router_kwargs["packed_seq_params"] is packed_seq_params


class _StubTELinear(torch.nn.Linear):
    """``TELinear`` as the latent projections call it, on the CPU; records its arguments."""

    built = []

    def __init__(self, input_size, output_size, **kwargs):
        super().__init__(input_size, output_size, bias=kwargs["bias"], dtype=torch.bfloat16)
        self.built.append((input_size, output_size, kwargs))

    def forward(self, x):
        return super().forward(x), None


@pytest.mark.parametrize("name", ["decoder.layers.3.mlp", None])
def test_latent_layer_runs_the_experts_between_megatrons_projections(mega_moe, args, monkeypatch, name):
    """With ``moe_latent_size`` the experts are built and run at that width, between the two duplicated
    projections ``MoELayer`` builds (``moe_layer.py``); the router and shared experts stay at hidden_size."""
    te = ModuleType("megatron.core.extensions.transformer_engine")
    te.TELinear = _StubTELinear
    monkeypatch.setitem(sys.modules, te.__name__, te)
    monkeypatch.setattr(_StubTELinear, "built", [])
    record = {}

    def stage1(x, *args, **kwargs):
        record["expert_input"] = x.shape
        return x, None, None

    monkeypatch.setattr(mega_moe, "fused_mega_moe_stage1", stage1)
    monkeypatch.setattr(mega_moe, "fused_mega_moe_stage2", lambda l1_out, *args, **kwargs: l1_out)

    class Router(torch.nn.Module):
        topk = 2

        def __init__(self, **kwargs):
            super().__init__()

        def forward(self, hidden_states, padding_mask=None, **kwargs):
            record["router_width"] = hidden_states.shape[-1]
            return torch.rand(hidden_states.shape[0] * hidden_states.shape[1], 4), None

    config = _config(moe_latent_size=16)
    submodules = MoESubmodules(experts=None, shared_experts=_stub_shared_experts(record), router=Router)
    layer = _build(mega_moe, submodules, config, name=name)

    assert layer.experts.fc1_weight.weight.shape == (4, 2 * 8, 16)  # [experts, 2 * ffn, latent]
    assert layer.experts.fc2_weight.weight.shape == (4, 16, 8)
    (fc1_in, fc1_out, fc1_kwargs), (fc2_in, fc2_out, fc2_kwargs) = _StubTELinear.built
    assert (fc1_in, fc1_out, fc2_in, fc2_out) == (32, 16, 16, 32)
    for kwargs, init_method, suffix in (
        (fc1_kwargs, config.init_method, ".fc1_latent_proj"),
        (fc2_kwargs, config.output_layer_init_method, ".fc2_latent_proj"),
    ):
        assert kwargs["parallel_mode"] == "duplicated" and kwargs["is_expert"] is False
        assert kwargs["init_method"] is init_method
        assert kwargs["name"] == (None if name is None else name + suffix)

    hidden_states = torch.randn(5, 3, 32, dtype=torch.bfloat16)  # [seq, batch, hidden]
    out, _ = layer(hidden_states)
    assert record["router_width"] == 32
    assert record["expert_input"] == (15, 16)  # the experts get the down-projected tokens
    expected = layer.fc2_latent_proj(layer.fc1_latent_proj(hidden_states.reshape(15, 32))[0])[0]
    torch.testing.assert_close(
        out, expected.reshape(5, 3, 32) + hidden_states
    )  # + the Identity shared experts


def test_latent_layer_refuses_mxfp8_experts(mega_moe, args):
    args.turbo_mega_moe_precision = "mxfp8"
    submodules = MoESubmodules(experts=None, shared_experts=_stub_shared_experts({}), router=_stub_router({}))
    with pytest.raises(NotImplementedError, match="moe_latent_size"):
        _build(mega_moe, submodules, _config(moe_latent_size=16))


@pytest.mark.parametrize(
    "flag, fusion, expected",
    [(None, False, False), (None, True, True), (True, False, True), (False, True, False)],
)
def test_wgrad_accum_fusion_follows_gradient_accumulation_fusion(mega_moe, args, flag, fusion, expected):
    args.turbo_mega_moe_wgrad_accum_fusion = flag
    config = SimpleNamespace(gradient_accumulation_fusion=fusion)
    assert mega_moe.mega_moe_wgrad_accum_fusion(config) is expected


@pytest.mark.parametrize("fsdp_arg", ["use_megatron_fsdp", "use_custom_fsdp"])
@pytest.mark.parametrize("flag", [None, True])
def test_wgrad_accum_fusion_is_off_under_megatron_fsdp(mega_moe, args, fsdp_arg, flag):
    """Megatron-FSDP clears ``grad_added_to_main_grad`` before every backward, so the stages, which
    set it in forward, would have FSDP add their dummy gradient into ``main_grad``."""
    args.turbo_mega_moe_wgrad_accum_fusion = flag
    setattr(args, fsdp_arg, True)
    config = SimpleNamespace(gradient_accumulation_fusion=True)
    assert mega_moe.mega_moe_wgrad_accum_fusion(config) is False


def _stub_stages(calls, takes_pattern):
    """Staged ops that record the ``fuse_wgrad_accum_pattern`` they get; an older Primus-Turbo's take none."""
    if takes_pattern:

        def stage1(x, topk_idx, topk_weights, w1, group, fuse_wgrad_accum_pattern=None):
            calls.append(("stage1", fuse_wgrad_accum_pattern))
            return x, None, None

        def stage2(*args, fc1_bias=None, fc2_bias=None, fuse_wgrad_accum_pattern=None):
            calls.append(("stage2", fuse_wgrad_accum_pattern))
            return args[0]

    else:

        def stage1(x, topk_idx, topk_weights, w1, group):
            calls.append(("stage1", None))
            return x, None, None

        def stage2(*args, fc1_bias=None, fc2_bias=None):
            calls.append(("stage2", None))
            return args[0]

    return stage1, stage2


@pytest.mark.parametrize("takes_pattern", [True, False], ids=["turbo_takes_the_pattern", "older_turbo"])
@pytest.mark.parametrize("fusion", [True, False])
def test_experts_pass_the_wgrad_accum_pattern(mega_moe, args, monkeypatch, takes_pattern, fusion):
    """With the fusion on, both staged ops get ``fuse_wgrad_accum_pattern="megatron"``; off, or with a
    Primus-Turbo whose ops lack the argument, they are called without it and DDP adds the wgrads."""
    calls = []
    stage1, stage2 = _stub_stages(calls, takes_pattern)
    monkeypatch.setattr(mega_moe, "fused_mega_moe_stage1", stage1)
    monkeypatch.setattr(mega_moe, "fused_mega_moe_stage2", stage2)
    args.turbo_mega_moe_wgrad_accum_fusion = fusion
    mega_moe._turbo_stages_take_wgrad_accum.cache_clear()
    try:
        experts = mega_moe.MegaMoEExperts(_config(), 4, 32, 8, _EPGroup())
        x = torch.zeros(3, 32, dtype=torch.bfloat16)
        experts(x, torch.zeros(3, 2, dtype=torch.long), torch.zeros(3, 2))
    finally:
        mega_moe._turbo_stages_take_wgrad_accum.cache_clear()
    pattern = "megatron" if fusion and takes_pattern else None
    assert experts.wgrad_accum_pattern == pattern
    assert calls == [("stage1", pattern), ("stage2", pattern)]


@pytest.mark.parametrize("takes", [True, False], ids=["turbo_takes_them", "older_turbo"])
def test_mxfp8_experts_pass_the_pattern_and_stage1_the_activation(mega_moe, args, monkeypatch, takes):
    """With the fusion on, the mxfp8 experts hand both of their stages ``fuse_wgrad_accum_pattern``, and stage1
    the activation (it checks it before dispatching), when this Primus-Turbo's mxfp8 stages take them; an
    older one is called as before and DDP adds the wgrads."""
    calls = []
    stage2 = _stub_stages(calls, takes)[1]
    if takes:

        def stage1(
            x, topk_idx, topk_weights, w1, group, fuse_wgrad_accum_pattern=None, *, activation="unset"
        ):
            calls.append(("stage1", fuse_wgrad_accum_pattern, activation))
            return x, None, None, None

    else:

        def stage1(x, topk_idx, topk_weights, w1, group):
            calls.append(("stage1", None, "unset"))
            return x, None, None, None

    monkeypatch.setattr(mega_moe, "fused_mega_moe_fp8_stage1", stage1)
    monkeypatch.setattr(mega_moe, "fused_mega_moe_fp8_stage2", stage2)
    args.turbo_mega_moe_wgrad_accum_fusion = True
    mega_moe._turbo_stages_take_wgrad_accum.cache_clear()
    try:
        experts = mega_moe.MegaMoEFP8Experts(_config(), 4, 32, 8, _EPGroup())
        x = torch.zeros(3, 32, dtype=torch.bfloat16)
        experts(x, torch.zeros(3, 2, dtype=torch.long), torch.zeros(3, 2))
    finally:
        mega_moe._turbo_stages_take_wgrad_accum.cache_clear()
    pattern = "megatron" if takes else None
    assert experts.wgrad_accum_pattern == pattern
    assert calls == [("stage1", pattern, experts.activation if takes else "unset"), ("stage2", pattern)]


@pytest.mark.parametrize(
    "experts_cls, gfx1250, clamp, exact",
    [
        ("MegaMoEFP8Experts", True, None, True),  # DeepSeek-V3: plain SwiGLU, computed exactly
        ("MegaMoEFP8Experts", True, 10.0, False),  # a clamp value keeps upstream's rule
        ("MegaMoEFP8Experts", False, None, False),  # other archs keep it
        ("MegaMoEExperts", True, None, False),  # and so do the bf16 experts
    ],
)
def test_mxfp8_experts_on_gfx1250_get_exact_swiglu(
    mega_moe, args, monkeypatch, experts_cls, gfx1250, clamp, exact
):
    """gfx1250's mxfp8 stages take no kernel default: a SiLU config without a clamp reaches them as unclamped
    SwiGLU. Every other case keeps upstream's rule, None, the kernels' SiLU default."""
    monkeypatch.setattr(mega_moe, "is_gfx1250", lambda: gfx1250)
    experts = getattr(mega_moe, experts_cls)(_config(activation_func_clamp_value=clamp), 4, 32, 8, _EPGroup())
    unclamped = dict(gate_clamp_lo=None, gate_clamp_hi=None, up_clamp=None)
    assert experts.activation == (unclamped if exact else None)


def test_mxfp8_experts_on_gfx1250_refuse_an_offset(mega_moe, args, monkeypatch):
    """Those stages compute SwiGLU without an offset: a config with one is refused, not run without it."""
    monkeypatch.setattr(mega_moe, "is_gfx1250", lambda: True)
    with pytest.raises(ValueError, match="glu_linear_offset"):
        mega_moe.MegaMoEFP8Experts(_config(glu_linear_offset=1.0), 4, 32, 8, _EPGroup())


@pytest.fixture
def turbo_balance(monkeypatch):
    """The in-kernel balance's Primus-Turbo names, which ``InKernelBalance`` imports; records the calls of the
    fused op and the gathers."""
    _stub_turbo_packages(monkeypatch)
    ops = ModuleType("primus_turbo.pytorch.ops.moe.fused_mega_moe")
    ops.BalanceConfig = collections.namedtuple("BalanceConfig", "layer slots max_lend")
    ops.fused, ops.gathered = [], []
    ops.fused_mega_moe = lambda *args, **kwargs: ops.fused.append((args, kwargs)) or args[1]
    ops.gather_balance_grads = lambda group=None, layers=None: ops.gathered.append(layers)
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    return ops


def test_in_kernel_balance_marks_the_last_micro_batch_of_every_step(mega_moe, turbo_balance, monkeypatch):
    monkeypatch.setattr(mega_moe, "get_num_microbatches", lambda: 3)
    balance = mega_moe.InKernelBalance(layer=7, slots=4, max_lend=8)
    assert balance.config == (7, 4, 8)
    assert [balance.next_forward() for _ in range(7)] == [False, False, True, False, False, True, False]


def test_in_kernel_balance_reset_restarts_the_count_and_gathers_the_layer(
    mega_moe, turbo_balance, monkeypatch
):
    monkeypatch.setattr(mega_moe, "get_num_microbatches", lambda: 3)
    balance = mega_moe.InKernelBalance(layer=7, slots=4, max_lend=8)
    balance.next_forward()
    balance.reset()
    assert balance.next_microbatch == 0
    assert turbo_balance.gathered == [[7]]


def test_restart_balance_counts_restarts_every_live_balance(mega_moe, turbo_balance, monkeypatch):
    """A replayed or aborted pass of the step's micro-batches does not shift the count of the next one."""
    monkeypatch.setattr(mega_moe, "get_num_microbatches", lambda: 3)
    first = mega_moe.InKernelBalance(layer=7, slots=4, max_lend=8)
    second = mega_moe.InKernelBalance(layer=8, slots=4, max_lend=8)
    first.next_forward()
    second.next_forward()
    second.next_forward()
    mega_moe.restart_balance_counts()
    assert [first.next_forward() for _ in range(3)] == [False, False, True]
    assert [second.next_forward() for _ in range(3)] == [False, False, True]
    assert turbo_balance.gathered == []


def test_in_kernel_balance_refuses_a_layer_number_in_use(mega_moe, turbo_balance):
    first = mega_moe.InKernelBalance(layer=11, slots=4, max_lend=8)
    with pytest.raises(RuntimeError, match="layer number 11"):
        mega_moe.InKernelBalance(layer=11, slots=4, max_lend=8)
    del first  # the number is free again once its layer is gone
    assert mega_moe.InKernelBalance(layer=11, slots=4, max_lend=8).config == (11, 4, 8)


def test_balanced_experts_can_be_given_their_layer_number_again(mega_moe, args, turbo_balance):
    experts = mega_moe.MegaMoEBalancedExperts(_config(), 4, 32, 8, _EPGroup(), slots=4, max_lend=8)
    experts.set_layer_number(12)
    experts.set_layer_number(12)
    assert experts.balance.config == (12, 4, 8)


def test_balanced_experts_reset_needs_a_layer_number(mega_moe, args, turbo_balance):
    experts = mega_moe.MegaMoEBalancedExperts(_config(), 4, 32, 8, _EPGroup(), slots=4, max_lend=8)
    with pytest.raises(RuntimeError, match="layer number"):
        experts.reset_in_kernel_balance()


def test_pp_warmup_resets_the_balances_and_starts_a_new_generation(monkeypatch):
    """The warmup restarts every balanced layer, then starts one new weight generation, so the first step
    plans from its own routing; a model without a balanced layer is left alone."""
    from primus.backends.megatron.patches.pp_warmup_patches import (
        reset_in_kernel_balances,
    )

    _stub_turbo_packages(monkeypatch)
    package = ModuleType("primus_turbo.pytorch.kernels")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, package.__name__, package)
    kernels = ModuleType("primus_turbo.pytorch.kernels.fused_mega_moe")  # the public package
    kernels.__path__ = []
    calls = []
    kernels.advance_weight_generation = lambda: calls.append("advance")
    monkeypatch.setitem(sys.modules, kernels.__name__, kernels)

    class Balanced(torch.nn.Module):
        def reset_in_kernel_balance(self):
            calls.append("reset")

    reset_in_kernel_balances([torch.nn.Sequential(torch.nn.Linear(2, 2))])
    assert calls == []
    reset_in_kernel_balances([torch.nn.Sequential(Balanced(), Balanced())])
    assert calls == ["reset", "reset", "advance"]


def test_in_kernel_balance_needs_a_turbo_with_it(mega_moe, monkeypatch):
    _stub_turbo_packages(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "primus_turbo.pytorch.ops.moe.fused_mega_moe", ModuleType("fused_mega_moe")
    )
    with pytest.raises(RuntimeError, match="in-kernel expert balance"):
        mega_moe.InKernelBalance(layer=1, slots=4, max_lend=8)


def test_balanced_experts_run_the_fused_op_only_for_training_forwards_with_grad(
    mega_moe, args, turbo_balance, monkeypatch
):
    """Training forwards with grad run the balanced fused op and mark the step's last micro-batch; eval and
    a recompute's no-grad forward run the staged ops and do not count."""
    fused, staged = turbo_balance.fused, []
    monkeypatch.setattr(mega_moe, "get_num_microbatches", lambda: 2)
    stage1, stage2 = _stub_stages(staged, takes_pattern=False)
    monkeypatch.setattr(mega_moe, "fused_mega_moe_stage1", stage1)
    monkeypatch.setattr(mega_moe, "fused_mega_moe_stage2", stage2)
    experts = mega_moe.MegaMoEBalancedExperts(_config(), 4, 32, 8, _EPGroup(), slots=4, max_lend=8)
    experts.set_layer_number(3)
    w1, w2 = experts.fc1_weight.weight, experts.fc2_weight.weight
    x = torch.zeros(3, 32, dtype=torch.bfloat16)
    route = (torch.zeros(3, 2, dtype=torch.long), torch.zeros(3, 2))

    with torch.no_grad():  # a recompute's first forward
        experts(x, *route)
    w1.grad_added_to_main_grad = w2.grad_added_to_main_grad = True
    for _ in range(3):
        experts(x, *route)
    assert [kw["gather"] for _, kw in fused] == [False, True, False]
    assert all(kw["balance"] == (3, 4, 8) for _, kw in fused)
    assert fused[0][0][4] is w1 and fused[0][0][5] is w2
    # the staged ops of the no-grad forward marked the weights as accumulated; the balanced op returns dW
    assert not w1.grad_added_to_main_grad and not w2.grad_added_to_main_grad
    experts.eval()
    experts(x, *route)
    assert len(fused) == 3 and len(staged) == 4
    assert experts.balance.next_microbatch == 1

    experts.balance.next_forward()
    experts.reset_in_kernel_balance()
    assert experts.balance.next_microbatch == 0
    assert turbo_balance.gathered == [[3]]


def test_balanced_experts_need_a_layer_number(mega_moe, args, turbo_balance):
    experts = mega_moe.MegaMoEBalancedExperts(_config(), 4, 32, 8, _EPGroup(), slots=4, max_lend=8)
    with pytest.raises(RuntimeError, match="layer number"):
        experts(torch.zeros(3, 32, dtype=torch.bfloat16), None, None)


def test_balanced_experts_refuse_a_bias(mega_moe, args):
    config = _config()
    config.add_bias_linear = True
    with pytest.raises(ValueError, match="add_bias_linear"):
        mega_moe.MegaMoEBalancedExperts(config, 4, 32, 8, _EPGroup(), slots=4, max_lend=8)


@pytest.mark.parametrize("balance", [False, True])
def test_layer_builds_balanced_experts_with_the_option(mega_moe, args, turbo_balance, balance):
    """``turbo_mega_moe_balance`` picks the balanced experts, keyed by the layer number Megatron sets."""
    args.turbo_mega_moe_balance = balance
    args.turbo_mega_moe_balance_slots, args.turbo_mega_moe_balance_max_lend = 2, 5

    class Router(_stub_router({})):
        def set_layer_number(self, layer_number):
            self.layer_number = layer_number

    submodules = MoESubmodules(experts=None, shared_experts=_stub_shared_experts({}), router=Router)
    layer = _build(mega_moe, submodules)
    layer.set_layer_number(6)
    assert type(layer.experts) is (mega_moe.MegaMoEBalancedExperts if balance else mega_moe.MegaMoEExperts)
    assert layer.router.layer_number == 6
    if balance:
        assert layer.experts.balance.config == (6, 2, 5)


def test_mtp_layer_balance_numbers_follow_the_decoder(mega_moe, args, turbo_balance):
    """MTP layers number themselves from 1; the balance offsets them past the decoder, as Megatron's router
    does, so an MTP MoE layer does not share decoder layer 1's balance."""
    args.turbo_mega_moe_balance = True
    args.turbo_mega_moe_balance_slots, args.turbo_mega_moe_balance_max_lend = 4, 8

    class Router(_stub_router({})):
        def set_layer_number(self, layer_number):
            self.layer_number = layer_number

    submodules = MoESubmodules(experts=None, shared_experts=_stub_shared_experts({}), router=Router)
    config = _config()  # num_layers=1
    decoder = _build(mega_moe, submodules, config)
    decoder.set_layer_number(1)
    builder = functools.partial(mega_moe.PrimusTurboMegaMoELayer, submodules=submodules)
    mtp = builder(config=config, pg_collection=_PG_COLLECTION, is_mtp_layer=True)
    mtp.set_layer_number(1)
    assert (decoder.layer_number, mtp.layer_number, mtp.router.layer_number) == (1, 1, 1)
    assert (decoder.experts.balance.config.layer, mtp.experts.balance.config.layer) == (1, 2)


def test_layer_refuses_balance_with_mxfp8_experts(mega_moe, args):
    args.turbo_mega_moe_balance, args.turbo_mega_moe_precision = True, "mxfp8"
    submodules = MoESubmodules(experts=None, shared_experts=_stub_shared_experts({}), router=_stub_router({}))
    with pytest.raises(NotImplementedError, match="turbo_mega_moe_balance"):
        _build(mega_moe, submodules)
