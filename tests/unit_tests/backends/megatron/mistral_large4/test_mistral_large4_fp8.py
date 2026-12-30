###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 FP8 training: Megatron's precision context entered per layer in the port's own
block loop and in its recompute chunks (and their replay in backward), as TransformerBlock does;
delayed scaling around the whole loop; the experts-only selection (fp8_experts_only); FP4 refused.
CPU only: the context is a recording stand-in for megatron.core.fp8_utils.get_fp8_context."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

# isort: split
# the modules under test import Megatron-LM: skip (not error) where it is not installed
pytest.importorskip("megatron.core")
# isort: split

from primus.backends.megatron.core.models.mistral_large4 import (
    mistral_large4_block as blkmod,
)

ACTIVE = []  # the FP8 contexts entered and not yet left (layer index, -1 for the whole block)
ENTERED = []  # every entry, in order


@contextlib.contextmanager
def _recording_context(config, layer_no=-1, is_init=False):
    ENTERED.append(layer_no)
    ACTIVE.append(layer_no)
    try:
        yield
    finally:
        ACTIVE.pop()


def _attention(idx):
    return SimpleNamespace(layer_idx=idx, index_source_idx=idx, consumes_kv=False, stores_kv=False)


def _block(monkeypatch, n=4, recompute=None, recipe="tensorwise", fp8="e4m3", experts_only=False):
    layers = [SimpleNamespace(layer_number=i + 1, self_attention=_attention(i)) for i in range(n)]
    blk = blkmod.MistralLarge4TransformerBlock.__new__(blkmod.MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk)
    blk.layers = layers
    blk.pre_process = True
    blk.final_layernorm = None
    blk.config = SimpleNamespace(
        sequence_parallel=False,
        recompute_granularity="full" if recompute else None,
        recompute_method=recompute,
        recompute_num_layers=2,
        distribute_saved_activations=False,
        fp8=fp8,
        fp4=None,
        fp8_recipe=recipe,
        fp8_experts_only=experts_only,
        fp8_param=False,
    )
    blk.training = True
    ctx = {"topk": {}, "keep": {}}
    monkeypatch.setattr(blk, "_split_input", lambda h: (h, None))
    monkeypatch.setattr(blk, "_join_output", lambda h, lat: h)
    monkeypatch.setattr(blk, "_context", lambda *a: ctx)
    monkeypatch.setattr(blkmod.fp8_utils, "get_fp8_context", _recording_context)
    ran = []

    def run_layer(layer, h, latent, c, *a):
        ran.append((layer.self_attention.layer_idx, list(ACTIVE)))
        return h + 1, None

    monkeypatch.setattr(blk, "_run_layer", run_layer)
    replays = []

    def checkpoint(run, *args):  # Megatron's checkpoint: forward now, the same run again in backward
        replays.append((run, args))
        return run(*args)

    monkeypatch.setattr(blk, "_checkpoint", checkpoint)
    ENTERED.clear()
    ACTIVE.clear()
    return blk, ran, replays


@pytest.mark.parametrize("recipe", ["tensorwise", "blockwise"])
@pytest.mark.parametrize("recompute", [None, "uniform", "block"])
def test_each_layer_runs_in_its_own_fp8_context(monkeypatch, recipe, recompute):
    """Every layer runs inside get_fp8_context(config, layer_number - 1), entered per layer (not one
    context for the block), with and without full recompute; a recompute chunk's replay in backward
    enters it again for each layer it recomputes."""
    blk, ran, replays = _block(monkeypatch, recompute=recompute, recipe=recipe)
    out = blk.forward(torch.zeros(3, 1, 2), None)
    assert torch.equal(out, torch.full((3, 1, 2), 4.0))
    assert ran == [(i, [i]) for i in range(4)]
    assert ENTERED == [0, 1, 2, 3] and ACTIVE == []
    if recompute:
        assert replays  # the chunks were checkpointed
        ran.clear()
        ENTERED.clear()
        for run, args in reversed(replays):  # backward: last chunk first
            run(*args)
        recomputed = {i: active for i, active in ran}
        checkpointed = {i for run, args in replays for i in range(4)} if recompute == "uniform" else {0, 1}
        assert set(recomputed) == checkpointed
        assert all(recomputed[i] == [i] for i in recomputed)


def test_delayed_scaling_enters_one_context_around_the_loop(monkeypatch):
    """Delayed scaling: one context around the whole loop (layer_no -1), none per layer, as
    TransformerBlock.forward."""
    blk, ran, _ = _block(monkeypatch, recipe="delayed")
    blk.forward(torch.zeros(3, 1, 2), None)
    assert ENTERED == [-1]
    assert ran == [(i, [-1]) for i in range(4)]


def test_bf16_enters_no_fp8_context(monkeypatch):
    blk, ran, _ = _block(monkeypatch, fp8=None)
    blk.forward(torch.zeros(3, 1, 2), None)
    assert ENTERED == [] and ran == [(i, []) for i in range(4)]


def test_experts_only_puts_only_the_routed_experts_in_the_context(monkeypatch):
    """fp8_experts_only: no per-layer context around the layer; each MoE layer's routed experts
    enter their layer's context in their own forward (so a recompute of the layer enters it too);
    a dense layer (no experts) never enters it."""
    blk, ran, _ = _block(monkeypatch, experts_only=True)
    seen = []

    class Experts(torch.nn.Module):
        def forward(self, x, tokens_per_expert=None, probs=None):
            seen.append(list(ACTIVE))
            return x * 2, None

    for layer in blk.layers[1:]:  # layer 0 is dense
        layer.mlp = SimpleNamespace(experts=Experts())
    blk.layers[0].mlp = SimpleNamespace()
    blk._experts_in_fp8_context()
    blk._experts_in_fp8_context()  # idempotent: a second call nests no second context
    blk.forward(torch.zeros(3, 1, 2), None)
    assert ENTERED == [] and ran == [(i, []) for i in range(4)]  # attention, norms, router: no FP8
    for layer in blk.layers[1:]:
        out, bias = layer.mlp.experts(torch.ones(2))
        assert torch.equal(out, torch.full((2,), 2.0)) and bias is None
    assert seen == [[1], [2], [3]] and ACTIVE == []


def _cfg(**kw):
    base = dict(fp8=None, fp4=None, fp8_recipe="tensorwise", fp8_experts_only=False, fp8_param=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_check_precision():
    blkmod.check_precision(_cfg())
    blkmod.check_precision(_cfg(fp8="e4m3", fp8_recipe="blockwise"))
    blkmod.check_precision(_cfg(fp8="hybrid", fp8_recipe="tensorwise", fp8_experts_only=True))
    with pytest.raises(NotImplementedError, match="FP4"):
        blkmod.check_precision(_cfg(fp4="e2m1"))
    with pytest.raises(ValueError, match="needs fp8"):
        blkmod.check_precision(_cfg(fp8_experts_only=True))
    with pytest.raises(ValueError, match="per-layer FP8 recipe"):
        blkmod.check_precision(_cfg(fp8="hybrid", fp8_recipe="delayed", fp8_experts_only=True))
    with pytest.raises(ValueError, match="fp8_param"):
        blkmod.check_precision(_cfg(fp8="e4m3", fp8_experts_only=True, fp8_param=True))


def test_checkpoint_uses_te_under_fp8(monkeypatch):
    """A recompute chunk is checkpointed with TE's checkpoint under FP8 (it restores the FP8 state
    for the recompute), with tensor_parallel.checkpoint otherwise, as Megatron's recompute."""
    blk = blkmod.MistralLarge4TransformerBlock.__new__(blkmod.MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk)
    blk.pg_collection = SimpleNamespace(tp="tp-group")
    calls = []
    monkeypatch.setattr(
        blkmod, "te_checkpoint", lambda run, dist, rng, tp, *a: calls.append(("te", tp)) or run(*a)
    )
    monkeypatch.setattr(
        blkmod.tensor_parallel, "checkpoint", lambda run, dist, *a: calls.append(("tp", None)) or run(*a)
    )
    blk.config = SimpleNamespace(fp8="e4m3", distribute_saved_activations=False)
    assert blk._checkpoint(lambda x: x + 1, 1) == 2
    blk.config = SimpleNamespace(fp8=None, distribute_saved_activations=False)
    assert blk._checkpoint(lambda x: x + 1, 1) == 2
    assert calls == [("te", "tp-group"), ("tp", None)]


def test_scoped_context_restores_the_fp8_state(monkeypatch):
    """_Scoped restores the global FP8 state (TE's autocast state and Primus-Turbo's flags) on exit,
    also when the context's own exit leaves it on (Primus's FP8 context on TE 2.15+), and on an
    exception."""
    import sys
    import types

    class State:
        on = False

    class TE:
        @staticmethod
        def get_autocast_state():
            return (State.on,)

        @staticmethod
        def set_autocast_state(s):
            (State.on,) = s

    class Turbo:
        PRIMUS_TURBO_FP8_ENABLED = False
        PRIMUS_TURBO_FP4_ENABLED = False
        PRIMUS_TURBO_QUANT_CONFIG = None

    fp8_mod = types.ModuleType("transformer_engine.pytorch.fp8")
    fp8_mod.FP8GlobalStateManager = TE
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.fp8", fp8_mod)
    turbo_mod = types.ModuleType("primus.backends.megatron.core.extensions.primus_turbo")
    turbo_mod.PrimusTurboLowPrecisionGlobalStateManager = Turbo
    monkeypatch.setitem(sys.modules, "primus.backends.megatron.core.extensions.primus_turbo", turbo_mod)
    # _fp8_state is resolved once per process (lru_cache): resolve it again with these stand-ins,
    # and drop that result after the test
    blkmod._fp8_state.cache_clear()
    try:
        _check_scoped_restores(State, Turbo)
    finally:
        blkmod._fp8_state.cache_clear()


def test_fp8_state_retries_a_failed_turbo_import(monkeypatch):
    """An installed Primus-Turbo whose state manager fails to import once is not given up for the
    process: the next _fp8_state call imports it again and then tracks its flags."""
    import importlib.util
    import sys
    import types

    class TE:
        get_autocast_state = staticmethod(lambda: None)
        set_autocast_state = staticmethod(lambda s: None)

    class Turbo:
        PRIMUS_TURBO_FP8_ENABLED = True
        PRIMUS_TURBO_FP4_ENABLED = False
        PRIMUS_TURBO_QUANT_CONFIG = None

    fp8_mod = types.ModuleType("transformer_engine.pytorch.fp8")
    fp8_mod.FP8GlobalStateManager = TE
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.fp8", fp8_mod)
    name = "primus.backends.megatron.core.extensions.primus_turbo"
    monkeypatch.setitem(sys.modules, name, None)  # the import fails
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        blkmod.importlib.util,
        "find_spec",
        lambda n, *a: object() if n == "primus_turbo" else real_find_spec(n, *a),
    )
    blkmod._fp8_state.cache_clear()
    try:
        save, _ = blkmod._fp8_state()
        assert save()[1] is None  # Turbo's flags not tracked by this result
        turbo_mod = types.ModuleType(name)
        turbo_mod.PrimusTurboLowPrecisionGlobalStateManager = Turbo
        monkeypatch.setitem(sys.modules, name, turbo_mod)
        save, _ = blkmod._fp8_state()
        assert save()[1]["PRIMUS_TURBO_FP8_ENABLED"] is True
        assert blkmod._fp8_state()[0] is save  # kept once resolved
        # a lasting failure: tried _FP8_STATE_RETRIES times, then the TE-only result is kept (no
        # failing import per _Scoped on the hot path)
        blkmod._fp8_state.cache_clear()
        monkeypatch.setitem(sys.modules, name, None)
        for _ in range(blkmod._FP8_STATE_RETRIES):
            save, _ = blkmod._fp8_state()
        assert save()[1] is None and blkmod._fp8_state()[0] is save
    finally:
        blkmod._fp8_state.cache_clear()


def _check_scoped_restores(State, Turbo):

    @contextlib.contextmanager
    def leaky():  # enters FP8 and does not restore it (the stale-attribute exit)
        State.on = True
        Turbo.PRIMUS_TURBO_FP8_ENABLED = True
        Turbo.PRIMUS_TURBO_QUANT_CONFIG = "blockwise"
        yield

    with blkmod._Scoped(leaky()):
        assert State.on and Turbo.PRIMUS_TURBO_FP8_ENABLED
    assert not State.on and not Turbo.PRIMUS_TURBO_FP8_ENABLED and Turbo.PRIMUS_TURBO_QUANT_CONFIG is None
    with pytest.raises(RuntimeError, match="boom"):
        with blkmod._Scoped(leaky()):
            raise RuntimeError("boom")
    assert not State.on and not Turbo.PRIMUS_TURBO_FP8_ENABLED
