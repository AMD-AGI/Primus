###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_deepep_fp8_early_amax``'s patch of ``MoELayer.route``: it hands the router's input to the
dispatcher before routing, only in training and without latent projections, and applying it twice
wraps once."""

import sys
import types
from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches.turbo.moe_dispatcher_patches import (
    patch_moe_fp8_early_amax,
)


@pytest.fixture
def moe_layer(monkeypatch):
    """A stand-in ``megatron.core.transformer.moe.moe_layer`` whose ``MoELayer.route`` records calls."""
    calls = []

    class MoELayer:
        def route(self, hidden_states, padding_mask=None):
            calls.append(("route", hidden_states))
            return "probs", "routing_map"

    module = types.ModuleType("megatron.core.transformer.moe.moe_layer")
    module.MoELayer = MoELayer
    package = types.ModuleType("megatron.core.transformer.moe")
    package.moe_layer = module
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.moe", package)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.moe.moe_layer", module)
    return module, calls


def _layer(calls, training=True, moe_latent_size=None, dispatcher=True):
    token_dispatcher = SimpleNamespace()
    if dispatcher:
        token_dispatcher.start_fp8_dispatch_amax = lambda x: calls.append(("start", x))
    return SimpleNamespace(
        token_dispatcher=token_dispatcher,
        training=training,
        config=SimpleNamespace(moe_latent_size=moe_latent_size),
    )


def test_route_starts_the_amax_before_routing_once_even_if_patched_twice(moe_layer):
    module, calls = moe_layer
    patch_moe_fp8_early_amax(None)
    wrapped = module.MoELayer.route
    patch_moe_fp8_early_amax(None)
    assert module.MoELayer.route is wrapped

    assert module.MoELayer.route(_layer(calls), "x", padding_mask=None) == ("probs", "routing_map")
    assert calls == [("start", "x"), ("route", "x")]


@pytest.mark.parametrize(
    "layer_kwargs",
    [{"training": False}, {"moe_latent_size": 128}, {"dispatcher": False}],
)
def test_route_does_not_start_the_amax_outside_its_case(moe_layer, layer_kwargs):
    module, calls = moe_layer
    patch_moe_fp8_early_amax(None)
    module.MoELayer.route(_layer(calls, **layer_kwargs), "x")
    assert calls == [("route", "x")]
