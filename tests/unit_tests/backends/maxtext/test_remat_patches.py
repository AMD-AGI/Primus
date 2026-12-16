###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""remat_extra_saved_names applies under every remat policy (no JAX import; run on the torch CI image)."""

import sys
import types

import pytest

from primus.backends.maxtext.patches import remat_patches


@pytest.fixture
def decoder(monkeypatch):
    """A fake NNXDecoder whose policies are tuples, with jax.checkpoint_policies that build tuples."""
    policies = types.SimpleNamespace(
        save_only_these_names=lambda *names: ("only", names),
        save_from_both_policies=lambda a, b: ("both", a, b),
    )
    jax = types.ModuleType("jax")
    jax.checkpoint_policies = policies

    class NNXDecoder:
        def __init__(self, remat_policy, extra):
            self.config = types.SimpleNamespace(remat_policy=remat_policy, remat_extra_saved_names=extra)

        def _effective_remat_policy(self):
            return self.config.remat_policy

        def minimal_policy(self, with_context=False):
            return ("minimal", with_context)

        def get_remat_policy(self):
            name = self.config.remat_policy
            if name in (None, "none", "full"):
                return None
            if name.startswith("minimal"):
                return self.minimal_policy(with_context=name == "minimal_with_context")
            return ("named", name)

    nnx_decoders = types.ModuleType("maxtext.layers.nnx_decoders")
    nnx_decoders.NNXDecoder = NNXDecoder
    layers = types.ModuleType("maxtext.layers")
    layers.nnx_decoders = nnx_decoders
    maxtext = types.ModuleType("maxtext")
    maxtext.layers = layers
    for name, module in {
        "jax": jax,
        "maxtext": maxtext,
        "maxtext.layers": layers,
        "maxtext.layers.nnx_decoders": nnx_decoders,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    remat_patches.patch_remat_extra_saved_names(None)
    return NNXDecoder


def test_full_remat_saves_only_the_extra_names(decoder):
    assert decoder("full", ["deepep_dispatch"]).get_remat_policy() == ("only", ("deepep_dispatch",))


def test_minimal_policy_adds_the_extra_names_once(decoder):
    want = ("both", ("minimal", True), ("only", ("deepep_dispatch",)))
    assert decoder("minimal_with_context", ["deepep_dispatch"]).get_remat_policy() == want


def test_other_named_policies_add_the_extra_names(decoder):
    want = ("both", ("named", "save_dot_with_context_except_mlp"), ("only", ("deepep_dispatch",)))
    assert decoder("save_dot_with_context_except_mlp", ["deepep_dispatch"]).get_remat_policy() == want


@pytest.mark.parametrize("policy", ["full", "minimal", "save_qkv_proj", "none"])
def test_without_extra_names_the_policy_is_unchanged(decoder, policy):
    plain = decoder(policy, [])
    expected = {
        "full": None,
        "none": None,
        "minimal": ("minimal", False),
        "save_qkv_proj": ("named", "save_qkv_proj"),
    }
    assert plain.get_remat_policy() == expected[policy]


def test_no_remat_stays_off(decoder):
    assert decoder("none", ["deepep_dispatch"]).get_remat_policy() is None
