###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The scan-equivalent init patch must rewrite NNXDecoder._init_sequential_generic to build each layer from its own
forked RNG stream, and leave a MaxText that already does so alone (no JAX import; run on the torch CI image)."""

import sys

import pytest

from primus.backends.maxtext.patches import decoder_patches

_DECODER_SOURCE = """
import types


class _Stack:
  def __init__(self, n):
    self.n = n


class _Rngs:
  def __init__(self, label="parent"):
    self.label = label

  def fork(self, split):
    return _Stack(split)


nnx = types.SimpleNamespace(
    split=lambda stack: ("graphdef", list(range(stack.n))),
    merge=lambda graphdef, state: _Rngs(f"slice-{state}"),
)
jax = types.SimpleNamespace(tree=types.SimpleNamespace(map=lambda f, state: f(state)))


class NNXDecoder:
  def __init__(self, num_layers, interval=1):
    self.config = types.SimpleNamespace(num_decoder_layers=num_layers, inhomogeneous_layer_cycle_interval=interval)
    self.built = []

  def _create_and_register_layer(self, layer_cls, rngs, name, lyr, **kwargs):
    self.built.append((lyr, rngs.label))

  def _init_sequential_generic(self, decoder_block_classes, rngs):
    config = self.config
    layer_cls = decoder_block_classes[0]

    for lyr in range(config.num_decoder_layers):
      layer_kwargs = {}
      self._create_and_register_layer(layer_cls, rngs, "layers", lyr, **layer_kwargs)
"""


@pytest.fixture
def fake_decoders(tmp_path, monkeypatch):
    files = {
        "maxtext/__init__.py": "",
        "maxtext/layers/__init__.py": "",
        "maxtext/layers/nnx_decoders.py": _DECODER_SOURCE,
    }
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for name in [m for m in sys.modules if m == "maxtext" or m.startswith("maxtext.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(decoder_patches, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(decoder_patches, "warning_rank_0", lambda *a, **k: None)
    from maxtext.layers import nnx_decoders

    yield nnx_decoders
    for name in [m for m in sys.modules if m == "maxtext" or m.startswith("maxtext.")]:
        sys.modules.pop(name)


def test_each_unscanned_layer_takes_its_own_slice_of_the_forked_rngs(fake_decoders):
    unpatched = fake_decoders.NNXDecoder(3)
    unpatched._init_sequential_generic([object], fake_decoders._Rngs())
    assert unpatched.built == [(0, "parent"), (1, "parent"), (2, "parent")]

    decoder_patches.patch_scan_equivalent_init(None)
    decoder = fake_decoders.NNXDecoder(3)
    decoder._init_sequential_generic([object], fake_decoders._Rngs())
    assert decoder.built == [(0, "slice-0"), (1, "slice-1"), (2, "slice-2")]

    # a block of inhomogeneous layers is not one scan over num_decoder_layers: left as it was
    mixed = fake_decoders.NNXDecoder(3, interval=4)
    mixed._init_sequential_generic([object], fake_decoders._Rngs())
    assert mixed.built == [(0, "parent"), (1, "parent"), (2, "parent")]


def test_a_decoder_that_already_forks_its_layer_rngs_is_left_alone(fake_decoders):
    decoder_patches.patch_scan_equivalent_init(None)
    patched = fake_decoders.NNXDecoder._init_sequential_generic
    decoder_patches.patch_scan_equivalent_init(None)
    assert fake_decoders.NNXDecoder._init_sequential_generic is patched
