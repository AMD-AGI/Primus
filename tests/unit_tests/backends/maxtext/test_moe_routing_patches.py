###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MaxText MoE routing patches: the index helpers compute what the jnp calls they replace compute (JAX), and the
source rewrites land where they should (no JAX import; run on the torch CI image)."""

import sys

import pytest

from primus.backends.maxtext.patches import moe_routing_patches as mrp

_MOE_SOURCE = """
import types

jnp = None


class _CustomVjp:
  def __init__(self, fn):
    self.fn = fn
    self.bwd = None

  def defvjp(self, fwd, bwd):
    self.fwd, self.bwd = fwd, bwd

  def __call__(self, *args):
    return self.fn(*args)


def _sort_activations_custom_fwd(inputs, sort_indices):
  return inputs, sort_indices


def _sort_activations_custom_bwd(residuals, grads):
  sort_indices = residuals
  return _sort_activations_custom(grads, jnp.argsort(sort_indices)), None


_sort_activations_custom = _CustomVjp(lambda inputs, sort_indices: inputs)
_sort_activations_custom.defvjp(_sort_activations_custom_fwd, _sort_activations_custom_bwd)


class RoutedMoE:
  def permute(self, flatten_selected_experts_safe):
    sorted_selected_experts = jnp.argsort(flatten_selected_experts_safe)
    group_size = jnp.bincount(flatten_selected_experts_safe, length=self.num_experts)
    return sorted_selected_experts, group_size

  def unpermute(
      self,
      intermediate,
      sorted_selected_experts,
      weights,
      batch_size,
      sequence_length,
      use_custom_sort_vjp=True,
      group_sizes=None,
      topk_argsort_indices=None,
      tc_routing=None,
      tc_prescaled=False,
      tc_out_3d=False,
  ):
    revert = jnp.argsort(sorted_selected_experts)
    reshaped_weights = weights
    for _ in (0,):
      if True:
        if self.llama4:
          # For Llama4, combine using weights of 1 for selected experts
          reshaped_weights = jnp.ones_like(reshaped_weights)
    return revert, reshaped_weights

  def sparse_matmul(self, routing, intermediate_layer, w_rows, get_wo_gmm_params):
    def _moe_body():
      if routing.tc:
        intermediate_layer = (intermediate_layer * w_rows[:, None]).astype(intermediate_layer.dtype)
      wo_gather_axes, wo_tile_size = get_wo_gmm_params()
      output = self.unpermute(
          intermediate_layer,
          routing.sorted_selected_experts,
          routing.weights,
          batch_size=1,
          sequence_length=1,
          use_custom_sort_vjp=self.config.use_custom_sort_vjp,
          group_sizes=routing.group_sizes,
      )

      return (
          output,
          routing.lb_loss,
      )

    return _moe_body()
"""


@pytest.fixture
def fake_moe(tmp_path, monkeypatch):
    files = {
        "maxtext/__init__.py": "",
        "maxtext/layers/__init__.py": "",
        "maxtext/layers/moe.py": _MOE_SOURCE,
    }
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for name in [m for m in sys.modules if m == "maxtext" or m.startswith("maxtext.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(mrp, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(mrp, "warning_rank_0", lambda *a, **k: None)
    from maxtext.layers import moe

    yield moe
    for name in [m for m in sys.modules if m == "maxtext" or m.startswith("maxtext.")]:
        sys.modules.pop(name)


def test_the_index_math_rewrite_replaces_the_sort_its_inverse_and_the_counts(fake_moe):
    mrp.patch_routing_index_math(None)
    calls = []
    fake_moe._primus_argsort_small_keys = lambda keys, n: calls.append(("argsort", n)) or "sorted"
    fake_moe._primus_bincount_dense = lambda x, n: calls.append(("bincount", n)) or "counts"
    fake_moe._primus_inverse_permutation = lambda perm: calls.append(("inverse", perm)) or "inverse"

    moe = fake_moe.RoutedMoE()
    moe.num_experts, moe.llama4 = 128, False
    assert moe.permute("ids") == ("sorted", "counts")
    assert moe.unpermute(None, "perm", "w", 1, 1)[0] == "inverse"
    # the custom VJP's backward is the rewritten one, registered again
    assert fake_moe._sort_activations_custom.bwd is fake_moe._sort_activations_custom_bwd
    fake_moe._sort_activations_custom.bwd(("indices"), "grads")
    assert calls == [("argsort", 128), ("bincount", 128), ("inverse", "perm"), ("inverse", "indices")]

    # applied once
    mrp.patch_routing_index_math(None)
    assert moe.permute("ids") == ("sorted", "counts")


def test_weights_on_activation_rewrites_the_combine_and_passes_the_prescale_through(fake_moe):
    mrp.patch_weights_on_activation(None)
    unpermute = mrp.any_in_source
    assert unpermute(fake_moe.RoutedMoE, "unpermute", ["if prescaled:"])
    assert unpermute(
        fake_moe.RoutedMoE, "sparse_matmul", ["prescaled=prescale_rows", "moe_weights_on_activation"]
    )

    class _Ones:
        @staticmethod
        def argsort(x):
            return x

        @staticmethod
        def ones_like(x):
            return "ones"

    fake_moe.jnp = _Ones
    moe = fake_moe.RoutedMoE()
    moe.llama4 = False
    assert moe.unpermute(None, "perm", "w", 1, 1, prescaled=True)[1] == "ones"
    assert moe.unpermute(None, "perm", "w", 1, 1)[1] == "w"


def test_the_index_helpers_match_the_jnp_calls_they_replace():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    keys = jax.random.randint(jax.random.PRNGKey(0), (14 * 4096 * 8,), 0, 128)
    assert (mrp.argsort_small_keys(keys, 128) == jnp.argsort(keys, stable=True)).all()
    assert (mrp.bincount_dense(keys, 128) == jnp.bincount(keys, length=128)).all()
    perm = jnp.argsort(keys)
    assert (mrp.inverse_permutation(perm) == jnp.argsort(perm)).all()
    # past 31 bits of key and position the helper falls back to jnp.argsort
    wide = jax.random.randint(jax.random.PRNGKey(1), (1 << 12,), 0, 1 << 20)
    assert (mrp.argsort_small_keys(wide, 1 << 20) == jnp.argsort(wide, stable=True)).all()
