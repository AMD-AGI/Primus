###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MaxText MoE routing patches for the dropless (sorted-token) path.

- ``maxtext.moe.routing_index_math``: the index arithmetic around the expert
  sort computes the same values with cheaper operations. The sort of the token
  copies by expert id packs the id and the position into one int32 key, so the
  sort moves one operand instead of two (a stable argsort, the same
  permutation); the inverse of that permutation, which the unsort and the sort's
  backward need, is a scatter of ``iota`` instead of a second argsort; the
  tokens per expert are a compare-and-reduce instead of a scatter-add that every
  token contends on. On Qwen3-30B-A3B (128 experts, top-8) these took
  milliseconds per layer on MI355X.
- ``maxtext.moe.weights_on_activation``: with ``moe_weights_on_activation:
  true``, the routing weights scale each sorted row's activation before the
  ``wo`` GEMM rather than its ``wo`` output in the combine, which then adds the
  top-k rows. The two are equal (``wo`` is linear and has no bias here); the
  backward of the second needs the ``wo`` output of every token copy for the
  routing weights' gradient, which the first does not keep. Applies when the
  experts run unsharded (no expert or tensor parallelism, no ring of experts),
  as in an FSDP layout.
"""

from primus.backends.maxtext.patches._source_patch_utils import (
    any_in_source,
    rewrite_source,
)
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0


def _import_moe(prefix):
    try:
        from maxtext.layers import moe
    except ImportError as e:
        warning_rank_0(f"{prefix} maxtext.layers.moe not importable; skipped: {e}")
        return None
    return moe


# ---------------------------------------------------------------------------
# routing index math
# ---------------------------------------------------------------------------


def inverse_permutation(perm):
    """``jnp.argsort(perm)`` for a permutation ``perm``: a collision-free scatter of iota."""
    import jax.numpy as jnp

    n = perm.shape[0]
    return jnp.zeros((n,), perm.dtype).at[perm].set(jnp.arange(n, dtype=perm.dtype), unique_indices=True)


def argsort_small_keys(keys, num_classes):
    """A stable ``jnp.argsort`` of a 1D int array with values in ``[0, num_classes)``: key and position packed into
    one int32 and sorted as a single operand. Falls back to ``jnp.argsort`` when the two do not fit in 31 bits.
    """
    import jax
    import jax.numpy as jnp

    n = keys.shape[0]
    idx_bits = max(1, (n - 1).bit_length())
    key_bits = max(1, (num_classes - 1).bit_length())
    if idx_bits + key_bits > 31:
        return jnp.argsort(keys)
    packed = (keys.astype(jnp.int32) << idx_bits) | jnp.arange(n, dtype=jnp.int32)
    return (jax.lax.sort(packed) & ((1 << idx_bits) - 1)).astype(jnp.int32)


def bincount_dense(x, length):
    """``jnp.bincount(x, length=length)`` for values in ``[0, length)``, as a compare-and-reduce."""
    import jax.numpy as jnp

    return jnp.sum((x[:, None] == jnp.arange(length, dtype=x.dtype)[None, :]).astype(jnp.int32), axis=0)


_HELPERS = {
    "_primus_inverse_permutation": inverse_permutation,
    "_primus_argsort_small_keys": argsort_small_keys,
    "_primus_bincount_dense": bincount_dense,
}
_BWD_ANCHOR = "jnp.argsort(sort_indices)"
_SORT_ANCHOR = "jnp.argsort(flatten_selected_experts_safe)"
_COUNT_ANCHOR = "jnp.bincount(flatten_selected_experts_safe, length=self.num_experts)"
_UNSORT_ANCHOR = "jnp.argsort(sorted_selected_experts)"


@register_patch(
    patch_id="maxtext.moe.routing_index_math",
    backend="maxtext",
    phase="setup",
    description="MoE expert sort: packed single-key argsort, inverse permutation by scatter, dense bincount",
    condition=lambda ctx: True,
)
def patch_routing_index_math(ctx: PatchContext) -> None:
    del ctx
    prefix = "[Patch:maxtext.moe.routing_index_math]"
    moe = _import_moe(prefix)
    if moe is None:
        return
    if any_in_source(moe.RoutedMoE, "permute", ["_primus_argsort_small_keys"]):
        log_rank_0(f"{prefix} already applied; skipped.")
        return
    for name, fn in _HELPERS.items():
        setattr(moe, name, fn)

    bwd = rewrite_source(
        moe, "_sort_activations_custom_bwd", [(_BWD_ANCHOR, "_primus_inverse_permutation(sort_indices)")]
    )
    moe._sort_activations_custom.defvjp(moe._sort_activations_custom_fwd, bwd)
    rewrite_source(
        moe.RoutedMoE,
        "permute",
        [
            (_SORT_ANCHOR, "_primus_argsort_small_keys(flatten_selected_experts_safe, self.num_experts)"),
            (_COUNT_ANCHOR, "_primus_bincount_dense(flatten_selected_experts_safe, self.num_experts)"),
        ],
    )
    rewrite_source(
        moe.RoutedMoE, "unpermute", [(_UNSORT_ANCHOR, "_primus_inverse_permutation(sorted_selected_experts)")]
    )
    log_rank_0(f"{prefix} the expert sort, its inverse and the expert counts use the cheaper index math.")


# ---------------------------------------------------------------------------
# routing weights on the activation
# ---------------------------------------------------------------------------

_SIGNATURE_ANCHOR = "      tc_out_3d=False,\n  ):\n"
_SIGNATURE_NEW = "      tc_out_3d=False,\n      prescaled=False,\n  ):\n"
_COMBINE_ANCHOR = (
    "          # For Llama4, combine using weights of 1 for selected experts\n"
    "          reshaped_weights = jnp.ones_like(reshaped_weights)\n"
)
_COMBINE_NEW = (
    _COMBINE_ANCHOR + "        if prescaled:\n"
    "          # Primus: the routing weights were applied on the activation before wo; the combine adds the rows.\n"
    "          reshaped_weights = jnp.ones_like(reshaped_weights)\n"
)
_PRESCALE_ANCHOR = (
    "        intermediate_layer = (intermediate_layer * w_rows[:, None]).astype(intermediate_layer.dtype)\n"
    "      wo_gather_axes, wo_tile_size = get_wo_gmm_params()\n"
)
_PRESCALE_NEW = (
    "        intermediate_layer = (intermediate_layer * w_rows[:, None]).astype(intermediate_layer.dtype)\n"
    "      # Primus (moe_weights_on_activation): the routing weights scale each sorted row before wo, and the\n"
    "      # combine adds the top-k rows; the backward then keeps no wo output for the weights' gradient.\n"
    "      prescale_rows = (\n"
    "          self.config.moe_weights_on_activation\n"
    "          and not self.config.use_ring_of_experts\n"
    "          and self.get_expert_parallelism_size() == 1\n"
    "          and self.get_tensor_parallelism_size() == 1\n"
    "          and not self.config.mlp_bias\n"
    "          and self.config.decoder_block != ctypes.DecoderBlockType.LLAMA4\n"
    '          and getattr(routing, "tc_routing", None) is None\n'
    "          and not isinstance(intermediate_layer, qpl.QArray)\n"
    "          and routing.sorted_selected_experts.shape[0] == intermediate_layer.shape[0]\n"
    "      )\n"
    "      if prescale_rows:\n"
    "        row_weights = _sort_activations(\n"
    "            jnp.ravel(routing.weights).astype(jnp.float32),\n"
    "            routing.sorted_selected_experts,\n"
    "            self.config.use_custom_sort_vjp,\n"
    "        )\n"
    "        intermediate_layer = (intermediate_layer.astype(jnp.float32) * row_weights[:, None]).astype(\n"
    "            intermediate_layer.dtype\n"
    "        )\n"
    "      wo_gather_axes, wo_tile_size = get_wo_gmm_params()\n"
)
_UNPERMUTE_CALL_ANCHOR = "          group_sizes=routing.group_sizes,\n      )\n\n      return (\n          output,\n          routing.lb_loss,\n"
_UNPERMUTE_CALL_NEW = (
    "          group_sizes=routing.group_sizes,\n          prescaled=prescale_rows,\n      )\n\n"
    "      return (\n          output,\n          routing.lb_loss,\n"
)


@register_patch(
    patch_id="maxtext.moe.weights_on_activation",
    backend="maxtext",
    phase="setup",
    description="moe_weights_on_activation: apply the routing weights on the activation before the wo GEMM",
    condition=lambda ctx: True,
)
def patch_weights_on_activation(ctx: PatchContext) -> None:
    del ctx
    prefix = "[Patch:maxtext.moe.weights_on_activation]"
    moe = _import_moe(prefix)
    if moe is None:
        return
    if any_in_source(moe.RoutedMoE, "unpermute", ["if prescaled:"]):
        log_rank_0(f"{prefix} already applied; skipped.")
        return
    rewrite_source(
        moe.RoutedMoE, "unpermute", [(_SIGNATURE_ANCHOR, _SIGNATURE_NEW), (_COMBINE_ANCHOR, _COMBINE_NEW)]
    )
    rewrite_source(
        moe.RoutedMoE,
        "sparse_matmul",
        [(_PRESCALE_ANCHOR, _PRESCALE_NEW), (_UNPERMUTE_CALL_ANCHOR, _UNPERMUTE_CALL_NEW)],
    )
    log_rank_0(f"{prefix} moe_weights_on_activation applies the routing weights before wo when it is set.")
