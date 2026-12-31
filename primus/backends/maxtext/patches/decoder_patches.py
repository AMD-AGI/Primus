###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MaxText decoder patches.

- ``maxtext.decoder.scan_equivalent_init``: with ``scan_layers: false``,
  ``NNXDecoder._init_sequential_generic`` builds each layer from the parent RNG
  in turn, while the scanned path (``nnx_scan.create_scanned_layers``) forks the
  RNG into one stream per layer. The two settings therefore start from different
  weights, and an unscanned run cannot be compared step for step with a scanned
  one. The patch forks the RNG the same way for the unscanned layers, so layer
  ``i`` starts from the weights of slice ``i`` of the scanned stack and
  ``scan_layers`` changes only how the step is compiled, not what it trains.
"""

from primus.backends.maxtext.patches._source_patch_utils import (
    any_in_source,
    rewrite_source,
)
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_MARKER = "scan_equivalent_rngs"

_FORK_ANCHOR = (
    "    layer_cls = decoder_block_classes[0]\n\n    for lyr in range(config.num_decoder_layers):\n"
)
_FORK_NEW = (
    "    layer_cls = decoder_block_classes[0]\n"
    "    # Primus: one RNG stream per layer, forked as nnx_scan.create_scanned_layers forks them, so that\n"
    "    # layer i starts from the weights of slice i of the scanned stack.\n"
    "    scan_equivalent_rngs = None\n"
    "    if config.inhomogeneous_layer_cycle_interval == 1 and config.num_decoder_layers > 0:\n"
    "      scan_equivalent_rngs = nnx.split(rngs.fork(split=config.num_decoder_layers))\n"
    "\n"
    "    for lyr in range(config.num_decoder_layers):\n"
)
_CREATE_ANCHOR = '      self._create_and_register_layer(layer_cls, rngs, "layers", lyr, **layer_kwargs)\n'
_CREATE_NEW = (
    "      layer_rngs = rngs\n"
    "      if scan_equivalent_rngs is not None:\n"
    "        layer_rngs = nnx.merge(scan_equivalent_rngs[0], jax.tree.map(lambda x, i=lyr: x[i], scan_equivalent_rngs[1]))\n"
    '      self._create_and_register_layer(layer_cls, layer_rngs, "layers", lyr, **layer_kwargs)\n'
)


@register_patch(
    patch_id="maxtext.decoder.scan_equivalent_init",
    backend="maxtext",
    phase="setup",
    description="scan_layers=false: initialize each decoder layer as slice i of the scanned stack would be",
    condition=lambda ctx: True,
)
def patch_scan_equivalent_init(ctx: PatchContext) -> None:
    del ctx
    prefix = "[Patch:maxtext.decoder.scan_equivalent_init]"
    try:
        from maxtext.layers import nnx_decoders
    except ImportError as e:
        warning_rank_0(f"{prefix} maxtext.layers.nnx_decoders not importable; skipped: {e}")
        return
    decoder = nnx_decoders.NNXDecoder
    if any_in_source(
        decoder, "_init_sequential_generic", [_MARKER, "rngs.fork(split=config.num_decoder_layers)"]
    ):
        log_rank_0(f"{prefix} NNXDecoder._init_sequential_generic already forks the layer RNGs; skipped.")
        return
    rewrite_source(
        decoder,
        "_init_sequential_generic",
        [(_FORK_ANCHOR, _FORK_NEW), (_CREATE_ANCHOR, _CREATE_NEW)],
    )
    log_rank_0(f"{prefix} unscanned decoder layers start from the scanned stack's per-layer weights.")
