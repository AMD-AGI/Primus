###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Stand-in for transformers 4.x ``FlaxGenerationMixin``.

The real mixin (``generation/flax_utils.py``) depends on the Flax auto-model
mappings that transformers 5 removed. MaxDiffusion only runs the CLIP/T5
*encoders*, which never generate, so this only keeps the class hierarchy intact.
"""

_NO_GENERATION = (
    "Flax text generation is not available: transformers 5 removed it and the "
    "transformers_flax_compat shim only supports running the encoder models."
)


class FlaxGenerationMixin:
    def prepare_inputs_for_generation(self, *args, **kwargs):
        raise NotImplementedError(_NO_GENERATION)

    def generate(self, *args, **kwargs):
        raise NotImplementedError(_NO_GENERATION)
