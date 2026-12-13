###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan 2.1 (``wan``) and Wan 2.2 T2V A14B (``wan2_2_a14b``) on the diffusers path. Importing registers the models."""

from primus.backends.diffusion.diffusers.models.wan import (  # noqa: F401
    a14b,
    ffn_down_fused,
    fused_qkv,
    model,
)
