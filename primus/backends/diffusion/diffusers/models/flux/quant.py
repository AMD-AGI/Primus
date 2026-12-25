###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux precision groups on the unfused diffusers layout, as FQN globs (``primus_diffusion_precision.groups``).

Native (``models/registrations/flux.py::_flux_block_kind``) classifies its 228 quantized linears of the fused layout
as ``qkv`` (the two double-block ``*_attn.qkv``) or ``full`` (everything else: attention projections, MLPs, single
``linear1`` / ``linear2``). The diffusers layout has 418 linears for the same weights (19 * 12 + 38 * 5):

=======================  =====================================================  ======
native (fused)           diffusers (unfused)                                    stream
=======================  =====================================================  ======
``img_attn.qkv``         ``attn.to_q`` ``to_k`` ``to_v``                        image
``txt_attn.qkv``         ``attn.add_q_proj`` ``add_k_proj`` ``add_v_proj``      text
``img_attn.proj``        ``attn.to_out.0``                                      image
``txt_attn.proj``        ``attn.to_add_out``                                    text
``img_mlp.0`` / ``.2``   ``ff.net.0.proj`` / ``ff.net.2``                       image
``txt_mlp.0`` / ``.2``   ``ff_context.net.0.proj`` / ``ff_context.net.2``       text
``single.linear1``       ``attn.to_q`` ``to_k`` ``to_v`` ``proj_mlp``           joint
``single.linear2``       ``proj_out``                                           joint
=======================  =====================================================  ======

Groups (a linear may match several; the option takes the first *listed* group that matches, so list ``qkv`` before
``image`` / ``text`` to give it its own precision):

``qkv``     the double-block q/k/v projections of both streams (native's ``qkv`` kind): 114 linears
``image``   the image stream of the double blocks (qkv, proj, MLP): 114
``text``    the text stream of the double blocks: 114
``single``  the single (joint text + image) blocks: 190

The text / image split is not native's (native has only ``qkv`` / ``full``); it exists for mixed-precision recipes:
text layers tolerate MXFP4 where the image-path forward needs MXFP6 / MXFP8
(``image: mxfp8, text: mxfp4``). Single blocks mix both streams in one GEMM, so they are one group.

Not expressible here: native's ``FLUX_FP4_BF16_FIRST/LAST_BLOCKS`` counts blocks over the double-then-single order
(the existing ``mxfp4_sensitive_*`` band counts per block list instead), ``FLUX_FP4_QKV_WGRAD_BF16`` is a per-pass
choice (needs Turbo's per-pass linear), and the fused layout has 228 modules (not covered yet).
"""

from __future__ import annotations

from typing import Dict, Tuple

_DOUBLE = "transformer_blocks.*."
_IMAGE_QKV = tuple(f"{_DOUBLE}attn.{n}" for n in ("to_q", "to_k", "to_v"))
_TEXT_QKV = tuple(f"{_DOUBLE}attn.{n}" for n in ("add_q_proj", "add_k_proj", "add_v_proj"))

PRECISION_GROUPS: Dict[str, Tuple[str, ...]] = {
    "qkv": _IMAGE_QKV + _TEXT_QKV,
    "image": _IMAGE_QKV + (f"{_DOUBLE}attn.to_out.0", f"{_DOUBLE}ff.net.0.proj", f"{_DOUBLE}ff.net.2"),
    "text": _TEXT_QKV
    + (f"{_DOUBLE}attn.to_add_out", f"{_DOUBLE}ff_context.net.0.proj", f"{_DOUBLE}ff_context.net.2"),
    "single": ("single_transformer_blocks.*",),
}
