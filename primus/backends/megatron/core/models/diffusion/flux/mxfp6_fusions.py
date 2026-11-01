###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MXFP6 fusions of the Flux blocks, on the MXFP6 local-spec linears (``primus_turbo_mxfp6_local``).

The generic MXFP6 layers -- the linear, the fused MLP, per-direction precision, the weight-gradient modes
and the packing and GEMM-layout helpers -- stay in ``primus_turbo_mxfp6_local``. This module holds what
only the Flux blocks use:

- ``mark_joint_fp4_forwards``: the joint-block linears that ``mxfp6_fwd_fp4_joint_mlp`` (``_parts``) and
  ``mxfp6_fwd_fp4_joint_txt_proj`` move to the MXFP4 forward (``MMDiTLayer`` calls it when it is built).

Every key is opt-in (``BaseDiffusionConfig``) and off by default; the Flux attention modules and layer specs
import this module only when one is set.
"""

from primus.backends.megatron.core.extensions.mxfp6_precision import joint_mlp_parts
from primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local import (
    MXFP6ColumnParallelLinear,
    MXFP6RowParallelLinear,
    _require_fp4_turbo,
)

# ---------------------------------------------------------------------------
# Which linears run the MXFP4 forward (mxfp6_fwd_fp4_joint_*)
# ---------------------------------------------------------------------------


def mark_joint_fp4_forwards(img_mlp, txt_mlp, txt_proj, config) -> list:
    """Set ``_mxfp6_fwd_fp4`` on a Flux joint block's MXFP6 linears that the config moves to the MXFP4
    forward: the stream MLPs' fc1 / fc2 named by ``mxfp6_fwd_fp4_joint_mlp`` (``_parts``), and the
    text stream's attention out-projection under ``mxfp6_fwd_fp4_joint_txt_proj``. ``None`` for a
    module the block does not have (the last joint block has no text MLP or out-projection).
    Returns the linears marked."""
    marked = []
    if getattr(config, "mxfp6_fwd_fp4_joint_mlp", False):
        parts = joint_mlp_parts(getattr(config, "mxfp6_fwd_fp4_joint_mlp_parts", "all"))
        for stream, mlp in (("img", img_mlp), ("txt", txt_mlp)):
            if mlp is None:
                continue
            for fc in ("fc1", "fc2"):
                if f"{stream}_{fc}" in parts:
                    marked.append(getattr(mlp, f"linear_{fc}"))
    if getattr(config, "mxfp6_fwd_fp4_joint_txt_proj", False) and txt_proj is not None:
        marked.append(txt_proj)
    for linear in marked:
        if not isinstance(linear, (MXFP6ColumnParallelLinear, MXFP6RowParallelLinear)):
            raise ValueError(
                f"mxfp6_fwd_fp4_joint_*: {type(linear).__name__} is not an MXFP6 linear (needs fp6='mxfp6')."
            )
        _require_fp4_turbo(type(linear).__name__)
        linear._mxfp6_fwd_fp4 = True
    return marked
