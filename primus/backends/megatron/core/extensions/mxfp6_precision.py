###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Configuration helpers of the MXFP6 layers' per-direction precision, free of Primus-Turbo imports
(``BaseDiffusionConfig`` validates with them on any host; importing Primus-Turbo initialises a GPU).
See ``primus_turbo_mxfp6_local`` for what the keys do."""

# The Flux joint blocks' stream MLP GEMMs mxfp6_fwd_fp4_joint_mlp_parts names.
JOINT_MLP_PARTS = ("img_fc1", "img_fc2", "txt_fc1", "txt_fc2")


def joint_mlp_parts(value: str) -> frozenset:
    """The parts a ``mxfp6_fwd_fp4_joint_mlp_parts`` value names: ``"all"`` or a comma list of
    ``JOINT_MLP_PARTS``. Raises on an unknown or empty list."""
    if value == "all":
        return frozenset(JOINT_MLP_PARTS)
    parts = frozenset(p.strip() for p in str(value).split(",") if p.strip())
    unknown = sorted(parts - set(JOINT_MLP_PARTS))
    if unknown or not parts:
        raise ValueError(
            f"mxfp6_fwd_fp4_joint_mlp_parts must be 'all' or a comma list of {list(JOINT_MLP_PARTS)}, "
            f"got {value!r}."
        )
    return parts
