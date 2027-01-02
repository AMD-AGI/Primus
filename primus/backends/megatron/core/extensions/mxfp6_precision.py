###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Configuration helpers of the MXFP6 layers' per-direction precision, free of Primus-Turbo imports
(``BaseDiffusionConfig`` validates with them on any host; importing Primus-Turbo initialises a GPU).
See ``primus_turbo_mxfp6_local`` for what the keys do."""

# ``mxfp6_default_backend`` values: Turbo's MXFP6 backends by name; "default" is Turbo's own default (off).
MXFP6_DEFAULT_BACKEND_NAMES = ("default", "flydsl", "aiter", "flydsl_hybrid")


def check_default_backend_name(name) -> None:
    """Raise unless ``name`` (an ``mxfp6_default_backend`` value) is None or one of ``MXFP6_DEFAULT_BACKEND_NAMES``.
    Whether the installed Primus-Turbo has the named backend is checked when a layer is built."""
    if name is not None and name not in MXFP6_DEFAULT_BACKEND_NAMES:
        raise ValueError(f"mxfp6_default_backend must be one of {MXFP6_DEFAULT_BACKEND_NAMES}, got {name!r}")


# The Flux joint blocks' stream MLP GEMMs mxfp6_fwd_fp4_joint_mlp_parts names.
JOINT_MLP_PARTS = ("img_fc1", "img_fc2", "txt_fc1", "txt_fc2")


def joint_mlp_parts(value: str) -> frozenset:
    """The parts a ``mxfp6_fwd_fp4_joint_mlp_parts`` value names: ``"all"`` (any case, surrounding blanks ignored)
    or a comma list of ``JOINT_MLP_PARTS`` (names are case-sensitive). Raises on an unknown or empty list."""
    text = str(value)
    if text.strip().lower() == "all":
        return frozenset(JOINT_MLP_PARTS)
    parts = frozenset(p.strip() for p in text.split(",") if p.strip())
    unknown = sorted(parts - set(JOINT_MLP_PARTS))
    if unknown or not parts:
        raise ValueError(
            f"mxfp6_fwd_fp4_joint_mlp_parts must be 'all' or a comma list of {list(JOINT_MLP_PARTS)}, "
            f"got {value!r}" + (f" (unknown: {unknown})." if unknown else " (no part named).")
        )
    return parts
