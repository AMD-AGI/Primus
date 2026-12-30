###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4-MoE (``qwen4_moe``) builder names and args hook; ``MODEL_FAMILIES["qwen4_moe"]`` in
``registry.py`` declares the build."""

import os
from functools import partial

from primus.backends.megatron.core.models.builder import (
    build_model,
    family_model_provider,
)

__all__ = ["model_provider", "prepare_qwen4_moe_args", "qwen4_moe_builder"]


def prepare_qwen4_moe_args(args) -> None:
    """The n-gram table is read from the HF checkpoint; default its path to the one being loaded."""
    if not getattr(args, "ple_hf_checkpoint", None):
        args.ple_hf_checkpoint = (
            getattr(args, "qwen4_hf_load_path", None)
            or os.environ.get("PRIMUS_QWEN4_HF_LOAD")
            or getattr(args, "hf_checkpoint", None)
            or getattr(args, "load_hf_dir", None)
        )


qwen4_moe_builder = partial(build_model, "qwen4_moe")
model_provider = family_model_provider(qwen4_moe_builder)
