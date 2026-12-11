###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Converter entry point named after the HF ``text_config.model_type`` (``muse_spark_text``).

The posttrain conversion hook imports this module for the Muse Spark family (registered
in ``native_families/muse_spark.py``). The
implementation is in ``native_loader_muse_spark``; this module only names the API.

``muse_spark_text`` is the checkpoint's text model_type, but the module converts the whole
released checkpoint (``MuseSparkForConditionalGeneration``), its vision tower included when
asked. The image hooks (``image_features``, ``logits_with_images``, ``vision_tower_states``)
are named here because the parity harnesses reach the converter by this model_type
(ADR 0061); they need a model built with the vision tower and raise on one without it.
"""

from primus.backends.megatron.checkpoint.native_loader_muse_spark import (
    MappedStore,
    MuseSparkConverter,
    build_margs,
    build_mcore_state_dict,
    build_model,
    check_convert_size,
    convert,
    derive_megatron_fields,
    hook_before_convert,
    hook_dtype_from_config,
    hook_prepare,
    hook_wait,
    image_features,
    logits_with_images,
    vision_tower_states,
    vocab_size_with_padding,
    wait_for_hook_conversion,
)

__all__ = [
    "MuseSparkConverter",
    "MappedStore",
    "build_margs",
    "build_mcore_state_dict",
    "build_model",
    "check_convert_size",
    "convert",
    "derive_megatron_fields",
    "hook_before_convert",
    "hook_dtype_from_config",
    "hook_prepare",
    "hook_wait",
    "image_features",
    "logits_with_images",
    "vision_tower_states",
    "vocab_size_with_padding",
    "wait_for_hook_conversion",
]
