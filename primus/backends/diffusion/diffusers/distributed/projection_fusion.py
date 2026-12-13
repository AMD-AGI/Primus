###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Model build hook for projection fusion (the Flux and Wan ``fused_qkv`` keys, :data:`KEYS`).

The hook is model-agnostic: it asks the model to fuse its own attention projections (``fuse_qkv_for_training()``). It
runs at order 150: after the attention backend (100) and before quantization (200), LoRA (250), context parallelism
(260), activation checkpointing (300), FSDP / DDP (400) and the optimizer, so every later stage sees the fused modules.
"""

from __future__ import annotations

from typing import Any

from primus.backends.diffusion.diffusers import options

PROJECTION_FUSION_HOOK_ORDER = 150
#: declared by ``models/flux/fused_qkv.py`` (the model's option code); not imported here, so ``distributed`` does not
#: pull in the model packages
FLUX_KEY = "primus_diffusion_flux.fused_qkv"
#: declared by ``models/wan/fused_qkv.py``
WAN_KEY = "primus_diffusion_wan.fused_qkv"
KEYS = (FLUX_KEY, WAN_KEY)


class ProjectionFusionBuildHook:
    name = "projection_fusion"
    order = PROJECTION_FUSION_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return any(options.flag(key, False) for key in KEYS)

    def apply(self, model: Any, config: Any) -> Any:
        engine_rank = (
            getattr(getattr(config, "lora", None), "rank", 0) or 0
        )  # the engine applies LoRA from here
        if (options.integer("primus_diffusion_lora.rank", 0) or 0) > 0 or engine_rank > 0:
            raise ValueError(lora_message(active_key()))
        fuse = getattr(model, "fuse_qkv_for_training", None)
        if fuse is None:  # a model of a third family: no key serves it, so none is named as its own
            raise ValueError(f"{active_key()}: {type(model).__name__} has no fuse_qkv_for_training()")
        own = getattr(model, "projection_fusion_key", None)  # the key of the model's own family
        for key in KEYS:
            if key != own and options.flag(key, False):
                raise ValueError(
                    f"{key} is set but the model is {type(model).__name__}, which projection fusion serves with {own}"
                )
        fuse()
        return model


def active_key() -> str:
    """The projection-fusion key that is on (the first one, for messages)."""
    return next((key for key in KEYS if options.flag(key, False)), KEYS[0])


def lora_message(key: str = FLUX_KEY) -> str:
    return (
        f"{key} is not supported with LoRA (primus_diffusion_lora.rank > 0): a LoRA on the fused to_qkv is a "
        "different adapter and cannot be exported to diffusers LoRA names"
    )
