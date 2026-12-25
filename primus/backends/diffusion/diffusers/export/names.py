###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Parameter-name conventions of the export: wrapper prefixes, PEFT keys, diffusers LoRA keys."""

from __future__ import annotations

from typing import Dict, Mapping

#: Prefixes wrappers add to module paths (activation checkpointing, torch.compile, legacy FSDP).
WRAPPER_PREFIXES = ("_checkpoint_wrapped_module.", "_orig_mod.", "_fsdp_wrapped_module.")


def clean_name(name: str) -> str:
    for prefix in WRAPPER_PREFIXES:
        name = name.replace(prefix, "")
    return name


def diffusers_lora_names(state: Mapping[str, object]) -> Dict[str, object]:
    """PEFT keys (``base_model.model.<module>.lora_A.weight``) -> diffusers LoRA keys (``transformer.<module>...``)."""
    out = {}
    for k, v in state.items():
        k = k[len("base_model.model.") :] if k.startswith("base_model.model.") else k
        out[f"transformer.{k}"] = v
    return out


def base_weight_name(peft_name: str) -> str:
    """``base_model.model.<module>.base_layer.weight`` -> ``<module>.weight`` (the stock diffusers name)."""
    name = peft_name[len("base_model.model.") :] if peft_name.startswith("base_model.model.") else peft_name
    return name.replace(".base_layer.", ".")
