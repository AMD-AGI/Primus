###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Model FLOPs counting and device peak FLOPs, for MFU.

Why not ``primus/backends/diffusion/utils/flops.py``: that module marks attention FLOPs of custom kernels for
``torch.utils.flop_counter`` (it counts a real forward under a counter), which needs a forward run and the custom ops;
the per-sample counts here are analytic from module shapes and token counts, so they need neither.

A model implements ``PrimusDiffusionModel.flops_per_sample`` with these helpers: walk the module tree, count
2*in*out FLOPs per token for each ``nn.Linear`` (and the conv equivalent), with the token count of each
module chosen by glob rules, then add the attention matmuls (which have no parameters and so are not in the
tree). Training FLOPs are 3x the forward (backward costs 2x); the forward recompute of activation
checkpointing is *not* counted, since MFU measures model work, not what the implementation repeats. With packed text
(``primus_diffusion_varlen``) the text positions are each sample's real rows, not the padded width
(:func:`per_sample_over_text_rows`).
"""

from __future__ import annotations

import fnmatch
import logging
import math
from typing import Any, Callable, Optional, Sequence, Tuple

import torch.nn as nn

from primus.backends.diffusion.diffusers.export.names import WRAPPER_PREFIXES

#: Rules (module-name glob, tokens); the first match decides how many positions a layer is applied to.
TokenRules = Sequence[Tuple[str, int]]

TRAIN_FACTOR = 3.0  #: forward + backward (2x forward); no recompute
FROZEN_TRAIN_FACTOR = 2.0  #: a layer with frozen weights has no weight-gradient matmul


def attention_flops(q_tokens: int, kv_tokens: int, heads: int, head_dim: int) -> int:
    """Forward FLOPs of one attention call on one sample: QK^T and PV, 2 * q * kv * heads * head_dim each."""
    return 4 * q_tokens * kv_tokens * heads * head_dim


def layer_flops(module: nn.Module, tokens: int) -> int:
    """Forward FLOPs of one ``nn.Linear`` / ``nn.ConvNd`` applied to ``tokens`` positions of one sample
    (bias and elementwise ops ignored). 0 for any other module."""
    if isinstance(module, nn.Linear):
        return 2 * module.in_features * module.out_features * tokens
    if isinstance(module, nn.modules.conv._ConvNd):
        taps = math.prod(module.kernel_size)
        return 2 * taps * (module.in_channels // module.groups) * module.out_channels * tokens
    return 0


def _clean(name: str) -> str:
    """Module path without wrapper segments: activation checkpointing, torch.compile and legacy FSDP prefixes (the
    list shared with the export names) and the PEFT ``base_layer`` segment of a LoRA-wrapped linear."""
    for prefix in WRAPPER_PREFIXES:
        name = name.replace(prefix, "")
    return ".".join(p for p in name.split(".") if p != "base_layer")


def _matches(clean: str, pattern: str) -> bool:
    """A glob matches the module itself or a child of it (``to_k`` also covers a LoRA adapter's ``to_k.lora_A.*``)."""
    return fnmatch.fnmatchcase(clean, pattern) or fnmatch.fnmatchcase(clean, pattern + ".*")


def layer_tokens(module: nn.Module, rules: TokenRules, default_tokens: int = 0) -> dict:
    """``{clean module name: tokens}`` for every linear/conv layer under ``module``: the first matching rule's count,
    else ``default_tokens``. Exposed so tests can compare the assignment with the positions a real forward runs.
    """
    out = {}
    for name, sub in module.named_modules():
        if isinstance(sub, (nn.Linear, nn.modules.conv._ConvNd)):
            clean = _clean(name)
            out[name] = next((n for pattern, n in rules if _matches(clean, pattern)), default_tokens)
    return out


def matmul_flops(
    module: nn.Module,
    rules: TokenRules,
    default_tokens: int = 0,
    training: bool = False,
    forward_only: Sequence[str] = (),
) -> int:
    """FLOPs of every linear/conv layer under ``module`` for one sample.

    Each layer's token count is that of the first rule whose glob matches its qualified name (relative to
    ``module``; a glob also matches the children of the module it names, such as LoRA adapters), else
    ``default_tokens``. Wrapper names added by activation checkpointing, ``torch.compile``, FSDP1 and LoRA are
    stripped before matching.

    ``training=False``: forward FLOPs. ``training=True``: forward + backward model FLOPs, where the backward of a
    layer costs 2x its forward when its weight is trainable (activation gradient + weight gradient) and 1x when it is
    frozen (activation gradient only: the base layers under LoRA). A layer whose weight has no ``requires_grad``
    information counts as trainable. Layers matching a ``forward_only`` glob have no backward at all (their output
    is unused) and cost 1x. Attention matmuls have no weights: use :func:`attention_flops` and ``TRAIN_FACTOR``.

    Convention: every layer is assumed to receive an input that needs a gradient. A real run skips the activation
    gradient of the first layers (patch embedding, timestep and text embedders: their inputs are data), so a frozen
    one of those costs 1x and a trainable one 2x; the difference is below 0.1% of a real model and is not counted.
    """
    total = 0
    tokens = layer_tokens(module, rules, default_tokens)
    for name, sub in module.named_modules():
        if name in tokens:
            fwd = layer_flops(sub, tokens[name])
            if training:
                clean = _clean(name)
                if any(_matches(clean, g) for g in forward_only):
                    pass
                else:
                    trainable = getattr(getattr(sub, "weight", None), "requires_grad", True)
                    fwd *= TRAIN_FACTOR if trainable else FROZEN_TRAIN_FACTOR
            total += fwd
    return total


def packed_text_lengths(conditioning: Any) -> Optional[Tuple[int, ...]]:
    """The real text length of every sample of a batch with packed text (``primus_diffusion_varlen``: the host ints
    ``lengths`` of the ``text_packing`` dict in the conditioning, the same segments as its ``cu_seqlens`` without a
    read of the device tensor), ``None`` for a batch that is not packed."""
    from primus.backends.diffusion.diffusers.data.packing import CONDITIONING_KEY

    packing = conditioning.get(CONDITIONING_KEY) if isinstance(conditioning, dict) else None
    lengths = packing.get("lengths") if isinstance(packing, dict) else None
    return tuple(int(n) for n in lengths) if lengths else None


def per_sample_over_text_rows(count: Callable[[int], float], conditioning: Any, padded: int) -> float:
    """Mean over the samples of a batch of ``count(text_rows)``, the FLOPs of one sample whose text has ``text_rows``
    positions. A batch without packed text is counted at its padded width (``count(padded)``, as it always was); a
    batch with packed text is counted at each sample's real length, which is what the samples cost run alone
    (the padded rows are waste, not model work). The mean times the batch size is the batch's sum, also for a count
    that is not linear in the text rows (joint attention)."""
    lengths = packed_text_lengths(conditioning)
    if lengths is None:
        return count(padded)
    by_length = {n: count(n) for n in set(lengths)}
    return sum(by_length[n] for n in lengths) / len(lengths)


def training_flops(forward_flops: float) -> float:
    """Model FLOPs of one training step on one sample from its forward FLOPs."""
    return TRAIN_FACTOR * forward_flops


# --------------------------------------------------------------------------- device peaks
#: Dense peak TFLOPs per GPU by gcnArchName prefix and compute dtype (vendor datasheet values).
#: gfx950 is MI355X and MI350X (same arch name, different clocks): MI355X is assumed; override with
#: ``primus_diffusion_metrics.peak_tflops``. The MI355X bf16 value is AMD's platform-page figure; the fp8 and fp4
#: values are the nominal 2x and 4x of it and APPROXIMATE (datasheet rounding differs by a few percent).
PEAK_TFLOPS = {
    "gfx942": {"name": "MI300X", "bf16": 1307.4, "fp16": 1307.4, "fp8": 2614.9},
    "gfx950": {
        "name": "MI355X",
        "bf16": 2516.6,
        "fp16": 2516.6,
        "fp8": 5033.2,
        "fp4": 10066.4,
        "fp6": 10066.4,
    },  # MXFP6 runs at the MXFP4 rate on MI355X
}


def precision_peak_dtype(linear: Optional[str]) -> str:
    """Peak-table row for a linear-precision setting (``primus_diffusion_precision.linear``): fp8/mxfp8 -> fp8, mxfp6 -> fp6 (the MI355X
    MXFP6 matrix rate equals its MXFP4 rate), mxfp4/fp4/nvfp4 -> fp4, anything else bf16. Only the quantized linears run at that rate
    (attention stays bf16), so MFU against the fp8/fp4 peak is conservative for a mixed model."""
    v = (linear or "").strip().lower()
    if "fp4" in v:
        return "fp4"
    if "fp6" in v:
        return "fp6"
    if "fp8" in v:
        return "fp8"
    return "bf16"


def device_model(arch_name: Optional[str]) -> Optional[str]:
    for prefix, row in PEAK_TFLOPS.items():
        if arch_name and arch_name.startswith(prefix):
            return row["name"]
    return None


def device_peak_tflops(arch_name: Optional[str], dtype: str = "bf16") -> Optional[float]:
    """Peak dense TFLOPs of the device with this ``gcnArchName`` (e.g. ``gfx950:sramecc+:xnack-``), or None."""
    if not arch_name:
        return None
    for prefix, row in PEAK_TFLOPS.items():
        if arch_name.startswith(prefix):
            return row.get(dtype)
    return None


def current_device_arch() -> Optional[str]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    except Exception:  # noqa: BLE001 - no device or no torch: the arch is simply unknown
        logging.getLogger(__name__).debug("device arch not available", exc_info=True)
    return None


def mfu(achieved_tflops_per_gpu: float, peak_tflops: Optional[float]) -> Optional[float]:
    """Achieved / peak, or None without a peak."""
    return achieved_tflops_per_gpu / peak_tflops if peak_tflops else None
