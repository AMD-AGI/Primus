###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Shared activation-checkpointing application for diffusion parallelizers.

WHY THIS IS SHARED:
  Every diffusion model on this path wants the same three settings -- full,
  selective, off -- applied to whatever attributes hold its transformer blocks.
  Only those attribute names differ between models. Two bugs in this area are
  invisible at runtime, so they are decided once, here:

  - ``"selective"`` is a non-empty string and therefore truthy, so a bare
    ``if activation_checkpointing:`` followed by the full-AC branch silently makes
    ``selective`` and ``full`` the same thing.
  - ``"false"`` is *also* a non-empty string, so the same test enables
    checkpointing on a run configured to have none.

  The wrapping itself is AutoModel's: ``apply_full_layer_checkpointing_to_layers``
  and ``apply_selective_checkpointing_to_layers`` from
  ``nemo_automodel.components.distributed.activation_checkpointing``. This module
  only chooses which blocks to hand them.

WHY THERE IS A STRIDE:
  Off, selective and full are three points, and at long sequence lengths none of
  them is the right size. Peak activation memory is reached at the end of the
  forward pass, so checkpointing k of the N blocks sheds roughly k/N of it and
  costs roughly k/N of the recompute. A stride of n wraps block indices 0, n, 2n
  and so on, counted across all the block lists; 0 or 1 is plain full AC. It
  applies to full AC only: selective AC decides per operation inside every
  block, so a per-block stride would compose two granularities.

WHY SELECTIVE AC IS TOLD ABOUT PRIMUS-TURBO'S ATTENTION:
  AutoModel's selective policy keeps the outputs of the ops it lists (PyTorch's
  own attention ops, matmuls, collectives) and recomputes every other op. The
  attention overrides run Primus-Turbo's attention, a custom op it does not
  list, so without this the whole attention forward -- the costliest op in a
  long-sequence block -- would run again in the backward. Turbo's attention
  forward ops are added to the list; keeping their output costs one activation
  per kernel call (under ring context parallelism, one per ring step).
"""
from __future__ import annotations

import logging
from typing import Any, List, Sequence, Tuple

logger = logging.getLogger(__name__)

# Spellings that mean "off" but are truthy in Python. Some CLI and config paths
# forward the flag as a raw string.
AC_OFF_VALUES = frozenset({"false", "0", "off", "no", "none", ""})
# Spellings of full AC. Any other string is refused rather than taken as truthy.
AC_FULL_VALUES = frozenset({"true", "1", "on", "yes", "full"})

# What apply() did, for logging and for tests to assert against.
MODE_OFF = "off"
MODE_FULL = "full"
MODE_SELECTIVE = "selective"
MODE_NO_BLOCKS = "no-blocks"

# Primus-Turbo's attention forward ops, as ``torch.ops`` paths. They exist once
# Turbo is imported, which the attention overrides do when they install.
TURBO_ATTENTION_FORWARD_OPS = (
    "primus_turbo.attention_aiter_forward_impl.default",
    "primus_turbo.attention_triton_forward_impl.default",
)


def _resolve_op(dotted_path: str) -> Any:
    import torch

    obj = torch.ops
    try:
        for part in dotted_path.split("."):
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def save_attention_under_selective_ac(
    helpers: Any, names: Sequence[str] = TURBO_ATTENTION_FORWARD_OPS
) -> List[str]:
    """Add the registered ops among ``names`` to AutoModel's selective-AC save set.

    AutoModel's policy reads the set at call time, so this applies to blocks
    wrapped before or after it. Returns the names that are registered (empty
    when none is, or when ``helpers`` has no save set).
    """
    save_ops = getattr(helpers, "_SELECTIVE_AC_MUST_SAVE_OPS", None)
    if save_ops is None:
        return []
    found = {name: op for name in names if (op := _resolve_op(name)) is not None}
    if found:
        helpers._SELECTIVE_AC_MUST_SAVE_OPS = frozenset(save_ops) | frozenset(found.values())
    return sorted(found)


def upstream_helpers():
    """AutoModel's activation-checkpointing module, which does the wrapping."""
    from nemo_automodel.components.distributed import activation_checkpointing

    return activation_checkpointing


def normalize(value: Any) -> Any:
    """Map a string setting to False, True or ``"selective"``; leave other types alone.

    Deliberately does not coerce to bool: ``"selective"`` has to survive so the
    caller can still distinguish it from full AC. Case and surrounding whitespace
    are ignored, and any other string raises, so a typo such as ``"selectve"``
    cannot run full AC by being truthy.
    """
    if not isinstance(value, str):
        return value
    key = value.strip().lower()
    if key in AC_OFF_VALUES:
        return False
    if key in AC_FULL_VALUES:
        return True
    if key == MODE_SELECTIVE:
        return MODE_SELECTIVE
    raise ValueError(
        f"activation_checkpointing={value!r} is not recognised; use true, false, full or selective"
    )


def _check_stride(stride: Any) -> int:
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 0:
        raise ValueError(
            f"the activation-checkpointing stride must be 0 (every block) or a positive integer, got {stride!r}"
        )
    return stride


def _block_list(model: Any, name: str) -> Any:
    """The block list at ``name``, or None when any part of it is missing.

    ``name`` may be dotted to reach a list held by a container module, for
    example ``mode_blocks.image`` inside an ``nn.ModuleDict``, whose keys are
    attributes. Plain ``getattr`` per part rather than ``nn.Module.get_submodule``,
    which raises on a missing name and accepts only modules.
    """
    obj = model
    for part in name.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def apply(
    helpers: Any,
    model: Any,
    block_attrs: Sequence[str],
    value: Any,
    *,
    enable_compile: bool = False,
    stride: int = 0,
    log_prefix: str,
) -> Tuple[str, int]:
    """Apply activation checkpointing to the model's transformer blocks.

    Args:
        helpers: AutoModel's activation-checkpointing module (see
            ``upstream_helpers``), passed in so tests can record the calls.
        block_attrs: attributes holding block lists, in a stable order. All of
            them are covered, so a model with dual-stream and single-stream
            lists gets both. A dotted name reaches a list inside a container
            module; a name missing at any part is skipped.
        value: the raw ``activation_checkpointing`` setting.
        stride: with full AC, wrap only every nth block. 0 or 1 wraps every
            block. Refused with selective AC.
        log_prefix: the caller's log tag.

    Returns:
        ``(mode, count)``, where ``count`` is the number of blocks wrapped.
    """
    stride = _check_stride(stride)
    value = normalize(value)
    if not value:
        logger.info("%s activation checkpointing OFF", log_prefix)
        return MODE_OFF, 0

    block_lists = [found for attr in block_attrs if (found := _block_list(model, attr)) is not None]
    if not block_lists:
        logger.warning(
            "%s activation_checkpointing requested but the model has none of the block "
            "lists %s; nothing checkpointed.",
            log_prefix,
            ", ".join(block_attrs),
        )
        return MODE_NO_BLOCKS, 0

    layers = [block for block_list in block_lists for block in block_list]

    if helpers.is_selective_activation_checkpointing(value):
        if stride > 1:
            raise ValueError(
                "a block stride cannot be combined with selective activation "
                "checkpointing: selective AC decides per operation inside every "
                "block, so the two are different granularities. Use full AC with a "
                "stride, or selective AC on its own."
            )
        # has_kv_sharing=False: these are diffusion transformers, with no KV cache.
        helpers.apply_selective_checkpointing_to_layers(
            model, layers, False, enable_compile=bool(enable_compile)
        )
        saved = save_attention_under_selective_ac(helpers)
        logger.info(
            "%s wrapped %d blocks with SELECTIVE (partial) activation checkpointing; attention outputs kept: %s",
            log_prefix,
            len(layers),
            ", ".join(saved) if saved else "no Primus-Turbo attention op registered",
        )
        return MODE_SELECTIVE, len(layers)

    chosen = layers[::stride] if stride > 1 else layers
    helpers.apply_full_layer_checkpointing_to_layers(model, chosen)
    if stride > 1:
        logger.info(
            "%s wrapped %d of %d blocks with FULL activation checkpointing (every %d)",
            log_prefix,
            len(chosen),
            len(layers),
            stride,
        )
    else:
        logger.info("%s wrapped %d blocks with FULL activation checkpointing", log_prefix, len(chosen))
    return MODE_FULL, len(chosen)
