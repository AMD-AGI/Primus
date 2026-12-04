###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Skip zero-probability dropout instead of running it.

WHY:
  diffusers builds the Wan attention output and feed-forward with ``nn.Dropout(p=0.0)``.
  In training mode ``F.dropout(x, p=0.0)`` still materialises a copy of ``x`` (and its
  backward a copy of the gradient), because ATen's native dropout does not special-case
  ``p == 0``. Inside a compiled region Inductor removes it, but wherever the region is
  broken -- around the Primus-Turbo FP8 linear, for one -- it runs eagerly as copies of
  the attention output, the cross-attention output and the FFN gradient.

WHAT:
  Wraps ``nn.Dropout.forward`` so a module with ``p == 0`` returns its input, which is
  exactly what ``nn.Identity`` does. Every other dropout is unchanged.

Settings (module config, ``primus_wan:`` section):
  skip_zero_dropout: false   enable the wrapper (default off)
"""
from __future__ import annotations

import logging

from primus.backends.automodel import options

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusWan-ZeroDropout]"
_MARKER = "_primus_skip_zero_dropout"


def is_enabled() -> bool:
    """Whether zero-probability dropout should be skipped."""
    return options.flag("primus_wan.skip_zero_dropout")


def install() -> bool:
    """Wrap ``nn.Dropout.forward``. Idempotent."""
    import torch.nn as nn

    original_forward = nn.Dropout.forward
    if getattr(original_forward, _MARKER, False):
        return False

    def forward(self, input):
        # The option is read per call, so a later job in the same process that turns it off gets the stock forward.
        if self.p == 0.0 and is_enabled():
            return input
        return original_forward(self, input)

    setattr(forward, _MARKER, True)
    nn.Dropout.forward = forward
    logger.info("%s nn.Dropout with p == 0 now returns its input", _LOG_PREFIX)
    return True
