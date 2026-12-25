###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Swap ``nn.Linear`` modules for low-precision linears in place.

The pattern of the AutoModel path's ``replace_linears`` (walk, decide, convert, count) without the
AutoModel seam. Conversion is in place (``module.__class__`` changes, nothing is rebuilt), so every
``Parameter`` object, parameter name and ``state_dict`` key stays exactly as it was: the fp32 master
weights, the optimizer, FSDP, checkpoints and the diffusers export keep working untouched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch.nn as nn

from primus.backends.diffusion.diffusers.interface import QuantFilters

logger = logging.getLogger(__name__)

#: Set on a converted module (its label); makes a second pass a no-op instead of wrapping twice.
MARK = "_primus_precision"

#: ``(label, convert)``: ``convert(linear)`` turns the linear into its low-precision class in place.
Choice = Tuple[str, Callable[[nn.Linear], None]]
#: ``(module name, linear) -> Choice``, or ``None`` to keep the linear as it is.
Chooser = Callable[[str, nn.Linear], Optional[Choice]]


@dataclass
class SwapReport:
    converted: Dict[str, List[str]] = field(default_factory=dict)  #: label -> module names
    filtered: int = 0  #: excluded by ``quant_filters()``
    kept: int = 0  #: allowed by the filters but kept (misaligned, or in the high-precision band)
    already: int = 0  #: converted by an earlier pass

    @property
    def total(self) -> int:
        return sum(len(v) for v in self.converted.values())

    def summary(self) -> str:
        parts = ", ".join(f"{len(v)} -> {k}" for k, v in sorted(self.converted.items())) or "0 converted"
        return f"{parts}; {self.kept} kept, {self.filtered} filtered, {self.already} already converted"


def swap_linears(model: nn.Module, filters: QuantFilters, choose: Chooser) -> SwapReport:
    """Convert every ``nn.Linear`` that ``filters`` allows and ``choose`` accepts. Idempotent."""
    report = SwapReport()
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if getattr(module, MARK, None) is not None:
            report.already += 1
        elif type(module).forward is not nn.Linear.forward:
            continue  # a Linear subclass with its own forward would lose that behavior in a class swap
        elif not filters.matches(name):
            report.filtered += 1
        else:
            choice = choose(name, module)
            if choice is None:
                report.kept += 1
                logger.debug(
                    "keeping %s as nn.Linear (not eligible); weight=%s", name, tuple(module.weight.shape)
                )
                continue
            label, convert = choice
            convert(module)
            setattr(module, MARK, label)
            report.converted.setdefault(label, []).append(name)
    return report
