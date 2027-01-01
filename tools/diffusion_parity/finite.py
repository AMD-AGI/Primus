# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""One finiteness rule for the parity tools (standard library only): a metric that is not finite is a failure.

``max`` and ``min`` keep the value they hold when a comparison is false, and every comparison with ``nan`` is false, so
folding a list of metrics into a worst case with them drops a ``nan`` (``max(0.0, nan)`` is ``0.0``; ``max([nan, 1.0])``
is ``nan`` but ``max([1.0, nan])`` is ``1.0``). The verdicts read that worst case, so a candidate whose outputs or
gradients are ``nan`` would pass. ``worst_max`` and ``worst_min`` give a non-finite value back instead, and
``nonfinite`` names the metrics that are not finite, for a verdict that lists its failures.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, List, Mapping


def is_finite(x: Any) -> bool:
    """True for a finite number (int, float, or a one-element tensor); anything else, ``nan`` and ``inf`` included, is not."""
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def worst_max(*values: float) -> float:
    """The largest of ``values``, or the first one that is not finite: a ``nan`` is the worst case, it is never skipped."""
    for v in values:
        if not is_finite(v):
            return v
    return max(values)


def worst_min(*values: float) -> float:
    """The smallest of ``values``, or the first one that is not finite (see :func:`worst_max`)."""
    for v in values:
        if not is_finite(v):
            return v
    return min(values)


def nonfinite(named: Mapping[str, Any]) -> List[str]:
    """The names in ``named`` whose value (a number, or a list of numbers) holds something that is not finite."""
    bad = []
    for name, value in named.items():
        items: Iterable[Any] = value if isinstance(value, (list, tuple)) else (value,)
        if not all(is_finite(x) for x in items):
            bad.append(name)
    return bad
