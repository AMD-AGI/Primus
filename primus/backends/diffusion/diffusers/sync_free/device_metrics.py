###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Objective metrics as device scalars while the loop is sync-free.

An objective builds its metrics with :func:`metric` instead of ``float(...)``: a host float in the default (sync) loop,
a detached device tensor inside :func:`device_metrics` (which the engine enters in sync-free mode). The float is a
blocking device read, so an objective that calls it directly would put one host sync per micro-batch back.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Union

import torch

_DEVICE = contextvars.ContextVar("primus_diffusers_device_metrics", default=False)


@contextlib.contextmanager
def device_metrics(on: bool = True):
    token = _DEVICE.set(bool(on))
    try:
        yield
    finally:
        _DEVICE.reset(token)


def active() -> bool:
    return _DEVICE.get()


def metric(value: torch.Tensor) -> Union[float, torch.Tensor]:
    """``value`` as the loop wants it: a host float (sync loop) or the detached device tensor (sync-free loop)."""
    value = value.detach()
    return value if _DEVICE.get() else float(value)
