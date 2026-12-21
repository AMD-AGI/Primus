###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Asynchronous host-to-device copy for draws made on a CPU generator.

The objectives draw noise and timesteps on the loop's CPU generator (reproducible, the native recipe) and move them to the
device. ``tensor.to("cuda")`` from pageable memory is a blocking copy: ATen stages it and synchronizes the stream, so the
host waits for the whole queued previous step, three times per micro-batch. A pinned source with ``non_blocking=True`` is a
``cudaMemcpyAsync`` ordered on the current stream; the caching host allocator keeps the pinned block alive until the copy's
event. The values are the same bits: the same generator, the same order, only the copy is asynchronous.
"""

from __future__ import annotations

from typing import Optional

import torch


def _is_cuda(device: Optional[torch.device]) -> bool:
    return device is not None and torch.device(device).type == "cuda"


def to_device_async(
    t: torch.Tensor,
    device: Optional[torch.device],
    dtype: Optional[torch.dtype] = None,
    record_stream: bool = False,
) -> torch.Tensor:
    """``t.to(device, dtype)``; from a CPU tensor to a CUDA device it goes through pinned memory with ``non_blocking``.

    ``record_stream``: also tell the caching allocator the result is used on the current stream (for a tensor that a
    consumer on another stream may read, or that is freed while the copy is queued)."""
    if device is None:
        return t if dtype is None else t.to(dtype)
    if _is_cuda(device) and t.device.type == "cpu":
        out = t.pin_memory().to(device, dtype, non_blocking=True)
        if record_stream:
            out.record_stream(torch.cuda.current_stream())
        return out
    return t.to(device) if dtype is None else t.to(device, dtype)
