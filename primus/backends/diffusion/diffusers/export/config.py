###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Options of the weight export (section ``primus_diffusion_export``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_export"
options.declare(
    SECTION,
    "dtype",  # cast floating tensors before the gather ("bfloat16", "float16", "float32"); unset keeps the stored dtype
    "to_cpu",  # move each gathered tensor to host memory (a consumer that writes files); false keeps it on the device
    "lora_only",  # export the adapter only (LoRA runs); false exports the base weights; unset: adapter for LoRA runs
    "rank0_only",  # gather on every rank (a collective) but yield only on rank 0; the other ranks drain the generator
)

_DTYPES = ("bfloat16", "float16", "float32")


@dataclass(frozen=True)
class ExportConfig:
    dtype: Optional[str] = None
    to_cpu: bool = False
    rank0_only: bool = False
    lora_only: Optional[bool] = None  #: None: the adapter for a LoRA run, the full weights otherwise

    def __post_init__(self) -> None:
        if self.dtype is not None and self.dtype not in _DTYPES:
            raise ValueError(f"{SECTION}.dtype must be one of {_DTYPES}, got {self.dtype!r}")

    @classmethod
    def from_options(cls) -> "ExportConfig":
        lora_only = options.get(f"{SECTION}.lora_only")
        return cls(
            dtype=options.string(f"{SECTION}.dtype", "") or None,
            to_cpu=options.flag(f"{SECTION}.to_cpu", False),
            rank0_only=options.flag(f"{SECTION}.rank0_only", False),
            lora_only=None if lora_only is None else options.flag(f"{SECTION}.lora_only"),
        )

    def torch_dtype(self):
        import torch

        return getattr(torch, self.dtype) if self.dtype else None
