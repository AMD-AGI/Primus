###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Declares the export options (imported by ``components.load_all``). ``exporter_from_options()`` builds the
exporter the options describe."""

from __future__ import annotations

from primus.backends.diffusion.diffusers.export.config import ExportConfig


def exporter_from_options():
    from primus.backends.diffusion.diffusers.export.exporter import (
        DiffusersWeightExporter,
    )

    cfg = ExportConfig.from_options()
    return DiffusersWeightExporter(dtype=cfg.torch_dtype(), to_cpu=cfg.to_cpu, rank0_only=cfg.rank0_only)
