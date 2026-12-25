###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from __future__ import annotations

from pathlib import Path
from typing import Any

from primus.backends.diffusion.argument_builder import DiffusionArgBuilder
from primus.backends.diffusion.diffusers import IMPL_DIFFUSERS, IMPL_NATIVE, get_impl
from primus.core.backend.backend_adapter import BackendAdapter
from primus.core.utils.module_utils import log_rank_0


class DiffusionAdapter(BackendAdapter):
    """Primus adapter for PyTorch diffusion training."""

    def __init__(self, framework: str = "diffusion"):
        super().__init__(framework)
        # Set by convert_config; the runtime calls load_trainer_class(stage=...) on the same
        # adapter instance afterwards and does not forward the model section.
        self._impl = IMPL_NATIVE

    def setup_backend_path(self, backend_path=None) -> str:
        """Validate the Primus-owned in-tree diffusion package."""
        if backend_path:
            raise ValueError(
                "The diffusion backend is built into Primus and does not support "
                f"external backend_path overrides. Got: {backend_path}"
            )

        resolved = Path(__file__).resolve().parent
        if not resolved.exists():
            raise FileNotFoundError(f"[Primus:Diffusion] backend package does not exist: {resolved}")

        resolved_str = str(resolved)
        try:
            log_rank_0(f"[Primus:Diffusion] using in-tree backend package -> {resolved_str}")
        except Exception:
            # Best-effort startup logging should not block backend setup.
            pass

        return resolved_str

    def convert_config(self, params: Any):
        self._impl = get_impl(params)
        if self._impl == IMPL_DIFFUSERS:
            # model.impl: diffusers -> the new package; the native builder is not involved.
            from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder

            builder = DiffusersArgBuilder()
            builder.update(params)
            return builder.finalize()
        builder = DiffusionArgBuilder()
        builder.update(params)
        diffusion_args = builder.finalize()
        # convert_config is also called by the standalone prepare hook, where the
        # Primus logger may not be initialized yet; guard the informational log.
        try:
            model_name = getattr(getattr(diffusion_args, "model", {}), "get", lambda *_: None)("name")
            log_rank_0(f"[Primus:DiffusionAdapter] Converted Primus module params -> {model_name} args")
        except Exception:
            # Standalone prepare hooks may run before the Primus logger is bound.
            pass
        return diffusion_args

    def load_trainer_class(self, stage: str = "pretrain"):
        if self._impl == IMPL_DIFFUSERS:
            if stage not in ("pretrain", "posttrain", "sft"):
                raise ValueError(f"Invalid stage for Diffusion backend: {stage}")
            from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

            return DiffusersTrainer
        if stage in ("pretrain", "posttrain", "sft"):
            from primus.backends.diffusion.diffusion_pretrain_trainer import (
                DiffusionPretrainTrainer,
            )

            return DiffusionPretrainTrainer
        raise ValueError(f"Invalid stage for Diffusion backend: {stage}")

    def detect_backend_version(self) -> str:
        return "in-tree"
