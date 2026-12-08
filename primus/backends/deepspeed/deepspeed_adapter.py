###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Backend adapter for DeepSpeed (third_party/DeepSpeed, pinned to v0.20.2)."""

from __future__ import annotations

from typing import Any, Optional

from primus.core.backend.backend_adapter import BackendAdapter
from primus.core.utils.module_utils import log_rank_0

# Minor version the backend is written and validated against.
SUPPORTED_DEEPSPEED_SERIES = "0.20."


class DeepSpeedAdapter(BackendAdapter):
    def __init__(self, framework: str = "deepspeed"):
        super().__init__(framework)
        # Submodule lives at third_party/DeepSpeed.
        self.third_party_dir_name = "DeepSpeed"

    def convert_config(self, params: Any):
        from primus.backends.deepspeed.argument_builder import build_deepspeed_args

        args = build_deepspeed_args(params)
        log_rank_0(
            f"[Primus:DeepSpeedAdapter] Converted config -> zero_stage={args.zero_stage} "
            f"dp={args.data_parallel_size} grad_accum={args.gradient_accumulation_steps}"
        )
        return args

    def load_trainer_class(self, stage: str = "pretrain", trainer_class: Optional[str] = None):
        if stage == "pretrain":
            from primus.backends.deepspeed.deepspeed_pretrain_trainer import (
                DeepSpeedPretrainTrainer,
            )

            return DeepSpeedPretrainTrainer
        raise ValueError(f"[Primus:DeepSpeedAdapter] unsupported stage: {stage!r} (supported: 'pretrain')")

    def detect_backend_version(self) -> str:
        try:
            import deepspeed
        except ImportError as e:
            raise RuntimeError(
                "DeepSpeed is not importable. The runner hook "
                "runner/helpers/hooks/train/pretrain/deepspeed/00_install_requirements.sh installs it "
                "from third_party/DeepSpeed; run `git submodule update --init third_party/DeepSpeed`."
            ) from e
        version = deepspeed.__version__
        if not version.startswith(SUPPORTED_DEEPSPEED_SERIES):
            raise RuntimeError(
                f"DeepSpeed {version} found, but the Primus DeepSpeed backend targets "
                f"{SUPPORTED_DEEPSPEED_SERIES}x (pinned v0.20.2). A source checkout that was never "
                f"`pip install`ed reports 0.0.0."
            )
        return version
