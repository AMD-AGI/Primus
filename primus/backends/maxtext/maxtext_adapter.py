###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""
MaxText BackendAdapter implementation.

This is the MaxText counterpart of ``TorchTitanAdapter``. It is responsible for:

    - Preparing the MaxText/JAX backend environment
    - Converting Primus module config → MaxText PyConfig
    - Providing the MaxText trainer class to Primus
    - Exposing a backend version string for patching/diagnostics
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import primus.backends.maxtext.patches  # noqa: F401  # Register patches
from primus.backends.maxtext.argument_builder import MaxTextConfigBuilder
from primus.core.backend.backend_adapter import BackendAdapter
from primus.core.utils.module_utils import log_rank_0, warning_rank_0


class MaxTextAdapter(BackendAdapter):
    """
    Complete BackendAdapter implementation for MaxText.

    This adapter is designed to:
        - Integrate MaxText's PyConfig with Primus configs
        - Apply setup/build_args patches via the unified patch system
        - Load the appropriate MaxText trainer class
    """

    def __init__(self, framework: str = "maxtext"):
        super().__init__(framework)
        self.third_party_dir_name = "maxtext"

    def env_defaults(self) -> list:
        """
        Declarative MaxText/JAX performance + architecture environment.

        This is the single source of truth for all MaxText env that Primus owns
        (XLA_FLAGS incl. the fp8 MoE autotune fix, NVTE/HIP/HSA tunables, and the
        two arch-gated exceptions RCCL_WARP_SPEED_AUTO/HSA_NO_SCRATCH_RECLAIM).

        The base adapter applies these via ``os.environ`` (arch-gated,
        ``setdefault`` semantics; ``XLA_FLAGS`` merged per-flag) in
        :meth:`prepare_backend`, i.e. before JAX/XLA is imported by the trainer.

        Effective precedence (highest wins):
            XLA_FLAGS_APPEND  >  per-config ``env:``  >  these defaults  >  inherited
        """
        from primus.backends.maxtext.env_spec import maxtext_env_defaults

        return maxtext_env_defaults()

    def prepare_backend(self, config: Any):
        _bind_one_gpu_per_process()
        super().prepare_backend(config)
        if getattr(getattr(config, "params", None), "use_turbo_deepep_dispatch", False):
            _disable_async_collectives_for_deepep()

    def setup_backend_path(self, backend_path=None) -> str:
        """
        Set up MaxText backend path.

        MaxText requires the 'src' subdirectory in sys.path after Dec Version.
        """
        # Call parent to set up the main backend path
        resolved = super().setup_backend_path(backend_path)
        src_path = Path(resolved) / "src"
        if src_path.exists() and str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))
            log_rank_0(f"sys.path.insert → {src_path}")

        return resolved

    # Config → MaxText PyConfig
    def convert_config(self, params: Any):
        """
        Convert Primus params → MaxText configuration namespace.

        This layer:
            - Takes params (SimpleNamespace, which is module_config.params)
            - Produces a MaxText-compatible SimpleNamespace

        Note: build_args patches are applied automatically by the runtime
        after this method returns.

        Args:
            params: module_config.params (SimpleNamespace with all merged params)

        Returns:
            MaxText configuration SimpleNamespace
        """
        # Instantiate the builder
        builder = MaxTextConfigBuilder()

        # Feed in config params (already merged with CLI overrides in train_runtime)
        builder.update(params)

        # Produce the final MaxText config
        maxtext_config = builder.finalize()

        log_rank_0("[Primus:MaxTextAdapter] Converted Primus module params → MaxText config")
        return maxtext_config

    # Load Trainer Class
    def load_trainer_class(self, stage: str = "pretrain"):
        """
        This allows Primus runtime to remain agnostic to the actual trainer
        implementation (pretrain, sft, etc.).
        """
        if stage == "pretrain":
            from primus.backends.maxtext.maxtext_pretrain_trainer import (
                MaxTextPretrainTrainer,
            )

            return MaxTextPretrainTrainer
        else:
            raise ValueError(f"Invalid stage: {stage}")

    # Version Detection
    def detect_backend_version(self) -> str:
        """
        Detect MaxText version for logging and patching.

        MaxText typically doesn't have a version number, so we return a placeholder.
        """
        try:
            import MaxText

            if hasattr(MaxText, "__version__"):
                return MaxText.__version__
        except Exception as exec:
            warning_rank_0(f"MaxTextAdapter: Failed to detect MaxText version: {exec}")

        return "unknown"


def _bind_one_gpu_per_process() -> None:
    """Under torchrun (one process per GPU, used for Primus-Turbo DeepEP), give each JAX process its GPU.

    Runs before JAX is imported. Each process sees only its GPU (HIP_VISIBLE_DEVICES), and MaxText's GPU
    distributed init gets the torchrun world as its processes (NNODES/NODE_RANK) with the JAX coordinator on
    MASTER_PORT + 1 (torchrun's own store listens on MASTER_PORT).
    """
    if "TORCHELASTIC_RUN_ID" not in os.environ or "LOCAL_RANK" not in os.environ:
        return
    local_rank = int(os.environ["LOCAL_RANK"])
    visible = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(local_rank + 1)]
    os.environ["HIP_VISIBLE_DEVICES"] = devices[local_rank]
    # MaxText would pass CUDA_VISIBLE_DEVICES to jax.distributed.initialize as local device ids
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ["NNODES"] = os.environ["WORLD_SIZE"]
    os.environ["NODE_RANK"] = os.environ["RANK"]
    os.environ["JAX_COORDINATOR_IP"] = os.environ.get("MASTER_ADDR", "localhost")
    os.environ["JAX_COORDINATOR_PORT"] = str(int(os.environ.get("MASTER_PORT", "29500")) + 1)
    log_rank_0(
        f"[Primus:MaxTextAdapter] torchrun launch: one GPU per JAX process ({os.environ['WORLD_SIZE']} processes, "
        f"coordinator {os.environ['JAX_COORDINATOR_IP']}:{os.environ['JAX_COORDINATOR_PORT']})"
    )


# XLA collective kinds whose async (separate-stream) execution is turned off for DeepEP
_DEEPEP_SYNC_COLLECTIVES = (
    "ALLREDUCE,ALLGATHER,REDUCESCATTER,COLLECTIVEBROADCAST,ALLTOALL,COLLECTIVEPERMUTE,RAGGEDALLTOALL"
)


def _disable_async_collectives_for_deepep() -> None:
    """Run XLA's collectives on the compute stream when Primus-Turbo DeepEP is on.

    RCCL collectives running concurrently with the DeepEP kernels (XLA's default: async collectives on their own
    streams) intermittently corrupt the tokens DeepEP delivers (NaN or silently wrong loss). On the compute stream
    they cannot overlap, which measured no slower with DeepEP. Appended last, so it overrides any XLA_FLAGS setting.
    """
    from primus.core.backend.env_registry import append_xla_flags

    flag = f"--xla_gpu_disable_async_collectives={_DEEPEP_SYNC_COLLECTIVES}"
    os.environ["XLA_FLAGS"] = append_xla_flags(os.environ.get("XLA_FLAGS", ""), flag)
    log_rank_0(f"[Primus:MaxTextAdapter] use_turbo_deepep_dispatch: XLA collectives synchronous ({flag})")
