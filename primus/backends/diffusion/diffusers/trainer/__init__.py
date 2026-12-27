###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Training loop calling registered extension points."""

from __future__ import annotations

from primus.backends.diffusion.diffusers.trainer.data_source import (  # noqa: F401
    CallableSource,
    DataSource,
    build_data_source,
    register_data_source,
)
from primus.backends.diffusion.diffusers.trainer.loop import (  # noqa: F401
    TrainerLoop,
    latest_checkpoint,
)


def __getattr__(name: str):
    # ``DiffusersTrainer`` pulls in Primus core; import it on first use so ``trainer.loop`` stays framework-free
    if name == "DiffusersTrainer":
        from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

        return DiffusersTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
