###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Training loop calling registered extension points."""

from __future__ import annotations

from primus.backends.diffusion.diffusers import DiffusersPathNotAvailable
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


class DiffusersTrainer:
    """Placeholder; the trainer change replaces it with the real trainer."""

    def __init__(self, *args, **kwargs):
        raise DiffusersPathNotAvailable(
            "model.impl: diffusers is not available yet (the trainer has not landed yet)."
        )
