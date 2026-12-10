###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Training loop (placeholder; lands with the trainer change)."""

from __future__ import annotations

from primus.backends.diffusion.diffusers import DiffusersPathNotAvailable


class DiffusersTrainer:
    """Placeholder; the trainer change replaces it with the real trainer."""

    def __init__(self, *args, **kwargs):
        raise DiffusersPathNotAvailable(
            "model.impl: diffusers is not available yet (the trainer has not landed yet)."
        )
