###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The process-wide parallel layout, set once by the trainer before the model is built.

Model-build hooks (context parallelism, FSDP) read it instead of taking a mesh argument, because hooks have the
fixed ``apply(model, config)`` signature. Tests set and clear it with ``set_parallel_mesh``.
"""

from __future__ import annotations

from typing import Optional

from primus.backends.diffusion.diffusers.distributed.mesh import ParallelMesh

_current: Optional[ParallelMesh] = None


def set_parallel_mesh(mesh: Optional[ParallelMesh]) -> None:
    global _current
    _current = mesh


def get_parallel_mesh() -> Optional[ParallelMesh]:
    return _current
