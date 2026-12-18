###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The parallel layout of the diffusers path: ``(dp_replicate, dp_shard, ring, ulysses, tp)``, with ``cp`` = ring x ulysses.

Rank layout (innermost last): ``rank = ((replicate * dp_shard + shard) * cp + cp_rank) * tp + tp_rank``, so the
ranks of one tensor-parallel group are consecutive and share a node first. With ``tp = 1`` (the default) this is
the four-axis ``(dp_replicate, dp_shard, ring, ulysses)`` layout, rank for rank. ``ring`` (outer) and ``ulysses``
(inner) are real axes of this one mesh; ``cp`` and ``dp_shard_cp`` are flattened from them, and the same mesh goes
to diffusers' ``ContextParallelConfig`` (no second CP mesh exists). The CP ranks of a group are strided by ``tp``.

* FSDP2 shards over the flattened ``dp_shard x cp`` group (parameters are replicated across CP, so sharding
  them there saves memory) and replicates over ``dp_replicate`` (HSDP). The replicate dimension is kept as its
  own mesh dimension, so HSDP replicates across it and shards within the rest.
* Data parallelism is ``dp_replicate x dp_shard``: each such rank reads different samples; the ranks of a CP
  or a TP group read the same sample and draw the same noise and timesteps.
* Tensor parallelism shards the parameters it plans (``tp_plan()``) over the ``tp`` dimension; they are
  DTensors on ``mesh["tp"]``, and FSDP2 shards them again over ``dp_shard_cp`` (the torchtitan 2-D pattern). TP
  gradients are not partial sums over TP, so the FSDP divide factor stays the data-parallel size.
* Gradients: under CP every rank's weight gradient is a partial sum over its sequence shard. FSDP's reduce
  over ``dp_shard x cp`` sums those partials; the divide factor is the *data-parallel* size, so the result
  is the mean over samples, not over sequence shards.

``ParallelDims`` and the rank arithmetic need no process group (shape tests run anywhere);
``build_mesh`` creates the ``DeviceMesh``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class ParallelDims:
    dp_replicate: int = 1
    dp_shard: int = 1
    cp: int = 1
    cp_ring: int = (
        1  #: ring-attention part of ``cp`` (the rest, ``cp // cp_ring``, is Ulysses); the mesh axis ``ring``
    )
    tp: int = 1  #: tensor-parallel degree, the innermost mesh dimension
    tp_sequence_parallel: bool = (
        False  #: opt-in sequence parallelism over the TP group (not a mesh axis; see ``tp_sp.py``)
    )

    def __post_init__(self) -> None:
        for name in ("dp_replicate", "dp_shard", "cp", "cp_ring", "tp"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.cp % self.cp_ring:
            raise ValueError(
                f"parallelism.ring_degree ({self.cp_ring}) must divide parallelism.sp_size ({self.cp}); "
                f"the Ulysses degree is sp_size / ring_degree"
            )

    @property
    def world_size(self) -> int:
        return self.dp_replicate * self.dp_shard * self.cp * self.tp

    @property
    def dp_size(self) -> int:
        """Ranks that read different samples."""
        return self.dp_replicate * self.dp_shard

    def coords(self, rank: int) -> Tuple[int, int, int, int]:
        """``(replicate, shard, cp_rank, tp_rank)`` of a global rank."""
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} outside world of {self.world_size}")
        tp_rank = rank % self.tp
        cp_rank = (rank // self.tp) % self.cp
        dp_index = rank // (self.tp * self.cp)
        return dp_index // self.dp_shard, dp_index % self.dp_shard, cp_rank, tp_rank

    def is_mp_src(self, rank: int) -> bool:
        """True on one rank per model-parallel (CP x TP) group: the peers hold the same outputs and provider state."""
        return rank % self.tp == 0 and (rank // self.tp) % self.cp == 0

    def dp_rank(self, rank: int) -> int:
        """Index among the data-parallel ranks (the sample stream this rank reads): the CP and TP peers of a rank
        share it."""
        return rank // (self.cp * self.tp)


def resolve_dims(
    world_size: int,
    dp_replicate: int = 1,
    cp: int = 1,
    dp_shard: Optional[int] = None,
    cp_ring: int = 1,
    tp: int = 1,
    tp_sequence_parallel: bool = False,
) -> ParallelDims:
    """Fill in ``dp_shard`` (the remainder of the world) and check the product."""
    if dp_replicate < 1 or cp < 1 or tp < 1:
        raise ValueError("dp_replicate, cp and tp must be >= 1")
    if dp_shard is None or dp_shard <= 0:
        if world_size % (dp_replicate * cp * tp):
            raise ValueError(
                f"world size {world_size} is not divisible by dp_replicate ({dp_replicate}) x cp ({cp}) "
                f"x tp ({tp})"
            )
        dp_shard = world_size // (dp_replicate * cp * tp)
    dims = ParallelDims(dp_replicate, dp_shard, cp, cp_ring, tp, tp_sequence_parallel)
    if dims.world_size != world_size:
        raise ValueError(
            f"dp_replicate ({dp_replicate}) x dp_shard ({dp_shard}) x cp ({cp}) x tp ({tp}) = "
            f"{dims.world_size} does not match the world size {world_size}"
        )
    return dims


@dataclass
class ParallelMesh:
    dims: ParallelDims
    mesh: Any  # DeviceMesh with dims (dp_replicate, dp_shard, ring, ulysses, tp) and the flattened cp, dp_shard_cp, dp; None for one rank
    rank: int = 0

    @property
    def dp_rank(self) -> int:
        return self.dims.dp_rank(self.rank)

    @property
    def dp_size(self) -> int:
        return self.dims.dp_size

    @property
    def fsdp_mesh(self) -> Any:
        """The mesh FSDP2 shards over: ``dp_shard x cp`` flattened, with ``dp_replicate`` outside it (HSDP) when > 1."""
        if self.mesh is None:
            return None
        shard_cp = self.mesh["dp_shard_cp"]
        if self.dims.dp_replicate > 1:
            return self.mesh["dp_replicate", "dp_shard_cp"]
        return shard_cp

    @property
    def cp_group(self) -> Any:
        return None if self.mesh is None or self.dims.cp == 1 else self.mesh["cp"].get_group()

    @property
    def tp_mesh(self) -> Any:
        """The 1-D tensor-parallel sub-mesh (``None`` without TP or on one rank)."""
        return None if self.mesh is None or self.dims.tp == 1 else self.mesh["tp"]

    @property
    def tp_group(self) -> Any:
        return None if self.mesh is None or self.dims.tp == 1 else self.mesh["tp"].get_group()

    @property
    def dp_group(self) -> Any:
        return None if self.mesh is None else self.mesh["dp"].get_group()


def build_mesh(dims: ParallelDims, device_type: str = "cuda") -> ParallelMesh:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    initialized = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if initialized else 0
    # Compare with the process group first: a default ParallelDims() (world size 1) under several ranks is an error,
    # not a silent "no mesh" on every rank.
    if initialized and dist.get_world_size() != dims.world_size:
        raise ValueError(f"mesh needs {dims.world_size} ranks, the process group has {dist.get_world_size()}")
    if dims.world_size == 1:
        return ParallelMesh(dims, None, rank)
    if not initialized:
        raise RuntimeError("torch.distributed must be initialized before building the mesh")
    mesh = init_device_mesh(
        device_type,
        (dims.dp_replicate, dims.dp_shard, dims.cp_ring, dims.cp // dims.cp_ring, dims.tp),
        mesh_dim_names=("dp_replicate", "dp_shard", "ring", "ulysses", "tp"),
    )
    # ``ring`` and ``ulysses`` are real axes (diffusers' ContextParallelConfig indexes mesh["ring"] and
    # mesh["ulysses"] on the mesh it is given); ``cp`` and ``dp_shard_cp`` are flattened views of them.
    mesh["ring", "ulysses"]._flatten("cp")
    mesh["dp_shard", "ring", "ulysses"]._flatten("dp_shard_cp")
    mesh["dp_replicate", "dp_shard"]._flatten("dp")
    return ParallelMesh(dims, mesh, rank)
