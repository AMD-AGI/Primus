###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The parallel layout of the diffusers path: ``(dp_replicate, dp_shard, ring, ulysses)``, with ``cp`` = ring x ulysses.

Rank layout (innermost last): ``rank = (replicate * dp_shard + shard) * cp + cp_rank``, so the ranks of one
context-parallel group are consecutive and share a node first. ``ring`` (outer) and ``ulysses`` (inner) are
real axes of this one mesh; ``cp`` and ``dp_shard_cp`` are flattened from them, and the same mesh goes to
diffusers' ``ContextParallelConfig`` (no second CP mesh exists).

* FSDP2 shards over the flattened ``dp_shard x cp`` group (parameters are replicated across CP, so sharding
  them there saves memory) and replicates over ``dp_replicate`` (HSDP). The replicate dimension is kept as its
  own mesh dimension, so HSDP replicates across it and shards within the rest.
* Data parallelism is ``dp_replicate x dp_shard``: each such rank reads different samples; the ranks of a CP
  group read the same sample and draw the same noise and timesteps.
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

    def __post_init__(self) -> None:
        for name in ("dp_replicate", "dp_shard", "cp", "cp_ring"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.cp % self.cp_ring:
            raise ValueError(
                f"parallelism.ring_degree ({self.cp_ring}) must divide parallelism.sp_size ({self.cp}); "
                f"the Ulysses degree is sp_size / ring_degree"
            )

    @property
    def world_size(self) -> int:
        return self.dp_replicate * self.dp_shard * self.cp

    @property
    def dp_size(self) -> int:
        """Ranks that read different samples."""
        return self.dp_replicate * self.dp_shard

    def coords(self, rank: int) -> Tuple[int, int, int]:
        """``(replicate, shard, cp_rank)`` of a global rank."""
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} outside world of {self.world_size}")
        cp_rank = rank % self.cp
        dp_index = rank // self.cp
        return dp_index // self.dp_shard, dp_index % self.dp_shard, cp_rank

    def dp_rank(self, rank: int) -> int:
        """Index among the data-parallel ranks (the sample stream this rank reads)."""
        return rank // self.cp


def resolve_dims(
    world_size: int, dp_replicate: int = 1, cp: int = 1, dp_shard: Optional[int] = None, cp_ring: int = 1
) -> ParallelDims:
    """Fill in ``dp_shard`` (the remainder of the world) and check the product."""
    if dp_replicate < 1 or cp < 1:
        raise ValueError("dp_replicate and cp must be >= 1")
    if dp_shard is None or dp_shard <= 0:
        if world_size % (dp_replicate * cp):
            raise ValueError(
                f"world size {world_size} is not divisible by dp_replicate ({dp_replicate}) x cp ({cp})"
            )
        dp_shard = world_size // (dp_replicate * cp)
    dims = ParallelDims(dp_replicate, dp_shard, cp, cp_ring)
    if dims.world_size != world_size:
        raise ValueError(
            f"dp_replicate ({dp_replicate}) x dp_shard ({dp_shard}) x cp ({cp}) = {dims.world_size} "
            f"does not match the world size {world_size}"
        )
    return dims


@dataclass
class ParallelMesh:
    dims: ParallelDims
    mesh: Any  # DeviceMesh with dims (dp_replicate, dp_shard, ring, ulysses) and the flattened cp, dp_shard_cp, dp; None for one rank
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
        (dims.dp_replicate, dims.dp_shard, dims.cp_ring, dims.cp // dims.cp_ring),
        mesh_dim_names=("dp_replicate", "dp_shard", "ring", "ulysses"),
    )
    # ``ring`` and ``ulysses`` are real axes (diffusers' ContextParallelConfig indexes mesh["ring"] and
    # mesh["ulysses"] on the mesh it is given); ``cp`` and ``dp_shard_cp`` are flattened views of them.
    mesh["ring", "ulysses"]._flatten("cp")
    mesh["dp_shard", "ring", "ulysses"]._flatten("dp_shard_cp")
    mesh["dp_replicate", "dp_shard"]._flatten("dp")
    return ParallelMesh(dims, mesh, rank)
