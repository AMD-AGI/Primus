###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The parallel layout of the diffusers path: ``([pp,] dp_replicate, dp_shard, ring, ulysses, tp)``, with ``cp`` = ring x ulysses.

Rank layout (innermost last): ``rank = (((pp_rank * dp_replicate + replicate) * dp_shard + shard) * cp + cp_rank) * tp +
tp_rank``, so the ranks of one tensor-parallel group are consecutive and share a node first. With ``pp = 1`` (the
default) the mesh is the five-axis ``(dp_replicate, dp_shard, ring, ulysses, tp)`` mesh, rank for rank; with ``tp = 1``
as well it is the four-axis layout without ``tp``. The pipeline axis ``pp`` is the outermost one (pipeline stages
exchange a few activation tensors point to point, so that hop is the one that should cross nodes; tp and cp collectives
stay innermost) and exists in the mesh only when ``pp > 1``. The ranks of one stage form the sub-layout above; the
peers of a rank on the other stages share its ``dp_rank`` (same samples, same noise). ``ring`` (outer) and ``ulysses``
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

**Expert parallelism (``ep``)** is not an axis of this mesh. The expert mesh ``(ep_shard, ep)`` is carved, **per pipeline stage and per
tensor-parallel coordinate**, from the **data-parallel and context-parallel ranks together** (AutoModel ``_create_moe_mesh`` flattens
``dp_replicate, dp_shard, cp`` and unflattens it into ``(ep_shard, ep)``; here the flattened ``dp_cp`` dimension of the main mesh is
unflattened, so the groups never leave a stage or a TP coordinate): within one stage the flat order is the rank order above, ``ep`` is the
inner axis, so an EP group is ``ep`` consecutive fold indices (consecutive ranks when ``tp = 1``) and ``ep_shard = fold / ep``, where the fold is
the ``dp x cp`` ranks of the stage (the whole world when ``pp = tp = 1``). ``ep`` must divide ``dp_size * cp`` and may exceed ``dp_shard`` when CP ranks are
folded in. The global rank of fold index ``f`` at stage ``p`` and TP coordinate ``t`` is ``p * stage_size + f * tp + t``; ``ep_rank = f % ep``. The EP ranks of a group may be different samples (data-parallel peers), different sequence shards of one sample (CP peers),
or both; the dispatch does not care, every rank routes the tokens it holds. Example, world 8 (``rank = dp * cp + cp_rank``)::

    dp=2 x cp=4          rank:   0  1  2  3 | 4  5  6  7
    sample (dp_rank)             0  0  0  0 | 1  1  1  1
    sequence shard (cp_rank)     0  1  2  3 | 0  1  2  3
    ep=4 -> ep_rank              0  1  2  3 | 0  1  2  3     EP groups {0-3} {4-7}   ep_shard groups {0,4} {1,5} {2,6} {3,7}
    ep=8 -> ep_rank              0  1  2  3   4  5  6  7     one EP group; ep_shard size 1
    ep=2 -> ep_rank              0  1  0  1 | 0  1  0  1     EP groups {0,1} {2,3} {4,5} {6,7}  ep_shard groups {0,2,4,6} {1,3,5,7}

Gradient rules in the folded layout (every rank of the fold holds ``1/fold`` of the stage's tokens; a rank's loss is its shard's tokens divided by the
sample's full token count, so the sum over the CP ranks of a sample is that sample's loss): the experts' gradient of EP rank ``g`` is
summed over its EP group by the backward all-to-all and over ``ep_shard`` by FSDP2, i.e. over **all ranks of the fold** (each token of the stage
is processed exactly once); the divide factor is ``dp_size`` (not ``ep_shard`` nor ``dp_size * cp``). A replicated parameter (router,
shared expert, attention) is summed over ``dp_shard x cp`` (and averaged over ``dp_replicate``) by its FSDP unit with the same
divide factor. Expert-choice routing is refused with ``cp > 1`` (its per-token choice needs the whole sequence); token-choice is allowed.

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
    pp: int = (
        1  #: pipeline-parallel degree (stages), the outermost mesh dimension; present in the mesh only when > 1
    )
    ep: int = (
        1  #: expert-parallel degree: not an axis of the main mesh; the ``(ep_shard, ep)`` expert mesh re-uses the dp x cp ranks of each stage
    )

    def __post_init__(self) -> None:
        for name in ("dp_replicate", "dp_shard", "cp", "cp_ring", "tp", "pp", "ep"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.ep > 1 and self.ep_fold_size % self.ep:
            raise ValueError(
                f"parallelism.ep_size ({self.ep}) must divide the data-parallel size dp_replicate x dp_shard "
                f"({self.dp_size}) x cp ({self.cp}) = {self.ep_fold_size}: the expert-parallel group is carved from the "
                "data-parallel and context-parallel ranks of each pipeline stage"
            )
        if self.cp % self.cp_ring:
            raise ValueError(
                f"parallelism.ring_degree ({self.cp_ring}) must divide parallelism.sp_size ({self.cp}); "
                f"the Ulysses degree is sp_size / ring_degree"
            )

    @property
    def world_size(self) -> int:
        return self.pp * self.stage_size

    @property
    def stage_size(self) -> int:
        """Ranks of one pipeline stage (the whole world when ``pp == 1``)."""
        return self.dp_replicate * self.dp_shard * self.cp * self.tp

    @property
    def dp_size(self) -> int:
        """Ranks that read different samples."""
        return self.dp_replicate * self.dp_shard

    @property
    def ep_fold_size(self) -> int:
        """Ranks the expert mesh is carved from, per pipeline stage and tensor-parallel coordinate: ``dp_replicate x dp_shard x cp``
        (the whole world when ``pp = tp = 1``)."""
        return self.dp_size * self.cp

    def coords(self, rank: int) -> Tuple[int, int, int, int]:
        """``(replicate, shard, cp_rank, tp_rank)`` of a global rank within its pipeline stage (``pp_rank`` is separate)."""
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} outside world of {self.world_size}")
        rank = rank % self.stage_size
        tp_rank = rank % self.tp
        cp_rank = (rank // self.tp) % self.cp
        dp_index = rank // (self.tp * self.cp)
        return dp_index // self.dp_shard, dp_index % self.dp_shard, cp_rank, tp_rank

    def pp_rank(self, rank: int) -> int:
        """The pipeline stage of a global rank (0 when ``pp == 1``)."""
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} outside world of {self.world_size}")
        return rank // self.stage_size

    def _is_cp_tp_src(self, rank: int) -> bool:
        return rank % self.tp == 0 and (rank // self.tp) % self.cp == 0

    def is_mp_src(self, rank: int) -> bool:
        """True on one rank per model-parallel (CP x TP x PP) group: the peers hold the same provider state (noise
        generator, data position), so one of them writes it. Under PP that is the rank of stage 0; the rank that holds
        the loss is on the last stage (:meth:`is_loss_holder`)."""
        return self._is_cp_tp_src(rank % self.stage_size) and self.pp_rank(rank) == 0

    def is_state_writer(self, rank: int) -> bool:
        """True on one rank per data-parallel group and pipeline stage: the stage's CP/TP source rank. It writes the
        provider state (noise generator, the process-wide generators, data position) of its stage, which the other
        ranks of the stage load. Stages draw different amounts from the process-wide generators, so each keeps its own
        state; without pipeline parallelism this is :meth:`is_mp_src`."""
        return self._is_cp_tp_src(rank % self.stage_size)

    def is_loss_holder(self, rank: int) -> bool:
        """True on one rank per model-parallel group that holds the step's outputs: the last pipeline stage's
        CP/TP source rank (the same rank as :meth:`is_mp_src` when ``pp == 1``)."""
        return self._is_cp_tp_src(rank % self.stage_size) and self.pp_rank(rank) == self.pp - 1

    def dp_rank(self, rank: int) -> int:
        """Index among the data-parallel ranks (the sample stream this rank reads): the CP and TP peers of a rank, and
        its pipeline peers on the other stages, share it."""
        return (rank % self.stage_size) // (self.cp * self.tp)


def resolve_dims(
    world_size: int,
    dp_replicate: int = 1,
    cp: int = 1,
    dp_shard: Optional[int] = None,
    cp_ring: int = 1,
    tp: int = 1,
    tp_sequence_parallel: bool = False,
    pp: int = 1,
    ep: int = 1,
) -> ParallelDims:
    """Fill in ``dp_shard`` (the remainder of the world) and check the product (``ep`` re-uses the data-parallel ranks and
    does not enter it)."""
    if dp_replicate < 1 or cp < 1 or tp < 1 or pp < 1:
        raise ValueError("dp_replicate, cp, tp and pp must be >= 1")
    if dp_shard is None or dp_shard <= 0:
        if world_size % (dp_replicate * cp * tp * pp):
            raise ValueError(
                f"world size {world_size} is not divisible by dp_replicate ({dp_replicate}) x cp ({cp}) "
                f"x tp ({tp}) x pp ({pp})"
            )
        dp_shard = world_size // (dp_replicate * cp * tp * pp)
    dims = ParallelDims(dp_replicate, dp_shard, cp, cp_ring, tp, tp_sequence_parallel, pp, ep)
    if dims.world_size != world_size:
        raise ValueError(
            f"dp_replicate ({dp_replicate}) x dp_shard ({dp_shard}) x cp ({cp}) x tp ({tp}) x pp ({pp}) = "
            f"{dims.world_size} does not match the world size {world_size}"
        )
    return dims


@dataclass
class ParallelMesh:
    dims: ParallelDims
    mesh: Any  # DeviceMesh with dims ([pp,] dp_replicate, dp_shard, ring, ulysses, tp) and the flattened cp, dp_shard_cp, dp; None for one rank
    rank: int = 0
    ep_mesh: Any = (
        None  #: 2-D DeviceMesh ``(ep_shard, ep)`` over this rank's dp x cp fold (its stage and TP coordinate; ``ep`` innermost); only when ``ep > 1``
    )
    dp_cp_mesh: Any = (
        None  #: flattened ``dp_cp`` mesh of this rank's stage and TP coordinate; built only with ep, pp or tp > 1
    )

    @property
    def dp_rank(self) -> int:
        return self.dims.dp_rank(self.rank)

    @property
    def dp_size(self) -> int:
        return self.dims.dp_size

    @property
    def cp_rank(self) -> int:
        """Index of this rank in its context-parallel group (0 without CP): which sequence shard it holds."""
        return self.dims.coords(self.rank)[2]

    @property
    def pp_rank(self) -> int:
        return self.dims.pp_rank(self.rank)

    @property
    def is_first_stage(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_stage(self) -> bool:
        return self.pp_rank == self.dims.pp - 1

    @property
    def pp_mesh(self) -> Any:
        """The 1-D pipeline sub-mesh (``None`` without PP or on one rank)."""
        return None if self.mesh is None or self.dims.pp == 1 else self.mesh["pp"]

    @property
    def pp_group(self) -> Any:
        """The process group of this rank's pipeline peers (same replica, cp and tp coordinates, one rank per stage)."""
        return None if self.mesh is None or self.dims.pp == 1 else self.mesh["pp"].get_group()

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

    @property
    def data_cp_group(self) -> Any:
        """The process group of every rank that holds tokens of the same global batch and the same pipeline stage and TP
        coordinate: ``dp_replicate x dp_shard x cp`` (the whole world when ``pp = tp = 1``). Per-step statistics of a
        token-level router (expert loads) are summed over it."""
        if self.mesh is None:
            return None
        if self.dp_cp_mesh is None:  # pp = tp = 1: the fold is the whole world
            import torch.distributed as dist

            return dist.group.WORLD
        return self.dp_cp_mesh.get_group()

    @property
    def ep_shard_mesh(self) -> Any:
        """The 1-D ``ep_shard`` slice of the expert mesh (FSDP2 shards the experts over it); ``None`` without EP."""
        return None if self.ep_mesh is None else self.ep_mesh["ep_shard"]

    @property
    def ep_group(self) -> Any:
        """The process group of this rank's expert-parallel peers (consecutive fold indices of its stage's dp x cp layout)."""
        return None if self.ep_mesh is None else self.ep_mesh["ep"].get_group()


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
    shape = (dims.dp_replicate, dims.dp_shard, dims.cp_ring, dims.cp // dims.cp_ring, dims.tp)
    names = ("dp_replicate", "dp_shard", "ring", "ulysses", "tp")
    if dims.pp > 1:  # the pipeline axis is outermost; with pp = 1 the mesh is the one it always was
        shape, names = (dims.pp,) + shape, ("pp",) + names
    mesh = init_device_mesh(device_type, shape, mesh_dim_names=names)
    # ``ring`` and ``ulysses`` are real axes (diffusers' ContextParallelConfig indexes mesh["ring"] and
    # mesh["ulysses"] on the mesh it is given); ``cp`` and ``dp_shard_cp`` are flattened views of them.
    mesh["ring", "ulysses"]._flatten("cp")
    mesh["dp_shard", "ring", "ulysses"]._flatten("dp_shard_cp")
    mesh["dp_replicate", "dp_shard"]._flatten("dp")
    # the data-parallel and context-parallel ranks of one stage and TP coordinate (the expert fold). Built only when it
    # is needed: with EP, or with pp / tp > 1 where ``data_cp_group`` is a proper subgroup of the world. With pp = tp = 1
    # and no EP the fold is the world and no extra group is created.
    flat = None
    if dims.ep > 1 or dims.pp > 1 or dims.tp > 1:
        flat = mesh["dp_replicate", "dp_shard", "ring", "ulysses"]._flatten("dp_cp")
    ep_mesh = _expert_mesh(dims, flat, device_type) if dims.ep > 1 else None
    return ParallelMesh(dims, mesh, rank, ep_mesh, flat)


def _expert_mesh(dims: ParallelDims, flat: Any, device_type: str) -> Any:
    """``(ep_shard, ep)`` over the fold of this rank's ``(pp_rank, tp_rank)`` coordinate. ``ep_shard`` and ``ep`` are slices of
    ONE 2-D mesh: FSDP2 concatenates the expert parameters' ``ep`` placement with its own ``ep_shard`` mesh, which needs a
    common root. ``ep`` is the inner axis, so an expert-parallel group is made of consecutive fold indices (node-local up to 8
    when ``tp = 1``)."""
    shape, names = (dims.ep_fold_size // dims.ep, dims.ep), ("ep_shard", "ep")
    if hasattr(flat, "_unflatten"):
        return flat._unflatten(0, shape, names)
    # public API only: a 4-D mesh with the stage and TP dimensions kept apart gives the same groups
    from torch.distributed.device_mesh import init_device_mesh

    full = init_device_mesh(
        device_type, (dims.pp, shape[0], shape[1], dims.tp), mesh_dim_names=("pp_e", "ep_shard", "ep", "tp_e")
    )
    return full["ep_shard", "ep"]
