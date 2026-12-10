###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Context parallelism for diffusers models (Ulysses, optionally with a ring).

diffusers' ``enable_parallelism`` splits the sequence with a ``_cp_plan`` (which modules' inputs and
outputs to split and gather) and routes attention through the backend's CP path. This module wraps it:

* models with a stock ``_cp_plan`` (Wan, Qwen-Image, Flux) use it through ``cp_plan()``;
* models without one (Mochi) provide ``cp_plan()`` themselves, the same dict format, which is the
  "forward pre/post hooks" route: diffusers installs the split/gather hooks from that plan.

Attention must run on a CP-capable backend (the Primus-Turbo override of ``diffusers_backend`` serves
``flash_attn_usp_func``); the native SDPA backend also supports Ulysses. Ring backward is broken in older
diffusers; it is used only when ``parallelism.ring_degree`` > 1 is set. The trainer's ``setup()`` rejects ring_degree > 1 with
FP8 attention (no FP8 ring kernel) and ring_degree < 1.

Mesh: the CP groups are the ``ring`` and ``ulysses`` axes of the trainer's main device mesh
(``distributed/mesh.py``: ``(dp_replicate, dp_shard, ring, ulysses)``), which is passed to diffusers' ``ContextParallelConfig``;
there is no private CP mesh, so a further mesh axis (for example tensor parallelism) can compose with CP.

Loss scaling: with the sequence split, each CP rank sees ``1/cp`` of the tokens, so a mean loss over
local tokens must be averaged over the CP group (``cp_mean``) to equal the 1-GPU loss.
"""

from __future__ import annotations

from typing import Any, Optional

from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel

#: After attention (100), quantization swaps (200) and LoRA (250): diffusers attaches the split/gather hooks to
#: the module *instances* named in the plan, so modules that later get replaced or wrapped would lose them.
#: Before activation checkpointing (300) and FSDP wrapping (400).
CP_HOOK_ORDER = 260


class ContextParallelUnsupported(ValueError):
    pass


def resolve_plan(model: Any) -> Any:
    plan = model.cp_plan() if isinstance(model, PrimusDiffusionModel) else getattr(model, "_cp_plan", None)
    if not plan:
        raise ContextParallelUnsupported(
            f"{type(model).__name__} has no context-parallel plan. Define cp_plan() on the Primus model "
            "(diffusers ContextParallelInput/Output format) to enable context parallelism."
        )
    return plan


def enable_context_parallel(
    model: Any, ulysses_degree: int, ring_degree: int = 1, mesh: Optional[Any] = None
) -> Any:
    """Shard the sequence of ``model`` over ``ulysses_degree * ring_degree`` ranks."""
    if ulysses_degree < 1 or ring_degree < 1:
        raise ValueError("degrees must be >= 1")
    if ulysses_degree * ring_degree == 1:
        return model
    caps = getattr(type(model), "capabilities", None)
    if caps is not None and not caps.cp:
        raise ContextParallelUnsupported(f"{type(model).__name__} does not declare context-parallel support")
    # A PEFT wrapper has no enable_parallelism; the plan's module names are those of the base model, whose
    # (LoRA-wrapped) submodules the hooks attach to.
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    plan = resolve_plan(target)
    from diffusers import ContextParallelConfig, ParallelConfig

    if mesh is None:
        mesh = _parallel_root_mesh(ulysses_degree, ring_degree)
    cfg = ContextParallelConfig(ulysses_degree=ulysses_degree, ring_degree=ring_degree, mesh=mesh)
    target.enable_parallelism(config=ParallelConfig(context_parallel_config=cfg), cp_plan=plan)
    return model


def _parallel_root_mesh(ulysses_degree: int, ring_degree: int) -> Optional[Any]:
    """The trainer's main device mesh, whose ``ring`` and ``ulysses`` axes diffusers' ``ContextParallelConfig`` indexes
    by name. CP ranks are then whatever the main mesh says (inside the data-parallel axes): there is
    no second, consecutive-rank CP mesh. ``None`` (diffusers builds its own ``(ring, ulysses)`` mesh) only when the
    world *is* the CP group; a larger world without the main mesh is an error, because a private mesh would put the
    wrong ranks in a CP group."""
    import torch.distributed as dist

    from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

    pmesh = get_parallel_mesh()
    if pmesh is not None and pmesh.mesh is not None:
        dims = pmesh.dims
        if (dims.cp // dims.cp_ring, dims.cp_ring) != (ulysses_degree, ring_degree):
            raise ValueError(
                f"context-parallel degrees (ulysses {ulysses_degree}, ring {ring_degree}) differ from the parallel "
                f"layout (ulysses {dims.cp // dims.cp_ring}, ring {dims.cp_ring})"
            )
        return pmesh.mesh
    if (
        dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() != ulysses_degree * ring_degree
    ):
        raise ValueError(
            f"world size {dist.get_world_size()} differs from the context-parallel size "
            f"{ulysses_degree * ring_degree}: build the parallel mesh (distributed.mesh.build_mesh + set_parallel_mesh) "
            "first so the CP groups come from the main mesh"
        )
    return None


def cp_mean(value: Any, group: Any = None) -> Any:
    """Average a per-rank mean over ``group`` (pass the CP group; the default is the whole world, which also
    averages data-parallel ranks). For logging: the result is detached. Needed only when the loss is computed
    on a sequence shard; the Wan/Qwen/Flux plans gather the output before the loss, so every rank already
    holds the full-sequence loss."""
    import torch
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size(group) == 1:
        return value
    v = value.detach().clone() if torch.is_tensor(value) else torch.tensor(float(value))
    dist.all_reduce(v, group=group)
    return v / dist.get_world_size(group)


def cp_degrees() -> "tuple[int, int]":
    """``(ulysses, ring)`` from the parallel layout: ``parallelism.sp_size`` is the total context-parallel degree
    and ``parallelism.ring_degree`` the ring part of it (default 1: all Ulysses). The one place CP is configured.
    """
    from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

    pmesh = get_parallel_mesh()
    if pmesh is None:
        return 1, 1
    return pmesh.dims.cp // pmesh.dims.cp_ring, pmesh.dims.cp_ring


class ContextParallelBuildHook:
    name = "context_parallel"
    order = CP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        ulysses, ring = cp_degrees()
        return ulysses * ring > 1

    def apply(self, model: Any, config: Any) -> Any:
        ulysses, ring = cp_degrees()
        return enable_context_parallel(model, ulysses, ring)
