###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Context parallelism for diffusers models (Ulysses, optionally with a ring).

diffusers' ``enable_parallelism`` splits the sequence with a ``_cp_plan`` (which modules' inputs and
outputs to split and gather) and routes attention through the backend's CP path. This module wraps it:

* models with a stock ``_cp_plan`` (Wan, Qwen-Image, Flux, FLUX.2) use it through ``cp_plan()``;
* models without one provide ``cp_plan()`` themselves (Nucleus-Image), the same dict format, which is the
  "forward pre/post hooks" route: diffusers installs the split/gather hooks from that plan. Mochi-1 has no stock plan
  and no plan of its own, and does not declare ``cp``.

Attention must run on a CP-capable backend (the Primus-Turbo override of ``diffusers_backend`` serves
``flash_attn_usp_func``, including keys of another length than the queries when the installed Primus-Turbo takes them, see
``diffusers_backend.usp_accepts_kv_length``); the native SDPA backend also supports Ulysses. Ring backward is broken in older
diffusers; it is used only when ``parallelism.ring_degree`` > 1 is set. The trainer's ``setup()`` rejects ring_degree > 1 with
FP8 attention (no FP8 ring kernel) and with the native sdpa backend (diffusers' ring needs ``return_lse``, which that backend
does not serve), and ring_degree < 1.

Mesh: the CP groups are the ``ring`` and ``ulysses`` axes of the trainer's main device mesh
(``distributed/mesh.py``: ``(dp_replicate, dp_shard, ring, ulysses, tp)``), which is passed to diffusers' ``ContextParallelConfig``;
there is no private CP mesh, so CP composes with TP (CP ranks strided by ``tp``).

Loss scaling: the plans of Wan, Qwen-Image, Flux, FLUX.2 (stock) and Nucleus-Image (its own) gather the output before
the loss, so every CP rank computes the full-sequence loss and no ``cp_mean`` is needed; parameter gradients are
partial sums over the sequence shards (summed over CP, averaged over data-parallel ranks by the FSDP divide factor). A
plan that leaves the loss on a sequence shard would have to average it over the CP group (``cp_mean``).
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


_ULYSSES_BACKWARD_FIXED = "_primus_unequal_kv_backward"

#: The diffusers series whose ``TemplatedUlyssesAttention.backward`` the replacement below was written against (it has 12 forward inputs).
ULYSSES_BACKWARD_TESTED_SERIES = "0.43"


def diffusers_version() -> str:
    import diffusers

    return diffusers.__version__


def ulysses_backward_patch_applies() -> bool:
    """True on the tested diffusers series (0.43.x), the only one the Ulysses backward replacement is applied to."""
    v = diffusers_version().split("+")[0].split(".")
    return ".".join(v[:2]) == ULYSSES_BACKWARD_TESTED_SERIES


def fix_ulysses_backward_for_unequal_kv() -> bool:
    """Applied on diffusers 0.43.x only (``ULYSSES_BACKWARD_TESTED_SERIES``): returns False on any other version and leaves diffusers' own
    backward alone, because the replacement overwrites a diffusers internal wholesale (its ``None`` count is the 0.43 forward signature) and
    would silently replace a fixed or changed upstream backward. ``enable_context_parallel`` calls it only for a model that sets
    ``cp_unequal_kv`` (Nucleus-Image), and then refuses such a model on any other version. Remove this when the diffusers pin moves past
    an upstream fix of the backward.

    diffusers 0.43's ``TemplatedUlyssesAttention.forward`` takes queries and keys of different local lengths (Nucleus-Image: the
    image queries meet the image + text keys), but its ``backward`` reshapes the key and value gradients with the **query's** local
    length and fails (``shape '[B, world, S_q, H, D]' is invalid for input of size ...``). This replaces the backward by one that takes
    each gradient's own length from its shape (the gathered axis is ``world x local``): identical when the lengths are equal, right
    when they differ. Idempotent; returns True when it patched. Primus-Turbo's Ulysses attention does not go
    through this class. When the installed Primus-Turbo takes keys of another length than the queries
    (``diffusers_backend.usp_accepts_kv_length()``), Nucleus-Image under ``backend: flash`` is served by Turbo and never reaches this backward
    (``fp8`` too when both global lengths are multiples of 64, else it falls back); with a Primus-Turbo that takes equal lengths only, or with
    ``sdpa``, it runs through diffusers' kernel and this backward (the Turbo override then warns once per rank).
    """
    if not ulysses_backward_patch_applies():
        return False
    from diffusers.models import attention_dispatch as ad

    cls = ad.TemplatedUlyssesAttention
    if getattr(cls.backward, _ULYSSES_BACKWARD_FIXED, False):
        return False

    def backward(ctx, grad_out, *args):
        ulysses_mesh = ctx._parallel_config.context_parallel_config._ulysses_mesh
        world_size = ctx._parallel_config.context_parallel_config.ulysses_degree
        group = ulysses_mesh.get_group()

        B, S_LOCAL, H, D = grad_out.shape
        H_LOCAL = H // world_size

        grad_out = grad_out.reshape(B, S_LOCAL, world_size, H_LOCAL, D).permute(2, 1, 0, 3, 4).contiguous()
        grad_out = ad._all_to_all_single(grad_out, group)
        grad_out = grad_out.flatten(0, 1).permute(1, 0, 2, 3).contiguous()

        grad_query_op, grad_key_op, grad_value_op, *_ = ctx.backward_op(ctx, grad_out)

        # each gradient is [B, world x local length, H_LOCAL, D]: the key / value length is not the query's
        grads = tuple(
            x.reshape(B, world_size, x.shape[1] // world_size, H_LOCAL, D).permute(1, 3, 0, 2, 4).contiguous()
            for x in (grad_query_op, grad_key_op, grad_value_op)
        )
        grads = tuple(ad._all_to_all_single(x, group) for x in grads)
        grad_query, grad_key, grad_value = (x.flatten(0, 1).permute(1, 2, 0, 3).contiguous() for x in grads)
        return grad_query, grad_key, grad_value, None, None, None, None, None, None, None, None, None

    setattr(backward, _ULYSSES_BACKWARD_FIXED, True)
    cls.backward = staticmethod(backward)
    return True


def resolve_plan(model: Any) -> Any:
    plan = model.cp_plan() if isinstance(model, PrimusDiffusionModel) else getattr(model, "_cp_plan", None)
    if not plan:
        raise ContextParallelUnsupported(
            f"{type(model).__name__} has no context-parallel plan. Define cp_plan() on the Primus model "
            "(diffusers ContextParallelInput/Output format) to enable context parallelism."
        )
    return plan


def _stage_names(module: Any, name: str) -> "list[str]":
    """The dotted names, resolvable on the pipeline stage ``module``, that the plan key ``name`` stands for: a name whose module the stage
    dropped gives none, and a ``*`` over the stage's ``nn.ModuleDict`` of blocks (keyed by their full-model index) gives one name per block
    it kept. ``""`` is the module itself."""
    import torch

    if name == "":
        return [""]
    first, _, rest = name.partition(".")
    if first == "*":
        if isinstance(module, torch.nn.ModuleDict):
            keys = list(module.keys())
        elif isinstance(module, torch.nn.ModuleList):
            keys = [str(i) for i in range(len(module))]
        else:
            raise ContextParallelUnsupported(
                f"the wildcard '*' of a context-parallel plan needs a list of modules, got {type(module).__name__}"
            )
        children = [
            (k, module[k] if isinstance(module, torch.nn.ModuleDict) else module[int(k)]) for k in keys
        ]
    else:
        child = getattr(
            module, first, None
        )  # ``nn.Module.__getattr__`` finds submodules (a ModuleDict's keys too)
        children = [] if child is None else [(first, child)]
    names = []
    for key, child in children:
        names += [f"{key}.{tail}" if tail else key for tail in _stage_names(child, rest)]
    return names


def stage_plan(model: Any, plan: Any) -> Any:
    """``plan`` (a ``cp_plan()`` dict, diffusers' format) restricted to the modules a **pipeline stage** kept, for a model trimmed by
    ``distributed.pp`` (``pp_stage`` / ``pp_stages``; any other model gets its plan back unchanged).

    The trim keeps a stage's blocks in an ``nn.ModuleDict`` under their full-model index and drops the prologue and epilogue modules of the
    other stages, so a plan written for the full model (``transformer_blocks.0``: split the image where the first block is called;
    ``transformer_blocks.*``; ``proj_out``: gather the prediction) names modules a stage does not have, and diffusers resolves a name by
    attribute and a ``*`` over an ``nn.ModuleList`` only. The key of a dropped module is left out (a stage that does not own block 0 gets no
    image split: its carry is split already), and a ``*`` over the blocks becomes one key per block the stage kept. The build hooks enable
    context parallelism before the trim, so the hooks sit on the module instances the stage keeps and this is not needed there; it is for
    a stage that is trimmed first.
    """
    if getattr(model, "pp_stage", None) is None and getattr(model, "pp_stages", None) is None:
        return plan
    resolved = {}
    for name, entry in plan.items():
        for concrete in _stage_names(model, name):
            if concrete not in resolved:
                resolved[concrete] = entry
            elif (
                isinstance(entry, dict)
                and isinstance(resolved[concrete], dict)
                and not (entry.keys() & resolved[concrete].keys())
            ):
                # block 0 is named by ``transformer_blocks.0`` and by the ``*``: one hook that splits both inputs is what the two
                # hooks of the full model do together (different inputs, so the order does not matter)
                resolved[concrete] = {**resolved[concrete], **entry}
            else:
                raise ContextParallelUnsupported(
                    f"the context-parallel plan names '{concrete}' twice with entries that cannot be combined on a pipeline stage"
                )
    return resolved


def active_cp_degree(model: Any) -> int:
    """The context-parallel degree ``enable_context_parallel`` applied to ``model`` (1 when none)."""
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = getattr(getattr(target, "_parallel_config", None), "context_parallel_config", None)
    if cfg is None:
        return 1
    return (getattr(cfg, "ulysses_degree", 1) or 1) * (getattr(cfg, "ring_degree", 1) or 1)


def active_ring_degree(model: Any) -> int:
    """The ring part of the context-parallel degree ``enable_context_parallel`` applied to ``model`` (1 when none)."""
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = getattr(getattr(target, "_parallel_config", None), "context_parallel_config", None)
    return (getattr(cfg, "ring_degree", 1) or 1) if cfg is not None else 1


def require_even_split(
    model: Any, *, hint: str = "choose a resolution / text length that divides", **lengths: int
) -> None:
    """Under context parallelism, fail with a readable message when a sequence axis does not split evenly.

    diffusers' split hook asserts divisibility (an unlabelled ``AssertionError`` deep in a hook); the Primus models
    call this first with the axes their ``_cp_plan`` splits (for example ``image_tokens=..., text_tokens=...``).
    ``hint`` is the remedy named in the error (a model whose text is not split says so). This function only checks; it never pads. A model that can pad to an even split without changing the attention
    result (Qwen-Image text under Ulysses, with a mask) does so before calling it.
    """
    degree = active_cp_degree(model)
    if degree == 1:
        return
    bad = {name: n for name, n in lengths.items() if n % degree}
    if bad:
        detail = ", ".join(f"{name}={n}" for name, n in bad.items())
        raise ContextParallelUnsupported(
            f"context parallelism splits these sequence axes evenly over {degree} ranks, but {detail} "
            f"is not divisible by {degree}; {hint} by {degree}"
        )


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
    plan = stage_plan(target, resolve_plan(target))
    heads = getattr(getattr(target, "config", None), "num_attention_heads", None)
    if ulysses_degree > 1 and isinstance(heads, int) and heads % ulysses_degree:
        raise ContextParallelUnsupported(
            f"the Ulysses degree ({ulysses_degree}) must divide the number of attention heads ({heads}); "
            f"choose parallelism.sp_size / ring_degree accordingly"
        )
    if hasattr(
        target, "check_cp_degrees"
    ):  # a model that supports only some degree mixes refuses the others here
        target.check_cp_degrees(ulysses_degree, ring_degree)
    from diffusers import ContextParallelConfig, ParallelConfig

    if ulysses_degree > 1 and getattr(target, "cp_unequal_kv", False):
        # only a model whose queries and keys differ in length needs the replacement; the others keep diffusers' own backward
        if not ulysses_backward_patch_applies():
            raise ContextParallelUnsupported(
                f"{type(target).__name__} has attention keys of a different length from its queries, and diffusers "
                f"{diffusers_version()} Ulysses backward only handles equal lengths (the Primus fix is written for diffusers "
                f"{ULYSSES_BACKWARD_TESTED_SERIES}.x); use diffusers {ULYSSES_BACKWARD_TESTED_SERIES}.x or train without context parallelism"
            )
        fix_ulysses_backward_for_unequal_kv()
    if mesh is None:
        mesh = _parallel_root_mesh(ulysses_degree, ring_degree)
    cfg = ContextParallelConfig(ulysses_degree=ulysses_degree, ring_degree=ring_degree, mesh=mesh)
    target.enable_parallelism(config=ParallelConfig(context_parallel_config=cfg), cp_plan=plan)
    return model


def _parallel_root_mesh(ulysses_degree: int, ring_degree: int) -> Optional[Any]:
    """The trainer's main device mesh, whose ``ring`` and ``ulysses`` axes diffusers' ``ContextParallelConfig`` indexes
    by name. CP ranks are then whatever the main mesh says (strided by ``tp``, inside the data-parallel axes): there is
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
    averages data-parallel ranks). For logging: the result is detached. Needed only for a plan that computes
    the loss on a sequence shard; the Wan/Qwen/Flux plans gather the output before the loss, so every rank
    already holds the full-sequence loss and nothing in the trainer calls this."""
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
        target = model.get_base_model() if hasattr(model, "get_base_model") else model
        if isinstance(target, PrimusDiffusionModel):  # the model refuses what it cannot do, before the plan
            target.check_context_parallel(ulysses, ring, getattr(config, "autocast_dtype", None))
        return enable_context_parallel(model, ulysses, ring)
