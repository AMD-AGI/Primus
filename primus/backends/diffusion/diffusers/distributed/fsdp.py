###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FSDP2 / HSDP wrapping and activation checkpointing as model-build hooks.

Order convention (see ``protocols.ExtensionPoints``): attention 100 < quantization 200 < LoRA 250 <
context parallelism 260 < activation checkpointing 300 < FSDP wrapping 400. Checkpointing wraps before FSDP so
FSDP shards the checkpointed block; both come after CP, whose split/gather hooks attach to module instances.

The units come from the model (``fsdp_wrap_units``, ``activation_checkpoint_units``), so a new model needs no
wrapping code. FSDP2 keeps fp32 master shards; with bf16 autocast the all-gathered parameters can be cast to bf16
(``bf16_all_gather``: ``false`` = off, the default; ``blocks`` = the wrap units only, the root keeps an fp32
gather; ``true`` = every unit including the root) and gradients reduce in fp32. The perf policy
(``primus_diffusion_perf``) resolves ``blocks`` and the root / last-unit no-reshard defaults; see ``perf/policy.py``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed import sdma_all_gather
from primus.backends.diffusion.diffusers.distributed.ddp import (
    FSDP_SHARDINGS,
    sharding_from_options,
)
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

_LOG = logging.getLogger(__name__)

AC_HOOK_ORDER = 300
FSDP_HOOK_ORDER = 400

options.declare(
    "primus_diffusion_parallel",
    "activation_checkpointing",
    "reshard_after_forward",
    "bf16_all_gather",  # false (default, off) | "blocks" (wrap units only; root fp32) | true (all units incl. the root)
    "reduce_dtype",  # gradient reduce-scatter dtype: "float32" (default) | "bfloat16"
    "reshard_root_after_forward",  # the root module's reshard_after_forward; unset: same as reshard_after_forward
    "no_reshard_units",  # indices into the model's fsdp_wrap_units() kept unsharded after forward (list; -1 = the last
    # unit); unset: none
    "keep_self_attention_outputs",  # with activation_checkpointing: save each self-attention output (default false)
    "keep_ffn_up_outputs",  # with activation_checkpointing: save each FFN up-projection output (default false)
    "keep_qkv_outputs",  # with activation_checkpointing (Wan): save each self-attention q/k/v output (default false)
    "activation_checkpointing_skip_last_blocks",  # with activation_checkpointing: the last N units run without it (0)
    "param_dtype",  # parameter storage dtype: "float32" (default: fp32 master weights, bf16 autocast) | "bfloat16"
)

SKIP_LAST_KEY = "primus_diffusion_parallel.activation_checkpointing_skip_last_blocks"


def skip_last_blocks_from_options() -> int:
    """``activation_checkpointing_skip_last_blocks`` (default 0): how many trailing units are left unchecked."""
    value = options.integer(SKIP_LAST_KEY, 0)
    if value is None:
        return 0
    if value < 0:
        raise ValueError(f"{SKIP_LAST_KEY} must be >= 0, got {value}")
    return value


#: the options FSDP2 reads; set explicitly where FSDP is not applied, they are ignored (the hook says so), except the
#: ones the layout itself reads (``FSDP_KEYS_READ_BY_LAYOUT``)
_FSDP_ONLY_KEYS = (
    "reduce_dtype",
    "reshard_after_forward",
    "reshard_root_after_forward",
    "no_reshard_units",
    "bf16_all_gather",
    "all_gather_backend",
    "sdma_modules",
)

#: per layout without FSDP, the keys of ``_FSDP_ONLY_KEYS`` that the layout reads all the same: the hook does not call
#: those ignored. A layout that starts to read one of them lists it here; a layout that is not listed reads none.
FSDP_KEYS_READ_BY_LAYOUT: dict[str, tuple[str, ...]] = {
    # the DDP gradient all-reduce in bf16 (``bf16_compress_hook``, distributed/ddp.py)
    "zero1": ("reduce_dtype",),
    "ddp": ("reduce_dtype",),
    # validate_flat: reduce_dtype is bfloat16 or unset (the flat gradient buckets reduce-scatter in bf16); the copy-engine
    # all-gather of the flat buckets (sdma_all_gather.attach_flat) takes the two keys that select it
    "zero1_flat": ("reduce_dtype", "all_gather_backend", "sdma_modules"),
    # (a layout that is not listed reads none of the keys)
}

_REDUCE_DTYPES = ("float32", "bfloat16")


def reduce_dtype_from_options() -> str:
    value = options.string("primus_diffusion_parallel.reduce_dtype", "float32").lower()
    if value not in _REDUCE_DTYPES:
        raise ValueError(
            f"primus_diffusion_parallel.reduce_dtype must be one of {_REDUCE_DTYPES}, got {value!r}"
        )
    return value


_PARAM_DTYPES = ("float32", "bfloat16")


def param_dtype_from_options() -> str:
    """``primus_diffusion_parallel.param_dtype`` (default ``float32``). ``bfloat16`` stores the parameters, the gradients and
    the AdamW state in bf16 and runs without autocast (the NeMo AutoModel recipes' ``torch_dtype == compute_dtype`` setup);
    ``float32`` keeps fp32 master weights under bf16 autocast, bit for bit as before the key existed."""
    value = options.string("primus_diffusion_parallel.param_dtype", "float32").lower()
    if value not in _PARAM_DTYPES:
        raise ValueError(
            f"primus_diffusion_parallel.param_dtype must be one of {_PARAM_DTYPES}, got {value!r}"
        )
    return value


def check_uniform_param_dtype(model: Any) -> None:
    """``param_dtype: bfloat16`` under FSDP2 needs every trainable parameter in one dtype: FSDP2 raises ``FSDP expects
    uniform original parameter dtype`` at the first forward when a wrap unit mixes them. A model that keeps some modules
    in fp32 inside a bf16 load (the Wan classes: ``scale_shift_table``, the time embedder, ``norm2``) does, so it is
    refused here, naming the key and the fp32 parameters. Frozen parameters (the base weights under LoRA) do not count.
    """
    import torch

    param_dtype = param_dtype_from_options()
    if param_dtype == "float32":
        return
    by_dtype: dict = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            by_dtype.setdefault(p.dtype, []).append(name)
    if len(by_dtype) < 2:
        return
    wanted = getattr(torch, param_dtype)
    odd = sorted(name for dtype, names in by_dtype.items() if dtype != wanted for name in names)
    modules = sorted({name.rpartition(".")[0] or name for name in odd})
    shown = ", ".join(modules[:4]) + (f", ... ({len(modules)} modules)" if len(modules) > 4 else "")
    raise ValueError(
        f"primus_diffusion_parallel.param_dtype: {param_dtype} cannot be used with FSDP for {type(model).__name__}: it keeps "
        f"{len(odd)} trainable parameters in another dtype than {param_dtype} ({shown}), and FSDP2 needs one dtype per "
        f"wrap unit. Use param_dtype: float32, or a model whose parameters all load in {param_dtype} (Flux does)"
    )


BF16_GATHER_MODES = ("off", "blocks", "all")


def bf16_gather_mode(value: Any) -> str:
    """Normalise ``bf16_all_gather`` (unset / bool / ``"blocks"``) to ``off`` | ``blocks`` | ``all``."""
    if value is None:
        return "off"
    if isinstance(value, bool):
        return "all" if value else "off"
    text = str(value).strip().lower()
    if text in ("blocks", "block"):
        return "blocks"
    if text in ("1", "true", "yes", "on", "all"):
        return "all"
    if text in ("", "0", "false", "no", "off"):
        return "off"
    raise ValueError(
        f"primus_diffusion_parallel.bf16_all_gather must be true, false or 'blocks' (wrap units only, the root "
        f"keeps an fp32 gather), got {value!r}"
    )


def bf16_gather_mode_from_options() -> str:
    return bf16_gather_mode(options.get("primus_diffusion_parallel.bf16_all_gather"))


def no_reshard_units_from_options() -> frozenset:
    value = options.get("primus_diffusion_parallel.no_reshard_units")
    if value is None:
        return frozenset()
    items = value.split(",") if isinstance(value, str) else list(value)
    try:
        return frozenset(int(str(i).strip()) for i in items if str(i).strip() != "")
    except ValueError as exc:
        raise ValueError(
            f"primus_diffusion_parallel.no_reshard_units must be a list of integers, got {value!r}"
        ) from exc


def _units(model: Any, name: str):
    import torch.nn as nn

    units = list(getattr(model, name)())
    bad = [type(u).__name__ for u in units if not isinstance(u, nn.Module)]
    if bad:
        # units are matched by identity among model.modules(): a non-module entry would silently wrap nothing
        raise TypeError(f"{type(model).__name__}.{name}() must return nn.Module objects, got {bad}")
    return units


def _refuse_unkept_attention(model: Any) -> None:
    """``keep_self_attention_outputs`` on a model that says the policy cannot keep its attention is refused at setup.

    The policy keeps an attention forward whose query and key have the same shape (``selective_ac.is_self_attention``). A model
    whose attention never meets that declares it with ``ac_keep_self_attention_refusal()``, which returns the reason (a string) or
    ``None``. With the key on, the checkpoint would recompute every attention forward as plain activation checkpointing does,
    and only the first forward would say so (the report warns when fewer outputs than blocks were kept), so the key is refused
    instead. A model without the method, or one that returns ``None``, is not asked anything: the warning stays its check.
    """
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    hook = getattr(model, "ac_keep_self_attention_refusal", None)
    why = hook() if options.flag(selective_ac.KEEP_ATTENTION_KEY, False) and callable(hook) else None
    if why:
        raise ValueError(
            f"{selective_ac.KEEP_ATTENTION_KEY} is refused for {type(model).__name__}: the policy would keep none of its "
            f"attention outputs ({why}), so every attention forward would be recomputed as under plain activation "
            "checkpointing. Leave the key off"
        )


def apply_activation_checkpointing(model: Any) -> Any:
    """Wrap each ``activation_checkpoint_units()`` module in place (non-reentrant checkpointing). With
    ``keep_self_attention_outputs`` / ``keep_ffn_up_outputs`` the checkpoint is selective: see ``selective_ac``.
    """
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    from primus.backends.diffusion.diffusers.distributed import selective_ac

    _refuse_unkept_attention(model)
    keep_attention, keep_ffn_up = selective_ac.keep_options()
    # The Wan option primus_diffusion_wan.ffn_down_fused (declared in models/wan/ffn_down_fused.py) is applied here
    # with the AC wrap, because it needs the selective-AC context.
    keep_ffn_down = selective_ac.ffn_down_fused_option()
    keep_qkv = selective_ac.keep_qkv_option()
    all_units = _units(model, "activation_checkpoint_units")
    skip = skip_last_blocks_from_options()
    if skip > len(all_units):
        raise ValueError(f"{SKIP_LAST_KEY}={skip} exceeds the {len(all_units)} checkpoint units of the model")
    units = all_units[
        : len(all_units) - skip
    ]  # the last ``skip`` units stay unwrapped (no recompute, more memory)
    extra = {}
    if keep_attention or keep_ffn_up or keep_ffn_down or keep_qkv:
        # route / fuse only the checkpointed units: a skipped block has nothing to keep and keeps the stock forward
        extra["context_fn"] = selective_ac.prepare(
            model,
            keep_attention,
            keep_ffn_up,
            keep_ffn_down,
            checkpointed=len(units),
            units=units,
            keep_qkv=keep_qkv,
        )
    unit_ids = {id(u) for u in units}
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        has_token_choice_gate,
        require_backward_detection,
        routed_checkpoint,
    )

    routed = {
        id(u) for u in units if has_token_choice_gate(u)
    }  # a token-choice router saves its top-k in its checkpoint frame
    if routed:
        require_backward_detection()  # the recompute test must exist in this torch: an error here, not a silent fallback
    if routed and extra:
        raise ValueError(
            "a token-choice MoE under activation checkpointing is refused with keep_self_attention_outputs / "
            "keep_ffn_up_outputs: the router's saved top-k and the selective-AC policy are not combined"
        )
    parents = [m for m in model.modules() if any(id(c) in unit_ids for c in m.children())]
    for parent in parents:
        for name, child in list(parent.named_children()):
            if id(child) in unit_ids:
                kwargs = {"checkpoint_fn": routed_checkpoint} if id(child) in routed else extra
                parent.register_module(
                    name, checkpoint_wrapper(child, checkpoint_impl=CheckpointImpl.NO_REENTRANT, **kwargs)
                )
    if extra:
        extra["context_fn"].blocks = len(units)
        selective_ac.log_options(len(units), keep_attention, keep_ffn_up, keep_ffn_down, keep_qkv)
    if skip:
        selective_ac._log(f"AC: {skip} of {len(all_units)} blocks run without checkpointing")
    return model


def apply_fsdp(
    model: Any,
    pmesh: Any,
    autocast_dtype: Optional[Any] = None,
    reshard_after_forward: bool = True,
    bf16_all_gather: Any = False,
    reduce_dtype: str = "float32",
    reshard_root_after_forward: Optional[bool] = None,
    no_reshard_units: frozenset = frozenset(),
    all_gather_backend: str = "nccl",
    sdma_modules: Sequence[str] = (),
) -> Any:
    """``fully_shard`` each wrap unit, then the root, over ``pmesh.fsdp_mesh`` (HSDP when dp_replicate > 1).

    ``all_gather_backend="rccl_sdma"`` gives the wrap units named by ``sdma_modules`` (module-path prefixes under the
    model) the copy-engine all-gather (``distributed/sdma_all_gather.py``); the root and the other units keep the kernel
    gather. The default ``nccl`` leaves the FSDP calls unchanged."""
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

    mode = bf16_gather_mode(bf16_all_gather)
    sdma_all_gather.validate_options(all_gather_backend, tuple(sdma_modules))

    def make_policy(bf16: bool):
        return MixedPrecisionPolicy(
            # None (default): parameters are gathered in their own dtype and autocast casts per op, exactly as on one
            # device. A bf16 gather halves the traffic but also rounds the modules diffusers keeps in fp32 (norms,
            # scale_shift_table, time embedder) to bf16, so ``blocks`` keeps the root (embedders, final norm and
            # projection) in fp32 and only the wrap units gather in bf16.
            param_dtype=autocast_dtype if bf16 else None,
            reduce_dtype=getattr(torch, reduce_dtype),
            cast_forward_inputs=False,  # the timestep and conditioning keep the dtype the objective chose
        )

    block_policy, root_policy = make_policy(mode in ("blocks", "all")), make_policy(mode == "all")
    mesh = pmesh.fsdp_mesh
    if mesh is None and dist.is_initialized() and dist.get_backend() == "gloo":
        # one rank has no mesh and FSDP2 then builds its default one on the accelerator torch reports: a gloo group is the CPU
        mesh = init_device_mesh("cpu", (1,))
    # activation-checkpoint wrappers hide the unit; shard whatever module the block is now
    unit_list = _units(model, "fsdp_wrap_units")
    bad = sorted(i for i in no_reshard_units if not -len(unit_list) <= i < len(unit_list))
    if bad:
        raise ValueError(f"no_reshard_units {bad} out of range for {len(unit_list)} wrap units")
    wrapped = {id(u) for u in unit_list}
    kept = {
        id(unit_list[i]) for i in no_reshard_units
    }  # a negative index counts from the end (-1: the last unit)
    for module in list(model.modules()):
        inner = getattr(module, "_checkpoint_wrapped_module", None)
        if inner is not None and id(inner) in wrapped:
            wrapped.discard(id(inner))
            wrapped.add(id(module))
            if id(inner) in kept:
                kept.discard(id(inner))
                kept.add(id(module))
    sharded_units = []
    for module in reversed(list(model.modules())):  # children first, so a nested unit keeps its own params
        if id(module) in wrapped:
            fully_shard(
                module,
                mesh=mesh,
                mp_policy=block_policy,
                reshard_after_forward=False if id(module) in kept else reshard_after_forward,
            )
            sharded_units.append(module)
    # the root is the base model: a PEFT wrapper forwards ``predict`` to it, bypassing the wrapper's own hooks
    root = model.get_base_model() if hasattr(model, "get_base_model") else model
    fully_shard(
        root,
        mesh=mesh,
        mp_policy=root_policy,
        reshard_after_forward=(
            reshard_after_forward if reshard_root_after_forward is None else reshard_root_after_forward
        ),
    )
    if all_gather_backend == "rccl_sdma":
        # after every fully_shard (a unit's parameter groups exist), before the first forward; the names are the
        # units' dotted names under the root, in model order (the same on every rank: the twin groups are collective)
        ids = {id(m) for m in sharded_units}
        named_units = [(n, m) for n, m in root.named_modules() if id(m) in ids]
        sdma_all_gather.attach(sdma_all_gather.select_units(named_units, tuple(sdma_modules)))
    if pmesh.dims.cp > 1:
        # the reduce group includes the CP ranks, whose gradients are partial sums over sequence shards:
        # sum over them, mean over data-parallel ranks, i.e. divide by the data-parallel size only. Without
        # CP the default (divide by the reduce group's size) already is the data-parallel size.
        # Each FSDP unit has its own reduce, so the factor is set on every one, not just the root.
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_gradient_divide_factor(float(pmesh.dp_size))
    return model


class ActivationCheckpointBuildHook:
    name = "activation_checkpointing"
    order = AC_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return options.flag("primus_diffusion_parallel.activation_checkpointing", False)

    def apply(self, model: Any, config: Any) -> Any:
        return apply_activation_checkpointing(model)


class FsdpBuildHook:
    name = "fsdp"
    order = FSDP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        sharding = sharding_from_options()
        if is_slice_stage(model):  # the chunks are the FSDP2 roots, not the model (slice_engine's shard hook)
            return False
        pmesh = get_parallel_mesh()
        if sharding not in FSDP_SHARDINGS:  # ddp / zero1: the DDP hook (distributed/ddp.py)
            why = f"sharding: {sharding} does not use FSDP"
        elif pmesh is None or pmesh.mesh is None:
            why = "FSDP is not applied (no device mesh, single process)"
        else:
            return True
        read = FSDP_KEYS_READ_BY_LAYOUT.get(sharding, ())
        ignored = [
            k for k in _FSDP_ONLY_KEYS if k not in read and options.explicit(f"primus_diffusion_parallel.{k}")
        ]
        if ignored:
            _LOG.warning("primus_diffusion_parallel.%s ignored: %s", ", ".join(ignored), why)
        return False

    def apply(self, model: Any, config: Any) -> Any:
        check_uniform_param_dtype(model)
        return apply_fsdp(model, get_parallel_mesh(), **fsdp_kwargs(model, config))


def is_slice_stage(model: Any) -> bool:
    """The model keeps the chunks of a virtual rank (``pp.build_virtual_stage``: ``pp_stages``; a slice runner's, or one of a pipeline with
    two chunks per rank): its chunks, not the model, are the FSDP2 roots, and ``slice_engine.SliceShardBuildHook`` shards them.
    """
    return getattr(model, "pp_stages", None) is not None


def fsdp_kwargs(model: Any, config: Any) -> Dict[str, Any]:
    """The policy arguments of :func:`apply_fsdp` for ``model`` (anything with ``fsdp_wrap_units()``: the stage model, or a slice
    runner's chunk), resolved from the options and the engine config. One function for the engine's FSDP hook and the slice's, so
    a stage is sharded with the same policy on both."""
    no_reshard = no_reshard_units_from_options()
    if no_reshard and not options.explicit("primus_diffusion_parallel.no_reshard_units"):
        if not _units(model, "fsdp_wrap_units"):  # a policy default (the last unit) of a model without units
            _LOG.warning(
                "perf policy: no_reshard_units (last unit) dropped: the model has no fsdp_wrap_units()"
            )
            no_reshard = frozenset()
    zero2 = (
        sharding_from_options() == "zero2"
    )  # no reshard after forward: the unit and the root stay gathered
    return dict(
        autocast_dtype=getattr(config, "autocast_dtype", None),
        reshard_after_forward=(
            False if zero2 else options.flag("primus_diffusion_parallel.reshard_after_forward", True)
        ),
        bf16_all_gather=bf16_gather_mode_from_options(),
        reduce_dtype=reduce_dtype_from_options(),
        # a blank value is unset (same as reshard_after_forward), not an explicit False
        reshard_root_after_forward=(
            False if zero2 else options.flag("primus_diffusion_parallel.reshard_root_after_forward", None)
        ),
        no_reshard_units=no_reshard,
        all_gather_backend=sdma_all_gather.all_gather_backend_from_options(),
        sdma_modules=sdma_all_gather.sdma_modules_from_options(),
    )
