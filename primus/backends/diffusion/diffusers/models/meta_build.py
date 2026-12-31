###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Meta-device model build: build the structure on ``meta``, trim to the stage, then allocate and initialise only what the
rank owns.

Under ``parallelism.pp_size > 1`` the trainer asks the model class for a meta build (``load(..., meta=True)``): the model is
constructed under ``torch.device("meta")`` (no weights are allocated or drawn, experts are built as the rank's local slice
when expert parallelism is on) and carries a :class:`MetaBuild` record. The build hooks then run on the meta model (attention
swaps, router and expert-parallel placement, activation checkpointing, the pipeline trim, FSDP2 ``fully_shard``) and the last
hook, :class:`MetaMaterializeBuildHook` (order 450, after FSDP), allocates the stage's parameters and buffers on the device
(``to_empty``) and fills them:

* **random init** (``MetaBuild.seed``): every module draws from a generator seeded by ``(seed, module name)``, so a weight
  depends on the seed and its name only, never on the pipeline layout, the virtual-stage count, the split, the expert-parallel
  degree or the FSDP shard: bitwise identical for any layout. The draw is made on the CPU for one module at a time (the
  largest temporary is one module's full tensors) and the rank copies its own shard of it (``DTensor`` parameters: the local
  slice from the placements, no collective). Expert weights draw one global expert at a time, seeded by
  ``(seed, global MoE layer, weight, global expert)``, and keep the rows and columns the rank holds.
* **pretrained** (``MetaBuild.files``, a safetensors checkpoint): only the tensors of the owned blocks are read, and of a
  sharded parameter only the slice the rank holds (``safe_open(...).get_slice``).
* **buffers**: ``to_empty`` leaves buffers uninitialised, and plain tensor attributes of a meta module stay on ``meta``. Modules
  without parameters that hold such tensors (rotary tables) are re-instantiated from their own attributes on the device and
  the tensors taken over; a module can instead define ``reset_buffers()``. The router's ``e_score_correction_bias`` is zeros.

A model joins the scheme by building through :func:`build_on_meta` / :func:`build_seeded` and may define

* ``meta_init_module(name, module, generator) -> bool``: fill the (full-size, CPU) parameters of ``module`` in place and
  return True for the parameters ``reset_parameters`` does not cover (Wan's ``scale_shift_table``);
* ``expert_init_std`` / ``expert_weight_names``: the expert draw (``N(0, std)``).

This module owns no kernel; it is host-side construction only.
"""

from __future__ import annotations

import glob
import hashlib
import inspect
import json
import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

_LOG = logging.getLogger(__name__)

META_ATTR = "_primus_meta_build"
META_HOOK_ORDER = 450  #: after FSDP / DDP (400): the sharded meta parameters are allocated last
EXPERT_WEIGHTS = ("gate_up_proj", "down_proj")
EXPERT_INIT_STD = 0.02
_WRAPPER_PREFIXES = ("_checkpoint_wrapped_module.", "_orig_mod.", "_fsdp_wrapped_module.")


@dataclass
class MetaBuild:
    """What :func:`materialize` needs to fill a meta model."""

    seed: Optional[int] = None  #: per-module seeded random init (``None``: the weights come from ``files``)
    directory: Optional[str] = None  #: local diffusers directory of the checkpoint
    files: Optional[Dict[str, str]] = None  #: ``{tensor key: safetensors file}``
    ep_slice: Optional[Tuple[int, int]] = None  #: ``(ep_rank, ep_size)`` the experts were built for


def clean_name(name: str) -> str:
    """A module or parameter name without the wrapper segments activation checkpointing and compile add."""
    wrappers = {p.rstrip(".") for p in _WRAPPER_PREFIXES}
    # by segment: the wrapped block itself is named ``blocks.0._checkpoint_wrapped_module`` (no trailing dot), and its own
    # parameters (a modulation table) must be seeded as ``blocks.0``
    return ".".join(seg for seg in name.split(".") if seg not in wrappers)


def name_seed(seed: int, name: str) -> int:
    """Seed of the generator of module ``name``: a hash of ``(seed, name)``."""
    digest = hashlib.blake2b(f"{int(seed)}:{clean_name(name)}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 1  # < 2**63


def _is_meta(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.device.type == "meta"


def _is_dtensor(t: Any) -> bool:
    from torch.distributed.tensor import DTensor

    return isinstance(t, DTensor)


# --------------------------------------------------------------------------------------------- build on meta


def build_on_meta(
    factory, build: Optional[MetaBuild] = None, dtype: Optional[torch.dtype] = None
) -> nn.Module:
    """``factory()`` under ``torch.device("meta")``; the model carries ``build`` and its MoE layers their global index
    (``experts._global_layer``), which the expert init and the pipeline trim need once a stage keeps only some layers.
    """
    with torch.device("meta"):
        model = factory()
    if dtype is not None:
        model = model.to(dtype)
    stamp_global_layers(model)
    setattr(model, META_ATTR, build or MetaBuild())
    return model


def stamp_global_layers(model: nn.Module) -> None:
    """``experts._global_layer`` on every MoE layer's experts, and ``model._primus_router_layers`` = ``{router module name:
    global MoE layer index}`` (by name, so a later class swap of the gate keeps it)."""
    plan = getattr(model, "ep_plan", None)
    layers = list(plan() or ()) if callable(plan) else []
    index_of = {id(layer): i for i, layer in enumerate(layers)}
    for index, layer in enumerate(layers):
        experts = getattr(layer, "experts", None)
        if experts is not None:
            experts._global_layer = index
    model._primus_router_layers = {
        f"{clean_name(name)}.gate" if name else "gate": index_of[id(mod)]
        for name, mod in model.named_modules()
        if id(mod) in index_of and hasattr(mod, "gate")
    }


def build_seeded(factory, seed: int, device="cpu", dtype: Optional[torch.dtype] = None) -> nn.Module:
    """A fully materialised model of the per-module seeded init: the pipeline layout of one stage (``pp = 1``). It holds the
    same weights as every stage of any layout holds for its blocks."""
    model = build_on_meta(factory, MetaBuild(seed=int(seed)), dtype)
    return materialize(model, device)


# --------------------------------------------------------------------------------------------- checkpoint files


def _index_table(directory: str) -> Optional[Dict[str, str]]:
    """``{tensor key: shard file}`` of the sharded checkpoint's index in ``directory``, or ``None`` without an index."""
    index = os.path.join(directory, "diffusion_pytorch_model.safetensors.index.json")
    if not os.path.isfile(index):
        return None
    with open(index) as f:
        return {k: os.path.join(directory, v) for k, v in json.load(f)["weight_map"].items()}


def missing_shards(directory: str) -> List[str]:
    """The shard files the checkpoint index of ``directory`` names that are not on disk (sorted names; empty without an index)."""
    table = _index_table(directory)
    return (
        []
        if table is None
        else sorted(os.path.basename(f) for f in set(table.values()) if not os.path.isfile(f))
    )


def checkpoint_files(directory: str) -> Optional[Dict[str, str]]:
    """``{tensor key: safetensors file}`` of a local diffusers directory, or ``None`` when it holds no safetensors or when
    its index names a shard file that is not there (``missing_shards`` lists them)."""
    table = _index_table(directory)
    if table is not None:
        # a partial snapshot (an interrupted download, a pruned cache) must not reach the sharded build: it is no source
        # (None), and pretrained_on_meta names the missing shards where it refuses or falls back
        return table if not missing_shards(directory) else None
    files = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
    if not files:
        return None
    from safetensors import safe_open

    table = {}
    for path in files:
        with safe_open(path, framework="pt") as f:
            table.update({k: path for k in f.keys()})
    return table


def _hub_cache_dir(repo_id: str) -> Optional[str]:
    """The local snapshot directory of a hub id that is in the HF cache (no network), or ``None``."""
    if os.path.sep in repo_id and repo_id.count("/") != 1:
        return None
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id, local_files_only=True)
    except Exception:
        return None


def _checkpoint_directory(path: Any, subfolder: Optional[str]) -> Optional[str]:
    """The local directory a checkpoint path (or a hub id in the local cache) and subfolder name, or ``None``."""
    root = str(path)
    if not os.path.isdir(root):
        root = _hub_cache_dir(root) or root  # a hub id that is in the local HF cache is a local directory
    directory = os.path.join(root, subfolder) if subfolder else root
    return directory if os.path.isdir(directory) else None


def resolve_checkpoint(path: Any, subfolder: Optional[str]) -> Optional[Tuple[str, Dict[str, str]]]:
    """``(directory, files)`` of a local safetensors checkpoint, or ``None`` (a hub id, a ``.bin`` checkpoint, a snapshot
    with missing shards)."""
    directory = _checkpoint_directory(path, subfolder)
    if directory is None:
        return None
    files = checkpoint_files(directory)
    return None if files is None else (directory, files)


def check_checkpoint_keys(model: nn.Module, files: Dict[str, str], directory: str) -> None:
    """Strict on keys, from the full meta model's names (before any trim): nothing is read. A key the model class
    lists in ``_keys_to_ignore_on_load_unexpected`` is not unexpected, as in diffusers' own ``from_pretrained`` (the
    strict loader of the full build): it is never read, since the model has no tensor of that name."""
    persistent = set(model.state_dict().keys())
    ignored = getattr(type(model), "_keys_to_ignore_on_load_unexpected", None) or ()
    missing = sorted(persistent - set(files))
    unexpected = sorted(k for k in set(files) - persistent if not any(re.search(p, k) for p in ignored))
    if missing or unexpected:
        raise ValueError(
            f"checkpoint {directory!r} does not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}"
        )


def pretrained_on_meta(
    cls: Any,
    path: Any,
    subfolder: Optional[str],
    torch_dtype: Optional[torch.dtype],
    mode: Any,
    ep_slice: Optional[Tuple[int, int]] = None,
    context=None,
) -> Optional[nn.Module]:
    """A diffusers-format checkpoint as a meta model that knows its files (the weights are read at the materialisation,
    owned tensors only), or ``None`` when the checkpoint is not a local safetensors directory (a hub id, ``.bin``) and ``mode``
    is not ``"meta"`` (the caller then builds in full); with ``mode == "meta"`` that is an error. ``context`` is a
    context-manager factory the construction runs inside (the local-expert build)."""
    found = resolve_checkpoint(path, subfolder)
    if found is None:
        directory = _checkpoint_directory(path, subfolder)
        gone = missing_shards(directory) if directory is not None else []
        partial = f" (the snapshot lacks the shard files {gone[:4]})" if gone else ""
        if mode == "meta":
            raise ValueError(
                f"primus_diffusion_pp.build: meta needs a local safetensors checkpoint directory, but {str(path)!r} "
                f"is not one (a hub id or a .bin checkpoint){partial}: use build: auto or full"
            )
        _LOG.warning(
            "meta build NOT used: %r is neither a local safetensors directory nor a hub id in the local cache (or holds only a .bin "
            "checkpoint)%s; every rank builds the whole model, then trims (primus_diffusion_pp.build: meta refuses this case)",
            str(path),
            partial,
        )
        return None
    directory, files = found
    config = cls.load_config(path, subfolder=subfolder)

    def factory():
        with context() if context is not None else _null():
            return cls.from_config(config)

    model = build_on_meta(
        factory, MetaBuild(directory=directory, files=files, ep_slice=ep_slice), torch_dtype
    )
    check_checkpoint_keys(model, files, directory)
    return model


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------------------------- shards


def _local_slices(t: torch.Tensor) -> Tuple[Tuple[slice, ...], torch.Tensor]:
    """``(slices of the global tensor this rank holds, the local tensor)`` of a parameter or buffer."""
    if _is_dtensor(t):
        from torch.distributed.tensor._utils import (
            compute_local_shape_and_global_offset,
        )

        shape, offset = compute_local_shape_and_global_offset(t.shape, t.device_mesh, t.placements)
        return tuple(slice(o, o + n) for o, n in zip(offset, shape)), t.to_local()
    return tuple(slice(0, n) for n in t.shape), t


@torch.no_grad()
def assign(target: torch.Tensor, full: torch.Tensor) -> None:
    """Copy the part of the full (global) tensor ``full`` this rank holds into ``target`` (a plain tensor: all of it; a
    ``DTensor``: the local shard, cut from the placements; no collective)."""
    slices, local = _local_slices(target)
    if local.numel() == 0:
        return
    local.copy_(full[slices].to(local.device, local.dtype))


# --------------------------------------------------------------------------------------------- materialise


def _pending(model: nn.Module) -> Tuple[set, set]:
    """``(module name, tensor name)`` of every parameter and buffer on ``meta``."""
    params, buffers = set(), set()
    for mod_name, mod in model.named_modules():
        params.update((mod_name, n) for n, p in mod._parameters.items() if p is not None and _is_meta(p))
        buffers.update((mod_name, n) for n, b in mod._buffers.items() if b is not None and _is_meta(b))
    return params, buffers


def _meta_attrs(mod: nn.Module) -> List[str]:
    return [k for k, v in vars(mod).items() if k not in ("_parameters", "_buffers") and _is_meta(v)]


def _own_params(mod: nn.Module) -> bool:
    return any(p is not None for p in mod._parameters.values())


# constructor defaults the stock model code never overrides although its module does not keep them as attributes: no warning.
# diffusers' WanRotaryPosEmbed takes ``theta`` with a default and WanTransformer3DModel constructs it without one
_STOCK_DEFAULTS: Dict[str, Tuple[str, ...]] = {"WanRotaryPosEmbed": ("theta",)}
_WARNED_DEFAULTS: set = set()


def _reconstruct(mod: nn.Module) -> nn.Module:
    """A new instance of ``type(mod)`` built on the CPU (as the full build computes its tables; the caller moves them) from the
    constructor arguments the module still holds as attributes of the same names (a rotary table keeps ``theta``, ``axes_dim``,
    ...). A required argument the module does not keep is an error; a defaulted one is rebuilt with its default and named in a
    warning (once per class), because the full build may have passed another value: such a module defines ``reset_buffers()``.
    """
    cls = type(mod)
    kwargs: Dict[str, Any] = {}
    defaulted: List[str] = []
    for name, p in list(inspect.signature(cls.__init__).parameters.items())[1:]:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if hasattr(mod, name):
            kwargs[name] = getattr(mod, name)
        elif p.default is inspect.Parameter.empty:
            raise ValueError(
                f"cannot rebuild {cls.__name__}: its constructor argument {name!r} is not an attribute of the "
                "module; define reset_buffers() on it"
            )
        elif name not in _STOCK_DEFAULTS.get(cls.__name__, ()):
            defaulted.append(name)
    if defaulted and cls not in _WARNED_DEFAULTS:
        _WARNED_DEFAULTS.add(cls)
        _LOG.warning(
            "meta build: %s is rebuilt with the constructor default of %s, which the module does not keep as an attribute; "
            "if the model builds it with another value the table differs from the full build: define reset_buffers() on it",
            cls.__name__,
            defaulted,
        )
    with torch.device("cpu"):
        return cls(**kwargs)


def _rebuild_holder(mod: nn.Module, device: torch.device) -> None:
    """Fill the tensors of a parameter-free module (buffers, tensor attributes) with the values its constructor makes."""
    reset = getattr(mod, "reset_buffers", None)
    if callable(reset):
        reset()
        return
    new = _reconstruct(
        mod
    )  # computed on the CPU like the full build, then moved: bitwise equal on any device
    for key, buf in new._buffers.items():
        if buf is not None:
            mod._buffers[key] = buf.to(device)
    for key, value in vars(new).items():
        if key not in ("_parameters", "_buffers") and isinstance(value, torch.Tensor) and key in vars(mod):
            setattr(mod, key, value.to(device))


def _poison(t: torch.Tensor) -> torch.Tensor:
    """An unfilled CPU tensor of ``t``'s shape: NaN for floating dtypes, so a value no rule wrote is caught after the init."""
    shape = tuple(t.shape)
    if t.dtype.is_floating_point:
        return torch.full(shape, float("nan"), dtype=t.dtype, device="cpu")
    return torch.zeros(shape, dtype=t.dtype, device="cpu")


def _full_view(mod: nn.Module) -> nn.Module:
    """A shallow clone of ``mod`` that owns full-size CPU copies of its own parameters and buffers and no children: the
    module's ``reset_parameters`` (or a rule) runs on it, whatever the sharding of the real parameters."""
    view = object.__new__(type(mod))  # not copy.copy: an FSDP2 class has no zero-argument __new__
    view.__dict__.update(mod.__dict__)
    view._modules = OrderedDict()
    view._parameters = OrderedDict(
        (
            k,
            (None if p is None else nn.Parameter(_poison(p), p.requires_grad)),
        )
        for k, p in mod._parameters.items()
    )
    view._buffers = OrderedDict((k, None if b is None else _poison(b)) for k, b in mod._buffers.items())
    return view


def _known_rule(view: nn.Module, gen: torch.Generator) -> bool:
    """Modules of this package and diffusers that have no ``reset_parameters``."""
    kind = type(view).__name__
    with torch.no_grad():
        if kind == "RMSNorm":
            for name, p in view._parameters.items():
                if p is not None:
                    p.fill_(0.0 if name == "bias" else 1.0)
            return True
    return False


ROUTER_INIT_STD = 0.02  #: the token-choice router weight's std (the Nucleus token-choice ``init_router``)


def _token_choice_router() -> bool:
    from primus.backends.diffusion.diffusers.distributed.ep import EpConfig

    return EpConfig.from_options().router == "token_choice"


def _init_router(view: nn.Module, seed: int, layer: int) -> None:
    """The token-choice router weight, the same values as ``PrimusNucleusMoEImageTransformer.init_router``: ``N(0, 0.02)`` in fp32 from one
    CPU generator per global MoE layer seeded ``expert_seed(seed, layer, "router", 0)``, drawn at the full gate shape; the rank then
    copies its part. The selection bias buffer is zeros. (Expert-choice keeps the stock ``nn.Linear`` init.)
    """
    from primus.backends.diffusion.diffusers.distributed.ep import expert_seed

    weight = view._parameters["weight"]
    gen = torch.Generator().manual_seed(expert_seed(seed, layer, "router", 0))
    tmp = torch.empty(tuple(weight.shape), dtype=torch.float32)
    tmp.normal_(0.0, ROUTER_INIT_STD, generator=gen)
    with torch.no_grad():
        weight.copy_(tmp)
        bias = view._buffers.get("e_score_correction_bias")
        if bias is not None:
            bias.zero_()


def _init_module(
    model: nn.Module, mod_name: str, mod: nn.Module, seed: int, params: set, buffers: set
) -> None:
    """Draw ``mod``'s own pending parameters and buffers from its seeded generator and put this rank's part in place."""
    name = clean_name(mod_name)
    view = _full_view(mod)
    gen = torch.Generator().manual_seed(name_seed(seed, name))
    hook = getattr(model, "meta_init_module", None)
    layer = getattr(model, "_primus_router_layers", {}).get(name)
    if layer is not None and _token_choice_router() and "weight" in view._parameters:
        _init_router(view, int(seed), layer)
    elif callable(hook) and hook(name, view, gen):
        pass
    elif callable(getattr(view, "reset_parameters", None)):
        with torch.random.fork_rng(
            devices=[]
        ):  # the CPU state only; torch.manual_seed would also reseed every CUDA generator
            torch.default_generator.manual_seed(name_seed(seed, name))
            view.reset_parameters()
    elif not _known_rule(view, gen):
        if type(view).__name__ == "TokenChoiceGate":
            # Not done yet: the gate's weight init must be the non-meta path's, which the gate owns; the token-choice branch makes
            # it explicit (reset_parameters). Until then this raises instead of guessing a distribution.
            raise ValueError(
                "TokenChoiceGate has no reset_parameters: the meta build will not guess its weight init "
                "(it must equal the non-meta path's)"
            )
        raise ValueError(
            f"{type(model).__name__}: no init rule for the parameters of module {name!r} ({type(mod).__name__}): it has no "
            "reset_parameters and the model's meta_init_module did not handle it"
        )
    bias = view._buffers.get("e_score_correction_bias")
    if bias is not None:
        bias.zero_()  # the router's selection bias starts at zero whichever rule drew the weight
    for key, t in list(view._parameters.items()) + list(view._buffers.items()):
        if t is not None and t.dtype.is_floating_point and not bool(torch.isfinite(t).all()):
            raise ValueError(
                f"{type(model).__name__}: module {name!r} ({type(mod).__name__}) has {key!r} still unset after its init rule "
                "(the rule did not write every parameter and buffer): extend meta_init_module / reset_parameters"
            )
    for key in params:
        assign(mod._parameters[key], view._parameters[key].detach())
    with torch.no_grad():
        for key in buffers:
            mod._buffers[key].copy_(view._buffers[key])


@torch.no_grad()
def init_experts(experts: nn.Module, global_layer: int, seed: int, std: float, names: Sequence[str]) -> None:
    """``N(0, std)`` for the rows and columns of the packed expert weights this rank holds: one generator per **global**
    expert ``(seed, global MoE layer, weight, expert)``, a full expert drawn at a time (the largest temporary), then the rank's
    columns cut from it. A local-slice build (``_local_slice``) and a ``DTensor`` placement give the same values as the full
    build's rows."""
    from primus.backends.diffusion.diffusers.distributed.ep import expert_seed

    for name in names:
        param = getattr(experts, name)
        if _is_dtensor(param):
            slices, local = _local_slices(param)
            row0 = slices[0].start
        else:
            local = param
            slices = tuple(slice(0, n) for n in param.shape)
            row0 = getattr(experts, "_local_slice", (0, 1))[0] * param.shape[0]
        if local.numel() == 0:
            continue
        rest = tuple(param.shape[1:])
        for i in range(local.shape[0]):
            gen = torch.Generator().manual_seed(expert_seed(seed, global_layer, name, row0 + i))
            tmp = torch.empty(rest, dtype=torch.float32)
            tmp.normal_(0.0, std, generator=gen)
            local[i].copy_(tmp[slices[1:]].to(local.device, local.dtype))


def _fill_experts(model: nn.Module, seed: int) -> set:
    done = set()
    std = float(getattr(model, "expert_init_std", EXPERT_INIT_STD))
    names = tuple(getattr(model, "expert_weight_names", EXPERT_WEIGHTS))
    for mod_name, mod in model.named_modules():
        layer = getattr(mod, "_global_layer", None)
        if layer is None or not all(hasattr(mod, n) for n in names):
            continue
        init_experts(mod, int(layer), seed, std, names)
        done.add(mod_name)
    return done


@torch.no_grad()
def load_owned(model: nn.Module, build: MetaBuild) -> int:
    """Read the checkpoint tensors of the parameters and persistent buffers this rank owns, and of a sharded parameter only
    its slice. Returns the number of tensors read. Strict: an owned parameter the checkpoint lacks, or a shape mismatch, raises.
    """
    from safetensors import safe_open

    files = build.files or {}
    owned: Dict[str, torch.Tensor] = {}
    slices_of: Dict[str, Tuple[slice, ...]] = {}
    shapes: Dict[str, Tuple[int, ...]] = {}
    for mod_name, mod in model.named_modules():
        ep_slice = getattr(mod, "_local_slice", None)
        for key, p in list(mod._parameters.items()) + [
            (k, b) for k, b in mod._buffers.items() if k not in mod._non_persistent_buffers_set
        ]:
            if p is None:
                continue
            full = clean_name(f"{mod_name}.{key}" if mod_name else key)
            owned[full] = p
            sl, _ = _local_slices(p)
            shape = tuple(p.shape)
            if (
                not _is_dtensor(p)
                and ep_slice is not None
                and key in EXPERT_WEIGHTS + tuple(getattr(model, "expert_weight_names", ()))
            ):
                rows = p.shape[0]  # a local-slice build holds rows [rank * rows, (rank + 1) * rows)
                sl = (slice(ep_slice[0] * rows, (ep_slice[0] + 1) * rows),) + sl[1:]
                shape = (rows * ep_slice[1],) + shape[1:]
            slices_of[full], shapes[full] = sl, shape
    missing = sorted(k for k, t in owned.items() if k not in files and isinstance(t, nn.Parameter))
    if missing:
        raise ValueError(f"checkpoint {build.directory!r} lacks owned parameters: {missing[:4]}")
    by_file: Dict[str, List[str]] = {}
    for key in owned:
        if key in files:
            by_file.setdefault(files[key], []).append(key)
    count = 0
    for path, keys in sorted(by_file.items()):
        with safe_open(path, framework="pt") as handle:
            for key in sorted(keys):
                target = owned[key]
                _, local = _local_slices(target)
                slices = slices_of[key]
                if local.numel() == 0:
                    continue
                piece = handle.get_slice(key)
                shape = tuple(piece.get_shape())
                if shape != shapes[key]:
                    raise ValueError(
                        f"checkpoint tensor {key} has shape {shape}, the model wants {shapes[key]}"
                    )
                whole = all(s.start == 0 and s.stop == n for s, n in zip(slices, shape))
                data = handle.get_tensor(key) if whole else piece[slices]
                local.copy_(data.to(local.device, local.dtype))
                count += 1
    return count


def materialize(model: nn.Module, device: Any = "cpu") -> nn.Module:
    """Allocate every meta parameter and buffer of ``model`` on ``device`` and fill them (see the module docstring).

    Safe on a model that is already a pipeline stage, an FSDP2 root or has ``DTensor`` experts: it only ever touches the
    local data of the tensors the rank holds."""
    build: MetaBuild = getattr(model, META_ATTR, None) or MetaBuild()
    device = torch.device(device)
    pend_params, pend_buffers = _pending(model)
    holders = [
        (n, m)
        for n, m in model.named_modules()
        if not _own_params(m) and (_meta_attrs(m) or any(_is_meta(b) for b in m._buffers.values()))
    ]
    for n, m in holders:
        if not callable(getattr(m, "reset_buffers", None)) and any(True for _ in m.parameters()):
            raise ValueError(
                f"module {n!r} ({type(m).__name__}) holds meta tensors and has parameter-bearing children: it cannot be rebuilt "
                "from its constructor arguments; define reset_buffers() on it"
            )
    holder_ids = {id(m) for _, m in holders}

    def allocate(t: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(t, device=device) if _is_meta(t) else t

    model._apply(allocate)
    for _, mod in holders:
        _rebuild_holder(mod, device)
    in_files = set(build.files or ())
    done_experts = _fill_experts(model, build.seed) if build.seed is not None else set()
    for mod_name, mod in list(model.named_modules()):
        if id(mod) in holder_ids:
            continue
        mp = {n for (m, n) in pend_params if m == mod_name}
        mb = {n for (m, n) in pend_buffers if m == mod_name}
        if mod_name in done_experts:
            mp = set()
        if (
            build.seed is None
        ):  # a checkpoint fills the parameters; only buffers it does not hold are re-initialised
            mp = set()
            mb = {n for n in mb if clean_name(f"{mod_name}.{n}" if mod_name else n) not in in_files}
        if not mp and not mb:
            continue
        _init_module(model, mod_name, mod, int(build.seed if build.seed is not None else 0), mp, mb)
    if build.files is not None:
        load_owned(model, build)
    left = [n for n, m in model.named_modules() for k in _meta_attrs(m)] + [
        n for n, p in model.named_parameters() if _is_meta(p)
    ]
    if left:
        raise RuntimeError(f"meta tensors left after the materialisation: {sorted(set(left))[:6]}")
    model._primus_materialized = True
    return model


class MetaMaterializeBuildHook:
    """Build hook (order 450): allocate and fill the stage of a model that was built on ``meta``."""

    name = "meta_materialize"
    order = META_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return getattr(model, META_ATTR, None) is not None and not getattr(
            model, "_primus_materialized", False
        )

    def apply(self, model: Any, config: Any) -> Any:
        materialize(model, getattr(config, "device", None) or "cpu")
        return model
