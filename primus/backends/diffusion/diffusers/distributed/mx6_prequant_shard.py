###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The sharded MXFP6 weight whose FSDP2 all-gather carries pre-quantized payloads (wiring only; the packer, the fix-up and
the gathered weight are Primus-Turbo's, ``primus_turbo.pytorch.ops.mxfp6_prequant``).

``MXFP6ShardWeight`` wraps a linear's fp32 (or bf16) weight. FSDP2 shards it with the ops it applies to any parameter
(``chunk``, ``new_zeros``, slicing, ``copy_``, ``view``), which keep the wrapper, so every rank's local shard is an
``MXFP6ShardWeight`` and FSDP2 finds the extension hooks on it:

* ``fsdp_pre_all_gather`` (all-gather copy-in stream): Turbo packs the shard, MXFP6 forward codes and scales and MXFP4
  dgrad codes and scales, and the five byte payloads go into the all-gather as bf16 views (every input of a unit must
  share one dtype, or FSDP2 copies byte-wise). The weights of one FSDP wrap unit are packed together
  (``register_unit``, :class:`_UnitGroup`): one Turbo call, a CUDA graph replay, per all-gather of the unit instead of one
  packer call per weight; a weight that is not registered packs on its own;
* ``fsdp_post_all_gather`` (compute stream, after the copy-out): Turbo's ``MXFP6PrequantizedWeight.gather`` re-lays the dgrad
  codes and the scale slabs in one launch and the unsharded parameter is that weight, which ``gemm_fp6`` / ``mlp_fp6`` /
  ``mlp_proj_fp6`` read in place of the bf16 weight. After a reshard FSDP2 re-allocates the buffers and asks for the same
  parameter again (``out=``): the fix-up runs again into them.

Every other op unwraps to the shard, so the optimizer, the gradient reduce-scatter, the checkpoint and the sharding see an
ordinary tensor. Pickling gives the plain shard (a distributed checkpoint stores a plain tensor).

The module imports torch, so it is imported only when the key is on (``mx6_prequant_gather.py``).
"""

from __future__ import annotations

import inspect
import logging
import weakref

import torch
from torch.utils import _pytree as pytree

_LOG = logging.getLogger(__name__)

#: the ops that keep the wrapper: FSDP2 builds the sharded parameter and its flat storage from the full one with them, and the
#: optimizer's state tensors and a checkpoint's shard views are made with them
_PRESERVE_SUBCLASS_OPS = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}

#: Primus-Turbo's pre-quantized gather API; a module attribute so a test can stand in for it (``turbo_ops``)
_TURBO = None


def turbo_ops():
    """``primus_turbo.pytorch.ops.mxfp6_prequant`` (imported on first use: Turbo is not needed to import the package)."""
    global _TURBO
    if _TURBO is None:
        from primus_turbo.pytorch.ops import mxfp6_prequant

        _TURBO = mxfp6_prequant
    return _TURBO


def _unwrap(cls, x):
    """``x`` with every ``cls`` in it (and in the lists, tuples and dicts it holds) replaced by the shard it wraps."""
    t = type(x)
    if t is cls:
        return x._tensor
    if t is list or t is tuple:
        out = [
            e._tensor if type(e) is cls else (_unwrap(cls, e) if type(e) in (list, tuple, dict) else e)
            for e in x
        ]
        return out if t is list else tuple(out)
    if t is dict:
        return {key: _unwrap(cls, value) for key, value in x.items()}
    return x


def _check_param_dtype(shard: torch.Tensor, mp_policy) -> None:
    param_dtype = (mp_policy.param_dtype if mp_policy is not None else None) or shard.dtype
    if param_dtype != torch.bfloat16:
        raise ValueError(
            f"the pre-quantized MXFP6 all-gather packs the shard as bf16 (the autocast dtype), but this unit's "
            f"parameter dtype is {param_dtype}: set primus_diffusion_parallel.bf16_all_gather"
        )


class _AllGatherPlan:
    """What one wrapped shard needs for every all-gather of its unit: fixed once the unit's mesh and policy are known."""

    __slots__ = ("mesh", "mp_policy", "packer", "metadata")

    def __init__(self, shard: torch.Tensor, mesh, outer_size, mp_policy):
        _check_param_dtype(shard, mp_policy)
        n, k = outer_size
        world = mesh.size()
        self.mesh, self.mp_policy = mesh, mp_policy
        self.packer = turbo_ops().MXFP6ShardPacker(n, k, world, shard.dtype, shard.device)
        self.metadata = (n, k, world)


#: the unit group of each registered module and the module's slot in it. A module-level registry, not an attribute of the
#: module: a deep copy or a pickle of the model carries no group (its weights pack on their own), and the entries go with
#: the modules.
_UNIT_GROUPS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


class _UnitGroup:
    """The weights of one FSDP wrap unit, packed by one Turbo call (``MXFP6UnitShardPacker``) per all-gather of the unit.

    FSDP2 asks for the payloads of a unit's parameters one after the other and copies them into the all-gather's input only
    when it has them all. The first request of an all-gather packs every member's shard; the others take their payloads. The
    next first request (its member was taken already) starts the next all-gather. The payloads Turbo returns are valid until
    the next call, which the stream order makes safe: the copy-in of one all-gather runs before the pack of the next, on the
    same stream.

    A unit whose members are not all asked for in every all-gather (a group that does not match the FSDP unit), a shard that
    is not on the packer's device (CPU offload) or a Turbo packer that cannot be built switches the group off with a warning:
    its members pack on their own, as unregistered weights do."""

    __slots__ = (
        "modules",
        "mesh",
        "mp_policy",
        "packer",
        "metadata",
        "payloads",
        "taken",
        "disabled",
        "name",
    )

    def __init__(self, modules, name: str = ""):
        self.modules = [weakref.ref(m) for m in modules]
        self.name = name
        self.mesh = self.mp_policy = self.packer = self.metadata = self.payloads = None
        self.taken = [False] * len(modules)
        self.disabled = False

    def take(self, slot: int, shard: torch.Tensor, mesh, mp_policy):
        """``(payloads, metadata)`` of member ``slot`` for the current all-gather, or ``None`` when the group is off."""
        if self.disabled:
            return None
        taken = self.taken
        if self.payloads is None or taken[slot]:
            if not self._pack(slot, shard, mesh, mp_policy):
                return None
        taken[slot] = True
        return self.payloads[slot], self.metadata[slot]

    def _pack(self, slot: int, shard: torch.Tensor, mesh, mp_policy) -> bool:
        taken = self.taken
        if self.payloads is not None and not all(taken):
            return self._off("the weights of the unit were not all-gathered together")
        shards = self._shards(slot, shard)
        if shards is None:
            return self._off("a member's shard is not a pre-quantized shard on the packer's device")
        if self.packer is None or self.mesh is not mesh or self.mp_policy is not mp_policy:
            self._build(shards, mesh, mp_policy)
        self.payloads = self.packer(shards)
        for i in range(len(taken)):
            taken[i] = False
        return True

    def _shards(self, slot: int, shard: torch.Tensor):
        """The local shards of the members: the asking member's own and the others' from their parameters."""
        shards = []
        device = shard.device
        for i, ref in enumerate(self.modules):
            if i == slot:
                shards.append(shard)
                continue
            module = ref()
            local = getattr(module.weight, "_local_tensor", None) if module is not None else None
            if type(local) is not MXFP6ShardWeight or local._tensor.device != device:
                return None
            shards.append(local._tensor)
        return shards

    def _build(self, shards, mesh, mp_policy) -> None:
        _check_param_dtype(shards[0], mp_policy)
        world = mesh.size()
        specs = []
        for ref, s in zip(self.modules, shards):
            module = ref()
            specs.append((module.out_features, module.in_features, world, s.dtype))
        self.packer = turbo_ops().MXFP6UnitShardPacker(specs, shards[0].device)
        self.metadata = [(n, k, w) for n, k, w, _ in specs]
        self.mesh, self.mp_policy = mesh, mp_policy

    def _off(self, reason: str) -> bool:
        self.disabled = True
        self.packer = self.payloads = None  # a graph's payload buffers go with it
        _LOG.warning(
            "the pre-quantized MXFP6 all-gather of %s packs its weights one by one from now on: %s",
            self.name or "a unit",
            reason,
        )
        return False


def register_unit(modules, name: str = "") -> "_UnitGroup":
    """Pack the weights of ``modules`` (the ``Float6Linear`` modules of one FSDP wrap unit, whose weights are
    ``MXFP6ShardWeight``) together: one Turbo call per all-gather of the unit."""
    group = _UnitGroup(modules, name)
    for slot, module in enumerate(modules):
        _UNIT_GROUPS[module] = (group, slot)
    return group


class MXFP6ShardWeight(torch.Tensor):
    """A linear's weight whose FSDP2 all-gather carries MXFP6 / MXFP4 packs of each shard (see the module docstring)."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, tensor: torch.Tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor
        self._plan = (
            None  # the shard packer and gather metadata of the unit's mesh, built by the first all-gather
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return cls(args[0]._tensor)
        # the optimizer's foreach ops come through here with lists of hundreds of shards: unwrap them without pytree
        args = _unwrap(cls, args)
        out = func(*args, **(_unwrap(cls, kwargs) if kwargs else {}))
        if func not in _PRESERVE_SUBCLASS_OPS:
            return out
        if type(out) is torch.Tensor:
            return cls(out)
        return pytree.tree_map_only(torch.Tensor, cls, out)

    def __tensor_flatten__(self):
        return ["_tensor"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        return MXFP6ShardWeight(inner_tensors["_tensor"])

    def __repr__(self):
        return f"{type(self).__name__}({self._tensor!r})"

    def __reduce_ex__(self, proto):
        # a checkpoint stores (and a pickle carries) the plain shard
        return self._tensor.__reduce_ex__(proto)

    # -- FSDP2 all-gather extension -----------------------------------------------------------------------------------

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        entry = _UNIT_GROUPS.get(module) if module is not None else None
        if entry is not None:
            taken = entry[0].take(entry[1], self._tensor, mesh, mp_policy)
            if taken is not None:
                return taken
        plan = self._plan
        if plan is None or plan.mesh is not mesh or plan.mp_policy is not mp_policy:
            plan = self._plan = _AllGatherPlan(self._tensor, mesh, outer_size, mp_policy)
        # the five payloads as bf16 views: FSDP2 gives a unit one buffer dtype, and the unit's other inputs are bf16
        return plan.packer(self._tensor), plan.metadata

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        if out is not None:
            # FSDP2 re-allocated the fix-up buffers and the gather outputs the parameter holds: fill the fix-up again
            out.refill(all_gather_outputs[2], all_gather_outputs[3], all_gather_outputs[4])
            return None
        n, k, world = metadata
        gathered = [t.view(-1) for t in all_gather_outputs]
        weight = turbo_ops().MXFP6PrequantizedWeight.gather(*gathered, n, k, world, param_dtype)
        # the buffers the weight allocated are freed (and re-allocated) with the unsharded parameter, like FSDP2's own outputs
        return weight, tuple(weight.owned_buffers)


# FSDP2 takes the signature of the pre-all-gather hook on every all-gather of every parameter (to tell its one- and five-argument
# forms apart); inspect.signature returns a signature the function carries without parsing the function again.
MXFP6ShardWeight.fsdp_pre_all_gather.__signature__ = inspect.signature(MXFP6ShardWeight.fsdp_pre_all_gather)
