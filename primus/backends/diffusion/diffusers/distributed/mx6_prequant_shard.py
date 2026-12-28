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

``MXFP6A6W4ShardWeight`` is the same wrapper for a linear of the A6W4 forward (``mxfp6_fprop_weight: mxfp4``), whose packs are
the MXFP4 forward planes and the MXFP4 dgrad slabs (Turbo's ``A6W4ShardPacker``): four payloads, the forward planes 1-D (FSDP2
concatenates the ranks' shards, which is the full forward pack) and the dgrad slabs ``[K, ns/4]`` / ``[K, ns/64]`` handed over
as ``AllGatherInput(dim=1)`` records, which FSDP2's copy-out concatenates along dim 1 into the K-major dgrad pack the GEMM reads.
A torch without the records gathers the slabs rank-major and Turbo's weight regroups them. Those weights pack on their own
(no unit group: Turbo has no unit packer for them).

The A6W4 payloads have three formats (Turbo's ``A6W4ShardPacker(..., one_pass_copy_out=, flat_payloads=)``): bf16 views of the bytes, which torch's default
copy-out takes (shards of 64 rows), flat bf16 views for the rank-major gather of a torch without the records (shards of 32 rows, torch's default copy-out:
:func:`a6w4_flat_payloads`), and uint8 payloads of shards of 32 rows, for a group whose all-gather output function is Turbo's
one-pass ``A6W4CopyOut``, which ``distributed/mx6_prequant_gather.py`` installs after the FSDP wrapping. The format is a property of the weight's
module (:func:`set_one_pass_copy_out`, set when the weight is converted and cleared by the install hook when a group cannot take the function),
read when the weight's packer is built at its first all-gather: FSDP2 hands the hook the module that owns the parameter.

An A6W4 weight can change its payloads once in training: with ``fprop_switch_step`` the forward after the switch is the tensorwise FP8 one,
whose weight pack is the FP8 rows and the same MXFP4 dgrad planes (Turbo's ``FP8H16ShardPacker``, ``fp8_prequant``). The format is a property
of the weight's module like the one-pass flag: :func:`set_fp8_gather` gives a module the global amax of its weight (a one-element view of
the vector ``fp8_weight_amax`` computes once per optimizer step) and from then on ``fsdp_pre_all_gather`` returns three payloads and the
weight's ``scale_inv``, and ``fsdp_post_all_gather`` builds ``FP8H16PrequantizedWeight``; clearing it returns to the four A6W4 payloads. FSDP2
sizes a parameter's all-gather outputs on its first gather, so a change of format is followed by Turbo's ``reset_fsdp2_gather_layout``
(``mx6_prequant_switch.py`` does both). No parameter or ``_local_tensor`` is swapped: the shard is the same wrapper in both formats.

The FP8 payloads have two layouts, chosen by the torch (:class:`_FP8AllGatherPlan`), with the same bytes in the weight the GEMMs read: with
``AllGatherInput`` the column slabs are dim-1 records (K-major: uint8 payloads, Turbo's one-pass copy-out); without it the three payloads are flat bf16
views, which FSDP2's default copy-out takes, the weight keeps the stacked slabs where FSDP2 put them and Turbo regroups them where the data gradient
reads them (rank-major, ``FP8H16ShardPacker(..., col_layout="rank_major")``). The layout travels in the gather metadata; no key selects it.

The module imports torch, so it is imported only when the key is on (``mx6_prequant_gather.py``).
"""

from __future__ import annotations

import inspect
import logging
import weakref

import torch
from torch.utils import _pytree as pytree

_LOG = logging.getLogger(__name__)

# a torch whose FSDP2 gathers a payload along another dim than 0 has the K-major dgrad slabs of the A6W4 and FP8 gathers; without it
# the slabs are gathered rank-major (flat payloads) and Turbo's weight regroups them
try:
    from torch.distributed.fsdp.experimental import AllGatherInput
except ImportError:
    AllGatherInput = None


def fp8_gather_layout() -> str:
    """How the FP8 gather carries the MXFP4 column slabs: ``k_major`` (dim-1 records) on a torch with ``AllGatherInput``, else ``rank_major``."""
    return "k_major" if AllGatherInput is not None else "rank_major"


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


#: Primus-Turbo's FP8 pre-quantized gather API (the A6W4 -> FP8 switch); a module attribute so a test can stand in for it (``turbo_fp8_ops``)
_TURBO_FP8 = None


def turbo_fp8_ops():
    """``primus_turbo.pytorch.ops.fp8_prequant`` (imported on first use)."""
    global _TURBO_FP8
    if _TURBO_FP8 is None:
        from primus_turbo.pytorch.ops import fp8_prequant

        _TURBO_FP8 = fp8_prequant
    return _TURBO_FP8


#: Primus-Turbo's ``primus_turbo.pytorch.dist`` (the FSDP2 gather reset the format change needs); a module attribute so a test can stand in for it
_TURBO_DIST = None


def turbo_dist():
    """``primus_turbo.pytorch.dist`` (imported on first use)."""
    global _TURBO_DIST
    if _TURBO_DIST is None:
        import primus_turbo.pytorch.dist as dist

        _TURBO_DIST = dist
    return _TURBO_DIST


#: the A6W4 modules whose payloads are the uint8 ones of the one-pass copy-out (the build hooks set and clear it; read when a packer is built). A
#: module-level registry, like ``_UNIT_GROUPS``: FSDP2 makes new shard wrappers of the parameter (an attribute of one would be lost) and hands the
#: pre-all-gather hook the module that owns the parameter. Two models in one process choose their payload formats on their own.
_ONE_PASS_MODULES: "weakref.WeakSet" = weakref.WeakSet()


def a6w4_flat_payloads(ops) -> bool:
    """Whether the A6W4 gather of this torch takes Turbo's flat bf16 payloads (``A6W4ShardPacker(..., flat_payloads=True)``): a torch without
    ``AllGatherInput`` gathers the dgrad slabs rank-major, which flat payloads serve with shards of 32 rows, the one-pass copy-out's rule and no installed
    function. ``ops``: Turbo's ``ops.mxfp6_prequant``; one that predates the keyword (read off its shard rule) keeps the 2-D bf16 payloads and 64 rows.
    A Turbo without the A6W4 shard rule at all is not asked about it: it answers False here, and ``require_a6w4_ops`` names what it lacks.
    """
    if AllGatherInput is not None:
        return False
    rule = getattr(ops, "mxfp6_a6w4_shard_unsupported", None)
    return rule is not None and "flat_payloads" in inspect.signature(rule).parameters


def set_one_pass_copy_out(module, flag: bool) -> None:
    """Choose the payload format of ``module``'s A6W4 weight for the packers built from now on: uint8 for Turbo's one-pass copy-out, else bf16
    views."""
    if flag:
        _ONE_PASS_MODULES.add(module)
    else:
        _ONE_PASS_MODULES.discard(module)


def one_pass_copy_out_of(module) -> bool:
    """Whether ``module``'s A6W4 weight is packed as the uint8 payloads of the one-pass copy-out (``False`` for a module nobody marked)."""
    return module is not None and module in _ONE_PASS_MODULES


#: the A6W4 modules whose weight is gathered as FP8 payloads right now, each with the weight's global amax (a one-element float32 view on the
#: weight's device, refreshed after every optimizer step). Same registry pattern as ``_ONE_PASS_MODULES``; an absent module gathers the A6W4 payloads.
_FP8_GATHER: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

#: the first element of the metadata an FP8 gather hands to ``fsdp_post_all_gather`` (the A6W4 metadata starts with the integer ``n``)
FP8_METADATA = "fp8"


def set_fp8_gather(module, amax) -> None:
    """Gather ``module``'s A6W4 weight as FP8 payloads scaled by ``amax`` from the next all-gather on (a one-element float32 tensor on the weight's
    device: the weight's global abs-max, ``fp8_weight_amax``), or as the A6W4 payloads again (``amax`` ``None``). FSDP2 keeps the payload layout it
    sized on its first gather: follow a change with Turbo's ``reset_fsdp2_gather_layout`` before the next all-gather.
    """
    if amax is None:
        _FP8_GATHER.pop(module, None)
    else:
        _FP8_GATHER[module] = amax


def fp8_gather_amax_of(module):
    """The amax of ``module``'s weight when it is gathered as FP8 payloads now, else ``None`` (also for a module nobody marked)."""
    return None if module is None else _FP8_GATHER.get(module)


def is_a6w4_shard(local_shard) -> bool:
    """Whether a sharded parameter, given as its local tensor, is an A6W4 pre-quantized weight (the predicate Turbo's
    ``install_a6w4_copy_out`` takes)."""
    return isinstance(local_shard, MXFP6A6W4ShardWeight)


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


class _A6W4AllGatherPlan:
    """The A6W4 counterpart of :class:`_AllGatherPlan`: Turbo's shard packer and the gather metadata ``(n, k, world, layout)``, where
    ``layout`` says how the dgrad slabs are gathered (``k_major``: along dim 1 by FSDP2's copy-out; ``rank_major``: stacked).
    """

    __slots__ = ("mesh", "mp_policy", "packer", "metadata", "k_major", "one_pass_copy_out")

    def __init__(self, shard: torch.Tensor, mesh, outer_size, mp_policy, module=None):
        _check_param_dtype(shard, mp_policy)
        n, k = outer_size
        world = mesh.size()
        self.mesh, self.mp_policy = mesh, mp_policy
        self.one_pass_copy_out = one_pass_copy_out_of(module)
        ops = turbo_ops()
        # the keywords are passed only when they are on: a Turbo that predates them has the 2-D bf16 payloads only. The uint8 payloads of the one-pass
        # copy-out are for the dim-1 records; without the records the payloads are flat bf16 views (shards of 32 rows) when Turbo has them
        kwargs = {"one_pass_copy_out": True} if self.one_pass_copy_out else {}
        if not kwargs and a6w4_flat_payloads(ops):
            kwargs = {"flat_payloads": True}
        self.packer = ops.A6W4ShardPacker(n, k, world, shard.dtype, shard.device, **kwargs)
        self.k_major = AllGatherInput is not None
        self.metadata = (n, k, world, "k_major" if self.k_major else "rank_major")


class _FP8AllGatherPlan:
    """The FP8 counterpart of :class:`_A6W4AllGatherPlan`: Turbo's shard packer for the FP8 rows and the column payloads, and the gather metadata.
    ``layout`` is ``k_major`` with FSDP2's ``AllGatherInput`` records (the column slabs are dim-1 records, uint8, copied out by Turbo's one-pass
    function) and ``rank_major`` without them (flat bf16 payloads, torch's own copy-out; Turbo regroups the stacked slabs).
    """

    __slots__ = ("mesh", "mp_policy", "packer", "n", "k", "world", "layout")

    def __init__(self, shard: torch.Tensor, mesh, outer_size, mp_policy):
        _check_param_dtype(shard, mp_policy)
        n, k = outer_size
        world = mesh.size()
        self.mesh, self.mp_policy = mesh, mp_policy
        self.layout = fp8_gather_layout()
        # the keyword is passed only for rank-major: a Turbo that predates it has the K-major packer only (the build hook says so)
        kwargs = {"col_layout": "rank_major"} if self.layout == "rank_major" else {}
        self.packer = turbo_fp8_ops().FP8H16ShardPacker(n, k, world, shard.dtype, shard.device, **kwargs)
        self.n, self.k, self.world = n, k, world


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
        self._fp8_plan = None  # the same for the FP8 payloads of an A6W4 weight after the switch (built by the first FP8 all-gather)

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


class MXFP6A6W4ShardWeight(MXFP6ShardWeight):
    """A linear's weight of the A6W4 forward whose FSDP2 all-gather carries the MXFP4 forward planes and dgrad slabs of each shard (see
    the module docstring). Everything but the two all-gather hooks is :class:`MXFP6ShardWeight`'s."""

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        return MXFP6A6W4ShardWeight(inner_tensors["_tensor"])

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        amax = fp8_gather_amax_of(module)
        if amax is not None:
            return self._pre_all_gather_fp8(amax, mesh, outer_size, mp_policy)
        plan = self._plan
        if plan is None or plan.mesh is not mesh or plan.mp_policy is not mp_policy:
            plan = self._plan = _A6W4AllGatherPlan(self._tensor, mesh, outer_size, mp_policy, module)
        row_q, row_s, col_q, col_s = plan.packer(self._tensor)
        if plan.k_major:
            # [K, ns/4] and [K, ns/64] (uint8 [K, ns/2] and [K, ns/32] with the one-pass copy-out): FSDP2 concatenates every rank's
            # payload along dim 1, which is the K-major [K, N/4] / [K, N/64] (uint8: [K, N/2] / [K, N/32])
            return [row_q, row_s, AllGatherInput(col_q, dim=1), AllGatherInput(col_s, dim=1)], plan.metadata
        return [row_q, row_s, col_q.view(-1), col_s.view(-1)], plan.metadata

    def _pre_all_gather_fp8(self, amax, mesh, outer_size, mp_policy):
        """The payloads of the FP8 gather: the shard's E4M3 rows (flat), its MXFP4 H16 column slabs as dim-1 records (the K-major planes the
        backward reads, once concatenated) or, on a torch without the records, flat bf16 payloads that Turbo's weight regroups, and the step's
        ``scale_inv`` in the metadata (the same on every rank: it is not gathered). Only a rank-major gather names its layout in the metadata.
        """
        plan = self._fp8_plan
        if plan is None or plan.mesh is not mesh or plan.mp_policy is not mp_policy:
            plan = self._fp8_plan = _FP8AllGatherPlan(self._tensor, mesh, outer_size, mp_policy)
        fp8, col_q, col_s, scale_inv = plan.packer(self._tensor, amax)
        if plan.layout == "rank_major":
            return [fp8, col_q, col_s], (FP8_METADATA, plan.n, plan.k, plan.world, scale_inv, plan.layout)
        payloads = [fp8, AllGatherInput(col_q, dim=1), AllGatherInput(col_s, dim=1)]
        return payloads, (FP8_METADATA, plan.n, plan.k, plan.world, scale_inv)

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        if metadata[0] == FP8_METADATA:
            _, n, k, world, scale_inv, *layout = metadata
            if out is not None:
                # FSDP2 re-allocated the gathered buffers, and this step's scale is a new value: the planes (or the stacked slabs a rank-major
                # weight regroups where it reads them) are re-filled in place, the scale is not
                out.refill(scale_inv)
                return None
            # a K-major gather is what Turbo's weight reads by default
            kwargs = {"col_layout": layout[0]} if layout else {}
            weight = turbo_fp8_ops().FP8H16PrequantizedWeight.gather(
                *all_gather_outputs, scale_inv, n, k, world, param_dtype, **kwargs
            )
            return weight, tuple(weight.owned_buffers)
        if out is not None:
            # FSDP2 re-allocated the gathered buffers (and the regrouped planes of a rank-major gather): fill the planes again
            out.refill(all_gather_outputs[2], all_gather_outputs[3])
            return None
        n, k, world, layout = metadata
        weight = turbo_ops().MXFP6A6W4PrequantizedWeight.gather(
            *all_gather_outputs, n, k, world, param_dtype, col_layout=layout
        )
        # the planes a rank-major weight regrouped are freed (and re-allocated) with the unsharded parameter, like FSDP2's own outputs
        return weight, tuple(weight.owned_buffers)


# FSDP2 takes the signature of the pre-all-gather hook on every all-gather of every parameter (to tell its one- and five-argument
# forms apart); inspect.signature returns a signature the function carries without parsing the function again.
MXFP6ShardWeight.fsdp_pre_all_gather.__signature__ = inspect.signature(MXFP6ShardWeight.fsdp_pre_all_gather)
MXFP6A6W4ShardWeight.fsdp_pre_all_gather.__signature__ = inspect.signature(
    MXFP6A6W4ShardWeight.fsdp_pre_all_gather
)
