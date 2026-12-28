###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A CPU stand-in for Primus-Turbo's A6W4 shard packer and gathered weight (the A6W4 FSDP2 pre-quantized gather).

The real packers need a gfx950 GPU. This fake has the payload structure of the real ones, which is what the Primus wiring and
FSDP2 see, and bytes that let a test check the layout end to end:

* the packer returns four bf16 payloads, the forward planes 1-D (``[ns/2 * K]``: the shard's two halves of rows, so the
  shards' payloads concatenated rank-major are the full weight's rows) and the dgrad slabs 2-D (``[K, ns/2]``: the two halves of
  the columns of the shard's transpose, so the ranks' slabs concatenated along dim 1 are the K-major ``[K, N]`` transpose of the
  full weight);
* the gathered weight (``gather(..., col_layout=...)``) reads the forward planes as they are, takes the dgrad planes as gathered
  (K-major) or regroups them from the rank-major stack, and computes with the bf16 weight it rebuilds from the forward planes
  after checking that its dgrad planes are that weight's transpose: a layout the all-gather got wrong fails the check at the first use.

With ``one_pass_copy_out=True`` the packer returns the same bytes as uint8 payloads (and a shard of 32 rows is enough), and the fake has the
install helper of Turbo's one-pass copy-out (``a6w4_copy_out_route``, ``install_a6w4_copy_out``): the function it installs on the param
groups of real FSDP2 modules counts its calls and writes the bytes torch's default function writes. ``fake_ops(route=...)`` is the route this
torch has ("none": no way to install it).

With ``flat_payloads=True`` (a rank-major gather) the packer returns the four payloads flat, as bf16 views, and a shard of 32 rows is enough;
``fake_ops(flat=False)`` is a Turbo that predates the keyword (neither the rule nor the packer takes it).

Whether the real bytes are the right packs is Turbo's own test (``test_mxfp6_a6w4_fsdp2_gather.py``).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Callable, Optional

import torch
from torch.utils import _pytree as pytree

from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_mxfp6_prequant as a6w6,
)

#: the names of the A6W4 surface a Turbo needs for the FSDP2 gather (``mx6_prequant_gather.A6W4_TURBO_NAMES``)
SURFACE = ("A6W4ShardPacker", "MXFP6A6W4PrequantizedWeight", "mxfp6_a6w4_shard_unsupported")


def mxfp6_a6w4_shard_unsupported(
    n: int, k: int, world: int, *, one_pass_copy_out: bool = False, flat_payloads: bool = False
):
    """Turbo's rule: shards of whole 32-row blocks with uint8 payloads or flat bf16 ones, of 64 rows with the 2-D bf16 ones."""
    if world < 1 or n % (world * (32 if one_pass_copy_out or flat_payloads else 64)) or k % 2:
        return f"fake a6w4: {n} x {k} over {world} ranks"
    return None


def _rule_without_flat(n: int, k: int, world: int, *, one_pass_copy_out: bool = False):
    """The rule of a Turbo that predates ``flat_payloads``."""
    return mxfp6_a6w4_shard_unsupported(n, k, world, one_pass_copy_out=one_pass_copy_out)


class FakeA6W4ShardPacker:
    """The fake of ``A6W4ShardPacker``: the four payloads of a shard of the packer's own shape, dtype and device."""

    instances = []

    def __init__(self, n, k, world, dtype, device, *, one_pass_copy_out=None, flat_payloads=None):
        # ``one_pass_copy_out=None``: not passed (a Turbo that predates the keyword; the bf16 payloads). The shard rule is not checked here: the
        # CPU workers shard 64-row weights over 2 ranks, and the rule is the eligibility function's
        self.n, self.k, self.world, self.dtype, self.device = n, k, world, dtype, torch.device(device)
        self.one_pass_copy_out, self.keyword_passed = bool(one_pass_copy_out), one_pass_copy_out is not None
        self.flat_payloads = bool(flat_payloads)
        self.calls = 0
        FakeA6W4ShardPacker.instances.append(self)

    def __call__(self, shard: torch.Tensor):
        if (
            shard.dtype != self.dtype
            or shard.device != self.device
            or tuple(shard.shape) != (self.n // self.world, self.k)
        ):
            raise ValueError(
                f"fake a6w4 packer is for {self.dtype} shards {(self.n // self.world, self.k)} on {self.device}"
            )
        self.calls += 1
        x = shard.detach().to(torch.bfloat16)
        ns = x.shape[0]
        half = ns // 2
        xt = x.t()
        payloads = (
            x[:half].reshape(-1).clone(),
            x[half:].reshape(-1).clone(),
            xt[:, :half].contiguous(),
            xt[:, half:].contiguous(),
        )
        # the same bytes as uint8 payloads: the dgrad slabs are [K, 2 * ns/2] bytes
        if self.flat_payloads:
            return tuple(t.reshape(-1) for t in payloads)
        return tuple(t.view(torch.uint8) for t in payloads) if self.one_pass_copy_out else payloads


class FakeA6W4GatheredWeight(torch.Tensor):
    """The unsharded A6W4 weight as FSDP2 hands it to the module: a wrapper that computes with the bf16 weight it rebuilds from the
    forward planes, after checking its dgrad planes are that weight's transpose."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    layouts = []  # the col_layout of every weight gathered, so a test can see which layout a run used

    @staticmethod
    def __new__(cls, planes, cols, regroup, n, k, world, dtype):
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), strides=(k, 1), dtype=dtype, device=planes[0].device, requires_grad=False
        )

    def __init__(self, planes, cols, regroup, n, k, world, dtype):
        self._planes, self._cols, self._regroup = planes, cols, regroup
        self._n, self._k, self._world, self._dtype = n, k, world, dtype

    @classmethod
    def gather(
        cls,
        g_r4,
        g_rs,
        g_col_q,
        g_col_s,
        n,
        k,
        world,
        dtype=torch.bfloat16,
        *,
        col_layout="k_major",
        requires_grad=False,
    ):
        # the gathered payloads are bf16 views of the bytes or uint8 (the one-pass copy-out's): read as the bf16 the fake's bytes are
        g_r4, g_rs, g_col_q, g_col_s = (t.view(torch.bfloat16) for t in (g_r4, g_rs, g_col_q, g_col_s))
        ns = n // world
        half = ns // 2
        if col_layout == "k_major":
            if tuple(g_col_q.shape) != (k, world * half) or tuple(g_col_s.shape) != (k, world * (ns - half)):
                raise ValueError(f"a K-major gather needs [K, N/2] dgrad planes, got {tuple(g_col_q.shape)}")
            cols, regroup = (g_col_q, g_col_s), None
        elif col_layout == "rank_major":
            if g_col_q.ndim != 1 or g_col_s.ndim != 1:
                raise ValueError("a rank-major gather takes flat dgrad slabs")
            cols = (
                torch.empty(k, world * half, dtype=g_col_q.dtype),
                torch.empty(k, world * (ns - half), dtype=g_col_s.dtype),
            )
            regroup = world
        else:
            raise ValueError(f"col_layout must be 'k_major' or 'rank_major', got {col_layout!r}")
        weight = cls((g_r4, g_rs), cols, regroup, n, k, world, dtype)
        weight.refill(g_col_q, g_col_s)
        cls.layouts.append(col_layout)
        return weight

    def refill(self, g_col_q, g_col_s):
        if self._regroup is None:
            return  # K-major: the planes are the gathered ones
        g_col_q, g_col_s = g_col_q.view(torch.bfloat16), g_col_s.view(torch.bfloat16)
        world, k = self._world, self._k
        half = self._n // world // 2
        for dst, src in zip(self._cols, (g_col_q, g_col_s)):
            dst.view(k, world, half).copy_(src.view(world, k, half).transpose(0, 1))

    @property
    def owned_buffers(self):
        return tuple(self._cols) if self._regroup is not None else ()

    def full(self):
        """The bf16 weight of the forward planes, after the dgrad planes were checked against it."""
        n, k, world = self._n, self._k, self._world
        ns = n // world
        half = ns // 2
        g0, g1 = self._planes
        weight = torch.cat([g0.view(world, half, k), g1.view(world, ns - half, k)], dim=1).reshape(n, k)
        c0, c1 = self._cols
        cols = torch.cat([c0.view(k, world, half), c1.view(k, world, ns - half)], dim=2).reshape(k, n)
        if not torch.equal(cols, weight.t()):
            raise AssertionError(
                "the dgrad planes of the gathered weight are not the transpose of its forward planes"
            )
        return weight

    def _rewrap(self):
        return type(self)(self._planes, self._cols, self._regroup, self._n, self._k, self._world, self._dtype)

    def __repr__(self):
        return f"FakeA6W4GatheredWeight({self._n}, {self._k})"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return args[0]._rewrap()
        if func == torch.ops.aten.as_strided.default and tuple(args[1]) == tuple(args[0].shape):
            return args[0]._rewrap()
        args, kwargs = pytree.tree_map_only(cls, lambda t: t.full(), (args, kwargs or {}))
        return func(*args, **kwargs)


ROUTE_SLOT = "all_gather_output_fn"


class FakeCopyOut:
    """The fake of ``A6W4CopyOut``: counts its calls and writes the bytes torch's default function writes (``calls``, ``fallback_calls``)."""

    instances = []

    def __init__(self):
        self.calls = 0
        self.fallback_calls = 0
        self.layouts_distrusted = 0
        FakeCopyOut.instances.append(self)

    def __call__(self, all_gather_output, outputs, *, split_sizes, outer_sizes, world_size):
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
            _default_all_gather_output_fn,
        )

        self.calls += 1
        _default_all_gather_output_fn(
            all_gather_output,
            outputs,
            split_sizes=split_sizes,
            outer_sizes=outer_sizes,
            world_size=world_size,
        )


@dataclasses.dataclass(frozen=True)
class FakeInstall:
    """The fake of ``A6W4CopyOutInstall``."""

    route: str
    copy_out: Optional[Callable]
    groups: int
    hooked: int

    def summary(self) -> str:
        return f"A6W4 one-pass copy-out: route {self.route}, {self.hooked} of {self.groups} A6W4 param groups"


def make_install(route: str, *, slots: bool = True):
    """The fake ``install_a6w4_copy_out``: sets the fake function as the ``_all_gather_output_fn`` of every param group of the FSDP modules of
    ``model`` that holds an A6W4 shard (what Turbo's slot route does); ``slots=False``: the groups have no slot, so none is hooked.
    """

    def install_a6w4_copy_out(model, is_a6w4_shard, *, copy_out=None):
        from torch.distributed.fsdp import FSDPModule

        copy_out = copy_out if copy_out is not None else FakeCopyOut()
        groups = hooked = 0
        seen = set()
        for module in model.modules():
            if not isinstance(module, FSDPModule):
                continue
            state = module._get_fsdp_state()
            if id(state) in seen:
                continue
            seen.add(id(state))
            for group in state._fsdp_param_groups:
                if any(is_a6w4_shard(p.sharded_param.to_local()) for p in group.fsdp_params):
                    groups += 1
                    if slots and getattr(group, "_all_gather_output_fn", None) is not None:
                        group._all_gather_output_fn = copy_out
                        hooked += 1
        return FakeInstall(route, copy_out if hooked else None, groups, hooked)

    return install_a6w4_copy_out


def fake_ops(*, without=(), route=ROUTE_SLOT, install=None, flat=True):
    """The fake Turbo ops: the A6W6 surface and the A6W4 one (``without``: names of the A6W4 surface to leave out, a Turbo that is too old),
    with the one-pass copy-out's ``a6w4_copy_out_route`` (the route this torch has: ``"none"`` or a name) and ``install_a6w4_copy_out``
    (``install``, else :func:`make_install`). ``flat``: whether this Turbo has ``flat_payloads`` (a Turbo that predates it: ``flat=False``).
    """
    ops = a6w6.fake_ops()
    a6w4 = dict(
        A6W4ShardPacker=FakeA6W4ShardPacker,
        MXFP6A6W4PrequantizedWeight=FakeA6W4GatheredWeight,
        mxfp6_a6w4_shard_unsupported=mxfp6_a6w4_shard_unsupported,
        a6w4_copy_out_route=lambda: route,
        install_a6w4_copy_out=install if install is not None else make_install(route),
    )
    if not flat:
        a6w4["mxfp6_a6w4_shard_unsupported"] = _rule_without_flat
    for name in without:
        del a6w4[name]
    for name, value in a6w4.items():
        setattr(ops, name, value)
    return SimpleNamespace(**vars(ops))
