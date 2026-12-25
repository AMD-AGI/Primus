###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A CPU stand-in for Primus-Turbo's ``ops.mxfp6_prequant`` (the pre-quantized MXFP6 gather).

The real packers and GEMMs need a gfx950 GPU. This fake has the same surface (``mxfp6_prequant_payloads``, ``MXFP6ShardPacker``,
``MXFP6PrequantizedWeight.gather`` / ``refill`` / ``owned_buffers``, ``mxfp6_prequant_unsupported``) but the "packs" are the
shard's own bf16 bytes cut into five payloads, and the gathered weight re-assembles the bf16 weight from them and computes
with it. That is enough to exercise everything the Primus wiring owns: what FSDP2 does with the five bf16-viewed inputs,
the free / re-allocate cycle of the gathered buffers (``out=`` refill), the unsharded parameter as a wrapper tensor with a
plain gradient, and the optimizer on the wrapped shards. Whether the bytes are the right packs is Turbo's own test.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch.utils import _pytree as pytree

#: byte fractions of the five payloads (the last takes the rest)
_FRACTIONS = (2, 4, 8, 16)


def mxfp6_prequant_unsupported(n: int, k: int, world: int):
    if n % (world * 32) or k % 8:
        return f"fake: {n} x {k} over {world} ranks"
    return None


def mxfp6_prequant_payloads(shard: torch.Tensor, n: int, world: int):
    """The shard as bf16 bytes in five 1-D uint8 payloads of even sizes (views of one buffer)."""
    data = shard.detach().to(torch.bfloat16).contiguous().view(torch.uint8).view(-1)
    total = data.numel()
    sizes = [total // f for f in _FRACTIONS]
    sizes.append(total - sum(sizes))
    assert all(s % 2 == 0 for s in sizes), sizes
    return tuple(data.split(sizes))


class FakeShardPacker:
    """The fake of ``MXFP6ShardPacker``: the shard's payloads as bf16 views, for the shard's own shape, dtype and device."""

    def __init__(self, n, k, world, dtype, device):
        self.n, self.k, self.world, self.dtype, self.device = n, k, world, dtype, torch.device(device)
        self.calls = 0

    def __call__(self, shard: torch.Tensor):
        if shard.dtype != self.dtype or shard.device != self.device or shard.shape[1] != self.k:
            raise ValueError(f"fake packer is for {self.dtype} shards of width {self.k} on {self.device}")
        self.calls += 1
        return tuple(t.view(torch.bfloat16) for t in mxfp6_prequant_payloads(shard, self.n, self.world))


class FakeUnitShardPacker:
    """The fake of ``MXFP6UnitShardPacker``: the payloads of every weight's shard from one call (``calls`` counts them).
    Like the real one it checks the number of shards and returns the payloads of each in order."""

    instances = []  # every packer built, so a test can count the calls a run made

    def __init__(self, specs, device):
        specs = tuple(specs)
        if not specs:
            raise ValueError("a unit packer needs at least one weight")
        self.packers = tuple(FakeShardPacker(n, k, w, dtype, device) for n, k, w, dtype in specs)
        self.specs = specs
        self.calls = 0
        FakeUnitShardPacker.instances.append(self)

    def __len__(self):
        return len(self.packers)

    def __call__(self, shards):
        if len(shards) != len(self.packers):
            raise ValueError(f"this unit packer is for {len(self.packers)} shards, got {len(shards)}")
        self.calls += 1
        return tuple(p(x) for p, x in zip(self.packers, shards))


class FakeGatheredWeight(torch.Tensor):
    """The unsharded weight as FSDP2 hands it to the module: a wrapper that computes with the bf16 weight it re-assembles."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, full, parts, n, k, world, dtype):
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), strides=(k, 1), dtype=dtype, device=full.device, requires_grad=False
        )

    def __init__(self, full, parts, n, k, world, dtype):
        self._full, self._parts, self._n, self._k, self._world, self._dtype = full, parts, n, k, world, dtype

    @classmethod
    def gather(cls, g0, g1, g2, g3, g4, n, k, world, dtype=torch.bfloat16):
        full = torch.empty(n, k, dtype=dtype, device=g0.device)
        weight = cls(full, (g0, g1), n, k, world, dtype)
        weight.refill(g2, g3, g4)
        return weight

    def refill(self, g2, g3, g4):
        chunks = [p.view(torch.uint8).view(self._world, -1) for p in (*self._parts, g2, g3, g4)]
        per_rank = torch.cat(chunks, dim=1)
        self._full.copy_(per_rank.contiguous().view(torch.bfloat16).reshape(self._n, self._k))

    @property
    def owned_buffers(self):
        return (self._full,)

    def _rewrap(self):
        return type(self)(self._full, self._parts, self._n, self._k, self._world, self._dtype)

    def __repr__(self):
        return f"FakeGatheredWeight({self._n}, {self._k})"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return args[0]._rewrap()
        if func == torch.ops.aten.as_strided.default and tuple(args[1]) == tuple(args[0].shape):
            return args[0]._rewrap()
        args, kwargs = pytree.tree_map_only(cls, lambda t: t._full, (args, kwargs or {}))
        return func(*args, **kwargs)


def fake_ops():
    return SimpleNamespace(
        mxfp6_prequant_unsupported=mxfp6_prequant_unsupported,
        mxfp6_prequant_payloads=mxfp6_prequant_payloads,
        MXFP6ShardPacker=FakeShardPacker,
        MXFP6UnitShardPacker=FakeUnitShardPacker,
        MXFP6PrequantizedWeight=FakeGatheredWeight,
    )
