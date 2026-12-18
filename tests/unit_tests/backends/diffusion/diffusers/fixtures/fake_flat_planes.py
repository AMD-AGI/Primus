###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A CPU stand-in for the plane ops Primus-Turbo gives the flat pre-quantized gather (``flat_prequant.turbo_ops``,
``primus_turbo.pytorch.ops.mxfp6_prequant``): ``PLANE_FORMATS`` (the planes of a format and their densities),
``MXFP6RangePacker`` (the owner pack of a 256-row range) and ``MXFP6PrequantizedWeight.from_planes`` (the persistent weight
over the planes).

The real packers need a gfx950 GPU. The fake "pack" is a deterministic byte map **local to the row**: every plane byte is a
function of the ``density`` elements it holds, so packing a 256-row range gives the bytes of the same range of the pack of the
whole weight (the range-closed property the real planes have). That is what the wiring owns: the layout, where a piece lands
in each plane, the all-gather of the planes and what the weight object sees after it. Whether the real bytes are the right
packs is Turbo's own test.

The planes of kind ``W6`` have the densities of Megatron's (elements per byte: c0 2, c1 4, rs 32, cc 2, cs 32): the forward
codes are the top 4 and the next 2 bits of the bf16 value (``c0``, ``c1``), the scale planes fold 32 elements into a byte, and
``cc`` is the dgrad copy (4 other bits). The weight reads ``c0`` and ``c1`` only: its dense value is the bf16 with those 6
bits and zeros below. ``refill_ranges`` re-lays ``cc`` into a buffer of its own (the interim dgrad re-layout) and counts; like
Turbo's it does nothing for a weight with one range (no cut inside).
"""

from __future__ import annotations

import torch
from torch.utils import _pytree as pytree

DENSITY = {"c0": 2, "c1": 4, "rs": 32, "cc": 2, "cs": 32}
#: ``PLANE_FORMATS["a6w6"].density`` of the real ops: ``((plane, elements per byte), ...)``
FORMAT_DENSITY = tuple(DENSITY.items())


def _bits(x):
    return x.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32).reshape(-1) & 0xFFFF


def _pack_small(values, bits):
    per = 8 // bits
    v = values.reshape(-1, per)
    out = torch.zeros(v.shape[0], dtype=torch.int32)
    for i in range(per):
        out |= v[:, i] << (bits * i)
    return out.to(torch.uint8)


def pack_planes(w):
    """The planes of ``w`` (``[R, K]``, any float dtype: rounded to bf16 first) as 1-D uint8 tensors."""
    u = _bits(w)
    blocks = u.reshape(-1, 32)
    fold = torch.zeros(blocks.shape[0], dtype=torch.int32)
    total = torch.zeros(blocks.shape[0], dtype=torch.int32)
    for i in range(32):
        fold ^= blocks[:, i] & 0xFF
        total += (blocks[:, i] >> 8) & 0xFF
    return {
        "c0": _pack_small((u >> 12) & 0xF, 4),
        "c1": _pack_small((u >> 10) & 0x3, 2),
        "rs": fold.to(torch.uint8),
        "cc": _pack_small((u >> 8) & 0xF, 4),
        "cs": (total & 0xFF).to(torch.uint8),
    }


def dense_from_planes(c0, c1, n, k):
    """The bf16 weight the forward planes ``c0`` / ``c1`` stand for (the 6 top bits of each value)."""
    a = c0.to(torch.int32)
    hi = torch.stack([a & 0xF, (a >> 4) & 0xF], dim=-1).reshape(-1)
    b = c1.to(torch.int32)
    mid = torch.stack([(b >> (2 * i)) & 0x3 for i in range(4)], dim=-1).reshape(-1)
    u = (hi << 12) | (mid << 10)
    return u.to(torch.int16).view(torch.bfloat16).reshape(n, k)


def fake_quant(w):
    """``dense_from_planes(pack_planes(w))``: what the forward sees of a bf16 weight ``w`` (``[R, K]``)."""
    p = pack_planes(w)
    return dense_from_planes(p["c0"], p["c1"], *w.shape)


class _Format:
    def __init__(self, density):
        self.density = density


class FakeOps:
    """Primus-Turbo's plane API with call records: ``PLANE_FORMATS``, ``MXFP6RangePacker``, ``MXFP6PrequantizedWeight.from_planes``."""

    PLANE_FORMATS = {"a6w6": _Format(FORMAT_DENSITY)}

    def __init__(self):
        self.packs = []  # (fmt, (rows, k)) of every call of a packer
        self.packers = []  # every packer made: (rows, k, fmt, dtype, device)
        self.weights = []  # every weight made

        ops = self

        class _Packer:
            """``MXFP6RangePacker(rows, k, fmt, dtype, device)(x, planes)``: ``x`` is ``[rows, k]``, ``planes`` the byte ranges."""

            def __init__(self, rows, k, fmt, dtype, device):
                assert fmt == "a6w6" and rows % 256 == 0 and k % 256 == 0, (rows, k, fmt)
                self.rows, self.k, self.fmt, self.dtype = rows, k, fmt, dtype
                ops.packers.append((rows, k, fmt, dtype, device))

            def __call__(self, x, planes):
                # like Turbo's: a range of the packer's own shape and dtype
                assert x.shape == (self.rows, self.k) and x.dtype == self.dtype, (
                    tuple(x.shape),
                    x.dtype,
                    self.rows,
                    self.k,
                )
                packed = pack_planes(x)
                assert set(planes) == set(DENSITY), sorted(planes)
                for name, view in planes.items():
                    assert view.dtype == torch.uint8 and view.dim() == 1, (name, view.dtype, view.shape)
                    assert view.numel() == packed[name].numel(), (name, view.shape, packed[name].shape)
                    view.copy_(packed[name])
                ops.packs.append((self.fmt, (self.rows, self.k)))

        class _Weight(FakePlaneWeight):
            @classmethod
            def from_planes(
                cls,
                c0,
                c1,
                row_s,
                col_q,
                col_s,
                n,
                k,
                *,
                cuts=None,
                dtype=torch.bfloat16,
                requires_grad=False,
                main_grad=None,
            ):
                planes = {"c0": c0, "c1": c1, "rs": row_s, "cc": col_q, "cs": col_s}
                cuts = [0, n] if cuts is None else list(cuts)
                assert (
                    cuts[0] == 0
                    and cuts[-1] == n
                    and all(b % 256 == 0 for b in cuts)
                    and cuts == sorted(set(cuts))
                ), cuts
                state = {"refills": 0, "relaid": None, "cuts": cuts}
                w = cls(planes, n, k, dtype, state)
                if main_grad is not None:
                    w.main_grad = main_grad
                ops.weights.append(w)
                return w

        self.MXFP6RangePacker = _Packer
        self.MXFP6PrequantizedWeight = _Weight


class FakePlaneWeight(torch.Tensor):
    """The persistent pre-quantized weight: a wrapper tensor over plane views that computes with the dense bf16 weight the forward
    planes stand for (read at every op, so a gather that refilled the planes is seen)."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, planes, n, k, dtype, state):
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), strides=(k, 1), dtype=dtype, device=planes["c0"].device, requires_grad=False
        )

    def __init__(self, planes, n, k, dtype, state):
        self._planes, self._n, self._k, self._dtype, self._state = planes, n, k, dtype, state

    # Turbo's MXFP6PrequantizedWeight is a *traceable* wrapper subclass (``__tensor_flatten__`` / ``__tensor_unflatten__``), and that
    # is what makes ``nn.Module._apply`` swap its content on ``module.to(...)`` (``torch.utils.swap_tensors``), hooks and all: the
    # stand-in has the two methods so that a test sees what the real weight does
    def __tensor_flatten__(self):
        return list(self._planes), (self._n, self._k, self._dtype, self._state)

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        n, k, dtype, state = ctx
        return FakePlaneWeight(dict(inner_tensors), n, k, dtype, state)

    def dense(self):
        return dense_from_planes(self._planes["c0"], self._planes["c1"], self._n, self._k)

    def refill_ranges(self):
        """The interim dgrad re-layout: ``cc`` copied into a buffer of this weight's own. Counted (``calls``) whether or not the
        weight has cuts; Turbo's does nothing without any."""
        self._state["refills"] += 1
        if len(self._state["cuts"]) <= 2:
            return
        if self._state["relaid"] is None:
            self._state["relaid"] = torch.empty_like(self._planes["cc"])
        self._state["relaid"].copy_(self._planes["cc"])

    @property
    def calls(self):
        return self._state["refills"]

    @property
    def cuts(self):
        return list(self._state["cuts"])

    def _rewrap(self):
        out = type(self)(self._planes, self._n, self._k, self._dtype, self._state)
        for attr in ("main_grad", "grad_added_to_main_grad"):  # Turbo's _rewrap keeps these
            if hasattr(self, attr):
                setattr(out, attr, getattr(self, attr))
        return out

    def __repr__(self):
        return f"FakePlaneWeight({self._n}x{self._k}, cuts={self._state['cuts']})"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return args[0]._rewrap()
        if func == torch.ops.aten.as_strided.default and tuple(args[1]) == tuple(args[0].shape):
            return args[0]._rewrap()
        args, kwargs = pytree.tree_map_only(cls, lambda t: t.dense(), (args, kwargs or {}))
        return func(*args, **kwargs)


class _FakeQuantSTE(torch.autograd.Function):
    """The forward of a bf16 weight as the fake planes see it, straight-through gradient (the bf16-gather reference)."""

    @staticmethod
    def forward(ctx, w):
        return fake_quant(w)

    @staticmethod
    def backward(ctx, grad):
        return grad


def fake_quant_ste(w):
    return _FakeQuantSTE.apply(w)


def fake_ops():
    return FakeOps()
