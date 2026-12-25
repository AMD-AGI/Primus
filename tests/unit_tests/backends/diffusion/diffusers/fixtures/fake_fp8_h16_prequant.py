###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A CPU stand-in for Primus-Turbo's FP8 shard packer, gathered weight, amax helper and FSDP2 gather reset (the FP8 half of the A6W4 -> FP8 switch's
pre-quantized gather, ``primus_turbo.pytorch.ops.fp8_prequant`` and ``primus_turbo.pytorch.dist``).

The real packers need a gfx950 GPU. This fake has the payload structure and the arithmetic shape of the real ones, which is what the Primus wiring and
FSDP2 see, and bytes that let a test check the layout and the scale end to end:

* ``scale = 127 / max(amax, 1e-12)`` (a tensor division, as the real packer's ``448 / ...``), the code of a value is ``round(value * scale)`` as a
  signed byte, ``scale_inv = 1 / scale`` (0-d float32). A weight whose values are ``i * 2**e`` with integers ``|i| <= 127`` and an entry with ``|i| = 127``
  therefore round-trips exactly, and a stale ``scale_inv`` is visible in the weight the gathered tensor rebuilds;
* the packer returns the shard's codes as a flat ``[ns * K]`` uint8 payload (concatenated rank-major by the gather: the full weight's rows) and the two
  column payloads 2-D, ``[K, ns/2]`` (two 4-bit codes per byte: the high nibbles of rows ``2j`` and ``2j + 1`` of the shard's transpose) and
  ``[K, ns/32]`` (the sum of each 32-row block of codes modulo 256), so that the ranks' payloads concatenated along dim 1 are the K-major planes of the
  full weight (what FSDP2's copy-out of ``AllGatherInput(dim=1)`` records builds);
* the gathered weight (``gather``) reads the rows as they are, checks that its column planes are those of its rows (a layout the all-gather got wrong fails at
  the first use), owns its ``scale_inv`` (``refill`` writes it in place, as the real one does) and computes with the bf16 weight it rebuilds.

``fake_ops()`` is the ``fp8_prequant`` surface; ``FakeDist`` carries ``reset_fsdp2_gather_layout``: the part of Turbo's reset that matters on a CPU torch
(reshard, drop the gather outputs and the unsharded parameter, rebuild the extension state with torch's own ``FSDPParam._init_extensions()``), with a call
log. Whether the real bytes are the right packs is Turbo's own test (``test_gemm_fp8_h16_prequant_gather.py``).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import torch
from torch.utils import _pytree as pytree

#: the names of the FP8 surface a Turbo needs for the gather (``mx6_prequant_gather.FP8_TURBO_NAMES``)
SURFACE = ("FP8H16ShardPacker", "FP8H16PrequantizedWeight", "fp8_h16_shard_unsupported", "fp8_weight_amax")


def fp8_h16_shard_unsupported(n: int, k: int, world: int) -> Optional[str]:
    """Turbo's rule: N and K multiples of 256, N split evenly, shards of whole 32-row blocks."""
    if world < 1 or n % 256 or k % 256 or n % world or (n // world) % 32:
        return f"fake fp8: {n} x {k} over {world} ranks"
    return None


def _codes(x: torch.Tensor, amax: torch.Tensor):
    scale = torch.full_like(amax, 127.0) / amax.clamp(min=1e-12)
    return torch.round(x.float() * scale).clamp(-127, 127).to(torch.int8), (1.0 / scale).reshape(())


def _block_sums(code_rows: torch.Tensor) -> torch.Tensor:
    """``[rows, K]`` int8 codes -> ``[K, rows/32]`` uint8: the sum of each 32-row block, modulo 256."""
    rows, k = code_rows.shape
    return (code_rows.to(torch.int32).view(rows // 32, 32, k).sum(1) % 256).to(torch.uint8).t().contiguous()


def _nibbles(code_rows: torch.Tensor) -> torch.Tensor:
    """``[rows, K]`` int8 codes -> ``[K, rows/2]`` uint8: the high nibbles of rows ``2j`` (low) and ``2j + 1`` (high) of every column."""
    hi = (code_rows.view(torch.uint8) >> 4).t().contiguous()  # [K, rows]
    return (hi[:, 0::2] | (hi[:, 1::2] << 4)).contiguous()


class FakeFP8H16ShardPacker:
    """The fake of ``FP8H16ShardPacker``: ``(fp8 flat, col_q [K, ns/2], col_s [K, ns/32], scale_inv)`` of a shard and the weight's global amax."""

    instances = []

    def __init__(self, n, k, world, dtype, device):
        reason = fp8_h16_shard_unsupported(n, k, world)
        if reason is not None:
            raise ValueError(f"FP8 pre-quantized gather: {reason}")
        self.n, self.k, self.world, self.dtype, self.device = n, k, world, dtype, torch.device(device)
        self.calls = 0
        self.amaxes = (
            []
        )  # the amax of every call (a copy: the vector is refreshed in place by nobody, but a test reads it later)
        FakeFP8H16ShardPacker.instances.append(self)

    def __call__(self, shard: torch.Tensor, amax: Optional[torch.Tensor] = None):
        if (
            shard.dtype != self.dtype
            or shard.device != self.device
            or tuple(shard.shape) != (self.n // self.world, self.k)
        ):
            raise ValueError(
                f"fake fp8 packer is for {self.dtype} shards {(self.n // self.world, self.k)} on {self.device}"
            )
        if amax is None:
            raise ValueError("the FP8 shard packer needs the weight's global amax (fp8_weight_amax(...))")
        if amax.dtype != torch.float32 or amax.numel() != 1 or not amax.is_contiguous():
            raise ValueError(
                f"amax must be a one-element contiguous float32 tensor, got {amax.dtype} {tuple(amax.shape)}"
            )
        self.calls += 1
        self.amaxes.append(float(amax))
        codes, scale_inv = _codes(shard.detach().to(torch.bfloat16), amax)
        return codes.view(torch.uint8).reshape(-1), _nibbles(codes), _block_sums(codes), scale_inv


class FakeFP8GatheredWeight(torch.Tensor):
    """The unsharded FP8 weight as FSDP2 hands it to the module: a wrapper that computes with the bf16 weight it rebuilds from the gathered rows and
    its own ``scale_inv``, after checking its column planes against its rows."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    #: the control: ``refill`` leaves the scale alone (what a post-all-gather hook that forgets the ``out=`` path would do)
    skip_refill = False
    #: how many weights were built (``gather``) and refilled in place
    built = 0
    refilled = 0

    @staticmethod
    def __new__(cls, fp8, scale_inv, col_q, col_s, n, k, dtype):
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), strides=(k, 1), dtype=dtype, device=fp8.device, requires_grad=False
        )

    def __init__(self, fp8, scale_inv, col_q, col_s, n, k, dtype):
        self._fp8, self._scale_inv, self._col_q, self._col_s = fp8, scale_inv, col_q, col_s
        self._n, self._k, self._dtype = n, k, dtype

    @classmethod
    def gather(
        cls,
        g_fp8,
        g_col_q,
        g_col_s,
        scale_inv,
        n,
        k,
        world,
        dtype=torch.bfloat16,
        *,
        col_layout="k_major",
        requires_grad=False,
    ):
        if col_layout != "k_major":
            raise ValueError("the FP8 gather has no rank-major layout")
        reason = fp8_h16_shard_unsupported(n, k, world)
        if reason is not None:
            raise ValueError(reason)
        for name, t, want in (
            ("g_fp8", g_fp8, (n * k,)),
            ("g_col_q", g_col_q, (k, n // 2)),
            ("g_col_s", g_col_s, (k, n // 32)),
        ):
            if t.dtype != torch.uint8 or t.numel() != int(torch.Size(want).numel()):
                raise ValueError(f"{name} must be {want} bytes of uint8, got {t.dtype} {tuple(t.shape)}")
        if tuple(g_col_q.shape) != (k, n // 2) or tuple(g_col_s.shape) != (k, n // 32):
            raise ValueError(
                f"a k_major gather needs [K, N/2] and [K, N/32] column planes, got {tuple(g_col_q.shape)} and {tuple(g_col_s.shape)}"
            )
        weight = cls(
            g_fp8.reshape(n, k), scale_inv.detach().reshape(()).clone(), g_col_q, g_col_s, n, k, dtype
        )
        if requires_grad:
            weight.requires_grad_(True)
        cls.built += 1
        return weight

    def refill(self, scale_inv):
        cls = type(self)
        cls.refilled += 1
        if cls.skip_refill:
            return
        with torch.no_grad():
            self._scale_inv.copy_(scale_inv.reshape(()))

    @property
    def owned_buffers(self):
        return ()

    def full(self):
        """The bf16 weight of the rows and the scale, after the column planes were checked against the rows."""
        codes = self._fp8.view(torch.int8)
        if not torch.equal(_nibbles(codes), self._col_q) or not torch.equal(_block_sums(codes), self._col_s):
            raise AssertionError("the column planes of the gathered FP8 weight are not those of its rows")
        return (codes.float() * self._scale_inv).to(self._dtype)

    def _rewrap(self):
        return type(self)(self._fp8, self._scale_inv, self._col_q, self._col_s, self._n, self._k, self._dtype)

    def __repr__(self):
        return f"FakeFP8GatheredWeight({self._n}, {self._k})"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return args[0]._rewrap()
        if func == torch.ops.aten.as_strided.default and tuple(args[1]) == tuple(args[0].shape):
            return args[0]._rewrap()
        args, kwargs = pytree.tree_map_only(cls, lambda t: t.full(), (args, kwargs or {}))
        return func(*args, **kwargs)


def fake_fp8_weight_amax(shards, group=None):
    """Turbo's arithmetic: one inf-norm per shard, rounded to bf16, widened, then ``all_reduce(MAX)`` on ``group``; ``calls`` logs the group."""
    import torch.distributed as dist

    fake_fp8_weight_amax.calls.append(group)
    if not shards:
        return torch.empty((0,), dtype=torch.float32)
    norms = torch._foreach_norm(list(shards), float("inf"))
    amax = torch.stack(norms).to(torch.bfloat16).float()
    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=group)
    return amax


fake_fp8_weight_amax.calls = []


def fake_ops(*, without=()):
    """The fake ``fp8_prequant`` surface (``without``: names to leave out, a Turbo that is too old)."""
    surface = dict(
        FP8H16ShardPacker=FakeFP8H16ShardPacker,
        FP8H16PrequantizedWeight=FakeFP8GatheredWeight,
        fp8_h16_shard_unsupported=fp8_h16_shard_unsupported,
        fp8_weight_amax=fake_fp8_weight_amax,
    )
    for name in without:
        del surface[name]
    return SimpleNamespace(**surface)


class FakeDist:
    """The fake ``primus_turbo.pytorch.dist``: ``reset_fsdp2_gather_layout`` with a call log (``calls``: ``(selected weights)`` per call)."""

    def __init__(self):
        self.calls = []

    def reset_fsdp2_gather_layout(self, module, select=None, *, reshard=True):
        from torch.distributed.fsdp import FSDPModule

        modules = [module] if isinstance(module, torch.nn.Module) else list(module)
        seen_states, plan = set(), []
        for root in modules:
            for sub in root.modules():
                if not isinstance(sub, FSDPModule):
                    continue
                state = sub._get_fsdp_state()
                if id(state) in seen_states:
                    continue
                seen_states.add(id(state))
                for group in state._fsdp_param_groups:
                    if reshard:
                        group.reshard()
                    for fp in group.fsdp_params:
                        info = fp._module_info
                        if select is None or select(info.module, info.param_name):
                            plan.append(fp)
        for (
            fp
        ) in (
            plan
        ):  # what Turbo's reset drops, and the rebuild of the extension state with torch's own function
            fp.all_gather_outputs = []
            fp._unsharded_inner_tensors = []
            if hasattr(fp, "_unsharded_param"):
                del fp._unsharded_param
            vars(fp).pop("_extensions_data", None)
            fp._init_extensions()
        self.calls.append(len(plan))
        return len(plan)
