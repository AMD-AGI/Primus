###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Delayed-scale FP8 tensorwise casts for the Turbo dense linears (``turbo_fp8_delayed_scaling``).

With current scaling every tensorwise cast reads its input twice: Turbo's amax kernels
(``tensorwise_amax_partial`` + ``tensorwise_amax_scale``) and then the cast. With this switch a
linear casts its input ``x`` and weight (E4M3) and its output gradient ``dY`` (E5M2 under the hybrid
format) with a scale held from the previous step(s), through Turbo's
``quantize_fp8(x, dtype, TENSORWISE, scale=s, amax_out=a)``, which records the tensor's abs-max in
the same read. At the start of the next step (``update_scales``, from the train_step patch) all
scales update from the recorded amaxes in one batched set of kernels:

    scale = fp8_max / max(amax history)    (history length ``turbo_fp8_amax_history_len``, default 1)

A zero or non-finite amax keeps the previous scale. Before the first update (the first step) the
casts use current scaling and record the amax with one extra ``abs().amax()``.

The GEMMs are Turbo's (``gemm_fp8_impl``) with the same operands, layouts and backends as
``gemm_fp8``'s tensorwise path, so with the scale equal to the current-scaling scale the FP8
data and the output are bit-identical to the current-scaling path's.

CUDA graphs: each linear's scale and amax buffers are allocated once and only written in place, and
the update runs outside the captured region, so a captured block reads the current scales from fixed
addresses and there is no host sync. A cast being captured always takes the delayed path, even
before the first update: the graph reads the scale when it replays, and every replay is in a step
that the update already ran for.
"""

from __future__ import annotations

import weakref
from typing import List

import torch
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl
from primus_turbo.pytorch.ops.gemm_fp8 import (
    _bgrad_gemm_fp8_impl_wrapper,
    _deter_use_nt_layout_gemm_in_bwd,
)
from primus_turbo.pytorch.ops.quantization import quantize_fp8
from primus_turbo.pytorch.ops.utils import _get_fp8_dtype, _setup_fused_grad_accum

_TW = ScalingGranularity.TENSORWISE
# tracks of one linear: its input, its weight, its output gradient
X, W, G = 0, 1, 2
_NTRACKS = 3


def _transpose(qdata: torch.Tensor) -> torch.Tensor:
    # one scale for the whole tensor, so transposing the FP8 data is exact (Turbo's _transpose_tensorwise)
    return torch.ops.primus_turbo_cpp_extension.transpose_2d(qdata.contiguous(), 0, 1)


# amax slots per track: a cast that raises the amax from many programs (the routed permute cast) spreads
# them over the slots; Turbo's amax_out casts use slot 0. The amax of a track is the max of its slots.
AMAX_SLOTS = 256


class DelayedScales:
    """One cast site's scales and amaxes for the tracks X, W, G: ``scales`` (3,) and ``amaxes`` (3, AMAX_SLOTS)
    float32, allocated once and only ever written in place (a captured graph reads them at fixed addresses);
    ``scale[k]`` / ``amax[k]`` are the one-element views ``quantize_fp8`` takes, ``slots[k]`` all of a
    track's slots. ``current[k]`` is True until an update has seen an amax of track ``k``: its casts then use
    current scaling and record the amax (a track whose first step recorded nothing, e.g. a gradient with no
    backward yet, stays on current scaling rather than cast at the initial scale of 1)."""

    def __init__(self, device, fp8_max, tracks=(X, W, G)):
        self.fp8_max = fp8_max  # (x, w, g)
        self.scales = torch.ones(_NTRACKS, dtype=torch.float32, device=device)
        self.amaxes = torch.zeros(_NTRACKS, AMAX_SLOTS, dtype=torch.float32, device=device)
        self.scale = [self.scales[k : k + 1] for k in range(_NTRACKS)]
        self.amax = [self.amaxes[k, :1] for k in range(_NTRACKS)]
        self.slots = [self.amaxes[k] for k in range(_NTRACKS)]
        # only the tracks this site casts wait for an amax (the routed permute casts X and G, no W)
        self.current = [k in tracks for k in range(_NTRACKS)]

    def record(self, k: int, amax: torch.Tensor):
        """Raise track ``k``'s amax to ``amax`` (a float32 tensor of one element)."""
        torch.maximum(self.amax[k], amax.reshape(1), out=self.amax[k])


class _Registry:
    """Every live cast site's ``DelayedScales`` (held weakly: a site goes with its module) and the amax
    history (H, N, 3)."""

    def __init__(self):
        self._refs: List[weakref.ref] = []
        self.history_len = 1
        self.history = self.fp8_max = None
        self._idx = 0

    @property
    def states(self) -> List[DelayedScales]:
        return [s for s in (r() for r in self._refs) if s is not None]

    def register(self, state: DelayedScales):
        self._refs.append(weakref.ref(state))
        if self.history is not None:
            # the new site's history starts empty; the other sites keep theirs
            device = self.history.device
            self.history = torch.cat(
                [
                    self.history,
                    torch.zeros(self.history_len, 1, _NTRACKS, dtype=torch.float32, device=device),
                ],
                1,
            )
            self.fp8_max = torch.cat(
                [self.fp8_max, torch.tensor([state.fp8_max], dtype=torch.float32, device=device)]
            )

    def _prune(self):
        """Drop the sites whose module is gone, with their history columns."""
        alive = [i for i, r in enumerate(self._refs) if r() is not None]
        if len(alive) == len(self._refs):
            return
        self._refs = [self._refs[i] for i in alive]
        if self.history is not None:
            keep = torch.tensor(alive, device=self.history.device, dtype=torch.long)
            self.history = self.history.index_select(1, keep) if alive else None
            self.fp8_max = self.fp8_max.index_select(0, keep) if alive else None

    @torch.no_grad()
    def update(self):
        """The new scales from the amaxes recorded since the last update; resets the amaxes."""
        self._prune()
        states = self.states
        if not states:
            return
        amaxes = [s.amaxes for s in states]
        scales = [s.scales for s in states]
        if self.history is None:
            device = amaxes[0].device
            self.history = torch.zeros(
                self.history_len, len(amaxes), _NTRACKS, dtype=torch.float32, device=device
            )
            self.fp8_max = torch.tensor([s.fp8_max for s in states], dtype=torch.float32, device=device)
            self._idx = 0
        # amax over the slots; NaN propagates (torch.amax), so a non-finite tensor keeps its scale
        torch.amax(torch.stack(amaxes), dim=-1, out=self.history[self._idx])
        self._idx = (self._idx + 1) % self.history_len
        amax = self.history[0] if self.history_len == 1 else self.history.amax(dim=0)
        # Turbo's tensorwise scale: fp8_max / max(amax, 1e-12), in float32; a zero or non-finite
        # amax keeps the previous scale
        seen = (amax > 0) & torch.isfinite(amax)
        new = torch.where(seen, self.fp8_max / torch.clamp(amax, min=1e-12), torch.stack(scales))
        torch._foreach_copy_(scales, list(new.unbind(0)))
        torch._foreach_zero_(amaxes)
        # a track switches to delayed scaling once an amax of it was seen; one host read, only while
        # some site still has a track on current scaling (the first steps)
        pending = [i for i, s in enumerate(states) if any(s.current)]
        if pending:
            rows = seen[pending].tolist()
            for i, row in zip(pending, rows):
                states[i].current = [c and not r for c, r in zip(states[i].current, row)]


_REGISTRY = _Registry()


def update_scales():
    """Run once per step, before its first forward (the train_step patch calls it)."""
    _REGISTRY.update()


def set_history_len(n: int):
    assert 1 <= n <= 16, f"turbo_fp8_amax_history_len must be 1..16, got {n}"
    if n != _REGISTRY.history_len:
        _REGISTRY.history_len = n
        _REGISTRY.history = None


def registry() -> _Registry:
    return _REGISTRY


def _cast(x: torch.Tensor, dtype, st: DelayedScales, k: int):
    """``(fp8 data, scale_inv)`` of ``x`` for track ``k``, recording its amax."""
    if st.current[k] and not torch.cuda.is_current_stream_capturing():
        q, si = quantize_fp8(x, dtype, _TW)
        st.record(k, x.detach().abs().amax().float())
        return q, si
    return quantize_fp8(x, dtype, _TW, scale=st.scale[k], amax_out=st.amax[k])


class _DelayedFP8Linear(torch.autograd.Function):
    """``gemm_fp8(x, weight, trans_b=True)`` (tensorwise) with delayed-scale casts of x and dY.

    The weight comes already cast (``w_fp8``, ``w_scale_inv`` and, for the NT backward, ``w_fp8_t``);
    ``weight`` is the parameter, for its gradient (or for the fused accumulation into main_grad).
    """

    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        w_fp8,
        w_scale_inv,
        w_fp8_t,
        st,
        fwd_dtype,
        bwd_dtype,
        out_dtype,
        default_backend,
        fuse_pattern,
    ):
        fuse, main_grad = _setup_fused_grad_accum(weight, fuse_pattern)
        x_fp8, x_scale_inv = _cast(x, fwd_dtype, st, X)
        out = gemm_fp8_impl(
            x_fp8,
            x_scale_inv,
            False,
            w_fp8,
            w_scale_inv,
            True,
            out_dtype,
            False,
            granularity=_TW.value,
            default_backend=default_backend,
        )
        nt = _deter_use_nt_layout_gemm_in_bwd(False, True)
        if nt:
            x_fp8 = _transpose(x_fp8)
            w_fp8 = w_fp8_t if w_fp8_t is not None else _transpose(w_fp8)
        ctx.save_for_backward(x_fp8, x_scale_inv, w_fp8, w_scale_inv)
        ctx.nt, ctx.st, ctx.bwd_dtype, ctx.out_dtype = nt, st, bwd_dtype, out_dtype
        ctx.default_backend, ctx.fuse, ctx.main_grad = default_backend, fuse, main_grad
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        a_fp8, a_si, b_fp8, b_si = ctx.saved_tensors
        g_fp8, g_si = _cast(grad_out, ctx.bwd_dtype, ctx.st, G)
        tw, be = _TW.value, ctx.default_backend
        if ctx.nt:
            dx = gemm_fp8_impl(
                g_fp8,
                g_si,
                False,
                b_fp8,
                b_si,
                True,
                ctx.out_dtype,
                False,
                granularity=tw,
                default_backend=be,
            )
            dw = _bgrad_gemm_fp8_impl_wrapper(
                a_fp8,
                a_si,
                False,
                _transpose(g_fp8),
                g_si,
                True,
                ctx.out_dtype,
                True,
                granularity=tw,
                default_backend=be,
                inplace_add_to_out=ctx.fuse,
                out=ctx.main_grad,
            )
        else:
            dx = gemm_fp8_impl(
                g_fp8,
                g_si,
                False,
                b_fp8,
                b_si,
                False,
                ctx.out_dtype,
                False,
                granularity=tw,
                default_backend=be,
            )
            dw = _bgrad_gemm_fp8_impl_wrapper(
                a_fp8,
                a_si,
                True,
                g_fp8,
                g_si,
                False,
                ctx.out_dtype,
                True,
                granularity=tw,
                default_backend=be,
                inplace_add_to_out=ctx.fuse,
                out=ctx.main_grad,
            )
        return dx, dw, None, None, None, None, None, None, None, None, None


def delayed_fp8_linear(
    module, x: torch.Tensor, weight: torch.Tensor, quant_config, fuse_pattern, is_first_microbatch: bool
) -> torch.Tensor:
    """The FP8 forward of a Turbo dense linear (``x @ weight.T``) with delayed-scale casts.

    The weight is cast once per step, on the first micro-batch (as the current-scaling path's cached weight buffer),
    and kept on ``module``.
    """
    cfg = quant_config.data()
    fwd_dtype = _get_fp8_dtype(cfg.format, True)
    bwd_dtype = _get_fp8_dtype(cfg.format, False)
    st = getattr(module, "_fp8_delayed_scales", None)
    if st is None:
        st = DelayedScales(
            x.device,
            (torch.finfo(fwd_dtype).max, torch.finfo(fwd_dtype).max, torch.finfo(bwd_dtype).max),
        )
        _REGISTRY.register(st)
        module._fp8_delayed_scales = st
    cached = getattr(module, "_fp8_delayed_w", None)
    if is_first_microbatch or cached is None:
        with torch.no_grad():
            w_fp8, w_si = _cast(weight.detach(), fwd_dtype, st, W)
            if cached is not None and cached[0].shape == w_fp8.shape:
                # in place: a captured graph reads the weight cast at the addresses it was captured with
                cached[0].copy_(w_fp8)
                cached[1].copy_(
                    w_si.reshape(cached[1].shape)
                )  # current scaling gives shape (), a held scale (1,)
            else:
                # no transposed copy is kept (the backward transposes, as the current-scaling path
                # does): the cache costs the memory of the current-scaling path's quantized_weight_buffer, left empty here
                module._fp8_delayed_w = (w_fp8, w_si, None)
    w_fp8, w_si, w_t = module._fp8_delayed_w
    backend = getattr(cfg, "default_backend", None)
    from primus_turbo.pytorch.core.backend import BackendType

    default_backend = (backend or BackendType.HIPBLASLT).value
    out_dtype = torch.promote_types(x.dtype, weight.dtype)  # gemm_fp8's default
    return _DelayedFP8Linear.apply(
        x, weight, w_fp8, w_si, w_t, st, fwd_dtype, bwd_dtype, out_dtype, default_backend, fuse_pattern
    )
