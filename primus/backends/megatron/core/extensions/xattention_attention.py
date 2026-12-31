###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Attention on xAttention's kernels, for ``PrimusTurboAttention``.

``XAttentionOp`` is one attention layer's call into xAttention. It takes and returns
Megatron's SBHD tensors as they are (the kernels read and write that layout; ``layout="bshd"``
is for callers that hold batch-first tensors, diffusers for one), and runs in one of two
precisions:

``bf16``
    The model's 16-bit q/k/v (bf16, or fp16) go to ``mha_fwd`` / ``mha_bwd`` unchanged.

``fp8``
    Per-tensor FP8 (E4M3) inside a 16-bit model. Each call casts q, k and v to FP8 with a
    scale taken from their own maximum (Primus-Turbo's tensorwise cast); the forward kernel
    writes the 16-bit output directly. The backward quantizes the output and its gradient
    the same way and gets 16-bit dq/dk/dv back. The kernel's own
    intermediate, dS, needs a scale before its values are known; it follows the maximum the
    previous backward of this layer reported, with ``ds_headroom`` to spare. A dS above the
    FP8 range turns gradients into NaN, hence ``ds_guard``:

    * ``sync``: read the reported maximum after every backward and redo that backward with
      a fitting scale if it did not fit. One host/device synchronization per call. A
      maximum that is not finite (non-finite inputs) is counted and warned about once.
    * ``async``: no read in the backward (but for a layer's first). An overflow, or a dS
      that is not finite, is recorded on the device and raised by
      ``raise_on_ds_overflow()``, which the first guarded layer to run a forward after a
      backward calls: one host/device synchronization per forward pass (per microbatch
      with gradient accumulation) for all layers, on every rank. The gradients have been
      used by then, and with one microbatch per step the optimizer has applied them: the
      run has to go back to a checkpoint from before. The backwards after the last forward
      of a run are not checked.

Learned sinks (GPT-OSS): the kernels have no sink input, and none is needed. A sink adds one
logit ``sink[h]`` to every softmax row of head ``h``, so with ``lse`` the kernel's log-sum-exp
of a row and ``p = sigmoid(lse - sink[h])`` the share of the row's weight that is not on the
sink, the attention output is ``p * out``. The backward of that is the kernel's own backward
called with ``p * dout`` as the output gradient and the scaled output as ``out`` (it reads
``out`` only for the row sums ``sum(dout * out)``), plus
``dsink[h] = -sum over rows of (dout . out_scaled) * (1 - p)``.

Nothing here imports Megatron: the module also serves standalone benchmarks and tests.
"""

from __future__ import annotations

import math
import os
import sys
import time
import warnings
import weakref
from collections import defaultdict
from typing import Optional, Tuple

import torch

__all__ = [
    "XAttentionOp",
    "check_head_dims",
    "check_precision",
    "load_xattention",
    "raise_on_ds_overflow",
    "profile_report",
    "profile_reset",
]

FP8_MAX = 448.0  # largest finite E4M3 value
PRECISIONS = ("bf16", "fp8")
DS_GUARDS = ("sync", "async")
LAYOUTS = ("sbhd", "bshd")
MAX_HEAD_DIM = 128

# What xAttention's kernels cover on each GPU architecture (its include/interface/mha.h and kernel
# selectors): the precisions of this op and the head dims, None for any head dim up to MAX_HEAD_DIM.
# CDNA4 has kernels for FP8 q/k/v only. An architecture that is not listed is left to xAttention.
ARCH_SUPPORT = {
    "gfx950": (("fp8",), (64, 128)),  # CDNA4, MI355X
    "gfx1250": (("bf16", "fp8"), None),  # CDNA5, MI455X
}

# xAttention's core assembles and links a kernel on its first use with the ROCm LLVM tools at this path.
_ROCM_LLVM_BIN = "/opt/rocm/llvm/bin"

_xa = None


def _arch_support():
    """``(architecture, precisions, head dims)`` of the current GPU; the last two are None if it is not listed."""
    from primus.core.utils.gpu_arch import gfx_arch

    arch = gfx_arch()
    precisions, head_dims = ARCH_SUPPORT.get(arch, (None, None))
    return arch, precisions, head_dims


def check_precision(precision: str) -> None:
    """Raise unless ``precision`` is one of ``PRECISIONS`` and xAttention has its kernels for the current GPU."""
    if precision not in PRECISIONS:
        raise ValueError(f"xattention precision must be one of {PRECISIONS}, got {precision!r}")
    arch, precisions, _ = _arch_support()
    if precisions is not None and precision not in precisions:
        raise NotImplementedError(
            f"xAttention has no {precision} kernels for {arch}: the precision must be one of {precisions}"
        )


def check_head_dims(q_dim: int, k_dim: int, v_dim: int, precision: str) -> None:
    """Raise unless xAttention has a kernel for these q/k/v head dims on the current GPU."""
    if not (q_dim == k_dim == v_dim):
        raise NotImplementedError(
            f"xAttention takes one head dim for q, k and v, got {q_dim}/{k_dim}/{v_dim} "
            "(multi-latent attention is not supported)"
        )
    if not 0 < q_dim <= MAX_HEAD_DIM:
        raise NotImplementedError(f"xAttention supports head dims up to {MAX_HEAD_DIM}, got {q_dim}")
    arch, _, head_dims = _arch_support()
    if head_dims is not None and q_dim not in head_dims:
        raise NotImplementedError(f"xAttention supports head dims {head_dims} on {arch}, got {q_dim}")
    if precision == "fp8" and q_dim % 8:
        raise NotImplementedError(
            f"xAttention's fp8 backward needs a head dim that is a multiple of 8, got {q_dim}"
        )


def load_xattention():
    """The ``xattention`` Python module.

    ``XATTENTION_ROOT`` names an xAttention checkout built with ``-DBUILD_PYTHON_API=ON``
    (and ``-DGPU_ARCH`` for this GPU); its scratch and kernel-cache directories default to that
    build tree, as in the checkout's ``setup_env.sh``. Without the variable, ``xattention`` has
    to be importable already.
    """
    global _xa
    if _xa is not None:
        return _xa
    root = os.environ.get("XATTENTION_ROOT")
    if root:
        root = os.path.abspath(root)
        path = os.path.join(root, "python")
        if not os.path.isdir(path):
            raise ImportError(
                f"xAttention: XATTENTION_ROOT={root} is not an xAttention checkout (no python/ directory). "
                "BUILD_XATTENTION=1 builds one there, or clones it with XATTENTION_REPO and XATTENTION_REF"
            )
        for var, sub in (("XATT_TMP_DIR", "tmp"), ("XATT_KERNEL_DIR", "kernels")):
            os.environ.setdefault(var, os.path.join(root, "build", sub))
            try:
                os.makedirs(os.environ[var], exist_ok=True)
            except OSError as e:
                raise ImportError(
                    f"xAttention: cannot create {var}={os.environ[var]} ({e}); xAttention writes the "
                    f"kernels it builds there, so set {var} to a writable directory"
                ) from e
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        import xattention
    except ImportError as e:
        raise ImportError(
            "xAttention needs the xattention Python module: set XATTENTION_ROOT to an "
            "xAttention checkout built with -DBUILD_PYTHON_API=ON, or put its python/ "
            f"directory on PYTHONPATH ({e})"
        ) from e
    if not os.path.exists(os.path.join(_ROCM_LLVM_BIN, "clang++")):
        # e.g. an image whose ROCm SDK is pip-installed: `ln -s "$ROCM_PATH" /opt/rocm`
        warnings.warn(
            f"xAttention builds its kernels on first use with {_ROCM_LLVM_BIN}/clang++ and ld.lld, which are "
            "missing: unless the kernels were prebuilt (-DBUILD_KERNEL=AOT), the first attention call will fail",
            stacklevel=2,
        )
    _xa = xattention
    return _xa


# --------------------------------------------------------------------------------------
# Buffers the kernels write start on a page boundary. At Llama-3.1-8B's shape xAttention's
# bf16 forward returned garbage for part of one batch entry about once in 4000 calls when
# `out` or `lse` started off a 4 KiB boundary, and not once in 44000 calls when they started
# on one; where the inputs start made no difference. torch's allocator hands out
# 512-byte-aligned blocks, so a plain torch.empty() is not enough.
#
# This does not make the op reliable yet: the bf16 backward still returns garbage about
# once in 1500 calls with every buffer page-aligned (an open xAttention issue).
# --------------------------------------------------------------------------------------
_PAGE = 4096


def _page_aligned_empty(shape, dtype, device) -> torch.Tensor:
    """An uninitialized tensor whose first byte is on a 4 KiB boundary (a view into a slightly larger block)."""
    nbytes = math.prod(shape) * dtype.itemsize
    block = torch.empty(nbytes + _PAGE, device=device, dtype=torch.uint8)
    start = -block.data_ptr() % _PAGE
    return block[start : start + nbytes].view(dtype).view(shape)


# Scratch shared by every layer: calls are ordered on the stream and a call's scratch is
# dead when its kernels finish.
_workspaces: dict = {}


def _workspace(kind: str, nbytes: int, device) -> Optional[torch.Tensor]:
    if nbytes <= 0:
        return None
    key = (kind, str(device))
    buf = _workspaces.get(key)
    if buf is None or buf.numel() < nbytes:
        _workspaces[key] = buf = _page_aligned_empty((nbytes,), torch.uint8, device)
    return buf


# --------------------------------------------------------------------------------------
# Optional per-stage timing (PRIMUS_XATTENTION_PROFILE=1). Every stage is synchronized, so
# a profiled run is slower than a normal one; use it for the breakdown, not for the total.
# --------------------------------------------------------------------------------------
_PROFILE = os.environ.get("PRIMUS_XATTENTION_PROFILE", "0").lower() in ("1", "true", "yes")
_prof_ms: dict = defaultdict(float)
_prof_n: dict = defaultdict(int)


class _stage:
    __slots__ = ("name", "t0")

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        if _PROFILE:
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        if _PROFILE:
            torch.cuda.synchronize()
            _prof_ms[self.name] += (time.perf_counter() - self.t0) * 1e3
            _prof_n[self.name] += 1


# --------------------------------------------------------------------------------------
# Optional finiteness checks (PRIMUS_XATTENTION_DEBUG=1): every call's inputs and outputs are
# checked (one synchronization per check); the first bad call is saved to
# PRIMUS_XATTENTION_DEBUG_DIR for a standalone replay and raises.
# --------------------------------------------------------------------------------------
_DEBUG = os.environ.get("PRIMUS_XATTENTION_DEBUG", "0").lower() in ("1", "true", "yes")


def _debug_check(op, stage, inputs: dict, outputs: dict, meta: dict):
    def bad(t):
        return t.dtype.is_floating_point and not bool(
            torch.isfinite(t.float() if t.dtype == torch.float8_e4m3fn else t).all()
        )

    bad_in = [n for n, t in inputs.items() if t is not None and bad(t)]
    bad_out = [n for n, t in outputs.items() if t is not None and bad(t)]
    if not (bad_in or bad_out):
        return
    path = os.path.join(os.environ.get("PRIMUS_XATTENTION_DEBUG_DIR", "."), f"xattention_bad_{stage}.pt")
    torch.save(
        {
            "name": op.name,
            "stage": stage,
            "precision": op.precision,
            "meta": meta,
            "bad_inputs": bad_in,
            "bad_outputs": bad_out,
            "inputs": {n: t.detach().cpu() for n, t in inputs.items() if t is not None},
            "outputs": {n: t.detach().cpu() for n, t in outputs.items() if t is not None},
        },
        path,
    )
    raise RuntimeError(
        f"xAttention debug: {op.name} {stage} ({op.precision}): non-finite inputs {bad_in}, outputs {bad_out}; "
        f"meta {meta}; saved to {path}"
    )


def profile_reset():
    _prof_ms.clear()
    _prof_n.clear()


def profile_report() -> dict:
    """``{stage: (calls, total ms, ms per call)}`` since the last ``profile_reset()``."""
    return {k: (_prof_n[k], _prof_ms[k], _prof_ms[k] / max(_prof_n[k], 1)) for k in sorted(_prof_ms)}


# --------------------------------------------------------------------------------------
# dS overflow bookkeeping for ds_guard="async"
# --------------------------------------------------------------------------------------
_async_ops: weakref.WeakSet = weakref.WeakSet()  # the async-guarded ops that are alive


def raise_on_ds_overflow():
    """Raise if a backward of an ``async``-guarded layer ran with a dS that did not fit its scale or was not finite.

    One device read for all layers that ran a backward since the last call, none if there is no such
    layer. ``XAttentionOp`` calls it itself (see ``ds_guard`` in the module docstring); a caller that
    wants the last backwards of a run checked calls it once more at the end.
    """
    ops = [op for op in _async_ops if op._ds_overflow is not None]
    if not ops:
        return
    hit = torch.stack([op._ds_overflow for op in ops]).tolist()
    for op in ops:
        op._ds_overflow = None
    if any(hit):
        layers = sorted(op.name for op, h in zip(ops, hit) if h)
        raise RuntimeError(
            f"xAttention fp8 backward: dS exceeded the FP8 range or was not finite in {layers}; the gradients "
            "of that pass are not usable. Use xattention_fp8_ds_guard: sync or a larger "
            "xattention_fp8_ds_headroom."
        )


def _quantize_fp8(x: torch.Tensor, scale: Optional[torch.Tensor] = None):
    """``(x as E4M3, 1 / scale)`` with one per-tensor scale: ``448 / amax(x)`` unless given.

    Primus-Turbo's tensorwise cast: it scales in fp32 and saturates, in one kernel (two passes
    over ``x`` when it has to measure the maximum, one with a given scale). Writing this as
    ``(x * scale).to(fp8)`` in torch costs about three times as much with a device-side scale.
    """
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.ops.quantization import quantize_fp8

    return quantize_fp8(x, torch.float8_e4m3fn, ScalingGranularity.TENSORWISE, scale=scale)


def check_fp8_quantizer() -> None:
    """Refuse a Primus-Turbo whose ``quantize_fp8`` has no ``scale``, when the model is built."""
    import inspect

    from primus_turbo.pytorch.ops.quantization import quantize_fp8

    if "scale" not in inspect.signature(quantize_fp8).parameters:
        raise ImportError(
            "xAttention fp8 needs a Primus-Turbo whose quantize_fp8() takes `scale` "
            "(commit 0ea9ac64f, 2026-11-21, or later); the installed one does not. Rebuild it, "
            "e.g. with REBUILD_PRIMUS_TURBO=1 and PRIMUS_TURBO_REF"
        )


class XAttentionOp:
    """One attention layer on xAttention. Call it with q/k/v in ``layout``; returns the output in the same layout."""

    def __init__(
        self,
        precision: str = "bf16",
        ds_guard: str = "sync",
        ds_headroom: float = 8.0,
        name: str = "attention",
        layout: str = "sbhd",
    ):
        if layout not in LAYOUTS:
            raise ValueError(f"xattention layout must be one of {LAYOUTS}, got {layout!r}")
        check_precision(precision)
        if precision == "fp8":
            check_fp8_quantizer()
        if ds_guard not in DS_GUARDS:
            raise ValueError(f"xattention fp8 ds guard must be one of {DS_GUARDS}, got {ds_guard!r}")
        if not ds_headroom >= 1.0:
            raise ValueError(f"xattention fp8 ds headroom must be >= 1, got {ds_headroom}")
        self.precision = precision
        self.ds_guard = ds_guard
        self.ds_headroom = float(ds_headroom)
        self.name = name
        self.xa = load_xattention()
        self.sbhd = layout == "sbhd"
        self.layout = self.xa.MHADataLayout.SBHD if self.sbhd else self.xa.MHADataLayout.BSHD
        # fp8 state, created on first use (device known then)
        self._scale_ds: Optional[torch.Tensor] = None  # 0-dim fp32, on device
        self._ds_overflow: Optional[torch.Tensor] = None  # 0-dim bool, on device (async guard)
        self._amax_bufs = None
        self._consts = None
        self.ds_reruns = 0
        self.ds_nonfinite = 0
        if precision == "fp8" and ds_guard == "async":
            _async_ops.add(self)

    # ------------------------------------------------------------------ call
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: Optional[float] = None,
        causal: bool = True,
        window_size: Tuple[int, int] = (-1, -1),
        deterministic: bool = False,
        sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``sink``: learned sink logits, one per query head (fp32, shape ``(heads,)``), or None."""
        if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
            raise ValueError("xAttention expects 4-dimensional q/k/v (SBHD or BSHD)")
        if q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"xAttention attention needs bf16 or fp16 q/k/v, got {q.dtype}")
        # The fp8 path casts q, k and v one by one, so the kernels' own checks would not see these.
        for name, t in (("k", k), ("v", v)):
            if t.dtype != q.dtype or t.device != q.device:
                raise ValueError(
                    f"xAttention needs q, k and v of one dtype on one device, got q {q.dtype} on {q.device} "
                    f"and {name} {t.dtype} on {t.device}"
                )
        check_head_dims(q.shape[-1], k.shape[-1], v.shape[-1], self.precision)
        if k.shape != v.shape:
            raise ValueError(
                f"xAttention needs k and v of one shape, got {tuple(k.shape)} and {tuple(v.shape)}"
            )
        if self._seq_batch(q)[1] != self._seq_batch(k)[1]:
            raise ValueError(
                f"xAttention needs q and k/v of one batch size, got q {tuple(q.shape)} and k/v {tuple(k.shape)} "
                f"({'sbhd' if self.sbhd else 'bshd'})"
            )
        if q.shape[2] % k.shape[2]:
            raise ValueError(
                f"xAttention needs a number of query heads that is a multiple of the key/value heads, "
                f"got {q.shape[2]} and {k.shape[2]}"
            )
        if sink is not None and sink.shape != (q.shape[2],):
            raise ValueError(
                f"sink must have one value per query head ({q.shape[2]}), got shape {tuple(sink.shape)}"
            )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        if self._ds_overflow is not None:
            # async guard: this layer ran a backward since the last check, so a new pass begins here
            raise_on_ds_overflow()
        return _XAttentionFunction.apply(
            q,
            k,
            v,
            sink,
            self,
            float(softmax_scale),
            bool(causal),
            int(window_size[0]),
            int(window_size[1]),
            bool(deterministic),
        )

    def _seq_batch(self, q):
        """(sequence length, batch size) of a q/k/v tensor in this op's layout."""
        return (q.shape[0], q.shape[1]) if self.sbhd else (q.shape[1], q.shape[0])

    def _count_nonfinite_ds(self, amax_ds: float) -> None:
        """Count a backward whose dS maximum, read on the host, is not finite, and say so once per layer."""
        if math.isfinite(amax_ds):
            return
        self.ds_nonfinite += 1
        if self.ds_nonfinite == 1:
            warnings.warn(
                f"xAttention fp8 backward of {self.name}: dS is not finite (maximum {amax_ds}), so q/k/v, the "
                "output or its gradient were not finite; the gradients of this call are not usable",
                stacklevel=2,
            )

    # ------------------------------------------------------------------ fp8 conversions
    def _quantize_inputs(self, q, k, v):
        """FP8 q/k/v and the forward's scales
        ``[descale_q, descale_k, descale_v, scale_s, descale_s, scale_o]`` (the output is 16-bit and unscaled).
        """
        q8, inv_q = _quantize_fp8(q)
        k8, inv_k = _quantize_fp8(k)
        v8, inv_v = _quantize_fp8(v)
        c = self._consts
        return (
            q8,
            k8,
            v8,
            torch.stack((inv_q.reshape(()), inv_k.reshape(()), inv_v.reshape(()), c[0], c[1], c[2])),
        )

    def _quantize_grad(self, out, dout, fwd_scales):
        """FP8 out and dout, and the backward's first seven scales
        ``[descale_q, descale_k, descale_v, descale_o, descale_do, scale_s, descale_s]`` as 0-dim tensors."""
        inv_q, inv_k, inv_v = fwd_scales[0], fwd_scales[1], fwd_scales[2]
        # out is a convex combination of rows of v, so v's scale fits it: no pass for its maximum
        out8, inv_o = _quantize_fp8(out, inv_v.reciprocal().reshape(1))
        dout8, inv_do = _quantize_fp8(dout)
        c = self._consts
        return out8, dout8, (inv_q, inv_k, inv_v, inv_o.reshape(()), inv_do.reshape(()), c[0], c[1])

    # ------------------------------------------------------------------ forward
    def _forward(self, q, k, v, softmax_scale, causal, wl, wr):
        xa, L = self.xa, self.layout
        (S, B), HQ = self._seq_batch(q), q.shape[2]
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out = _page_aligned_empty(q.shape, q.dtype, q.device)
        lse = _page_aligned_empty((B, HQ, S), torch.float32, q.device)
        ws = _workspace("fwd", xa.get_mha_fwd_workspace_size(B, HQ, S), q.device)
        if self.precision == "bf16":
            with _stage("fwd.kernel"):
                xa.mha_fwd(q, k, v, out, lse, softmax_scale, causal, False, L, L, wl, wr, workspace=ws)
            if _DEBUG:
                _debug_check(
                    self,
                    "fwd",
                    dict(q=q, k=k, v=v),
                    dict(out=out, lse=lse),
                    dict(softmax_scale=softmax_scale, causal=causal, wl=wl, wr=wr),
                )
            return out, lse, (q, k, v, None)

        if self._consts is None:
            # built once: a host-to-device copy synchronizes the stream
            # six one-element maxima the kernels write: a page each
            pages = _page_aligned_empty((6, _PAGE // 4), torch.float32, q.device).zero_()
            self._amax_bufs = [pages[i, :1] for i in range(6)]
            self._consts = torch.tensor(
                [FP8_MAX, 1.0 / FP8_MAX, 1.0], device=q.device, dtype=torch.float32
            ).unbind()
        with _stage("fwd.quantize"):
            q8, k8, v8, fwd_scales = self._quantize_inputs(q, k, v)
        am = self._amax_bufs
        with _stage("fwd.kernel"):
            xa.mha_fwd_quant(
                q8,
                k8,
                v8,
                fwd_scales,
                out,
                lse,
                am[0],
                am[1],
                softmax_scale,
                causal,
                False,
                L,
                L,
                wl,
                wr,
                workspace=ws,
            )
        if _DEBUG:
            _debug_check(
                self,
                "fwd",
                dict(q=q, k=k, v=v, q8=q8, k8=k8, v8=v8, fwd_scales=fwd_scales),
                dict(out=out, lse=lse, amax_s=am[0], amax_o=am[1]),
                dict(softmax_scale=softmax_scale, causal=causal, wl=wl, wr=wr),
            )
        return out, lse, (q8, k8, v8, fwd_scales)

    # ------------------------------------------------------------------ backward
    def _backward(self, dout, saved, out, lse, softmax_scale, causal, wl, wr, deterministic):
        xa, L = self.xa, self.layout
        q, k, v, fwd_scales = saved
        (S, B), HQ, D = self._seq_batch(q), q.shape[2], q.shape[3]
        (SK, _), HKV = self._seq_batch(k), k.shape[2]
        dout = dout.contiguous()
        dq = _page_aligned_empty(q.shape, out.dtype, q.device)
        dk = _page_aligned_empty(k.shape, out.dtype, q.device)
        dv = _page_aligned_empty(v.shape, out.dtype, q.device)
        ws = _workspace("bwd", xa.get_mha_bwd_workspace_size(B, HQ, HKV, S, SK, D), q.device)
        if self.precision == "bf16":
            with _stage("bwd.kernel"):
                xa.mha_bwd(
                    dout,
                    q,
                    k,
                    v,
                    out,
                    lse,
                    dq,
                    dk,
                    dv,
                    None,
                    0.0,
                    softmax_scale,
                    causal,
                    wl,
                    wr,
                    0.0,
                    deterministic,
                    L,
                    L,
                    workspace=ws,
                )
            if _DEBUG:
                _debug_check(
                    self,
                    "bwd",
                    dict(dout=dout, q=q, k=k, v=v, out=out, lse=lse),
                    dict(dq=dq, dk=dk, dv=dv),
                    dict(softmax_scale=softmax_scale, causal=causal, wl=wl, wr=wr),
                )
            return dq, dk, dv

        am, one = self._amax_bufs, self._consts[2]
        amax_ds = am[5][0]  # written by every backward launch, whatever scale it ran with
        with _stage("bwd.quantize"):
            out8, dout8, head = self._quantize_grad(out, dout, fwd_scales)

        def launch(scale_ds):
            # head + [scale_ds, descale_ds, scale_dq, scale_dk, scale_dv]; dq/dk/dv are 16-bit and unscaled
            bwd_scales = torch.stack((*head, scale_ds, scale_ds.reciprocal(), one, one, one))
            xa.mha_bwd_quant(
                dout8,
                q,
                k,
                v,
                out8,
                lse,
                bwd_scales,
                dq,
                dk,
                dv,
                am[2],
                am[3],
                am[4],
                am[5],
                None,
                0.0,
                softmax_scale,
                causal,
                wl,
                wr,
                0.0,
                deterministic,
                L,
                L,
                workspace=ws,
            )

        def fitted():
            return (FP8_MAX / self.ds_headroom) / amax_ds.clamp_min(1e-30)

        with _stage("bwd.kernel"):
            probed = self._scale_ds is None
            if probed:
                # This layer has no scale yet: one pass with scale 1 only to learn amax_ds, and one host
                # read of it (in a layer's first backward alone, whatever the guard).
                launch(one)
                first = amax_ds.item()
                if first > 0 and math.isfinite(first):
                    self._scale_ds = fitted()
                    probed = False
            used = one if probed else self._scale_ds
            if not probed:
                launch(used)
        if probed:
            # Nothing to fit a scale to. For a zero dS (56 / 1e-30 would overflow on the next backward)
            # the pass with scale 1 is exact; a non-finite one comes from non-finite inputs, which no
            # scale repairs. That pass stands, and the next backward looks again.
            self._count_nonfinite_ds(first)
        else:
            with _stage("bwd.ds_scale"):
                # NaN and inf are not overflows: a rerun with another scale does not make them finite
                finite = torch.isfinite(amax_ds)
                overflow = finite & (amax_ds * used > FP8_MAX)
                if self.ds_guard == "sync":
                    seen, did_overflow = torch.stack((amax_ds, overflow.float())).tolist()
                    self._count_nonfinite_ds(seen)
                    if did_overflow:
                        self.ds_reruns += 1
                        used = fitted()
                        launch(used)
                else:
                    unusable = overflow | ~finite
                    self._ds_overflow = (
                        unusable if self._ds_overflow is None else self._ds_overflow | unusable
                    )
                # the next backward's scale follows this one's dS; a zero or non-finite dS keeps the scale
                self._scale_ds = torch.where(finite & (amax_ds > 0), fitted(), used)
        if _DEBUG:
            _debug_check(
                self,
                "bwd",
                dict(
                    dout=dout,
                    q8=q,
                    k8=k,
                    v8=v,
                    out=out,
                    lse=lse,
                    out8=out8,
                    dout8=dout8,
                    head=torch.stack(head),
                    scale_ds_used=used.reshape(1),
                ),
                dict(dq=dq, dk=dk, dv=dv, amax_ds=am[5], amax_dq=am[2], amax_dk=am[3], amax_dv=am[4]),
                dict(softmax_scale=softmax_scale, causal=causal, wl=wl, wr=wr, ds_reruns=self.ds_reruns),
            )
        return dq, dk, dv


def _not_on_sink(lse: torch.Tensor, sink: torch.Tensor, sbhd: bool) -> torch.Tensor:
    """Share of each softmax row's weight that is not on the sink, fp32, shaped to multiply q-shaped tensors:
    (S, B, H, 1) or (B, S, H, 1). ``lse`` is (B, H, S)."""
    p = torch.sigmoid(lse - sink.float().view(1, -1, 1))
    return (p.permute(2, 0, 1) if sbhd else p.permute(0, 2, 1)).unsqueeze(-1)


class _XAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, op, softmax_scale, causal, wl, wr, deterministic):
        need_grad = any(ctx.needs_input_grad[:4])
        out, lse, saved = op._forward(q, k, v, softmax_scale, causal, wl, wr)
        if sink is not None:
            with _stage("fwd.sink"):
                torch.mul(out, _not_on_sink(lse, sink, op.sbhd), out=out)
        if need_grad:
            ctx.op = op
            ctx.args = (softmax_scale, causal, wl, wr, deterministic)
            ctx.has_scales = saved[3] is not None
            ctx.has_sink = sink is not None
            tensors = saved if ctx.has_scales else saved[:3]
            ctx.save_for_backward(*tensors, out, lse, *((sink,) if ctx.has_sink else ()))
        return out

    @staticmethod
    def backward(ctx, dout):
        t = ctx.saved_tensors
        n = 4 if ctx.has_scales else 3
        saved = t[:4] if ctx.has_scales else (*t[:3], None)
        out, lse = t[n], t[n + 1]
        dsink = None
        if ctx.has_sink:
            sink = t[n + 2]
            with _stage("bwd.sink"):
                p = _not_on_sink(lse, sink, ctx.op.sbhd)
                if ctx.needs_input_grad[3]:
                    # row sums of dout * out in fp32, as one product and one reduction; einsum runs
                    # this as a batched matrix product, 13 ms instead of 1 at GPT-OSS's shape
                    row = dout.float().mul_(out).sum(-1)
                    dsink = -(row * (1.0 - p.squeeze(-1))).sum(dim=(0, 1)).to(sink.dtype)
                dout = torch.mul(dout, p).to(dout.dtype)
        dq, dk, dv = ctx.op._backward(dout, saved, out, lse, *ctx.args)
        return dq, dk, dv, dsink, None, None, None, None, None, None
