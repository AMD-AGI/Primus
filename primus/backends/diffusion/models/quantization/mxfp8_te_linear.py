###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""MXFP8 FLUX block Linears on NVIDIA Transformer Engine (GB300 reference arm of the MXFP8 study).

FLUX_TE_MXFP8=1 is the CUDA counterpart of FLUX_MXFP8=1 (mxfp8_turbo_linear.py, Primus-Turbo dsv4up on gfx1250):
the same 228 block Linears (registrations/flux.py: _flux_block_kind) are re-classed (no new parameters, no RNG use)
to ``TEMXFP8Linear``. All three passes run as TE MXFP8 GEMMs (cuBLASLt block-scaled FP8 on sm_100/sm_103):
    fwd    Y  = X  @ W^T   general_gemm(W_q,  X_q,  layout="TN")   X, W rowwise    (blocks of 32 along K)
    dgrad  dX = dY @ W     general_gemm(W_q,  dY_q, layout="NN")   W columnwise, dY rowwise (blocks along N)
    wgrad  dW = dY^T @ X   general_gemm(X_q,  dY_q, layout="NT")   X, dY columnwise (blocks along M)
Every operand is E4M3 with one E8M0 scale per 32 elements (MXFP8Quantizer, kFloat8E4M3, rowwise + columnwise), the
same element format for gradients as the MI455X recipe (Turbo Float8QuantConfig format=E4M3, MX_BLOCKWISE, block 32,
E8M0) and as TE's MXFP8BlockScaling default (fp8_format=E4M3). The quantize + GEMM calls are those of NVIDIA's MLPerf
v6.1 FLUX implementation (flat/fp8_ops.py: fp8_linear_fwd / fp8_linear_bwd), without its weight cache, fused bias
epilogue or fused bgrad, so that the math matches the Turbo arm:
  * bias added in BF16 after the GEMM (outside this op; autograd gives the BF16 bias gradient), as in TurboMXFP8Linear;
  * the GEMM output is BF16 (FP32 accumulate in cuBLASLt);
  * W is quantized from the FSDP2-gathered BF16 weight on every call (no pointer-keyed cache: FSDP2 reuses buffers).

Census (numbug_flux.check_te_step): with LOG["on"], every GEMM appends one record (pass, M, N, K, operand formats,
scaling mode, backend "te_mxfp8"); a step must have exactly n_mx x GA records of each pass and no other FP8 GEMMs.
TE needs every GEMM dim % 32 == 0 (FLUX.1 block shapes at 256^2: M = 256 B or 512 B, N, K in {3072, 9216, 12288,
15360, 21504}); checked per call.
"""
from __future__ import annotations

import os

import torch

LOG = {"on": False, "calls": []}
_STATS = {"calls": 0}
_Q = {}


def enabled() -> bool:
    return os.environ.get("FLUX_TE_MXFP8", "0") == "1"


def _quantizers():
    if not _Q:
        import transformer_engine.pytorch.cpp_extensions as tex
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        for k in ("fwd", "bwd"):
            q = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
            if hasattr(q, "optimize_for_gemm"):
                q.optimize_for_gemm = True  # swizzled scales for cuBLASLt (layout only; values unchanged)
            _Q[k] = q
        _Q["tex"] = tex
    return _Q


def _quantize(t: torch.Tensor, which: str):
    q = _quantizers()
    if not t.is_contiguous():
        t = t.contiguous()
    return q["tex"].quantize(t, q[which])


def _gemm(a, b, layout: str):
    from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm

    out = general_gemm(a, b, out_dtype=torch.bfloat16, layout=layout)
    return out[0]


def _desc(qt) -> str:
    tex = _quantizers()["tex"]
    d = getattr(qt, "_fp8_dtype", None)
    fmt = {tex.DType.kFloat8E4M3: "E4M3", tex.DType.kFloat8E5M2: "E5M2"}.get(d, str(d))
    return f"{type(qt).__name__}:{fmt}"


def _log(kind: str, m: int, n: int, k: int, a, b) -> None:
    _STATS["calls"] += 1
    if LOG["on"]:
        LOG["calls"].append(dict(kind="dense", type=kind, M=m, N=n, K=k, A=_desc(a), B=_desc(b), backend="te_mxfp8"))


def check_env() -> None:
    errs = []
    if os.environ.get("FLUX_MXFP8", "0") == "1":
        errs.append("FLUX_MXFP8=0 (Turbo MXFP8 and TE MXFP8 are exclusive)")
    if os.environ.get("FLUX_FP4_PASSES", "off") not in ("", "off"):
        errs.append("FLUX_FP4_PASSES unset/off")
    if os.environ.get("FLUX_MXFP8_MOD", "bf16") != "bf16":
        errs.append("FLUX_MXFP8_MOD=bf16 (modulation Linears stay BF16 on the TE path)")
    if errs:
        raise RuntimeError("FLUX_TE_MXFP8=1 needs: " + "; ".join(errs))
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("FLUX_TE_MXFP8=1 needs a CUDA build of PyTorch")
    import transformer_engine.pytorch as te

    ok = te.is_mxfp8_available() if hasattr(te, "is_mxfp8_available") else None
    if isinstance(ok, tuple):
        ok = ok[0]
    if ok is False:
        raise RuntimeError("FLUX_TE_MXFP8=1: Transformer Engine reports MXFP8 unavailable on this GPU")


def _check_dims(m: int, n: int, k: int) -> None:
    if m % 32 or n % 32 or k % 32:
        raise RuntimeError(f"FLUX TE MXFP8: GEMM {m}x{n}x{k} has a dim not divisible by 32")


class _TEMXFP8MatMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, k = x2.shape
        n = w.shape[0]
        _check_dims(m, n, k)
        xq = _quantize(x2, "fwd")
        wq = _quantize(w, "fwd")
        y = _gemm(wq, xq, "TN")  # x @ w^T
        _log("fwd", m, n, k, xq, wq)
        ctx.xq, ctx.wq = xq, wq  # quantized tensors (TE QuantizedTensor) kept for dgrad / wgrad
        ctx.shape = (m, n, k)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        m, n, k = ctx.shape
        xq, wq = ctx.xq, ctx.wq
        ctx.xq = ctx.wq = None
        gq = _quantize(gy, "bwd")
        dx = _gemm(wq, gq, "NN")  # gy @ w     : [M, K]
        _log("dgrad", m, k, n, gq, wq)
        dw = _gemm(xq, gq, "NT")  # gy^T @ x   : [N, K]
        _log("wgrad", n, k, m, gq, xq)
        return dx, dw


def te_mxfp8_matmul(x2: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y = x2 @ w^T with MXFP8 fwd / dgrad / wgrad on TE (x2 [M, K] BF16, w [N, K] BF16; y BF16)."""
    return _TEMXFP8MatMul.apply(x2, w)


class TEMXFP8Linear(torch.nn.Linear):
    """nn.Linear whose matmul runs as TE MXFP8 GEMMs (fwd / dgrad / wgrad); bias added in BF16 after the GEMM.
    Created by re-classing an existing nn.Linear (no new parameters, no RNG use)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from primus.backends.diffusion.models.quantization import mxfp8_turbo_linear as M  # CAPTURE (layer check)

        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if x2.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
            raise RuntimeError(
                f"TEMXFP8Linear expects BF16 input / weight (FSDP2 param_dtype bf16), got {x2.dtype} / {self.weight.dtype}"
            )
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        y = te_mxfp8_matmul(x2, self.weight)
        kind = getattr(self, "_nb_kind", None)
        if M.CAPTURE_ON[0] and kind is not None and kind not in M.CAPTURE and y.requires_grad:
            rec = M.CAPTURE[kind] = {"x": x2.detach().clone(), "w": self.weight.detach().clone()}
            y.register_hook(lambda g, rec=rec: rec.__setitem__("gy", g.detach().clone()))
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*lead, self.out_features)


def convert_flux_to_te_mxfp8(dit: torch.nn.Module, block_kind) -> list[str]:
    """Re-class the FLUX block Linears (block_kind(module, fqn) is not None) as TEMXFP8Linear; checks the count."""
    from primus.backends.diffusion.models.quantization.mxfp8_turbo_linear import _kind_name

    check_env()
    n_double, n_single = len(dit.double_blocks), len(dit.single_blocks)
    done = []
    for fqn, m in list(dit.named_modules()):
        if block_kind(m, fqn) is not None:
            m.__class__ = TEMXFP8Linear
            m._nb_kind = _kind_name(fqn)
            done.append(fqn)
    if len(done) != n_double * 8 + n_single * 2:
        raise RuntimeError(f"FLUX TE MXFP8 converted {len(done)} block Linears; expected {n_double * 8 + n_single * 2}")
    return done
