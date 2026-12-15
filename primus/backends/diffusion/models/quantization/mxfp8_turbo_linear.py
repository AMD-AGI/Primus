###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""MXFP8 (OCP MX: E4M3 elements, one E8M0 scale per 32) FLUX block Linears on Primus-Turbo, for gfx1250 (MI455X).

FLUX_MXFP8=1 swaps the 228 FLUX.1 block Linears (19 double blocks x 8: img/txt qkv, proj, mlp.0, mlp.2;
38 single blocks x 2: linear1, linear2) -- the same selection as the MLPerf FP8 / MXFP4 recipes
(registrations/flux.py: _flux_block_kind) -- for ``TurboMXFP8Linear``. All three passes (fwd, dgrad, wgrad) of every
swapped Linear run as MXFP8 GEMMs through ``primus_turbo.pytorch.ops.gemm_fp8`` (MX_BLOCKWISE, E4M3, block 32,
E8M0), i.e. the dsv4up Gluon GEMM on gfx1250 (ops/gemm_mxfp8_gfx1250.py). That is the path the sign schemes
instrument (NUMBUG_SCHEME=plain|s1|s2|s3, NUMBUG_S3_FUSED=1), so Scheme 3 reaches every quantized GEMM of the model.

The dsv4up kernel needs M, N % 256 and K % 512 with K >= 1024 in all three passes. FLUX.1 block shapes at 256^2
(256 image + 256 text tokens per sample) with B samples per micro-batch:
    double  qkv  M=256B N=9216  K=3072 | proj M=256B 3072x3072 | mlp.0 3072->12288 | mlp.2 12288->3072
    single  linear1 M=512B 3072->21504 | linear2 15360->3072
so every pass is on dsv4up unpadded when 256B % 512 == 0 and 256B >= 1024, i.e. B even and B >= 4.
``_check_tokens`` raises otherwise (the generic MX path is hipBLASLt, which the sign schemes do not
cover).

Bias: added in BF16 after the GEMM (the BF16 arm's F.linear fuses it into the GEMM epilogue instead).

Modulation (adaLN) Linears: M = batch (one row per sample), off the dsv4up shapes. The MLPerf recipes keep them in BF16,
which is the default here (FLUX_MXFP8_MOD=bf16). FLUX_MXFP8_MOD=pad quantizes them too, with the rows zero-padded to
FLUX_MXFP8_MOD_ROWS (1024) (exact: the padded rows are zero in X, so they add zero to the
wgrad sum and their output / dgrad rows are dropped). That is an extension beyond the MLPerf recipe, off by default.

Environment the Turbo path needs (checked in ``check_env``):
    PRIMUS_TURBO_FP8_BLOCK_KERNEL=dsv4up  PRIMUS_TURBO_FP8_PAD=1  PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0
    PRIMUS_TURBO_MXFP8_WCACHE unset/0 and PRIMUS_TURBO_FP8_WCACHE=0 (FSDP2 re-gathers the weight into reused buffers;
    pointer-keyed weight caches are unsafe there)
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_CONFIG = None
_STATS = {"calls": 0}
# Layer check (numbug_flux, NUMBUG_LAYERCHECK=1): on the armed step, the first call of each Linear kind stores its
# input X, weight W and (via a tensor hook) output gradient dY, for an offline MXFP8 vs BF16 vs FP64 comparison.
CAPTURE = {}
CAPTURE_ON = [False]


def enabled() -> bool:
    return os.environ.get("FLUX_MXFP8", "0") == "1"


def mod_mode() -> str:
    m = os.environ.get("FLUX_MXFP8_MOD", "bf16").strip().lower()
    if m not in ("bf16", "pad"):
        raise ValueError(f"FLUX_MXFP8_MOD={m!r}; expected bf16 or pad")
    return m


def _config():
    global _CONFIG
    if _CONFIG is None:
        from primus_turbo.pytorch.core.low_precision import (
            Float8QuantConfig,
            Format,
            ScaleDtype,
            ScalingGranularity,
        )

        _CONFIG = Float8QuantConfig(
            granularity=ScalingGranularity.MX_BLOCKWISE,
            format=Format.E4M3,
            block_size=32,
            scale_dtype=ScaleDtype.E8M0,
        )
    return _CONFIG


def check_env() -> None:
    errs = []
    if os.environ.get("PRIMUS_TURBO_FP8_BLOCK_KERNEL") != "dsv4up":
        errs.append("PRIMUS_TURBO_FP8_BLOCK_KERNEL=dsv4up")
    if os.environ.get("PRIMUS_TURBO_FP8_PAD") != "1":
        errs.append("PRIMUS_TURBO_FP8_PAD=1")
    if os.environ.get("PRIMUS_TURBO_MXFP8_WGRAD_FUSE") != "0":
        errs.append("PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0")
    if os.environ.get("PRIMUS_TURBO_MXFP8_WCACHE", "0") not in ("", "0"):
        errs.append("PRIMUS_TURBO_MXFP8_WCACHE=0 (pointer-keyed cache, unsafe under FSDP2)")
    if os.environ.get("PRIMUS_TURBO_FP8_WCACHE", "0") not in ("", "0"):
        errs.append("PRIMUS_TURBO_FP8_WCACHE=0")
    if os.environ.get("FLUX_FP4_PASSES", "off") not in ("", "off"):
        errs.append("FLUX_FP4_PASSES unset/off (MXFP4 and MXFP8 are exclusive)")
    if errs:
        raise RuntimeError("FLUX_MXFP8=1 needs: " + "; ".join(errs))
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
    from primus_turbo.pytorch.ops import gemm_mxfp8_gfx1250 as mxg

    if not g.enabled():
        raise RuntimeError("FLUX_MXFP8=1: the dsv4up Gluon GEMM is not available (Triton 3.9 / gfx1250 needed)")
    if not mxg.enabled():
        raise RuntimeError("FLUX_MXFP8=1: primus_turbo gemm_mxfp8_gfx1250 is disabled")
    # The study runs the MX quantizer with the OCP MX exponent rule (PRIMUS_TURBO_MXQ_AMAX_FLOOR=0) instead of the
    # default 1e-4 block-amax floor, since FLUX gradients have many 32-blocks with amax well below 1e-4.
    from primus_turbo.gluon.quantization import quant_mxfp8_dual_kernel as mxq

    floor = getattr(mxq, "_FLOOR", None)
    if floor is None:
        raise RuntimeError(f"FLUX_MXFP8=1: {mxq.__file__} has no PRIMUS_TURBO_MXQ_AMAX_FLOOR switch (unpatched Turbo); "
                           "use the FLUX Turbo copy (branch flux-mxq-floor)")
    if floor != 0 and os.environ.get("FLUX_MXFP8_ALLOW_G90_FLOOR", "0") != "1":
        raise RuntimeError("FLUX_MXFP8=1 needs PRIMUS_TURBO_MXQ_AMAX_FLOOR=0 (set FLUX_MXFP8_ALLOW_G90_FLOOR=1 to run "
                           "with the 1e-4 amax floor on purpose)")


def _check_tokens(m: int, n: int, k: int, where: str) -> None:
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_gluon_gfx1250_impl import shape_supported

    if os.environ.get("NUMBUG_ALLOW_GENERIC_MX", "0") == "1":
        return
    if not (shape_supported(m, n, k) and shape_supported(m, k, n) and shape_supported(n, k, m)):
        raise RuntimeError(
            f"FLUX MXFP8 {where}: GEMM {m}x{n}x{k} is off the dsv4up path in some pass "
            "(need M, N % 256, K % 512, K >= 1024 in fwd / dgrad / wgrad); use an even micro-batch >= 4"
        )


class TurboMXFP8Linear(torch.nn.Linear):
    """nn.Linear whose matmul runs as an MXFP8 GEMM (fwd / dgrad / wgrad) on Primus-Turbo; bias added in BF16.
    Created by re-classing an existing nn.Linear (no new parameters, no RNG use)."""

    pad_rows: int = 0  # > 0: zero-pad the token dim to this many rows (modulation Linears, M = batch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from primus_turbo.pytorch.ops.gemm_fp8 import gemm_fp8

        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if x2.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
            raise RuntimeError(
                f"TurboMXFP8Linear expects BF16 input / weight (FSDP2 param_dtype bf16), got {x2.dtype} / {self.weight.dtype}"
            )
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        m = x2.shape[0]
        if self.pad_rows:
            mp = max(self.pad_rows, (m + 255) // 256 * 256)
            if mp != m:
                x2 = F.pad(x2, (0, 0, 0, mp - m))
        _check_tokens(x2.shape[0], self.out_features, self.in_features, type(self).__name__)
        y = gemm_fp8(x2, self.weight, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=_config())
        kind = getattr(self, "_nb_kind", None)
        if CAPTURE_ON[0] and kind is not None and kind not in CAPTURE and y.requires_grad and not self.pad_rows:
            rec = CAPTURE[kind] = {"x": x2.detach().clone(), "w": self.weight.detach().clone()}
            y.register_hook(lambda g, rec=rec: rec.__setitem__("gy", g.detach().clone()))
        if y.shape[0] != m:
            y = y[:m]
        if self.bias is not None:
            y = y + self.bias
        _STATS["calls"] += 1
        return y.reshape(*lead, self.out_features)


def _kind_name(fqn: str) -> str:
    p = fqn.split(".", 2)
    if p[0] == "single_blocks":
        return {"linear1": "sgl_lin1", "linear2": "sgl_lin2"}[p[2]]
    side, rest = p[2].split("_", 1)  # img_attn.qkv / txt_mlp.0 ...
    return side + "_" + {"attn.qkv": "qkv", "attn.proj": "proj", "mlp.0": "fc1", "mlp.2": "fc2"}[rest]


def _is_mod(fqn: str, module: torch.nn.Module) -> bool:
    if type(module) is not torch.nn.Linear:
        return False
    parts = fqn.split(".")
    return (
        len(parts) == 4
        and parts[0] in ("double_blocks", "single_blocks")
        and parts[2] in ("img_mod", "txt_mod", "modulation")
        and parts[3] == "lin"
    )


def convert_flux_to_mxfp8(dit: torch.nn.Module, block_kind) -> list[str]:
    """Re-class the FLUX block Linears (block_kind(module, fqn) is not None) and, with FLUX_MXFP8_MOD=pad, the
    modulation Linears as TurboMXFP8Linear. Returns the converted FQNs; checks the expected counts."""
    check_env()
    n_double, n_single = len(dit.double_blocks), len(dit.single_blocks)
    mod = mod_mode()
    pad_rows = int(os.environ.get("FLUX_MXFP8_MOD_ROWS", "1024"))
    done, mods = [], []
    for fqn, m in list(dit.named_modules()):
        if block_kind(m, fqn) is not None:
            m.__class__ = TurboMXFP8Linear
            m._nb_kind = _kind_name(fqn)
            done.append(fqn)
        elif mod == "pad" and _is_mod(fqn, m):
            m.__class__ = TurboMXFP8Linear
            m.pad_rows = pad_rows
            mods.append(fqn)
    if len(done) != n_double * 8 + n_single * 2:
        raise RuntimeError(f"FLUX MXFP8 converted {len(done)} block Linears; expected {n_double * 8 + n_single * 2}")
    if mod == "pad" and len(mods) != n_double * 2 + n_single:
        raise RuntimeError(f"FLUX MXFP8 converted {len(mods)} modulation Linears; expected {n_double * 2 + n_single}")
    return done + mods
