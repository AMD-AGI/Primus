###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Per-kernel numeric census of one FLUX training step (NUMBUG_CENSUS_STEP=<step>, rank 0; via numbug_flux).

Every compute call of the armed step (forward, backward, grad clip, optimizer) is checked against an FP64 reference
computed from the exact input tensors of that call:
  * aten ops (TorchDispatchMode): BF16 GEMMs (mm / addmm / bmm), SDPA attention fwd / bwd, norms, activations,
    reductions, element-wise ops, dtype casts, foreach / fused optimizer ops (per tensor of the list) -- the op is
    re-run on FP64 copies of its inputs (mutated inputs snapshotted first); attention by an explicit FP64 softmax
    reference (forward, and the analytic backward from the same Q / K / V / dO);
  * Primus-Turbo MXFP8 (MI455X, FLUX_MXFP8=1): every dsv4up GEMM call (gemm_nt: fwd / dgrad / wgrad of all 228 block
    Linears, any sign scheme) vs the FP64 product of the FP8 operands it was given, dequantized exactly (GEMM
    accumulation only); every mx_quant_dual call vs the OCP reference quantizer (codes / E8M0 scales, value error);
  * TE MXFP8 (GB300, FLUX_TE_MXFP8=1): every general_gemm call vs the FP64 product of the OCP-reference dequantized
    BF16 sources of its operands, every quantize call vs the OCP reference (dequantized values);
  * Primus-Turbo FP8 attention (FLUX_ATTN_FP8=1): every flux_fp8::attn_fwd / attn_bwd call, per product (QK, PV,
    [Psum], dP, dV, dK, dQ), by primus_turbo.triton.attention.flux_attn_fp8_probe: a sub-problem (batch 0, the first
    heads, full sequence: the training call's tile keys) replayed from the call's exact e4m3 operands and scales with
    the kernels' product dump; value - RN_fp32(fp64 ref of the same operands) per product, sigma-tile clustered z,
    the plain replay as the positive control, Scheme 4 kappa from forced sigma +1 / -1 replays, and a bit-exact repro
    gate vs the training call's outputs. Records -> census_attn_step<N>.jsonl, summary "attn" in census_step<N>.json
    (per-call scheme census vs the GEMM scheme, pooled z per product, errors; NUMBUG_ATTN_PROBE_STRICT=1 raises).
Pure data movement (views, copies, cat, index, collectives, fills) is counted, not checked.

Gain checks (numbug_gain.py, NUMBUG_CENSUS_GAIN=1, the default): M1 the end-to-end gain of every FP8 op (Turbo
MXFP8 gemm_nt, FP8 attention O / dQ / dK / dV) vs the FP64 product of its BF16 inputs, split into the operand casts,
the in-kernel casts and the accumulation; M2 the cast health of every FP8 cast site; M3 the attention invariants
(normalizer, softmax-gradient identity, key-shift invariance); BF16 aten GEMMs / SDPA give the calibration.
Records -> census_gain_step<N>.jsonl, summary "gain" in census_step<N>.json.

Per call: rel_rms = rms(out - ref) / rms(ref); z = signed mean error / its standard error over the output elements,
and z_blk over 64 contiguous blocks (block means as samples: robust to correlated errors); z_mag = the same for
sign(ref) * (out - ref) (error sign relative to the reference's sign); frac_half = fraction of elements within 0.5 ulp of the output
dtype (correctly rounded); max_ulp. Large GEMMs are checked on NUMBUG_CENSUS_ROWS evenly strided rows (default 2048).
GEMMs (Turbo gemm_nt, aten mm / addmm) also get z_tile / z_rn_tile: the total error / the error beyond correct
rounding with the standard error clustered on the Scheme 4 sigma tile (NUMBUG_CENSUS_TILE, default the 256 x 256
dsv4up program tile), z_rn_2way (rows x columns clustered) and n_tiles.

Output ($NUMBUG_OUT): census_calls_step<N>.jsonl (one record per checked call), census_step<N>.json (summary per op
type with the worst calls, flags |z_blk| > 4 or rel_rms > 10 x the output dtype's rounding floor (BF16 1.7e-3), op
counts, unchecked / failed ops). Read-only on the training math: references run on copies; no RNG use.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from primus.backends.diffusion import numbug_gain as _ng

# NUMBUG_CENSUS_STEP: one step or a comma list (e.g. 1000,4000,7000,10000); every listed step gets its own census
# (census_*_step<N> files, state reset per step). STEP = the first listed step (NUMBUG_CENSUS_PROFILE profiles STEP - 1).
STEPS = sorted({int(x) for x in os.environ.get("NUMBUG_CENSUS_STEP", "0").split(",") if x.strip() and int(x) > 0})
STEP = STEPS[0] if STEPS else 0
ROWS = int(os.environ.get("NUMBUG_CENSUS_ROWS", "2048"))
GPU_SNAP = float(os.environ.get("NUMBUG_CENSUS_GPU_SNAP_GB", "2")) * 2**30  # larger mutated inputs: CPU snapshot
FLOOR_BF16 = 1.7e-3
PREC = {torch.bfloat16: 8, torch.float16: 11, torch.float32: 24, torch.float64: 53}
EMIN = {torch.bfloat16: -126, torch.float16: -14, torch.float32: -126, torch.float64: -1022}
F8 = torch.float8_e4m3fn

_MOVE_EXACT = {"t", "view", "reshape", "clone", "cat", "stack", "chunk", "transpose", "permute", "expand", "expand_as",
               "unsqueeze", "unbind", "as_strided", "contiguous", "constant_pad_nd", "repeat", "flip", "roll",
               "embedding", "unfold", "narrow", "alias", "detach", "lift_fresh", "arange", "set_", "resize_",
               "record_stream", "masked_fill", "masked_fill_", "where", "_local_scalar_dense", "item", "is_same_size",
               "nonzero", "sort", "topk", "argmax", "argmin", "eq", "ne", "lt", "gt", "le", "ge", "isnan", "isinf",
               "isfinite", "zero_", "_chunk_cat", "scalar_tensor", "pin_memory", "_pin_memory", "_efficientzerotensor",
               "_has_compatible_shallow_copy_type", "view_as_real", "view_as_complex", "_reshape_alias", "squeeze"}
_MOVE_PREFIX = ("view", "_unsafe_view", "_reshape", "split", "slice", "select", "index", "gather", "scatter", "squeeze",
                "copy", "_foreach_copy", "empty", "new_", "zeros", "ones", "full", "fill", "rand", "normal", "bernoulli",
                "uniform", "bitwise", "logical", "_assert", "sym_", "lift", "_to_dtype_layout", "detach", "alias",
                "_conj", "_neg_view", "_nested")
_FLUX_ATTN = ("flux_fp8::attn_fwd", "flux_fp8::attn_bwd")
ATTN_STRICT = os.environ.get("NUMBUG_ATTN_PROBE_STRICT", "0") == "1"
ATTN_CALLS = int(os.environ.get("NUMBUG_CENSUS_ATTN_CALLS", "0") or 0)  # > 0: probe only the first N calls per pass
_ATTN_FWD = ("_scaled_dot_product_flash_attention.", "_scaled_dot_product_efficient_attention.",
             "_scaled_dot_product_cudnn_attention.", "_scaled_dot_product_flash_attention_for_cpu.")


def on() -> bool:
    return bool(STEPS)


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _local(t):
    try:
        from torch.distributed.tensor import DTensor

        if isinstance(t, DTensor):
            return t.to_local()
    except ImportError:
        pass
    return t


def _any_dtensor(args) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    for a in args:
        for t in (a if isinstance(a, (list, tuple)) else (a,)):
            if isinstance(t, DTensor):
                return True
    return False


def _is_ft(t) -> bool:
    return isinstance(t, torch.Tensor) and t.is_floating_point()


# ---------------------------------------------------------------------------------------------------- statistics
class Acc:
    """Error statistics of out vs ref (accumulates over several tensors, e.g. the tensors of a foreach list)."""

    def __init__(self):
        self.n = 0
        self.sd = self.sd2 = self.sr2 = self.sm = self.sm2 = 0.0
        self.nhalf = 0
        self.maxulp = 0.0
        self.nbad = 0  # non-finite mismatches
        self.rn_s = self.rn_s2 = 0.0  # out - RN_dtype(ref): the error beyond correct rounding
        self.rn_nz = 0
        self.rnblocks = []
        self.blocks = []
        self.mblocks = []
        self.dtype = None

    def add(self, out, ref, dtype=None):
        dtype = dtype or out.dtype
        self.dtype = self.dtype or str(dtype).replace("torch.", "")
        o_all = _local(out).detach().reshape(-1)
        r_all = _local(ref).detach().reshape(-1)
        if o_all.numel() != r_all.numel():
            raise RuntimeError(f"census: out {o_all.numel()} vs ref {r_all.numel()} elements")
        N = o_all.numel()
        if N == 0:
            return
        k = N // 64
        bs = torch.zeros(64, dtype=torch.float64, device=o_all.device)
        bm = torch.zeros(64, dtype=torch.float64, device=o_all.device)
        bn = torch.zeros(64, dtype=torch.float64, device=o_all.device)
        rdt = dtype if dtype in (torch.bfloat16, torch.float16, torch.float32) else None
        p = PREC.get(dtype, 24)
        emin = EMIN.get(dtype, -126)
        C = 1 << 24
        for s0 in range(0, N, C):
            o = o_all[s0:s0 + C].to(torch.float64)
            r = r_all[s0:s0 + C].to(r_all.device if r_all.is_cuda else o.device).to(torch.float64)
            fo, fr = torch.isfinite(o), torch.isfinite(r)
            both = fo & fr
            self.nbad += int(((fo != fr) | (~fo & ~fr & (o != r) & ~(torch.isnan(o) & torch.isnan(r)))).sum())
            d = torch.where(both, o - r, torch.zeros_like(o))
            r = torch.where(both, r, torch.zeros_like(r))
            dm = d * torch.sign(r)
            dn = (o - r.to(rdt).to(torch.float64)) if rdt is not None else d
            dn = torch.where(both, dn, torch.zeros_like(dn))
            self.rn_s += float(dn.sum())
            self.rn_s2 += float((dn * dn).sum())
            self.rn_nz += int((dn != 0).sum())
            n = int(both.sum())
            self.n += n
            self.sd += float(d.sum())
            self.sd2 += float((d * d).sum())
            self.sr2 += float((r * r).sum())
            self.sm += float(dm.sum())
            self.sm2 += float((dm * dm).sum())
            e = torch.floor(torch.log2(r.abs().clamp_min(2.0 ** emin))).clamp_min(emin)
            u = d.abs() / torch.exp2(e - (p - 1))
            self.nhalf += int(((u <= 0.5 + 1e-9) & both).sum())
            self.maxulp = max(self.maxulp, float(u.max()))
            if k > 0:
                ids = torch.arange(s0, s0 + o.numel(), device=o.device) // k
                keep = ids < 64
                bs += torch.bincount(ids[keep], weights=d[keep], minlength=64)[:64]
                bm += torch.bincount(ids[keep], weights=dm[keep], minlength=64)[:64]
                bn += torch.bincount(ids[keep], weights=dn[keep], minlength=64)[:64]
            del o, r, d, dm, dn, e, u, fo, fr, both
        if k > 0:
            self.blocks.append(bs / k)
            self.mblocks.append(bm / k)
            self.rnblocks.append(bn / k)

    @staticmethod
    def _z(s, s2, n):
        if n < 2:
            return 0.0
        m = s / n
        var = max(s2 / n - m * m, 0.0) * n / (n - 1)
        return 0.0 if var == 0 else m / math.sqrt(var / n)

    @staticmethod
    def _zb(blocks):
        if not blocks:
            return float("nan")
        b = torch.stack(blocks).mean(0) if len(blocks) > 1 else blocks[0]  # 64 block means (averaged over tensors)
        sd = float(b.std())
        return 0.0 if sd == 0 else float(b.mean()) / (sd / 8.0)

    def result(self) -> dict:
        n = max(self.n, 1)
        rr = math.sqrt(self.sr2 / n)
        floor = FLOOR_BF16 * 2.0 ** (8 - PREC.get(getattr(torch, self.dtype or "float32", torch.float32), 24))
        return dict(n=self.n, dtype=self.dtype, rel_rms=(math.sqrt(self.sd2 / n) / rr) if rr > 0 else 0.0,
                    bias=(self.sd / n / rr) if rr > 0 else 0.0, z=self._z(self.sd, self.sd2, self.n),
                    z_blk=self._zb(self.blocks), z_mag=self._z(self.sm, self.sm2, self.n),
                    z_mag_blk=self._zb(self.mblocks), frac_half=self.nhalf / n, max_ulp=self.maxulp,
                    rel_rms_rn=(math.sqrt(self.rn_s2 / n) / rr) if rr > 0 else 0.0,
                    bias_rn=(self.rn_s / n / rr) if rr > 0 else 0.0, z_rn_blk=self._zb(self.rnblocks),
                    frac_rn_exact=1.0 - self.rn_nz / n,
                    nonfinite_mismatch=self.nbad, floor=floor)


def _stats(out, ref, dtype=None) -> dict:
    a = Acc()
    a.add(out, ref, dtype)
    return a.result()


def _zbad(r) -> bool:
    """|z_blk| > 4 and not explained by correct rounding of the output (|z_rn_blk| > 4 too, or no RN reference)."""
    zb, zr = r.get("z_blk"), r.get("z_rn_blk", r.get("z_blk"))
    if zb != zb or abs(zb) <= 4:
        return False
    return zr != zr or abs(zr) > 4 or "frac_rn_exact" not in r


# ---------------------------------------------------------------------------------------------------- references
def _rows(m: int):
    if m <= ROWS:
        return None
    return torch.linspace(0, m - 1, ROWS).round().long().unique()


# GEMM error clustering: the Scheme 4 sigma tile = the dsv4up program tile, 256 x 256 under PRIMUS_TURBO_GEMM_EVICT_SAFE=1
# (cluster edge 1; 256c x 256c otherwise: set NUMBUG_CENSUS_TILE="TM,TN"). The same definition as primus_turbo
# scheme2._rn_stats (the GEMM probe's z_rn_tile / z_rn_2way).
TILE = tuple(int(x) for x in os.environ.get("NUMBUG_CENSUS_TILE", "256,256").split(","))


def _cl_var(e, key, m):
    """cluster-robust variance of mean(e) (clusters = values of key, factor G / (G - 1)) and the number of clusters."""
    es = torch.bincount(key, weights=e)
    ns = torch.bincount(key).to(e.dtype)
    keep = ns > 0
    es, ns = es[keep], ns[keep]
    g = int(keep.sum())
    return float((es - ns * m).pow(2).sum()) * g / max(g - 1, 1) / e.numel() ** 2, g


def _zr(m, v):
    return m / math.sqrt(v) if v > 0 else (0.0 if m == 0 else math.copysign(1e9, m))


@torch.no_grad()
def _tile_stats(o, ref, idx, out_dtype) -> dict:
    """2-D GEMM output o [R, C] (rows idx of the full output, None = all) vs its FP64 reference: z_tile (total error)
    and z_rn_tile (error beyond correct rounding to out_dtype: the pass metric), cluster-robust over the output tiles
    TILE (the elements of one program tile share one Scheme 4 sigma); z_rn_2way (output rows x columns: the bias test
    for a product without a random sigma); n_tiles."""
    o = _local(o).detach().to(torch.float64)
    r = ref.detach().to(o.device, torch.float64)
    R, C = o.shape
    rid = torch.arange(R, device=o.device) if idx is None else idx.to(o.device)
    rows = rid.view(R, 1).expand(R, C).reshape(-1)
    cols = torch.arange(C, device=o.device).view(1, C).expand(R, C).reshape(-1)
    tm, tn = TILE
    fin = (torch.isfinite(o) & torch.isfinite(r)).reshape(-1)
    tile = ((rows // tm) * (-(-C // tn)) + cols // tn)[fin]
    rows, cols = rows[fin], cols[fin]
    out = {}
    for tag, e in (("", o - r), ("_rn", o - r.to(out_dtype).to(torch.float64))):
        e = e.reshape(-1)[fin]
        n = e.numel()
        if n < 2:
            return {}
        m = float(e.mean())
        vt, nt = _cl_var(e, tile, m)
        out[f"z{tag}_tile"] = _zr(m, vt)
        if tag:
            vr, _ = _cl_var(e, rows, m)
            vc, _ = _cl_var(e, cols, m)
            vi = float((e - m).pow(2).sum()) / (n * (n - 1))
            v2 = vr + vc - vi
            out["z_rn_2way"] = _zr(m, v2 if v2 > 0 else max(vr, vc))
        out["n_tiles"] = nt
    return out


def _sdpa_ref(q, k, v, scale, causal):
    """FP64 attention [B, H, L, D]: returns O, LSE, P (per batch chunk inside the caller)."""
    s = (q @ k.transpose(-1, -2)) * scale
    if causal:
        L, S = s.shape[-2], s.shape[-1]
        s = s.masked_fill(torch.ones(L, S, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse.unsqueeze(-1))
    return p @ v, lse, p


def _bind(func, args, kwargs) -> dict:
    names = [a.name for a in func._schema.arguments]
    d = {a.name: a.default_value if a.has_default_value() else None for a in func._schema.arguments}
    d.update(dict(zip(names, args)))
    d.update(kwargs)
    return d


def _mx_ocp_ref(t):
    """OCP MX reference quantization of t [R, C] along C (blocks of 32): codes (uint8), E8M0 bytes [R, C/32]."""
    tb = t.float().reshape(t.shape[0], -1, 32)
    amax = tb.abs().amax(-1, keepdim=True)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp_min(-127)
    e = torch.where(amax == 0, torch.zeros_like(e), e)
    q = (tb * torch.exp2(-e)).clamp(-448, 448).to(F8)
    return q.reshape(t.shape).view(torch.uint8), (e.squeeze(-1) + 127).to(torch.uint8)


def _mx_deq_codes(codes, ebytes):
    """FP64 values of E4M3 codes [R, C] with E8M0 bytes [R, C/32]."""
    v = codes.view(F8).to(torch.float64).reshape(codes.shape[0], -1, 32)
    sc = torch.exp2(ebytes.to(torch.float64) - 127.0).unsqueeze(-1)
    return (v * sc).reshape(codes.shape)


def _mx_deq_ocp(t):
    """FP64 OCP-dequantized copy of t (blocks of 32 along the last dim)."""
    c, e = _mx_ocp_ref(t.reshape(-1, t.shape[-1]))
    return _mx_deq_codes(c, e).reshape(t.shape)


def _quant_stats(x, codes, ebytes) -> dict:
    """Quantizer output (codes, E8M0 bytes, along the last dim of x) vs the OCP reference of x."""
    rc, re = _mx_ocp_ref(x)
    cm = codes.view(torch.uint8)
    mag_eq = (cm & 0x7F) == (rc & 0x7F)
    nz = (rc & 0x7F) != 0
    res = dict(code_match=float((cm == rc).float().mean()), code_mag_match=float(mag_eq.float().mean()),
               sign_flip=float(((cm ^ rc) & 0x80).bool().logical_and(nz).float().sum() / nz.sum().clamp_min(1)),
               scale_match=float((ebytes == re).float().mean()))
    # value error of the actual quantization (unsigned magnitudes with the input's signs), in E4M3 ulps of x / scale
    deq = _mx_deq_codes(cm & 0x7F, ebytes) * torch.sign(x.double())
    xd = x.double()
    sc = torch.exp2(ebytes.double() - 127.0).repeat_interleave(32, -1)
    v = (xd / sc).abs()
    e = torch.floor(torch.log2(v.clamp_min(2.0 ** -6)))
    ulp = torch.exp2(e - 3) * sc
    a = Acc()
    a.add(deq, xd, torch.float64)
    r = a.result()
    u = (deq - xd).abs() / ulp
    r.update(frac_half=float((u <= 0.5 + 1e-9).float().mean()), max_ulp=float(u.max()), floor=2.0 ** -4 / math.sqrt(3))
    # beyond rounding: the actual quantization vs the OCP reference quantizer (0 when codes and scales match)
    b = Acc()
    b.add(deq, _mx_deq_codes(rc & 0x7F, re) * torch.sign(xd), torch.float64)
    rb = b.result()
    r.update(rel_rms_rn=rb["rel_rms"] * (rb["n"] > 0), bias_rn=rb["bias"], z_rn_blk=rb["z_blk"],
             frac_rn_exact=1.0 - float((deq != _mx_deq_codes(rc & 0x7F, re) * torch.sign(xd)).float().mean()))
    r.update(res)
    return r


# ---------------------------------------------------------------------------------------------------- the census
class Census:
    def __init__(self, model, out_dir: str):
        self.model, self.out = model, out_dir
        self.rank = _rank()
        self._reset()

    def _reset(self):
        """Per-census state (a fresh census at every listed step)."""
        self.active = False
        self.depth = 0
        self.recs = []
        self.counts = defaultdict(int)  # op name -> calls
        self.skipped = defaultdict(int)  # op name -> unchecked calls (moves / non-float)
        self.failed = defaultdict(int)  # op name -> reference failures
        self.fail_msg = {}
        self.label = ["-"]
        self.ptype = [""]
        self.qseen = [0]
        self.handles = []
        self.restore = []
        self.te_src = {}
        self.mode = None
        self.t0 = 0.0
        self.attn_recs = []   # FP8 attention product records (flux_attn_fp8_probe)
        self.attn_calls = []  # FP8 attention per-call census
        self.gain_recs = []   # numbug_gain M1 / M2 / M3 records
        self.gsrc = {}        # (codes ptr, shape) -> BF16 source rows of an MXFP8 copy, until its GEMM
        self.gbytes = 0       # GPU bytes in gsrc
        self.attn_src = {}    # q8 ptr -> the forward's BF16 (q, k, v) batches [0, ATTN_B), until the backward

    # ---- tracker: forward = innermost module on the stack; backward = module whose output grad arrived last
    def _hooks(self):
        stack = []

        def pre(name):
            def f(mod, args):
                stack.append(name)
                self.label[0] = name
            return f

        def post(name):
            def f(mod, args, out):
                if stack and stack[-1] == name:
                    stack.pop()
                self.label[0] = stack[-1] if stack else "-"
                outs = out if isinstance(out, (tuple, list)) else (out,)
                for o in outs:
                    if isinstance(o, torch.Tensor) and o.requires_grad:
                        o.register_hook(lambda g, name=name: self.label.__setitem__(0, name + "@bwd") or None)
            return f

        for name, m in self.model.named_modules():
            if not name or name.count(".") > 3:
                continue
            self.handles.append(m.register_forward_pre_hook(pre(name)))
            self.handles.append(m.register_forward_hook(post(name)))

    # ---- Primus-Turbo MXFP8 hooks (module attributes resolved at call time)
    def _turbo(self):
        try:
            from primus_turbo.gluon.quantization import quant_mxfp8_dual_kernel as Q
            from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as G
            from primus_turbo.pytorch.ops import scheme2 as S2
        except ImportError:
            return
        census = self
        o_q, o_g, o_t = Q.mx_quant_dual, G.gemm_nt, S2.set_type

        def set_type(t, backend):
            census.ptype[0] = t
            census.qseen[0] = 0
            return o_t(t, backend)

        def mx_quant_dual(x, dtype=F8, row=True, col=True, *a, **kw):
            census.depth += 1
            try:
                out = o_q(x, dtype, row, col, *a, **kw)
            finally:
                census.depth -= 1
            if census.active and census.depth == 0:
                bwd = torch._C._current_autograd_node() is not None
                role = "dY" if bwd else ("X" if census.qseen[0] == 0 else "W")
                census.qseen[0] += 1
                if _ng.ON:
                    census._guard("gain::mx_quant_dual", lambda: census._gain_mxq(x, out, row, col, kw, role))
                census._guard("turbo::mx_quant_dual", lambda: census._check_mxq(x, out, row, col, kw, role))
            return out

        def gemm_nt(a, b, a_packed, b_packed, out_dtype=None, out=None, accumulate=False):
            census.depth += 1
            try:
                res = o_g(a, b, a_packed, b_packed, out_dtype, out=out, accumulate=accumulate)
            finally:
                census.depth -= 1
            if census.active and census.depth == 0:
                census._guard("turbo::gemm_nt", lambda: census._check_mxg(a, b, a_packed, b_packed, res, accumulate, Q))
                if _ng.ON:
                    census._guard("gain::gemm_nt", lambda: census._gain_mxg(a, b, a_packed, b_packed, res, accumulate, Q))
            return res

        Q.mx_quant_dual, G.gemm_nt, S2.set_type = mx_quant_dual, gemm_nt, set_type
        self.restore += [(Q, "mx_quant_dual", o_q), (G, "gemm_nt", o_g), (S2, "set_type", o_t)]

    def _check_mxq(self, x, out, row, col, kw, role):
        if kw.get("pad_to") is not None or kw.get("nb") is not None:
            self.failed["turbo::mx_quant_dual(pad_to/nb)"] += 1
            return
        qr, er, qt, et = out
        M, N = x.shape
        from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import unpack_scales

        if row:
            self._rec("mx_quant", "turbo::mx_quant_dual.row", role, (M, N), _quant_stats(x, qr, unpack_scales(er, M, N)))
        if col:
            xt = x.t().contiguous()
            self._rec("mx_quant", "turbo::mx_quant_dual.col", role, (N, M), _quant_stats(xt, qt, unpack_scales(et, N, M)))

    def _check_mxg(self, a, b, ap, bp, res, accumulate, Q):
        if accumulate:
            self.failed["turbo::gemm_nt(accumulate)"] += 1
            return
        M, K = a.shape
        N = b.shape[0]
        idx = _rows(M)
        ea = Q.unpack_scales(ap, M, K)
        eb = Q.unpack_scales(bp, N, K)
        ac, ea_ = (a.view(torch.uint8), ea) if idx is None else (a.view(torch.uint8)[idx], ea[idx])
        A = _mx_deq_codes(ac, ea_)
        B = _mx_deq_codes(b.view(torch.uint8), eb)
        ref = A @ B.t()
        o = res if idx is None else res[idx]
        st = _stats(o, ref)
        st["rows"] = int(ref.shape[0])
        st.update(_tile_stats(o, ref, idx, res.dtype))
        self._rec("mx_gemm", "turbo::gemm_nt", self.ptype[0], (M, N, K), st)

    # ---- numbug_gain: MXFP8 sources (kept until the GEMM that takes the copy), cast health, GEMM gain
    def _gstash(self, key, t):
        t = t.detach()
        nb = t.numel() * t.element_size()
        if self.gbytes + nb <= _ng.GPU_BYTES:
            self.gbytes += nb
            self.gsrc[key] = (t.clone(), nb)
        else:
            self.gsrc[key] = (t.to("cpu", copy=True), 0)

    def _gpop(self, t):
        v = self.gsrc.pop((t.data_ptr(), tuple(t.shape)), None)
        if v is None:
            return None
        self.gbytes -= v[1]
        return v[0]

    def _gain_mxq(self, x, out, row, col, kw, role):
        if kw.get("pad_to") is not None or kw.get("nb") is not None:
            self.failed["gain::mx_quant_dual(pad_to/nb)"] += 1
            return
        from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import unpack_scales

        qr, er, qt, et = out
        M, N = x.shape
        if row:
            ia = _ng.sub(M)
            self._gstash((qr.data_ptr(), tuple(qr.shape)), x if ia is None else x[ia])
            self._grec("mx_cast", role + ".row", (M, N), _ng.mx_cast(x, qr, unpack_scales(er, M, N)))
        if col:
            jb = _ng.sub(N)
            self._gstash((qt.data_ptr(), tuple(qt.shape)), (x if jb is None else x[:, jb]).t())
            self._grec("mx_cast", role + ".col", (N, M), _ng.mx_cast(x.t().contiguous(), qt, unpack_scales(et, N, M)))

    def _gain_mxg(self, a, b, ap, bp, res, accumulate, Q):
        sa, sb = self._gpop(a), self._gpop(b)
        if accumulate:
            self.failed["gain::gemm_nt(accumulate)"] += 1
            return
        if sa is None or sb is None:
            self.failed["gain::gemm_nt(no source)"] += 1
            return
        M, K = a.shape
        N = b.shape[0]
        ia, jb = _ng.sub(M), _ng.sub(N)
        ea, eb = Q.unpack_scales(ap, M, K), Q.unpack_scales(bp, N, K)
        au, bu = a.view(torch.uint8), b.view(torch.uint8)
        a_q = _mx_deq_codes(au if ia is None else au[ia], ea if ia is None else ea[ia])
        b_q = _mx_deq_codes(bu if jb is None else bu[jb], eb if jb is None else eb[jb])
        y = res if ia is None else res[ia]
        y = y if jb is None else y[:, jb]
        st = _ng.gemm(sa, sb, a_q, b_q, y, ia, jb, TILE)
        if not st["src_ok"]:
            self.failed["gain::gemm_nt(source mismatch)"] += 1
        self._grec("mx_gemm_gain", self.ptype[0], (M, N, K), st)

    def _grec(self, kind, role, shape, st):
        self.gain_recs.append(dict(i=len(self.gain_recs), kind=kind, role=role, label=self.label[0], shape=list(shape),
                                   **st))

    # ---- TE MXFP8 hooks (GB300): quantize / general_gemm of mxfp8_te_linear
    def _te(self):
        if os.environ.get("FLUX_TE_MXFP8", "0") != "1":
            return
        from primus.backends.diffusion.models.quantization import mxfp8_te_linear as T

        census = self
        o_q, o_g = T._quantize, T._gemm

        def _quantize(t, which):
            census.depth += 1
            try:
                qt = o_q(t, which)
            finally:
                census.depth -= 1
            if census.active and census.depth == 0:
                census.te_src[id(qt)] = (t, qt)  # BF16 source, kept until the step ends
                census._guard("te::quantize", lambda: census._check_teq(t, qt, which))
            return qt

        def _gemm(a, b, layout):
            census.depth += 1
            try:
                out = o_g(a, b, layout)
            finally:
                census.depth -= 1
            if census.active and census.depth == 0:
                census._guard("te::general_gemm", lambda: census._check_teg(a, b, layout, out))
            return out

        T._quantize, T._gemm = _quantize, _gemm
        self.restore += [(T, "_quantize", o_q), (T, "_gemm", o_g)]

    def _check_teq(self, t, qt, which):
        # dequantized values (TE's own dequantize: rowwise data) vs the OCP reference along the last dim
        deq = qt.dequantize(dtype=torch.float32).double()
        ref = _mx_deq_ocp(t)
        st = _stats(deq, ref, torch.float64)
        st["exact"] = float((deq == ref).float().mean())
        self._rec("mx_quant", "te::quantize.row_vs_ocp", which, tuple(t.shape), st)

    def _check_teg(self, a, b, layout, out):
        # general_gemm(A, B, layout): out = op_B(B) . op_A(A) with "T" = transposed; operands = OCP-dequantized BF16
        # sources quantized along each pass's K (the TE GEMM consumes the K-blocked copy: rowwise or columnwise)
        sa, sb = self.te_src.get(id(a)), self.te_src.get(id(b))
        if sa is None or sb is None:
            self.failed["te::general_gemm(no source)"] += 1
            return
        ta, tb = sa[0], sb[0]
        A = ta if layout[0] == "T" else ta.t()  # op_A(A)^T ... as [N, K] rows of the output's columns
        Bm = tb if layout[1] == "N" else tb.t()  # [M, K]
        A = A.contiguous()
        Bm = Bm.contiguous()
        idx = _rows(Bm.shape[0])
        Bs = Bm if idx is None else Bm[idx]
        ref = _mx_deq_ocp(Bs) @ _mx_deq_ocp(A).t()
        o = out if idx is None else out[idx]
        st = _stats(o, ref)
        st["rows"] = int(ref.shape[0])
        kind = {"TN": "fwd", "NN": "dgrad", "NT": "wgrad"}.get(layout, layout)
        self._rec("mx_gemm", "te::general_gemm", kind, tuple(out.shape) + (A.shape[1],), st)

    # ---- records
    def _rec(self, cat, op, role, shape, st):
        st.update(i=len(self.recs), cat=cat, op=op, role=role, label=self.label[0], shape=list(shape))
        self.recs.append(st)

    def _guard(self, name, fn):
        self.depth += 1
        try:
            fn()
        except Exception as e:  # noqa: BLE001 -- a reference failure must not stop training
            self.failed[name] += 1
            self.fail_msg.setdefault(name, repr(e)[:300])
        finally:
            self.depth -= 1

    # ---- aten census
    def aten(self, func, args, kwargs):
        base = func._schema.name
        name = base + "." + (func._schema.overload_name or "default")
        key = name
        short = base.split("::")[-1]
        self.counts[key] += 1
        if base in _FLUX_ATTN:
            return self._flux_attn(func, base, key, args, kwargs)
        if not base.startswith("aten::") and not base.startswith("primus"):
            self.skipped[key] += 1  # collectives (c10d, _c10d_functional), profiler, ...
            return func(*args, **kwargs)
        if short != "_to_copy" and (short in _MOVE_EXACT or short.startswith(_MOVE_PREFIX) or func.is_view):
            self.skipped[key] += 1
            return func(*args, **kwargs)
        if short == "_to_copy":
            dt = kwargs.get("dtype")
            src = args[0]
            if dt is None or not _is_ft(src) or dt == src.dtype or not dt.is_floating_point:
                self.skipped[key] += 1
                return func(*args, **kwargs)
        flat = [a for a in list(args) + list(kwargs.values())]
        has_float = any(_is_ft(a) or (isinstance(a, (list, tuple)) and any(_is_ft(x) for x in a)) for a in flat)
        if not has_float:
            self.skipped[key] += 1
            return func(*args, **kwargs)
        if any(s in name for s in _ATTN_FWD) or ("scaled_dot_product" in name and name.endswith("backward")) or \
                ("scaled_dot_product" in name and "_backward" in name):
            out = func(*args, **kwargs)
            self._guard(key, lambda: self._attn(func, name, args, kwargs, out))
            return out
        if not (short.startswith(("_foreach_", "_fused_")) or torch.Tag.pointwise in func.tags) and _any_dtensor(args):
            self.skipped[key + " (DTensor, non-local)"] += 1
            return func(*args, **kwargs)
        mut = [i for i, a in enumerate(func._schema.arguments) if a.alias_info is not None and a.alias_info.is_write]
        snap = None
        if mut:
            snap = {}
            try:
                for i in mut:
                    v = args[i] if i < len(args) else kwargs.get(func._schema.arguments[i].name)
                    snap[i] = self._snap(v)
            except Exception as e:  # noqa: BLE001
                self.failed[key] += 1
                self.fail_msg.setdefault(key, "snapshot: " + repr(e)[:200])
                return func(*args, **kwargs)
        out = func(*args, **kwargs)
        self._guard(key, lambda: self._generic(func, base, name, args, kwargs, out, mut, snap))
        return out

    @staticmethod
    def _snap(v):
        ts = [t for t in (v if isinstance(v, (list, tuple)) else [v]) if isinstance(t, torch.Tensor)]
        tot = sum(_local(t).numel() * _local(t).element_size() for t in ts)
        dev = None if tot <= GPU_SNAP else "cpu"

        def one(t):
            if not isinstance(t, torch.Tensor):
                return t
            t = _local(t).detach()
            return t.clone() if dev is None else t.to(dev, copy=True)

        if isinstance(v, (list, tuple)):
            return [one(t) for t in v]
        return one(v)

    def _generic(self, func, base, name, args, kwargs, out, mut, snap):
        sch = func._schema.arguments
        lists = [i for i, a in enumerate(args) if isinstance(a, (list, tuple)) and a and isinstance(a[0], torch.Tensor)]
        if lists:  # foreach / fused: per tensor of the list (element-wise ops: same math per tensor)
            L = len(args[lists[0]])
            accs = defaultdict(Acc)
            for j in range(L):
                a_j = [a[j] if isinstance(a, (list, tuple)) and len(a) == L else a for a in args]
                kw_j = {k: (v[j] if isinstance(v, (list, tuple)) and len(v) == L else v) for k, v in kwargs.items()}
                if snap:
                    for i in mut:
                        if i < len(a_j) and isinstance(snap.get(i), list) and len(snap[i]) == L:
                            a_j[i] = snap[i][j]
                ref_args = [x.detach().clone() if sch[i].name == "state_steps" and isinstance(x, torch.Tensor)
                            else self._wrap1(x) for i, x in enumerate(a_j)]
                ref_args = [_local(x) if isinstance(x, torch.Tensor) and sch[i].name == "state_steps" else x
                            for i, x in enumerate(ref_args)]
                ref_kw = {k: self._wrap1(v) for k, v in kw_j.items()}
                ref_args = [[x] if i in lists else x for i, x in enumerate(ref_args)]
                for k in list(ref_kw):
                    if isinstance(kwargs[k], (list, tuple)) and len(kwargs[k]) == L:
                        ref_kw[k] = [ref_kw[k]]
                rout = func(*ref_args, **ref_kw)
                for i in mut:  # mutated list tensors: actual post-state vs reference post-state
                    if i < len(args) and isinstance(args[i], (list, tuple)) and len(args[i]) == L:
                        accs[sch[i].name].add(args[i][j], ref_args[i][0], _local(args[i][j]).dtype)
                if isinstance(out, (list, tuple)) and len(out) == L:
                    accs["out"].add(out[j], rout[0], _local(out[j]).dtype)
            for k, acc in accs.items():
                self._rec(self._cat(name), name, k, (L,), acc.result())
            return
        ref_args = [self._wrap1(snap[i] if snap and i in snap else a) for i, a in enumerate(args)]
        ref_kw = {k: self._wrap1(v) for k, v in kwargs.items()}
        if "dtype" in ref_kw and isinstance(ref_kw["dtype"], torch.dtype) and ref_kw["dtype"].is_floating_point:
            ref_kw["dtype"] = torch.float64
        if base in ("aten::_softmax", "aten::_log_softmax") and len(ref_args) > 2:
            ref_args[2] = False
        if base == "aten::_to_copy":
            ref = ref_args[0]
            self._rec("cast", name, f"{args[0].dtype}->{kwargs['dtype']}", tuple(args[0].shape), _stats(out, ref))
            return
        if base in ("aten::mm", "aten::addmm") and _local(out).dim() == 2 and _rows(_local(out).shape[0]) is not None:
            idx = _rows(_local(out).shape[0])
            if base == "aten::mm":
                ref = ref_args[0][idx] @ ref_args[1]
            else:
                bias, m1, m2 = ref_args[0], ref_args[1], ref_args[2]
                beta, alpha = ref_kw.get("beta", 1), ref_kw.get("alpha", 1)
                bias = bias.expand(_local(out).shape)[idx] if bias.dim() > 0 else bias
                ref = beta * bias + alpha * (m1[idx] @ m2)
            st = _stats(_local(out)[idx], ref, _local(out).dtype)
            st["rows"] = int(idx.numel())
            st.update(_tile_stats(_local(out)[idx], ref, idx, _local(out).dtype))
            shp = tuple(_local(out).shape) + (ref_args[1 if base == "aten::mm" else 2].shape[0],)
            self._rec("gemm", name, "", shp, st)
            if _ng.ON:  # M1 calibration: a BF16 GEMM vs the FP64 product of its own inputs
                C = ref.shape[1]
                gkey = (idx.to(ref.device)[:, None] // TILE[0]) * (1 << 24) + torch.arange(C, device=ref.device) // TILE[1]
                self._guard("gain::aten_gemm", lambda: self._grec(
                    "aten_gemm_gain", "bwd" if self.label[0].endswith("@bwd") else "fwd", shp,
                    dict(tot=_ng.gain(_local(out)[idx], ref, gkey))))
            return
        rout = func(*ref_args, **ref_kw)
        acc = Acc()
        outs = out if isinstance(out, (list, tuple)) else (out,)
        routs = rout if isinstance(rout, (list, tuple)) else (rout,)
        for o, r in zip(outs, routs):
            if _is_ft(o) and isinstance(r, torch.Tensor):
                acc.add(o, r, _local(o).dtype)
        for i in mut:  # in-place: mutated input post-state vs the reference's mutated copy
            if i < len(args) and _is_ft(args[i]) and isinstance(ref_args[i], torch.Tensor):
                if not any(o is args[i] for o in outs):
                    acc.add(args[i], ref_args[i], _local(args[i]).dtype)
        if acc.n or acc.nbad:
            shape = tuple(_local(outs[0]).shape) if isinstance(outs[0], torch.Tensor) else ()
            self._rec(self._cat(name), name, "", shape, acc.result())
        else:
            self.skipped[name] += 1

    @staticmethod
    def _wrap1(x):
        dev = None
        if isinstance(x, (list, tuple)):
            return [Census._wrap1(t) for t in x]
        if isinstance(x, torch.Tensor):
            x = _local(x).detach()
            if x.device.type == "cpu" and torch.cuda.is_available():
                dev = torch.device("cuda", torch.cuda.current_device())
            if x.is_floating_point():
                x = x.to(torch.float64, copy=True)
            elif dev is not None:
                x = x.clone()
            if dev is not None and x.numel() > 1:
                x = x.to(dev)
        return x

    @staticmethod
    def _cat(name: str) -> str:
        n = name.split("::")[-1].split(".")[0]
        if n in ("mm", "addmm", "bmm", "baddbmm", "matmul", "linear", "_scaled_mm", "addmv", "mv", "dot"):
            return "gemm"
        if "norm" in n and not n.startswith("_foreach_norm") and n not in ("linalg_vector_norm", "norm"):
            return "norm"
        if n.startswith(("_fused_adam", "_fused_sgd", "_foreach_")):
            return "optimizer" if n.startswith("_fused") else "foreach"
        if any(s in n for s in ("gelu", "silu", "sigmoid", "tanh", "relu", "softmax", "exp", "log", "sin", "cos",
                                "sqrt", "rsqrt", "pow", "erf")):
            return "activation"
        if any(s in n for s in ("sum", "mean", "var", "std", "amax", "amin", "max", "min", "prod", "norm", "cumsum")):
            return "reduction"
        return "elementwise"

    def _attn(self, func, name, args, kwargs, out):
        d = _bind(func, args, kwargs)
        q, k, v = d.get("query"), d.get("key"), d.get("value")
        if d.get("attn_bias") is not None or float(d.get("dropout_p") or 0.0) != 0.0:
            self.failed[name + "(bias/dropout)"] += 1
            return
        scale = d.get("scale") or 1.0 / math.sqrt(q.shape[-1])
        causal = bool(d.get("is_causal") or False)
        B = q.shape[0]
        bwd = "backward" in name
        accs = defaultdict(Acc)
        step = max(1, B // 4)
        for b0 in range(0, B, step):
            sl = slice(b0, min(B, b0 + step))
            Q, Kk, V = (t[sl].double() for t in (q, k, v))
            O, lse, P = _sdpa_ref(Q, Kk, V, scale, causal)
            if not bwd:
                accs["out"].add(out[0][sl], O, out[0].dtype)
                if isinstance(out[1], torch.Tensor) and tuple(out[1][sl].shape) == tuple(lse.shape):
                    accs["lse"].add(out[1][sl], lse, out[1].dtype)
            else:
                g = d.get("grad_out", d.get("grad_out_"))[sl].double()
                dV = P.transpose(-1, -2) @ g
                dP = g @ V.transpose(-1, -2)
                Dd = (g * O).sum(-1, keepdim=True)
                dS = P * (dP - Dd) * scale
                dQ = dS @ Kk
                dK = dS.transpose(-1, -2) @ Q
                for nm, o, r in (("dq", out[0], dQ), ("dk", out[1], dK), ("dv", out[2], dV)):
                    accs[nm].add(o[sl], r, o.dtype)
            del Q, Kk, V, O, lse, P
        for nm, acc in accs.items():
            self._rec("attention_bwd" if bwd else "attention_fwd", name, nm, tuple(q.shape), acc.result())
        if _ng.ON:
            self._guard("gain::sdpa", lambda: self._grec("sdpa_gain", "bwd" if bwd else "fwd", tuple(q.shape),
                                                          _ng.sdpa(name, q, k, v, scale, out, d, bwd)))

    # ---- Primus-Turbo FP8 attention (flux_fp8::attn_fwd / attn_bwd custom ops)
    def _flux_attn(self, func, base, key, args, kwargs):
        from primus_turbo.triton.attention import flux_attn_fp8 as fa

        bwd = base.endswith("attn_bwd")
        cap = None
        if bwd:  # the backward's e4m3 dO, its scale and nl / nd, captured from the training call itself
            old, fa.CAP = fa.CAP, {}
            try:
                out = func(*args, **kwargs)
                cap = fa.CAP
            finally:
                fa.CAP = old
        else:
            out = func(*args, **kwargs)
        pas = "bwd" if bwd else "fwd"
        i = sum(1 for c in self.attn_calls if c["pass"] == pas)
        lab = self.label[0]
        self._guard(key, lambda: self._flux_attn_check(fa, pas, i, lab, func, args, kwargs, out, cap))
        if _ng.ON:
            self._guard("gain::" + base, lambda: self._gain_attn(fa, pas, func, args, kwargs, out, cap))
        return out

    def _gain_attn(self, fa, pas, func, args, kwargs, out, cap):
        from primus_turbo.triton.attention import flux_attn_fp8_probe as fp

        d = _bind(func, args, kwargs)
        sch = fa.SCH
        qks = fa._qks(sch, None)
        if pas == "fwd":
            o, lse, q8, k8, v8, sc, sds = out
            sm = 1.0 / math.sqrt(q8.shape[-1])
            self.attn_src[q8.data_ptr()] = tuple(d[n][:_ng.ATTN_B].detach().clone() for n in ("q", "k", "v"))
            rep = fp._fwd(q8[0:1], k8[0:1], v8[0:1], sc, sds if sch == 4 else None, sch, 0, qks, sm)
            st = _ng.attn_fwd(d["q"], d["k"], d["v"], o, q8, k8, v8, sc, rep, sm)
        else:
            q8, k8, v8, sc, sds = d["q8"], d["k8"], d["v8"], d["sc"], d["sds"]
            sm = 1.0 / math.sqrt(q8.shape[-1])
            qkv = self.attn_src.pop(q8.data_ptr(), None)
            if qkv is None:
                self.failed["gain::flux_fp8::attn_bwd(no forward source)"] += 1
                return
            dq, dk, dv = out
            rep = fp._bwd(q8[0:1], k8[0:1], v8[0:1], cap["do8"][0:1], cap["nl"][0:1].contiguous(),
                          cap["nd"][0:1].contiguous(), cap["sc_bwd"], sds, sch, 0, 0, qks, sm)
            st = _ng.attn_bwd(qkv, d["dout"], d["out"], dq, dk, dv, q8, k8, v8, sc, cap, rep, sm)
        del rep
        self._grec("attn_gain", pas, tuple(d["q8"].shape if pas == "bwd" else d["q"].shape), st)

    def _flux_attn_check(self, fa, pas, i, lab, func, args, kwargs, out, cap):
        from primus_turbo.triton.attention import flux_attn_fp8_probe as fp

        sch = fa.SCH
        qks = bool(fa._qks(sch, None))
        prods = fp.products(pas, sch, qks, fa.LSUM)
        d = _bind(func, args, kwargs)
        q8 = out[2] if pas == "fwd" else d["q8"]
        self.attn_calls.append({"pass": pas, "i": i, "label": lab, "scheme": fp.label(prods), "products": prods,
                                "shape": list(q8.shape)})
        if ATTN_CALLS and i >= ATTN_CALLS:
            return
        if pas == "fwd":
            o, lse, q8, k8, v8, sc, sds = out
            recs = fp.fwd(q8, k8, v8, sc, sds, o, lse)
        else:
            dq, dk, dv = out
            recs = fp.bwd(d["q8"], d["k8"], d["v8"], d["sc"], d["sds"], cap, dq, dk, dv)
        for r in recs:
            r.update(call=i, label=lab)
            self.attn_recs.append(r)

    def _attn_summary(self):
        """per-call scheme census (every call: the GEMM scheme) and per-product pooled statistics (Stouffer over the
        calls; one call = one independent Scheme 4 seed word); errors = the hard checks."""
        if not self.attn_calls:
            return None
        errs = []
        try:
            from primus_turbo.pytorch.ops import scheme2 as s2

            want = {"": "plain", "s1": "s1", "s4": "s4"}.get(getattr(s2, "SCHEME", ""), getattr(s2, "SCHEME", ""))
        except Exception:  # noqa: BLE001
            want = None
        n = defaultdict(int)
        lab = defaultdict(int)
        for c in self.attn_calls:
            n[c["pass"]] += 1
            lab[c["scheme"]] += 1
        if n["fwd"] != n["bwd"]:
            errs.append(f"FP8 attention calls: fwd {n['fwd']} != bwd {n['bwd']}")
        if want is not None and set(lab) != {want}:
            errs.append(f"FP8 attention per-call schemes {dict(lab)}, expected all {want}")
        st = lambda zs: sum(zs) / math.sqrt(len(zs)) if zs else float("nan")
        by = defaultdict(list)
        for r in self.attn_recs:
            by[r["gemm"]].append(r)
        prod = {}
        for p, rs in sorted(by.items()):
            zt = [r["kernel"]["z_tile"] for r in rs]
            pz = [r["plain_rerun"]["z_2way"] for r in rs]
            kz = [r["kappa"]["z"] for r in rs if "kappa" in r]
            rep = sum(1 for r in rs if not r["repro"]["ok"])
            v = defaultdict(int)
            for r in rs:
                v[r["verdict"]] += 1
            e = dict(records=len(rs), verdicts=dict(v), pooled_z_tile=st(zt), max_abs_z_tile=max(abs(z) for z in zt),
                     pooled_kappa_z=st(kz) if kz else None, pooled_plain_z_2way=st(pz), max_plain_z_2way=max(pz),
                     mean_bias=sum(r["kernel"]["bias"] for r in rs) / len(rs),
                     mean_plain_bias=sum(r["plain_rerun"]["bias"] for r in rs) / len(rs), repro_fail=rep)
            prod[p] = e
            arm = rs[0]["scheme"]
            if rep:
                errs.append(f"{p}: {rep} replays differ from the training call (repro gate)")
            if arm == "s4":
                if kz and abs(e["pooled_kappa_z"]) > 3:
                    errs.append(f"{p}: pooled kappa z {e['pooled_kappa_z']:.2f} (Scheme 4 residual bias)")
                if abs(e["pooled_z_tile"]) > 3:
                    errs.append(f"{p}: pooled realized z {e['pooled_z_tile']:.2f}")
                if e["max_abs_z_tile"] > 4.5:
                    errs.append(f"{p}: a record with |z_tile| {e['max_abs_z_tile']:.2f} > 4.5")
            elif arm == "s1":
                z2 = [r["kernel"]["z_2way"] for r in rs]
                if abs(st(z2)) > 3:
                    errs.append(f"{p}: Scheme 1 pooled z_2way {st(z2):.2f}")
        want_p = set()
        for c in self.attn_calls:
            want_p |= {p for p in c["products"] if p not in ("QK_dkdv", "QK_dq")}
        miss = sorted(want_p - set(by)) if self.attn_recs else []
        if miss and not self.failed.get("flux_fp8::attn_fwd.default") and not self.failed.get("flux_fp8::attn_bwd.default"):
            errs.append(f"FP8 attention products without a record: {miss}")
        for k in ("flux_fp8::attn_fwd.default", "flux_fp8::attn_bwd.default"):
            if self.failed.get(k):
                errs.append(f"{k}: {self.failed[k]} probe failures ({self.fail_msg.get(k, '')})")
        qr = [r["qk_recompute"] for r in self.attn_recs if "qk_recompute" in r]
        return dict(calls=dict(n), per_call_scheme=dict(lab), want=want, products=prod,
                    qk_recompute_symmetric=all(x["ab_symmetric"] for x in qr) if qr else None, errors=errs)

    def _gain_summary(self):
        """pooled M1 gains per op class and error source (mean g, Stouffer z, calls over 4.5), M2 / M3 extremes."""
        pool = defaultdict(list)
        cast = defaultdict(list)
        inv = defaultdict(list)
        for r in self.gain_recs:
            k = r["kind"]
            if k in ("mx_gemm_gain", "aten_gemm_gain"):
                for part in ("tot", "quant", "acc", "gA", "gB"):
                    if "g" in r.get(part, {}):
                        pool[f"{k}.{r['role']}.{part}"].append(r[part])
            elif k in ("attn_gain", "sdpa_gain"):
                for op, parts in r.get("M1", {}).items():
                    for part, s_ in parts.items():
                        if "g" in s_:
                            pool[f"{k}.{op}.{part}"].append(s_)
                for site, c in r.get("M2", {}).items():
                    cast[f"{k}.{site}"].append(c)
                m3 = r.get("M3", {})
                if "normalizer" in m3:
                    inv["normalizer_mean"].append(m3["normalizer"]["mean"])
                for t, v in m3.get("identity", {}).items():
                    inv[f"identity_{t}_mean"].append(v["mean"])
                for t, v in m3.get("kinv", {}).items():
                    if isinstance(v, float):
                        inv[f"kinv_{k}_{t}"].append(v)
            elif k == "mx_cast":
                cast[f"mx_cast.{r['role']}"].append(r)
        M1 = {}
        for k, ss in sorted(pool.items()):
            g = [s_["g"] for s_ in ss]
            z = [s_["z_g"] for s_ in ss]
            M1[k] = dict(calls=len(ss), mean_g=sum(g) / len(g), min_g=min(g), max_g=max(g),
                         stouffer_z=sum(z) / math.sqrt(len(z)), n_abs_z_gt_4_5=sum(abs(x) > 4.5 for x in z),
                         mean_rel=sum(s_.get("rel", 0.0) for s_ in ss) / len(ss),
                         mean_bias_perp=sum(s_.get("bias_perp", 0.0) for s_ in ss) / len(ss))
        M2 = {}
        for k, cs in sorted(cast.items()):
            f = lambda n: [c[n] for c in cs if isinstance(c.get(n), (int, float))]
            M2[k] = dict(calls=len(cs), max_under=max(f("under"), default=None), mean_under=(sum(f("under")) / len(f("under"))) if f("under") else None,
                         max_under_mass=max(f("under_mass"), default=None), max_sat=max(f("sat"), default=None),
                         mean_g=(sum(f("g")) / len(f("g"))) if f("g") else None,
                         lag_min=min(f("lag"), default=None), lag_max=max(f("lag"), default=None))
        M3 = {k: dict(calls=len(v), mean=sum(v) / len(v), min=min(v), max=max(v)) for k, v in sorted(inv.items())}
        return dict(M1=M1, M2=M2, M3=M3)

    # ---- kernel coverage: one profiled step before the census step (same kernels, no census overhead)
    def _prof_begin(self):
        from torch.profiler import ProfilerActivity, profile

        self.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
                            with_stack=False, profile_memory=False)
        self.prof.__enter__()

    def _prof_end(self, step):
        p, self.prof = self.prof, None
        p.__exit__(None, None, None)
        rec = defaultdict(lambda: dict(launches=0, aten=0, ops=defaultdict(int), outside=defaultdict(int)))
        for e in p.events():
            ks = getattr(e, "kernels", None) or []
            if not ks:
                continue
            top, aten = e, e.name.startswith("aten::")
            if aten:
                while top.cpu_parent is not None and top.cpu_parent.name.startswith("aten::"):
                    top = top.cpu_parent
            for k in ks:
                r = rec[k.name]
                r["launches"] += 1
                if aten:
                    r["aten"] += 1
                    r["ops"][top.name] += 1
                else:
                    r["outside"][e.name] += 1
        rec = {k: dict(launches=v["launches"], aten=v["aten"], ops=dict(v["ops"]), outside=dict(v["outside"]))
               for k, v in sorted(rec.items(), key=lambda x: -x[1]["launches"])}
        with open(os.path.join(self.out, f"census_kernels_step{step}.json"), "w") as f:
            json.dump(rec, f, indent=1)
        del p

    # ---- control
    def begin(self, step: int) -> None:
        if self.rank != 0:
            return
        if step == STEP - 1 and os.environ.get("NUMBUG_CENSUS_PROFILE", "0") == "1":
            self._prof_begin()
            return
        if step not in STEPS:
            return
        self._reset()
        self._hooks()
        self._turbo()
        self._te()
        census = self

        class _Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if census.depth > 0 or not census.active:
                    return func(*args, **kwargs)
                return census.aten(func, args, kwargs)

        self.mode = _Mode()
        self.mode.__enter__()
        self.active = True
        self.t0 = time.time()

    def pause(self):
        self.depth += 1

    def resume(self):
        self.depth -= 1

    def end(self, step: int) -> None:
        if getattr(self, "prof", None) is not None:
            self._prof_end(step)
            return
        if not self.active:
            return
        self.active = False
        self.mode.__exit__(None, None, None)
        for h in self.handles:
            h.remove()
        for mod, attr, fn in self.restore:
            setattr(mod, attr, fn)
        self.te_src.clear()
        self.gsrc.clear()
        self.attn_src.clear()
        self.gbytes = 0
        self.write(step, time.time() - self.t0)

    def write(self, step, secs):
        with open(os.path.join(self.out, f"census_calls_step{step}.jsonl"), "w") as f:
            for r in self.recs:
                f.write(json.dumps(r) + "\n")
        by = defaultdict(list)
        for r in self.recs:
            by[(r["cat"], r["op"])].append(r)
        types = {}
        for (cat, op), rs in sorted(by.items()):
            worst = sorted(rs, key=lambda r: -(r["rel_rms"] / max(r["floor"], 1e-30)))[:5]
            worst_z = sorted(rs, key=lambda r: -abs(r["z_blk"] if r["z_blk"] == r["z_blk"] else 0))[:5]
            types[f"{cat} {op}"] = dict(
                calls=len(rs), max_rel_rms=max(r["rel_rms"] for r in rs),
                max_abs_z_blk=max(abs(r["z_blk"]) for r in rs if r["z_blk"] == r["z_blk"]) if any(
                    r["z_blk"] == r["z_blk"] for r in rs) else None,
                min_frac_half=min(r["frac_half"] for r in rs), max_ulp=max(r["max_ulp"] for r in rs),
                worst_rel=[{k: r[k] for k in ("i", "role", "label", "shape", "rel_rms", "z_blk", "frac_half", "max_ulp")}
                           for r in worst],
                worst_z=[{k: r[k] for k in ("i", "role", "label", "shape", "rel_rms", "z_blk", "z", "z_mag_blk")}
                         for r in worst_z])
        flags = [{k: r[k] for k in ("i", "cat", "op", "role", "label", "shape", "rel_rms", "floor", "z_blk", "z",
                                    "frac_half", "max_ulp", "nonfinite_mismatch")}
                 for r in self.recs
                 if _zbad(r) or r["rel_rms"] > 10 * r["floor"] or r["nonfinite_mismatch"]]
        rn_only = [{k: r[k] for k in ("i", "cat", "op", "role", "label", "z_blk", "z_rn_blk", "bias")}
                   for r in self.recs if r["z_blk"] == r["z_blk"] and abs(r["z_blk"]) > 4 and not _zbad(r)]
        summ = dict(step=step, rank=self.rank, seconds=secs, checked=len(self.recs), rows=ROWS,
                    ops_seen=dict(self.counts), unchecked=dict(self.skipped), failed=dict(self.failed),
                    fail_msg=self.fail_msg, types=types, n_flags=len(flags), flags=flags,
                    n_z_rounding_only=len(rn_only), z_rounding_only=rn_only)
        if self.gain_recs:
            with open(os.path.join(self.out, f"census_gain_step{step}.jsonl"), "w") as f:
                for r in self.gain_recs:
                    f.write(json.dumps(r) + "\n")
            summ["gain"] = self._gain_summary()
        attn = self._attn_summary()
        if attn is not None:
            summ["attn"] = attn
            with open(os.path.join(self.out, f"census_attn_step{step}.jsonl"), "w") as f:
                for r in self.attn_recs:
                    f.write(json.dumps(r) + "\n")
        with open(os.path.join(self.out, f"census_step{step}.json"), "w") as f:
            json.dump(summ, f, indent=1)
        if attn is not None and attn["errors"] and ATTN_STRICT:
            raise RuntimeError(f"numbug census: FP8 attention check failed at step {step}: {attn['errors'][:5]}")
