###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-GPU check of turbo_gg_fp8_dgrad_backend: hipblaslt at the GPT-OSS-20B expert shapes.

For fc1 (N 5760) and fc2 (N 2880, pitch 2944), K 2880 (pitch 2944), four ragged experts of
about 32768 and 40960 rows: times all four calls (forward and dgrad of fc1 and fc2) on
Turbo's Triton kernel (forward with B3's gfx942 tiles) and on per-expert
``torch._scaled_mm`` (hipBLASLt), with a row-chunk sweep, the dgrad with its weight copy
made per call and cached; optionally with PyTorch TunableOp on the forward. Checks the
outputs against Triton, then runs forward and backward through Turbo's grouped_gemm_fp8
with the patch installed over 5 micro-batches of one cached FP8 weight. Writes a JSON to --out.
"""

import argparse
import importlib
import importlib.util
import itertools
import json
import os
import sys
import traceback

import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _ROOT)  # the patch module imports primus.core


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# By path: importing the primus.backends.megatron package pulls in Megatron-LM.
hb = _load(
    "primus/backends/megatron/core/extensions/turbo_fp8_dgrad_hipblaslt.py", "turbo_fp8_dgrad_hipblaslt"
)
B3_TILES = {(5760, 2944): (256, 256, 64), (2880, 2944): (256, 128, 128)}
SHAPES = {"fc1": (5760, 5760), "fc2": (2880, 2944)}  # N, N pitch
K, KP = 2880, 2944
LENS = {"32k": [33767, 29769, 34265, 33271], "40k": [41960, 37961, 42459, 41460]}
CHUNKS = (0, 16384, 8192)


def time_ms(fn, iters=10, warmup=3, rounds=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    meds = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(iters):
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        meds.append(ts[len(ts) // 2])
    meds.sort()
    return meds[len(meds) // 2]


def rel(u, v):
    u, v = u.float(), v.float()
    return ((u - v).norm() / v.norm()).item()


def per_expert(a, bt, sa, sb, offs, out, chunk):
    """out[rows_g] = a[rows_g] @ bt[g].t() per expert (bt[g] is K-contiguous), in row chunks."""
    for g in range(len(offs) - 1):
        s, e = offs[g], offs[g + 1]
        c = chunk or (e - s)
        for r in range(s, e, c):
            r1 = min(r + c, e)
            torch._scaled_mm(a[r:r1], bt[g].t(), scale_a=sa, scale_b=sb, out_dtype=out.dtype, out=out[r:r1])


def kernels(kernel, args):
    base_get = kernel._get_gg_fp8_tw_fwd_config

    def b3_get(*xs):
        c = base_get(*xs)
        t = B3_TILES.get((xs[1], xs[2])) if xs[6] and xs[11] == 1 and xs[4] == xs[5] else None
        return c if t is None else (*t, *c[3:])

    e4, e5 = torch.float8_e4m3fnuz, torch.float8_e5m2fnuz
    gen = torch.Generator(device="cuda").manual_seed(0)
    sa, sb = torch.tensor(0.01, device="cuda"), torch.tensor(0.02, device="cuda")
    out = {}
    for ln, lens in LENS.items():
        po = [0] + list(itertools.accumulate(lens))
        offs = torch.tensor(po, device="cuda", dtype=torch.int64)
        lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
        T, G = po[-1], len(lens)
        for name, (N, NP) in SHAPES.items():
            r = {"tflop": 2 * T * N * K / 1e12}
            a = torch.zeros(T, KP, device="cuda")
            a[:, :K] = torch.randn(T, K, device="cuda", generator=gen)
            a = a.to(e4)
            w = torch.zeros(G, NP, KP, device="cuda")
            w[:, :N, :K] = torch.randn(G, N, K, device="cuda", generator=gen)
            w = w.to(e4)
            nr = N if N != NP else None
            # forward: Triton at B3's tiles vs per-expert hipBLASLt (TN, no copy)
            kernel._get_gg_fp8_tw_fwd_config = b3_get
            tri = lambda: kernel.grouped_gemm_fp8_tensorwise_triton_kernel(
                a, w, sa, sb, offs, trans_b=True, n_real=nr
            )
            ref = tri()
            r["fwd_triton_ms"] = time_ms(tri)
            kernel._get_gg_fp8_tw_fwd_config = base_get
            y = torch.empty(T, N, device="cuda", dtype=torch.bfloat16)
            for c in CHUNKS:
                f = lambda c=c: per_expert(a, w[:, :N], sa, sb, po, y, c)
                r[f"fwd_hb_c{c}_ms"] = time_ms(f)
            f()
            r["fwd_rel_vs_triton"] = rel(y, ref)
            if args.tunableop:
                try:
                    torch.cuda.tunable.enable(True)
                    torch.cuda.tunable.tuning_enable(True)
                    torch.cuda.tunable.set_filename(os.path.join(os.path.dirname(args.out), "tunableop.csv"))
                    f = lambda: per_expert(a, w[:, :N], sa, sb, po, y, 0)
                    f()
                    torch.cuda.tunable.tuning_enable(False)
                    r["fwd_hb_tunableop_ms"] = time_ms(f)
                    r["fwd_tunableop_rel_vs_triton"] = rel(y, ref)
                except Exception:
                    r["tunableop_err"] = traceback.format_exc()[-500:]
                finally:
                    torch.cuda.tunable.enable(False)
            del y, ref
            # dgrad: go [T, NP] e5m2 (HYBRID) and e4m3, contraction over the N pitch
            for gname, gdt in (("e5m2", e5), ("e4m3", e4)):
                go = torch.zeros(T, NP, device="cuda")
                go[:, :N] = torch.randn(T, N, device="cuda", generator=gen)
                go = go.to(gdt)
                tri = lambda: kernel.grouped_gemm_fp8_tensorwise_triton_kernel(
                    go, w, sa, sb, offs, trans_b=False, n_real=K
                )
                ref = tri()
                r[f"dgrad_{gname}_triton_ms"] = time_ms(tri)
                copy = lambda: w[:, :, :K].transpose(1, 2).contiguous()
                r["wT_copy_ms"] = time_ms(copy)
                wt = copy()
                dx = torch.empty(T, K, device="cuda", dtype=torch.bfloat16)
                for c in CHUNKS:
                    r[f"dgrad_{gname}_hb_cached_c{c}_ms"] = time_ms(
                        lambda c=c: per_expert(go, wt, sa, sb, po, dx, c)
                    )
                r[f"dgrad_{gname}_hb_copy_per_call_ms"] = time_ms(
                    lambda: per_expert(go, copy(), sa, sb, po, dx, 0)
                )

                def path():
                    hb._WT_CACHE.clear()
                    return hb.dgrad_hipblaslt(go, w, sa, sb, lens_t, K, torch.bfloat16)

                o = path()
                r[f"dgrad_{gname}_rel_vs_triton"] = rel(o, ref)
                r[f"dgrad_{gname}_max_abs_vs_triton"] = (o.float() - ref.float()).abs().max().item()
                hb.dgrad_hipblaslt(go, w, sa, sb, lens_t, K, torch.bfloat16)
                r[f"dgrad_{gname}_path_cached_ms"] = time_ms(
                    lambda: hb.dgrad_hipblaslt(go, w, sa, sb, lens_t, K, torch.bfloat16)
                )
                # 5 micro-batches share one copy: copy amortized over 5 calls
                r[f"dgrad_{gname}_ratio_cached"] = (
                    r[f"dgrad_{gname}_path_cached_ms"] / r[f"dgrad_{gname}_triton_ms"]
                )
                r[f"dgrad_{gname}_ratio_5mb"] = (
                    r[f"dgrad_{gname}_path_cached_ms"] + r["wT_copy_ms"] / 5
                ) / r[f"dgrad_{gname}_triton_ms"]
                del go, wt, dx, ref, o
            hb._WT_CACHE.clear()
            r["fwd_ratio_best"] = min(r[f"fwd_hb_c{c}_ms"] for c in CHUNKS) / r["fwd_triton_ms"]
            out[f"{ln}/{name}"] = r
            print(ln, name, json.dumps(r), flush=True)
            del a, w
    return out


def public_op(args):
    """Forward + backward through Turbo's grouped_gemm_fp8 with one pre-quantized weight used by
    5 micro-batches, with and without the patch: outputs and wgrad bitwise, dgrad within FP32
    accumulation order, the copy made once."""
    import primus_turbo.pytorch as turbo
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScalingGranularity,
    )
    from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
    from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

    res = {}
    try:
        patch = _load(
            "primus/backends/megatron/patches/turbo/gg_fp8_dgrad_backend_patches.py",
            "gg_fp8_dgrad_backend_patches",
        )
    except Exception as ex:
        res["patch_import_error"] = repr(ex)[:300]
        return res
    TW = ScalingGranularity.TENSORWISE
    mods = [importlib.import_module(m) for m in patch._IMPL_USERS]
    orig = {m: getattr(m, "grouped_gemm_fp8_impl", None) for m in mods}
    calls = {"hb": 0, "copies": 0}
    transposed_weight = hb.transposed_weight

    def counted(*a, **k):
        calls["hb"] += 1
        return hb.dgrad_hipblaslt(*a, **k)

    def counted_copy(b, n_out):
        hit = hb._WT_CACHE.get(id(b))
        wt = transposed_weight(b, n_out)
        calls["copies"] += hit is None or hit[2] is not wt
        return wt

    hb.transposed_weight = counted_copy

    gen = torch.Generator(device="cuda").manual_seed(2)
    lens = LENS["32k"]
    lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
    for fmt in (Format.HYBRID, Format.E4M3):
        cfg = Float8QuantConfig(format=fmt, granularity=TW)
        for name, (N, NP) in SHAPES.items():
            x = torch.randn(sum(lens), K, device="cuda", dtype=torch.bfloat16, generator=gen)
            w = torch.randn(len(lens), N, K, device="cuda", dtype=torch.bfloat16, generator=gen) / K**0.5
            dy = torch.randn(sum(lens), N, device="cuda", dtype=torch.bfloat16, generator=gen)
            qw = QuantizedTensor.quantize(
                w, _get_fp8_dtype(fmt, True), TW, axis=-1, pad_align_last=128, pad_align_penultimate=128
            )
            runs, ms = [], []
            for patched in (False, True):
                for m, fn in orig.items():
                    if fn is not None:
                        m.grouped_gemm_fp8_impl = fn
                if patched:
                    hb._WT_CACHE.clear()
                    patch.install(counted, TW.value)
                calls["hb"] = calls["copies"] = 0

                def step():
                    xg = x.clone().requires_grad_(True)
                    y = turbo.ops.grouped_gemm_fp8(xg, qw, lens_t, trans_b=True, config=cfg)
                    y.backward(dy)
                    return y.detach(), xg.grad

                outs = [step() for _ in range(5)]
                torch.cuda.synchronize()
                runs.append((outs, calls["hb"], calls["copies"]))
                ms.append(time_ms(step, iters=5, warmup=1, rounds=3))
            for m, fn in orig.items():
                if fn is not None:
                    m.grouped_gemm_fp8_impl = fn
            (o0, _, _), (o1, n_hb, n_copies) = runs
            res[f"{fmt.name}/{name}"] = {
                "fwd_bitwise": all(torch.equal(a[0], b[0]) for a, b in zip(o0, o1)),
                "dgrad_rel": max(rel(b[1], a[1]) for a, b in zip(o0, o1)),
                "dgrad_max_abs": max(
                    (b[1].float() - a[1].float()).abs().max().item() for a, b in zip(o0, o1)
                ),
                "hipblaslt_calls_in_5_steps": n_hb,
                "weight_copies_in_5_steps": n_copies,
                "fwd_bwd_ms": ms,
            }
            print("public_op", fmt.name, name, res[f"{fmt.name}/{name}"], flush=True)
            del x, w, dy, qw
    hb._WT_CACHE.clear()
    hb.transposed_weight = transposed_weight
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out", default=os.path.join(os.environ.get("BUILD_OUT", "."), "gg_fp8_dgrad_hipblaslt.json")
    )
    p.add_argument("--tunableop", action="store_true")
    p.add_argument("--public-op-only", action="store_true")
    args = p.parse_args()
    import primus_turbo.pytorch  # noqa: F401  (import order: avoids a circular import in Turbo)
    from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as kernel

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    res = {"device": torch.cuda.get_device_properties(0).gcnArchName, "torch": torch.__version__}
    if not args.public_op_only:
        res["calls"] = kernels(kernel, args)
    res["public_op"] = public_op(args)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
