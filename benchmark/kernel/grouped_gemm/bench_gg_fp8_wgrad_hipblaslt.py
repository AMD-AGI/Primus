###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-GPU check of turbo_gg_fp8_wgrad_backend: hipblaslt at the GPT-OSS-20B expert shapes.

For fc1 (N 5760) and fc2 (N 2880), K 2880 (padded to 2944 by Turbo), four experts with
ragged rows around 32768 and 40960, HYBRID and E4M3: times Turbo's Triton variable-K
wgrad at beta=0 (what the backward runs), the hipBLASLt path (transposes + per-expert
_scaled_mm), each part alone, Turbo's own hipBLASLt variable-K kernel on unpadded
copies, and which variable-K backends Turbo's dispatcher would consider; checks the
outputs against Triton and an FP32 reference. Writes a JSON to --out.
"""

import argparse
import importlib.util
import json
import os

import torch

# Loaded by path: importing the primus.backends.megatron package pulls in Megatron-LM.
_MOD = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../../primus/backends/megatron/core/extensions/turbo_fp8_wgrad_hipblaslt.py",
)
_spec = importlib.util.spec_from_file_location("turbo_fp8_wgrad_hipblaslt", _MOD)
hb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hb)

SHAPES = {"fc1": 5760, "fc2": 2880}
K_REAL = 2880
LENS = {"32k": [33768, 29768, 34268, 33268], "40k": [41960, 37960, 42460, 41460]}


def time_ms(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out", default=os.path.join(os.environ.get("BUILD_OUT", "."), "gg_fp8_wgrad_hipblaslt.json")
    )
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()

    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScalingGranularity,
    )
    from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
    from primus_turbo.pytorch.core.utils import is_gfx942
    from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_fp8_impl as impl
    from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

    dev = torch.cuda.get_device_properties(0)
    res = {"device": dev.gcnArchName, "is_gfx942": is_gfx942(), "cases": {}}
    gen = torch.Generator(device="cuda").manual_seed(0)
    TW = ScalingGranularity.TENSORWISE
    for ln, lens in LENS.items():
        lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
        offs = torch.zeros(len(lens) + 1, device="cuda", dtype=torch.int64)
        offs[1:] = torch.cumsum(lens_t, 0)
        T = sum(lens)
        for name, N in SHAPES.items():
            x = torch.randn(T, K_REAL, device="cuda", dtype=torch.bfloat16, generator=gen)
            dy = torch.randn(T, N, device="cuda", dtype=torch.bfloat16, generator=gen) * 1e-3
            for fmt in (Format.HYBRID, Format.E4M3):
                # The operands exactly as Turbo's backward holds them.
                qa = QuantizedTensor.quantize(
                    x, _get_fp8_dtype(fmt, True), TW, axis=-1, group_lens=lens_t, pad_align_last=128
                )
                qg = QuantizedTensor.quantize(
                    dy, _get_fp8_dtype(fmt, False), TW, axis=-1, group_lens=lens_t, pad_align_last=128
                )
                a8, as_, g8, gs = qa.qdata, qa.scale_inv, qg.qdata, qg.scale_inv
                n_pitch, k_pitch = g8.shape[-1], a8.shape[-1]
                for out_dtype in (torch.bfloat16, torch.float32):
                    key = f"{ln}/{name}/{fmt.name}/{str(out_dtype)[6:]}"
                    kw = dict(
                        a=a8,
                        b=g8,
                        a_scales=as_,
                        b_scales=gs,
                        group_lens=lens_t,
                        group_offs=offs,
                        trans_a=True,
                        trans_b=False,
                        trans_c=True,
                        out_dtype=out_dtype,
                        granularity=TW,
                        num_cu=None,
                        maybe_pre_sync=False,
                        m_real=(N if N != n_pitch else None),
                        n_real=(K_REAL if K_REAL != k_pitch else None),
                    )
                    can = {
                        b.name: bool(e.impl.can_handle(**kw))
                        for b, e in impl.GroupedGEMMFP8VariableKKernelDispatcher._backends.items()
                    }
                    auto = [
                        b.name
                        for b, e in impl.GroupedGEMMFP8VariableKKernelDispatcher._backends.items()
                        if e.autotune and can[b.name]
                    ]
                    triton_call = lambda: impl.GroupedGEMMFP8VariableKTritonBackend.execute(**kw)
                    hb_call = lambda: hb.wgrad_hipblaslt(g8, a8, gs, as_, lens_t, offs, N, K_REAL, out_dtype)
                    poffs = hb.padded_offsets(lens)
                    pd = torch.tensor(poffs, device="cuda", dtype=torch.int64)
                    tr_call = lambda: (
                        hb.transpose_grouped(g8, offs, pd, poffs[-1], N),
                        hb.transpose_grouped(a8, offs, pd, poffs[-1], K_REAL),
                    )
                    go_t, a_t = tr_call()
                    o = torch.empty(len(lens), N, K_REAL, device="cuda", dtype=out_dtype)

                    def mm_call():
                        for g in range(len(lens)):
                            s, e = poffs[g], poffs[g + 1]
                            torch._scaled_mm(
                                go_t[:, s:e],
                                a_t[:, s:e].t(),
                                scale_a=gs,
                                scale_b=as_,
                                out_dtype=out_dtype,
                                out=o[g],
                            )

                    # Turbo's own hipBLASLt grouped variable-K on unpadded contiguous copies (for reference).
                    a8u, g8u = a8[:, :K_REAL].contiguous(), g8[:, :N].contiguous()
                    kwu = dict(kw, a=a8u, b=g8u, m_real=None, n_real=None)
                    turbo_hb_call = lambda: impl.GroupedGEMMFP8VariableKHipblasltBackend.execute(**kwu)
                    arms = {
                        "triton": triton_call,
                        "hipblaslt_total": hb_call,
                        "transposes": tr_call,
                        "scaled_mm": mm_call,
                        "turbo_hipblaslt_unpadded": turbo_hb_call,
                    }
                    times, errs = {k: [] for k in arms}, {}
                    for k, f in arms.items():
                        try:
                            f()
                            torch.cuda.synchronize()
                        except Exception as ex:
                            errs[k] = repr(ex)[:400]
                    for _ in range(args.rounds):
                        for k, f in arms.items():
                            if k not in errs:
                                times[k].append(time_ms(f, iters=10, warmup=2))
                    med = {k: sorted(v)[len(v) // 2] for k, v in times.items() if v}
                    ref_t = triton_call().float()
                    out_h = hb_call().float()
                    g0 = lens[0]
                    ref32 = (g8[:g0, :N].float().t() @ a8[:g0, :K_REAL].float()) * gs * as_
                    rel = lambda u, v: ((u - v).norm() / v.norm()).item()
                    case = {
                        "ms": med,
                        "errors": errs,
                        "can_handle": can,
                        "autotune_candidates": auto,
                        "ratio_hipblaslt_vs_triton": med.get("hipblaslt_total", float("nan")) / med["triton"],
                        "tflops_triton": 2 * N * K_REAL * T / med["triton"] / 1e9,
                        "tflops_scaled_mm": (
                            2 * N * K_REAL * T / med["scaled_mm"] / 1e9 if "scaled_mm" in med else None
                        ),
                        "rel_hipblaslt_vs_triton": rel(out_h, ref_t),
                        "rel_triton_vs_fp32_g0": rel(ref_t[0], ref32),
                        "rel_hipblaslt_vs_fp32_g0": rel(out_h[0], ref32),
                        "max_abs_diff_vs_triton": (out_h - ref_t).abs().max().item(),
                        "extra_bytes": (N + K_REAL) * poffs[-1],
                    }
                    if "turbo_hipblaslt_unpadded" not in errs:
                        case["rel_turbo_hipblaslt_vs_triton"] = rel(turbo_hb_call().float(), ref_t)
                    res["cases"][key] = case
                    print(key, json.dumps(case), flush=True)
                    del go_t, a_t, o, a8u, g8u
            del x, dy
    res["sweep"] = sweep(args, impl, QuantizedTensor, _get_fp8_dtype, Format, TW)
    res["public_op"] = public_op(Float8QuantConfig, Format, TW)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


def sweep(args, impl, QuantizedTensor, _get_fp8_dtype, Format, TW):
    """Row chunk and transpose tile against Triton, HYBRID, bf16 out, both row counts."""
    out = {}
    gen = torch.Generator(device="cuda").manual_seed(1)
    chunks = [0, 2880, 1920, 1440]
    tiles = [(64, 64, 4), (128, 64, 4), (128, 128, 8), (256, 64, 8)]
    default = (hb.ROW_CHUNK, hb.TRANSPOSE_TILE)
    for ln, lens in LENS.items():
        lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
        offs = torch.zeros(len(lens) + 1, device="cuda", dtype=torch.int64)
        offs[1:] = torch.cumsum(lens_t, 0)
        T = sum(lens)
        for name, N in SHAPES.items():
            x = torch.randn(T, K_REAL, device="cuda", dtype=torch.bfloat16, generator=gen)
            dy = torch.randn(T, N, device="cuda", dtype=torch.bfloat16, generator=gen) * 1e-3
            qa = QuantizedTensor.quantize(
                x, _get_fp8_dtype(Format.HYBRID, True), TW, axis=-1, group_lens=lens_t, pad_align_last=128
            )
            qg = QuantizedTensor.quantize(
                dy, _get_fp8_dtype(Format.HYBRID, False), TW, axis=-1, group_lens=lens_t, pad_align_last=128
            )
            a8, as_, g8, gs = qa.qdata, qa.scale_inv, qg.qdata, qg.scale_inv
            kw = dict(
                a=a8,
                b=g8,
                a_scales=as_,
                b_scales=gs,
                group_lens=lens_t,
                group_offs=offs,
                trans_a=True,
                trans_b=False,
                trans_c=True,
                out_dtype=torch.bfloat16,
                granularity=TW,
                num_cu=None,
                maybe_pre_sync=False,
                m_real=(N if N != g8.shape[-1] else None),
                n_real=(K_REAL if K_REAL != a8.shape[-1] else None),
            )
            ref = impl.GroupedGEMMFP8VariableKTritonBackend.execute(**kw).float()
            arms = {"triton": lambda: impl.GroupedGEMMFP8VariableKTritonBackend.execute(**kw)}
            confs = {f"chunk{c}": (c, default[1]) for c in chunks}
            confs.update({"tile" + "x".join(map(str, t)): (default[0], t) for t in tiles})
            for k, (c, t) in confs.items():

                def run(c=c, t=t):
                    hb.ROW_CHUNK, hb.TRANSPOSE_TILE = c, t
                    return hb.wgrad_hipblaslt(g8, a8, gs, as_, lens_t, offs, N, K_REAL, torch.bfloat16)

                arms[k] = run
            times, rel = {k: [] for k in arms}, {}
            for k, f in arms.items():
                o = f().float()
                rel[k] = ((o - ref).norm() / ref.norm()).item()
            for _ in range(args.rounds):
                for k, f in arms.items():
                    times[k].append(time_ms(f, iters=10, warmup=2))
            hb.ROW_CHUNK, hb.TRANSPOSE_TILE = default
            med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
            out[f"{ln}/{name}"] = {
                "ms": med,
                "ratio": {k: v / med["triton"] for k, v in med.items()},
                "rel_vs_triton": rel,
            }
            print("sweep", ln, name, json.dumps(out[f"{ln}/{name}"]), flush=True)
            del x, dy, qa, qg
    return out


def public_op(Float8QuantConfig, Format, TW):
    """Forward and backward through Turbo's grouped_gemm_fp8 with the patch's wrapper installed,
    against Turbo alone: outputs and dgrad bitwise, wgrad within accumulation order; peak memory."""
    import primus_turbo.pytorch as turbo

    ops = importlib.import_module("primus_turbo.pytorch.ops.grouped_gemm_fp8")

    spec = importlib.util.spec_from_file_location(
        "gg_fp8_wgrad_backend_patches",
        os.path.join(os.path.dirname(_MOD), "../../patches/turbo/gg_fp8_wgrad_backend_patches.py"),
    )
    res = {}
    try:
        patch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patch)
        wrap = lambda fn: patch.wrap_variable_k(fn, hb.wgrad_hipblaslt, TW.value)
    except Exception as ex:  # the patch module imports primus.core; inline the same routing then
        res["patch_import_error"] = repr(ex)[:300]
        return res
    gen = torch.Generator(device="cuda").manual_seed(2)
    base = ops._grouped_gemm_fp8_variable_k_impl_wrapper
    lens = LENS["32k"]
    lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
    for fmt in (Format.HYBRID, Format.E4M3):
        cfg = Float8QuantConfig(format=fmt, granularity=TW)
        for name, N in SHAPES.items():
            x = torch.randn(sum(lens), K_REAL, device="cuda", dtype=torch.bfloat16, generator=gen)
            w = (
                torch.randn(len(lens), N, K_REAL, device="cuda", dtype=torch.bfloat16, generator=gen)
                / K_REAL**0.5
            )
            dy = torch.randn(sum(lens), N, device="cuda", dtype=torch.bfloat16, generator=gen)
            outs, peaks, ms = [], [], []
            for fn in (base, wrap(base)):
                ops._grouped_gemm_fp8_variable_k_impl_wrapper = fn
                xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)

                def step():
                    xg.grad = wg.grad = None
                    y = turbo.ops.grouped_gemm_fp8(xg, wg, lens_t, trans_b=True, config=cfg)
                    y.backward(dy)
                    return y

                y = step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                step()
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - before)
                ms.append(time_ms(step, iters=10, warmup=2))
                outs.append((y.detach(), xg.grad.clone(), wg.grad.clone()))
            ops._grouped_gemm_fp8_variable_k_impl_wrapper = base
            wr = outs[0][2].float()
            res[f"{fmt.name}/{name}"] = {
                "fwd_bitwise": bool(torch.equal(outs[0][0], outs[1][0])),
                "dgrad_bitwise": bool(torch.equal(outs[0][1], outs[1][1])),
                "wgrad_rel": ((outs[1][2].float() - wr).norm() / wr.norm()).item(),
                "wgrad_max_abs": (outs[1][2].float() - wr).abs().max().item(),
                "wgrad_dtype": str(outs[1][2].dtype),
                "peak_extra_bytes": [peaks[0], peaks[1]],
                "fwd_bwd_ms": ms,
            }
            print("public_op", fmt.name, name, res[f"{fmt.name}/{name}"], flush=True)
    return res


if __name__ == "__main__":
    main()
