###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-kernel benchmark of the dropout-fused skinny GEMMs vs their torch composition.

    fwd    S  = dropout(x) @ A^T      vs  seeded_dropout(x) ; mm
    wgrad  dA = dS^T @ dropout(x)     vs  mm(dS^T, x_hat)           (x_hat already materialised)
    dgrad  dX = mask * (dS @ A)       vs  seeded_dropout(mm(dS, A))

Also prints achieved HBM bandwidth against the bytes the kernel must move (roofline view).

    python benchmark/kernel/lora/bench_dropout_gemm.py [--tokens 8192] [--rank 32] [--dropout 0.05]
"""

import argparse
import importlib.util
from pathlib import Path

import torch

_PATH = Path(__file__).resolve().parents[3] / "primus/backends/megatron/peft/fused_lora.py"
_spec = importlib.util.spec_from_file_location("fused_lora_bench_dg", _PATH)
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)

KS = [4096, 14336]  # input dims of qkv/proj/fc1 and fc2 for Llama-3-8B


def bench_ms(fn, iters, warmup=5, inner=10, graph=True):
    """Mean GPU time per call in ms.  Uses a CUDA graph (``inner`` calls per replay) so host-side launch
    overhead (Triton launches are ~10us each from Python) does not pollute the numbers; falls back to eager.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    runner, per = fn, 1
    if graph:
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(inner):
                    fn()
            runner, per = g.replay, inner
            for _ in range(3):
                runner()
        except Exception as e:  # pragma: no cover
            print(f"  (cuda graph capture failed: {type(e).__name__}: {str(e)[:60]}; timing eagerly)")
            runner, per = fn, 1
    torch.cuda.synchronize()
    reps = max(1, iters // per)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        runner()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / (reps * per)


def bench(fn, iters=100, warmup=10):
    return bench_ms(fn, iters, warmup) * 1e3  # us


def best(kernel):
    cfg = getattr(kernel, "best_config", None)
    return "" if cfg is None else f"  cfg[{cfg.kwargs} w={cfg.num_warps}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--peak-gbps", type=float, default=8000.0, help="HBM peak for the roofline column")
    args = ap.parse_args()

    t, r, p, seed = args.tokens, args.rank, args.dropout, 1234
    dt = torch.bfloat16
    print(f"T={t} r={r} p={p}  ({torch.cuda.get_device_name(0)}), roofline at {args.peak_gbps:.0f} GB/s")
    print(
        f"{'k':>6s} {'kernel':6s} {'torch us':>9s} {'triton us':>10s} {'speedup':>8s} {'GB/s':>7s} {'%peak':>6s}"
    )
    for k in KS:
        x = torch.randn(t, k, device="cuda", dtype=dt)
        a = torch.randn(r, k, device="cuda", dtype=dt) * 0.1
        ds = torch.randn(t, r, device="cuda", dtype=dt)
        xh = fl.seeded_dropout(x, p, seed)

        rows = [
            (
                "fwd",
                lambda: torch.mm(fl.seeded_dropout(x, p, seed), a.t()),
                lambda: fl.dropout_down_proj(x, a, p, seed),
                x.numel() * 2 + t * r * 2,  # read x once, write S
                fl._dropout_down_kernel,
            ),
            (
                "wgrad",
                lambda: torch.mm(ds.t(), xh),
                lambda: fl.dropout_wgrad_a(x, ds, r, p, seed),
                x.numel() * 2 + t * r * 2,  # read x once (+ small ds)
                fl._dropout_wgrad_a_kernel,
            ),
            (
                "dgrad",
                lambda: fl.seeded_dropout(torch.mm(ds, a), p, seed),
                lambda: fl.dropout_dgrad_x(ds, a, p, seed),
                t * k * 2 + t * r * 2,  # write dX once
                fl._dropout_dgrad_x_kernel,
            ),
        ]
        for name, ref, ker, nbytes, kobj in rows:
            ref_us, ker_us = bench(ref, args.iters), bench(ker, args.iters)
            gbps = nbytes / (ker_us * 1e-6) / 1e9
            print(
                f"{k:6d} {name:6s} {ref_us:9.1f} {ker_us:10.1f} {ref_us / ker_us:7.2f}x "
                f"{gbps:7.0f} {100 * gbps / args.peak_gbps:5.0f}%{best(kobj)}"
            )


if __name__ == "__main__":
    main()
