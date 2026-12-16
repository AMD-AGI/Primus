###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused vs stock LoRA adapter, forward + backward, on one GPU.

Stock = what ``LoRALinear`` runs: dropout(x) -> x@A^T -> @B^T -> * scale -> y0 + .
Fused = ``peft/fused_lora.py`` (graph-split, in-place beta=1 epilogue, seeded dropout).
The frozen base GEMM is a plain ``x @ W^T`` in both arms (weights have no grad), so
the delta is the adapter only.

    python benchmark/kernel/lora/bench_fused_lora.py [--tokens 4096] [--rank 32] [--dropout 0.05]
"""

import argparse
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

_PATH = Path(__file__).resolve().parents[3] / "primus/backends/megatron/peft/fused_lora.py"
_spec = importlib.util.spec_from_file_location("fused_lora_bench", _PATH)
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)

# (name, in_features k, out_features n) for Llama-3-8B
LAYERS = [("qkv", 4096, 6144), ("proj", 4096, 4096), ("fc1", 4096, 28672), ("fc2", 14336, 4096)]


def bench(fn, iters, warmup=5, inner=10, graph=True):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--eager", action="store_true", help="time eagerly (includes host launch overhead)")
    args = ap.parse_args()

    dev, dt = "cuda", torch.bfloat16
    scale = args.alpha / args.rank
    p = args.dropout
    print(f"T={args.tokens} r={args.rank} scale={scale} dropout={p}  ({torch.cuda.get_device_name(0)})")
    print(
        f"{'op':5s} {'frozen':>9s} {'stock':>9s} {'fused':>9s} {'speedup':>8s} {'peak MB stock/fused':>20s}"
    )

    tot = [0.0, 0.0, 0.0]
    for name, k, n in LAYERS:
        w = torch.randn(n, k, device=dev, dtype=dt) * 0.02  # frozen base
        a = (torch.randn(args.rank, k, device=dev, dtype=dt) * 0.02).requires_grad_(True)
        b = (torch.randn(n, args.rank, device=dev, dtype=dt) * 0.02).requires_grad_(True)
        x = torch.randn(args.tokens, k, device=dev, dtype=dt, requires_grad=True)
        dy = torch.randn(args.tokens, n, device=dev, dtype=dt)

        def frozen():
            torch.autograd.grad(F.linear(x, w), (x,), dy)

        def stock():
            y0 = F.linear(x, w)
            xh = F.dropout(x, p, training=True) if p > 0 else x
            lora = F.linear(F.linear(xh, a), b) * scale
            torch.autograd.grad(y0 + lora, (x, a, b), dy)

        def fused():
            y0 = F.linear(x, w)
            seed = fl._new_seed() if p > 0 else 0
            out = fl.FusedLoRAFunction.apply(x, y0, a, b, scale, p, seed)
            torch.autograd.grad(out, (x, a, b), dy)

        res, peaks = [], []
        for fn in (frozen, stock, fused):
            res.append(bench(fn, args.iters, graph=not args.eager))
            # peak activation memory of one eager fwd+bwd (after warmup, so autotune scratch is excluded)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            fn()
            torch.cuda.synchronize()
            peaks.append((torch.cuda.max_memory_allocated() - base) / 2**20)
        for i in range(3):
            tot[i] += res[i]
        print(
            f"{name:5s} {res[0]:8.3f}ms {res[1]:8.3f}ms {res[2]:8.3f}ms {res[1] / res[2]:7.3f}x "
            f"{peaks[1]:9.0f} /{peaks[2]:7.0f}"
        )
    print(
        f"{'sum':5s} {tot[0]:8.3f}ms {tot[1]:8.3f}ms {tot[2]:8.3f}ms {tot[1] / tot[2]:7.3f}x   "
        f"(adapter overhead stock {100 * (tot[1] / tot[0] - 1):.1f}% -> fused {100 * (tot[2] / tot[0] - 1):.1f}%)"
    )


if __name__ == "__main__":
    main()
