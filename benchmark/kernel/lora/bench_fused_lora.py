###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused vs stock LoRA adapter, forward + backward, on one GPU.

Stock = what ``LoRALinear`` runs: dropout(x) -> x@A^T -> @B^T -> * scale -> y0 + .
Fused = ``peft/fused_lora.py`` (graph-split, beta=1 epilogue, seeded dropout).
The frozen base GEMM is a plain ``x @ W^T`` in both arms (weights have no grad), so
the delta is the adapter only.  The fused arm uses a device-side seed, as training does.
Before timing, the fused output and gradients are checked against the stock math with
the same dropout mask.

    python benchmark/kernel/lora/bench_fused_lora.py [--tokens 4096] [--rank 32] [--dropout 0.05]
"""

import argparse

import torch
import torch.nn.functional as F
from _timing import bench_arms, load_fused_lora

fl = load_fused_lora()

# (name, in_features k, out_features n) for Llama-3-8B
LAYERS = [("qkv", 4096, 6144), ("proj", 4096, 4096), ("fc1", 4096, 28672), ("fc2", 14336, 4096)]


def check_fused_matches_stock(x, w, a, b, scale, p):
    """Fused vs stock math with the same (seeded) dropout mask: output and all three gradients."""
    seed = torch.tensor([1234], dtype=torch.int32, device=x.device)
    mask = fl.seeded_dropout(torch.ones_like(x), p, seed) if p > 0 else torch.ones_like(x)
    dy = torch.randn(x.shape[0], w.shape[0], device=x.device, dtype=x.dtype)
    ins_f = [t.detach().clone().requires_grad_(True) for t in (x, a, b)]
    ins_r = [t.detach().float().requires_grad_(True) for t in (x, a, b)]
    out_f = fl.FusedLoRAFunction.apply(F.linear(ins_f[0], w), ins_f[0], ins_f[1], ins_f[2], scale, p, seed)
    out_r = (
        F.linear(ins_r[0], w.float())
        + F.linear(F.linear(ins_r[0] * mask.float(), ins_r[1]), ins_r[2]) * scale
    )
    grads_f = torch.autograd.grad(out_f, ins_f, dy)
    grads_r = torch.autograd.grad(out_r, ins_r, dy.float())
    for name, f, r in zip(("y", "dx", "dA", "dB"), (out_f, *grads_f), (out_r, *grads_r)):
        f, r = f.detach().float(), r.detach()
        err = float((f - r).norm() / (r.norm() + 1e-30))
        assert err < 2e-2, f"fused {name} differs from the stock math: relative error {err:.3g}"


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
    tiles = fl._kernel_tiles(args.rank, dt, dev) if p > 0 else None
    print(f"T={args.tokens} r={args.rank} scale={scale} dropout={p}  ({torch.cuda.get_device_name(0)})")
    if p > 0:
        print(f"dropout GEMM tiles: {tiles if tiles is not None else 'none fit (torch dropout path)'}")
    print(
        f"{'op':5s} {'frozen':>9s} {'stock':>9s} {'fused':>9s} {'speedup':>8s} {'peak MB stock/fused':>20s}"
    )

    tot = [0.0, 0.0, 0.0]
    mode = None
    for name, k, n in LAYERS:
        w = torch.randn(n, k, device=dev, dtype=dt) * 0.02  # frozen base
        a = (torch.randn(args.rank, k, device=dev, dtype=dt) * 0.02).requires_grad_(True)
        b = (torch.randn(n, args.rank, device=dev, dtype=dt) * 0.02).requires_grad_(True)
        x = torch.randn(args.tokens, k, device=dev, dtype=dt, requires_grad=True)
        dy = torch.randn(args.tokens, n, device=dev, dtype=dt)
        check_fused_matches_stock(x, w, a, b, scale, p)

        def frozen():
            torch.autograd.grad(F.linear(x, w), (x,), dy)

        def stock():
            y0 = F.linear(x, w)
            xh = F.dropout(x, p, training=True) if p > 0 else x
            lora = F.linear(F.linear(xh, a), b) * scale
            torch.autograd.grad(y0 + lora, (x, a, b), dy)

        def fused():
            y0 = F.linear(x, w)
            seed = fl._new_seed_tensor(x.device) if p > 0 else 0
            out = fl.FusedLoRAFunction.apply(y0, x, a, b, scale, p, seed)
            torch.autograd.grad(out, (x, a, b), dy)

        res, graphed = bench_arms((frozen, stock, fused), args.iters, graph=not args.eager)
        mode = "CUDA graph" if graphed else "eager"
        peaks = []
        for fn in (frozen, stock, fused):
            # peak activation memory of one eager fwd+bwd (after warmup)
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
    print(f"timing mode: {mode}")


if __name__ == "__main__":
    main()
