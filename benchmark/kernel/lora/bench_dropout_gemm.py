###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-kernel benchmark of the dropout-fused skinny GEMMs vs their torch composition.

    fwd    S  = dropout(x) @ A^T      vs  seeded_dropout(x) ; mm
    wgrad  dA = dS^T @ dropout(x)     vs  mm(dS^T, x_hat)           (x_hat already materialised)
    dgrad  dX = mask * (dS @ A)       vs  seeded_dropout(mm(dS, A))

Each kernel is checked against its torch composition before it is timed.  Also prints achieved HBM bandwidth
against the bytes the kernel must move (roofline view) and the tile config in use on this device.

    python benchmark/kernel/lora/bench_dropout_gemm.py [--tokens 8192] [--rank 32] [--dropout 0.05]
"""

import argparse

import torch
from _timing import bench_arms, load_fused_lora

fl = load_fused_lora()

KS = [4096, 14336]  # input dims of qkv/proj/fc1 and fc2 for Llama-3-8B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--peak-gbps", type=float, default=8000.0, help="HBM peak for the roofline column")
    args = ap.parse_args()

    t, r, p = args.tokens, args.rank, args.dropout
    seed = torch.tensor([1234], dtype=torch.int32, device="cuda")
    dt = torch.bfloat16
    tiles = fl._kernel_tiles(r, dt, "cuda")
    if tiles is None:
        raise SystemExit(f"no Triton tile config fits rank {r} on {torch.cuda.get_device_name(0)}")
    print(f"T={t} r={r} p={p}  ({torch.cuda.get_device_name(0)}), roofline at {args.peak_gbps:.0f} GB/s")
    print(f"tiles: {tiles}")
    print(
        f"{'k':>6s} {'kernel':6s} {'torch us':>9s} {'triton us':>10s} {'speedup':>8s} {'GB/s':>7s} {'%peak':>6s}"
    )
    mode = None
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
            ),
            (
                "wgrad",
                lambda: torch.mm(ds.t(), xh),
                lambda: fl.dropout_wgrad_a(x, ds, r, p, seed),
                x.numel() * 2 + t * r * 2,  # read x once (+ small ds)
            ),
            (
                "dgrad",
                lambda: fl.seeded_dropout(torch.mm(ds, a), p, seed),
                lambda: fl.dropout_dgrad_x(ds, a, p, seed),
                t * k * 2 + t * r * 2,  # write dX once
            ),
        ]
        for name, ref, ker, nbytes in rows:
            want, got = ref().float(), ker().float()
            err = float((got - want).norm() / (want.norm() + 1e-30))
            assert err < 2e-2, f"{name} kernel differs from its torch composition: relative error {err:.3g}"
            (ref_ms, ker_ms), graphed = bench_arms((ref, ker), args.iters, warmup=10)
            mode = "CUDA graph" if graphed else "eager"
            ref_us, ker_us = ref_ms * 1e3, ker_ms * 1e3
            gbps = nbytes / (ker_us * 1e-6) / 1e9
            print(
                f"{k:6d} {name:6s} {ref_us:9.1f} {ker_us:10.1f} {ref_us / ker_us:7.2f}x "
                f"{gbps:7.0f} {100 * gbps / args.peak_gbps:5.0f}%"
            )
    print(f"timing mode: {mode}")


if __name__ == "__main__":
    main()
