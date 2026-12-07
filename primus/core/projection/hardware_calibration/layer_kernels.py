###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The memory-bound kernels of a transformer layer, run stand-alone.

A workload to profile with hardware counters when profiling the training run itself is not practical.  The two
traffic counters are collected in separate runs (a GPU may not be able to collect both at once), into
subdirectories of one profile directory::

    for c in FETCH_SIZE WRITE_SIZE; do
      rocprofv3 --pmc $c --kernel-trace --output-format csv -d DIR/$c -- \\
        python -m primus.core.projection.hardware_calibration.layer_kernels --hidden 4096 --tokens 65536 --only layer
    done

    python -m primus.core.projection.hardware_calibration.counter_bandwidth DIR

It runs the two STREAM kernels that bracket a streaming load (copy, triad) and then the kernels a layer spends
its memory-bound time in -- RMSNorm, the residual add, SwiGLU, RoPE, the attention layout copy and a precision
cast -- at the activation size of the model (``tokens x hidden``).  Each is timed, so that without counters the
script still reports a nominal bandwidth: the bytes the kernel has to move over its time.  With counters, the
profile holds the bytes each GPU kernel really moved.

Only ``torch`` is needed, so the file can be copied to a host and run on its own.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Callable, Dict, List, Tuple


def _sync(torch, device) -> None:
    torch.cuda.synchronize(device)


def build_kernels(torch, device, hidden: int, tokens: int, heads: int, ffn: int, dtype) -> Dict[str, Tuple]:
    """``name -> (callable, bytes the kernel must read and write)``."""
    import torch.nn.functional as F

    elem = torch.empty((), dtype=dtype).element_size()
    act = tokens * hidden * elem
    x = torch.randn(tokens, hidden, device=device, dtype=dtype)
    y = torch.randn(tokens, hidden, device=device, dtype=dtype)
    z = torch.empty_like(x)
    w = torch.ones(hidden, device=device, dtype=dtype)
    gate = torch.randn(tokens, ffn, device=device, dtype=dtype)
    up = torch.randn(tokens, ffn, device=device, dtype=dtype)
    half = hidden // heads // 2
    cos = torch.randn(tokens, 1, half, 1, device=device, dtype=dtype)
    sin = torch.randn(tokens, 1, half, 1, device=device, dtype=dtype)
    seq = max(1, min(tokens, 4096))
    batch = max(1, tokens // seq)
    used = batch * seq
    n = 1024**3 // 4
    a = torch.full((n,), 1.0, device=device)
    b = torch.full((n,), 2.0, device=device)
    c = torch.zeros(n, device=device)

    def rms_norm():
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dtype) * w

    def rope():
        pair = x.view(tokens, heads, half, 2)
        rot = torch.stack((-pair[..., 1], pair[..., 0]), dim=-1)
        return pair * cos + rot * sin

    def layout_copy():
        return x[:used].view(batch, seq, heads, hidden // heads).transpose(1, 2).contiguous()

    stream = n * 4
    return {
        "stream_copy": (lambda: c.copy_(a), 2 * stream),
        "stream_triad": (lambda: torch.add(b, c, alpha=3.0, out=a), 3 * stream),
        "residual_add": (lambda: torch.add(x, y, out=z), 3 * act),
        "rms_norm": (rms_norm, 2 * act),
        "swiglu": (lambda: F.silu(gate) * up, 3 * tokens * ffn * elem),
        "rope": (rope, 2 * act),
        "layout_copy": (layout_copy, 2 * used * hidden * elem),
        "cast_fp32": (lambda: x.float(), act + tokens * hidden * 4),
    }


def run(
    hidden: int = 4096,
    tokens: int = 65536,
    heads: int = 32,
    ffn: int = 0,
    dtype: str = "bf16",
    seconds: float = 2.0,
    device_index: int = 0,
    only: str = "",
) -> List[Dict[str, float]]:
    import torch

    device = torch.device("cuda", device_index)
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    kernels = build_kernels(torch, device, hidden, tokens, heads, ffn or 2 * hidden, torch_dtype)
    wanted = [k.strip() for k in only.split(",") if k.strip()]
    if "layer" in wanted:
        # The layer's own kernels, without the two STREAM kernels.
        wanted = [k for k in wanted if k != "layer"] + [k for k in kernels if not k.startswith("stream_")]
    rows = []
    for name, (fn, nbytes) in kernels.items():
        if wanted and name not in wanted:
            continue
        for _ in range(3):
            fn()
        _sync(torch, device)
        best, calls, start = float("inf"), 0, time.perf_counter()
        while time.perf_counter() - start < seconds or calls < 3:
            t0 = time.perf_counter()
            fn()
            _sync(torch, device)
            best = min(best, time.perf_counter() - t0)
            calls += 1
        rows.append(
            {"kernel": name, "calls": calls, "best_ms": best * 1e3, "nominal_gbps": nbytes / best / 1e9}
        )
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=65536, help="batch x sequence length of one activation")
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--ffn", type=int, default=0, help="SwiGLU width (default 2 x hidden)")
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--seconds", type=float, default=2.0, help="per kernel")
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--only", default="", help="comma-separated kernel names; 'layer' selects all but the STREAM kernels"
    )
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    rows = run(
        args.hidden, args.tokens, args.heads, args.ffn, args.dtype, args.seconds, args.device, args.only
    )
    for r in rows:
        print(
            f"{r['kernel']:<14} {r['calls']:>6} calls  best {r['best_ms']:>8.3f} ms  "
            f"nominal {r['nominal_gbps']:>7.0f} GB/s"
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    return 0


Kernel = Callable[[], object]

if __name__ == "__main__":
    raise SystemExit(main())
