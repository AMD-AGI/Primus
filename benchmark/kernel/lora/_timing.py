###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shared helpers for the fused LoRA kernel benchmarks."""

import importlib.util
from pathlib import Path

import torch

_FUSED_LORA = Path(__file__).resolve().parents[3] / "primus/backends/megatron/peft/fused_lora.py"


def load_fused_lora():
    """Load ``peft/fused_lora.py`` by path (it only needs torch + triton, not Megatron / TE)."""
    spec = importlib.util.spec_from_file_location("fused_lora_bench", _FUSED_LORA)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _graphed(fn, inner):
    """Capture ``inner`` calls of ``fn`` in a CUDA graph, warmed up on the capture stream (library handles and
    workspaces are per stream and must not be created inside the capture)."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=side):
        for _ in range(inner):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    return g.replay


def _time(runner, per, iters):
    reps = max(1, iters // per)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        runner()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / (reps * per)


def bench_arms(fns, iters, warmup=5, inner=10, graph=True):
    """Mean GPU time per call in ms for each callable, all timed the same way.

    With ``graph`` every arm runs from a CUDA graph (``inner`` calls per replay), so host launch overhead
    (Triton launches are ~10 us each from Python) does not pollute the numbers.  If any arm cannot be
    captured, every arm is timed eagerly instead, so the arms stay comparable.  Returns ``(times, graphed)``.
    """
    for fn in fns:
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    if graph:
        try:
            runners = [_graphed(fn, inner) for fn in fns]
            return [_time(r, inner, iters) for r in runners], True
        except Exception as e:  # pragma: no cover - depends on the stack
            print(
                f"  (CUDA graph capture failed: {type(e).__name__}: {str(e)[:80]}; timing every arm eagerly)"
            )
    return [_time(fn, 1, iters) for fn in fns], False
