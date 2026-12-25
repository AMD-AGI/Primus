#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""Standalone check: Primus-Turbo ``grouped_gemm`` against the per-expert loop of the token-choice experts, on one GPU.

Compares ``ep_token_choice.experts_grouped_mm`` (the real Turbo op, bf16 autocast over fp32 master weights, as the trainer runs it) with
``experts_loop`` on identical inputs:

* forward output, input gradient and every parameter gradient, each as the relative L2 error against the **fp32 loop** (no autocast: the
  reference), for the bf16 loop and the bf16 grouped path; and the bf16 grouped-vs-bf16 loop difference. Criterion per tensor: the grouped
  error is at most ``--factor`` (default 2) times the bf16 loop's own error (floor ``--floor``, default 2e-3);
* experts that receive no row: their weight gradient must be **exactly zero** (and present), several zero-length groups per case;
* ONE local expert that receives no row: expects the documented ``RuntimeError`` naming the pull request AMD-AGI/Primus-Turbo#764 (a Turbo with the fix has no
  such refusal here either: the guard is Primus', so the case passes when the error is raised and reports the Turbo version separately);
* time per forward + backward (device events, median of ``--iters``): grouped, loop with its host counts (``tolist``) included, loop
  with the counts given; and the host-sync count of one step under ``SyncCensus`` (warn mode: PyTorch's own sync reports are counted).

    python tools/diffusion_parity/grouped_mm_probe.py [--device cuda] [--shapes reduced,hunyuan] [--out DIR] [--iters 10]
    python tools/diffusion_parity/grouped_mm_probe.py --device cpu --reference-gemm      # CPU self-test with the slicing reference

Exit 0 when every case passed (timings are never a criterion). ``--device`` is an argument, not an environment switch.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import torch

#: name -> (experts E, hidden H, intermediate I, tokens T, top-k). ``hunyuan``: the Hunyuan-like shape (64 experts, k 8); ``hunyuan_ep8``:
#: its 8 local experts at ep 8 (the rows of the whole batch spread over 8 ranks: the same per-rank row count as one rank of ep 1)
SHAPES: Dict[str, Dict[str, int]] = {
    "reduced": dict(E=8, H=256, I=128, T=2048, k=2),
    "reduced_ep4": dict(E=2, H=256, I=128, T=2048, k=2),
    "hunyuan": dict(E=64, H=4096, I=1536, T=4096, k=8),
    "hunyuan_ep8": dict(E=8, H=4096, I=1536, T=4096, k=8),
}
#: group mixes: how the rows are split over the E experts
MIXES = ("balanced", "zero_groups", "skewed", "one_hot", "single_expert", "single_expert_zero")


def rel_l2(a: torch.Tensor, ref: torch.Tensor) -> float:
    a, ref = a.detach().double(), ref.detach().double()
    return float((a - ref).norm() / (ref.norm() + 1e-30))


def make_counts(mix: str, E: int, rows: int, seed: int = 0) -> List[int]:
    """Per-expert row counts summing to ``rows`` (for ``single_expert*`` E is forced to 1)."""
    g = torch.Generator().manual_seed(seed)
    if mix == "single_expert":
        return [rows]
    if mix == "single_expert_zero":
        return [0]
    if mix == "balanced":
        p = torch.ones(E)
    elif (
        mix == "zero_groups"
    ):  # about a quarter of the experts (at least 2, leaving at least 2 with rows) get nothing
        if E < 4:
            raise ValueError(f"zero_groups needs at least 4 experts, got {E}")
        p = torch.ones(E)
        dead = torch.randperm(E, generator=g)[: max(2, E // 4)]
        p[dead] = 0.0
    elif mix == "skewed":  # expert 0 gets most of the rows
        p = torch.ones(E)
        p[0] = 1.5 * (E - 1)
    elif mix == "one_hot":  # every row to one expert: E - 1 zero-length groups
        p = torch.zeros(E)
        p[E // 2] = 1.0
    else:
        raise ValueError(mix)
    counts = torch.multinomial(p, rows, replacement=True, generator=g).bincount(minlength=E).tolist()
    return counts


def reference_grouped_gemm(a, b, group_lens, group_offs):
    """The documented contract of Turbo ``grouped_gemm(a, b [G, K, N], group_lens, group_offs)`` (a CPU self-test stand-in)."""
    offs = group_offs.tolist()
    return torch.cat([a[offs[g] : offs[g + 1]] @ b[g] for g in range(b.shape[0])], dim=0)


def _fwd_bwd(fn: Callable, x, w_up, w_down, counts, lens, g):
    x = x.detach().clone().requires_grad_()
    w_up = w_up.detach().clone().requires_grad_()
    w_down = w_down.detach().clone().requires_grad_()
    y = fn(x, counts, w_up, w_down, lens)
    (y.float() * g).sum().backward()
    return y.detach(), x.grad, w_up.grad, w_down.grad


def run_case(
    shape: str,
    mix: str,
    device: str = "cuda",
    iters: int = 10,
    factor: float = 2.0,
    floor: float = 2e-3,
    use_reference_gemm: bool = False,
    seed: int = 0,
    time_it: bool = True,
) -> Dict[str, Any]:
    """One (shape, mix) case; returns a JSON-able record with ``passed``."""
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.sync_free.census import SyncCensus

    spec = SHAPES[shape]
    E, H, I = spec["E"], spec["H"], spec["I"]
    if mix.startswith("single_expert"):
        E = 1
    rows = 0 if mix == "single_expert_zero" else spec["T"] * spec["k"]
    counts = make_counts(mix, E, rows, seed)
    dev = torch.device(device)
    gen = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(rows, H, generator=gen).to(dev)
    w_up = (torch.randn(E, H, 2 * I, generator=gen) / H**0.5).to(dev)
    w_down = (torch.randn(E, I, H, generator=gen) / I**0.5).to(dev)
    g = torch.randn(rows, H, generator=gen).to(dev)
    lens = torch.tensor(counts, dtype=torch.int64, device=dev)
    zero_experts = [e for e, c in enumerate(counts) if c == 0]
    record: Dict[str, Any] = dict(
        shape=shape,
        mix=mix,
        experts=E,
        rows=rows,
        hidden=H,
        inter=I,
        zero_experts=len(zero_experts),
        passed=False,
    )
    saved = tc.turbo_grouped_gemm
    if use_reference_gemm:
        tc.turbo_grouped_gemm = lambda: reference_grouped_gemm
    try:
        if mix == "single_expert_zero":  # the documented clear error (AMD-AGI/Primus-Turbo#764), not an abort
            try:
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    _fwd_bwd(tc.experts_grouped_mm, x, w_up, w_down, counts, lens, g)
            except RuntimeError as exc:
                record.update(passed="#764" in str(exc), error=str(exc)[:500])
            else:
                record.update(passed=False, error="no error was raised for one expert with no row")
            return record
        ref = _fwd_bwd(tc.experts_loop, x, w_up, w_down, counts, lens, g)  # fp32, no autocast: the reference
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            loop = _fwd_bwd(tc.experts_loop, x, w_up, w_down, counts, lens, g)
            grouped = _fwd_bwd(tc.experts_grouped_mm, x, w_up, w_down, counts, lens, g)
        names = ("forward", "input_grad", "w_up_grad", "w_down_grad")
        errs: Dict[str, Dict[str, float]] = {}
        ok = True
        for i, n in enumerate(names):
            e_loop, e_grp = rel_l2(loop[i], ref[i]), rel_l2(grouped[i], ref[i])
            e_cross = rel_l2(grouped[i], loop[i])
            good = e_grp <= max(factor * e_loop, floor)
            ok = ok and good
            errs[n] = dict(loop_vs_fp32=e_loop, grouped_vs_fp32=e_grp, grouped_vs_loop=e_cross, ok=bool(good))
        record["errors"] = errs
        empty_ok = True
        for e in zero_experts:
            for gr in (grouped[2], grouped[3]):
                empty_ok = empty_ok and gr is not None and float(gr[e].abs().max()) == 0.0
        record["empty_expert_wgrad_exactly_zero"] = bool(empty_ok) if zero_experts else None
        ok = ok and empty_ok
        record["passed"] = bool(ok)
        if time_it:
            record.update(_time(tc, x, w_up, w_down, counts, lens, g, dev, iters, SyncCensus))
    finally:
        tc.turbo_grouped_gemm = saved
    return record


def _time(tc, x, w_up, w_down, counts, lens, g, dev, iters, SyncCensus) -> Dict[str, Any]:
    """Median ms per forward + backward under bf16 autocast, and the host reads of one step, for grouped / loop (counts given) / loop
    (counts read from the device tensor, as the loop backend must at ep 1)."""

    def grouped():
        return _fwd_bwd(tc.experts_grouped_mm, x, w_up, w_down, None, lens, g)

    def loop_given():
        return _fwd_bwd(tc.experts_loop, x, w_up, w_down, counts, lens, g)

    def loop_tolist():
        return _fwd_bwd(tc.experts_loop, x, w_up, w_down, lens.tolist(), lens, g)

    out: Dict[str, Any] = {}
    for name, fn in (("grouped", grouped), ("loop_counts_given", loop_given), ("loop_tolist", loop_tolist)):
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            for _ in range(3):
                fn()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ms = []
            for _ in range(iters):
                if dev.type == "cuda":
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    fn()
                    e.record()
                    torch.cuda.synchronize()
                    ms.append(s.elapsed_time(e))
                else:
                    t0 = time.perf_counter()
                    fn()
                    ms.append((time.perf_counter() - t0) * 1e3)
            census = SyncCensus(mode="warn" if dev.type == "cuda" else "count", count_cpu=dev.type == "cpu")
            with census:
                fn()
        out[f"ms_{name}"] = statistics.median(ms)
        out[f"host_reads_{name}"] = dict(census.violations)
    if out["ms_grouped"] > 0:
        out["speedup_vs_loop_tolist"] = out["ms_loop_tolist"] / out["ms_grouped"]
        out["speedup_vs_loop_counts_given"] = out["ms_loop_counts_given"] / out["ms_grouped"]
    return out


def turbo_info() -> Dict[str, Any]:
    try:
        import primus_turbo

        return dict(
            version=getattr(primus_turbo, "__version__", "unknown"),
            file=getattr(primus_turbo, "__file__", None),
        )
    except Exception as exc:  # noqa: BLE001
        return dict(error=f"{type(exc).__name__}: {exc}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--shapes", default="reduced,reduced_ep4,hunyuan,hunyuan_ep8")
    ap.add_argument("--mixes", default=",".join(MIXES))
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--floor", type=float, default=2e-3)
    ap.add_argument(
        "--reference-gemm",
        action="store_true",
        help="use the slicing reference instead of Turbo (CPU self-test)",
    )
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--out", default=None, help="write grouped_mm_probe.json here")
    args = ap.parse_args(argv)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    records = []
    for shape in args.shapes.split(","):
        for mix in args.mixes.split(","):
            if mix.startswith("single_expert") and shape not in ("reduced", "hunyuan"):
                continue  # E is forced to 1: the shape only sets H, I and the row count
            if mix == "zero_groups" and SHAPES[shape]["E"] < 4:
                continue  # several empty groups need several experts (with E = 2 all experts can be drawn empty)
            if mix == "single_expert_zero" and shape != "reduced":
                continue  # the M = 0 refusal does not depend on the shape: one shape is enough
            try:
                rec = run_case(
                    shape,
                    mix,
                    device,
                    args.iters,
                    args.factor,
                    args.floor,
                    args.reference_gemm,
                    time_it=not args.no_time,
                )
            except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
                rec = dict(
                    shape=shape, mix=mix, passed=False, exception=f"{type(exc).__name__}: {str(exc)[:300]}"
                )
            records.append(rec)
            print("GMM_CHECK " + json.dumps(rec, sort_keys=True), flush=True)
    failed = [f"{r['shape']}/{r['mix']}" for r in records if not r["passed"]]
    summary = dict(
        device=device,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        torch=torch.__version__,
        turbo=None if args.reference_gemm else turbo_info(),
        reference_gemm=args.reference_gemm,
        failed=failed,
        records=records,
    )
    if args.out:
        import os

        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "grouped_mm_probe.json"), "w") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
    print(f"GROUPED_MM_PROBE device={device} cases={len(records)} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
