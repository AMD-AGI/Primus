###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-GPU check of turbo_gg_fp8_gfx942_tuned_configs at the GPT-OSS-20B expert shapes.

For fc1 (N 5760) and fc2 (N 2880), K 2944, four local experts: times the forward
kernel with Turbo's tiles and with the patch's, checks the outputs are bitwise
equal, and checks forward and backward through Turbo's public grouped_gemm_fp8
are bitwise equal with and without the patch. Also times a few other tiles, so a
miss shows which tile would do better. Writes a JSON to --out.
"""

import argparse
import json
import os

import torch

from primus.backends.megatron.patches.turbo import gg_fp8_gfx942_config_patches as patch

SHAPES = {"fc1": (5760, 2944), "fc2": (2880, 2944)}
CANDIDATES = [
    (256, 256, 128),
    (256, 256, 64),
    (256, 128, 128),
    (256, 128, 64),
    (128, 256, 128),
    (128, 128, 128),
]


def time_ms(fn, iters, warmup=5):
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=32768)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument(
        "--out", default=os.path.join(os.environ.get("BUILD_OUT", "."), "gg_fp8_gfx942_tiles.json")
    )
    args = p.parse_args()

    import primus_turbo
    import primus_turbo.pytorch as turbo
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScalingGranularity,
    )
    from primus_turbo.pytorch.core.utils import is_gfx942
    from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as kernel

    base_get = kernel._get_gg_fp8_tw_fwd_config
    tuned_get = patch.wrap_fwd_config(base_get)
    dev = torch.cuda.get_device_properties(0)
    res = {
        "device": dev.gcnArchName,
        "cus": dev.multi_processor_count,
        "turbo": getattr(primus_turbo, "__version__", "?"),
        "is_gfx942": is_gfx942(),
        "rows": args.rows,
        "groups": args.groups,
        "shapes": {},
    }
    G, R = args.groups, args.rows
    fp8 = torch.float8_e4m3fnuz if is_gfx942() else torch.float8_e4m3fn
    gen = torch.Generator(device="cuda").manual_seed(0)
    for name, (N, K) in SHAPES.items():
        a = (torch.randn(G * R, K, device="cuda", generator=gen) * 2).to(fp8)
        b = (torch.randn(G, N, K, device="cuda", generator=gen) * 2).to(fp8)
        sa = torch.tensor(0.01, device="cuda")
        sb = torch.tensor(0.02, device="cuda")
        offs = torch.arange(G + 1, device="cuda", dtype=torch.int64) * R
        call = lambda: kernel.grouped_gemm_fp8_tensorwise_triton_kernel(a, b, sa, sb, offs, trans_b=True)

        def config_fn(tile):
            if tile is None:
                return base_get

            def get(*xs):
                return patch.tuned_config(base_get(*xs), tile)

            return get

        # Interleaved rounds, so clock ramp or a neighbour on the GPU hits every tile alike.
        arms = {"turbo": base_get, "patch": tuned_get}
        arms.update({"x".join(map(str, t)): config_fn(t) for t in CANDIDATES})
        outs, times, errors = {}, {k: [] for k in arms}, {}
        for k, fn in arms.items():
            kernel._get_gg_fp8_tw_fwd_config = fn
            try:
                outs[k] = call()
                time_ms(call, 3, warmup=20)
            except Exception as e:  # a tile that does not compile or fit is reported, not fatal
                errors[k] = repr(e)[:300]
        for _ in range(args.rounds):
            for k, fn in arms.items():
                if k in errors:
                    continue
                kernel._get_gg_fp8_tw_fwd_config = fn
                times[k].append(time_ms(call, args.iters, warmup=3))
        kernel._get_gg_fp8_tw_fwd_config = base_get
        med = lambda xs: sorted(xs)[len(xs) // 2]
        out_turbo, ms_turbo, ms_patch = outs["turbo"], med(times["turbo"]), med(times["patch"])
        out_patch = outs["patch"]
        cand = {
            k: (
                {"error": errors[k]}
                if k in errors
                else {
                    "ms": med(times[k]),
                    "rounds": times[k],
                    "bitwise": bool(torch.equal(outs[k], out_turbo)),
                }
            )
            for k in arms
        }
        turbo_cfg = base_get(
            R, N, K, torch.bfloat16, fp8, fp8, True, G, dev.multi_processor_count, G * R, 1, 1
        )
        res["shapes"][name] = {
            "N": N,
            "K": K,
            "turbo_config": list(map(str, turbo_cfg)),
            "patch_tile": patch.GFX942_FWD_TILES[(N, K)],
            "turbo_ms": ms_turbo,
            "patch_ms": ms_patch,
            "ratio": ms_patch / ms_turbo,
            "bitwise": bool(torch.equal(out_patch, out_turbo)),
            "candidates": cand,
        }
        print(name, json.dumps(res["shapes"][name]), flush=True)
        del a, b, outs, out_turbo, out_patch

    # Through the public op, forward and backward, with uneven groups, HYBRID and E4M3.
    lens = torch.tensor([R + 1000, R - 3000, R + 1500, R + 500][:G], device="cuda", dtype=torch.int64)
    e2e = {}
    for fmt in (Format.E4M3, Format.HYBRID):
        cfg = Float8QuantConfig(format=fmt, granularity=ScalingGranularity.TENSORWISE)
        for name, (N, _) in SHAPES.items():
            K_real = 2880
            x = torch.randn(int(lens.sum()), K_real, device="cuda", dtype=torch.bfloat16, generator=gen)
            w = torch.randn(G, N, K_real, device="cuda", dtype=torch.bfloat16, generator=gen) / K_real**0.5
            dy = torch.randn(int(lens.sum()), N, device="cuda", dtype=torch.bfloat16, generator=gen)
            outs = []
            for get in (base_get, tuned_get):
                kernel._get_gg_fp8_tw_fwd_config = get
                xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
                y = turbo.ops.grouped_gemm_fp8(xg, wg, lens, trans_b=True, config=cfg)
                y.backward(dy)
                torch.cuda.synchronize()
                outs.append((y.detach(), xg.grad, wg.grad))
            kernel._get_gg_fp8_tw_fwd_config = base_get
            ref = torch.einsum("mk,nk->mn", x.float()[: int(lens[0])], w.float()[0])
            rel = ((outs[1][0][: int(lens[0])].float() - ref).norm() / ref.norm()).item()
            e2e[f"{fmt.name}/{name}"] = {
                "fwd_bitwise": bool(torch.equal(outs[0][0], outs[1][0])),
                "dgrad_bitwise": bool(torch.equal(outs[0][1], outs[1][1])),
                "wgrad_bitwise": bool(torch.equal(outs[0][2], outs[1][2])),
                "fwd_rel_err_vs_fp32": rel,
            }
            print(f"{fmt.name}/{name}", e2e[f"{fmt.name}/{name}"], flush=True)
    res["public_op"] = e2e

    # The patch itself, as Primus applies it.
    from primus.core.patches import PatchContext

    ctx = PatchContext(backend="megatron", phase="before_train")
    patch.patch_gg_fp8_gfx942_tuned_configs(ctx)
    installed = kernel._get_gg_fp8_tw_fwd_config
    res["installed"] = bool(getattr(installed, patch._WRAPPED_ATTR, False))
    patch.patch_gg_fp8_gfx942_tuned_configs(ctx)
    res["idempotent"] = kernel._get_gg_fp8_tw_fwd_config is installed
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "shapes"}, indent=1))


if __name__ == "__main__":
    main()
