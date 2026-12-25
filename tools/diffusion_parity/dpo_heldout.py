#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""Held-out implicit-reward accuracy of a DPO + LoRA run on the synthetic preference task (``dpo_pairs.py``).

For every held-out (chosen, rejected) pair and a few fixed (noise, sigma) draws, the flow-matching error of the policy
(base model + trained adapter) and of the reference (the same model with the adapter off, the run's reference) gives the
implicit reward margin of the DPO objective::

    z = -beta * ((err_w - err_l) - (ref_w - ref_l))          accuracy = mean(z > 0)  (a tie, z == 0, counts 1/2)

Reported next to it: the DPO loss ``-log sigmoid(z)`` (below ``log 2`` once the policy has moved the right way) and the
ratio of the policy's to the reference's flow-matching error on the chosen latents (it should not blow up). The draws
are seeded, so a run and the untrained baseline (no adapter: ``z = 0``, accuracy 1/2) are scored on the same noise.
The sign of ``z`` does not depend on ``beta``; ``beta`` only scales the margin and the loss.

    dpo_heldout.py eval --model <wan dir> --adapter <run>/final --heldout <pairs>/heldout --beta 2000 --out r.json
    dpo_heldout.py eval --model <wan dir> --heldout <pairs>/heldout --beta 2000 --out base.json     # untrained baseline
    dpo_heldout.py summary r_500.json r_2000.json r_5000.json                                        # pass/fail over the beta sweep

Written for a single process; run it on one GPU after the training runs (it needs no collective).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from typing import Any, Dict, Iterator, List, Optional, Sequence

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402

#: pass thresholds of the held-out check
GATE_ACC = 0.8
GATE_FM_RATIO = 1.5


def pair_batches(model, heldout_dir: str) -> Iterator[Dict[str, Any]]:
    """The held-out pairs one at a time, through the same source and adapter the training run reads them with."""
    from primus.backends.diffusion.diffusers.data.config import DataConfig
    from primus.backends.diffusion.diffusers.data.latents import LatentsSource
    from primus.backends.diffusion.diffusers.data.pairs import (
        PreferencePairSource,
        check_aligned,
    )

    cfg = DataConfig(batch_size=1, shuffle=False, prefetch=0, epochs=1, drop_last=False, read_threads=1)
    adapter = model.conditioning_adapter()
    chosen = LatentsSource(os.path.join(heldout_dir, "chosen"), cfg, adapter=adapter)
    rejected = LatentsSource(os.path.join(heldout_dir, "rejected"), cfg, adapter=adapter)
    check_aligned(chosen, rejected)
    return iter(PreferencePairSource(chosen, rejected))


def _to_device(x: Any, device: str, dtype: Optional[torch.dtype]) -> Any:
    """Move a batch to ``device``; floating tensors (the caches hold half precision) take the model's ``dtype``."""
    if torch.is_tensor(x):
        return x.to(device, dtype) if (dtype is not None and x.is_floating_point()) else x.to(device)
    if isinstance(x, dict):
        return {k: _to_device(v, device, dtype) for k, v in x.items()}
    return x


def _mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred.float() - target.float()) ** 2).mean(dim=tuple(range(1, pred.dim())))


@torch.no_grad()
def pair_errors(predict_policy, predict_reference, batch, noise, sigma) -> Dict[str, torch.Tensor]:
    """The four flow-matching errors of one pair at one (noise, sigma): ``x_t = (1 - s) x0 + s noise``, target
    ``noise - x0``, one shared draw for chosen and rejected (the objective's convention)."""
    x_w, x_l = batch["latents"], batch["rejected_latents"]
    sb = sigma.view(-1, *([1] * (x_w.dim() - 1)))
    xt = torch.cat([(1 - sb) * x.float() + sb * noise for x in (x_w, x_l)], dim=0).to(x_w.dtype)
    target = torch.cat([noise - x_w.float(), noise - x_l.float()], dim=0)
    from primus.backends.diffusion.diffusers.samplers.batching import (
        concat_conditioning,
    )

    cond = batch["conditioning"]
    cond_in = concat_conditioning(cond, batch.get("rejected_conditioning", cond))
    t_in = torch.cat([sigma, sigma], dim=0)
    out = {}
    for name, predict in (("policy", predict_policy), ("reference", predict_reference)):
        ew, el = _mse(predict(xt, t_in, cond_in), target).chunk(2)
        out[name + "_w"], out[name + "_l"] = ew, el
    return out


def evaluate(
    batches: Iterator[Dict[str, Any]],
    predict_policy,
    predict_reference,
    *,
    beta: float,
    sampler=None,
    draws: int = 4,
    seed: int = 0,
    device: str = "cpu",
    dtype: Optional[torch.dtype] = torch.float32,
    autocast_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Score the pairs; ``predict_*(x, t, cond) -> velocity``. ``sampler`` is the ``TimestepSampler`` of the run."""
    from primus.backends.diffusion.diffusers.objectives.timesteps import TimestepSampler

    sampler = sampler or TimestepSampler(scheme="logit_normal", shift=3.0)
    zs, losses, ew_pol, ew_ref, model_diff, ref_diff = [], [], [], [], [], []
    n_pairs = 0
    ctx = (
        (lambda: torch.autocast(torch.device(device).type, dtype=autocast_dtype))
        if autocast_dtype
        else contextlib.nullcontext
    )
    for p, batch in enumerate(batches):
        n_pairs += 1
        batch = _to_device(batch, device, dtype)
        for d in range(draws):
            gen = torch.Generator().manual_seed(seed * 1_000_003 + p * 101 + d)
            x_w = batch["latents"]
            noise = torch.randn(x_w.shape, generator=gen, dtype=torch.float32).to(device)
            sigma = sampler.sample(x_w.shape[0], gen, device=device, dtype=torch.float32)
            with ctx():
                e = pair_errors(predict_policy, predict_reference, batch, noise, sigma)
            md, rd = e["policy_w"] - e["policy_l"], e["reference_w"] - e["reference_l"]
            z = -beta * (md - rd)
            zs.append(z.double().cpu())
            losses.append(-torch.nn.functional.logsigmoid(z).double().cpu())
            ew_pol.append(e["policy_w"].double().cpu())
            ew_ref.append(e["reference_w"].double().cpu())
            model_diff.append(md.double().cpu())
            ref_diff.append(rd.double().cpu())
    if not n_pairs:
        raise ValueError("no held-out pairs")
    z = torch.cat(zs)
    acc = float(((z > 0).double() + 0.5 * (z == 0).double()).mean())
    return {
        "beta": beta,
        "pairs": n_pairs,
        "draws": draws,
        "heldout_acc": acc,
        "heldout_loss": float(torch.cat(losses).mean()),
        "reward_margin": float(z.mean()),
        "model_diff": float(torch.cat(model_diff).mean()),
        "ref_diff": float(torch.cat(ref_diff).mean()),
        "fm_chosen_policy": float(torch.cat(ew_pol).mean()),
        "fm_chosen_reference": float(torch.cat(ew_ref).mean()),
        "fm_chosen_ratio": float(torch.cat(ew_pol).mean() / torch.cat(ew_ref).mean()),
        "log2": math.log(2),
    }


def load_policy(model_path: str, adapter_dir: Optional[str], device: str, dtype: Optional[torch.dtype]):
    """``(predict_policy, predict_reference, model)``: the base model with the adapter on / off. Without an adapter both
    are the base model (the untrained baseline)."""
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    base = (
        PrimusWanTransformer.load({"load_from_pretrained_path": model_path}, torch_dtype=dtype)
        .to(device)
        .eval()
    )
    if adapter_dir is None:
        return base.predict, base.predict, base
    from peft import LoraConfig as PeftLoraConfig
    from peft import get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        cfg = json.load(f)
    peft_model = get_peft_model(
        base,
        PeftLoraConfig(
            r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, target_modules=cfg["target_modules"]
        ),
    )
    state = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    result = set_peft_model_state_dict(peft_model, state)
    unexpected = [k for k in getattr(result, "unexpected_keys", []) if "lora" in k]
    if unexpected:
        raise ValueError(f"adapter keys the model does not have: {unexpected[:5]}")
    peft_model.to(device).eval()

    def reference(x, t, cond):
        with peft_model.disable_adapter():
            return peft_model.predict(x, t, cond)

    return peft_model.predict, reference, peft_model


# ----------------------------------------------------------------------------- summary
def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pass/fail verdict over the runs of the beta sweep (the result dicts of ``evaluate``)."""
    rows = [
        {
            "beta": r["beta"],
            "heldout_acc": r["heldout_acc"],
            "heldout_loss": r["heldout_loss"],
            "fm_chosen_ratio": r["fm_chosen_ratio"],
            "ok": r["heldout_acc"] >= GATE_ACC
            and r["heldout_loss"] < math.log(2)
            and r["fm_chosen_ratio"] < GATE_FM_RATIO,
        }
        for r in results
    ]
    return {
        "rows": rows,
        "pass": any(r["ok"] for r in rows),
        "gates": {
            "heldout_acc": GATE_ACC,
            "heldout_loss": "< log 2",
            "fm_chosen_ratio": f"< {GATE_FM_RATIO}",
        },
        "note": "mechanics proof on a synthetic task, not alignment quality",
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True, help="Wan 2.1 T2V 1.3B diffusers directory")
    e.add_argument(
        "--adapter", default=None, help="a run's final/ directory (adapter_model.safetensors); none: baseline"
    )
    e.add_argument("--heldout", required=True, help="<pairs>/heldout")
    e.add_argument("--beta", type=float, required=True)
    e.add_argument("--timestep-scheme", default="logit_normal")
    e.add_argument("--shift", type=float, default=3.0)
    e.add_argument("--draws", type=int, default=4)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--device", default=None)
    e.add_argument("--dtype", default="fp32", choices=("fp32", "bf16"))
    e.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("runs", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        out = summarize([json.load(open(p)) for p in args.runs])
        print(json.dumps(out, indent=1))
        return 0 if out["pass"] else 1
    from primus.backends.diffusion.diffusers.objectives.timesteps import TimestepSampler

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    pol, ref, model = load_policy(args.model, args.adapter, device, dtype)
    res = evaluate(pair_batches(model, args.heldout), pol, ref, beta=args.beta,
                   sampler=TimestepSampler(scheme=args.timestep_scheme, shift=args.shift),
                   draws=args.draws, seed=args.seed, device=device, dtype=dtype)  # fmt: skip
    res.update(adapter=args.adapter, model=args.model)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
