###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Gradient census of the diffusers Wan against the native Wan from theta0. CLI: arguments only.

    export PYTHONPATH=<repo>/tools:<repo>:$PYTHONPATH   # tools/ is not a package root by default
    python -m diffusion_parity.wan_census --weights <diffusers dir> --data <encoded dataset> \\
        --seed 10007 --out <out_dir>/<run_id>

No optimizer step. For each of 3 fixed (batch, sigma) draws (the step-1 and step-2 draws of a ``--seed`` run and one
sigma = 0.2 draw; ``--design strata`` is strata; M2 rule) it runs forward + backward of H (the diffusers model, built through the trainer path) and N (native
``WanModel`` with the same weights) in several precisions and compares gradients, outputs and per-block activations:

* ``N_fp32`` (the reference), ``H_fp32`` (M1: math equivalence), both without autocast, activation checkpointing on,
  TF32 off, no forced SDPA kernel;
* ``H_bf16`` x2, ``N_bf16`` x2 (FLASH forced), ``N_bf16_eff`` (EFFICIENT forced), all under bf16 autocast (M2, M3).

Metrics (per tensor and per group; the reference is ``N_fp32``): gradient cosine, relative error, descent retained
``sum(g_ref * sign(g_a)) / sum|g_ref|`` and unweighted sign agreement; forward per-block relative error against the
variant's own fp32 run; sub-op hooks (attn1, attn2, ffn, q/k norm outputs) in blocks 17-24, plus the top-|x| of the block
output (massive activations). Not measured: the maximum self-attention logit per head (q/k after RoPE are not module
outputs, so a hook cannot reach them without editing model code).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from diffusion_parity import wan as parity
from diffusion_parity.finite import is_finite, nonfinite, worst_max, worst_min

SUB_BLOCKS = tuple(range(17, 25))
M1 = {"loss_rel": 1e-5, "out_cos": 0.999999, "block_rel": 1e-4, "tensor_cos": 0.9999, "global_rel": 1e-3}
M2 = {
    "rel_factor": 1.5,
    "rel_add": 1e-3,
    "ds_slack": 0.02,
    "fwd_factor": 1.5,
    "fwd_add": 0.01,
}  # v2, reference only
#: M2 t rule (the one-sided t rule): margin, tail guard, one-sided t at alpha 0.025 per look, Holm family alpha.
M2t = {"delta": 0.02, "guard": -0.10, "t": {16: 2.131, 32: 2.040}, "holm_alpha": 0.05, "alpha": 0.025}
#: sigma_i = Q((i - 0.5) / 16) of the training law (logit-normal(0, 1), shift 3); asserted against the sampler.
STRATA_SIGMAS = (
    0.317753, 0.445369, 0.522141, 0.579858, 0.627026, 0.667381, 0.702955, 0.735012,
    0.764412, 0.791801, 0.817703, 0.842606, 0.867040, 0.891736, 0.918086, 0.950797,
)  # fmt: skip
PERM_LOOK1 = (9, 13, 1, 14, 15, 7, 0, 3, 6, 11, 8, 5, 10, 4, 12, 2)
PERM_LOOK2 = (13, 7, 3, 10, 9, 6, 0, 8, 15, 5, 14, 2, 11, 1, 12, 4)


# ---------------------------------------------------------------------------------------------- groups and stats
def group_of(name: str) -> str:
    """Group of a native-named parameter: block band x sub-module, embeddings, head."""
    m = re.match(r"blocks\.(\d+)\.(.*)", name)
    if not m:
        return "head" if name.startswith("head") else "embeddings"
    i, rest = int(m.group(1)), m.group(2)
    band = "0-9" if i < 10 else ("10-19" if i < 20 else "20-29")
    if "norm_q" in rest or "norm_k" in rest or rest.startswith("norm"):
        sub = "norms"
    elif rest.startswith("self_attn.o."):
        sub = "attn1_o"
    elif rest.startswith("self_attn."):
        sub = "attn1_qkv"
    elif rest.startswith("cross_attn."):
        sub = "attn2"
    elif rest.startswith("ffn."):
        sub = "ffn"
    elif rest.startswith("modulation"):
        sub = "scale_shift"
    else:
        sub = "other"
    return f"b{band}/{sub}"


@torch.no_grad()
def tensor_vec(g: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Sums for one tensor pair (fp64): dot, |g|^2, |ref|^2, |g-ref|^2, sum(ref*sign(g)), sum|ref|, sign agreements, n."""
    a, r = g.detach().reshape(-1).double(), ref.detach().reshape(-1).double()
    return torch.stack(
        [(a * r).sum(), (a * a).sum(), (r * r).sum(), ((a - r) ** 2).sum(), (r * torch.sign(a)).sum(),
         r.abs().sum(), (torch.sign(a) == torch.sign(r)).sum().double(), a.new_tensor(float(a.numel()))]
    ).cpu()  # fmt: skip


def vec_metrics(v: torch.Tensor) -> Dict[str, float]:
    dot, a2, r2, d2, dsn, dsd, ag, n = (float(x) for x in v)
    nan = float("nan")
    if not (math.isfinite(a2) and math.isfinite(r2)):
        cos = nan
    elif a2 > 0 and r2 > 0:
        cos = dot / math.sqrt(a2 * r2)
    elif a2 == 0 and r2 == 0:
        cos = nan  # no direction in either run: nothing to compare (``cos_key`` leaves it out of the pick)
    else:
        cos = 0.0  # one run has a gradient and the other none (a lost one): no alignment, as ``tensor_parity`` says
    return {
        "cos": cos,
        "rel": math.sqrt(d2 / r2) if r2 > 0 else float("nan"),
        "ds": dsn / dsd if dsd > 0 else float("nan"),
        "sign_agree": ag / n if n else float("nan"),
    }


def tensor_rel(v: torch.Tensor) -> float:
    """Relative error ``|g - ref| / |ref|`` of one tensor from its ``tensor_vec`` sums, for the reader (no pass rule
    reads it): 0 when the gradient is zero in both runs, ``inf`` when only the reference is zero, ``nan`` when a sum is
    not finite."""
    a2, r2, d2 = float(v[1]), float(v[2]), float(v[3])
    if not all(is_finite(x) for x in v):
        return float("nan")
    if r2 == 0:
        return 0.0 if a2 == 0 else float("inf")
    return math.sqrt(d2 / r2)


def rel_rank(r: float) -> Tuple[int, float]:
    """Order of relative errors for the worst one: a ``nan`` (not finite) first, then ``inf``, then the value."""
    return (2, 0.0) if math.isnan(r) else (1, 0.0) if math.isinf(r) else (0, r)


def describe_worst_tensor_rel(info: Optional[Mapping[str, Any]]) -> str:
    """The line the verdict prints for ``evaluate``'s ``worst_tensor_rel`` (information only)."""
    if not info:
        return "worst per-tensor relative error: not recorded (information only)"
    return (
        f"worst per-tensor relative error {info['rel']:.3e} ({info['tensor']}, draw {info['draw']}), "
        "information only: not part of the M1 rule"
    )


def compare_grads(g: Mapping[str, torch.Tensor], ref: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
    """Per-tensor, per-group and global gradient metrics of ``g`` against ``ref`` (same native names).

    ``max_tensor_rel`` is ``[name, relative error]`` of the tensor with the largest relative error (``tensor_rel``); it
    is information for the reader, the M1 check reads the cosines."""
    if set(g) != set(ref):
        raise ValueError(f"gradient name sets differ: {sorted(set(g) ^ set(ref))[:5]}")
    per = {k: tensor_vec(g[k], ref[k]) for k in ref}
    groups: Dict[str, torch.Tensor] = {}
    total = torch.zeros(8, dtype=torch.float64)
    for k, v in per.items():
        gk = group_of(k)
        groups[gk] = groups.get(gk, torch.zeros(8, dtype=torch.float64)) + v
        total = total + v
    tensors = {k: vec_metrics(v) for k, v in per.items()}

    def cos_key(kv):
        # a tensor with a non-finite value is the worst one; a cosine that is undefined because the gradient is zero in
        # both runs (finite sums, no direction, nothing to compare) is never the pick, not even on a tie with cosines of
        # exactly 1.0 that come later in the dict; a gradient one run lost has the cosine 0.0 (``vec_metrics``) and is
        # picked like any other low cosine
        if not all(is_finite(x) for x in per[kv[0]]):
            return float("-inf")
        if per[kv[0]][1] == 0 and per[kv[0]][2] == 0:
            return float("inf")
        return kv[1]["cos"] if not math.isnan(kv[1]["cos"]) else 1.0

    worst = min(tensors.items(), key=cos_key)
    widest = max(((k, tensor_rel(v)) for k, v in per.items()), key=lambda kv: rel_rank(kv[1]))
    return {
        "global": vec_metrics(total),
        "groups": {k: vec_metrics(v) for k, v in sorted(groups.items())},
        "tensors": tensors,
        "min_tensor_cos": [worst[0], worst[1]["cos"]],
        "max_tensor_rel": [widest[0], widest[1]],
    }


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))


# ---------------------------------------------------------------------------------------------- forward / backward
def _to_native_names(state):
    from primus.backends.diffusion.utils.checkpoint_convert import (
        wan_diffusers_to_native,
    )

    return wan_diffusers_to_native(state)


def native_attn_ctx(kernel: Optional[str], device: torch.device):
    """Native SDPA backend, with a forced kernel (``flash`` / ``efficient``) on a GPU; fp32 runs force nothing."""
    from primus.backends.diffusion.attention import set_attention_backend

    set_attention_backend("sdpa")
    if kernel is None or device.type != "cuda":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION if kernel == "flash" else SDPBackend.EFFICIENT_ATTENTION])


def set_ac(model, native: bool, on: bool) -> None:
    if native:
        model.gradient_checkpointing = on
    elif on:
        model.enable_gradient_checkpointing()
    else:
        model.disable_gradient_checkpointing()


def run_h(h, xt, sigma, target, cond, bf16: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward of the hf model as the engine runs it (``predict`` under autocast), objective loss (none -> mean)."""
    dev = next(h.parameters()).device.type
    ctx = torch.autocast(dev, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
    with ctx:
        pred = h.predict(xt, sigma, cond)
        loss = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="none").mean()
    return loss, pred


def run_native(native, xt, sigma, target, cond, bf16: bool, kernel: Optional[str]):
    dev = next(native.parameters()).device
    ctx = torch.autocast(dev.type, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
    with native_attn_ctx(kernel, dev), ctx:
        pred = parity.native_predict(native, xt, sigma, cond["encoder_hidden_states"])
        loss = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="mean")
    return loss, pred


def harvest_grads(model, is_native: bool) -> Dict[str, torch.Tensor]:
    """Gradients keyed by native names; the model's ``.grad`` is released (the tensors live on in the dict)."""
    params = dict(model.named_parameters())
    grads = {k: p.grad for k, p in params.items() if p.grad is not None}
    for p in params.values():
        p.grad = None
    return grads if is_native else _to_native_names(grads)


def loss_and_grads(model, is_native, xt, sigma, target, cond, bf16, kernel=None):
    """One forward + backward from the current weights. Returns ``(loss, pred, grads)``."""
    loss, pred = (
        run_native(model, xt, sigma, target, cond, bf16, kernel)
        if is_native
        else run_h(model, xt, sigma, target, cond, bf16)
    )
    with native_attn_ctx(kernel, next(model.parameters()).device) if is_native else contextlib.nullcontext():
        loss.backward()
    return float(loss.detach()), pred.detach().float(), harvest_grads(model, is_native)


# ---------------------------------------------------------------------------------------------- hooks
class Capture:
    """Forward hooks: output of every block, and in ``sub_blocks`` the attn1/attn2/ffn/q-norm/k-norm outputs and the
    top-|x| statistics of the block output. Hooks also fire in a checkpoint recompute and overwrite the same value.
    """

    def __init__(self, model, is_native: bool, sub_blocks: Sequence[int] = SUB_BLOCKS, massive: bool = False):
        self.blocks: Dict[int, torch.Tensor] = {}
        self.subs: Dict[Tuple[int, str], torch.Tensor] = {}
        self.massive: Dict[int, Dict[str, Any]] = {}
        self._handles: List[Any] = []
        for i, b in enumerate(model.blocks):
            self._hook(b, lambda o, i=i, b=b: self._block(i, o, massive and i in sub_blocks))
            if i in sub_blocks:
                a1, a2 = (b.self_attn, b.cross_attn) if is_native else (b.attn1, b.attn2)
                for tag, mod in (
                    ("attn1", a1),
                    ("attn2", a2),
                    ("ffn", b.ffn),
                    ("q_norm", a1.norm_q),
                    ("k_norm", a1.norm_k),
                ):
                    self._hook(
                        mod,
                        lambda o, i=i, tag=tag: self.subs.__setitem__((i, tag), _first(o).detach().float()),
                    )

    def _hook(self, mod, fn):
        self._handles.append(mod.register_forward_hook(lambda m, inp, out: fn(out)))

    def _block(self, i, out, massive):
        x = _first(out).detach().float()
        self.blocks[i] = x
        if massive:
            a = x.abs().reshape(-1, x.shape[-1])  # [tokens, dim]
            tok = a.amax(-1)
            top = torch.topk(tok, 5)
            self.massive[i] = {
                "top_abs": [float(v) for v in top.values], "top_tokens": [int(t) for t in top.indices],
                "rms": float(x.pow(2).mean().sqrt()), "median_token_max": float(tok.median()),
            }  # fmt: skip

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def _first(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def block_rels(a: Capture, b: Capture) -> List[float]:
    return [rel(a.blocks[i], b.blocks[i]) for i in sorted(b.blocks)]


def sub_rels(a: Capture, b: Capture) -> Dict[str, float]:
    return {f"b{i}/{tag}": rel(a.subs[(i, tag)], b.subs[(i, tag)]) for (i, tag) in sorted(b.subs)}


# ---------------------------------------------------------------------------------------------- draws
def make_draws(batches, objective, generator_seed: int, device, dtype=None) -> List[Dict[str, Any]]:
    """The step-1 and step-2 draws of a lockstep run with this seed, and a third with sigma = 0.2 (fresh noise)."""
    from primus.backends.diffusion.diffusers.engine.engine import _to_device

    g = torch.Generator().manual_seed(generator_seed)
    draws = []
    for k, batch in enumerate(batches):
        bd = _to_device(batch, device, dtype)
        if k < 2:
            xt, sigma, target = objective.noise_batch(bd, g)
            label = f"step{k + 1}"
        else:
            x0 = bd["latents"]
            noise = torch.randn(x0.shape, generator=g, dtype=torch.float32).to(x0.device, x0.dtype)
            sigma = torch.full((x0.shape[0],), 0.2, dtype=torch.float32, device=x0.device)
            sb = sigma.view(-1, *([1] * (x0.dim() - 1)))
            xt = ((1 - sb) * x0.float() + sb * noise.float()).to(x0.dtype)
            target, label = noise - x0, "lowsigma"
        draws.append({"label": label, "xt": xt, "sigma": sigma, "target": target, "cond": bd["conditioning"],
                      "sample": list(batch.get("video_paths") or [])})  # fmt: skip
    return draws


def strata_sigmas(n: int, sampler=None) -> List[float]:
    """Equal-probability stratum midpoints of the training sigma law: ``Q((i - 0.5) / n)`` for i = 1..n."""
    from statistics import NormalDist

    shift, mean, std = (
        (3.0, 0.0, 1.0) if sampler is None else (sampler.shift, sampler.logit_mean, sampler.logit_std)
    )
    if sampler is not None:
        assert (sampler.scheme, shift, mean, std) == (
            "logit_normal",
            3.0,
            0.0,
            1.0,
        ), "sampler is not the generic sampler law"
    nd = NormalDist(mean, std)
    out = []
    for i in range(n):
        u = 1.0 / (1.0 + math.exp(-nd.inv_cdf((i + 0.5) / n)))
        out.append(shift * u / (1.0 + (shift - 1.0) * u))
    return out


def noised_draw(bd, sigma_value: float, noise_seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(xt, sigma, target)`` for a batch with a given sigma and a seeded CPU noise draw, as ``noise_batch`` does it."""
    x0 = bd["latents"]
    g = torch.Generator().manual_seed(noise_seed)
    noise = torch.randn(x0.shape, generator=g, dtype=torch.float32).to(x0.device, x0.dtype)
    sigma = torch.full((x0.shape[0],), float(sigma_value), dtype=torch.float32, device=x0.device)
    sb = sigma.view(-1, *([1] * (x0.dim() - 1)))
    xt = ((1 - sb) * x0.float() + sb * noise.float()).to(x0.dtype)
    return xt, sigma, noise - x0


def make_strata_draws(it, sampler, device, dtype, *, n_strata=16, skip=3, perm=PERM_LOOK1, noise_seed_base=1000700,
                      tail_sigmas=(), batch_offset=None, only=None) -> List[Dict[str, Any]]:  # fmt: skip
    """Confirmatory draws (one per stratum, in ``perm`` order over batches ``skip``..``skip + n - 1``), then tail probes.

    ``only`` (labels): the full plan is still walked so every draw keeps its batch, noise seed and index, but only the
    listed labels are built and returned (fp32 floor).
    """
    from diffusion_parity.trajectory import tensor_sha1

    from primus.backends.diffusion.diffusers.engine.engine import _to_device

    perm = list(perm)
    if sorted(perm) != list(range(n_strata)):
        raise ValueError(f"--perm must be a permutation of 0..{n_strata - 1}, got {perm}")
    grid = strata_sigmas(n_strata, sampler)
    if n_strata == 16:
        bad = max(abs(a - b) for a, b in zip(grid, STRATA_SIGMAS))
        assert bad < 1e-5, f"computed strata differ from the list by {bad}"
    for _ in range(skip):
        next(it)
    plan = [
        (f"s{perm[j]:02d}", grid[perm[j]], noise_seed_base + j, "confirmatory", perm[j])
        for j in range(n_strata)
    ]
    plan += [
        (f"tail{k}", float(sg), noise_seed_base + n_strata + k, "tail", None)
        for k, sg in enumerate(tail_sigmas)
    ]
    draws = []
    for j, (label, sg, seed, role, stratum) in enumerate(plan):
        batch = next(it)
        if only is not None and label not in only:
            continue
        bd = _to_device(batch, device, dtype)
        xt, sigma, target = noised_draw(bd, sg, seed)
        draws.append({
            "label": label, "xt": xt, "sigma": sigma, "target": target, "cond": bd["conditioning"],
            "sample": list(batch.get("video_paths") or []),
            "info": {"role": role, "stratum": stratum, "batch_index": skip + j, "noise_seed": seed,
                     "sigma_value": sg, "xt_sha1": tensor_sha1(xt)},
        })  # fmt: skip
    if only is not None and sorted(d["label"] for d in draws) != sorted(only):
        raise ValueError(f"--only-draws {sorted(only)} not all in the plan {[x[0] for x in plan]}")
    return draws


def as_fp32(d: Mapping[str, Any]) -> Dict[str, Any]:
    cond = {
        k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in d["cond"].items()
    }
    return {"xt": d["xt"].float(), "sigma": d["sigma"].float(), "target": d["target"].float(), "cond": cond}


# ---------------------------------------------------------------------------------------------- the census
class Run:
    def __init__(self, label, loss, pred, grads, cap, seconds, peak):
        self.label, self.loss, self.pred, self.grads, self.cap, self.seconds, self.peak = (
            label,
            loss,
            pred,
            grads,
            cap,
            seconds,
            peak,
        )


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Accumulator:
    """fp32 CPU sums over the confirmatory draws of g_ref, e_H = g_H - g_ref and e_N, plus the scalar norms."""

    def __init__(self):
        self.n = 0
        self.sum: Dict[str, Dict[str, torch.Tensor]] = {"ref": {}, "H": {}, "N": {}}
        self.sq = {"ref": 0.0, "H": 0.0, "N": 0.0}  # sum over draws of |.|^2

    @torch.no_grad()
    def add(self, ref, gh, gn) -> None:
        for k, r in ref.items():
            for tag, g in (("ref", r), ("H", gh[k] - r), ("N", gn[k] - r)):
                self.sq[tag] += float(g.double().pow(2).sum())
                c = g.float().cpu()
                if k in self.sum[tag]:
                    self.sum[tag][k] += c
                else:
                    self.sum[tag][k] = c
        self.n += 1

    @torch.no_grad()
    def finalize(self) -> Dict[str, Any]:
        n = self.n
        if n < 2:
            return {"n": n}
        norm2 = {t: sum(float(v.double().pow(2).sum()) for v in d.values()) for t, d in self.sum.items()}
        s2g = (self.sq["ref"] - norm2["ref"] / n) / (n - 1)
        out: Dict[str, Any] = {"n": n, "sigma2_g": s2g, "sum_g_ref_norm2": norm2["ref"]}
        for tag in ("H", "N"):
            num = den = 0.0
            for k, r in self.sum["ref"].items():
                a = r + self.sum[tag][k]
                num += float((r.double() * torch.sign(a.double())).sum())
                den += float(r.double().abs().sum())
            out[tag] = {
                "bias_index": norm2[tag] / self.sq[tag] if self.sq[tag] > 0 else float("nan"),
                "rho": (self.sq[tag] / n) / s2g if s2g > 0 else float("nan"),
                "mean_err_norm2": self.sq[tag] / n,
                "accumulated_ds": num / den if den > 0 else float("nan"),
            }
        out["rho_excess"] = out["H"]["rho"] - out["N"]["rho"]
        return out


def census_draw(h, native, draw, *, bf16_runs: bool, massive: bool = True, log=print, repeats: bool = True,
                acc: Optional[Accumulator] = None) -> Dict[str, Any]:  # fmt: skip
    dev = next(h.parameters()).device
    f32 = as_fp32(draw)
    cuda = dev.type == "cuda"

    def go(label, which, precision, kernel=None, ac=False, keep_cap=True) -> Run:
        is_native = which == "N"
        model = native if is_native else h
        set_ac(model, is_native, ac)
        model.train()
        data = f32 if precision == "fp32" else draw
        cap = Capture(
            model,
            is_native,
            sub_blocks=SUB_BLOCKS if label in ("N_fp32", "H_fp32", "H_bf16_a", "N_bf16_a") else (),
            massive=massive and label == "N_fp32",
        )
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        _sync()
        t0 = time.perf_counter()
        try:
            loss, pred, grads = loss_and_grads(
                model,
                is_native,
                data["xt"],
                data["sigma"],
                data["target"],
                data["cond"],
                precision == "bf16",
                kernel,
            )
        finally:
            cap.close()
        _sync()
        r = Run(
            label,
            loss,
            pred,
            grads,
            cap,
            time.perf_counter() - t0,
            torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
        )
        log(f"[census] {draw['label']} {label}: loss {loss:.8f} {r.seconds:.1f}s peak {r.peak:.1f} GB")
        return r

    out: Dict[str, Any] = {
        "label": draw["label"],
        "sample": draw["sample"],
        "sigma": float(draw["sigma"][0]),
        "runs": {},
        **draw.get("info", {}),
    }
    ref = go("N_fp32", "N", "fp32", ac=cuda)
    hf32 = go("H_fp32", "H", "fp32", ac=cuda)
    out["m1"] = {
        "loss_rel": abs(hf32.loss - ref.loss) / abs(ref.loss),
        "out_cos": cosine(hf32.pred, ref.pred),
        "block_rel": block_rels(hf32.cap, ref.cap),
        "grads": compare_grads(hf32.grads, ref.grads),
        "sub_rel_fp32_h_vs_n": sub_rels(hf32.cap, ref.cap),
        "massive_activations": ref.cap.massive,
    }
    out["runs"]["N_fp32"] = {"loss": ref.loss, "seconds": ref.seconds, "peak_gb": ref.peak}
    out["runs"]["H_fp32"] = {"loss": hf32.loss, "seconds": hf32.seconds, "peak_gb": hf32.peak}
    del hf32.grads
    if not bf16_runs:
        return out

    ha = go("H_bf16_a", "H", "bf16")
    na = go("N_bf16_a", "N", "bf16", kernel="flash")
    cmp = {}
    own32 = {"H_bf16_a": hf32.cap, "N_bf16_a": ref.cap}
    for r in (ha, na):  # M2: error against the fp32 reference
        g = compare_grads(r.grads, ref.grads)
        cmp[r.label] = {"grads": {k: v for k, v in g.items() if k != "tensors"}, "loss_rel": abs(r.loss - ref.loss) / abs(ref.loss),
                        "out_cos": cosine(r.pred, ref.pred), "block_rel_vs_own_fp32": block_rels(r.cap, own32[r.label]),
                        "sub_rel_vs_own_fp32": sub_rels(r.cap, own32[r.label])}  # fmt: skip
    out["m2"] = cmp
    out["h_vs_n_bf16"] = {"block_rel": block_rels(ha.cap, na.cap), "sub_rel": sub_rels(ha.cap, na.cap),
                          "grads": {k: v for k, v in compare_grads(ha.grads, na.grads).items() if k != "tensors"},
                          "loss_rel": abs(ha.loss - na.loss) / abs(na.loss)}  # fmt: skip
    if acc is not None and draw.get("info", {}).get("role", "confirmatory") == "confirmatory":
        acc.add(ref.grads, ha.grads, na.grads)
    del ref.grads, hf32.cap, ref.cap
    floors = {}
    for tag, label, which, kernel, other in (("H_repeat", "H_bf16_b", "H", None, ha), ("N_repeat", "N_bf16_b", "N", "flash", na),
                                              ("N_flash_vs_eff", "N_bf16_eff", "N", "efficient", na)):  # fmt: skip
        if tag.endswith("repeat") and not repeats:
            continue
        r = go(label, which, "bf16", kernel=kernel)  # compared at once, then released (memory)
        g = compare_grads(r.grads, other.grads)
        floors[tag] = {"grads": {k: v for k, v in g.items() if k != "tensors"}, "loss_rel": abs(r.loss - other.loss) / abs(other.loss),
                       "block_rel": block_rels(r.cap, other.cap)}  # fmt: skip
        out["runs"][r.label] = {"loss": r.loss, "seconds": r.seconds, "peak_gb": r.peak}
        del r
        if cuda:
            torch.cuda.empty_cache()
    out["m3"] = floors
    for r in (ha, na):
        out["runs"][r.label] = {"loss": r.loss, "seconds": r.seconds, "peak_gb": r.peak}
    return out


# ---------------------------------------------------------------------------------------------- fp32 floor: fp32 floor
FLOOR_SEEDS = {"a": 20261208, "b": 20261209}
FLOOR_FACTOR = 3.0


def perturb_one_ulp(model, seed: int) -> Dict[str, int]:
    """In place: on about half of the elements of every fp32 parameter, move one ulp up or down (``nextafter``).

    The mask and the direction come from a CPU generator seeded with ``seed`` (parameters in ``named_parameters`` order).
    Returns ``{"moved": n, "total": n}``.
    """
    g = torch.Generator().manual_seed(seed)
    moved = total = 0
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.dtype != torch.float32:
                raise ValueError(f"fp32 floor needs fp32 parameters, got {p.dtype}")
            m = (torch.rand(p.shape, generator=g) < 0.5).to(p.device)
            s = torch.where(torch.rand(p.shape, generator=g) < 0.5, 1.0, -1.0).to(p.device)
            new = torch.nextafter(p, s * float("inf"))
            p.copy_(torch.where(m, new, p))
            moved += int(m.sum())
            total += p.numel()
    return {"moved": moved, "total": total}


def param_checksum(model) -> int:
    """Bit-level checksum of the fp32 parameters (int32 view, int64 sum)."""
    with torch.no_grad():
        return sum(
            int(p.detach().contiguous().view(torch.int32).sum(dtype=torch.int64)) for p in model.parameters()
        )


def snapshot_params(model) -> Dict[str, torch.Tensor]:
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters()}


def restore_params(model, snap: Mapping[str, torch.Tensor], checksum: int) -> None:
    with torch.no_grad():
        for k, p in model.named_parameters():
            p.copy_(snap[k])
    got = param_checksum(model)
    if got != checksum:
        raise RuntimeError(f"parameter restore is not bit-exact: checksum {got} != {checksum}")


def group_norms(g: Mapping[str, torch.Tensor]) -> Dict[str, float]:
    """L2 norm per group (and ``global``) of a gradient dict, in fp64."""
    sq: Dict[str, float] = {}
    for k, v in g.items():
        gk = group_of(k)
        sq[gk] = sq.get(gk, 0.0) + float(v.detach().double().pow(2).sum())
    out = {k: math.sqrt(v) for k, v in sorted(sq.items())}
    out["global"] = math.sqrt(sum(sq.values()))
    return out


def floor_verdict(draws: Mapping[str, Mapping[str, float]], hot=("s00", "s05")) -> Dict[str, Any]:
    """The fp32 floor rule. ``draws[label] = {"R": rel(H,N), "floor_rels": [3 floors]}``."""
    per = {}
    for label, d in draws.items():
        f32 = max(d["floor_rels"])
        thr = max(M1["global_rel"], FLOOR_FACTOR * f32)
        per[label] = {"R": d["R"], "F32": f32, "threshold": thr, "pass": d["R"] <= thr}
    all_pass = all(v["pass"] for v in per.values())
    hot_floor = all(per[h]["F32"] > M1["global_rel"] for h in hot if h in per) and all(h in per for h in hot)
    if not all_pass:
        verdict = "IMPLEMENTATION DIFFERENCE"
    elif hot_floor:
        verdict = "EXPLAINED"
    else:
        verdict = "NOT REPRODUCED"
    return {"verdict": verdict, "per_draw": per}


class DxCapture:
    """Norm of dL/dx at every block output (tensor hooks on the block outputs; report only)."""

    def __init__(self, model, is_native: bool):
        self.norms: Dict[int, float] = {}
        self._handles = []
        for i, b in enumerate(model.blocks):
            self._handles.append(b.register_forward_hook(lambda m, inp, out, i=i: self._fwd(i, out)))

    def _fwd(self, i, out):
        o = _first(out)
        if torch.is_tensor(o) and o.requires_grad:
            o.register_hook(lambda g, i=i: self.norms.__setitem__(i, float(g.detach().double().norm())))

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def fp32_floor_draw(h, native, draw, snap, checksum, *, log=print, profile: bool = False) -> Dict[str, Any]:
    """fp32 floor variants on one draw: N_fp32, N_fp32_b, N32~a, N32~b, H_fp32, N_bf16 (all gradients against N_fp32)."""
    dev = next(h.parameters()).device
    cuda = dev.type == "cuda"
    f32 = as_fp32(draw)
    out: Dict[str, Any] = {"label": draw["label"], **draw.get("info", {}), "variants": {}, "norms": {}}

    def variant(name, which, bf16, kernel=None, dx=False, prof=False):
        is_native = which == "N"
        model = native if is_native else h
        set_ac(model, is_native, cuda and not bf16)
        model.train()
        data = draw if bf16 else f32
        cap = DxCapture(model, is_native) if dx else None
        _sync()
        t0 = time.perf_counter()
        kernels = None
        try:
            if prof and cuda:
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CUDA]) as pr:
                    loss, pred, grads = loss_and_grads(model, is_native, data["xt"], data["sigma"], data["target"],
                                                       data["cond"], bf16, kernel)  # fmt: skip
                    _sync()
                kernels = sorted({e.key for e in pr.key_averages()
                                  if any(t in e.key.lower() for t in ("attn", "flash", "fmha", "sdpa", "softmax"))})  # fmt: skip
            else:
                loss, pred, grads = loss_and_grads(model, is_native, data["xt"], data["sigma"], data["target"],
                                                   data["cond"], bf16, kernel)  # fmt: skip
        finally:
            if cap is not None:
                cap.close()
        _sync()
        sec = time.perf_counter() - t0
        log(f"[floor] {draw['label']} {name}: loss {loss:.9f} {sec:.1f}s")
        rec = {"loss": loss, "seconds": sec}
        if cap is not None:
            rec["dx_norms"] = {str(k): v for k, v in sorted(cap.norms.items())}
        if kernels is not None:
            rec["attention_kernels"] = kernels
        out["variants"][name] = rec
        out["norms"][name] = group_norms(grads)
        return grads, loss, pred

    ref, ref_loss, _ = variant("N_fp32", "N", False, dx=True, prof=profile)
    out["loss_equal_strata_input"] = ref_loss  # compared with strata's value by the caller

    def vs_ref(name, grads, loss):
        c = compare_grads(grads, ref)
        out["variants"][name].update(
            loss_rel=abs(loss - ref_loss) / abs(ref_loss),
            global_=c["global"], groups=c["groups"],
        )  # fmt: skip
        return c["global"]["rel"]

    floor_rels = []
    g, l, _ = variant("N_fp32_b", "N", False)
    floor_rels.append(vs_ref("N_fp32_b", g, l))
    del g
    for tag, seed in FLOOR_SEEDS.items():
        stat = perturb_one_ulp(native, seed)
        try:
            g, l, _ = variant(f"N32~{tag}", "N", False)
        finally:
            restore_params(native, snap, checksum)
        out["variants"][f"N32~{tag}"]["perturbation"] = stat
        floor_rels.append(vs_ref(f"N32~{tag}", g, l))
        del g
        if cuda:
            torch.cuda.empty_cache()
    g, l, _ = variant("H_fp32", "H", False)
    R = vs_ref("H_fp32", g, l)
    del g
    if cuda:  # report only; the CPU unit tests skip bf16 as the census does
        g, l, _ = variant("N_bf16", "N", True, kernel="flash", dx=True)
        vs_ref("N_bf16", g, l)
    del ref
    if cuda:
        torch.cuda.empty_cache()
    out["floor_rels"], out["R"] = floor_rels, R
    return out


# ---------------------------------------------------------------------------------------------- statistics (M2t)
def t_cdf(t: float, df: int) -> float:
    """Student-t CDF by Simpson integration of the density (no scipy in the image)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    n = 4000
    h = abs(t) / n
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)  # noqa: E731
    acc = f(0) + f(abs(t)) + sum((4 if k % 2 else 2) * f(k * h) for k in range(1, n))
    half = acc * h / 3
    return 0.5 + math.copysign(half, t)


def t_crit(df: int, alpha: float = 0.025) -> float:
    """One-sided critical value (tabulated for the n = 16 / 32, bisection otherwise)."""
    if alpha == M2t["alpha"] and (df + 1) in M2t["t"]:
        return M2t["t"][df + 1]
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < 1 - alpha else (lo, mid)
    return (lo + hi) / 2


def mean_sd(x: Sequence[float]) -> Tuple[float, float]:
    n = len(x)
    m = sum(x) / n
    return m, (math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1)) if n > 1 else float("nan"))


def interval(x: Sequence[float]) -> Dict[str, float]:
    """Mean with a two-sided 95% t interval."""
    m, sd = mean_sd(x)
    half = t_crit(len(x) - 1, 0.025) * sd / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return {"mean": m, "sd": sd, "lo": m - half, "hi": m + half, "n": len(x)}


def primary_verdict(
    deltas: Sequence[float], delta: float = M2t["delta"], guard: float = M2t["guard"]
) -> Dict[str, Any]:
    """The M2t primary: PASS / LESS ACCURATE / INCONCLUSIVE from the per-draw ``Delta_j = ds_H - ds_N``."""
    finite = [d for d in deltas if math.isfinite(d)]
    n = len(finite)
    m, s = mean_sd(finite)
    half = t_crit(n - 1) * s / math.sqrt(n)
    lb, ub = m - half, m + half
    hits = [j for j, d in enumerate(deltas) if not math.isfinite(d) or d < guard]
    if lb >= -delta:
        verdict = "PASS" + (" with tail flag" if hits else "")
        label = (
            "H more accurate"
            if lb > 0
            else ("H slightly less accurate, within margin" if ub < 0 else "H as accurate as native")
        )
    elif ub < 0 and m <= -delta:
        verdict, label = "LESS ACCURATE", "H measurably less accurate in bf16"
    else:
        verdict, label = "INCONCLUSIVE", "no verdict at this n"
    return {"n": n, "mean": m, "sd": s, "lb": lb, "ub": ub, "t": t_crit(n - 1), "verdict": verdict, "label": label,
            "guard_hits": hits, "delta_margin": delta}  # fmt: skip


def holm(pvals: Mapping[str, float], alpha: float = M2t["holm_alpha"]) -> Dict[str, bool]:
    """Holm-Bonferroni step-down: ``name -> rejected`` at family level ``alpha``."""
    order = sorted(pvals, key=lambda k: pvals[k])
    m, out, stop = len(order), {}, False
    for i, k in enumerate(order):
        stop = stop or not pvals[k] <= alpha / (m - i)
        out[k] = not stop
    return out


def ols_slope(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return {"slope": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": n}
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    res = sum((c - (my + b * (a - mx))) ** 2 for a, c in zip(x, y))
    se = math.sqrt(res / (n - 2) / sxx) if n > 2 else float("nan")
    half = t_crit(n - 2) * se
    return {"slope": b, "lo": b - half, "hi": b + half, "n": n}


def _ds(d: Mapping[str, Any], variant: str) -> float:
    return d["m2"][variant]["grads"]["global"]["ds"]


def m2_ttest(draws: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Primary, secondaries 1-5 and the tail-probe table (the one-sided t rule); only confirmatory draws count."""
    conf = [d for d in draws if d.get("role", "confirmatory") == "confirmatory"]
    tails = [d for d in draws if d.get("role") == "tail"]
    deltas = [_ds(d, "H_bf16_a") - _ds(d, "N_bf16_a") for d in conf]
    prim = primary_verdict(deltas)
    prim["per_draw"] = [{"label": d["label"], "stratum": d.get("stratum"), "sigma": d["sigma"], "delta": x,
                         "ds_H": _ds(d, "H_bf16_a"), "ds_N": _ds(d, "N_bf16_a")} for d, x in zip(conf, deltas)]  # fmt: skip
    res: Dict[str, Any] = {"primary": prim}
    # 1 and 2
    lr = [
        math.log(
            d["m2"]["H_bf16_a"]["grads"]["global"]["rel"] / d["m2"]["N_bf16_a"]["grads"]["global"]["rel"]
        )
        for d in conf
    ]
    iv = interval(lr)
    res["global_rel_ratio"] = {"geo_mean": math.exp(iv["mean"]), "lo": math.exp(iv["lo"]), "hi": math.exp(iv["hi"]),
                               "h_better_draws": sum(v < 0 for v in lr), "n": len(lr)}  # fmt: skip
    errs = []
    for d in conf:
        ref = d["runs"]["N_fp32"]["loss"]
        errs.append({a: d["runs"][a]["loss"] - ref for a in ("H_bf16_a", "N_bf16_a")} | {"ref": ref})
    llr = [math.log(abs(e["H_bf16_a"]) / abs(e["N_bf16_a"])) for e in errs if e["H_bf16_a"] and e["N_bf16_a"]]
    res["loss_error"] = {
        "ratio": {k: (math.exp(v) if k in ("mean", "lo", "hi") else v) for k, v in interval(llr).items()} if len(llr) > 1 else {},
        "bias_rel": {a: interval([e[a] / e["ref"] for e in errs]) for a in ("H_bf16_a", "N_bf16_a")},
    }  # fmt: skip
    # 3: per group, Holm over the groups
    groups = sorted(conf[0]["m2"]["H_bf16_a"]["grads"]["groups"])
    n = len(conf)
    per_group, pv = {}, {}
    for g in groups:
        dg = [
            d["m2"]["H_bf16_a"]["grads"]["groups"][g]["ds"] - d["m2"]["N_bf16_a"]["grads"]["groups"][g]["ds"]
            for d in conf
        ]
        m, sd = mean_sd(dg)
        t = (
            (m + M2t["delta"]) / (sd / math.sqrt(n))
            if sd > 0
            else (math.inf if m + M2t["delta"] > 0 else -math.inf)
        )
        pv[g] = t_cdf(t, n - 1) if math.isfinite(t) else (1.0 if t > 0 else 0.0)
        per_group[g] = {"mean_delta": m, "sd": sd, "p": pv[g]}
    rej = holm(pv)
    for g in groups:
        per_group[g]["localized_deficit"] = rej[g]
    res["groups"] = {"per_group": per_group, "deficits": [g for g in groups if rej[g]]}
    # 4: sigma trend (and the tail probes beside it)
    logit = [math.log(d["sigma"] / (1 - d["sigma"])) for d in conf]
    res["sigma_trend"] = ols_slope(logit, deltas) if n > 2 else {}
    res["tail_probes"] = [{"label": d["label"], "sigma": d["sigma"], "delta": _ds(d, "H_bf16_a") - _ds(d, "N_bf16_a"),
                           "gradient_rel_H": d["m2"]["H_bf16_a"]["grads"]["global"]["rel"],
                           "gradient_rel_N": d["m2"]["N_bf16_a"]["grads"]["global"]["rel"]} for d in tails]  # fmt: skip
    # 5: forward profile, report only
    res["forward"] = [{"label": d["label"], "max_block_rel_H": max(d["m2"]["H_bf16_a"]["block_rel_vs_own_fp32"]),
                       "max_block_rel_N": max(d["m2"]["N_bf16_a"]["block_rel_vs_own_fp32"])} for d in conf]  # fmt: skip
    # floors
    res["floors"] = {
        "flash_vs_eff_global_rel": [d["m3"]["N_flash_vs_eff"]["grads"]["global"]["rel"] for d in conf if "m3" in d],
        "repeat_bit_identical": {
            t: [d["m3"][t]["grads"]["global"]["rel"] == 0.0 and d["m3"][t]["loss_rel"] == 0.0 for d in conf if t in d.get("m3", {})]
            for t in ("H_repeat", "N_repeat")
        },
    }  # fmt: skip
    return res


def m2_ratio(draws: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The version-2 worst-case rule, kept as a report-only reference."""
    fails, margins = [], {}
    for d in draws:
        h, n = d["m2"]["H_bf16_a"], d["m2"]["N_bf16_a"]
        for g, hm in h["grads"]["groups"].items():
            nm = n["grads"]["groups"][g]
            ok_rel = hm["rel"] <= M2["rel_factor"] * nm["rel"] + M2["rel_add"]
            ok_ds = hm["ds"] >= nm["ds"] - M2["ds_slack"]
            margins.setdefault(g, []).append(
                {
                    "draw": d["label"],
                    "H_rel": hm["rel"],
                    "N_rel": nm["rel"],
                    "H_ds": hm["ds"],
                    "N_ds": nm["ds"],
                }
            )
            if not (ok_rel and ok_ds):
                fails.append(
                    f"{d['label']} {g}: H rel {hm['rel']:.3f} vs N {nm['rel']:.3f}, ds H {hm['ds']:.3f} vs N {nm['ds']:.3f}"
                )
        hf, nf = max(h["block_rel_vs_own_fp32"]), max(n["block_rel_vs_own_fp32"])
        if not hf <= M2["fwd_factor"] * nf + M2["fwd_add"]:
            fails.append(f"{d['label']} forward: max block rel H {hf:.4f} vs N {nf:.4f}")
    return {"pass": not fails, "failures": fails, "groups": margins}


def evaluate(draws: Sequence[Dict[str, Any]], accumulate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """M1 (worst case over all draws) and M2t (confirmatory draws), with the numbers that decide them.

    The per-tensor M1 check uses the cosine and does not see a scaled gradient (one half the size has the cosine 1.0);
    the worst per-tensor relative error and its tensor come back as ``M1["worst_tensor_rel"]`` and are printed for the
    reader, and a pass rule on it with a calibrated threshold is a later step."""
    m1_fail, worst = [], {
        "loss_rel": 0.0,
        "out_cos": 1.0,
        "block_rel": 0.0,
        "tensor_cos": 1.0,
        "global_rel": 0.0,
    }
    widest: Optional[Dict[str, Any]] = None  # information only: no rule reads it
    for i, d in enumerate(draws):
        m = d["m1"]
        seen = m["grads"].get("max_tensor_rel")  # a draw of an older census file has none
        if seen is not None and (widest is None or rel_rank(seen[1]) > rel_rank(widest["rel"])):
            widest = {"rel": seen[1], "tensor": seen[0], "draw": d.get("label", i)}
        metrics = {
            "loss_rel": m["loss_rel"],
            "out_cos": m["out_cos"],
            "block_rel": m["block_rel"],
            "tensor_cos": m["grads"]["min_tensor_cos"][1],
            "global_rel": m["grads"]["global"]["rel"],
        }
        # a metric that is not finite fails M1, and stays in the worst case below (max / min would drop a nan)
        m1_fail += [f"draw {d.get('label', i)}: {k} is not finite" for k in nonfinite(metrics)]
        worst["loss_rel"] = worst_max(worst["loss_rel"], metrics["loss_rel"])
        worst["out_cos"] = worst_min(worst["out_cos"], metrics["out_cos"])
        worst["block_rel"] = worst_max(worst["block_rel"], *metrics["block_rel"])
        worst["tensor_cos"] = worst_min(worst["tensor_cos"], metrics["tensor_cos"])
        worst["global_rel"] = worst_max(worst["global_rel"], metrics["global_rel"])
    for k in ("loss_rel", "block_rel", "global_rel"):
        if not worst[k] <= M1[k]:
            m1_fail.append(f"{k} {worst[k]:.3e} > {M1[k]:.0e}")
    for k in ("out_cos", "tensor_cos"):
        if not worst[k] >= M1[k]:
            m1_fail.append(f"{k} {worst[k]:.8f} < {M1[k]}")
    res: Dict[str, Any] = {
        "M1": {
            "pass": not m1_fail,
            "worst": worst,
            "failures": m1_fail,
            "n_draws": len(draws),
            "worst_tensor_rel": widest,
        }
    }
    if not all("m2" in d for d in draws):
        return res
    res["M2t"] = m2_ttest(draws)
    if accumulate:
        res["M2t"]["accumulated"] = accumulate
    res["M2_ratio_reference"] = m2_ratio(
        [d for d in draws if d.get("role", "confirmatory") == "confirmatory"]
    )
    return res


# ---------------------------------------------------------------------------------------------- CLI
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=10007)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--design", choices=("pilot", "strata"), default="pilot", help="pilot: 3 draws; strata: strata"
    )
    p.add_argument("--n-strata", type=int, default=16)
    p.add_argument("--skip-batches", type=int, default=3, help="batches of the --seed latents stream to skip")
    p.add_argument(
        "--perm", default=",".join(map(str, PERM_LOOK1)), help="stratum index of confirmatory batch j"
    )
    p.add_argument("--noise-seed-base", type=int, default=1000700)
    p.add_argument(
        "--tail-sigmas",
        default="0.1,0.2",
        help="exploratory draws after the strata (excluded from statistics)",
    )
    p.add_argument(
        "--repeat-draws",
        type=int,
        default=2,
        help="H_bf16_b / N_bf16_b only on the first N confirmatory draws",
    )
    p.add_argument("--accumulate", choices=("cpu", "off"), default="cpu")
    p.add_argument("--look", type=int, choices=(1, 2), default=1)
    p.add_argument(
        "--prior", default=None, help="look-1 census.json whose confirmatory draws are pooled (look 2)"
    )
    p.add_argument(
        "--only-draws",
        default="",
        help="comma list of draw labels (s00,...); others are skipped (fp32 floor)",
    )
    p.add_argument(
        "--fp32-floor", action="store_true", help="fp32 floor: fp32 floor variants on the --only-draws draws"
    )
    a = p.parse_args(argv)
    a.only_list = [x for x in a.only_draws.split(",") if x] or None
    if a.fp32_floor and not (a.only_list and a.design == "strata"):
        p.error("--fp32-floor needs --design strata and --only-draws")
    a.perm_list = [int(x) for x in a.perm.split(",") if x != ""]
    a.tail_list = [float(x) for x in a.tail_sigmas.split(",") if x.strip()]
    if a.look == 2 and not a.prior:
        p.error("--look 2 needs --prior <look-1 census.json>")
    return a


def run(args: argparse.Namespace) -> Dict[str, Any]:
    from diffusion_parity import wan_trajectory as wt

    wt.check_env()
    os.makedirs(args.out, exist_ok=True)
    meta: Dict[str, Any] = {"args": vars(args), "start": wt._times(), "status": "running"}
    meta_path = os.path.join(args.out, "meta.json")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    meta["fp32_settings"] = {
        "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }  # fmt: skip
    meta.update(
        torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    )

    def write():
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=1, default=repr)

    write()
    t_start = time.time()
    try:
        targs = wt.parse_args(
            [
                "--weights",
                args.weights,
                "--data",
                args.data,
                "--steps",
                "3",
                "--seed",
                str(args.seed),
                "--variants",
                "hf",
                "--out",
                args.out,
            ]
        )
        trainer = wt.build_trainer(targs)
        h, loop, engine = trainer.engine.module, trainer.loop, trainer.engine
        native = parity.build_native_from_diffusers(h)
        meta["build_s"] = time.time() - t_start
        it = iter(loop.data)
        if args.design == "pilot":
            batches = [next(it) for _ in range(3)]
            draws = make_draws(batches, loop.objective, args.seed, engine.config.device, engine._dtype())
        else:
            draws = make_strata_draws(
                it, loop.objective.sampler, engine.config.device, engine._dtype(), n_strata=args.n_strata,
                skip=args.skip_batches, perm=args.perm_list, noise_seed_base=args.noise_seed_base,
                tail_sigmas=args.tail_list, only=args.only_list,
            )  # fmt: skip
        meta["latent_dtype"] = str(draws[0]["xt"].dtype)
        meta["latent_shape"] = list(draws[0]["xt"].shape)
        if args.fp32_floor:
            return _run_floor(args, meta, write, h, native, draws, t_start)
        census, cuda = [], torch.cuda.is_available()
        acc = Accumulator() if args.accumulate == "cpu" and args.design == "strata" else None
        n_conf = 0
        for d in draws:
            conf = d.get("info", {}).get("role", "confirmatory") == "confirmatory"
            census.append(
                census_draw(
                    h,
                    native,
                    d,
                    bf16_runs=cuda,
                    repeats=args.design == "pilot" or n_conf < args.repeat_draws,
                    acc=acc,
                )
            )
            n_conf += conf
            write()
        pooled = list(census)
        if args.prior:
            with open(args.prior) as fh:
                prior = json.load(fh)["draws"]
            pooled = [d for d in prior if d.get("role", "confirmatory") == "confirmatory"] + census
            meta["prior_draws"] = len(pooled) - len(census)
        verdict = evaluate(pooled, acc.finalize() if acc is not None else None)
        meta.update(status="ok", census=census, verdict=verdict, wall_s=time.time() - t_start,
                    peak_gb_process=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0, end=wt._times())  # fmt: skip
        with open(os.path.join(args.out, "census.json"), "w") as fh:
            json.dump({"draws": census, "verdict": verdict}, fh, default=repr)
        meta.pop("census")
    except BaseException as exc:  # noqa: BLE001
        meta.update(
            status=f"error: {type(exc).__name__}: {exc}", traceback=traceback.format_exc(), end=wt._times()
        )
        print(meta["traceback"], file=sys.stderr, flush=True)
    write()
    return meta


def _run_floor(args, meta, write, h, native, draws, t_start) -> Dict[str, Any]:
    """fp32 floor driver: per draw the floor variants, the xt_sha1 check against strata, and the verdict.

    The strata census is read from ``strata/census.json`` next to the ``--out`` directory (a sibling directory).
    """
    from diffusion_parity import wan_trajectory as wt

    prior_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "strata", "census.json")
    with open(prior_path) as fh:
        prior = {d["label"]: d for d in json.load(fh)["draws"]}
    snap, checksum = snapshot_params(native), param_checksum(native)
    res = {}
    for i, d in enumerate(draws):
        want = prior[d["label"]]["xt_sha1"]
        got = d["info"]["xt_sha1"]
        if got != want:
            raise RuntimeError(f"{d['label']}: xt_sha1 {got} != strata {want}")
        r = fp32_floor_draw(h, native, d, snap, checksum, profile=i == 0)
        r["xt_sha1_equals_strata"] = True
        strata_loss = prior[d["label"]]["runs"]["N_fp32"]["loss"]
        r["N_fp32_loss_rel_vs_strata"] = abs(r.pop("loss_equal_strata_input") - strata_loss) / abs(
            strata_loss
        )
        res[d["label"]] = r
        meta["floor_draws"] = res
        write()
    verdict = floor_verdict(res)
    meta.update(status="ok", verdict=verdict, wall_s=time.time() - t_start, end=wt._times())
    with open(os.path.join(args.out, "floor.json"), "w") as fh:
        json.dump({"draws": res, "verdict": verdict}, fh, default=repr)
    meta.pop("floor_draws", None)
    write()
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    meta = run(parse_args(argv))
    v = meta.get("verdict", {})
    print(f"[census] status: {meta['status']}", flush=True)
    if "per_draw" in v:
        print(f"[floor] verdict: {v['verdict']}", flush=True)
        for k, x in v["per_draw"].items():
            print(
                f"[floor] {k}: R={x['R']:.3e} F32={x['F32']:.3e} thr={x['threshold']:.3e} pass={x['pass']}",
                flush=True,
            )
    if "M1" in v:
        print(
            f"[census] M1: {'PASS' if v['M1']['pass'] else 'FAIL'} {v['M1']['worst']} {v['M1']['failures'][:6]}",
            flush=True,
        )
        print(f"[census] M1: {describe_worst_tensor_rel(v['M1'].get('worst_tensor_rel'))}", flush=True)
    if "M2t" in v:
        pr = v["M2t"]["primary"]
        print(f"[census] M2t: {pr['verdict']} ({pr['label']}) n={pr['n']} m={pr['mean']:+.4f} s={pr['sd']:.4f} "
              f"LB={pr['lb']:+.4f} UB={pr['ub']:+.4f} guard={pr['guard_hits']} deficits={v['M2t']['groups']['deficits']}", flush=True)  # fmt: skip
    if "M2_ratio_reference" in v:
        print(
            f"[census] M2_ratio_reference: {'PASS' if v['M2_ratio_reference']['pass'] else 'FAIL'} (report only)",
            flush=True,
        )
    return 0 if meta["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
