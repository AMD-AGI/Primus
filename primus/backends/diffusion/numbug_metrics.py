###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Read-only bias metrics of the FLUX trainer: NUMBUG_METRICS=1 (with NUMBUG_OUT), every NUMBUG_METRICS_EVERY steps
(default 100) and step 1, never on a census step (NUMBUG_CENSUS_STEP, one step or a list: the census checks every op of that step).

Rows are FP64 [sum, sumsq, count, absmax] per tensor site, summed over the ranks (absmax: max), rank 0 writes:
  * act.jsonl   C: "lin_out.<module>" every Linear's output; "lin_dgrad.<module>" the gradient of the Linear's input
                (the dgrad output: every block Linear is the only consumer of its input; tensor hook registered in the
                forward hook); "norm_in.<module>" every LayerNorm / RMSNorm input; "resid.<block>.{img,txt,x}" every
                double / single block's output (the residual stream after the block);
                D: "attn.<block>" per attention call (q, k after QK-norm and RoPE): on batch 0, every head,
                NUMBUG_METRICS_ATTN_ROWS (default 256) evenly strided query rows against all keys, FP32 logits
                q.k / sqrt(d): "attn_maxlogit" (max over rows of the row max: absmax column), "attn_logit" (sum, sumsq,
                count of the logits), "attn_entropy" (sum of the row softmax entropies in nats, count = rows),
                "attn_out" the attention output (all rows);
                F: "pred" the DiT prediction, "target" the flow-matching target, "loss_t<b>" the per-sample MSE in
                timestep bucket b (t in [b/4, (b+1)/4)), count = samples;
  * opt.jsonl   B: after the optimizer step, per parameter: "w" the FP32 master weight, "m" Adam exp_avg, "v" exp_avg_sq,
                "u" the AdamW update of this step, -lr * (m_hat / (sqrt(v_hat) + eps) + wd * w) (w after the step: the
                relative difference to w before it is lr * wd), as [sum, sumsq, count] each.
Nothing here writes to a tensor the step uses, draws RNG or calls a Turbo kernel: with metrics on, the loss is bit
identical to metrics off.
"""
from __future__ import annotations

import json
import math
import os

import torch

ON = os.environ.get("NUMBUG_METRICS", "0") == "1"
EVERY = int(os.environ.get("NUMBUG_METRICS_EVERY", "100") or 100)
ATTN_ROWS = int(os.environ.get("NUMBUG_METRICS_ATTN_ROWS", "256") or 256)
CENSUS_STEPS = {int(x) for x in os.environ.get("NUMBUG_CENSUS_STEP", "0").split(",") if x.strip() and int(x) > 0}

# the active collector during a metric step (math.attention / train_pipeline.compute_loss call into it); None otherwise
ACTIVE = [None]


def on() -> bool:
    return ON and bool(os.environ.get("NUMBUG_OUT", ""))


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


@torch.no_grad()
def _row(x) -> torch.Tensor:
    x = _local(x).detach()
    f = x.float()
    return torch.stack([x.sum(dtype=torch.float64), (f * f).sum(dtype=torch.float64),
                        torch.tensor(float(x.numel()), dtype=torch.float64, device=x.device),
                        f.abs().max().to(torch.float64) if x.numel() else torch.zeros((), dtype=torch.float64,
                                                                                          device=x.device)])


class Collector:
    """One metric step: forward / tensor hooks fill rows by site name, finish() reduces and writes."""

    def __init__(self, model, step: int):
        self.step = step
        self.rows = {}
        self.handles = []
        self.attn_i = {}
        self.dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else \
            torch.device("cpu")
        from primus.backends.diffusion.models.flux.layers import DoubleStreamBlock, SingleStreamBlock
        from primus.backends.diffusion.numbug_flux import clean

        for name, m in model.named_modules():
            n = clean(name)
            cls = type(m).__name__
            if isinstance(m, torch.nn.Linear) or (cls.endswith("Linear") and getattr(m, "weight", None) is not None
                                                  and m.weight.dim() == 2):
                self.handles.append(m.register_forward_hook(self._lin_hook(n)))
            elif isinstance(m, (torch.nn.LayerNorm, torch.nn.RMSNorm)):
                self.handles.append(m.register_forward_pre_hook(self._norm_hook(n)))
            elif isinstance(m, (DoubleStreamBlock, SingleStreamBlock)):  # FSDP2 subclasses them (FSDPDoubleStreamBlock)
                cls = "DoubleStreamBlock" if isinstance(m, DoubleStreamBlock) else "SingleStreamBlock"
                self.handles.append(m.register_forward_hook(self._block_hook(n, cls)))
                self.handles.append(m.register_forward_pre_hook(self._block_pre(n)))

    # ---- accumulation (rows stay on the device; one reduction in finish)
    def add(self, key: str, x) -> None:
        r = _row(x)
        o = self.rows.get(key)
        if o is None:
            self.rows[key] = r
        else:
            o[:3] += r[:3]
            o[3] = torch.maximum(o[3], r[3])

    def add_row(self, key: str, r: torch.Tensor) -> None:
        o = self.rows.get(key)
        if o is None:
            self.rows[key] = r.to(torch.float64)
        else:
            o[:3] += r[:3]
            o[3] = torch.maximum(o[3], r[3])

    def _lin_hook(self, n):
        def hook(mod, args, out):
            if isinstance(out, torch.Tensor):
                self.add(f"lin_out.{n}", out)
            x = args[0] if args else None
            if isinstance(x, torch.Tensor) and x.requires_grad and torch.is_grad_enabled():
                x.register_hook(lambda g: self.add(f"lin_dgrad.{n}", g))
        return hook

    def _norm_hook(self, n):
        def hook(mod, args):
            if args and isinstance(args[0], torch.Tensor):
                self.add(f"norm_in.{n}", args[0])
        return hook

    def _block_pre(self, n):
        def hook(mod, args):
            self.attn_i[0] = n  # attention calls inside this block are labelled with it
        return hook

    def _block_hook(self, n, cls):
        def hook(mod, args, out):
            if cls == "DoubleStreamBlock" and isinstance(out, (tuple, list)):
                self.add(f"resid.{n}.img", out[0])
                self.add(f"resid.{n}.txt", out[1])
            elif isinstance(out, torch.Tensor):
                self.add(f"resid.{n}.x", out)
        return hook

    @torch.no_grad()
    def attention(self, q, k, out) -> None:
        """q, k [B, L, H, D] after QK-norm and RoPE (as passed to the attention backend), out its output."""
        n = self.attn_i.get(0, "?")
        L = q.shape[1]
        rows = torch.linspace(0, L - 1, min(ATTN_ROWS, L), device=q.device).round().long().unique()
        qs = q[0, rows].float().transpose(0, 1)  # [H, R, D]
        ks = k[0].float().transpose(0, 1)  # [H, L, D]
        lg = torch.matmul(qs, ks.transpose(1, 2)) * (q.shape[-1] ** -0.5)  # [H, R, L]
        self.add(f"attn_logit.{n}", lg)
        mx = lg.amax(-1)
        self.add_row(f"attn_maxlogit.{n}", torch.stack([mx.sum(dtype=torch.float64),
                                                        (mx.double() ** 2).sum(),
                                                        torch.tensor(float(mx.numel()), dtype=torch.float64,
                                                                     device=mx.device),
                                                        mx.max().double()]))
        lp = torch.log_softmax(lg, -1)
        ent = -(lp.exp() * lp).sum(-1)  # [H, R] nats
        self.add_row(f"attn_entropy.{n}", torch.stack([ent.sum(dtype=torch.float64), (ent.double() ** 2).sum(),
                                                       torch.tensor(float(ent.numel()), dtype=torch.float64,
                                                                    device=ent.device), ent.max().double()]))
        self.add(f"attn_out.{n}", out)

    @torch.no_grad()
    def loss(self, pred, target, timesteps) -> None:
        self.add("pred", pred)
        self.add("target", target)
        p, t = pred.detach().float(), target.detach().float()
        mse = (p - t).pow(2).reshape(p.shape[0], -1).mean(1).double()  # per sample
        ts = timesteps.detach().float().reshape(-1)
        if ts.numel() != mse.numel():
            return
        b = (ts * 4).floor().clamp(0, 3).long()
        for i in range(4):
            s = b == i
            self.add_row(f"loss_t{i}", torch.stack([mse[s].sum(), (mse[s] ** 2).sum(), s.sum().double(),
                                                    mse[s].max() if bool(s.any()) else mse.new_zeros(())]))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    @torch.no_grad()
    def finish(self, opt_rows) -> tuple[dict, dict]:
        """Reduce over ranks (every rank has the same sites in the same order) and return (act, opt) records."""
        keys = sorted(self.rows)
        names = [k for k, _ in opt_rows]
        ws = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        if ws > 1:  # the site lists must agree across ranks (they do: same model, same code path)
            allk = [None] * ws
            torch.distributed.all_gather_object(allk, keys)
            if any(k != keys for k in allk):
                raise RuntimeError("numbug metrics: activation sites differ across ranks")
        act = torch.stack([self.rows[k] for k in keys]) if keys else torch.zeros(0, 4, dtype=torch.float64,
                                                                                  device=self.dev)
        opt = torch.stack([r for _, r in opt_rows]) if opt_rows else torch.zeros(0, 12, dtype=torch.float64,
                                                                                    device=self.dev)
        if ws > 1:
            s = torch.cat([act[:, :3].reshape(-1), opt.reshape(-1)])
            torch.distributed.all_reduce(s)
            mx = act[:, 3].contiguous()
            torch.distributed.all_reduce(mx, op=torch.distributed.ReduceOp.MAX)
            na = act.shape[0] * 3
            act = torch.cat([s[:na].view(-1, 3), mx.view(-1, 1)], 1)
            opt = s[na:].view(opt.shape)
        act_rec = {"step": self.step, "rows": {k: v for k, v in zip(keys, act.cpu().tolist())}}
        opt_rec = {"step": self.step,
                   "rows": {n: dict(zip(("w_sum", "w_sumsq", "count", "m_sum", "m_sumsq", "v_sum", "v_sumsq",
                                         "u_sum", "u_sumsq", "nonfinite", "lr", "wd"), v))
                            for n, v in zip(names, opt.cpu().tolist())}}
        return act_rec, opt_rec


@torch.no_grad()
def opt_rows(model, optimizer, lr: float):
    """Per parameter [w_sum, w_sumsq, count, m_sum, m_sumsq, v_sum, v_sumsq, u_sum, u_sumsq, nonfinite, lr, wd] of the
    rank's shard (lr / wd: this rank's value; finish() sums over ranks, so divide by the world size offline)."""
    from primus.backends.diffusion.numbug_flux import clean

    group_of = {}
    for g in optimizer.param_groups:
        for p in g["params"]:
            group_of[id(p)] = g
    rows = []
    for name, p in model.named_parameters():
        g = group_of.get(id(p))
        st = optimizer.state.get(p, {}) if g is not None else {}
        if g is None or "exp_avg" not in st:
            continue
        w = _local(p.detach()).float()
        m = _local(st["exp_avg"]).float()
        v = _local(st["exp_avg_sq"]).float()
        b1, b2 = g["betas"]
        eps, wd = float(g["eps"]), float(g["weight_decay"])
        stp = float(st["step"]) if not isinstance(st["step"], torch.Tensor) else float(st["step"].item())
        bc1, bc2 = 1.0 - b1 ** stp, 1.0 - b2 ** stp
        u = -lr * ((m / bc1) / ((v / bc2).sqrt() + eps) + wd * w)
        nf = (~torch.isfinite(u)).sum().double()
        rows.append((clean(name), torch.stack([
            w.sum(dtype=torch.float64), (w.double() ** 2).sum(), torch.tensor(float(w.numel()), dtype=torch.float64,
                                                                               device=w.device),
            m.sum(dtype=torch.float64), (m.double() ** 2).sum(), v.sum(dtype=torch.float64), (v.double() ** 2).sum(),
            u.sum(dtype=torch.float64), (u.double() ** 2).sum(), nf,
            torch.tensor(lr, dtype=torch.float64, device=w.device),
            torch.tensor(wd, dtype=torch.float64, device=w.device)])))
    return rows


class Metrics:
    """Driven by numbug_flux.FluxNumbug: begin (step_begin), after_backward, end (step_end)."""

    def __init__(self, trainer, out_dir: str):
        self.t = trainer
        self.out = out_dir
        self.c = None

    @staticmethod
    def is_step(step: int) -> bool:
        return on() and (step == 1 or step % EVERY == 0) and step not in CENSUS_STEPS

    def begin(self, step: int) -> None:
        if self.is_step(step):
            self.c = Collector(self.t.model, step)
            ACTIVE[0] = self.c

    def after_backward(self, step: int) -> None:
        if self.c is not None:
            ACTIVE[0] = None
            self.c.remove()

    def end(self, step: int, lr: float) -> None:
        if self.c is None:
            return
        c, self.c = self.c, None
        ACTIVE[0] = None
        c.remove()
        act, opt = c.finish(opt_rows(self.t.model, self.t.optimizer, lr))
        if _rank() == 0:
            for fn, rec in (("act.jsonl", act), ("opt.jsonl", opt)):
                with open(os.path.join(self.out, fn), "a") as f:
                    f.write(json.dumps(rec) + "\n")
        bad = [k for k, v in act["rows"].items() if not all(math.isfinite(x) for x in v)]
        if bad:
            raise RuntimeError(f"numbug metrics: non-finite statistics at step {step}: {bad[:5]}")
