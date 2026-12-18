###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Numerics-validation instrumentation for the FLUX diffusion trainer (enabled by NUMBUG_OUT=<dir>).

FLUX counterpart of primus/backends/megatron/patches/numbug_patches.py (GPT-OSS); same file formats, so the same
offline analysis reads them with a FLUX group map only:
  * sets the sign-scheme iteration (primus_turbo.pytorch.ops.scheme2.set_iteration) before every train step and every
    eval batch (eval keys live in a disjoint range), and the DP rank once (fused Scheme 3 activation keys);
  * losslog.jsonl  every step: step, loss, grad_norm, lr, samples;
  * wstats.jsonl   step 0 and every NUMBUG_EVERY steps (and the last): FP64 sum / sumsq / count per parameter, as
                   {"step", "groups": {full name: {sum, sumsq, count}}, "e5": {"<group>.L<i>": [sum, sumsq, count]}};
  * grads.jsonl    step 1 and every E5_GRAD_EVERY steps: the same statistics (+ nonfinite) of the reduced, pre-clip
                   gradient (FSDP2 shards, summed over ranks in rank order);
  * val.jsonl      every evaluation: step, val loss, samples;
  * trainids.jsonl step 1..NUMBUG_HASH_STEPS: md5 of the rank's batch tensors (cross-arm data identity gate);
  * calls_it<N>.json on NUMBUG_LOG_ITERS steps: the per-GEMM call log of scheme2, checked by ``check_flux_step``:
    exactly n_mx x {fwd, dgrad, wgrad} dense calls per micro-batch, all on dsv4up, all with the arm's scheme, sign
    vectors fresh and ~half negative. Any failure raises (the run stops).
All of it is read-only on the training math: no torch RNG use, no change to tensors the step uses.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import torch

OUT = os.environ.get("NUMBUG_OUT", "")
EVERY = int(os.environ.get("NUMBUG_EVERY", "256"))
GRAD_EVERY = int(os.environ.get("E5_GRAD_EVERY", "64"))
LOG_ITERS = {int(x) for x in os.environ.get("NUMBUG_LOG_ITERS", "1").split(",") if x}
HASH_STEPS = int(os.environ.get("NUMBUG_HASH_STEPS", "4"))
# NUMBUG_HASH_EXTRA: further steps to hash (trainids / noiseids), e.g. the first steps of later epochs "470,939"
HASH_EXTRA = {int(x) for x in os.environ.get("NUMBUG_HASH_EXTRA", "").split(",") if x.strip()}
EVAL_KEY_BASE = 1 << 40  # scheme2 iteration keys of eval batches: base + step * 2^20 + batch index
LAYERCHECK = os.environ.get("NUMBUG_LAYERCHECK", "0") == "1"  # per-kind MXFP8 vs BF16 vs FP64 check
# Step of the layer check. Not step 1: FLUX is adaLN-Zero initialised (modulation Linears zero), so at step 1 every block
# gate is 0, the block Linears' output gradients are exactly 0 and dgrad / wgrad would compare zeros.
LAYERCHECK_STEP = int(os.environ.get("NUMBUG_LAYERCHECK_STEP", "20").split(",")[0])
# NUMBUG_LAYERCHECK_STEP may list several steps ("512,1024,2048"): the layer check runs at each of them
LAYERCHECK_STEPS = {int(x) for x in os.environ.get("NUMBUG_LAYERCHECK_STEP", "20").split(",") if x.strip()}
LAYERCHECK_KEY = (1 << 41) + 1  # scheme2 iteration key of the layer-check re-runs (disjoint from train / eval)

_GROUPS = [  # (regex on the parameter name without wrapper prefixes, group label, layered)
    (r"^double_blocks\.(\d+)\.(img|txt)_attn\.qkv\.weight$", r"\2_qkv"),
    (r"^double_blocks\.(\d+)\.(img|txt)_attn\.qkv\.bias$", r"\2_qkv_bias"),
    (r"^double_blocks\.(\d+)\.(img|txt)_attn\.proj\.weight$", r"\2_proj"),
    (r"^double_blocks\.(\d+)\.(img|txt)_attn\.proj\.bias$", r"\2_proj_bias"),
    (r"^double_blocks\.(\d+)\.(img|txt)_mlp\.0\.weight$", r"\2_fc1"),
    (r"^double_blocks\.(\d+)\.(img|txt)_mlp\.0\.bias$", r"\2_fc1_bias"),
    (r"^double_blocks\.(\d+)\.(img|txt)_mlp\.2\.weight$", r"\2_fc2"),
    (r"^double_blocks\.(\d+)\.(img|txt)_mlp\.2\.bias$", r"\2_fc2_bias"),
    (r"^double_blocks\.(\d+)\.(img|txt)_mod\.lin\.weight$", r"\2_mod"),
    (r"^double_blocks\.(\d+)\.(img|txt)_mod\.lin\.bias$", r"\2_mod_bias"),
    (r"^double_blocks\.(\d+)\.(img|txt)_attn\.norm\.\w+\.\w+$", r"\2_qknorm"),
    (r"^single_blocks\.(\d+)\.linear1\.weight$", "sgl_lin1"),
    (r"^single_blocks\.(\d+)\.linear1\.bias$", "sgl_lin1_bias"),
    (r"^single_blocks\.(\d+)\.linear2\.weight$", "sgl_lin2"),
    (r"^single_blocks\.(\d+)\.linear2\.bias$", "sgl_lin2_bias"),
    (r"^single_blocks\.(\d+)\.modulation\.lin\.weight$", "sgl_mod"),
    (r"^single_blocks\.(\d+)\.modulation\.lin\.bias$", "sgl_mod_bias"),
    (r"^single_blocks\.(\d+)\.norm\.\w+\.\w+$", "sgl_qknorm"),
]
_TOP = [  # top-level modules: written as "<label>.L0" so the analysis' "(\w+)\.L(\d+)" parser takes them unchanged
    (r"^img_in\.", "img_in"), (r"^txt_in\.", "txt_in"), (r"^time_in\.", "time_in"), (r"^vector_in\.", "vector_in"),
    (r"^guidance_in\.", "guidance_in"), (r"^final_layer\.linear\.", "final_lin"),
    (r"^final_layer\.adaLN_modulation\.", "final_mod"),
]
_PREFIX = re.compile(r"(^|\.)(module|_orig_mod|_checkpoint_wrapped_module|_fsdp_wrapped_module|dit)\.")


def on() -> bool:
    return bool(OUT)


def clean(name: str) -> str:
    prev = None
    while prev != name:
        prev, name = name, _PREFIX.sub(r"\1", name)
    return name


def group_of(name: str) -> str:
    n = clean(name)
    for rx, lab in _GROUPS:
        m = re.match(rx, n)
        if m:
            return f"{m.expand(lab)}.L{int(m.group(1))}"
    for rx, lab in _TOP:
        if re.match(rx, n):
            return f"{lab}.L0"
    return f"other_{re.sub(r'[^0-9A-Za-z_]', '_', n)}.L0"


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _write(fname: str, rec: dict) -> None:
    if _rank() == 0:
        with open(os.path.join(OUT, fname), "a") as f:
            f.write(json.dumps(rec) + "\n")


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


@torch.no_grad()
def _stats(named, use_grad: bool):
    """[(name, [sum, sumsq, count, nonfinite])] over all ranks' shards (FP64; ranks summed in rank order)."""
    names, rows = [], []
    for n, p in named:
        if not p.requires_grad:
            continue
        t = p.grad if use_grad else p
        if t is None:
            continue
        x = _local(t.detach())
        r = torch.zeros(4, dtype=torch.float64, device=x.device)
        for c in x.reshape(-1).split(1 << 24):
            c = c.double()
            r[0] += c.sum()
            r[1] += (c * c).sum()
            r[3] += (~torch.isfinite(c)).sum()
        r[2] = x.numel()
        names.append(clean(n))
        rows.append(r)
    if not rows:
        return []
    mat = torch.stack(rows)
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        ws = torch.distributed.get_world_size()
        allm = [torch.empty_like(mat) for _ in range(ws)]
        torch.distributed.all_gather(allm, mat)
        tot = allm[0].clone()
        for m in allm[1:]:
            tot += m
        mat = tot
    mat = mat.cpu().tolist()
    return list(zip(names, mat))


def _record(step, stats, with_nf=False):
    groups, e5 = {}, {}
    for n, (s, q, c, nf) in stats:
        groups[n] = dict(sum=s, sumsq=q, count=int(c), **({"nonfinite": int(nf)} if with_nf else {}))
        a = e5.setdefault(group_of(n), [0.0, 0.0, 0] + ([0] if with_nf else []))
        a[0] += s
        a[1] += q
        a[2] += int(c)
        if with_nf:
            a[3] += int(nf)
    return {"step": int(step), "groups": groups, "e5": e5}


def _exp_spread(t) -> float:
    """Median over rows of (max - min) E8M0 block exponent along the last dim (blocks of 32, nonzero blocks only)."""
    amax = t.float().reshape(*t.shape[:-1], -1, 32).abs().amax(-1)
    ex = torch.ceil(torch.log2(amax.clamp_min(2.0 ** -126) / 448.0))
    nz = amax > 0
    hi = torch.where(nz, ex, torch.full_like(ex, -1e9)).amax(-1)
    lo = torch.where(nz, ex, torch.full_like(ex, 1e9)).amin(-1)
    ok = nz.any(-1)
    return (hi - lo)[ok].median().item() if ok.any() else float("nan")


def _mx_deq(t):
    """FP64 dequantized MXFP8 copy of t (blocks of 32 along the last dim): E4M3 RNE saturating elements, E8M0 scale
    2^ceil(log2(amax / 448)). Bit-identical to primus_turbo mx_quant_dual (checked on FLUX shapes, both copies)."""
    tb = t.float().reshape(*t.shape[:-1], -1, 32)
    amax = tb.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -126)
    sc = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (tb / sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.double() * sc.double()).reshape(t.shape)


class FluxNumbug:
    """Hooks called by the diffusion trainer (trainers/base.py) when NUMBUG_OUT is set."""

    def __init__(self, trainer):
        self.t = trainer
        os.makedirs(OUT, exist_ok=True)
        self.s2 = None
        if os.environ.get("FLUX_MXFP8", "0") == "1":
            from primus_turbo.pytorch.ops import scheme2 as s2

            self.s2 = s2
            if hasattr(s2, "set_dp_rank"):
                s2.set_dp_rank(_rank())
        from primus.backends.diffusion.models.quantization.mxfp8_turbo_linear import TurboMXFP8Linear

        # FLUX_TE_MXFP8=1 (CUDA / GB300): TE MXFP8 GEMMs, census by mxfp8_te_linear.LOG (check_te_step)
        self.te = None
        mx_types = (TurboMXFP8Linear,)
        if os.environ.get("FLUX_TE_MXFP8", "0") == "1":
            from primus.backends.diffusion.models.quantization import mxfp8_te_linear as te8

            self.te = te8
            mx_types = (TurboMXFP8Linear, te8.TEMXFP8Linear)
        self.n_mx = sum(1 for m in trainer.model.modules() if isinstance(m, mx_types))
        self.ga = max(1, int(getattr(trainer, "grad_accum_steps", 1)))
        if self.s2 is not None and self.ga > 1 and getattr(self.s2, "FUSED", False):
            # fused Scheme 3 weight stash is keyed by storage pointer; FSDP2 re-gathers into reused buffers between
            # micro-batches, so the stash must be off (or GA = 1)
            assert os.environ.get("NUMBUG_S3_WSTASH", "1") == "0", "GA > 1 with NUMBUG_S3_FUSED=1 needs NUMBUG_S3_WSTASH=0"
        self.log_on = False
        self.eval_i = 0
        # NUMBUG_CENSUS_STEP=<step>: per-kernel FP64 census of that whole step on rank 0 (numbug_census.py)
        from primus.backends.diffusion import numbug_census as _nc

        self.census = _nc.Census(trainer.model, OUT) if _nc.on() else None
        # NUMBUG_METRICS=1: read-only activation / attention / output / optimizer statistics (numbug_metrics.py)
        from primus.backends.diffusion import numbug_metrics as _nm

        self.metrics = _nm.Metrics(trainer, OUT) if _nm.on() else None
        _write("manifest.jsonl", dict(
            n_mx=self.n_mx, ga=self.ga,
            scheme=(getattr(self.s2, "SCHEME", "") or "plain") if self.s2 else ("te_mxfp8" if self.te else "bf16"),
            torch=torch.__version__, hip=getattr(torch.version, "hip", None), cuda=torch.version.cuda,
            fused=os.environ.get("NUMBUG_S3_FUSED", "0"),
            env={k: v for k, v in sorted(os.environ.items())
                 if k.startswith(("NUMBUG_", "FLUX_", "PRIMUS_TURBO_", "TRITON_", "HIP_", "E5_", "FSDP", "MLPERF_"))}))

    # ---- train step
    def step_begin(self, step: int, batch) -> None:
        """Before the first micro-batch of optimizer step ``step`` (1-based)."""
        if self.s2 is not None:
            self.s2.set_iteration(step)
            self.log_on = step in LOG_ITERS
            self.s2.LOG["on"] = self.log_on
        if self.te is not None:
            self.log_on = step in LOG_ITERS
            self.te.LOG["calls"].clear()
            self.te.LOG["on"] = self.log_on
        if LAYERCHECK and (self.s2 is not None or self.te is not None) and step in LAYERCHECK_STEPS:
            from primus.backends.diffusion.models.quantization import mxfp8_turbo_linear as M

            M.CAPTURE.clear()
            M.CAPTURE_ON[0] = True
        if step <= HASH_STEPS or step in HASH_EXTRA:
            h = hashlib.md5()
            for k in sorted(batch):
                v = batch[k]
                if isinstance(v, torch.Tensor):
                    h.update(k.encode())
                    h.update(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            rec = dict(step=step, rank=_rank(), md5=h.hexdigest())
            if torch.distributed.is_initialized():
                allr = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(allr, rec)
                for r in allr:
                    _write("trainids.jsonl", r)
            else:
                _write("trainids.jsonl", rec)
        if self.census is not None:
            self.census.begin(step)  # last: the census covers the step's forward / backward / clip / optimizer
        if self.metrics is not None:
            self.metrics.begin(step)

    def micro_batch_begin(self, step: int, mb: int) -> None:
        pass

    def after_backward(self, step: int) -> None:
        """After the last micro-batch backward of step ``step``, before clipping."""
        if self.metrics is not None:
            self.metrics.after_backward(step)
        if GRAD_EVERY > 0 and (step == 1 or step % GRAD_EVERY == 0):
            if self.census is not None:
                self.census.pause()  # the instrumentation's own FP64 sums are not part of the census
            try:
                st = _stats(self.t.model.named_parameters(), use_grad=True)
            finally:
                if self.census is not None:
                    self.census.resume()
            rec = _record(step, st, with_nf=True)
            _write("grads.jsonl", rec)
            bad = sum(v[3] for v in rec["e5"].values())
            if bad:
                raise RuntimeError(f"numbug: {bad} non-finite gradient values at step {step}")

    def step_end(self, step: int, loss, grad_norm, lr: float, last: bool) -> None:
        if self.census is not None:
            self.census.end(step)  # first: the census step ends after the optimizer step
        if self.metrics is not None:
            self.metrics.end(step, lr)
        local = float(loss.item() if isinstance(loss, torch.Tensor) else loss)
        loss = local
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            t = torch.tensor([local], dtype=torch.float64, device=torch.device("cuda", torch.cuda.current_device()))
            torch.distributed.all_reduce(t)
            loss = float(t.item()) / torch.distributed.get_world_size()
        gn = float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
        _write("losslog.jsonl", dict(step=step, loss=loss, loss_rank0=local, grad_norm=gn, lr=lr))
        if not (loss == loss and abs(loss) != float("inf")) or not (gn == gn and abs(gn) != float("inf")):
            raise RuntimeError(f"numbug: non-finite loss {loss} / grad norm {gn} at step {step}")
        if self.s2 is not None and self.log_on:
            calls = list(self.s2.LOG["calls"])
            self.s2.LOG["on"] = False
            errs, summ = check_flux_step(self.s2, calls, self.n_mx, self.ga)
            _write(f"calls_it{step}.json", dict(step=step, summary=summ, errors=errs, calls=calls))
            if errs:
                raise RuntimeError(f"numbug FLUX call check failed at step {step}: {errs[:5]}")
        if self.te is not None and self.log_on:
            calls = list(self.te.LOG["calls"])
            self.te.LOG["on"] = False
            self.te.LOG["calls"].clear()
            errs, summ = check_te_step(calls, self.n_mx, self.ga)
            _write(f"calls_it{step}.json", dict(step=step, summary=summ, errors=errs, calls=calls))
            if errs:
                raise RuntimeError(f"numbug FLUX TE call check failed at step {step}: {errs[:5]}")
        if step <= HASH_STEPS or step in HASH_EXTRA:
            self.noise_ids(f"train{step}")
        if LAYERCHECK and (self.s2 is not None or self.te is not None) and step in LAYERCHECK_STEPS:
            self.layercheck(step)
        if step % EVERY == 0 or last:
            self.wstats(step)

    # ---- FLUX_PERF_ASYNC_LOG: deferred step_end (same records, written one step later)
    def can_defer(self, step: int, last: bool) -> bool:
        return not (last or self.log_on or step <= HASH_STEPS or step in HASH_EXTRA or self.census is not None
                    or (self.metrics is not None and self.metrics.is_step(step))
                    or (LAYERCHECK and step in LAYERCHECK_STEPS) or step % EVERY == 0)

    def step_end_begin(self, step: int, loss, grad_norm, lr: float):
        """step_end's losslog record without a host sync: device-side copies, finished by step_end_finish."""
        dev = torch.device("cuda", torch.cuda.current_device())

        def d(x):
            return x.detach().reshape(1).to(torch.float64) if isinstance(x, torch.Tensor) else \
                torch.tensor([float(x)], dtype=torch.float64, device=dev)

        lt = d(loss)
        tot = lt.clone()
        ws = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        if ws > 1:
            torch.distributed.all_reduce(tot)
        buf = torch.cat([lt, tot, d(grad_norm)])
        host = torch.empty(3, dtype=torch.float64, pin_memory=True)
        host.copy_(buf, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return (step, lr, host, ev, ws)

    def step_end_finish(self, pend) -> None:
        step, lr, host, ev, ws = pend
        ev.synchronize()
        local, tot, gn = host.tolist()
        loss = tot / ws if ws > 1 else local
        _write("losslog.jsonl", dict(step=step, loss=loss, loss_rank0=local, grad_norm=gn, lr=lr))
        if not (loss == loss and abs(loss) != float("inf")) or not (gn == gn and abs(gn) != float("inf")):
            raise RuntimeError(f"numbug: non-finite loss {loss} / grad norm {gn} at step {step}")

    def layercheck(self, step: int) -> None:  # noqa: C901
        """Layer check: for the captured block-0 call of each of the 10 Linear kinds, the three passes as MXFP8 (the
        training op, re-run on the captured X, W, dY with a separate sign key) vs BF16 (torch.matmul) vs the FP64 product
        of the same BF16 operands. Rank 0 only; writes layercheck.jsonl with per-pass error statistics: relative RMS
        error, signed mean error / rms(exact), and its z statistic over 64 row blocks of the output (block means as
        samples)."""
        from primus.backends.diffusion.models.quantization import mxfp8_turbo_linear as M

        if self.te is not None:
            mm = self.te.te_mxfp8_matmul
        else:
            from primus_turbo.pytorch.ops.gemm_fp8 import gemm_fp8

            def mm(a, b):
                return gemm_fp8(a, b, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=M._config())

        M.CAPTURE_ON[0] = False
        if _rank() != 0:
            M.CAPTURE.clear()
            return

        def st(out, exact, ref_bf16):
            out, exact = out.double(), exact.double()
            r = exact.pow(2).mean().sqrt()
            d = out - exact
            blocks = d.reshape(64, -1).mean(1) / r
            z = blocks.mean() / (blocks.std() / 8.0)
            return dict(rel_rms_vs_exact=(d.pow(2).mean().sqrt() / r).item(),
                        rel_rms_vs_bf16=((out - ref_bf16.double()).pow(2).mean().sqrt() / r).item(),
                        bias=(d.mean() / r).item(), z=z.item(),
                        bf16_bias=((ref_bf16.double() - exact).mean() / r).item())

        dump = os.environ.get("NUMBUG_LAYERCHECK_DUMP", "").strip()
        if dump:  # captured X / W / dY (BF16) of the listed kinds ("all" = every kind) for offline kernel checks
            sel = {k: {t: v.cpu() for t, v in rec.items()} for k, rec in M.CAPTURE.items()
                   if "gy" in rec and (dump == "all" or k in dump.split(","))}
            torch.save(sel, os.path.join(OUT, f"layercheck_tensors_step{step}.pt"))
        for kind, rec in sorted(M.CAPTURE.items()):
            if "gy" not in rec:
                continue
            x, w, gy = rec["x"], rec["w"], rec["gy"]
            if self.s2 is not None:
                self.s2.set_iteration(LAYERCHECK_KEY)
                self.s2.LOG["on"] = False
            xx = x.clone().requires_grad_(True)
            ww = torch.nn.Parameter(w.clone())
            y = mm(xx, ww)
            y.backward(gy)
            xd, wd, gd = x.double(), w.double(), gy.double()
            res = {"fwd": st(y.detach(), xd @ wd.T, x @ w.T), "dgrad": st(xx.grad, gd @ wd, gy @ w),
                   "wgrad": st(ww.grad, gd.T @ xd, gy.T @ x)}
            # Kernel-only error: vs the FP64 product of the dequantized MXFP8 operands exactly as the op quantizes
            # them (each operand blocked along that pass's K). Isolates the GEMM accumulation from the
            # deterministic quantization error of these particular X / W / dY.
            # Diagnostics: cancel = sum|terms| / |sum| (global: sum over outputs of |A||B|^T over sum of |AB^T|);
            # err_per_mag = rms(kernel error) / rms(|A||B|^T): the kernel error per unit of term magnitude (a kernel
            # with uniform relative accumulation precision gives the same value in every pass, whatever the
            # cancellation); spread = median over operand rows of the E8M0 exponent range along K (max - min, nonzero
            # blocks), for A and B.
            ops = {"fwd": (y.detach(), x, w), "dgrad": (xx.grad, gy, w.t().contiguous()),
                   "wgrad": (ww.grad, gy.t().contiguous(), x.t().contiguous())}
            for p_, (o, a_, b_) in ops.items():
                qa, qb = _mx_deq(a_), _mx_deq(b_)
                e = qa @ qb.T
                mag = qa.abs() @ qb.abs().T
                k = st(o, e, e)
                d = o.double() - e
                res[p_]["kernel"] = {"rel_rms": k["rel_rms_vs_exact"], "bias": k["bias"], "z": k["z"],
                                     "cancel": (mag.sum() / e.abs().sum().clamp_min(1e-300)).item(),
                                     "err_per_mag": (d.pow(2).mean().sqrt() / mag.pow(2).mean().sqrt()).item(),
                                     "spread_a": _exp_spread(a_), "spread_b": _exp_spread(b_)}
                del qa, qb, e, mag, d
            _write("layercheck.jsonl", dict(step=step, kind=kind, M=x.shape[0], N=w.shape[0], K=w.shape[1],
                                            scheme=(getattr(self.s2, "SCHEME", "") or "plain") if self.s2 else "te_mxfp8",
                                            **res))
            del xx, ww, y, xd, wd, gd
        n = len(M.CAPTURE)
        M.CAPTURE.clear()
        torch.cuda.empty_cache()
        if n != 10:
            raise RuntimeError(f"numbug layercheck captured {n} Linear kinds, expected 10")

    def wstats(self, step: int) -> None:
        _write("wstats.jsonl", _record(step, _stats(self.t.model.named_parameters(), use_grad=False)))

    # ---- eval
    def eval_batch(self, step: int, idx: int) -> None:
        if self.s2 is not None:
            self.s2.set_iteration(EVAL_KEY_BASE + step * (1 << 20) + idx)
            self.s2.LOG["on"] = False

    def eval_end(self, step: int, loss: float, samples: int) -> None:
        _write("val.jsonl", dict(step=step, val_loss=float(loss), samples=int(samples)))
        self.noise_ids(f"eval@{step}")

    def noise_ids(self, where: str) -> None:
        """FLUX_PORTABLE_NOISE: md5 of the last portable draws (lat / noise / t) per rank -> noiseids.jsonl
        (cross-platform gate: identical on MI455X and GB300)."""
        from primus.backends.diffusion import portable_rng as _prng

        if not _prng.noise_on():
            return
        rec = dict(where=where, rank=_rank(), **{k: _prng.LAST.get(k) for k in ("lat", "noise", "t")})
        if torch.distributed.is_initialized():
            allr = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(allr, rec)
            for r in allr:
                _write("noiseids.jsonl", r)
        else:
            _write("noiseids.jsonl", rec)


def check_flux_step(s2, calls, n_mx: int, ga: int):
    """FLUX analogue of scheme2.check_step: only dense GEMMs; n_mx x ga calls of each pass type."""
    errs = []
    cnt = {}
    for c in calls:
        cnt[(c["kind"], c["type"])] = cnt.get((c["kind"], c["type"]), 0) + 1
    for t in ("fwd", "dgrad", "wgrad"):
        if cnt.get(("dense", t), 0) != n_mx * ga:
            errs.append(f"dense/{t}: {cnt.get(('dense', t), 0)} calls, expected {n_mx * ga}")
    other = {k: v for k, v in cnt.items() if k[0] != "dense"}
    if other:
        errs.append(f"unexpected GEMM kinds {other}")
    bk = sorted({c["backend"] for c in calls})
    if any("dsv4up" not in b for b in bk):
        errs.append(f"backends {bk}: every FP8 GEMM must run on dsv4up")
    lab = {(False, False): "plain", (True, False): "s2", (False, True): "s1", (True, True): "s3"}
    sch = {}
    for c in calls:
        k = lab[(bool(c["rows"]), bool(c["alt"]))]
        if c.get("tile"):  # Scheme 4 (scheme2 TILE): Scheme 1 + tile sign in the GEMM main loop
            k = "s4"
        sch[k] = sch.get(k, 0) + 1
    want = getattr(s2, "SCHEME", "") or "plain"
    if calls and set(sch) != {want}:
        errs.append(f"per-call schemes {sch}, expected all {want}")
    hs, fr = [], []
    for c in calls:
        if not c.get("rows"):
            continue
        hs.append(c["A"]["hash"])
        if c["type"] == "wgrad":
            hs.append(c["B"]["hash"])
        fr += [c["A"]["frac_plus"], c["B"]["frac_plus"]]
    wb = {c["B"]["hash"] for c in calls if c.get("rows") and c["type"] != "wgrad"}
    hs += sorted(wb)
    dup = len(hs) - len(set(hs))
    if dup:
        errs.append(f"{dup} repeated sign vectors")
    if fr and not (0.45 <= min(fr) <= max(fr) <= 0.55):
        errs.append(f"sign vectors positive fraction {min(fr):.3f}..{max(fr):.3f}")
    return errs, dict(counts={f"{k[0]}/{k[1]}": v for k, v in sorted(cnt.items())}, total=len(calls),
                      per_call_scheme=sch, backends=bk, sign_vectors=len(hs), duplicate_hashes=dup,
                      frac_plus_min=min(fr) if fr else None, frac_plus_max=max(fr) if fr else None)


def check_te_step(calls, n_mx: int, ga: int):
    """GEMM census of the TE MXFP8 path (FLUX_TE_MXFP8=1): exactly n_mx x ga MXFP8 calls of each pass per optimizer step
    (228 x 3 = 684 at GA 1), all on TE, all operands MXFP8 E4M3, block-Linear shapes only."""
    errs = []
    cnt = {}
    for c in calls:
        cnt[c["type"]] = cnt.get(c["type"], 0) + 1
    for t in ("fwd", "dgrad", "wgrad"):
        if cnt.get(t, 0) != n_mx * ga:
            errs.append(f"te/{t}: {cnt.get(t, 0)} calls, expected {n_mx * ga}")
    if set(cnt) - {"fwd", "dgrad", "wgrad"}:
        errs.append(f"unexpected pass types {sorted(set(cnt))}")
    bk = sorted({c["backend"] for c in calls})
    if bk and bk != ["te_mxfp8"]:
        errs.append(f"backends {bk}")
    fmts = sorted({c["A"] for c in calls} | {c["B"] for c in calls})
    bad = [f for f in fmts if not f.startswith("MXFP8") or "E4M3" not in f]
    if bad:
        errs.append(f"operand formats {bad}: every operand must be MXFP8 E4M3")
    shapes = {}
    for c in calls:
        k = f"{c['type']}:{c['M']}x{c['N']}x{c['K']}"
        shapes[k] = shapes.get(k, 0) + 1
    return errs, dict(counts=cnt, total=len(calls), backends=bk, formats=fmts, shapes=shapes)
