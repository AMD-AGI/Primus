###############################################################################
# Bias-metrics study hooks (BM_METRICS=1, needs NUMBUG_OUT): read-only statistics for the GPT-OSS BF16 / Scheme 4 /
# plain-MXFP8 comparison. Everything here only reads tensors: no RNG, no in-place op on a tensor the step uses, no
# value handed back to autograd or to the optimizer (forward hooks and tensor grad hooks return None).
#
# Probe steps (iteration % BM_EVERY == 0 or the last; BM_EVERY defaults to NUMBUG_PROBE_EVERY, so the same steps as the
# numbug FP8 GEMM probe), first micro-batch of the step, global rank 0 only:
#   A  bm_probe.jsonl: GEMMs of the probe layers (numbug's: 0, L/2, L-1) vs FP64 of the module's own BF16 operands
#      (activation as passed to the module, BF16 weight param): qkv (split BF16 module only), proj, fc1, fc2;
#      fwd / dgrad / wgrad, the numbug sub-blocks (dense / grouped fwd + dgrad: 256 rows x 512 cols, grouped: the
#      largest group's first tokens; wgrad: dense [:256, :512], grouped [:256, :256] of every expert). Stats = scheme2
#      _stats (bias, ci95, below, rms, snr_db, n; with the d6c50a2d tree also bias_rn / z_rn_tile / z_rn_2way / n_tiles
#      / frac_rn_exact / rn_bias / out_dtype = value - RN_out_dtype(ref)) + bias_mean / err_rms / z / rel_bias.
#      BF16 arm: the BF16 GEMM error floor. FP8 arms (BM_A=all): total error of the FP8 product vs the BF16-input FP64.
#      wgrad = the BF16 main_grad sub-block after the first micro-batch's backward (read when the second micro-batch
#      starts; the grad buffer is zero at step start and not reduced before the last micro-batch).
#   C  bm_act.jsonl "C": per layer FP64 sum / sumsq / count / absmax of the linear outputs (qkv_out, proj_out, fc1_out,
#      fc2_out), the residual stream (resid_in = attention-norm input, resid_mid = MLP-norm input, resid_out = layer
#      output) and their gradients (".grad": the full gradient of that tensor).
#   D  bm_act.jsonl "D": per layer, batch 0, the last BM_ATT_Q (256) queries, all heads, FP32 recompute from the
#      module's BF16 q / k / v (sinks, causal window): max logit, mean row max, softmax entropy (sink as one more
#      class), sink mass, output RMS (kernel full tensor, kernel sub-block, FP32 sub-block) and the kernel-vs-FP32
#      output error on the sub-block (bias = mean / rms(ref), rel rms).
#   E  bm_act.jsonl "E": per layer router logits recomputed in FP32 (input @ W^T + b): mean, std, absmax, per-expert mean.
#   F  bm_act.jsonl "F": output-layer logits: FP64 mean / std / absmax over the whole tensor; first 256 tokens of
#      batch 0 in FP32: mean max logit, mean logsumexp, mean entropy.
#   G  bm_act.jsonl "G": primus_turbo.gluon.tdm_cwsr.TDM_CWSR_STATS (compile-time TDM transform counters of this
#      process; kernels loaded from the Triton cache are not counted; no runtime CWSR counter exists).
# Every BM_OPT_EVERY (100) steps, step 1 and the last, all ranks (DP all-reduce of the shard sums), rank 0 writes:
#   B  bm_opt.jsonl: per E5 group (qkv.L3, fc1.L3, ...) over the FP32 shard main params after the optimizer step:
#      weight sum / sumsq, Adam exp_avg sum / sumsq, exp_avg_sq sum, the step's update (p_new - p_old, p_old rebuilt
#      from the AdamW formula with the pre-step lr / wd: TE FusedAdam p_new = p_old (1 - lr wd) - lr m^/(sqrt(v^)+eps))
#      sum / sumsq, and the Adam direction m^/(sqrt(v^)+eps) sumsq.
#   M  bm_attn.jsonl (layers BM_M_LAYERS, default 0,1,2,8): the attention call's own bf16 q / k / v / sinks and, from
#      tensor hooks, its dO and the kernel's O / dQ / dK / dV / dsinks; after the step an FP32 fwd + bwd from the same
#      inputs and the BF16 Triton sink kernel on them (bm_e2e.attn_reference / cmp_attn): gain <y, r>/<r, r> - 1
#      (tile-clustered SE), additive bias, cos(err, ref), per-head / per-row gain, max |err|; FP8 calls also the e4m3
#      health of Q / K / V / dO (the call's scales: saturated / underflow fractions, scale lag), P and dS, and the
#      invariants (normalizer sum(p8)/sum(p) - 1, softmax-gradient identity residual, P_bwd sum, lse fwd vs recompute).
#   Q  bm_probe.jsonl kind "Q" (FP8 GEMM arms, A layers): MXFP8 1x32-block health of every GEMM operand cast (x: fwd /
#      wgrad, W: fwd / dgrad, dy: dgrad / wgrad) with Turbo's exponent rule (bm_e2e.mx_health).
#   A rows also carry the gain vs the FP64 reference (bm_e2e.gain2d, 32x32-tile clusters).
# bm_step.jsonl: per probe / B step the host time of the hooks and of the finalize (step time: steps.jsonl ms).
# Priority 89: wraps train_step inside numbug's wrapper (90).
###############################################################################
import json
import math
import os
import re
import time

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

from . import bm_e2e

OUT = os.environ.get("NUMBUG_OUT", "")
EVERY = int(os.environ.get("BM_EVERY", os.environ.get("NUMBUG_PROBE_EVERY", "250")))
OPT_EVERY = int(os.environ.get("BM_OPT_EVERY", "100"))
A_MODE = os.environ.get("BM_A", "auto")  # auto: BF16 arm only; all: also the FP8 arms; 0: off
PARTS = set(os.environ.get("BM_PARTS", "A,B,C,D,E,F,G,M,Q").split(","))
M_LAYERS = {int(x) for x in os.environ.get("BM_M_LAYERS", "0,1,2,8").split(",") if x.strip()}
# M dumps (torch.save of a probed call's inputs / outputs, e.g. for kernel replays): steps (1-based, must be probe steps)
M_DUMP_STEPS = {int(x) for x in os.environ.get("BM_M_DUMP_STEPS", "").split(",") if x.strip()}
M_DUMP_LAYERS = {int(x) for x in os.environ.get("BM_M_DUMP_LAYERS", "0").split(",") if x.strip()}
M_DUMP_DIR = os.environ.get("BM_M_DUMP_DIR", os.path.join(OUT, "l0dump") if OUT else "")
ATT_Q = int(os.environ.get("BM_ATT_Q", "256"))
RANK0 = os.environ.get("RANK", "0") == "0"
CH = 1 << 24


def _on(ctx: PatchContext) -> bool:
    return os.environ.get("BM_METRICS", "0") == "1" and bool(OUT) and os.environ.get("E5_INSTR", "1") == "1"


def _t0(x):
    """first tensor of a module output (tensor / tuple / list)"""
    if torch.is_tensor(x):
        return x
    if isinstance(x, (tuple, list)):
        for y in x:
            t = _t0(y)
            if t is not None:
                return t
    return None


@torch.no_grad()
def _mom(t):
    """FP64 [sum, sumsq, absmax] of a tensor (chunked, FP32 elementwise) and its element count; stays on the GPU."""
    t = t.detach().reshape(-1)
    s = torch.zeros(3, dtype=torch.float64, device=t.device)
    for c in t.split(CH):
        cf = c.float()
        s[0] += cf.sum(dtype=torch.float64)
        s[1] += cf.square().sum(dtype=torch.float64)
        s[2] = torch.maximum(s[2], cf.abs().amax().double())
    return s, t.numel()


def _stats_fn():
    from primus_turbo.pytorch.ops import scheme2 as s2

    base = s2._stats

    def st(out, ref):
        d = base(out, ref)
        o = out.to(torch.float64)
        m = ~((ref == 0) & (o == 0))
        e = o[m] - ref[m]
        n = e.numel()
        mu = e.mean()
        mar = ref[m].abs().mean()
        d.update(bias_mean=float(mu), err_rms=float(e.pow(2).mean().sqrt()), z=float(mu / (e.std() / n ** 0.5)),
                 rel_bias=float(mu / mar), mean_abs_ref=float(mar))
        try:
            gd = bm_e2e.gain2d(out.to(torch.float64), ref)
            d.update(gain=gd.get("gain"), gain_se=gd.get("gain_se"), gain_z=gd.get("gain_z"), cos_er=gd.get("cos_er"))
        except Exception as e_:  # noqa: BLE001
            d["gain_error"] = repr(e_)[:120]
        return d
    return st


@register_patch(
    "bm.metrics",
    backend="megatron",
    phase="before_train",
    description="bias-metrics study: read-only A-G statistics on probe steps (BM_METRICS=1)",
    condition=_on,
    priority=89,
)
def patch_bm_metrics(ctx: PatchContext):
    import megatron.training.training as mt

    orig = mt.train_step
    st = {"first": True, "active": False, "mb": 0, "rec": [], "mom": [], "pend": [], "errs": set(), "hook_s": 0.0,
          "mrec": [], "m_done": set(), "cur_layer": None}
    os.makedirs(OUT, exist_ok=True)

    def wr(fname, rec):
        if RANK0:
            with open(os.path.join(OUT, fname), "a") as f:
                f.write(json.dumps(rec) + "\n")

    def err(where, e):
        k = f"{where}: {e!r}"[:300]
        st["rec"].append({"kind": "error", "where": where, "error": k})
        if k not in st["errs"]:
            st["errs"].add(k)
            log_rank_0(f"[bm] hook error {k}")

    def timed(fn):
        def w(*a, **k):
            if not st["active"]:
                return None
            t0 = time.time()
            try:
                with torch.no_grad():
                    fn(*a, **k)
            except Exception as e:  # noqa: BLE001  (never raise into the training step)
                err(fn.__name__, e)
            st["hook_s"] += time.time() - t0
            return None
        return w

    def cmom(layer, key, t):
        s, n = _mom(t)
        st["mom"].append((layer, key, n, s))

    # ---------------- Q: MXFP8 health of the GEMM operand casts (FP8 GEMM arms) ----------------
    def qrec(layer, name, tensor, uses):
        if "Q" not in PARTS or st.get("arm_gemm") != "fp8":
            return
        for use, x, dim in uses:
            try:
                st["rec"].append(dict(kind="Q", layer=int(layer), gemm=name, tensor=tensor, use=use,
                                      shape=list(x.shape), dim=int(dim), **bm_e2e.mx_health(x, dim)))
            except Exception as e:  # noqa: BLE001
                err("q_" + name, e)

    # ---------------- A: GEMM vs FP64 of the module's BF16 operands ----------------
    def emit(layer, name, gtype, kind, kernel, ref, **kw):
        # same layout as numbug probe.jsonl rows (kind dense / grouped, type, layer, gemm, K, kernel = stats)
        st["rec"].append(dict(kind=kind, src="bm", type=gtype, layer=int(layer), gemm=name, arm_gemm=st["arm_gemm"],
                              kernel=st["stats"](kernel, ref), **kw))

    def a_dense(layer, name, mod):
        @timed
        def a_dense_fwd(m_, args, out):
            x = args[0]
            y = _t0(out)
            W = m_.weight
            x2, y2 = x.detach().reshape(-1, x.shape[-1]), y.detach().reshape(-1, y.shape[-1])
            R, C = min(256, x2.shape[0]), min(512, W.shape[0])
            ref = x2[:R].double() @ W[:C].double().T
            b = getattr(m_, "bias", None)
            bret = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else None
            fused = torch.is_tensor(b) and b.numel() > 0 and bret is None
            if fused:
                ref = ref + b[:C].double()
            emit(layer, name, "fwd", "dense", y2[:R, :C], ref, K=int(x2.shape[1]), M=int(x2.shape[0]),
                 N=int(W.shape[0]), bias_in_output=bool(fused))
            qrec(layer, name, "x", (("fwd", x2, -1), ("wgrad", x2, 0)))
            qrec(layer, name, "w", (("fwd", W, -1), ("dgrad", W, 0)))
            Cw = min(512, x2.shape[1])
            slot = {"x": x2[:, :Cw].clone(), "dy": None}

            def gy(g):
                t0 = time.time()
                try:
                    if g is not None:
                        g2 = g.detach().reshape(-1, g.shape[-1])
                        slot["dy"] = g2[:, :256].clone()
                        slot["dyr"] = g2[:256].clone()
                        with torch.no_grad():
                            qrec(layer, name, "dy", (("dgrad", g2, -1), ("wgrad", g2, 0)))
                except Exception as e:  # noqa: BLE001
                    err("a_dense_dy", e)
                st["hook_s"] += time.time() - t0

            def gx(g):
                t0 = time.time()
                try:
                    with torch.no_grad():
                        if g is None or slot.get("dyr") is None:
                            return
                        g2 = g.detach().reshape(-1, g.shape[-1])
                        Rd, Cd = min(256, g2.shape[0]), min(512, g2.shape[1])
                        refd = slot.pop("dyr")[:Rd].double() @ m_.weight[:, :Cd].double()
                        emit(layer, name, "dgrad", "dense", g2[:Rd, :Cd], refd, K=int(m_.weight.shape[0]))
                except Exception as e:  # noqa: BLE001
                    err("a_dense_dgrad", e)
                finally:
                    st["hook_s"] += time.time() - t0

            y.register_hook(gy)
            if x.requires_grad:
                x.register_hook(gx)
            st["pend"].append(("dense", layer, name, m_, slot))
        mod.register_forward_hook(a_dense_fwd)

    def a_grouped(layer, name, mod):
        @timed
        def a_grouped_fwd(m_, args, out):
            x, ms = args[0], args[1]
            y = _t0(out)
            sp = [int(v) for v in (ms.tolist() if torch.is_tensor(ms) else ms)]
            offs = [0]
            for v in sp:
                offs.append(offs[-1] + v)
            x2, y2 = x.detach(), y.detach()
            W = m_.weights
            nk = W.shape[-1] == x2.shape[-1]  # [E, N, K] (trans_b) or [E, K, N]
            Wg = lambda e: W[e] if nk else W[e].T  # noqa: E731  -> [N, K]
            g = max(range(len(sp)), key=sp.__getitem__)
            n0 = min(256, sp[g])
            if n0 == 0:
                return
            C = min(512, Wg(g).shape[0])
            ref = x2[offs[g]:offs[g] + n0].double() @ Wg(g)[:C].double().T
            bret = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else None
            post = bool(getattr(m_, "use_bias", False)) and bret is None
            if post:  # E5 grouped bias is added to the BF16 GEMM output after the GEMM (one more BF16 rounding)
                ref = ref + getattr(m_, f"bias{g}")[:C].double()
            emit(layer, name, "fwd", "grouped", y2[offs[g]:offs[g] + n0, :C], ref, K=int(x2.shape[1]),
                 M=int(x2.shape[0]), N=int(Wg(g).shape[0]), group=g, rows=n0, bias_in_output=post)
            qrec(layer, name, "x", (("fwd", x2, -1), ("wgrad", x2, 0)))
            qrec(layer, name, "w", (("fwd", W, -1 if nk else 1), ("dgrad", W, 1 if nk else -1)))
            slot = {"x": x2[:, :256].clone(), "offs": offs, "g": g, "n0": n0, "nk": nk}

            def gy(gr):
                t0 = time.time()
                try:
                    if gr is not None:
                        g2 = gr.detach()
                        slot["dy"] = g2[:, :256].clone()
                        slot["dyr"] = g2[offs[g]:offs[g] + n0].clone()
                        with torch.no_grad():
                            qrec(layer, name, "dy", (("dgrad", g2, -1), ("wgrad", g2, 0)))
                except Exception as e:  # noqa: BLE001
                    err("a_grouped_dy", e)
                st["hook_s"] += time.time() - t0

            def gx(gr):
                t0 = time.time()
                try:
                    with torch.no_grad():
                        if gr is None or slot.get("dyr") is None:
                            return
                        Cd = min(512, gr.shape[-1])
                        refd = slot.pop("dyr").double() @ Wg(g)[:, :Cd].double()
                        emit(layer, name, "dgrad", "grouped", gr.detach()[offs[g]:offs[g] + n0, :Cd], refd,
                             K=int(Wg(g).shape[0]), group=g, rows=n0)
                except Exception as e:  # noqa: BLE001
                    err("a_grouped_dgrad", e)
                finally:
                    st["hook_s"] += time.time() - t0

            y.register_hook(gy)
            if x.requires_grad:
                x.register_hook(gx)
            st["pend"].append(("grouped", layer, name, m_, slot))
        mod.register_forward_hook(a_grouped_fwd)

    def a_wgrad():
        """second micro-batch starts: main_grad holds exactly the first micro-batch's wgrad"""
        for kind, layer, name, m_, slot in st["pend"]:
            try:
                if slot.get("dy") is None:
                    continue
                if kind == "dense":
                    mg = getattr(m_.weight, "main_grad", None)
                    if mg is None:
                        continue
                    R, C = min(256, mg.shape[0]), min(512, mg.shape[1], slot["x"].shape[1])
                    ref = slot["dy"][:, :R].double().T @ slot["x"][:, :C].double()
                    emit(layer, name, "wgrad", "dense", mg[:R, :C], ref, K=int(slot["x"].shape[0]))
                else:
                    mg = getattr(m_.weights, "main_grad", None)
                    if mg is None:
                        continue
                    offs, x, dy = slot["offs"], slot["x"], slot["dy"]
                    R, C = min(256, dy.shape[1]), min(256, x.shape[1])
                    refs, outs = [], []
                    for e in range(len(offs) - 1):
                        dye, xe = dy[offs[e]:offs[e + 1], :R].double(), x[offs[e]:offs[e + 1], :C].double()
                        refs.append(dye.T @ xe)  # [N rows, K cols]
                        me = mg[e] if slot["nk"] else mg[e].T
                        outs.append(me[:R, :C])
                    emit(layer, name, "wgrad", "grouped", torch.stack(outs), torch.stack(refs),
                         K=int(x.shape[0]), groups=len(offs) - 1)
            except Exception as e:  # noqa: BLE001
                err("a_wgrad", e)
        st["pend"] = []

    # ---------------- C: activations / residual / grads ----------------
    def c_hook(layer, key, use_input, grad=True):
        @timed
        def c_fwd(m_, args, out):
            t = args[0] if use_input else _t0(out)
            if not torch.is_tensor(t):
                return
            cmom(layer, key, t)
            if grad and t.requires_grad:
                def gh(g):
                    t0 = time.time()
                    try:
                        if g is not None:
                            with torch.no_grad():
                                cmom(layer, key + ".grad", g)
                    except Exception as e:  # noqa: BLE001
                        err("c_grad", e)
                    st["hook_s"] += time.time() - t0
                t.register_hook(gh)
        return c_fwd

    # ---------------- D: attention, FP32 recompute of a sub-block ----------------
    def d_hook(layer):
        @timed
        def d_attn(m_, args, kwargs, out):
            q = args[0] if len(args) > 0 else kwargs["query"]
            k = args[1] if len(args) > 1 else kwargs["key"]
            v = args[2] if len(args) > 2 else kwargs["value"]
            o = _t0(out)
            S, nh, hd = q.shape[0], q.shape[2], q.shape[3]
            ng = k.shape[2]
            Q = min(ATT_Q, S)
            win = (getattr(m_, "layer_window_size", None) or (-1, -1))[0]
            ssw = int(getattr(m_, "sink_sliding_window", 0) or 0)
            if ssw > 0 and (not getattr(m_, "sink_window_even_layers_only", False) or (m_.layer_number - 1) % 2 == 0):
                win = ssw
            scale = m_.softmax_scale if m_.softmax_scale else 1.0 / math.sqrt(hd)
            qs = q.detach()[S - Q:, 0].float()  # [Q, nh, hd]
            ks = k.detach()[:, 0].float().repeat_interleave(nh // ng, dim=1)  # [S, nh, hd]
            vs = v.detach()[:, 0].float().repeat_interleave(nh // ng, dim=1)
            s = torch.einsum("qhd,khd->hqk", qs, ks).mul_(scale)  # [nh, Q, S]
            qp = torch.arange(S - Q, S, device=q.device)[:, None]
            kp = torch.arange(S, device=q.device)[None, :]
            msk = kp <= qp
            if win >= 0:
                msk &= kp >= qp - win
            s.masked_fill_(~msk[None], float("-inf"))
            rmax = s.amax(-1)  # [nh, Q]
            sinks = getattr(m_, "sinks", None)
            sk = sinks.detach().float()[:, None].expand(nh, Q) if sinks is not None and getattr(m_, "use_sink_attention", True) else None
            M = torch.maximum(rmax, sk) if sk is not None else rmax
            s.sub_(M[..., None]).exp_()  # s -> e
            Z = s.sum(-1) + (torch.exp(sk - M) if sk is not None else 0)
            s.div_(Z[..., None])  # s -> p
            ps = torch.exp(sk - M) / Z if sk is not None else torch.zeros_like(Z)
            ent = -(s * torch.log(s.clamp_min(1e-38))).sum(-1) - ps * torch.log(ps.clamp_min(1e-38))
            oref = torch.einsum("hqk,khd->qhd", s, vs)  # [Q, nh, hd]
            del s
            ok = o.detach()[S - Q:, 0].reshape(Q, nh, hd).float()
            e = (ok - oref).double()
            rr = oref.double().pow(2).mean().sqrt()
            fs, fn = _mom(o)
            st["rec"].append(dict(kind="D", layer=int(layer), window=int(win), Q=Q, S=S, scale=float(scale),
                                  _g=torch.stack([rmax.amax().double(), rmax.double().mean(), ent.double().mean(),
                                                  ps.double().mean(), rr, ok.double().pow(2).mean().sqrt(),
                                                  e.mean() / rr, e.pow(2).mean().sqrt() / rr]),
                                  _names=["max_logit", "mean_row_max", "entropy", "sink_mass", "out_rms_ref_sub",
                                          "out_rms_kernel_sub", "out_err_bias", "out_err_rel_rms"],
                                  _full=(fs, fn)))
        return d_attn

    # ---------------- M: attention end-to-end vs an unquantized reference ----------------
    def m_layer_pre(layer):
        def pre(m_, args, kwargs):
            st["cur_layer"] = layer
            return None
        return pre

    def m_wrap(orig, kind):
        def w(q, k, v, sink=None, softmax_scale=None, window_size=(-1, 0), *a, **kw):
            lay = st.get("cur_layer")
            if not (st["active"] and lay in M_LAYERS and lay not in st["m_done"] and torch.is_grad_enabled()
                    and q.requires_grad):
                return orig(q, k, v, sink, softmax_scale, window_size, *a, **kw)
            st["m_done"].add(lay)
            t0 = time.time()
            rec = None
            F8 = st.get("F8")
            try:
                state = kw.get("state")
                win = int(window_size[0]) if int(window_size[0]) >= 0 else -1
                rec = dict(layer=int(lay), kind=kind, win=win, ws=[int(x) for x in window_size],
                           scale=float(softmax_scale) if softmax_scale is not None else q.shape[-1] ** -0.5,
                           q=q.detach().clone(), k=k.detach().clone(), v=v.detach().clone(),
                           sink=sink.detach().clone() if sink is not None else None,
                           deq_pre=state.deq.detach().clone() if state is not None and state.deq is not None else None)
                if kind == "fp8" and F8 is not None:
                    F8.CAP = {}
            except Exception as e:  # noqa: BLE001
                err("m_pre", e)
                rec = None
            st["hook_s"] += time.time() - t0
            try:
                o = orig(q, k, v, sink, softmax_scale, window_size, *a, **kw)
            finally:
                cap = None
                if kind == "fp8" and F8 is not None:
                    cap, F8.CAP = F8.CAP, None
            if rec is None:
                return o
            t0 = time.time()
            try:
                if cap:
                    rec["sc_t"] = cap.get("sc")     # live: the backward fills sc[3] (dO scale)
                    rec["lse"] = cap["lse"].detach().clone() if "lse" in cap else None
                rec["o_k"] = o.detach().clone()

                def hk(name):
                    def h(g):
                        try:
                            if g is not None:
                                rec[name] = g.detach().clone()
                        except Exception as e:  # noqa: BLE001
                            err("m_hook_" + name, e)
                        return None
                    return h

                o.register_hook(hk("do"))
                q.register_hook(hk("dq_k"))
                k.register_hook(hk("dk_k"))
                v.register_hook(hk("dv_k"))
                if sink is not None and sink.requires_grad:
                    sink.register_hook(hk("dsink_k"))
                st["mrec"].append(rec)
            except Exception as e:  # noqa: BLE001
                err("m_post", e)
            st["hook_s"] += time.time() - t0
            return o
        return w

    def m_process(it):
        b16 = st["B16orig"]
        for rec in st["mrec"]:
            t0 = time.time()
            try:
                miss = [k_ for k_ in ("do", "dq_k", "dk_k", "dv_k") if rec.get(k_) is None]
                if miss:
                    raise RuntimeError(f"layer {rec['layer']}: missing {miss}")
                sct = rec.pop("sc_t", None)
                rec["sc"] = sct.detach().clone() if sct is not None else None
                ref, rs = bm_e2e.attn_reference(rec)
                ql = rec["q"].clone().requires_grad_()
                kl = rec["k"].clone().requires_grad_()
                vl = rec["v"].clone().requires_grad_()
                sl = rec["sink"].clone().requires_grad_() if rec["sink"] is not None else None
                with torch.enable_grad():
                    ob = b16(ql, kl, vl, sl, rec["scale"], tuple(rec["ws"]))
                    ob.backward(rec["do"])
                out = {"step": it + 1, "layer": rec["layer"], "win": rec["win"], "kernel": rec["kind"]}
                for kn, vals in (("kernel_vs_ref", (rec["o_k"], rec["dq_k"], rec["dk_k"], rec["dv_k"], rec.get("dsink_k"))),
                                 ("bf16_vs_ref", (ob.detach(), ql.grad, kl.grad, vl.grad, sl.grad if sl is not None else None))):
                    out[kn] = {nm_: bm_e2e.cmp_attn(x, r) for nm_, x, r in
                               zip(("O", "dQ", "dK", "dV", "dsink"), vals, (ref["o"], ref["dq"], ref["dk"], ref["dv"], ref["dsink"]))
                               if x is not None}
                    if kn == "bf16_vs_ref" and rec["kind"] == "bf16":
                        break
                if rec["sc"] is not None:
                    scv = rec["sc"].tolist()
                    out["quant"] = {nm_: bm_e2e.qstats(x, d_) for nm_, x, d_ in
                                    (("Q", rec["q"], scv[0]), ("K", rec["k"], scv[1]), ("V", rec["v"], scv[2]),
                                     ("dO", rec["do"], scv[3]))}
                    out["quant"]["P"] = rs.pop("quant_P")
                    out["quant"]["dS"] = rs.pop("quant_dS")
                    out["inv"] = rs.pop("inv")
                    out["scales"] = dict(sc=scv[:4], deq_pre=rec["deq_pre"].tolist() if rec["deq_pre"] is not None else None)
                out["ref"] = rs
                out["chan"] = {"V": bm_e2e.chan(rec["v"]), "dO": bm_e2e.chan(rec["do"])}
                if rec["sink"] is not None:
                    sf = rec["sink"].float()
                    out["sink"] = dict(mean=float(sf.mean()), max=float(sf.max()), min=float(sf.min()))
                if it + 1 in M_DUMP_STEPS and rec["layer"] in M_DUMP_LAYERS and M_DUMP_DIR:
                    os.makedirs(M_DUMP_DIR, exist_ok=True)
                    base = os.path.join(M_DUMP_DIR, f"L{rec['layer']}_s{it + 1}")
                    meta = dict(step=it + 1, layer=rec["layer"], ws=rec["ws"], scale=rec["scale"], kernel=rec["kind"],
                                strides={k_: list(rec[k_].stride()) for k_ in ("q", "k", "v", "do", "o_k")},
                                env={k_: v_ for k_, v_ in os.environ.items()
                                     if k_.startswith(("GPTOSS_FP8_ATTN", "A4_", "NUMBUG_SCHEME", "NUMBUG_SEED", "PRIMUS_GPTOSS"))},
                                sc_layout="[Q, K, V, dO dequant scales, seed word (int32 bits), -, -, -]",
                                deq_layout="[Q deq, dO deq, dS quant mult, -, K deq, V deq, -, -] (deq_pre: before this call)")
                    torch.save(dict(meta=meta, q=rec["q"], k=rec["k"], v=rec["v"], sink=rec["sink"], do=rec["do"],
                                    sc=rec["sc"], deq_pre=rec["deq_pre"]), base + "_in.pt")
                    torch.save(dict(meta=meta, o=rec["o_k"], lse=rec.get("lse"), dq=rec["dq_k"], dk=rec["dk_k"],
                                    dv=rec["dv_k"], dsink=rec.get("dsink_k")), base + "_out.pt")
                    out["dump"] = base
                out["time_s"] = time.time() - t0
                wr("bm_attn.jsonl", out)
            except Exception as e:  # noqa: BLE001
                err("m_process", e)
        st["mrec"] = []

    # ---------------- E: router logits ----------------
    def e_hook(layer):
        @timed
        def e_router(m_, args):
            x = args[0].detach()
            x = x.reshape(-1, x.shape[-1]).float()
            b = getattr(m_, "bias", None)
            lg = torch.nn.functional.linear(x, m_.weight.detach().float(), b.detach().float() if torch.is_tensor(b) else None)
            st["rec"].append(dict(kind="E", layer=int(layer), n=int(lg.shape[0]), E=int(lg.shape[1]),
                                  _g=torch.cat([torch.stack([lg.double().mean(), lg.double().std(), lg.abs().amax().double()]),
                                                lg.double().mean(0)])))
        return e_router

    # ---------------- F: output logits ----------------
    @timed
    def f_logits(m_, args, out):
        lg = _t0(out)
        fs, fn = _mom(lg)
        n = min(256, lg.shape[0])
        l = lg.detach()[:n, 0].float() if lg.dim() == 3 else lg.detach()[:n].float()
        lse = torch.logsumexp(l, -1)
        p = torch.softmax(l, -1)
        ent = -(p * torch.log(p.clamp_min(1e-38))).sum(-1)
        st["rec"].append(dict(kind="F", V=int(lg.shape[-1]), n_sample=n, _full=(fs, fn),
                              _g=torch.stack([l.amax(-1).double().mean(), lse.double().mean(), ent.double().mean()]),
                              _names=["mean_max_logit", "mean_lse", "entropy"]))

    # ---------------- B: optimizer / weights ----------------
    def b_stats(it, model, optimizer, pre):
        import torch.distributed as dist

        from primus.backends.megatron.patches import numbug_patches as nb

        if "binfo" not in st:
            inner, keys = nb._e5_grad_pairs(model, optimizer)
            st["binfo"] = (inner, keys, {k: i for i, k in enumerate(keys)})
        inner, keys, kidx = st["binfo"]
        dev = torch.device("cuda", torch.cuda.current_device())
        # rows: p_sum p_sq n m_sum m_sq v_sum du_sum du_sq dir_sq (per inner optimizer, all-reduced over its DP group)
        acc = torch.zeros((len(keys), 9), dtype=torch.float64, device=dev)
        meta = []
        for oi, (o, pairs) in enumerate(inner):
            acc_o = torch.zeros_like(acc)
            try:  # a local failure must still join the all-reduce below (no rank may skip the collective)
                opt = o.optimizer
                gidx = {id(p): gi for gi, g in enumerate(opt.param_groups) for p in g["params"]}
                adamw = bool(getattr(opt, "adam_w_mode", True))
                meta.append(dict(opt=type(opt).__name__, adam_w_mode=adamw,
                                 groups=[dict(lr=pre[oi][gi][0], wd=pre[oi][gi][1], step=pre[oi][gi][2]) for gi in range(len(opt.param_groups))]))
                for name, sp in pairs:
                    stt = opt.state.get(sp, {})
                    if "exp_avg" not in stt or sp.numel() == 0:
                        continue
                    g = opt.param_groups[gidx[id(sp)]]
                    lr, wd = pre[oi][gidx[id(sp)]][:2]
                    t = g.get("step")  # TE-style group step, advanced before use (TritonFusedAdam / FusedAdam)
                    t = stt.get("step", 1) if t is None else t
                    t = float(t.item() if torch.is_tensor(t) else t)
                    b1, b2 = g["betas"]
                    eps = g["eps"]
                    bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
                    wdd = wd if adamw else 0.0
                    row = acc_o[kidx[name]]
                    for pc, mc, vc in zip(sp.detach().reshape(-1).split(CH), stt["exp_avg"].reshape(-1).split(CH),
                                          stt["exp_avg_sq"].reshape(-1).split(CH)):
                        d = (mc / bc1) / ((vc / bc2).sqrt() + eps)
                        du = pc - (pc + lr * d) / (1 - lr * wdd)
                        row[0] += pc.sum(dtype=torch.float64)
                        row[1] += pc.square().sum(dtype=torch.float64)
                        row[3] += mc.sum(dtype=torch.float64)
                        row[4] += mc.square().sum(dtype=torch.float64)
                        row[5] += vc.sum(dtype=torch.float64)
                        row[6] += du.sum(dtype=torch.float64)
                        row[7] += du.square().sum(dtype=torch.float64)
                        row[8] += d.square().sum(dtype=torch.float64)
                    row[2] += sp.numel()
            except Exception as e:  # noqa: BLE001
                acc_o.zero_()
                meta.append({"error": repr(e)[:200]})
            if dist.is_initialized():
                dist.all_reduce(acc_o, group=getattr(o, "data_parallel_group", None))
            acc += acc_o
        a = acc.cpu().tolist()
        groups = {}
        for k, i in kidx.items():
            if a[i][2] <= 0:
                continue
            lab = None
            for rx, l_ in nb._E5_LABELS:
                if re.search(rx, k):
                    lab = l_
                    break
            lab = lab or "other:" + k
            m_ = re.search(r"layers\.(\d+)\.", k)
            key = f"{lab}.L{m_.group(1)}" if m_ else lab
            gg = groups.setdefault(key, [0.0] * 9)
            for j in range(9):
                gg[j] += a[i][j]
        wr("bm_opt.jsonl", {"step": it + 1, "fields": ["p_sum", "p_sq", "n", "m_sum", "m_sq", "v_sum", "du_sum",
                                                        "du_sq", "dir_sq"], "groups": groups, "meta": meta})

    def install(model):
        from primus_turbo.pytorch.ops import scheme2 as s2

        args = get_args(ctx)
        L = args.num_layers
        st["layers"] = set(s2.PROBE.get("layers") or {0, L // 2, L - 1})
        # Primus runs the MXFP8 GEMMs through Turbo (args.fp8 may read None): the numbug MXFP8 arms set NUMBUG_MX_EXPERTS=1
        fp8 = bool(getattr(args, "fp8", None)) or os.environ.get("NUMBUG_MX_EXPERTS", "0") == "1" \
            or getattr(args, "fp8_recipe", None) == "mxfp8" and bool(getattr(args, "use_turbo_gemm", False))
        st["arm_gemm"] = "fp8" if fp8 else "bf16"
        st["stats"] = _stats_fn()
        doA = "A" in PARTS and (A_MODE == "all" or A_MODE == "auto" and st["arm_gemm"] == "bf16")
        n = {"A": 0, "C": 0, "D": 0, "E": 0, "F": 0, "M": 0}
        if "M" in PARTS:
            try:
                from primus_turbo.triton.attention import gptoss_sink_attn as B16

                st["B16orig"] = B16.gptoss_sink_attn
                B16.gptoss_sink_attn = m_wrap(B16.gptoss_sink_attn, "bf16")
                try:
                    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as F8

                    st["F8"] = F8
                    F8.gptoss_sink_attn_fp8 = m_wrap(F8.gptoss_sink_attn_fp8, "fp8")
                except Exception as e:  # noqa: BLE001
                    log_rank_0(f"[bm] M: no FP8 attention module ({e!r})")
            except Exception as e:  # noqa: BLE001
                log_rank_0(f"[bm] M off: {e!r}")
        for chunk in model:
            for name, mod in chunk.named_modules():
                lm = re.search(r"layers\.(\d+)(\.|$)", name)
                lay = int(lm.group(1)) if lm else None
                if lay is None:
                    if name.endswith("output_layer") and "F" in PARTS:
                        mod.register_forward_hook(f_logits)
                        n["F"] += 1
                    continue
                if re.search(r"layers\.\d+$", name) and "C" in PARTS:
                    mod.register_forward_hook(c_hook(lay, "resid_out", False))
                    n["C"] += 1
                elif name.endswith("self_attention.linear_qkv"):
                    if "C" in PARTS:
                        mod.register_forward_hook(c_hook(lay, "resid_in", True))
                        mod.register_forward_hook(c_hook(lay, "qkv_out", False))
                        n["C"] += 2
                    if doA and lay in st["layers"] and hasattr(mod, "linear"):
                        a_dense(lay, "qkv", mod.linear)
                        n["A"] += 1
                elif name.endswith("self_attention.linear_proj"):
                    if "C" in PARTS:
                        mod.register_forward_hook(c_hook(lay, "proj_out", False))
                        n["C"] += 1
                    if doA and lay in st["layers"]:
                        a_dense(lay, "proj", mod)
                        n["A"] += 1
                elif name.endswith("self_attention.core_attention") and ("D" in PARTS or "M" in PARTS):
                    if "D" in PARTS:
                        mod.register_forward_hook(d_hook(lay), with_kwargs=True)
                        n["D"] += 1
                    if "M" in PARTS and lay in M_LAYERS:
                        mod.register_forward_pre_hook(m_layer_pre(lay), with_kwargs=True)
                        n["M"] += 1
                elif name.endswith("pre_mlp_layernorm") and "C" in PARTS:
                    mod.register_forward_hook(c_hook(lay, "resid_mid", True))
                    n["C"] += 1
                elif name.endswith("mlp.router") and "E" in PARTS:
                    mod.register_forward_pre_hook(e_hook(lay))
                    n["E"] += 1
                elif re.search(r"mlp\.experts\.linear_fc[12]$", name):
                    fc = name.rsplit(".", 1)[-1].replace("linear_", "")
                    if "C" in PARTS:
                        mod.register_forward_hook(c_hook(lay, fc + "_out", False))
                        n["C"] += 1
                    if doA and lay in st["layers"]:
                        a_grouped(lay, fc, mod)
                        n["A"] += 1

        def mb_pre(m_, a_):
            if st["active"]:
                st["mb"] += 1
                if st["mb"] == 2:
                    t0 = time.time()
                    with torch.no_grad():
                        a_wgrad()
                    st["hook_s"] += time.time() - t0
                    st["active"] = False  # first micro-batch only
            return None

        model[0].register_forward_pre_hook(mb_pre)
        log_rank_0(f"[bm] metric hooks: {n} (A on layers {sorted(st['layers'])} arm_gemm {st['arm_gemm']} doA {doA}), "
                   f"probe every {EVERY}, B every {OPT_EVERY}, parts {sorted(PARTS)}, out {OUT}")

    def finalize(it):
        recs, moms = st["rec"], st["mom"]
        st["rec"], st["mom"] = [], []
        act = {"step": it + 1, "C": {}, "D": {}, "E": {}, "F": None, "G": None}
        if moms:
            v = torch.stack([s for _, _, _, s in moms]).cpu().tolist()
            for (lay, key, n, _), (s_, q_, mx) in zip(moms, v):
                act["C"].setdefault(str(lay), {})[key] = [s_, q_, n, mx]
        for r in recs:
            k = r.get("kind")
            if k == "D":
                g = r.pop("_g").cpu().tolist()
                fs, fn = r.pop("_full")
                fs = fs.cpu().tolist()
                d = dict(zip(r.pop("_names"), g))
                d.update(out_rms_kernel=math.sqrt(fs[1] / fn), out_mean_kernel=fs[0] / fn, out_absmax_kernel=fs[2],
                         window=r["window"], Q=r["Q"], S=r["S"])
                act["D"][str(r["layer"])] = d
            elif k == "E":
                g = r.pop("_g").cpu().tolist()
                act["E"][str(r["layer"])] = dict(mean=g[0], std=g[1], absmax=g[2], expert_mean=g[3:], n=r["n"])
            elif k == "F":
                g = r.pop("_g").cpu().tolist()
                fs, fn = r.pop("_full")
                fs = fs.cpu().tolist()
                mu = fs[0] / fn
                act["F"] = dict(mean=mu, std=math.sqrt(max(fs[1] / fn - mu * mu, 0.0)), absmax=fs[2], n=fn, V=r["V"],
                                n_sample=r["n_sample"], **dict(zip(r.pop("_names"), g)))
            else:
                wr("bm_probe.jsonl", dict(iteration=it, **r))
        if "G" in PARTS:
            try:
                from primus_turbo.gluon import tdm_cwsr

                act["G"] = json.loads(json.dumps(tdm_cwsr.TDM_CWSR_STATS))
            except Exception as e:  # noqa: BLE001
                act["G"] = {"unavailable": repr(e)[:200]}
        wr("bm_act.jsonl", act)

    def train_step(fsf, data_iterator, model, optimizer, sched, config, fbf, *a, iteration=None, **kw):
        args = get_args(ctx)
        it = args.curr_iteration if iteration is None else iteration
        if st["first"]:
            st["first"] = False
            install(model)
        probe = RANK0 and (it % EVERY == 0 or it == args.train_iters - 1)
        s_ = it + 1
        dob = "B" in PARTS and (s_ == 1 or s_ % OPT_EVERY == 0 or s_ == args.train_iters)
        pre = None
        if dob:  # pre-step lr / wd / step per param group (the scheduler sets this step's lr before the call)
            pre = [[(float(g["lr"]), float(g.get("weight_decay", 0.0)),
                     float(g["step"].item() if torch.is_tensor(g.get("step")) else g.get("step", -1)))
                    for g in o.optimizer.param_groups]
                   for o in getattr(optimizer, "chained_optimizers", [optimizer])
                   if not getattr(o, "is_stub_optimizer", False)]
        st["active"], st["mb"], st["hook_s"] = probe, 0, 0.0
        st["m_done"], st["mrec"] = set(), []
        try:
            ret = orig(fsf, data_iterator, model, optimizer, sched, config, fbf, *a, iteration=iteration, **kw)
        finally:
            st["active"] = False
        t0 = time.time()
        if probe and st["mrec"]:
            try:
                torch.cuda.synchronize()
                m_process(it)
            except Exception as e:  # noqa: BLE001
                log_rank_0(f"[bm] M error {e!r}")
        if probe:
            if st["pend"]:  # one micro-batch only: no clean first-micro-batch wgrad
                st["rec"].append({"kind": "note", "note": "wgrad skipped: one micro-batch per step"})
                st["pend"] = []
            try:
                finalize(it)
            except Exception as e:  # noqa: BLE001
                log_rank_0(f"[bm] finalize error {e!r}")
        if dob:
            try:
                b_stats(it, model, optimizer, pre)
            except Exception as e:  # noqa: BLE001
                log_rank_0(f"[bm] B error {e!r}")
        if probe or dob:
            torch.cuda.synchronize()
            wr("bm_step.jsonl", {"step": s_, "probe": bool(probe), "opt": bool(dob), "hook_s": st["hook_s"],
                                 "post_s": time.time() - t0})
        return ret

    mt.train_step = train_step
    log_rank_0(f"[bm] hooked train_step (BM_METRICS=1): out={OUT} probe every {EVERY} B every {OPT_EVERY}")
