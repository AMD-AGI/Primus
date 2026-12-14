# E5 GB300 read-only instrumentation, part 2: grads.jsonl, fp8health.jsonl, valids.jsonl,
# probe.jsonl. Imported by pretrain_instr.py. Everything here only READS training tensors (sub-block copies, FP64 sums)
# and writes files on rank 0; collectives are only issued at the same point on every rank.
import hashlib
import json
import math
import os

import numpy as np
import torch

OUT = os.environ.get("INSTR_OUT", "/results/instr")
GRAD_EVERY = int(os.environ.get("INSTR_GRAD_EVERY", "64"))
PROBE_EVERY = int(os.environ.get("INSTR_PROBE_EVERY", "512"))
PROBE_ON = os.environ.get("INSTR_PROBE", "1") == "1"
PR_R, PR_C = 256, 512          # probe sub-block (rows x cols of the GEMM output), as the MI455X probe


def rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _p(*a):
    if rank() == 0:
        print("[instr]", *a, flush=True)


def _append(fn, rec):
    if rank() == 0:
        with open(os.path.join(OUT, fn), "a") as f:
            f.write(json.dumps(rec) + "\n")


ST = {"step": 0, "started": False, "group_of": {}, "groups": [], "last_grad_nonfinite": None,
      "stash_reruns": 0, "stash_reruns_window": 0, "nonfinite_loss_steps": 0, "nonfinite_gnorm_steps": 0,
      "window_nonfinite_loss": 0, "window_nonfinite_gnorm": 0, "probe_sat": []}


# ============================================================================================ T4: gradient statistics
def setup_groups(model, group_fn):
    keys = set()
    for mm in model:
        for n, p in mm.named_parameters():
            g = group_fn(n)
            ST["group_of"][id(p)] = g
            keys.add(g)
    ST["groups"] = sorted(keys)
    ST["gidx"] = {g: i for i, g in enumerate(ST["groups"])}


def _want_grads(step):
    return ST["started"] and step >= 1 and (step == 1 or step % GRAD_EVERY == 0 or step == ST.get("train_iters"))


@torch.no_grad()
def grad_stats(opt):
    """Called inside DistributedOptimizer.prepare_grads (after the DP reduce-scatter and the copy of the model grads
    into the FP32 main-grad shards, before clipping). Each rank sums its own shard; one all_reduce; rank 0 writes."""
    step = ST["step"]
    if not _want_grads(step):
        return
    acc = torch.zeros(len(ST["groups"]), 4, dtype=torch.float64, device="cuda")   # sum, sumsq, count, nonfinite
    pairs = [(opt.model_float16_groups, opt.shard_fp32_from_float16_groups), (opt.model_fp32_groups, opt.shard_fp32_groups)]
    for mgs, sgs in pairs:
        for mg, sg in zip(mgs, sgs):
            for mp, sp in zip(mg, sg):
                g = sp.grad
                if g is None or g.numel() == 0:
                    continue
                i = ST["gidx"][ST["group_of"][id(mp)]]
                d = g.detach().reshape(-1).double()
                fin = torch.isfinite(d)
                nf = (~fin).sum()
                d = torch.where(fin, d, torch.zeros_like(d))
                acc[i, 0] += d.sum()
                acc[i, 1] += (d * d).sum()
                acc[i, 2] += d.numel()
                acc[i, 3] += nf
    torch.distributed.all_reduce(acc)
    if rank() == 0:
        a = acc.tolist()
        rec = {"step": step, "what": "reduced main_grad (DP mean), before clipping, FP64 over the full model",
               "groups": {g: {"sum": a[i][0], "sumsq": a[i][1], "count": int(a[i][2]), "nonfinite": int(a[i][3])}
                          for i, g in enumerate(ST["groups"])}}
        ST["last_grad_nonfinite"] = int(sum(x[3] for x in a))
        _append("grads.jsonl", rec)


def install_grad_hook(extra_prepare=None):
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    orig = DistributedOptimizer.prepare_grads

    def prepare_grads(self):
        found_inf = orig(self)
        if extra_prepare is not None:
            extra_prepare(self)
        grad_stats(self)
        return found_inf

    DistributedOptimizer.prepare_grads = prepare_grads


# ============================================================================================ T6: health counters
def install_stash_counter():
    try:
        from megatron.core.transformer.moe import paged_stash as PS
    except Exception:  # noqa: BLE001
        return
    orig = PS.PagedStashRunner.prepare_for_rerun

    def prepare_for_rerun(self, *a, **kw):
        ST["stash_reruns"] += 1
        ST["stash_reruns_window"] += 1
        return orig(self, *a, **kw)

    PS.PagedStashRunner.prepare_for_rerun = prepare_for_rerun


def note_step(lm, gn):
    if not math.isfinite(lm):
        ST["nonfinite_loss_steps"] += 1
        ST["window_nonfinite_loss"] += 1
    if not math.isfinite(gn):
        ST["nonfinite_gnorm_steps"] += 1
        ST["window_nonfinite_gnorm"] += 1


def write_health(step):
    sat = ST["probe_sat"]
    rec = {"step": step, "nonfinite_loss_steps_window": ST["window_nonfinite_loss"],
           "nonfinite_gnorm_steps_window": ST["window_nonfinite_gnorm"],
           "nonfinite_loss_steps_total": ST["nonfinite_loss_steps"], "nonfinite_gnorm_steps_total": ST["nonfinite_gnorm_steps"],
           "grad_nonfinite_elements_last_grads_record": ST["last_grad_nonfinite"],
           "paged_stash_reruns_window": ST["stash_reruns_window"], "paged_stash_reruns_total": ST["stash_reruns"],
           "skipped_steps": "n/a (BF16 params, no loss scaler; check_optimizer_step_success=False in HPE)",
           "mxfp8_saturation_from_probe": sat,
           "te_amax_counters": "not exposed by TE for MXFP8 (no amax history; per-32 E8M0 scales); saturation measured on "
                               "the probed operands instead (fraction of |e4m3|=448 elements, all-zero blocks)"}
    ST["window_nonfinite_loss"] = ST["window_nonfinite_gnorm"] = ST["stash_reruns_window"] = 0
    ST["probe_sat"] = []
    _append("fp8health.jsonl", rec)


# ============================================================================================ T2: validation ids
VAL = {"collect": False, "tok": [], "step": 0}
TRN = {"tok": [], "steps": set(int(x) for x in os.environ.get("INSTR_TRAINIDS_STEPS", "1,2,3,4").split(",") if x),
       "every": int(os.environ.get("INSTR_TRAINIDS_EVERY", "512"))}
EQB = {"on": False, "data": [], "mb": 0}


def install_batch_hook():
    """Wrap megatron.bridge gpt_step.get_batch (eager path; the StaticBufferLoader hook only sees CUDA-graph runs)."""
    from megatron.bridge.training import gpt_step as GS
    orig = GS.get_batch

    def get_batch(*a, **kw):
        out = orig(*a, **kw)
        tokens = out[0]
        if VAL["collect"] and tokens is not None:
            VAL["tok"].append(tokens.detach().to(torch.int32).clone())
        elif ST["started"] and tokens is not None and _want_trainids(ST["step"]):
            TRN["tok"].append(tokens.detach().to(torch.int32).clone())
        if EQB["on"] and tokens is not None:
            names = ("tokens", "labels", "loss_mask", "attention_mask", "position_ids")
            rec = {"step": ST["step"], "microbatch": EQB["mb"]}
            for k, v in zip(names, out[:5]):
                if isinstance(v, torch.Tensor):
                    rec[k] = v.detach().clone().cpu()
            EQB["data"].append(rec)
            EQB["mb"] += 1
        return out

    GS.get_batch = get_batch


def _want_trainids(step):
    return step in TRN["steps"] or (TRN["every"] > 0 and step % TRN["every"] == 0)


def _global_rows(loc, mbs):
    """all_gather equal-size per-rank [n, S] int32 -> rank 0: [W*n, S] int64 numpy in global sample order."""
    W = torch.distributed.get_world_size()
    parts = [torch.zeros_like(loc) for _ in range(W)]
    torch.distributed.all_gather(parts, loc.contiguous())
    if rank() != 0:
        return None
    nmb = loc.shape[0] // mbs
    return torch.cat([parts[r][k * mbs:(k + 1) * mbs] for k in range(nmb) for r in range(W)], 0).cpu().numpy().astype("<i8")


@torch.no_grad()
def trainids_end(step, mbs):
    """Training batch ids of this step (all microbatches, all DP ranks) -> trainids.jsonl (same md5 definitions as valids)."""
    if not _want_trainids(step):
        return
    loc = torch.cat(TRN["tok"], 0) if TRN["tok"] else torch.zeros(0, 1, dtype=torch.int32, device="cuda")
    TRN["tok"] = []
    glob = _global_rows(loc, mbs)
    if glob is None:
        return
    hs = [hashlib.md5(row.tobytes()).hexdigest() for row in glob]
    _append("trainids.jsonl", {"step": step, "n_samples": len(hs), "set_md5": hashlib.md5("".join(sorted(hs)).encode()).hexdigest(),
                               "ordered_md5": hashlib.md5(glob.tobytes()).hexdigest(), "sample_md5s_global_order": hs,
                               "definition": "as valids.jsonl; global order = draw k*mbs*dp + dp_rank*mbs + i over the "
                                             "step's microbatches (sample index (step-1)*GBS + row for dataloader 'single')"})


def valids_start(step):
    VAL["collect"], VAL["tok"], VAL["step"] = True, [], step


@torch.no_grad()
def valids_end(step, mbs):
    VAL["collect"] = False
    loc = torch.cat(VAL["tok"], 0) if VAL["tok"] else torch.zeros(0, 1, dtype=torch.int32, device="cuda")
    VAL["tok"] = []
    W = torch.distributed.get_world_size()
    n = torch.tensor([loc.shape[0]], device=loc.device)
    ns = [torch.zeros_like(n) for _ in range(W)]
    torch.distributed.all_gather(ns, n)
    if len({int(x) for x in ns}) != 1:
        _append("valids.jsonl", {"step": step, "error": f"unequal per-rank val sample counts {[int(x) for x in ns]}"})
        return
    parts = [torch.zeros_like(loc) for _ in range(W)]
    torch.distributed.all_gather(parts, loc.contiguous())
    if rank() != 0:
        return
    nmb = loc.shape[0] // mbs
    # MegatronPretrainingSampler: draw k of size mbs*dp, rank r gets rows [r*mbs, (r+1)*mbs) -> global row k*mbs*dp + r*mbs + i
    glob = torch.cat([parts[r][k * mbs:(k + 1) * mbs] for k in range(nmb) for r in range(W)], 0).cpu().numpy().astype("<i8")
    hs = [hashlib.md5(row.tobytes()).hexdigest() for row in glob]
    rec = {"step": step, "n_samples": int(glob.shape[0]), "seq_len": int(glob.shape[1]),
           "set_md5": hashlib.md5("".join(sorted(hs)).encode()).hexdigest(),
           "first_sample_md5": hs[0],
           "ordered_md5": hashlib.md5(glob.tobytes()).hexdigest(),
           "first8": glob[0, :8].tolist(), "token_sum": int(glob.sum()), "sample_md5s_first24_global_order": hs[:24],
           "definition": "sample md5 = md5 of the input token ids as int64 little-endian (as MI455X valids_offline.py); "
                         "set_md5 = md5 of the concatenated sorted sample md5 hex strings; ordered_md5 = md5 of all "
                         "samples in global sample order (row j = draw k*mbs*dp + dp_rank*mbs + i); first_sample = row 0"}
    _append("valids.jsonl", rec)


# ============================================================================================ T5: GEMM probe
PR = {"armed": False, "cur": None, "mb": {}, "ptr": {}, "err": set(), "out": [], "layers": set(), "mods": {}}


def _decode_scales(s, rows, kblocks, swizzled):
    """E8M0 scale bytes -> [rows, kblocks] float64 multipliers 2^(e-127). Compact layout [pad128(rows), pad4(kblocks)];
    swizzled (GEMM) layout = 128x4 tiles stored [tile_r][tile_c][32][4][4] with row = tile_r*128 + i4*32 + i32."""
    s = s.view(torch.uint8)
    Rp = (rows + 127) // 128 * 128
    Kp = (kblocks + 3) // 4 * 4
    if swizzled:
        s = s.reshape(Rp // 128, Kp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(Rp, Kp)
    else:
        s = s.reshape(Rp, Kp)
    return torch.exp2(s[:rows, :kblocks].to(torch.float64) - 127.0)


def deq_rowwise(t):
    """MXFP8Tensor (rowwise, blocks of 32 along the last dim) -> FP64 [M, K]."""
    d = t._rowwise_data
    M, K = d.reshape(-1, d.shape[-1]).shape
    x = d.reshape(M, K).view(torch.float8_e4m3fn).to(torch.float64)
    sc = _decode_scales(t._rowwise_scale_inv, M, K // 32, bool(getattr(t, "_with_gemm_swizzled_scales", False)))
    return x * sc.repeat_interleave(32, dim=1), d.reshape(M, K).view(torch.uint8), sc


def deq_colwise(t):
    """MXFP8Tensor columnwise data (same [M, K] shape, blocks of 32 along dim 0) -> FP64 [M, K].
    Column-wise scales are stored like row-wise scales of the transpose: [pad128(K), pad4(M/32)]
    in the swizzled layout, [pad4(M/32), pad128(K)] in the compact layout."""
    d = t._columnwise_data
    M, K = d.reshape(-1, d.shape[-1]).shape
    x = d.reshape(M, K).view(torch.float8_e4m3fn).to(torch.float64)
    sw = bool(getattr(t, "_with_gemm_swizzled_scales", False))
    if sw:
        sc = _decode_scales(t._columnwise_scale_inv, K, M // 32, True).t()          # [M/32, K]
    else:
        s = t._columnwise_scale_inv.view(torch.uint8)
        Mp, Kp = (M // 32 + 3) // 4 * 4, (K + 127) // 128 * 128
        sc = torch.exp2(s.reshape(Mp, Kp)[:M // 32, :K].to(torch.float64) - 127.0)
    return x * sc.repeat_interleave(32, dim=0), d.reshape(M, K).view(torch.uint8), sc


def _sat(codes):
    c = codes & 0x7F
    return float((c == 0x7E).double().mean())   # |e4m3| = 448 (0x7E); 0x7F is NaN


def _stats(out, ref):
    """Same definition as the MI455X probe (Primus-Turbo scheme2._stats)."""
    out = out.to(torch.float64)
    m = ~((ref == 0) & (out == 0))
    o, r = out[m], ref[m]
    e = o - r
    rr = r.pow(2).mean().sqrt()
    eb = o - r.to(torch.bfloat16).to(torch.float64)
    nz = eb != 0
    return dict(bias=float(e.mean() / rr), ci95=float(1.96 * e.std() / e.numel() ** 0.5 / rr),
                below=float((eb[nz] < 0).double().mean()) if nz.any() else float("nan"),
                rms=float(e.pow(2).mean().sqrt() / rr), snr_db=float(10 * torch.log10(r.pow(2).sum() / e.pow(2).sum())),
                n=int(e.numel()))


def _emit(kind, gtype, layer, name, K, kernel, ref, **kw):
    PR["out"].append(dict(iteration=ST["step"], step=ST["step"], kind=kind, type=gtype, layer=int(layer), gemm=name, K=int(K), scheme="te_mxfp8",
                          kernel=_stats(kernel, ref), **kw))


def _guard(tag, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001  (a probe failure must never affect training)
        if tag not in PR["err"]:
            PR["err"].add(tag)
            _p(f"probe {tag} failed: {e!r}")
            _append("probe_errors.jsonl", {"step": ST["step"], "tag": tag, "error": repr(e)})


def _is_mx(t):
    return hasattr(t, "_rowwise_data") and hasattr(t, "_columnwise_data")


def _ptrs(t):
    out = []
    for a in ("_rowwise_data", "_columnwise_data"):
        v = getattr(t, a, None)
        if isinstance(v, torch.Tensor):
            out.append(v.data_ptr())
    return out


def _dense_gemm_wrapper(orig):
    def general_gemm(A, B, *a, **kw):
        info = None
        if PR["armed"] and _is_mx(A) and _is_mx(B):
            layout = kw.get("layout", "TN")
            if layout == "TN" and PR["cur"] is not None and not kw.get("grad", False):
                info = ("fwd",) + PR["cur"]
            elif layout == "NN" and kw.get("grad", False):
                c = getattr(A, "_columnwise_data", None)
                hit = PR["ptr"].pop(("w", c.data_ptr()), None) if isinstance(c, torch.Tensor) else None
                info = ("dgrad",) + hit if hit else None
                if hit:
                    for p in _ptrs(B):
                        PR["ptr"][("dy", p)] = hit
            elif layout == "NT":
                # match the saved input x (A) or the quantized grad_output dy (B, the same storage as in this layer's dgrad)
                hit = None
                for role, t in (("x", A), ("dy", B)):
                    for p in _ptrs(t):
                        hit = hit or PR["ptr"].pop((role, p), None)
                if hit:   # one wgrad per (layer, gemm) and step: drop the remaining x / dy entries of this GEMM
                    for key in [k for k, v in PR["ptr"].items() if v == hit and k[0] in ("x", "dy")]:
                        PR["ptr"].pop(key, None)
                info = ("wgrad",) + hit if hit else None
        before = None
        if info is not None and info[0] == "wgrad" and kw.get("accumulate", False) and kw.get("out") is not None:
            o = kw["out"]
            before = o.reshape(-1, o.shape[-1])[:PR_R, :PR_C].detach().to(torch.float64).clone()
        res = orig(A, B, *a, **kw)
        if info is not None:
            _guard(f"{info[0]}:{info[2]}", lambda: _probe_dense(info, A, B, res, kw, before))
        return res
    return general_gemm


@torch.no_grad()
def _probe_dense(info, A, B, res, kw, before):
    gtype, layer, name = info
    out = res[0] if isinstance(res, (tuple, list)) else res
    if out is None:
        out = kw.get("out")
    out = out.reshape(-1, out.shape[-1])          # e.g. [s, b, h] -> [s*b, h] (row order = the GEMM's M order)
    R, C = PR_R, PR_C
    if gtype == "fwd":            # out[M,N] = B[M,K] @ A[N,K]^T (+ bias)
        for p in _ptrs(A):
            PR["ptr"][("w", p)] = (layer, name)
        c = getattr(B, "_columnwise_data", None)
        if isinstance(c, torch.Tensor):
            PR["ptr"][("x", c.data_ptr())] = (layer, name)
        Ad, Ac, _ = deq_rowwise(A)
        Bd, Bc, _ = deq_rowwise(B)
        C = min(C, Ad.shape[0]); R = min(R, Bd.shape[0])
        ref = Bd[:R] @ Ad[:C].T
        if kw.get("bias") is not None:
            ref = ref + kw["bias"].reshape(-1)[:C].to(torch.float64)
        K = Ad.shape[1]
        sat = {"w_sat448": _sat(Ac), "x_sat448": _sat(Bc)}
        M, N = Bd.shape[0], Ad.shape[0]
    elif gtype == "dgrad":        # out[M,K] = B[M,N] @ A[N,K]   (A = weight, column-wise; B = dy, row-wise)
        Ad, Ac, _ = deq_colwise(A)
        Bd, Bc, _ = deq_rowwise(B)
        C = min(C, Ad.shape[1]); R = min(R, Bd.shape[0])
        ref = Bd[:R] @ Ad[:, :C]
        K = Ad.shape[0]
        sat = {"w_sat448": _sat(Ac), "dy_sat448": _sat(Bc)}
        M, N = Bd.shape[0], Ad.shape[1]
    else:                         # wgrad: out[N,K] = B[M,N]^T @ A[M,K]   (both column-wise, K = tokens)
        Ad, Ac, _ = deq_colwise(A)
        Bd, Bc, _ = deq_colwise(B)
        C = min(C, Ad.shape[1]); R = min(R, Bd.shape[1])
        ref = Bd[:, :R].T @ Ad[:, :C]
        if before is not None:
            ref = ref + before[:R, :C]
        K = Ad.shape[0]
        sat = {"x_sat448": _sat(Ac), "dy_sat448": _sat(Bc)}
        M, N = Bd.shape[1], Ad.shape[1]
    _emit("dense", gtype, layer, name, K, out[:R, :C], ref, M=int(M), N=int(N), accumulate=bool(before is not None),
          bias_in_gemm=bool(kw.get("bias") is not None) if gtype == "fwd" else False, **sat)
    ST["probe_sat"].append({"layer": layer, "gemm": name, "type": gtype, **sat})


def _scales_from_kernel_view(sf):
    """cuDNN grouped-GEMM scale view (32, 4, Mt, 4, Kt, 1) -> raw tiles (Mt, Kt, 32, 4, 4) -> [Mt*128, Kt*4] FP64."""
    t = sf.permute(5, 2, 4, 0, 1, 3)[0].contiguous().view(torch.uint8)      # (Mt, Kt, 32, 4, 4)
    Mt, Kt = t.shape[0], t.shape[1]
    return torch.exp2(t.permute(0, 3, 2, 1, 4).reshape(Mt * 128, Kt * 4).to(torch.float64) - 127.0)


def _grouped_wrapper(orig_fn, which):
    def fn(**kw):
        res = orig_fn(**kw)
        if PR["armed"] and PR["cur"] is not None and PR["cur"][1] == "experts":
            _guard(f"fwd:{which}", lambda: _probe_grouped(which, kw, res))
        return res
    return fn


@torch.no_grad()
def _probe_grouped(which, kw, res):
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    import transformer_engine_torch as tex
    layer = PR["cur"][0]
    mods = PR["mods"][layer]
    a = kw["a_tensor"].permute(2, 0, 1)[0]                    # [M, K] e4m3
    M, K = a.shape
    asc = _scales_from_kernel_view(kw["sfa_tensor"])[:M, :K // 32]
    ends = kw["padded_offsets"].to(torch.int64).tolist()
    starts = [0] + ends[:-1]
    sizes = [e - s for s, e in zip(starts, ends)]
    g = max(range(len(sizes)), key=sizes.__getitem__)
    n0 = min(PR_R, sizes[g])
    if n0 <= 0:
        return
    s0 = starts[g]
    Ad = a[s0:s0 + n0].to(torch.float64) * asc[s0:s0 + n0].repeat_interleave(32, dim=1)
    lin = mods["fc1"] if which == "fc1" else mods["fc2"]
    w = getattr(lin, f"weight{g}")
    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    wq = q(w.detach())
    Wd, Wc, _ = deq_rowwise(wq)
    C = min(PR_C, Wd.shape[0])
    acc = Ad @ Wd[:C].T
    b = getattr(lin, f"bias{g}", None)
    bias = b.detach().reshape(-1)[:C].to(torch.float64) if b is not None else torch.zeros(C, dtype=torch.float64, device=a.device)
    if which == "fc1":
        o = res["c_tensor"].view(M, -1)                         # pre-activation (GEMM + bias), bf16, as TE views it
        kern = o[s0:s0 + n0, :C]
        cands = {"acc+bias": acc + bias}
    else:
        o = res["d_tensor"].permute(2, 0, 1)[0]
        kern = o[s0:s0 + n0, :C]
        prob = kw["prob_tensor"].reshape(-1)[s0:s0 + n0].to(torch.float64).unsqueeze(1)
        cands = {"prob*(acc+bias)": prob * (acc + bias), "prob*acc+bias": prob * acc + bias, "acc+bias": acc + bias}
    errs = {k: float((kern.to(torch.float64) - v).pow(2).mean().sqrt() / v.pow(2).mean().sqrt()) for k, v in cands.items()}
    best = min(errs, key=errs.get)
    sat = {"x_sat448": _sat(a[s0:s0 + n0].view(torch.uint8)), "w_sat448": _sat(Wc)}
    _emit("grouped", "fwd", layer, which, K, kern, cands[best], M=int(M), N=int(Wd.shape[0]), group=int(g), rows=int(n0),
          epilogue=best, epilogue_rel_rms=errs, **sat)
    ST["probe_sat"].append({"layer": layer, "gemm": which, "type": "fwd", **sat})


def install_probe(model, num_layers):
    if not PROBE_ON:
        return
    from megatron.core.utils import unwrap_model
    import transformer_engine.pytorch.module.linear as TL
    import transformer_engine.pytorch.module.layernorm_linear as TLN
    TL.general_gemm = _dense_gemm_wrapper(TL.general_gemm)
    TLN.general_gemm = _dense_gemm_wrapper(TLN.general_gemm)
    try:
        from transformer_engine.pytorch.ops.fused import forward_grouped_mlp as FG
        cls = FG.ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8
        o_glu, o_q = cls.grouped_gemm_glu_kernel.__func__, cls.grouped_gemm_quant_kernel.__func__
        cls.grouped_gemm_glu_kernel = classmethod(lambda c: _grouped_wrapper(o_glu(c), "fc1"))
        cls.grouped_gemm_quant_kernel = classmethod(lambda c: _grouped_wrapper(o_q(c), "fc2"))
    except Exception as e:  # noqa: BLE001
        _p(f"grouped probe not installed: {e!r}")
    PR["layers"] = sorted({0, num_layers // 2, num_layers - 1})
    gm = unwrap_model(model[0])
    for li in PR["layers"]:
        lay = gm.decoder.layers[li]
        mods = {"qkv": lay.self_attention.linear_qkv, "proj": lay.self_attention.linear_proj,
                "experts": lay.mlp.experts}
        ex = lay.mlp.experts
        mods["fc1"] = getattr(ex, "linear_fc1", None)
        mods["fc2"] = getattr(ex, "linear_fc2", None)
        PR["mods"][li] = mods
        for nm in ("qkv", "proj", "experts"):
            m = mods[nm]

            def pre(mod, args, li=li, nm=nm):
                if PR["armed"]:
                    k = (li, nm)
                    PR["mb"][k] = PR["mb"].get(k, 0) + 1
                    if PR["mb"][k] == 1:          # first microbatch of the step only
                        PR["cur"] = (li, nm)

            def post(mod, args, out, li=li, nm=nm):
                if PR["cur"] == (li, nm):
                    PR["cur"] = None

            m.register_forward_pre_hook(pre)
            m.register_forward_hook(post)
    _p(f"probe installed on layers {PR['layers']} (qkv, proj: fwd/dgrad/wgrad via TE general_gemm; fc1/fc2 fwd via the "
       f"cuDNN CuTe grouped kernels); every {PROBE_EVERY} steps + step 1")


def probe_step_start(step, fp8):
    PR["armed"] = PROBE_ON and fp8 and (step == 1 or step % PROBE_EVERY == 0 or step == ST.get("train_iters"))
    PR["mb"], PR["ptr"], PR["cur"], PR["out"] = {}, {}, None, []


def probe_step_end(step):
    if PR["armed"]:
        for r in PR["out"]:
            _append("probe.jsonl", r)
        _p(f"probe step {step}: {len(PR['out'])} records")
    PR["armed"] = False
    PR["ptr"], PR["out"] = {}, []


# ============================================================================================ sequential validation
def install_val_sequential():
    """User decision (E5, 2026-12-14): read VALIDATION data in index order like training ('single' semantics) so GB300 matches
    MI455X. megatron/bridge/data/loaders.py hard-codes val_dataloader_type = "cyclic" for GPTDatasetConfig (lines 285, 389),
    i.e. MegatronPretrainingRandomSampler. Train/test loaders are built with cfg.dataset.dataloader_type ('single') and are
    untouched; only the cyclic (= validation) loader gets the sequential MegatronPretrainingSampler. The iterator wrapper stays
    cyclic_iter, so the sampler state persists across evals: eval k reads samples [(k-1)*1032, k*1032)."""
    if os.environ.get("INSTR_VAL_SEQUENTIAL", "1") != "1":
        return
    from megatron.bridge.data import loaders as LD
    orig = LD.build_pretraining_data_loader

    def build(dataset, consumed_samples, dataloader_type, *a, **kw):
        if dataloader_type == "cyclic":
            if rank() == 0:
                print(f"[e5] validation sampler: cyclic -> single (consumed {consumed_samples}, len {len(dataset)})", flush=True)
            dataloader_type = "single"
        return orig(dataset, consumed_samples, dataloader_type, *a, **kw)

    LD.build_pretraining_data_loader = build
