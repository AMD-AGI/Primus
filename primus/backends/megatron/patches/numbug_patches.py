###############################################################################
# numbug v15 instrumentation (enabled by NUMBUG_OUT=<dir>):
#   * sets the Scheme-2 iteration counter (primus_turbo.pytorch.ops.scheme2) before every train step
#   * per step: loss, grad norm (pre-clip), lr, wall ms  -> steps.jsonl
#   * every NUMBUG_EVERY steps (and step 0): FP64 sum / sumsq / count of every parameter group -> wstats.jsonl,
#     val loss on the first NUMBUG_VAL_SEQS sequences of a fixed val stream -> val.jsonl
#   * last step: val loss on NUMBUG_FINAL_SEQS sequences -> final.json
#   * FP8 GEMM call counts of iteration 1 -> gemm_calls.json (coverage check)
#   * iterations NUMBUG_LOG_ITERS (1,1000): per-call log (type, backend, M N K, scheme pieces, sign-vector hashes)
#     -> calls_it<N>.json, validated by scheme2.check_step (hard fail on missing / wrong scheme / wrong count)
#   * NUMBUG_PROBE=1: every NUMBUG_PROBE_EVERY (250) iterations the in-situ bias probe on the live tensors of every FP8
#     GEMM of layers 0, L/2, L-1 -> probe.jsonl; with PRIMUS_GPTOSS_FP8_ATTN also every product of their FP8 core
#     attention (QK, PV, Psum, dP, dV, dK, dQ: primus_turbo/triton/attention/fp8_attn_probe.py, records kind "attn")
#   * FP8 core attention census (PRIMUS_GPTOSS_FP8_ATTN): the layers whose attention must run FP8 -> scheme2.ATTN_EXPECT;
#     every call's per-product scheme (scheme2.record_attn: a call off the arm's scheme fails at once under COUNT);
#     on the logged iterations calls_it<N>.json "attn_calls", checked by check_step (missing / extra / plain call)
#   * every NUMBUG_EVERY steps (and the last): expert-load histogram per MoE layer -> router.jsonl; every step the
#     load-balancing aux loss (Megatron aux-loss tracker, mean over layers) -> steps.jsonl "aux_lb"
#   * manifest.txt at start: scheme, per-GEMM backend / scheme table, md5 of the instrumented files, env flags
# The val stream is the first NUMBUG_FINAL_SEQS * (seq+1) tokens of the C4 validation .bin, cut into consecutive
# (seq+1)-token windows: identical for all arms and seeds.
###############################################################################
import hashlib
import io
import json
import math
import os
import re
import struct
import time

import numpy as np
import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

OUT = os.environ.get("NUMBUG_OUT", "")
EVERY = int(os.environ.get("NUMBUG_EVERY", "250"))
VAL_SEQS = int(os.environ.get("NUMBUG_VAL_SEQS", "256"))
FINAL_SEQS = int(os.environ.get("NUMBUG_FINAL_SEQS", "256"))
VAL_BIN = os.environ.get("NUMBUG_VAL_PREFIX", "")
LOG_ITERS = {int(x) for x in os.environ.get("NUMBUG_LOG_ITERS", "1,1000").split(",") if x}
PROBE = os.environ.get("NUMBUG_PROBE", "0") == "1"
PROBE_EVERY = int(os.environ.get("NUMBUG_PROBE_EVERY", "250"))
INSTR_FILES = [
    "primus_turbo/pytorch/ops/scheme2.py",
    "primus_turbo/pytorch/ops/grouped_gemm_fp8.py",
    "primus_turbo/pytorch/ops/gemm_fp8.py",
    "primus_turbo/pytorch/ops/gemm_fp8_pad.py",
    "primus_turbo/pytorch/ops/gemm_mxfp8_gfx1250.py",
    "primus_turbo/pytorch/kernels/gemm/gemm_fp8_gluon_gfx1250_impl.py",
    "primus_turbo/pytorch/kernels/gemm/gemm_fp8_impl.py",
    "primus_turbo/pytorch/kernels/gemm/gemm_fp8_flydsl_gfx1250_impl.py",
    "primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_fp8_impl.py",
    "primus_turbo/gluon/gemm/gemm_fp8blk_kernel.py",
    "primus_turbo/triton/grouped_gemm/grouped_gemm_fp8_kernel.py",
    "primus_turbo/triton/attention/gptoss_sink_attn_fp8.py",
    "primus_turbo/triton/attention/fp8_attn_signs.py",
    "primus_turbo/triton/attention/fp8_attn_probe.py",
]


def _attn_expect(model):
    """{layer index: window} of the layers whose core attention must run the FP8 kernels (PRIMUS_GPTOSS_FP8_ATTN =
    1 / all: every layer, full: full-causal, swa: window), each with the window its PrimusTurboAttention forward
    passes (layer_window_size, then the sink_sliding_window rule): the census expectation, independent of the
    dispatch conditions (a layer that silently takes the BF16 path shows up as missing)."""
    mode = os.environ.get("PRIMUS_GPTOSS_FP8_ATTN", "0")
    if mode in ("", "0"):
        return {}
    from primus_turbo.triton.attention.gptoss_sink_attn import _win

    full, swa = mode in ("1", "all", "full"), mode in ("1", "all", "swa")
    exp = {}
    for ch in (model if isinstance(model, list) else [model]):
        for m in ch.modules():
            if type(m).__name__ != "PrimusTurboAttention":
                continue
            ws = getattr(m, "layer_window_size", None) or (-1, -1)
            if (getattr(m, "use_sink_attention", False) and getattr(m, "sinks", None) is not None
                    and getattr(m, "sink_sliding_window", 0) > 0):
                if not getattr(m, "sink_window_even_layers_only", True) or (m.layer_number - 1) % 2 == 0:
                    ws = (m.sink_sliding_window, 0)
            w = _win(ws)
            if (w >= 0 and swa) or (w < 0 and full):
                exp[m.layer_number - 1] = w
    return exp


def _manifest(s2, args):
    import hashlib
    import primus_turbo

    root = os.path.dirname(os.path.dirname(primus_turbo.__file__))
    L = [f"numbug v15 manifest  {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}  host {os.uname().nodename}",
         f"scheme: {s2.SCHEME or 'plain'}  rows(S2)={s2.DENSE_ROWS}/{s2.GROUPED_ROWS} alt(S1)={s2.DENSE_ALT}/{s2.GROUPED_ALT} (dense/grouped) "
         f"COUNT={s2.COUNT} seed(sign)={s2.SEED} fixed_signs={s2.FIXED_SIGNS}",
         f"fp8={getattr(args, 'fp8', None)} fp8_recipe={getattr(args, 'fp8_recipe', None)} "
         f"use_turbo_grouped_gemm={getattr(args, 'use_turbo_grouped_gemm', None)} "
         f"turbo_grouped_gemm_backend={getattr(args, 'turbo_grouped_gemm_backend', None)} "
         f"moe_use_fused_megamoe={getattr(args, 'moe_use_fused_megamoe', 'n/a')} num_layers={args.num_layers} "
         f"seed={args.seed}", "", "per-GEMM table (per layer, per micro-batch):"]
    fp8 = bool(getattr(args, "fp8", None)) or os.environ.get("PRIMUS_TURBO_FP8_MX") == "1"
    dense_s = {"": "plain", "s2": "S2 rows", "s1": "S1 alt+C-neg", "s3": "S1+S2",
               "s4": "S4 tile sign + S1 alt+C-neg (in-loop)"}[s2.SCHEME]
    grp_s = dense_s
    rows = [("attn linear_qkv", "dense"), ("attn linear_proj", "dense"), ("moe fc1 (32 experts)", "grouped"),
            ("moe fc2 (32 experts)", "grouped")]
    for name, kind in rows:
        for t in ("fwd", "dgrad", "wgrad"):
            if not fp8:
                L.append(f"  {name:22s} {t:6s} BF16 (no FP8)")
            elif kind == "dense":
                L.append(f"  {name:22s} {t:6s} MXFP8 Gluon dsv4up_gemm_kernel (PaddedFP8GemmFunction)  scheme {dense_s}")
            else:
                kn = "_grouped_mxfp8_variable_k_gemm_kernel" if t == "wgrad" else "_grouped_mxfp8_persistent_gemm_kernel"
                L.append(f"  {name:22s} {t:6s} MXFP8 Triton {kn} (FP8GroupedGemmMXFunc)  scheme {grp_s}")
    fa8 = os.environ.get("PRIMUS_GPTOSS_FP8_ATTN", "0")
    if fa8 in ("", "0"):
        L += ["  BF16 in all arms: router gate, core attention (FlyDSL / Triton sink, PRIMUS_GPTOSS_FP8_ATTN unset), output layer / lm_head (lm_head_fp8 patch off), embeddings", ""]
    else:  # FP8 core attention (primus_turbo/triton/attention/gptoss_sink_attn_fp8.py); scheme: fp8_attn_signs (A4_SCHEME, default the GEMM scheme)
        from primus_turbo.triton.attention import fp8_attn_signs as fas
        L += [f"  core attention FP8 e4m3 gptoss_sink_attn_fp8 layers={fa8} scheme {fas.SCHEME} "
              f"(A4_SCHEME={os.environ.get('A4_SCHEME', '(GEMM scheme)')}) ds_row={int(fas.DS_ROW)} qk_sign={int(fas.QK_SIG)}",
              f"    products: fwd QK (single), PV + Psum (chained); bwd QK_dkdv / dP_dkdv / QK_dq / dP_dq (single), "
              f"dV / dK / dQ (chained); census: scheme2.record_attn / check_attn; probe: fp8_attn_probe "
              f"(S_p={os.environ.get('NUMBUG_ATTN_PROBE_S', '2048')}, layers {sorted({0, args.num_layers // 2, args.num_layers - 1})} "
              f"when NUMBUG_PROBE=1)",
              "  BF16: router gate, output layer / lm_head (lm_head_fp8 patch off), embeddings", ""]
    L += ["md5 of instrumented files:"]
    for f in INSTR_FILES:
        try:
            L.append(f"  {hashlib.md5(open(os.path.join(root, f), 'rb').read()).hexdigest()}  {f}")
        except FileNotFoundError:
            L.append(f"  MISSING  {f}")
    L.append(f"  {hashlib.md5(open(__file__, 'rb').read()).hexdigest()}  {__file__}")
    L += ["", "env:"] + [f"  {k}={v}" for k, v in sorted(os.environ.items())
                         if k.startswith(("NUMBUG_", "PRIMUS_", "TRITON_", "HIP_", "HIPBLASLT_", "PYTHONPATH"))]
    txt = "\n".join(L) + "\n"
    print(txt, flush=True)
    with _wopen(os.path.join(OUT, "manifest.txt"), "w") as f:
        f.write(txt)
    _env_check()


# names dsv4_features.apply_defaults gives only the MXFP8 recipe ("recipe tier"); run_p2.sh pins them to their reader
# defaults so every arm runs the bf16 arm's training path
PINNED = {"PRIMUS_OPTB_EMB_SUMSQ": "0", "PRIMUS_GRAD_NORM_FROM_NAN_CHECK": "0", "PRIMUS_MB_GNORM": "0",
          "PRIMUS_WGRAD_BETA0": "0", "PRIMUS_LM_HEAD_WGRAD_TORCH": "0", "PRIMUS_LM_HEAD_WGRAD_LAYOUT": "nt",
          "PRIMUS_EMB_MAIN_GRAD": "0", "PRIMUS_GLUE_EMB_TOUCHED": "0", "PRIMUS_LAUNCH_EMB_SORT": "0",
          "PRIMUS_BUBBLE_LAG_LOG": "0", "PRIMUS_BUBBLE_SKIP_DP1_AG": "0", "PRIMUS_FUSE2_PREFETCH": "0",
          "PRIMUS_FUSE2_LOSS": "0", "PRIMUS_STATIC_BF16_LOSS_SCALE_CPU": "0", "PRIMUS_OVERLAP": "0"}
ARM_VARS = {"PRIMUS_EXP_NAME", "PRIMUS_TURBO_FP8_PAD", "PRIMUS_TURBO_MXFP8_WGRAD_FUSE",
            "PRIMUS_TURBO_MXQ_AMAX_FLOOR", "PRIMUS_TURBO_GEMM_EVICT_SAFE",
            "PRIMUS_TURBO_GEMM_TDM_VNOP", "PRIMUS_TURBO_GEMM_TDM_DUP",
            "PRIMUS_GPTOSS_FP8_ATTN"}  # FP8 core attention arm (needs PRIMUS_GPTOSS_SINK_ATTN=1, as in the reference)  # e5s4 copy: Turbo knobs of the s4 tree (+ CWSR-safe TDM issue)
REF_ENV = os.environ.get("NUMBUG_REF_ENV", "/out2/scripts/ref_env_bf16.txt")


def _env_check():
    """Hard-fail if the resolved PRIMUS_* env differs from the bf16 reference outside the arm variables
    (reference: PRIMUS_* lines of a bf16 run's manifest; pinned names may be absent there at their default)."""
    if os.environ.get("NUMBUG_UNPIN", "0") == "1":
        print("[numbug] env check skipped (NUMBUG_UNPIN=1, debug)", flush=True)
        return
    ref = {}
    for line in open(REF_ENV):
        k, _, v = line.strip().partition("=")
        if k.startswith("PRIMUS_"):
            ref[k] = v
    cur = {k: v for k, v in os.environ.items() if k.startswith("PRIMUS_")}
    bad = []
    for k in sorted(set(ref) | set(cur)):
        if k in ARM_VARS:
            continue
        a, b = ref.get(k), cur.get(k)
        if a == b:
            continue
        if k in PINNED and {a, b} <= {None, PINNED[k]}:
            continue
        bad.append(f"{k}: bf16-ref={a} this-run={b}")
    with _wopen(os.path.join(OUT, "manifest.txt"), "a") as f:
        f.write(f"\nenv check vs {REF_ENV}: {'OK' if not bad else 'FAIL'} ({len(cur)} PRIMUS_* names)\n"
                + "".join(f"  {x}\n" for x in bad))
    if bad:  # the patch runner swallows exceptions from patches: exit the process instead
        import sys
        print("numbug FATAL: resolved env differs from the bf16 reference: " + "; ".join(bad), file=sys.stderr, flush=True)
        os._exit(7)


def _wopen(path, mode="r"):
    """E5 (4 ranks): only global rank 0 writes the numbug files; the other ranks (and E5_INSTR=0) write to a sink."""
    if mode[0] in "wa" and (not INSTR or os.environ.get("RANK", "0") != "0"):
        return io.StringIO()
    return open(path, mode)


def _on(ctx: PatchContext) -> bool:
    return bool(OUT)


def _val_tokens(n_seqs, seq):
    idx = open(VAL_BIN + ".idx", "rb").read(34)
    dcode = idx[17]
    dt = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}[dcode]
    tok = np.memmap(VAL_BIN + ".bin", dtype=dt, mode="r")
    need = n_seqs * (seq + 1)
    assert tok.shape[0] >= need
    return torch.from_numpy(np.asarray(tok[:need]).astype(np.int64)).view(n_seqs, seq + 1)


def _val_iter(toks, mbs):
    seq = toks.shape[1] - 1
    pos = torch.arange(seq, dtype=torch.int64).unsqueeze(0).expand(mbs, seq).contiguous()
    for i in range(0, toks.shape[0], mbs):
        t = toks[i:i + mbs]
        yield {
            "tokens": t[:, :-1].contiguous(),
            "labels": t[:, 1:].contiguous(),
            "loss_mask": torch.ones(t.shape[0], seq, dtype=torch.float32),
            "position_ids": pos[: t.shape[0]],
        }


_GROUP_RE = [
    (re.compile(r"\.weight\d+$"), ".weight"),  # grouped experts weight0..31 -> one group per layer
    (re.compile(r"\.bias\d+$"), ".bias"),
]


def _group(name):
    name = name.replace("module.", "")
    for r, s in _GROUP_RE:
        name = r.sub(s, name)
    return name


@torch.no_grad()
def _wstats(model):
    acc = {}
    for chunk in model:
        for name, p in chunk.named_parameters():
            g = _group(name)
            s = torch.zeros((), dtype=torch.float64, device=p.device)
            q = torch.zeros((), dtype=torch.float64, device=p.device)
            for c in p.detach().reshape(-1).split(1 << 24):
                c = c.double()
                s += c.sum()
                q += (c * c).sum()
            a = acc.setdefault(g, [0.0, 0.0, 0])
            a[0] += s
            a[1] += q
            a[2] += p.numel()
    return {g: [float(v[0]), float(v[1]), int(v[2])] for g, v in acc.items()}


_E5_LABELS = [  # (regex on the grouped parameter name, E5 group label); layer index appended as ".L<i>"
    (r"embedding\.word_embeddings\.weight$", "embedding"), (r"^output_layer\.weight$", "output"),
    (r"final_layernorm\.weight$", "norms"),
    (r"linear_qkv\.(linear\.)?weight$", "qkv"), (r"linear_qkv\.(linear\.)?bias$", "qkv_bias"),
    (r"linear_qkv\.(layernorm\.weight|layer_norm_weight)$", "norms"), (r"pre_mlp_layernorm\.weight$", "norms"),
    (r"linear_proj\.weight$", "proj"), (r"linear_proj\.bias$", "proj_bias"),
    (r"core_attention\.(sinks|softmax_offset)$", "sinks"),
    (r"router\.weight$", "router"), (r"router\.bias$", "router_bias"),
    (r"linear_fc1\.weights?$", "fc1"), (r"linear_fc1\.bias$", "fc1_bias"),
    (r"linear_fc2\.weights?$", "fc2"), (r"linear_fc2\.bias$", "fc2_bias"),
]


def _e5_groups(w):
    out = {}
    for name, (s_, q_, n_) in w.items():
        lab = None
        for rx, l_ in _E5_LABELS:
            if re.search(rx, name):
                lab = l_
                break
        lab = lab or "other:" + name
        m_ = re.search(r"layers\.(\d+)\.", name)
        key = f"{lab}.L{m_.group(1)}" if m_ else lab
        a = out.setdefault(key, [0.0, 0.0, 0])
        a[0] += s_
        a[1] += q_
        a[2] += n_
    return out


E5_GRAD_EVERY = int(os.environ.get("E5_GRAD_EVERY", "0"))  # grads.jsonl cadence (E5: 64; 0 = off)
# E5_GRAD_WINDOW="a-b": grads.jsonl also at every step a..b (1-based; read-only stats, e.g. a loss-spike window)
_GW = tuple(int(x) for x in os.environ.get("E5_GRAD_WINDOW", "0-0").split("-")[:2])
# E5_INSTR=0: instrumentation-only off switch for the read-only check. Keeps everything the FP8 scheme needs (S3 step /
# DP-rank sign keys, eval sign offset, Adam step offset) and turns off every measurement: wstats, grads, valids,
# trainids, router hooks, probe, call log / coverage check, fp8health, steps / val / gemm_calls files.
INSTR = os.environ.get("E5_INSTR", "1") == "1"


def _e5_grad_pairs(model, optimizer):
    """[(inner optimizer, [(grouped param name, shard main param), ...])] plus the sorted list of all group names.
    After prepare_grads() each shard main param's .grad is this DP rank's slice of the DP-reduced, unclipped
    gradient (FP32 copy of the BF16 grad buffer); the slices of all DP ranks partition every parameter."""
    names = {}
    for ch in model:
        for n_, p_ in ch.named_parameters():
            names.setdefault(id(p_), _group(n_))
    out = []
    for o in getattr(optimizer, "chained_optimizers", [optimizer]):
        if getattr(o, "is_stub_optimizer", False):
            continue
        pairs = []
        for mg_name, sg_name in (("model_float16_groups", "shard_fp32_from_float16_groups"),
                                 ("model_fp32_groups", "shard_fp32_groups")):
            mg, sg = getattr(o, mg_name, None), getattr(o, sg_name, None)
            assert mg is not None and sg is not None, f"E5_GRAD_EVERY needs the distributed optimizer ({type(o)})"
            for gm, gs in zip(mg, sg):
                for pm, ps_ in zip(gm, gs):
                    assert id(pm) in names, "optimizer param not found in the model"
                    pairs.append((names[id(pm)], ps_))
        out.append((o, pairs))
    return out, sorted(set(names.values()))


@torch.no_grad()
def _e5_grad_local(pairs, idx, acc):
    """acc[row] += [sum, sumsq, count, nonfinite] (FP64) over this rank's gradient shards."""
    for name, sp in pairs:
        g = sp.grad
        if g is None or g.numel() == 0:
            continue
        row = acc[idx[name]]
        for c in g.detach().reshape(-1).split(1 << 24):
            c = c.double()
            row[0] += c.sum()
            row[1] += (c * c).sum()
            row[3] += (~torch.isfinite(c)).sum()
        row[2] += g.numel()


class _E5HashIter:
    """Pass-through iterator: md5 of every sample's token ids (little-endian int64 bytes of one row of batch["tokens"])."""

    def __init__(self, it):
        self.it, self.h = it, []

    def __iter__(self):
        return self

    def __next__(self):
        b = next(self.it)
        t = b.get("tokens") if isinstance(b, dict) else None
        if t is not None:
            for row in t.detach().to("cpu", torch.int64).numpy():
                self.h.append(hashlib.md5(row.astype("<i8").tobytes()).hexdigest())
        return b


@register_patch(
    "numbug.v15.train_step_hook",
    backend="megatron",
    phase="before_train",
    description="numbug v15: Scheme-2 iteration counter, per-step logs, weight stats, fixed-subset val loss",
    condition=_on,
    priority=90,
)
def patch_numbug(ctx: PatchContext):
    import megatron.training.training as mt

    from primus_turbo.pytorch.ops import scheme2 as s2

    orig = mt.train_step
    _orig_evaluate = mt.evaluate
    os.makedirs(OUT, exist_ok=True)
    st = {"val": None, "first": True, "last_t": None, "hashes": {}, "router_on": False, "router": {}}
    _manifest(s2, get_args(ctx))
    s2.PROBE["L"] = get_args(ctx).num_layers
    s2.PROBE["layers"] = {0, get_args(ctx).num_layers // 2, get_args(ctx).num_layers - 1}

    def add_nan_hooks(model):
        """NUMBUG_NANCHK=1 debug: full backward hooks on attention submodules; log non-finite grads (positions) and raise."""
        def mk(name):
            def hook(mod, gin, gout):
                for kind, ts in (("grad_output", gout), ("grad_input", gin)):
                    for i, t in enumerate(ts):
                        if t is None or not torch.is_tensor(t) or not t.is_floating_point():
                            continue
                        nf = ~torch.isfinite(t)
                        n = int(nf.sum())
                        if n:
                            idx = nf.nonzero()
                            lo, hi = idx.min(0).values.tolist(), idx.max(0).values.tolist()
                            msg = (f"{name} {type(mod).__name__} {kind}[{i}] {tuple(t.shape)} {t.dtype} non-finite {n} "
                                   f"(nan {int(torch.isnan(t).sum())}) index min {lo} max {hi} first {idx[:4].tolist()}")
                            log_rank_0("[numbug] NANHOOK " + msg)
                            dump_attn(name, mod, gin, gout, t, nf)
                            raise RuntimeError("numbug NANHOOK " + msg)
            return hook

        FWD = {}

        def fwd_hook(name):
            def h(mod, args, kwargs, out):
                FWD[name] = (args, kwargs, out)  # references only (already kept alive by autograd)
            return h

        def dump_attn(name, mod, gin, gout, t, nf):
            """slice every [s, b, ...] tensor of this module's fwd inputs / output and bwd grads to the bad batch element"""
            try:
                bi = nf.nonzero()[0].tolist()
                b = bi[1] if t.dim() >= 2 and t.shape[1] <= 16 else None
                d = {"module": name, "type": type(mod).__name__, "bad_index_first": bi, "batch": b}

                def sl(x):
                    if not torch.is_tensor(x):
                        return x
                    x = x.detach()
                    if b is not None and x.dim() >= 2 and x.shape[1] == t.shape[1]:
                        x = x[:, b]
                    return x.cpu().clone()
                cname = name.split(".self_attention")[0] + ".self_attention.core_attention"
                d["core_attention"] = cname
                a, kw, out = FWD.get(cname, ((), {}, None))
                d["fwd_args"] = [sl(x) for x in a]
                d["fwd_kwargs"] = {k: sl(v) for k, v in kw.items() if torch.is_tensor(v) or isinstance(v, (int, float, str, bool, type(None)))}
                d["fwd_out"] = [sl(x) for x in (out if isinstance(out, (tuple, list)) else [out])]
                d["grad_output"] = [sl(x) for x in gout]
                d["grad_input"] = [sl(x) for x in gin]
                d["params"] = {n: p.detach().cpu().clone() for n, p in mod.named_parameters()}
                d["iteration"] = int(st.get("it", -1))
                p = os.path.join(OUT, f"nan_dump_{name.replace('.', '_')}.pt")
                torch.save(d, p)
                log_rank_0(f"[numbug] NANHOOK dump -> {p} batch {b}")
            except Exception as e:  # noqa: BLE001
                log_rank_0(f"[numbug] NANHOOK dump failed: {e!r}")
        n = 0
        for chunk in model:
            for name, mod in chunk.named_modules():
                leaf = name.rsplit(".", 1)[-1]
                if leaf in ("core_attention", "linear_proj", "linear_qkv", "q_layernorm", "k_layernorm", "self_attention"):
                    mod.register_full_backward_hook(mk(name))
                    if leaf == "core_attention":
                        mod.register_forward_hook(fwd_hook(name), with_kwargs=True)
                    n += 1
        log_rank_0(f"[numbug] NANCHK backward hooks on {n} attention modules")

    def add_router_hooks(model):
        n = 0
        for chunk in model:
            for name, mod in chunk.named_modules():
                if type(mod).__name__.endswith("TopKRouter"):
                    m = re.search(r"layers\.(\d+)\.", name)
                    lay = int(m.group(1)) if m else name

                    def hook(mod, inp, out, lay=lay):
                        if st["router_on"]:
                            rmap = out[1]
                            st["router"][lay] = rmap.reshape(-1, rmap.shape[-1]).sum(0).to(torch.int64).tolist()

                    mod.register_forward_hook(hook)
                    n += 1
        log_rank_0(f"[numbug] router hooks on {n} routers")

    def aux_loss():
        try:
            from megatron.core.transformer.moe.moe_utils import get_moe_layer_wise_logging_tracker

            tr = get_moe_layer_wise_logging_tracker()
            v = tr.get("load_balancing_loss", {}).get("values")
            return None if v is None else [float(x) for x in v.float().tolist()]
        except Exception:  # noqa: BLE001
            return None

    def val_loss(fsf, model, config, n):
        args = get_args(ctx)
        if st["val"] is None:
            st["val"] = _val_tokens(FINAL_SEQS, args.seq_length)
        toks = st["val"][:n]
        mbs = args.eval_micro_batch_size
        it_save = s2._state["it"]
        s2.set_iteration(-1000000 - it_save)  # eval GEMMs get their own signs
        t0 = time.time()
        st["own_val"] = True
        try:
            res, _, _ = _orig_evaluate(fsf, _val_iter(toks, mbs), model, None, config, verbose=False,
                                       eval_iters=toks.shape[0] // args.eval_global_batch_size)
        finally:
            st["own_val"] = False
        s2._state["it"] = it_save
        v = res["lm loss"]
        v = float(v.item() if torch.is_tensor(v) else v)
        return v, time.time() - t0

    def snap(step, fsf, model, config):
        if not INSTR:
            return
        w = _wstats(model)
        st["w_nonfinite"] = sorted(k for k, v in w.items() if not (math.isfinite(v[0]) and math.isfinite(v[1])))
        with _wopen(os.path.join(OUT, "wstats.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "groups": w, "e5": _e5_groups(w)}) + "\n")
        if VAL_SEQS <= 0:
            return
        v, dt = val_loss(fsf, model, config, VAL_SEQS)
        with _wopen(os.path.join(OUT, "val.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "val_loss": v, "val_seqs": VAL_SEQS, "sec": dt}) + "\n")
        st["last_val"] = (v, dt)
        log_rank_0(f"[numbug] step {step} val_loss({VAL_SEQS}) {v:.5f} ({dt:.1f} s)")

    def train_step(fsf, data_iterator, model, optimizer, sched, config, fbf, *a, iteration=None, **kw):
        args = get_args(ctx)
        it = args.curr_iteration if iteration is None else iteration
        if st["first"]:
            st["first"] = False
            if hasattr(s2, "set_dp_rank"):  # numbug s3fuse: DP rank in the activation-side sign keys
                from megatron.core import parallel_state as _nb_ps

                s2.set_dp_rank(_nb_ps.get_data_parallel_rank())
                log_rank_0(f"[numbug] sign keys: DP rank {s2.DP_RANK[0]} (dpkey {getattr(s2, 'DPKEY', None)}), "
                           f"weight keys {'per step' if getattr(s2, 'WKEY_STEP', False) else 'per call'}")
            if INSTR:
                add_router_hooks(model)
            if hasattr(s2, "ATTN_EXPECT"):  # FP8 core attention census: the layers that must call the FP8 kernels
                s2.ATTN_EXPECT["layers"] = _attn_expect(model)
                log_rank_0(f"[numbug] FP8 attention census: {len(s2.ATTN_EXPECT['layers'])} layers expected "
                           f"{sorted(s2.ATTN_EXPECT['layers'].items())}")
            _e5_init = os.environ.get("E5_INIT_FROM", "")
            if _e5_init:
                # gate 2: load the GB300 step-0 weights (converted to this model's parameter names), then refresh
                # the optimizer's FP32 main params from them
                sd = torch.load(_e5_init, map_location="cpu", weights_only=True)
                seen, missing = set(), []
                with torch.no_grad():
                    for ch in model:
                        for n_, p_ in ch.named_parameters():
                            k_ = n_.replace("module.", "")
                            if re.search(r"\.weight\d+$", k_) and "experts" in k_:
                                continue  # Turbo grouped weight{i} views of .weights
                            if k_ not in sd:
                                missing.append(k_)
                                continue
                            t_ = sd[k_]
                            assert tuple(t_.shape) == tuple(p_.shape), (k_, tuple(t_.shape), tuple(p_.shape))
                            p_.data.copy_(t_.to(device=p_.device, dtype=p_.dtype))
                            seen.add(k_)
                extra = sorted(set(sd) - seen)
                assert not missing, f"E5_INIT_FROM: missing {missing}"
                assert not extra, f"E5_INIT_FROM: unused {extra}"
                optimizer.reload_model_params()
                log_rank_0(f"[numbug] E5_INIT_FROM {_e5_init}: loaded {len(seen)} tensors, reloaded main params")
            _e5_gd = os.environ.get("E5_GRAD_DUMP", "")
            if _e5_gd:
                # gate 2: per-tensor (DP-reduced, pre-clip) gradients of steps 1..E5_GRAD_DUMP_STEPS, rank 0
                _orig_step = optimizer.step
                _nsteps = int(os.environ.get("E5_GRAD_DUMP_STEPS", "2"))

                def _step_dump(*a_, **k_):
                    it_ = int(st.get("it", 0)) + 1
                    if it_ <= _nsteps and os.environ.get("RANK", "0") == "0":
                        g = {}
                        for ch in model:
                            for n_, p_ in ch.named_parameters():
                                k2 = n_.replace("module.", "")
                                if re.search(r"\.weight\d+$", k2) and "experts" in k2:
                                    continue
                                gg = getattr(p_, "main_grad", None)
                                gg = p_.grad if gg is None else gg
                                if gg is not None:
                                    g[k2] = gg.detach().float().cpu()
                        torch.save(g, f"{_e5_gd}_step{it_}.pt")
                        log_rank_0(f"[numbug] E5_GRAD_DUMP step {it_}: {len(g)} tensors -> {_e5_gd}_step{it_}.pt")
                    return _orig_step(*a_, **k_)

                optimizer.step = _step_dump
            if E5_GRAD_EVERY > 0 and INSTR:
                # grads.jsonl (E5 T4): step 1 and every E5_GRAD_EVERY steps (and the last), FP64 sum / sumsq / count /
                # nonfinite of the full-step gradient after the DP reduce and before clipping, per parameter group,
                # summed over the DP shards (all-reduce of the per-rank shard stats); written by rank 0. Read-only.
                import torch.distributed as _dist

                _inner, _gkeys = _e5_grad_pairs(model, optimizer)
                _gidx = {k: i for i, k in enumerate(_gkeys)}
                _dev = torch.device("cuda", torch.cuda.current_device())
                _gtot = sum(p_.numel() for ch in model for n_, p_ in ch.named_parameters()
                            if not (re.search(r"\.weight\d+$", n_) and "experts" in n_))

                def _gstep_on():
                    s_ = int(st.get("it", 0)) + 1
                    return s_ == 1 or s_ % E5_GRAD_EVERY == 0 or s_ == args.train_iters or _GW[0] <= s_ <= _GW[1] and _GW[0] > 0

                for _o, _pairs in _inner:
                    def _prep(*a_, _orig=_o.prepare_grads, _o=_o, _pairs=_pairs, **k_):
                        r_ = _orig(*a_, **k_)
                        if _gstep_on():
                            acc = torch.zeros((len(_gkeys), 4), dtype=torch.float64, device=_dev)
                            _e5_grad_local(_pairs, _gidx, acc)
                            _dist.all_reduce(acc, group=getattr(_o, "data_parallel_group", None))
                            st.setdefault("gacc", []).append(acc)
                        return r_

                    _o.prepare_grads = _prep
                _orig_gstep = optimizer.step

                def _gstep(*a_, **k_):
                    ret_ = _orig_gstep(*a_, **k_)
                    accs = st.pop("gacc", None)
                    if accs:
                        acc = torch.stack(accs).sum(0).cpu().tolist()
                        s_ = int(st.get("it", 0)) + 1
                        groups = {k: [acc[i][0], acc[i][1], int(acc[i][2])] for i, k in enumerate(_gkeys) if acc[i][2] > 0}
                        cnt = sum(v[2] for v in groups.values())
                        nonf = int(sum(r[3] for r in acc))
                        st["grad_nonfinite"] = (s_, nonf)
                        if cnt != _gtot:
                            log_rank_0(f"[numbug] WARNING grads step {s_}: element count {cnt} != model params {_gtot}")
                        with _wopen(os.path.join(OUT, "grads.jsonl"), "a") as f:
                            f.write(json.dumps({"step": s_, "count": cnt, "params": _gtot, "nonfinite": nonf,
                                                "groups": groups, "e5": _e5_groups(groups)}) + "\n")
                    return ret_

                optimizer.step = _gstep
                log_rank_0(f"[numbug] grads.jsonl every {E5_GRAD_EVERY} steps: {sum(len(p) for _, p in _inner)} shard "
                           f"tensors in {len(_inner)} inner optimizer(s), {len(_gkeys)} groups")
            if s2.NANCHK:
                add_nan_hooks(model)
            snap(it, fsf, model, config)
        s2.set_iteration(it)
        st["it"] = it
        s2.LOG["on"] = INSTR and it in LOG_ITERS
        s2.PROBE["on"] = INSTR and PROBE and (it % PROBE_EVERY == 0 or it == args.train_iters - 1)
        st["router_on"] = INSTR and (it % EVERY == 0 or it == args.train_iters - 1)
        st["router"] = {}
        th = None
        if INSTR and it == 0 and data_iterator is not None and hasattr(data_iterator, "iterable"):
            th = _E5HashIter(data_iterator.iterable)  # trainids.jsonl: step-1 global batch, pass-through hashing
            data_iterator.iterable = th
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            ret = orig(fsf, data_iterator, model, optimizer, sched, config, fbf, *a, iteration=iteration, **kw)
        except RuntimeError as e:
            if s2.NANCHK:  # debug: which parameters carry the non-finite gradients
                _np = 0
                for ch in (model if isinstance(model, list) else [model]):
                    for n, p in ch.named_parameters():
                        g = getattr(p, "main_grad", None)
                        g = p.grad if g is None else g
                        if g is not None and not bool(torch.isfinite(g).all()):
                            nf = ~torch.isfinite(g)
                            log_rank_0(f"[numbug] NANGRAD {n} {tuple(g.shape)} nonfinite {int(nf.sum())} "
                                       f"nan {int(torch.isnan(g).sum())} first {nf.nonzero()[:4].tolist()}")
                        _np += 1
                    # grad buffers incl. padding between params: map non-finite offsets to the nearest param range
                    for bi, buf in enumerate(list(getattr(ch, "buffers", [])) + list(getattr(ch, "expert_parallel_buffers", []))):
                        gd = buf.grad_data
                        bad = (~torch.isfinite(gd)).nonzero().flatten()
                        if bad.numel() == 0:
                            continue
                        names = {id(p): n for n, p in ch.named_parameters()}
                        rng = sorted((v[0], v[1], names.get(id(p), "?")) for p, v in buf.param_index_map.items())
                        offs = bad[:6].tolist() + bad[-3:].tolist()
                        where = []
                        for o in offs:
                            hit = [r for r in rng if r[0] <= o < r[1]]
                            prev = [r for r in rng if r[1] <= o]
                            where.append((o, hit[0][2] if hit else "PAD after " + (prev[-1][2] if prev else "start")))
                        log_rank_0(f"[numbug] NANBUF buffer {bi} numel {gd.numel()} nonfinite {bad.numel()} "
                                   f"range [{int(bad[0])}, {int(bad[-1])}] {where}")
                top = []
                for ch in (model if isinstance(model, list) else [model]):
                    for n, p in ch.named_parameters():
                        g = getattr(p, "main_grad", None)
                        g = p.grad if g is None else g
                        if g is not None and g.numel():
                            ga = g.float().abs()
                            mx = float(ga.max())
                            top.append((mx, n, tuple(g.shape), int(ga.argmax()), float(g.float().pow(2).sum())))
                top.sort(reverse=True)
                for t_ in top[:6]:
                    log_rank_0(f"[numbug] NANGRAD maxabs {t_[0]:.4g} {t_[1]} {t_[2]} argmax {t_[3]} sumsq {t_[4]:.4g}")
                if "gmax_prev" in st:
                    pit, pg = st["gmax_prev"]
                    log_rank_0(f"[numbug] NANGRAD prev step {pit} per-layer max|grad|: "
                               + " ".join(f"{k}={v:.3g}" for k, v in sorted(pg.items(), key=lambda x: -x[1])[:12]))
                cur = {}
                for t_ in top:
                    m_ = re.search(r"layers\.(\d+)\.", t_[1])
                    k_ = f"L{m_.group(1)}" if m_ else t_[1]
                    cur[k_] = max(cur.get(k_, 0.0), t_[0])
                log_rank_0(f"[numbug] NANGRAD this step {it} per-layer max|grad|: "
                           + " ".join(f"{k}={v:.3g}" for k, v in sorted(cur.items(), key=lambda x: -x[1])[:12]))
                log_rank_0(f"[numbug] NANGRAD scan done: {_np} params counted ({e!s:.80})")
            raise
        if s2.NANCHK:  # per-layer max |main_grad| history (1 step) for the failure report
            gm = {}
            for ch in (model if isinstance(model, list) else [model]):
                for n, p in ch.named_parameters():
                    g = getattr(p, "main_grad", None)
                    g = p.grad if g is None else g
                    if g is not None and g.numel():
                        m_ = re.search(r"layers\.(\d+)\.", n)
                        k_ = f"L{m_.group(1)}" if m_ else n
                        v_ = g.abs().max().float()
                        gm[k_] = torch.maximum(gm[k_], v_) if k_ in gm else v_
            st["gmax_prev"] = (it, {k: float(v) for k, v in gm.items()})
        torch.cuda.synchronize()
        ms = (time.time() - t0) * 1e3
        if th is not None:
            data_iterator.iterable = th.it
            import torch.distributed as _dist

            allh = [None] * _dist.get_world_size()
            _dist.all_gather_object(allh, th.h)
            flat = [h for r_ in allh for h in r_]
            with _wopen(os.path.join(OUT, "trainids.jsonl"), "a") as f:
                f.write(json.dumps({"step": it + 1, "n_samples": len(flat),
                                    "set_md5": hashlib.md5("".join(sorted(flat)).encode()).hexdigest(),
                                    "first_sample_md5": allh[0][0] if allh and allh[0] else None,
                                    "rank_order_md5": hashlib.md5("|".join("".join(r_) for r_ in allh).encode()).hexdigest()}) + "\n")
            log_rank_0(f"[numbug] trainids step {it + 1}: {len(flat)} samples")
        if s2.LOG["on"]:
            s2.LOG["on"] = False
            calls = s2.LOG["calls"]
            errs, summ = s2.check_step(calls, args.num_layers)
            _ga = int(os.environ.get("NUMBUG_GA", "1"))
            if _ga > 1:  # numbug s3fuse: k micro-batches per step -> every count exactly k x the 1-micro-batch count
                def _ga_ok(e_):
                    m_ = re.fullmatch(r".*: (\d+) calls, expected (\d+)", e_) or re.fullmatch(r"total (\d+) != (\d+)", e_)
                    return bool(m_) and int(m_.group(1)) == _ga * int(m_.group(2))
                summ["ga"] = _ga
                summ["ga_count_errs_accepted"] = [e_ for e_ in errs if _ga_ok(e_)]
                errs = [e_ for e_ in errs if not _ga_ok(e_)]
            prev = [h for v in st["hashes"].values() for h in v]
            cur = [c[x]["hash"] for c in calls if c.get("rows") for x in ("A", "B")]
            summ["hash_overlap_with_earlier_logged_iters"] = len(set(prev) & set(cur))
            if s2.DENSE_ROWS and summ["hash_overlap_with_earlier_logged_iters"] and not s2.FIXED_SIGNS:
                errs.append(f"sign vectors repeat across iterations: {summ['hash_overlap_with_earlier_logged_iters']}")
            if s2.DENSE_ROWS and summ["duplicate_hashes"]:
                errs.append(f"duplicate sign vectors within iteration {it}: {summ['duplicate_hashes']}")
            st["hashes"][it] = cur
            with _wopen(os.path.join(OUT, f"calls_it{it}.json"), "w") as f:
                json.dump({"iteration": it, "scheme": s2.SCHEME or "plain", "errors": errs, "summary": summ,
                           "calls": calls, "attn_calls": s2.LOG.get("attn", [])}, f, indent=0)
            log_rank_0(f"[numbug] call log iteration {it}: {summ} errors={errs}")
            if errs and s2.COUNT:
                raise RuntimeError(f"numbug coverage check failed at iteration {it}: {errs}")
        if s2.PROBE["on"]:
            s2.PROBE["on"] = False
            with _wopen(os.path.join(OUT, "probe.jsonl"), "a") as f:
                for r in s2.PROBE["out"]:
                    f.write(json.dumps(dict(iteration=it, **r)) + "\n")
            for r in s2.PROBE["out"]:
                if r.get("kind") == "attn":  # FP8 attention products (fp8_attn_probe)
                    if "error" in r:
                        log_rank_0(f"[numbug] probe it {it} L{r['layer']} attention ERROR {r['error']}")
                        continue
                    _k, _p = r["kernel"], r["plain_rerun"]
                    _kp = f" kappa {r['kappa']['bias']:.2e} (z {r['kappa']['z']:+.2f})" if "kappa" in r else ""
                    log_rank_0(f"[numbug] probe it {it} L{r['layer']} attn {r['gemm']} {r['type']} K={r['K']} "
                               f"{r['product_scheme']}({r['scheme']}) bias {_k['bias']:.3e} z {_k['z_tile']:+.2f} "
                               f"snr {_k['snr_db']:.1f} | plain bias {_p['bias']:.3e} z {_p['z_tile']:+.2f}{_kp} "
                               f"-> {r['verdict']} repro {'ok' if r['repro']['ok'] else r['repro']}")
                    continue
                log_rank_0(f"[numbug] probe it {it} L{r['layer']} {r['gemm']} {r['type']} K={r['K']} kernel({r['scheme']}) "
                           f"bias {r['kernel']['bias']:.3e} below {r['kernel']['below']:.3f} snr {r['kernel']['snr_db']:.1f} | "
                           f"plain bias {r['plain_rerun']['bias']:.3e}")
            s2.PROBE["out"] = []
        loss_dict, skipped, gnorm = ret[0], ret[1], ret[5]
        aux = aux_loss()
        if st["router_on"]:
            st["router_on"] = False
            with _wopen(os.path.join(OUT, "router.jsonl"), "a") as f:
                f.write(json.dumps({"step": it + 1, "tokens_per_expert": {str(k): v for k, v in sorted(
                    st["router"].items(), key=lambda x: str(x[0]).zfill(4))}, "aux_lb_per_layer": aux}) + "\n")
        loss = loss_dict.get("lm loss") if loss_dict else None
        loss = float(loss.item() if torch.is_tensor(loss) else loss) if loss is not None else None
        rec = {
            "step": it + 1,
            "lr": float(optimizer.param_groups[0]["lr"]) if hasattr(optimizer, "param_groups") else None,
            "loss": loss,
            "gnorm": float(gnorm) if gnorm is not None else None,
            "skipped": int(skipped),
            "ms": ms,
            "aux_lb": (sum(aux) / len(aux)) if aux else None,
        }
        for k, v in (loss_dict or {}).items():
            if k != "lm loss":
                rec[k] = float(v.item() if torch.is_tensor(v) else v)
        with _wopen(os.path.join(OUT, "steps.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        hc = st.setdefault("health", {"skipped": 0, "loss_nonfinite": 0, "gnorm_nonfinite": 0})
        hc["skipped"] += int(skipped)
        hc["loss_nonfinite"] += int(loss is not None and not math.isfinite(loss))
        hc["gnorm_nonfinite"] += int(gnorm is not None and not math.isfinite(float(gnorm)))
        if it == 1 or (it == 0 and args.train_iters == 1):
            with _wopen(os.path.join(OUT, "gemm_calls.json"), "w") as f:
                json.dump({"scheme": s2.SCHEME or "plain", "calls_in_iteration": s2._state["call"],
                           "counts": {repr(k): v for k, v in s2.counts.items()},
                           "total": sum(s2.counts.values())}, f, indent=1)
        step = it + 1
        if step % EVERY == 0 or step == args.train_iters:
            snap(step, fsf, model, config)
            # fp8health.jsonl (E5 T6): cumulative skipped / non-finite steps, non-finite gradient elements of the last
            # grads.jsonl step, weight groups with non-finite sums. MXFP8 amax / saturation: Primus-Turbo computes the
            # E8M0 block scales inside the quantize kernels and exposes no counter (none added: no new kernels) -> null.
            gs_, gn_ = st.get("grad_nonfinite", (None, None))
            with _wopen(os.path.join(OUT, "fp8health.jsonl"), "a") as f:
                f.write(json.dumps({"step": step, "steps_seen": step, **st["health"],
                                    "grad_nonfinite": gn_, "grad_nonfinite_step": gs_,
                                    "weight_nonfinite_groups": st.get("w_nonfinite", []),
                                    "fp8": (str(getattr(args, "fp8")) if getattr(args, "fp8", None) else None),
                                    "fp8_recipe": getattr(args, "fp8_recipe", None),
                                    "amax_saturation": None}) + "\n")
        if step == args.train_iters and FINAL_SEQS > 0:
            if VAL_SEQS == FINAL_SEQS:
                v, dt = st["last_val"]
            else:
                v, dt = val_loss(fsf, model, config, FINAL_SEQS)
            with _wopen(os.path.join(OUT, "final.json"), "w") as f:
                json.dump({"step": step, "val_loss": v, "val_seqs": FINAL_SEQS,
                           "val_tokens": FINAL_SEQS * args.seq_length, "sec": dt}, f)
            log_rank_0(f"[numbug] final val_loss({FINAL_SEQS}) {v:.5f}")
        return ret

    def evaluate(*a, **kw):
        if st.get("own_val"):
            return _orig_evaluate(*a, **kw)
        args = get_args(ctx)
        it_now = int(st.get("it", -1)) + 1
        it_save = s2._state["it"]
        s2.set_iteration(-2000000 - it_now)  # Megatron-eval GEMMs get their own S3 signs
        t0 = time.time()
        # valids.jsonl (E5 T2 pairing): md5 of the token ids of every validation sample of this eval. The iterator is
        # Megatron's RerunDataIterator; its underlying iterable is swapped for a hashing pass-through for this call only.
        di = a[1] if len(a) > 1 else kw.get("data_iterator")
        hi, holder = None, None
        if INSTR and di is not None and not isinstance(di, list):
            holder = di if hasattr(di, "iterable") else None
            if holder is not None:
                hi = _E5HashIter(holder.iterable)
                holder.iterable = hi
        try:
            ret = _orig_evaluate(*a, **kw)
        finally:
            s2._state["it"] = it_save
            if holder is not None:
                holder.iterable = hi.it
        if hi is not None:
            try:
                import torch.distributed as _dist

                allh = [None] * _dist.get_world_size()
                _dist.all_gather_object(allh, hi.h)
                flat = [h for r_ in allh for h in r_]
                rec_v = {"step": it_now, "n_samples": len(flat),
                         "set_md5": hashlib.md5("".join(sorted(flat)).encode()).hexdigest(),
                         "rank_order_md5": hashlib.md5("|".join("".join(r_) for r_ in allh).encode()).hexdigest(),
                         "first_sample_md5": allh[0][0] if allh and allh[0] else None,
                         "consumed_valid_samples": int(getattr(args, "consumed_valid_samples", -1))}
                with _wopen(os.path.join(OUT, "valids.jsonl"), "a") as f:
                    f.write(json.dumps(rec_v) + "\n")
                log_rank_0(f"[numbug] valids step {it_now}: {len(flat)} samples set_md5 {rec_v['set_md5']}")
            except Exception as e:  # noqa: BLE001
                log_rank_0(f"[numbug] valids record failed: {e!r}")
        try:
            v = ret[0].get("lm loss") if ret and ret[0] else None
            v = float(v.item() if torch.is_tensor(v) else v) if v is not None else None
            rec = {"step": it_now, "val_loss": v, "kind": "megatron", "eval_iters": args.eval_iters,
                   "val_seqs": args.eval_iters * args.global_batch_size,
                   "consumed_valid_samples": int(getattr(args, "consumed_valid_samples", -1)),
                   "sec": time.time() - t0}
            with _wopen(os.path.join(OUT, "val.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            log_rank_0(f"[numbug] megatron eval at step {it_now}: lm loss {v} ({rec['val_seqs']} seqs)")
        except Exception as e:  # noqa: BLE001
            log_rank_0(f"[numbug] megatron eval record failed: {e!r}")
        return ret

    mt.evaluate = evaluate
    mt.train_step = train_step
    log_rank_0(f"[numbug] hooked train_step; out={OUT} scheme={s2.SCHEME or 'plain'} seed={s2.SEED}")


@register_patch(
    "e5.adam_step0",
    backend="megatron",
    phase="before_train",
    description="E5: Adam param_group step = 1 before the first real step (HPE WarmupCallback), independent of NUMBUG_OUT",
    condition=lambda ctx: os.environ.get("E5_ADAM_STEP0", "0") == "1",
    priority=95,
)
def patch_e5_adam_step0(ctx: PatchContext):
    # HPE WarmupCallback: after 3 lr=0 / betas=(1,1) warmup steps it sets param_group["step"] = 1, and TE FusedAdam
    # increments before use: the first real update uses bias correction t = 2 (every step: t + 1).
    import megatron.training.training as mt

    orig = mt.train_step
    done = [False]

    def train_step(fsf, data_iterator, model, optimizer, *a, **kw):
        if not done[0]:
            done[0] = True
            n_g = 0
            groups = [g for o in getattr(optimizer, "chained_optimizers", [optimizer])
                      for g in (o.optimizer.param_groups if getattr(o, "optimizer", None) is not None else [])]
            steps = sorted({int(g["step"]) for g in groups if "step" in g})
            if steps and steps != [0]:  # resumed from a checkpoint: the saved step already carries the offset
                log_rank_0(f"[e5] E5_ADAM_STEP0: resumed optimizer, param_group steps {steps}: unchanged")
            else:
                for g in groups:
                    g["step"] = 1
                    n_g += 1
                log_rank_0(f"[e5] E5_ADAM_STEP0: param_group step = 1 in {n_g} groups")
        ret = orig(fsf, data_iterator, model, optimizer, *a, **kw)
        ll = os.environ.get("E5_LOSSLOG", "")
        if ll and os.environ.get("RANK", "0") == "0":  # minimal exact loss / grad-norm log (read-only check)
            loss = ret[0].get("lm loss") if ret[0] else None
            loss = float(loss.item() if torch.is_tensor(loss) else loss) if loss is not None else None
            with open(ll, "a") as f:
                f.write(json.dumps({"loss": loss, "gnorm": float(ret[5]) if ret[5] is not None else None}) + "\n")
        return ret

    mt.train_step = train_step
    log_rank_0("[e5] hooked train_step for E5_ADAM_STEP0")


@register_patch(
    "e5.portable_init",
    backend="megatron",
    phase="before_train",
    description="E5: overwrite the built model with the platform-independent portable init before the optimizer exists",
    condition=lambda ctx: os.environ.get("E5_PORTABLE_INIT", "0") == "1",
    priority=96,
)
def patch_e5_portable_init(ctx: PatchContext):
    # E5_PORTABLE_INIT=1: every parameter gets the values of portable_init.py (byte-identical copy of the module the
    # GB300 hook uses; numpy RandomState per canonical tensor, BF16 cast on the CPU). Hooked on get_megatron_optimizer,
    # i.e. after get_model (DDP-wrapped, Float16Module) and before the optimizer builds its FP32 main params.
    import importlib.util

    import megatron.training.training as mt

    assert not os.environ.get("E5_INIT_FROM", ""), "E5_PORTABLE_INIT and E5_INIT_FROM are exclusive"
    spec = importlib.util.spec_from_file_location("e5_portable_init", os.path.join(os.path.dirname(__file__), "portable_init.py"))
    pi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pi)
    orig = mt.get_megatron_optimizer
    done = [False]

    def get_megatron_optimizer(config, model_chunks, *a, **kw):
        if not done[0]:
            done[0] = True
            r = os.environ.get("RANK", "0")
            pi.apply_megatron(model_chunks, seed=int(os.environ.get("E5_PORTABLE_INIT_SEED", str(pi.SEED))),
                              log=lambda m: print(f"[rank {r}] {m}", flush=True))
        return orig(config, model_chunks, *a, **kw)

    orig_ts = mt.train_step
    checked = [False]

    def train_step(fsf, data_iterator, model, *a, **kw):
        if not checked[0]:  # step 0, before the first update: fail fast if the weights are not the portable init
            checked[0] = True
            assert done[0], "E5_PORTABLE_INIT=1 but get_megatron_optimizer was never called through the hook"
            r = os.environ.get("RANK", "0")
            pi.verify_fingerprint(model, seed=int(os.environ.get("E5_PORTABLE_INIT_SEED", str(pi.SEED))),
                                  log=lambda m: print(f"[rank {r}] {m}", flush=True), where="step 0")
        return orig_ts(fsf, data_iterator, model, *a, **kw)

    mt.get_megatron_optimizer = get_megatron_optimizer
    mt.train_step = train_step
    log_rank_0(f"[e5] hooked get_megatron_optimizer + train_step for E5_PORTABLE_INIT (portable_init sha256 {pi.module_sha256()[:16]})")
