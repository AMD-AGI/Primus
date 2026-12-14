# E5 read-only instrumentation wrapper for the HPE MLPerf v6.0 GPT-OSS-20B implementation (NeMo / Megatron-Bridge).
#
# Runs the unmodified /workspace/llm/pretrain.py as __main__, after inserting one extra callback (InstrCallback)
# at the front of the callback list that pretrain.py hands to megatron.bridge.training.pretrain.pretrain().
# The callback only READS state (config, params after the eval-time param sync, loss_dict, grad_norm, lr) and
# writes files on rank 0. It never changes params, grads, RNG, data order, or the training schedule.
#
# Outputs (INSTR_OUT, default /results/instr):
#   resolved_config.txt   full ConfigContainer + TransformerConfig + per-parameter table (shape, dtype, wd, lr mult)
#   steps.csv             step,lr,lm_loss,gnorm,ms            (every step)
#   val.csv               step,samples,val_loss               (every eval)
#   wstats.jsonl          per-group FP64 sum / sumsq / count of the BF16 weights, step 0 + every eval (512 steps) + end
#   final.json            target step (first eval <= INSTR_TARGET), final val, timings
# Equivalence mode (INSTR_EQUIV=1, used for the 2-layer BF16 run):
#   equiv/init_state.pt   full BF16 state dict at step 0 (before the warmup callback and before any update)
#   equiv/batches_rank{r}.pt  the first INSTR_EQUIV_STEPS global steps' microbatches as fed to the model
#   equiv/grads_rank{r}.pt    step-1 reduced (DP-averaged) gradient shards, before clipping, with param ranges
import dataclasses
import enum
import functools
import importlib
import json
import math
import os
import runpy
import sys
import time

import torch

OUT = os.environ.get("INSTR_OUT", "/results/instr")
TARGET = float(os.environ.get("INSTR_TARGET", "3.34"))
EQUIV = os.environ.get("INSTR_EQUIV", "0") == "1"
EQUIV_STEPS = int(os.environ.get("INSTR_EQUIV_STEPS", "2"))
W_EVERY = int(os.environ.get("INSTR_W_EVERY", "512"))
EXIT_STEP = int(os.environ.get("INSTR_EXIT_STEP", "0"))  # >0: exit cleanly at the end of this train step (equiv dumps)
STOP_AFTER = int(os.environ.get("INSTR_STOP_AFTER", "0"))  # >0: exit cleanly right after the eval at this step (pilot runs)


def rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _p(*a):
    if rank() == 0:
        print("[instr]", *a, flush=True)


# ----------------------------------------------------------------------------------------------- config dump
def _fmt(v):
    if isinstance(v, functools.partial):
        return f"partial({_fmt(v.func)}, args={v.args!r}, kw={ {k: _fmt(x) for k, x in v.keywords.items()} })"
    if callable(v) and hasattr(v, "__qualname__"):
        return f"<fn {getattr(v, '__module__', '?')}.{v.__qualname__}>"
    if isinstance(v, enum.Enum):
        return f"{type(v).__name__}.{v.name}"
    return repr(v)


def _flatten(obj, prefix, out, depth=0):
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type) and depth < 6:
        out.append((prefix + "__class__", f"{type(obj).__module__}.{type(obj).__qualname__}"))
        for f in dataclasses.fields(obj):
            try:
                v = getattr(obj, f.name)
            except Exception as e:  # noqa: BLE001
                v = f"<err {e}>"
            _flatten(v, f"{prefix}{f.name}.", out, depth + 1)
    else:
        out.append((prefix[:-1], _fmt(obj)))


def _group(name):
    n = name.replace("module.", "")
    if n.startswith("embedding."):
        return "emb"
    if n.startswith("output_layer."):
        return "out"
    if n.startswith("decoder.final_layernorm"):
        return "final_ln"
    if n.startswith("decoder.layers."):
        parts = n.split(".")
        li = int(parts[2])
        rest = ".".join(parts[3:])
        table = [
            ("self_attention.linear_qkv.layer_norm_weight", "attn_ln"),
            ("self_attention.linear_qkv.", "qkv"),
            ("self_attention.linear_proj.", "proj"),
            ("self_attention.q_layernorm", "q_ln"),
            ("self_attention.k_layernorm", "k_ln"),
            ("self_attention.core_attention", "sink"),
            ("input_layernorm", "attn_ln"),
            ("pre_mlp_layernorm", "mlp_ln"),
            ("mlp.router", "router"),
            ("mlp.experts.linear_fc1", "fc1"),
            ("mlp.experts.linear_fc2", "fc2"),
            ("mlp.experts.", "experts_other"),
        ]
        leaf = parts[-1]
        is_bias = leaf == "bias" or (leaf.startswith("bias") and leaf[4:].isdigit())  # bias, bias0..bias31 (experts)
        for pre, g in table:
            if rest.startswith(pre):
                if is_bias and g in ("qkv", "proj", "router", "fc1", "fc2"):
                    return f"L{li:02d}.{g}_bias"
                return f"L{li:02d}.{g}"
        return f"L{li:02d}.other:{rest}"
    return "other:" + n


def _named_params(model):
    for mm in model:
        for name, p in mm.named_parameters():
            yield name, p


def _opt_param_table(model, optimizer):
    """name -> dict(wd_mult, lr_mult, weight_decay, is_expert, opt_idx, group_idx) from the optimizer's model groups."""
    id2name = {id(p): n for n, p in _named_params(model)}
    rows = {}
    opts = getattr(optimizer, "chained_optimizers", [optimizer])
    for oi, opt in enumerate(opts):
        inner = getattr(opt, "optimizer", None)
        groups = getattr(inner, "param_groups", []) if inner is not None else []
        mgroups = []
        for attr in ("model_float16_groups", "model_fp32_groups"):
            mg = getattr(opt, attr, None)
            if mg:
                mgroups.append(mg)
        for gi, g in enumerate(groups):
            meta = {k: (v if isinstance(v, (int, float, bool, str)) or v is None else repr(v))
                    for k, v in g.items() if k not in ("params", "orig_group")}
            for mg in mgroups:
                if gi < len(mg):
                    for p in mg[gi]:
                        rows[id2name.get(id(p), f"<unnamed {id(p)}>")] = dict(opt_idx=oi, group_idx=gi, **meta)
    return rows


def dump_config(context):
    os.makedirs(OUT, exist_ok=True)
    cfg = context.state.cfg
    lines = []
    _flatten(cfg, "cfg.", lines)
    mcfg = context.model[0].config if hasattr(context.model[0], "config") else None
    if mcfg is None:
        from megatron.core.utils import get_model_config

        mcfg = get_model_config(context.model[0])
    lines2 = []
    _flatten(mcfg, "model_config.", lines2)
    ptab = _opt_param_table(context.model, context.optimizer)
    rope_lines = []
    try:
        from megatron.core.utils import unwrap_model

        gm = unwrap_model(context.model[0])
        rp = getattr(gm, "rotary_pos_emb", None)
        rope_lines.append(f"gpt_model.class = {type(gm).__module__}.{type(gm).__qualname__}")
        rope_lines.append(f"gpt_model.position_embedding_type = {getattr(gm, 'position_embedding_type', None)!r}")
        rope_lines.append(f"rotary_pos_emb.class = {type(rp).__module__}.{type(rp).__qualname__}")
        for k, v in sorted(vars(rp).items() if rp is not None else []):
            if k.startswith("_") and k not in ("_mscale",):
                continue
            if isinstance(v, torch.Tensor):
                v = f"tensor{tuple(v.shape)} {v.dtype} first={v.flatten()[:4].tolist()} last={v.flatten()[-4:].tolist()}"
            rope_lines.append(f"rotary_pos_emb.{k} = {v if isinstance(v, str) else _fmt(v)}")
        l0 = gm.decoder.layers[0]
        rope_lines.append(f"layer0.self_attention.class = {type(l0.self_attention).__qualname__}")
        rope_lines.append(f"layer0.core_attention.class = {type(l0.self_attention.core_attention).__qualname__}")
        for li, lay in enumerate(gm.decoder.layers):
            ca = lay.self_attention.core_attention
            rope_lines.append(f"layer{li}.window/sliding = " + repr({k: getattr(ca, k) for k in ("window_size", "softmax_type", "attn_mask_type") if hasattr(ca, k)}))
        rope_lines.append(f"layer0.mlp.class = {type(l0.mlp).__qualname__}; experts.class = {type(getattr(l0.mlp, 'experts', None)).__qualname__}; "
                          f"router.class = {type(getattr(l0.mlp, 'router', None)).__qualname__}; "
                          f"token_dispatcher.class = {type(getattr(l0.mlp, 'token_dispatcher', None)).__qualname__}")
        rope_lines.append("model repr:\n" + repr(gm))
    except Exception as e:  # noqa: BLE001
        rope_lines.append(f"<model introspection failed: {e!r}>")
    with open(os.path.join(OUT, "resolved_config.txt"), "w") as f:
        f.write("# E5 resolved config dump (rank 0, on_data_init_start: after model/optimizer build, before warmup)\n")
        f.write(f"# env MAX_STEPS={os.environ.get('MAX_STEPS')} OPT_LR_DECAY_STEPS={os.environ.get('OPT_LR_DECAY_STEPS')} "
                f"SEED={os.environ.get('SEED')} FP8={os.environ.get('FP8')} FP8_RECIPE={os.environ.get('FP8_RECIPE')} "
                f"FP8_HYBRID={os.environ.get('FP8_HYBRID')} GBS={os.environ.get('GLOBAL_BATCH_SIZE')} "
                f"MINIBS={os.environ.get('MINIBS')} MBS={os.environ.get('MICRO_BATCH_SIZE')} "
                f"EP={os.environ.get('EXPERT_PARALLEL')} USE_TE_OPS={os.environ.get('USE_TE_OPS')} "
                f"NVTE_CUTEDSL_FUSED_GROUPED_MLP={os.environ.get('NVTE_CUTEDSL_FUSED_GROUPED_MLP')} "
                f"MOE_EXPERT_RANK_CAPACITY_FACTOR={os.environ.get('MOE_EXPERT_RANK_CAPACITY_FACTOR')} "
                f"CUDA_GRAPH_IMPLEMENTATION={os.environ.get('CUDA_GRAPH_IMPLEMENTATION')} "
                f"CUDA_GRAPH_SCOPE={os.environ.get('CUDA_GRAPH_SCOPE')} TARGET_LOG_PPL={os.environ.get('TARGET_LOG_PPL')}\n")
        f.write("\n## ConfigContainer (state.cfg)\n")
        for k, v in lines:
            f.write(f"{k} = {v}\n")
        f.write("\n## TransformerConfig of the built model (model[0].config)\n")
        for k, v in lines2:
            f.write(f"{k} = {v}\n")
        f.write("\n## Instantiated model (rotary embedding, attention, MoE classes)\n")
        for l in rope_lines:
            f.write(l + "\n")
        f.write("\n## Parameters: name | shape | dtype | numel | requires_grad | allreduce(dense) | group | optimizer group meta\n")
        tot = 0
        for n, p in _named_params(context.model):
            tot += p.numel()
            f.write(f"{n} | {tuple(p.shape)} | {p.dtype} | {p.numel()} | {p.requires_grad} | "
                    f"{getattr(p, 'allreduce', True)} | {_group(n)} | {json.dumps(ptab.get(n, {}), sort_keys=True)}\n")
        f.write(f"# total params (rank 0 local) = {tot}\n")
        f.write("\n## Optimizer param_groups (inner optimizers, without params)\n")
        for oi, opt in enumerate(getattr(context.optimizer, "chained_optimizers", [context.optimizer])):
            f.write(f"optimizer[{oi}] = {type(opt).__module__}.{type(opt).__qualname__} inner="
                    f"{type(getattr(opt, 'optimizer', None)).__module__}.{type(getattr(opt, 'optimizer', None)).__qualname__}\n")
            inner = getattr(opt, "optimizer", None)
            for gi, g in enumerate(getattr(inner, "param_groups", [])):
                meta = {k: repr(v) for k, v in g.items() if k not in ("params", "orig_group")}
                f.write(f"  group[{gi}] n_params={len(g['params'])} {meta}\n")
        sch = context.scheduler
        if sch is not None:
            f.write("\n## Scheduler\n")
            for k, v in sorted(vars(sch).items()):
                if k != "optimizer":
                    f.write(f"scheduler.{k} = {_fmt(v)}\n")
    _p("resolved config written to", os.path.join(OUT, "resolved_config.txt"))


# ----------------------------------------------------------------------------------------------- weight stats
@torch.no_grad()
def _sums(p):
    s = torch.zeros((), dtype=torch.float64, device=p.device)
    ss = torch.zeros((), dtype=torch.float64, device=p.device)
    for c in p.detach().reshape(-1).split(1 << 26):
        d = c.double()
        s += d.sum()
        ss += (d * d).sum()
    return s, ss


@torch.no_grad()
def weight_stats(model, step):
    # EP1 / TP1 / PP1: every rank holds every parameter; called only when params are fully synced
    # (step 0 before training, and in on_eval_start after train.py's forced param all-gather).
    if rank() != 0:
        return None
    groups = {}
    for name, p in _named_params(model):
        g = _group(name)
        is_exp = not getattr(p, "allreduce", True)
        s, ss = _sums(p)
        v = torch.stack([s, ss, torch.tensor(float(p.numel()), dtype=torch.float64, device=s.device)])
        key = (g, is_exp)
        groups[key] = groups.get(key, 0) + v
    keys = sorted(groups)
    stats = torch.stack([groups[k] for k in keys]).tolist()
    rec = {"step": step, "groups": {}}
    for (g, e), v in zip(keys, stats):
        rec["groups"][g] = {"sum": v[0], "sumsq": v[1], "count": int(v[2]), "expert": bool(e)}
    with open(os.path.join(OUT, "wstats.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def _total_fp64(model):
    t = torch.zeros(2, dtype=torch.float64, device="cuda")
    for _, p in _named_params(model):
        s, ss = _sums(p)
        t[0] += s
        t[1] += ss
    return t


# ----------------------------------------------------------------------------------------------- equivalence dumps
_EQ = {"data_on": False, "data": [], "grad_on": False, "grads": {}, "step": 0, "id2name": {}}


import instr_extra as X  # noqa: E402  (grads.jsonl, fp8health.jsonl, valids.jsonl, probe.jsonl)


def _equiv_grads(opt):
    """INSTR_EQUIV: step-1 reduced (DP-averaged) gradient shards, before clipping, with param ranges."""
    if not _EQ["grad_on"]:
        return
    pairs = [(opt.model_float16_groups, opt.shard_fp32_from_float16_groups), (opt.model_fp32_groups, opt.shard_fp32_groups)]
    for mgs, sgs in pairs:
        for mg, sg in zip(mgs, sgs):
            for mp, sp in zip(mg, sg):
                r = opt._get_model_param_range_map(mp)["param"]
                name = _EQ["id2name"].get(id(mp), f"<unnamed {id(mp)}>")
                g = sp.grad
                _EQ["grads"][name] = {"start": int(r.start), "end": int(r.end), "shape": tuple(mp.shape),
                                      "grad_fp32": None if g is None else g.detach().float().cpu()}


# ----------------------------------------------------------------------------------------------- callback
from megatron.bridge.training.callbacks import Callback  # noqa: E402


class InstrCallback(Callback):
    def __init__(self):
        self.started = False
        self.t_last = None
        self.lr = float("nan")
        self.meta = {}
        self.w0 = None
        self.train_iters = None
        self.gbs = None

    def on_data_init_start(self, context):
        os.makedirs(OUT, exist_ok=True)
        if rank() == 0:
            dump_config(context)
            for fn, hdr in (("steps.csv", "step,lr,lm_loss,gnorm,ms"), ("val.csv", "step,samples,val_loss")):
                with open(os.path.join(OUT, fn), "w") as f:
                    f.write(hdr + "\n")
            open(os.path.join(OUT, "wstats.jsonl"), "w").close()
        self.train_iters = context.state.cfg.train.train_iters
        self.gbs = context.state.cfg.train.global_batch_size
        weight_stats(context.model, 0)
        self.w0 = _total_fp64(context.model)
        # DP replicas must start identical: compare the FP64 totals across ranks
        allt = [torch.zeros_like(self.w0) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(allt, self.w0)
        same = all(torch.equal(allt[0], t) for t in allt)
        _p(f"step-0 weight totals identical across ranks: {same}  (sum={self.w0[0].item():.10e} sumsq={self.w0[1].item():.10e})")
        self.meta["init_identical_across_ranks"] = bool(same)
        self.fp8 = context.state.cfg.mixed_precision.fp8 is not None
        self.mbs = context.state.cfg.train.micro_batch_size
        X.ST["train_iters"] = self.train_iters
        X.setup_groups(context.model, _group)
        if rank() == 0:
            for fn in ("grads.jsonl", "fp8health.jsonl", "valids.jsonl", "probe.jsonl", "trainids.jsonl"):
                open(os.path.join(OUT, fn), "w").close()
        if self.fp8:
            X.install_probe(context.model, int(context.state.cfg.model.num_layers))
        if EQUIV:
            _EQ["id2name"] = {id(p): n for n, p in _named_params(context.model)}
            os.makedirs(os.path.join(OUT, "equiv"), exist_ok=True)
            if rank() == 0:
                sd = {n: p.detach().to(torch.bfloat16).cpu().clone() for n, p in _named_params(context.model)}
                torch.save(sd, os.path.join(OUT, "equiv", "init_state.pt"))
                with open(os.path.join(OUT, "equiv", "init_state_shapes.json"), "w") as f:
                    json.dump({n: [list(t.shape), str(t.dtype)] for n, t in sd.items()}, f, indent=0)
                _p(f"equiv: saved init_state.pt ({len(sd)} tensors)")
                del sd

    def on_train_start(self, context):
        self.started = True
        w = _total_fp64(context.model)
        same = bool(torch.equal(w, self.w0))
        self.meta["weights_unchanged_by_warmup"] = same
        _p(f"weights after warmup callback identical to step-0 weights: {same}")
        steps = []
        for opt in getattr(context.optimizer, "chained_optimizers", [context.optimizer]):
            inner = getattr(opt, "optimizer", None)
            for g in getattr(inner, "param_groups", []):
                steps.append(repr(g.get("step", None)))
            st = getattr(inner, "state", {})
            for i, (k, v) in enumerate(st.items()):
                if i == 0 and isinstance(v, dict):
                    steps.append("state0:" + repr({kk: (vv.item() if isinstance(vv, torch.Tensor) and vv.numel() == 1 else
                                                         (float(vv.abs().max()) if isinstance(vv, torch.Tensor) else vv))
                                                   for kk, vv in v.items()}))
        self.meta["optimizer_step_after_warmup"] = steps
        _p("optimizer group 'step' after warmup:", steps)
        if EQUIV:
            X.EQB["on"] = True
        X.ST["started"] = True
        self.meta["t0"] = time.time()
        self.t_last = time.time()

    def on_train_step_start(self, context):
        step = context.state.train_state.step + 1
        X.ST["step"] = step
        X.EQB["mb"] = 0
        X.probe_step_start(step, self.fp8)
        if EQUIV:
            _EQ["step"] = step
            _EQ["grad_on"] = step == 1
        lrs = [g["lr"] for g in context.optimizer.param_groups if len(g.get("params", [1])) > 0]
        self.lr = float(lrs[0]) if lrs else float("nan")

    def on_train_step_end(self, context):
        t_in = time.time()
        step = context.state.train_state.step + 1  # train.py increments after this callback
        ld = context.loss_dict or {}
        lm = ld.get("lm loss")
        lm = float(lm.item()) if isinstance(lm, torch.Tensor) else float("nan") if lm is None else float(lm)
        gn = context.grad_norm
        gn = float(gn) if gn is not None else float("nan")
        ms = (t_in - self.t_last) * 1e3
        if rank() == 0:
            with open(os.path.join(OUT, "steps.csv"), "a") as f:
                f.write(f"{step},{self.lr:.9e},{lm:.9g},{gn:.9g},{ms:.1f}\n")
            if not math.isfinite(lm) or not math.isfinite(gn):
                print(f"[instr] NONFINITE at step {step}: loss={lm} gnorm={gn}", flush=True)
        X.note_step(lm, gn)
        X.probe_step_end(step)
        X.trainids_end(step, self.mbs)
        if step <= 2:
            info = []
            for opt in getattr(context.optimizer, "chained_optimizers", [context.optimizer]):
                inner = getattr(opt, "optimizer", None)
                info.append(f"{type(inner).__qualname__}: group steps=" + repr([g.get("step", None) for g in getattr(inner, "param_groups", [])]))
                st = getattr(inner, "state", {})
                for i, (k, v) in enumerate(st.items()):
                    if i == 0 and isinstance(v, dict):
                        info.append("state0 keys/step=" + repr({kk: (vv.item() if isinstance(vv, torch.Tensor) and vv.numel() == 1 else str(type(vv).__name__)) for kk, vv in v.items()}))
            self.meta[f"optimizer_step_after_real_step{step}"] = info
            _p(f"after real step {step}: optimizer", info)
        if EQUIV:
            if step == 1:
                _EQ["grad_on"] = False
                torch.save(_EQ["grads"], os.path.join(OUT, "equiv", f"grads_rank{rank()}.pt"))
                _EQ["grads"] = {}
            if step == EQUIV_STEPS:
                X.EQB["on"] = False
                torch.save(X.EQB["data"], os.path.join(OUT, "equiv", f"batches_rank{rank()}.pt"))
                X.EQB["data"] = []
                torch.distributed.barrier()
                _p("equiv: saved batches/grads; equiv dumps complete")
        self.t_last = time.time()
        if EXIT_STEP > 0 and step >= EXIT_STEP:
            self.meta["exited_at_step"] = step
            self._write_final(step)
            _p(f"INSTR_EXIT_STEP={EXIT_STEP}: exiting after train step {step}")
            torch.distributed.barrier()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)

    def on_eval_start(self, context):
        if not self.started:
            return
        step = context.state.train_state.step
        X.valids_start(step)
        if step % W_EVERY == 0 or step == self.train_iters:
            weight_stats(context.model, step)

    def on_eval_end(self, context):
        if not self.started:
            return
        step = context.state.train_state.step
        v = context.total_loss_dict["lm loss"]
        v = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
        if rank() == 0:
            with open(os.path.join(OUT, "val.csv"), "a") as f:
                f.write(f"{step},{step * self.gbs},{v:.9g}\n")
            print(f"[instr] step {step} val_loss {v:.6f} consumed_valid_samples {context.state.train_state.consumed_valid_samples}", flush=True)
        X.valids_end(step, self.mbs)
        if step % W_EVERY == 0 or step == self.train_iters:
            X.write_health(step)
        if v <= TARGET and "target_step" not in self.meta:
            self.meta.update({"target": TARGET, "target_step": step, "target_samples": step * self.gbs, "target_val": v})
            _p(f"TARGET {TARGET} reached at step {step} (val {v:.6f})")
        self.meta["last_eval_step"] = step
        self.meta["last_val"] = v
        self._write_final(step)
        self.t_last = time.time()
        if STOP_AFTER > 0 and step >= STOP_AFTER:
            self.meta["stopped_after_eval_step"] = step
            self._write_final(step)
            _p(f"INSTR_STOP_AFTER={STOP_AFTER}: stopping after the step-{step} eval")
            torch.distributed.barrier()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)

    def _write_final(self, step):
        if rank() == 0:
            m = dict(self.meta)
            m.update({"steps_done": step, "train_iters": self.train_iters, "gbs": self.gbs,
                      "elapsed_s": time.time() - m.get("t0", time.time())})
            with open(os.path.join(OUT, "final.json"), "w") as f:
                json.dump(m, f, indent=1)

    def on_train_end(self, context):
        self._write_final(context.state.train_state.step)
        _p("train end")


# ----------------------------------------------------------------------------------------------- launch
X.install_grad_hook(extra_prepare=_equiv_grads if EQUIV else None)
X.install_stash_counter()
X.install_batch_hook()
X.install_val_sequential()

_MBP = importlib.import_module("megatron.bridge.training.pretrain")
_orig_pretrain = _MBP.pretrain


def _pretrain(config, forward_step_func, *a, callbacks=None, **kw):
    # BF16 arm (FP8=False): HPE pretrain.py hard-codes moe_router_padding_for_quantization=True, which Megatron rejects
    # without fp8/fp4 ("fp8/fp4 must be specified ..."). Padding only adds zero rows per expert for the quantized GEMM.
    if config.mixed_precision.fp8 is None and config.mixed_precision.fp4 is None and config.model.moe_router_padding_for_quantization:
        config.model.moe_router_padding_for_quantization = False
        _p("BF16 arm: moe_router_padding_for_quantization True -> False (required by Megatron without fp8/fp4)")
    callbacks = [InstrCallback()] + list(callbacks or [])
    return _orig_pretrain(config, forward_step_func, *a, callbacks=callbacks, **kw)


_MBP.pretrain = _pretrain

if __name__ == "__main__":
    target = os.environ.get("INSTR_PRETRAIN", "/workspace/llm/pretrain.py")
    sys.argv[0] = target
    sys.path.insert(0, os.path.dirname(target))
    runpy.run_path(target, run_name="__main__")
