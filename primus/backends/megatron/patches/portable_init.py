"""E5 portable initial weights for GPT-OSS-20B (Megatron-Bridge on GB300, Primus/Megatron on MI455X).

Both stacks import this one file (byte-identical copies; the hook logs its sha256) and call apply_megatron(model_chunks)
after the model is built and before the optimizer is created (the optimizer's FP32 main params are then copies of
these values). Enabled by E5_PORTABLE_INIT=1 in each stack's hook; with it unset nothing here runs.

Values come only from numpy.random.RandomState (legacy MT19937 + polar Box-Muller, stream frozen by numpy's
compatibility policy): float64 standard_normal * std -> float32 (IEEE round-to-nearest-even) -> BF16 (round-to-nearest-
even on the bit pattern) on the CPU, then copied to the device. No torch / CUDA / HIP RNG.

One RandomState per canonical tensor, seed = first 4 bytes (little-endian) of sha256("<seed>|<canonical name>").
Canonical tensors are layout-free logical tensors, so sharding and storage layout cannot change the values:
  embedding.weight (V, H)  output.weight (V, H)               N(0, 0.02)
  L<l>.qkv.weight (QKV, H)  L<l>.router.weight (E, H)  L<l>.router.bias (E,)    N(0, 0.02)
  L<l>.proj.weight (H, A)                                      N(0, 0.02 / sqrt(2 * num_layers))
  L<l>.E<e>.fc1.gate (F, H)  L<l>.E<e>.fc1.linear (F, H)      N(0, 0.02)          (global expert index e)
  L<l>.E<e>.fc2.weight (H, F)                                  N(0, 0.02 / sqrt(2 * num_layers))
  every linear bias (qkv, proj, fc1, fc2) and the attention sinks: zeros; every RMSNorm weight: ones
fc1 storage = concat(gate, linear) along dim 0, then GLU-interleaved in blocks of moe_mlp_glu_interleave_size if the
stack's config sets it (GB300: 32, Megatron-Bridge _interleave_glu_tensor layout); MI455X keeps the halves contiguous.
qkv keeps Megatron's per-query-group row order, which both stacks share, so the stored tensor is the canonical one.
Requires TP = 1 and PP = 1 (layer indices in parameter names are global); any EP size (local expert i on EP rank r is
global expert r * num_local + i).

CLI (CPU only): python portable_init.py check --gb-config gb300/resolved_config.txt --mi-wstats <mi wstats.jsonl>
"""
import hashlib
import math
import os
import re
import sys
import time

SEED = 121
STD = 0.02
VERSION = "e5-portable-init-v1"
CHUNK = 1 << 24  # elements per RandomState draw (the stream is the same as one large draw)

_STRIP = re.compile(r"^(module\.)+")
_LAYER = re.compile(r"^decoder\.layers\.(\d+)\.(.+)$")
# (regex on the per-layer remainder, role, kind)   kind: normal | proj | zeros | ones | fc1 | fc2 | fc_bias
_LAYER_RULES = [
    (r"self_attention\.core_attention\.(sinks|softmax_offset)", "sinks", "zeros"),
    (r"self_attention\.linear_qkv\.(layer_norm_weight|layernorm\.weight)", "norms", "ones"),
    (r"pre_mlp_layernorm\.weight", "norms", "ones"),
    (r"self_attention\.linear_qkv\.(linear\.)?weight", "qkv", "normal"),
    (r"self_attention\.linear_qkv\.(linear\.)?bias", "qkv_bias", "zeros"),
    (r"self_attention\.linear_proj\.weight", "proj", "proj"),
    (r"self_attention\.linear_proj\.bias", "proj_bias", "zeros"),
    (r"mlp\.router\.weight", "router", "normal"),
    (r"mlp\.router\.bias", "router_bias", "normal"),
    (r"mlp\.experts\.linear_fc1\.weights?(\d*)", "fc1", "fc1"),
    (r"mlp\.experts\.linear_fc1\.bias(\d*)", "fc1_bias", "zeros"),
    (r"mlp\.experts\.linear_fc2\.weights?(\d*)", "fc2", "fc2"),
    (r"mlp\.experts\.linear_fc2\.bias(\d*)", "fc2_bias", "zeros"),
]
_LAYER_RULES = [(re.compile(rx + "$"), role, kind) for rx, role, kind in _LAYER_RULES]
_TOP_RULES = {
    "embedding.word_embeddings.weight": ("embedding", "normal", "embedding.weight"),
    "output_layer.weight": ("output", "normal", "output.weight"),
    "decoder.final_layernorm.weight": ("final_norm", "ones", None),
}
_TAGS = {"qkv": "qkv.weight", "proj": "proj.weight", "router": "router.weight", "router_bias": "router.bias"}


def canon_seed(seed, cname):
    return int.from_bytes(hashlib.sha256(f"{seed}|{cname}".encode()).digest()[:4], "little")


def module_sha256():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------- plan
class Block:
    """One generated sub-tensor of a parameter: the whole parameter (index None) or expert slot `index` of a stacked one.
    pieces = [(canonical name, numel)] concatenated in this order (fc1: gate then linear), then GLU-interleaved."""
    __slots__ = ("index", "shape", "pieces", "std", "interleave")

    def __init__(self, index, shape, pieces, std, interleave=None):
        self.index, self.shape, self.pieces, self.std, self.interleave = index, tuple(shape), pieces, std, interleave


class Plan:
    __slots__ = ("name", "shape", "role", "layer", "kind", "blocks")

    def __init__(self, name, shape, role, layer, kind, blocks=()):
        self.name, self.shape, self.role, self.layer, self.kind, self.blocks = name, tuple(shape), role, layer, kind, list(blocks)


def _numel(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


def plan_param(name, shape, *, num_layers, glu_interleave=None, ep_rank=0, num_local_experts=None):
    """Map one stored parameter (any stack's name and shape) to its role and canonical pieces. Raises on unknown names."""
    n = _STRIP.sub("", name)
    shape = tuple(int(s) for s in shape)
    std_out = STD / math.sqrt(2.0 * num_layers)
    if n in _TOP_RULES:
        role, kind, cname = _TOP_RULES[n]
        blocks = [Block(None, shape, [(cname, _numel(shape))], STD)] if kind == "normal" else []
        return Plan(n, shape, role, -1, kind, blocks)
    m = _LAYER.match(n)
    if not m:
        raise KeyError(f"portable_init: unmapped parameter {name!r} {shape}")
    layer, rest = int(m.group(1)), m.group(2)
    for rx, role, kind in _LAYER_RULES:
        mm = rx.match(rest)
        if not mm:
            continue
        if kind in ("zeros", "ones"):
            return Plan(n, shape, role, layer, kind)
        if kind in ("normal", "proj"):
            cname = f"L{layer}.{_TAGS[role]}"
            return Plan(n, shape, role, layer, kind, [Block(None, shape, [(cname, _numel(shape))], STD if kind == "normal" else std_out)])
        # expert weights: per-expert weight<i> (shape (out, in)) or stacked weights (shape (num_local, out, in))
        idx = mm.group(1)
        assert num_local_experts, "portable_init: expert weights need num_local_experts"
        if idx == "":
            assert len(shape) == 3 and shape[0] == num_local_experts, (name, shape, num_local_experts)
            slots = [(i, shape[1:]) for i in range(num_local_experts)]
        else:
            assert len(shape) == 2 and int(idx) < num_local_experts, (name, shape, num_local_experts)
            slots = [(None, shape)]
        blocks = []
        for i, bshape in slots:
            e = ep_rank * num_local_experts + (int(idx) if i is None else i)
            if kind == "fc1":
                assert bshape[0] % 2 == 0, (name, shape)
                half = bshape[0] // 2 * bshape[1]
                if glu_interleave:
                    assert (bshape[0] // 2) % glu_interleave == 0, (name, shape, glu_interleave)
                blocks.append(Block(i, bshape, [(f"L{layer}.E{e}.fc1.gate", half), (f"L{layer}.E{e}.fc1.linear", half)],
                                    STD, glu_interleave or None))
            else:
                blocks.append(Block(i, bshape, [(f"L{layer}.E{e}.fc2.weight", _numel(bshape))], std_out))
        return Plan(n, shape, role, layer, kind, blocks)
    raise KeyError(f"portable_init: unmapped parameter {name!r} {shape}")


def glu_interleave_rows(rows, k):
    """Row order of the interleaved storage: storage row j holds canonical row perm[j]. Same as Megatron-Bridge
    _interleave_glu_tensor: canonical [W_all, V_all] (dim 0) -> [W0:k, V0:k, Wk:2k, Vk:2k, ...]."""
    half = rows // 2
    return [h * half + b * k + r for b in range(half // k) for h in (0, 1) for r in range(k)]


# ---------------------------------------------------------------------------------------------------------- generation
def _bf16_bits(x64):
    """float64 -> float32 (IEEE RNE) -> BF16 bits (RNE on the bit pattern; no NaN/Inf can occur here). uint16 array."""
    import numpy as np
    u = x64.astype(np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def block_values(block, dtype="bf16", seed=SEED, digests=None):
    """Storage-layout values of one block as a numpy array: uint16 BF16 bits (dtype 'bf16') or float32 ('fp32').
    digests (dict): filled with canonical name -> sha256 of that canonical tensor's bytes (canonical row-major order)."""
    import numpy as np
    out = np.empty(_numel(block.shape), dtype=np.uint16 if dtype == "bf16" else np.float32)
    o = 0
    for cname, n in block.pieces:
        rs = np.random.RandomState(canon_seed(seed, cname))
        done = 0
        while done < n:
            c = min(CHUNK, n - done)
            x = rs.standard_normal(c) * block.std
            out[o + done:o + done + c] = _bf16_bits(x) if dtype == "bf16" else x.astype(np.float32)
            done += c
        if digests is not None:
            digests[cname] = hashlib.sha256(out[o:o + n].astype(out.dtype.newbyteorder("<")).tobytes()).hexdigest()
        o += n
    out = out.reshape(block.shape)
    if block.interleave:
        k = block.interleave
        rows = block.shape[0]
        # == Megatron-Bridge _interleave_glu_tensor: reshape(2, rows/(2k), k, ...) -> transpose(0, 1)
        out = np.ascontiguousarray(out.reshape(2, rows // (2 * k), k, *block.shape[1:]).swapaxes(0, 1)).reshape(block.shape)
    return out


def combined_digest(digests):
    """One hex string over every canonical tensor digest (sorted by canonical name): equal on every rank and stack
    iff every generated canonical tensor is bit-identical."""
    h = hashlib.sha256()
    for k in sorted(digests):
        h.update(f"{k}={digests[k]};".encode())
    return h.hexdigest()


def bf16_to_f64(bits):
    import numpy as np
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


# ------------------------------------------------------------------------------------- pure-Python reference generator
def py_standard_normal(seed32, n):
    """numpy.random.RandomState(seed32).standard_normal(n)[:n] without numpy: MT19937 init_genrand (numpy mt19937_seed)
    + legacy polar Box-Muller (legacy_gauss), on Python's own MT19937 via setstate. Used for the fail-fast fingerprint."""
    import random
    key = [seed32 & 0xFFFFFFFF]
    for i in range(1, 624):
        k = key[-1]
        key.append((1812433253 * (k ^ (k >> 30)) + i) & 0xFFFFFFFF)
    r = random.Random()
    r.setstate((3, tuple(key) + (624,), None))
    rnd = r.random  # genrand_res53 == numpy legacy_double
    out = []
    while len(out) < n:
        while True:
            x1 = 2.0 * rnd() - 1.0
            x2 = 2.0 * rnd() - 1.0
            r2 = x1 * x1 + x2 * x2
            if r2 < 1.0 and r2 != 0.0:
                break
        f = math.sqrt(-2.0 * math.log(r2) / r2)
        out.append(f * x2)
        out.append(f * x1)
    return out[:n]


def py_bf16_bits(x):
    import struct
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def py_bf16_value(b):
    import struct
    return struct.unpack("<f", struct.pack("<I", b << 16))[0]


def fingerprint_spec(num_layers, num_experts=32):
    """(canonical name, leading canonical rows or None = whole tensor). Covers every random role (and both fc1 halves,
    so the GLU layout is checked) at both std values, first and last layer, last expert."""
    L, E = num_layers - 1, num_experts - 1
    return [("L0.router.bias", None), ("L0.router.weight", None), ("embedding.weight", 8), ("output.weight", 8),
            ("L0.qkv.weight", 8), (f"L{L}.proj.weight", 8), ("L0.E0.fc1.gate", 32), ("L0.E0.fc1.linear", 32),
            (f"L{L}.E{E}.fc1.linear", 32), (f"L{L}.E{E}.fc2.weight", 8)]


def fingerprint_expected(num_layers, row_len, seed=SEED, num_experts=32):
    """cname -> (bf16 bit list in canonical order, exact fsum, exact fsum of squares, count), pure Python.
    row_len: cname -> canonical row length (None rows = whole tensor; then row_len is the numel)."""
    std_out = STD / math.sqrt(2.0 * num_layers)
    out = {}
    for cname, rows in fingerprint_spec(num_layers, num_experts):
        std = std_out if cname.endswith(("proj.weight", "fc2.weight")) else STD
        n = row_len[cname] * (rows or 1)
        bits = [py_bf16_bits(v * std) for v in py_standard_normal(canon_seed(seed, cname), n)]
        vals = [py_bf16_value(b) for b in bits]
        out[cname] = (bits, math.fsum(vals), math.fsum(v * v for v in vals), n)
    return out


# Expected fingerprints (exact fsum, exact fsum of squares, count), computed on the CPU by the pure-Python reference
# (python3 portable_init.py fingerprint). Keyed by num_layers.
EXPECTED = {
    2: {
        'L0.router.bias': (-0.16179275512695312, 0.010296008040313609, 32),
        'L0.router.weight': (-4.324529064819217, 36.88926063408204, 92160),
        'embedding.weight': (-3.849938230589032, 9.321999555055436, 23040),
        'output.weight': (1.1539147794246674, 9.250470530167298, 23040),
        'L0.qkv.weight': (-2.1256759762763977, 9.259566766699136, 23040),
        'L1.proj.weight': (1.4357695616781712, 3.2807348467821744, 32768),
        'L0.E0.fc1.gate': (-0.07330359891057014, 36.75230323948351, 92160),
        'L0.E0.fc1.linear': (-4.168127126060426, 36.76971273891526, 92160),
        'L1.E31.fc1.linear': (-16.007295769639313, 36.92036126613434, 92160),
        'L1.E31.fc2.weight': (-1.1675850339233875, 2.332990274083943, 23040),
    },
    24: {
        'L0.router.bias': (-0.16179275512695312, 0.010296008040313609, 32),
        'L0.router.weight': (-4.324529064819217, 36.88926063408204, 92160),
        'embedding.weight': (-3.849938230589032, 9.321999555055436, 23040),
        'output.weight': (1.1539147794246674, 9.250470530167298, 23040),
        'L0.qkv.weight': (-2.1256759762763977, 9.259566766699136, 23040),
        'L23.proj.weight': (-0.6105170890805312, 0.2705448172466323, 32768),
        'L0.E0.fc1.gate': (-0.07330359891057014, 36.75230323948351, 92160),
        'L0.E0.fc1.linear': (-4.168127126060426, 36.76971273891526, 92160),
        'L23.E31.fc1.linear': (5.481081627774984, 36.91470669814877, 92160),
        'L23.E31.fc2.weight': (0.13619647920131683, 0.1901400324688981, 23040),
    },
}


# ----------------------------------------------------------------------------------------------------- Megatron hook
def _megatron_ctx(model_chunks):
    from megatron.core import parallel_state as ps
    from megatron.core.utils import get_model_config

    cfg = get_model_config(model_chunks[0])
    if not getattr(cfg, "gated_linear_unit", True):
        raise RuntimeError("portable_init: expects gated_linear_unit (GLU fc1)")
    tp = ps.get_tensor_model_parallel_world_size()
    pp = ps.get_pipeline_model_parallel_world_size()
    ep = ps.get_expert_model_parallel_world_size()
    etp = ps.get_expert_tensor_parallel_world_size() if hasattr(ps, "get_expert_tensor_parallel_world_size") else 1
    assert tp == 1 and pp == 1 and etp == 1 and len(model_chunks) == 1, \
        f"portable_init: needs TP=PP=ETP=1 and 1 model chunk (tp {tp} pp {pp} etp {etp} chunks {len(model_chunks)})"
    num_experts = int(cfg.num_moe_experts)
    assert num_experts % ep == 0
    return dict(num_layers=int(cfg.num_layers), num_experts=num_experts, ep=ep, ep_rank=ps.get_expert_model_parallel_rank(),
                n_local=num_experts // ep, glu=getattr(cfg, "moe_mlp_glu_interleave_size", None))


def _megatron_plans(model_chunks, c):
    import torch
    named = [(n, p) for ch in model_chunks for n, p in ch.named_parameters()]
    names = {_STRIP.sub("", n) for n, _ in named}
    plans, skipped = [], []
    for n, p in named:
        s = _STRIP.sub("", n)
        mv = re.match(r"^(.*mlp\.experts\.linear_fc[12]\.)weight\d+$", s)
        if mv and mv.group(1) + "weights" in names:  # Primus-Turbo per-expert views of the stacked .weights
            skipped.append(s)
            continue
        if p.dtype not in (torch.bfloat16, torch.float32):
            raise RuntimeError(f"portable_init: {s} has dtype {p.dtype}")
        plans.append((plan_param(s, p.shape, num_layers=c["num_layers"], glu_interleave=c["glu"], ep_rank=c["ep_rank"],
                                 num_local_experts=c["n_local"]), p))
    return plans, skipped


def apply_megatron(model_chunks, *, seed=SEED, log=print, threads=None):
    """Overwrite every parameter of the built (DDP-wrapped) Megatron model chunks in place, then run the fail-fast
    fingerprint check. Call before the optimizer is created. Every rank computes the same values (no communication)."""
    import numpy as np
    import torch
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.time()
    c = _megatron_ctx(model_chunks)
    sha = module_sha256()
    plans, skipped = _megatron_plans(model_chunks, c)
    jobs = []
    with torch.no_grad():
        for pl, p in plans:
            if pl.kind == "zeros":
                p.data.zero_()
            elif pl.kind == "ones":
                p.data.fill_(1.0)
            else:
                for b in pl.blocks:
                    jobs.append((b, p, "bf16" if p.dtype == torch.bfloat16 else "fp32"))
    threads = threads or int(os.environ.get("E5_PORTABLE_INIT_THREADS", "8"))
    verify = os.environ.get("E5_PORTABLE_INIT_VERIFY", "1") == "1"
    digests = {}

    def work(job):
        b, p, dt = job
        d = {}
        a = block_values(b, dt, seed, d)
        t = torch.from_numpy(a.view(np.int16)).view(torch.bfloat16) if dt == "bf16" else torch.from_numpy(a)
        return t, d

    n_el, bad = 0, []
    with torch.no_grad(), ThreadPoolExecutor(threads) as ex:
        for i in range(0, len(jobs), threads):  # bounded memory: one wave of `threads` blocks at a time
            wave = jobs[i:i + threads]
            for (b, p, _), (t, d) in zip(wave, ex.map(work, wave)):
                dst = p.data if b.index is None else p.data[b.index]
                assert tuple(dst.shape) == tuple(t.shape), (b.shape, tuple(dst.shape))
                dst.copy_(t.to(dst.device, non_blocking=False))
                if verify and not torch.equal(dst.detach().cpu(), t):  # device holds exactly the generated bits
                    bad.append(b.pieces[0][0])
                digests.update(d)
                n_el += t.numel()
        if verify:
            for pl, p in plans:
                if pl.kind in ("zeros", "ones") and not bool((p.data == (0.0 if pl.kind == "zeros" else 1.0)).all()):
                    bad.append(pl.name)
    torch.cuda.synchronize()
    if bad:
        raise RuntimeError(f"portable_init: device readback differs from the generated values: {bad[:8]}")
    dig = combined_digest(digests)
    dpath = os.environ.get("E5_PORTABLE_INIT_DIGEST", "")
    if dpath and os.environ.get("RANK", "0") == "0":
        import json
        with open(dpath, "w") as f:
            json.dump({"version": VERSION, "module_sha256": sha, "seed": seed, "combined": dig,
                       "tensors": dict(sorted(digests.items()))}, f, indent=0)
    dts = {}
    for _, p in plans:
        dts[str(p.dtype)] = dts.get(str(p.dtype), 0) + 1
    log(f"[e5 portable_init] {VERSION} sha256 {sha[:16]} seed {seed}: {len(plans)} params ({dts}), "
        f"{len(jobs)} random blocks / {n_el} values, num_layers {c['num_layers']} experts {c['num_experts']} EP {c['ep']} "
        f"(rank {c['ep_rank']}) glu_interleave {c['glu']}, skipped views {len(skipped)}, readback verified {verify}, "
        f"{time.time() - t0:.1f} s; canonical digest {dig}")
    verify_fingerprint(model_chunks, seed=seed, log=log, where="after init")
    return {"sha256": sha, "params": len(plans), "values": n_el, "digest": dig}


def verify_fingerprint(model_chunks, *, seed=SEED, log=print, where=""):
    """Fail-fast check: the device values of the fingerprint_spec() rows must equal, bit for bit, the pure-Python
    reference generator (independent of numpy), whose exact fsum / fsum-of-squares must equal the EXPECTED table.
    Raises RuntimeError on any mismatch. Run on every rank (a few hundred thousand values, ~1-2 s)."""
    import struct
    import torch
    c = _megatron_ctx(model_chunks)
    plans, _ = _megatron_plans(model_chunks, c)
    spec = fingerprint_spec(c["num_layers"], c["num_experts"])
    want = dict(spec)
    loc = {}
    for pl, p in plans:
        for b in pl.blocks:
            off = 0
            for cname, n in b.pieces:
                if cname in want:
                    loc[cname] = (p, b, off)
                off += n // b.shape[-1] if len(b.shape) == 2 else n
    for cname, _ in spec:
        if cname not in loc and not (c["ep"] > 1 and ".E" in cname):  # EP > 1: other ranks' experts are not local
            raise RuntimeError(f"portable_init fingerprint: {cname} not found in the model")
    row_len = {cn: (loc[cn][1].shape[-1] if want[cn] else _numel(loc[cn][1].shape)) for cn in loc}
    exp = fingerprint_expected(c["num_layers"], row_len, seed, c["num_experts"])
    table = EXPECTED.get(c["num_layers"]) if seed == SEED else None
    errs, rep = [], []
    with torch.no_grad():
        for cname, rows in spec:
            if cname not in loc:
                continue
            p, b, off = loc[cname]
            bits, fs, fq, n = exp[cname]
            if table is not None:
                t = table.get(cname)
                if t is None or tuple(t) != (fs, fq, n):
                    errs.append(f"{cname}: CPU reference {(fs, fq, n)} != EXPECTED {t}")
            dst = p.data if b.index is None else p.data[b.index]
            if rows is None:
                dev = dst.reshape(-1)
            else:
                canon = list(range(off, off + rows))
                if b.interleave:
                    perm = glu_interleave_rows(b.shape[0], b.interleave)
                    inv = {cr: j for j, cr in enumerate(perm)}
                    srows = [inv[cr] for cr in canon]
                else:
                    srows = canon
                dev = dst[torch.tensor(srows, device=dst.device)].reshape(-1)
            if p.dtype == torch.bfloat16:
                got = [x & 0xFFFF for x in dev.view(torch.int16).cpu().tolist()]
                ok = got == bits
            else:
                got = [x & 0xFFFFFFFF for x in dev.float().view(torch.int32).cpu().tolist()]
                ref = py_standard_normal(canon_seed(seed, cname), n)
                std = STD / math.sqrt(2.0 * c["num_layers"]) if cname.endswith(("proj.weight", "fc2.weight")) else STD
                ok = got == [struct.unpack("<I", struct.pack("<f", v * std))[0] for v in ref]
            if not ok:
                errs.append(f"{cname}: device values differ from the reference generator")
            rep.append(f"{cname}[{n}] {fs:+.10e}/{fq:.10e}")
    if errs:
        raise RuntimeError(f"portable_init fingerprint FAILED ({where}): " + "; ".join(errs))
    log(f"[e5 portable_init] fingerprint OK ({where}; {len(rep)} tensors, "
        f"{'EXPECTED table matched' if table is not None else 'no EXPECTED table for this num_layers/seed'}): " + ", ".join(rep[:3]) + ", ...")
    return True


# ------------------------------------------------------------------------------------------------------------ CPU check
def _gb_params(path, num_layers):
    """GB300 parameter list (name, shape) from the resolved_config.txt table; layers >= num_layers dropped."""
    out = []
    for line in open(path):
        if not line.startswith("module.") or " | " not in line:
            continue
        f = [x.strip() for x in line.split(" | ")]
        m = _LAYER.match(_STRIP.sub("", f[0]))
        if m and int(m.group(1)) >= num_layers:
            continue
        out.append((f[0], tuple(int(x) for x in f[1].strip("()").split(",") if x.strip())))
    return out


def _mi_params(wstats_path, num_layers, H=2880, F=2880, E=32, V=128256, QKV=5120, A=4096):
    """MI455X parameter list rebuilt from the step-0 wstats group names (Primus names) with the model dims; the
    group counts are checked against the shapes."""
    import json
    g = json.loads(open(wstats_path).readline())["groups"]
    shapes = {
        "embedding.word_embeddings.weight": (V, H), "output_layer.weight": (V, H), "decoder.final_layernorm.weight": (H,),
        "self_attention.core_attention.sinks": (64,), "self_attention.linear_proj.weight": (H, A),
        "self_attention.linear_proj.bias": (H,), "self_attention.linear_qkv.layernorm.weight": (H,),
        "self_attention.linear_qkv.linear.weight": (QKV, H), "self_attention.linear_qkv.linear.bias": (QKV,),
        "pre_mlp_layernorm.weight": (H,), "mlp.router.weight": (E, H), "mlp.router.bias": (E,),
        "mlp.experts.linear_fc1.weights": (E, 2 * F, H), "mlp.experts.linear_fc2.weights": (E, H, F),
    }
    out = []
    for name, (_, _, cnt) in g.items():
        m = _LAYER.match(name)
        if m and int(m.group(1)) >= num_layers:
            continue
        rest = m.group(2) if m else name
        if rest in ("mlp.experts.linear_fc1.bias", "mlp.experts.linear_fc2.bias"):  # grouped bias0..E-1
            rows = 2 * F if "fc1" in rest else H
            assert cnt == E * rows, (name, cnt)
            out += [(f"{name}{i}", (rows,)) for i in range(E)]
            continue
        shp = shapes[rest]
        assert _numel(shp) == cnt, (name, shp, cnt)
        out.append((name, shp))
    return out


def _drift_group(pl):
    """(group, layer) as drift.py normalises both stacks (norms summed per layer)."""
    return (pl.role, pl.layer)


def check(gb_config, mi_wstats, layer_counts=(2, 24), values=True, out_json=None):
    import collections
    ok = True
    for L in layer_counts:
        stacks = {"gb300": (_gb_params(gb_config, L), 32), "mi455": (_mi_params(mi_wstats, L), None)}
        sig = {}
        for st, (params, glu) in stacks.items():
            acc = collections.defaultdict(list)
            for n, shp in params:
                pl = plan_param(n, shp, num_layers=L, glu_interleave=glu, ep_rank=0, num_local_experts=32)
                if pl.kind in ("zeros", "ones"):
                    acc[_drift_group(pl)].append((pl.kind, _numel(shp)))
                else:
                    for b in pl.blocks:
                        acc[_drift_group(pl)] += [(c, n_, round(b.std, 12)) for c, n_ in b.pieces]
            sig[st] = {k: sorted(v) for k, v in acc.items()}
        same = sig["gb300"] == sig["mi455"]
        npieces = sum(len(v) for v in sig["gb300"].values())
        print(f"[check] {L} layers: groups {len(sig['gb300'])} / {len(sig['mi455'])}, canonical pieces {npieces}: "
              f"GB300 and MI455X map to the same canonical pieces per group: {same}")
        if not same:
            for k in sorted(set(sig["gb300"]) | set(sig["mi455"]), key=str):
                if sig["gb300"].get(k) != sig["mi455"].get(k):
                    print("   differs:", k, str(sig["gb300"].get(k))[:200], "|", str(sig["mi455"].get(k))[:200])
            ok = False
        cn = [c for v in sig["gb300"].values() for c in v if len(c) == 3]
        assert len({c[0] for c in cn}) == len(cn), "duplicate canonical name"
        seeds = [canon_seed(SEED, c[0]) for c in cn]
        print(f"[check]   {len(cn)} canonical normal tensors, {len(set(seeds))} distinct seeds")
    # GLU interleave round trip with the GB300 fc1 shape (5760, 2880): storage rows vs the bridge (de)interleave formulas
    rows, k = 5760, 32
    perm = glu_interleave_rows(rows, k)
    # bridge _deinterleave_glu_tensor: reshape(rows/(2k), 2, k) -> transpose(0, 1): canonical row c = storage row inv[c]
    deint = [blk * 2 * k + h * k + r for h in (0, 1) for blk in range(rows // (2 * k)) for r in range(k)]
    rt = [perm[deint[c]] for c in range(rows)] == list(range(rows))
    gate_first = all(perm[j] < rows // 2 for j in range(rows) if (j // k) % 2 == 0)
    print(f"[check] fc1 GLU interleave (rows {rows}, k {k}): bridge de-interleave(storage) == canonical [gate; linear]: {rt}; "
          f"even 32-row blocks are gate rows: {gate_first}")
    ok = ok and rt and gate_first
    if values:
        try:
            import numpy as np
        except ImportError:
            print("[check] numpy not available: value-level check skipped")
            return ok
        # element level: one GB300 interleaved fc1 block de-interleaved (bridge formula) == the MI455X stacked slice
        gbp = plan_param("decoder.layers.0.mlp.experts.linear_fc1.weight3", (5760, 2880), num_layers=2, glu_interleave=32,
                         num_local_experts=32)
        mip = plan_param("decoder.layers.0.mlp.experts.linear_fc1.weights", (32, 5760, 2880), num_layers=2,
                         num_local_experts=32)
        g = block_values(gbp.blocks[0])
        mv = block_values(mip.blocks[3])
        de = np.ascontiguousarray(g.reshape(rows // (2 * k), 2, k, 2880).swapaxes(0, 1)).reshape(rows, 2880)
        print(f"[check] values: GB300 L0 E3 fc1 de-interleaved == MI455X L0 E3 fc1 slice: {np.array_equal(de, mv)}; "
              f"interleaved != contiguous: {not np.array_equal(g, mv)}")
        ok = ok and np.array_equal(de, mv)
        for L in layer_counts:
            if L > int(os.environ.get("E5_CHECK_VALUES_MAX_LAYERS", "24")):
                continue
            pred, dig = {}, {}
            for st, (params, glu) in {"gb300": (_gb_params(gb_config, L), 32), "mi455": (_mi_params(mi_wstats, L), None)}.items():
                d = {}
                pred[st] = predicted_wstats(params, L, glu, digests=d)
                dig[st] = combined_digest(d)
            same = pred["gb300"] == pred["mi455"] and dig["gb300"] == dig["mi455"]
            print(f"[check] {L} layers: predicted step-0 FP64 sum/sumsq/count identical per group and canonical digests "
                  f"equal: {same}  (digest {dig['gb300']})")
            if out_json:
                import json
                with open(out_json.replace("{L}", str(L)), "w") as f:
                    json.dump({"layers": L, "digest": dig["gb300"], "module_sha256": module_sha256(),
                               "wstats": {f"{g}.L{l}": v for (g, l), v in sorted(pred["gb300"].items(), key=str)}}, f, indent=0)
            for key in sorted(pred["gb300"], key=str):
                s, q, n = pred["gb300"][key]
                if key[1] in (-1, 0, L - 1):
                    print(f"   {key[0]:12s} L{key[1]:<3d} sum {s:+.12e} sumsq {q:.12e} n {n} std {math.sqrt(q / n):.6f}")
            ok = ok and same
    return ok


def predicted_wstats(params, num_layers, glu, threads=None, digests=None):
    """Predicted step-0 wstats ((group, layer) -> [sum, sumsq, count]) of a stack's parameter list: every value is
    generated in that stack's storage layout, counted in an exact BF16 bit-pattern histogram per group, and the FP64
    sum / sumsq are taken over the histogram in fixed bin order (layout- and order-independent)."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    hist, cnt, jobs = {}, {}, []
    for n, shp in params:
        pl = plan_param(n, shp, num_layers=num_layers, glu_interleave=glu, ep_rank=0, num_local_experts=32)
        key = _drift_group(pl)
        h = hist.setdefault(key, np.zeros(1 << 16, dtype=np.int64))
        cnt[key] = cnt.get(key, 0) + _numel(shp)
        if pl.kind == "ones":
            h[0x3F80] += _numel(shp)
        elif pl.kind == "zeros":
            h[0] += _numel(shp)
        for b in pl.blocks:
            jobs.append((key, b))

    def work(j):
        d = {}
        return np.bincount(block_values(j[1], digests=d).reshape(-1), minlength=1 << 16), d

    with ThreadPoolExecutor(threads or os.cpu_count()) as ex:
        for (key, _), (h, d) in zip(jobs, ex.map(work, jobs)):
            hist[key] += h
            if digests is not None:
                digests.update(d)
    vals = bf16_to_f64(np.arange(1 << 16, dtype=np.uint16))
    vals[np.isnan(vals) | np.isinf(vals)] = 0.0
    out = {}
    for key, h in hist.items():
        assert int(h.sum()) == cnt[key], key
        hf = h.astype(np.float64)
        out[key] = [float(np.dot(hf, vals)), float(np.dot(hf, vals * vals)), cnt[key]]
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "sha", "fingerprint"])
    ap.add_argument("--gb-config")
    ap.add_argument("--mi-wstats")
    ap.add_argument("--layers", default="2,24")
    ap.add_argument("--no-values", action="store_true")
    ap.add_argument("--out", help="write predicted step-0 wstats per layer count (path with {L})")
    a = ap.parse_args()
    if a.cmd == "sha":
        print(module_sha256())
        sys.exit(0)
    if a.cmd == "fingerprint":  # EXPECTED table from the GB300 parameter shapes (pure Python, no numpy)
        tab = {}
        for L in (int(x) for x in a.layers.split(",")):
            rl = {}
            for n, shp in _gb_params(a.gb_config, L):
                pl = plan_param(n, shp, num_layers=L, glu_interleave=32, num_local_experts=32)
                for b in pl.blocks:
                    for cname, _ in b.pieces:
                        rl[cname] = b.shape[-1] if len(b.shape) == 2 else _numel(b.shape)
                        rl[cname + "#numel"] = _numel(b.shape)
            want = dict(fingerprint_spec(L))
            rl = {k: (rl[k] if want[k] else rl[k + "#numel"]) for k in want}
            tab[L] = {k: v[1:] for k, v in fingerprint_expected(L, rl).items()}
        print("EXPECTED = {")
        for L, d in tab.items():
            print(f"    {L}: {{")
            for k, v in d.items():
                print(f"        {k!r}: ({v[0]!r}, {v[1]!r}, {v[2]}),")
            print("    },")
        print("}")
        sys.exit(0)
    t = time.time()
    good = check(a.gb_config, a.mi_wstats, tuple(int(x) for x in a.layers.split(",")), values=not a.no_values, out_json=a.out)
    print(f"[check] {'PASS' if good else 'FAIL'} ({time.time() - t:.0f} s), module sha256 {module_sha256()}")
    sys.exit(0 if good else 1)
