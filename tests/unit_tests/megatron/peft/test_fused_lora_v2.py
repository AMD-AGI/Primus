###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Round-3 robustness tests for the fused LoRA path (peft/fused_lora.py), v2 patch.

Covers: rank sweep incl. 129..300, graph-replay mask refresh, recompute/checkpoint gradient equality, TP/MoE/TE
fallback reasons, odd K/T, shapes at the int32 limit, p close to 1, runtime path accounting, and the Triton
rank-bucket probe.  ``FUSED_LORA_PATH=<file>`` points the suite at another copy (e.g. the unpatched tree) to show
which tests fail there.
"""

import hashlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_PATH = Path(os.environ.get("FUSED_LORA_PATH", Path(__file__).resolve().parents[4] / "primus/backends/megatron/peft/fused_lora.py"))
_spec = importlib.util.spec_from_file_location("primus_fused_lora_v2_under_test", _PATH)
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)

GPU = torch.cuda.is_available() and fl.HAVE_TRITON
needs_gpu = pytest.mark.skipif(not GPU, reason="needs triton + GPU")
V2 = hasattr(fl, "FusedLoRAStats")
needs_v2 = pytest.mark.skipif(not V2, reason="v2-only API")


def _rel(a, b):
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-30))


def _adapter(r, K, N, p, dtype, dev="cuda", seed=0, alpha=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ad = SimpleNamespace()
    ad.linear_in = nn.Linear(K, r, bias=False, device=dev, dtype=dtype)
    ad.linear_out = nn.Linear(r, N, bias=False, device=dev, dtype=dtype)
    with torch.no_grad():
        ad.linear_in.weight.copy_((torch.randn(r, K, generator=g) * 0.05).to(dev, dtype))
        ad.linear_out.weight.copy_((torch.randn(N, r, generator=g) * 0.05).to(dev, dtype))
    ad.dropout = nn.Dropout(p)
    ad.dropout.train()
    ad.training = True
    ad.alpha = alpha if alpha is not None else 2 * r
    ad.dim = r
    ad.dropout_position = "pre"
    return ad


def _ref_and_fused(r, T, K, N, p, dtype, seed_val=777):
    """fp32 reference (same mask), stock low-precision, fused -> relative errors of y/dX/dA/dB."""
    dev = "cuda"
    torch.manual_seed(0)
    x = torch.randn(T, K, device=dev, dtype=dtype)
    w = torch.randn(N, K, device=dev, dtype=dtype) * 0.03
    a = torch.randn(r, K, device=dev, dtype=dtype) * 0.03
    b = torch.randn(N, r, device=dev, dtype=dtype) * 0.03
    dy = torch.randn(T, N, device=dev, dtype=dtype)
    scale = 2.0
    seed = torch.tensor([seed_val], dtype=torch.int32, device=dev) if V2 else seed_val
    ones = torch.ones(T, K, device=dev, dtype=torch.float32)
    mask = (fl.seeded_dropout(ones, p, seed) if p > 0 else ones)  # inv_keep * keep
    x32, a32, b32 = x.float().requires_grad_(True), a.float().requires_grad_(True), b.float().requires_grad_(True)
    y32 = x32 @ w.float().t() + scale * ((x32 * mask) @ a32.t()) @ b32.t()
    gx32, ga32, gb32 = torch.autograd.grad(y32, (x32, a32, b32), dy.float())
    xs, as_, bs = x.clone().requires_grad_(True), a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    ys = xs @ w.t() + (((xs * mask.to(dtype)) @ as_.t()) @ bs.t()) * scale
    gxs, gas, gbs = torch.autograd.grad(ys, (xs, as_, bs), dy)
    xf, af, bf = x.clone().requires_grad_(True), a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    yf = fl.FusedLoRAFunction.apply(xf, xf @ w.t(), af, bf, scale, p, seed)
    gxf, gaf, gbf = torch.autograd.grad(yf, (xf, af, bf), dy)
    return {k: (_rel(s_, r_), _rel(f_, r_)) for k, (s_, f_, r_) in {
        "y": (ys, yf, y32), "dx": (gxs, gxf, gx32), "da": (gas, gaf, ga32), "db": (gbs, gbf, gb32)}.items()}


# --------------------------------------------------------------------------- rank x p x dtype sweep
@needs_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("p", [0.0, 0.05])
@pytest.mark.parametrize("r", [16, 128, 129, 255, 256, 300])
def test_rank_sweep_matches_fp32_reference(r, p, dtype):
    # K, N deliberately not multiples of the tile sizes; T odd.
    errs = _ref_and_fused(r, T=257, K=1000, N=392, p=p, dtype=dtype)
    for k, (stock, fused) in errs.items():
        assert fused <= 2.0 * stock + 2e-3, (r, p, dtype, k, stock, fused)


@needs_gpu
@needs_v2
@pytest.mark.parametrize("r", [129, 160, 255, 256])
def test_triton_dropout_path_serves_rank_up_to_256(r):
    x2 = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(r, 256, device="cuda", dtype=torch.bfloat16)
    assert fl.can_use_dropout_gemm(x2, a)


@needs_gpu
def test_rank_above_256_uses_torch_path_and_is_correct():
    x2 = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(300, 256, device="cuda", dtype=torch.bfloat16)
    assert not fl.can_use_dropout_gemm(x2, a)
    errs = _ref_and_fused(300, T=129, K=512, N=256, p=0.05, dtype=torch.bfloat16)
    for k, (stock, fused) in errs.items():
        assert fused <= 2.0 * stock + 2e-3, (k, stock, fused)


# --------------------------------------------------------------------------- odd shapes / boundaries
@needs_gpu
@pytest.mark.parametrize("T,K,N", [(1, 17, 5), (3, 1001, 33), (17, 4097, 129), (4097, 1000, 392)])
@pytest.mark.parametrize("p", [0.0, 0.3])
def test_unaligned_shapes(T, K, N, p):
    errs = _ref_and_fused(16, T=T, K=K, N=N, p=p, dtype=torch.bfloat16)
    for k, (stock, fused) in errs.items():
        assert fused <= 2.0 * stock + 3e-3, (T, K, N, p, k, stock, fused)


@needs_gpu
@pytest.mark.parametrize("p", [0.9, 0.99])
def test_p_close_to_one(p):
    errs = _ref_and_fused(32, T=512, K=1024, N=256, p=p, dtype=torch.bfloat16)
    for k, (stock, fused) in errs.items():
        assert fused <= 2.0 * stock + 5e-3, (p, k, stock, fused)
    ones = torch.ones(2048, 2048, device="cuda", dtype=torch.float32)
    m = fl.seeded_dropout(ones, p, torch.tensor([5], dtype=torch.int32, device="cuda") if V2 else 5)
    keep = float((m != 0).float().mean())
    assert abs(keep - (1 - p)) < 4 * (p * (1 - p) / m.numel()) ** 0.5 + 1e-4, keep
    assert abs(float(m.mean()) - 1.0) < 0.05  # unbiased


@needs_gpu
@needs_v2
def test_p_equal_one_takes_stock_path():
    ad = _adapter(8, 64, 32, 1.0, torch.bfloat16)
    x = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    assert fl.fused_lora_unsupported_reason(ad, x, y) == "p>=1"


@needs_gpu
def test_shapes_at_int32_limit_mask_indices_and_gemm():
    K = 4096
    T = fl._MAX_TRITON_NUMEL // K  # numel <= limit: Triton path
    assert T * K <= fl._MAX_TRITON_NUMEL
    x = torch.ones(T, K, device="cuda", dtype=torch.bfloat16)
    seed_t = torch.tensor([99], dtype=torch.int32, device="cuda")
    seed = seed_t if V2 else 99
    m = fl.seeded_dropout(x, 0.05, seed)
    # last elements: compare with the int64 torch reference of the same hash
    s32, thresh, inv = fl._dropout_params(0.05, int(seed_t.item()) if V2 else 99)
    if V2:  # device-seed kernels scramble in-kernel; replicate on host
        s32, thresh, inv = fl._dropout_params(0.05, int(seed_t.item()))
    n = x.numel()
    idx = torch.cat([torch.arange(0, 4096, device="cuda"), torch.arange(n - 8192, n, device="cuda"),
                     torch.randint(0, n, (8192,), device="cuda")]).to(torch.int64)
    ref_keep = (fl._hash32(idx, s32) >> 8) >= thresh
    got_keep = m.view(-1)[idx] != 0
    assert torch.equal(ref_keep, got_keep)
    del m
    # GEMM kernels at the limit: finite and equal to the materialised-x_hat path
    r = 16
    a = torch.randn(r, K, device="cuda", dtype=torch.bfloat16) * 0.03
    s_fused = fl.dropout_down_proj(x, a, 0.05, seed)
    x_hat = fl.seeded_dropout(x, 0.05, seed)
    s_ref = (x_hat @ a.t())
    assert torch.isfinite(s_fused).all()
    assert _rel(s_fused, s_ref) < 3e-3


@needs_gpu
def test_numel_above_limit_uses_torch_path():
    x2 = torch.empty(1, 1, device="cuda", dtype=torch.bfloat16).expand(fl._MAX_TRITON_NUMEL // 8 + 1, 8 * 2).contiguous() if False else None
    # cheap check of the predicate without allocating: emulate numel via a meta-like object
    class _Fake(SimpleNamespace):
        def numel(self):
            return fl._MAX_TRITON_NUMEL + 1
    fake = _Fake(is_cuda=True, dtype=torch.bfloat16, is_contiguous=lambda: True)
    a = torch.zeros(16, 64, device="cuda", dtype=torch.bfloat16)
    assert not fl.can_use_dropout_gemm(fake, a)


# --------------------------------------------------------------------------- CUDA graph: mask refreshes every replay
def _h(t):
    return hashlib.md5(t.detach().float().cpu().numpy().tobytes()).hexdigest()[:12]


@needs_gpu
@pytest.mark.parametrize("p", [0.05, 0.5])
def test_graph_replay_refreshes_dropout_mask(p):
    L, K, N, r, T = 3, 512, 512, 16, 512
    ads = [_adapter(r, K, N, p, torch.bfloat16, seed=i) for i in range(L)]
    Ws = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.03 for _ in range(L)]
    params = [q for a in ads for q in (a.linear_in.weight, a.linear_out.weight)]
    x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16)

    def step():
        h = x
        for W, ad in zip(Ws, ads):
            y = h @ W.t()
            h = F.gelu(fl.fused_lora_apply(ad, h, y)) + h
        loss = h.float().pow(2).mean()
        return torch.autograd.grad(loss, params)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        grads = step()
    hs = []
    for _ in range(20):
        g.replay()
        torch.cuda.synchronize()
        hs.append(_h(grads[0]))
    assert len(set(hs)) == 20, f"mask frozen under graph replay: {len(set(hs))} distinct grads in 20 replays"


# --------------------------------------------------------------------------- recompute / checkpoint consistency
def _two_layer_grads(use_ckpt, mode, p=0.1, seed_rng=1234):
    L, K, N, r, T = 2, 256, 256, 16, 128
    ads = [_adapter(r, K, N, p, torch.bfloat16, seed=i) for i in range(L)]
    Ws = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=None) * 0.03 for _ in range(L)]
    # identical weights across calls
    g = torch.Generator(device="cpu").manual_seed(5)
    Ws = [(torch.randn(N, K, generator=g) * 0.03).to("cuda", torch.bfloat16) for _ in range(L)]
    x = (torch.randn(T, K, generator=g)).to("cuda", torch.bfloat16).requires_grad_(True)
    params = [q for a in ads for q in (a.linear_in.weight, a.linear_out.weight)]

    def layer(h, i):
        y = h @ Ws[i].t()
        return F.gelu(fl.fused_lora_apply(ads[i], h, y)) + h

    torch.manual_seed(seed_rng)
    torch.cuda.manual_seed(seed_rng)
    h = x
    for i in range(L):
        if use_ckpt == "torch":
            h = torch.utils.checkpoint.checkpoint(layer, h, i, use_reentrant=False)
        elif use_ckpt == "torch_reentrant":
            h = torch.utils.checkpoint.checkpoint(layer, h, i, use_reentrant=True)
        elif use_ckpt == "megatron":
            from megatron.core import tensor_parallel
            h = tensor_parallel.checkpoint(lambda hh, _i=i: layer(hh, _i), False, h)
        else:
            h = layer(h, i)
    loss = h.float().pow(2).mean()
    loss.backward()  # reentrant checkpoints only populate .grad (autograd.grad cannot see through them)
    return [q.grad.clone() for q in params]


@needs_gpu
@pytest.mark.parametrize("ckpt", ["torch", "torch_reentrant", "megatron"])
def test_recompute_gradients_equal_no_recompute(ckpt):
    if ckpt == "megatron":
        pytest.importorskip("megatron.core.tensor_parallel")
        from megatron.core import tensor_parallel  # noqa: F401
        try:
            tensor_parallel.random.get_cuda_rng_tracker().add("model-parallel-rng", 1)
        except Exception:
            pass
    ref = _two_layer_grads("none", ckpt)
    got = _two_layer_grads(ckpt, ckpt)
    for a_, b_ in zip(ref, got):
        assert torch.equal(a_, b_), (ckpt, float((a_.float() - b_.float()).abs().max()))
    # sanity: a different RNG state really changes the masks (the test is sensitive)
    other = _two_layer_grads("none", ckpt, seed_rng=99)
    assert any(not torch.equal(a_, b_) for a_, b_ in zip(ref, other))


@needs_gpu
@needs_v2
def test_device_seed_is_a_saved_tensor():
    ad = _adapter(16, 256, 128, 0.1, torch.bfloat16)
    x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    seen = []

    def pack(t):
        seen.append((t.dtype, t.numel()))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = fl.fused_lora_apply(ad, x, (x * 1.0) @ torch.randn(128, 256, device="cuda", dtype=torch.bfloat16).t())
    assert (torch.int32, 1) in seen, "device seed is not routed through save_for_backward"
    y.float().sum().backward()


# --------------------------------------------------------------------------- fallback reasons / accounting
@needs_v2
def test_static_reasons():
    ad = SimpleNamespace(linear_in=object(), linear_out=object())
    assert fl.fused_lora_static_reason(ad, is_expert=False, tp_size=1) is None
    assert fl.fused_lora_static_reason(ad, is_expert=True, tp_size=1) == "moe_expert"
    assert fl.fused_lora_static_reason(ad, is_expert=False, tp_size=2) == "tp>1"
    assert fl.fused_lora_static_reason(SimpleNamespace(linear_in=1, linear_out=1, use_a2a=True), is_expert=False, tp_size=1) == "a2a"
    assert fl.fused_lora_static_reason(SimpleNamespace(linear_in=1, linear_out=1, activation=nn.SiLU()), is_expert=False, tp_size=1) == "adapter_activation"
    assert fl.fused_lora_static_reason(SimpleNamespace(linear_in=1, linear_out=1, disable_sequence_parallel_comm=False), is_expert=False, tp_size=1) == "sequence_parallel_comm"
    assert fl.fused_lora_static_reason(SimpleNamespace(), is_expert=False, tp_size=1) == "adapter_layout"


@needs_gpu
@needs_v2
def test_runtime_reasons():
    ad = _adapter(8, 64, 32, 0.1, torch.bfloat16)
    x = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    assert fl.fused_lora_unsupported_reason(ad, x, y) is None
    assert fl.fused_lora_unsupported_reason(ad, x, y.half()) == "dtype_mismatch"
    assert fl.fused_lora_unsupported_reason(ad, x, torch.randn(32, 16, device="cuda", dtype=torch.bfloat16).t()) == "y_not_contiguous"
    ad.dropout_position = "post"
    assert fl.fused_lora_unsupported_reason(ad, x, y) == "dropout_position=post"
    ad.dropout_position = "pre"
    assert fl.fused_lora_path(ad, x) == "triton_dropout"
    ad.dropout.p = 0.0
    assert fl.fused_lora_path(ad, x) == "p0"
    big = _adapter(300, 64, 32, 0.1, torch.bfloat16)
    assert fl.fused_lora_path(big, x) == "torch_dropout"


@needs_v2
def test_stats_report_once_with_breakdown(caplog):
    st = fl.FusedLoRAStats()
    for i in range(4):
        st.register(i, f"layer{i}")
    st.register_static_fallback("tp>1")
    import logging
    with caplog.at_level(logging.INFO):
        st.note(0, "triton_dropout"); st.note(1, "triton_dropout"); st.note(2, "fallback:dtype_mismatch")
        assert not st.reported
        st.note(3, "p0")
        assert st.reported
        st.note(3, "p0")  # no second report
    msgs = [r.message for r in caplog.records if "runtime summary" in r.message]
    assert len(msgs) == 1 and "triton_dropout" in msgs[0] and "fallback:dtype_mismatch" in msgs[0] and "tp>1" in msgs[0]
    assert st.summary()["first_forward_paths"] == {"triton_dropout": 2, "fallback:dtype_mismatch": 1, "p0": 1}


# --------------------------------------------------------------------------- Triton rank probe safety net
@needs_gpu
@needs_v2
def test_probe_failure_falls_back_instead_of_crashing(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated OutOfResources")
    monkeypatch.setattr(fl, "_RP_OK", {})
    monkeypatch.setattr(fl, "dropout_down_proj", boom)
    x2 = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(32, 256, device="cuda", dtype=torch.bfloat16)
    assert not fl.can_use_dropout_gemm(x2, a)  # probe failed -> torch path, no exception
    monkeypatch.undo()
    # and the torch path still gives correct results
    errs = _ref_and_fused(32, T=65, K=256, N=64, p=0.1, dtype=torch.bfloat16)
    for k, (stock, fused) in errs.items():
        assert fused <= 2.0 * stock + 3e-3


# --------------------------------------------------------------------------- v2: chunked torch path, hash serial structure
@needs_gpu
@needs_v2
def test_chunked_torch_dropout_equals_unchunked(monkeypatch):
    x = torch.randn(1000, 257, device="cuda", dtype=torch.bfloat16)
    seed = torch.tensor([4242], dtype=torch.int32, device="cuda")
    ref = fl._seeded_dropout_torch(x, 0.1, seed)
    monkeypatch.setattr(fl, "_TORCH_CHUNK", 1000)
    got = fl._seeded_dropout_torch(x, 0.1, seed)
    assert torch.equal(ref, got)
    assert torch.equal(ref, fl.seeded_dropout(x, 0.1, seed))  # and equals the Triton elementwise kernel


@needs_gpu
def test_hash_has_no_serial_correlation():
    """Lag autocorrelation of the p=0.05 keep indicator over 2^25 flat indices (z-scores should be ~N(0,1))."""
    import math
    n = 1 << 25
    idx = torch.arange(n, device="cuda", dtype=torch.int64)
    zs = {3: [], 12288: [], 8192: [], 2: []}
    for sd in range(4):
        _, thresh, _ = fl._dropout_params(0.05, 100 + sd)
        s32 = fl._dropout_params(0.05, 100 + sd)[0]
        m = ((fl._hash32(idx, s32) >> 8) >= thresh).float()
        m = m - m.mean()
        for lag in zs:
            a, b = m[:-lag], m[lag:]
            zs[lag].append(float((a * b).sum() / (a.norm() * b.norm())) * math.sqrt(a.numel()))
    for lag, v in zs.items():
        assert abs(sum(v) / len(v)) < 4.0, (lag, v)