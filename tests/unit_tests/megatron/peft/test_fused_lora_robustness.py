###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Robustness tests for the fused LoRA path (peft/fused_lora.py).

Covers: rank sweep incl. 129..300 against an fp32 reference, odd shapes, shapes at the int32 limit, p close
to 1, CUDA graph replay (fresh mask every replay, no probing inside a capture), recompute / checkpoint gradient
equality, the device seed, static / runtime fallback reasons, the runtime summary, Triton tile selection and
its fallbacks, the sync-free torch path, and the mask hash.

The module is loaded by file path: it only needs torch (+ optional triton).
"""

import hashlib
import importlib.util
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_PATH = Path(__file__).resolve().parents[4] / "primus/backends/megatron/peft/fused_lora.py"
_spec = importlib.util.spec_from_file_location("primus_fused_lora_robustness_under_test", _PATH)
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)

GPU = torch.cuda.is_available() and fl.HAVE_TRITON
needs_gpu = pytest.mark.skipif(not GPU, reason="needs triton + GPU")


def _rel(a, b):
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / (b.norm() + 1e-30))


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
    seed = torch.tensor([seed_val], dtype=torch.int32, device=dev)
    ones = torch.ones(T, K, device=dev, dtype=torch.float32)
    mask = fl.seeded_dropout(ones, p, seed) if p > 0 else ones  # inv_keep * keep
    x32, a32, b32 = (
        x.float().requires_grad_(True),
        a.float().requires_grad_(True),
        b.float().requires_grad_(True),
    )
    y32 = x32 @ w.float().t() + scale * ((x32 * mask) @ a32.t()) @ b32.t()
    gx32, ga32, gb32 = torch.autograd.grad(y32, (x32, a32, b32), dy.float())
    xs, as_, bs = (
        x.clone().requires_grad_(True),
        a.clone().requires_grad_(True),
        b.clone().requires_grad_(True),
    )
    ys = xs @ w.t() + (((xs * mask.to(dtype)) @ as_.t()) @ bs.t()) * scale
    gxs, gas, gbs = torch.autograd.grad(ys, (xs, as_, bs), dy)
    xf, af, bf = (
        x.clone().requires_grad_(True),
        a.clone().requires_grad_(True),
        b.clone().requires_grad_(True),
    )
    yf = fl.FusedLoRAFunction.apply(xf @ w.t(), xf, af, bf, scale, p, seed)
    gxf, gaf, gbf = torch.autograd.grad(yf, (xf, af, bf), dy)
    pairs = {"y": (ys, yf, y32), "dx": (gxs, gxf, gx32), "da": (gas, gaf, ga32), "db": (gbs, gbf, gb32)}
    return {k: (_rel(s_, r_), _rel(f_, r_)) for k, (s_, f_, r_) in pairs.items()}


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
@pytest.mark.parametrize("r", [64, 128, 129, 160, 255, 256])
def test_triton_dropout_path_serves_rank_up_to_256(r):
    x2 = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(r, 256, device="cuda", dtype=torch.bfloat16)
    assert fl.can_use_dropout_gemm(x2, a), fl._TILES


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
    m = fl.seeded_dropout(ones, p, torch.tensor([5], dtype=torch.int32, device="cuda"))
    keep = float((m != 0).float().mean())
    assert abs(keep - (1 - p)) < 4 * (p * (1 - p) / m.numel()) ** 0.5 + 1e-4, keep
    assert abs(float(m.mean()) - 1.0) < 0.05  # unbiased


@pytest.mark.parametrize("p", [1.0, 1.0 - 2.0**-26, 1.5])
def test_unrepresentable_p_takes_stock_path(p):
    ad = _adapter(8, 64, 32, 0.5, torch.float32, dev="cpu")
    ad.dropout.p = p
    x = torch.randn(16, 64)
    y = torch.randn(16, 32)
    assert fl.fused_lora_unsupported_reason(ad, x, y) == "p_too_close_to_1"
    with pytest.raises(ValueError):
        fl._dropout_threshold(p)


def test_tiny_p_keeps_everything():
    thresh, inv_keep = fl._dropout_threshold(2.0**-27)
    assert thresh == 0 and inv_keep == 1.0
    x = torch.randn(4096)
    assert torch.equal(fl.seeded_dropout(x, 2.0**-27, 3), x)


@needs_gpu
def test_shapes_at_int32_limit_mask_indices_and_gemm():
    K = 4096
    T = fl._MAX_TRITON_NUMEL // K  # numel <= limit: Triton path
    assert T * K <= fl._MAX_TRITON_NUMEL
    x = torch.ones(T, K, device="cuda", dtype=torch.bfloat16)
    seed = torch.tensor([99], dtype=torch.int32, device="cuda")
    m = fl.seeded_dropout(x, 0.05, seed)
    # first / last / random elements: compare with the int64 torch reference of the same hash
    s32, thresh, _ = fl._dropout_params(0.05, 99)
    n = x.numel()
    idx = torch.cat(
        [
            torch.arange(0, 4096, device="cuda"),
            torch.arange(n - 8192, n, device="cuda"),
            torch.randint(0, n, (8192,), device="cuda"),
        ]
    ).to(torch.int64)
    ref_keep = (fl._hash32(idx, s32) >> 8) >= thresh
    got_keep = m.view(-1)[idx] != 0
    assert torch.equal(ref_keep, got_keep)
    del m
    # GEMM kernels at the limit: finite and equal to the materialised-x_hat path
    r = 16
    a = torch.randn(r, K, device="cuda", dtype=torch.bfloat16) * 0.03
    s_fused = fl.dropout_down_proj(x, a, 0.05, seed)
    x_hat = fl.seeded_dropout(x, 0.05, seed)
    s_ref = x_hat @ a.t()
    assert torch.isfinite(s_fused).all()
    assert _rel(s_fused, s_ref) < 3e-3


@needs_gpu
def test_numel_above_limit_uses_torch_path():
    # Cheap check of the predicate without allocating 2^31 elements: emulate numel() on a stand-in.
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
@pytest.mark.parametrize("probed", [True, False], ids=["probed", "unprobed_in_capture"])
def test_graph_replay_refreshes_dropout_mask(p, probed, monkeypatch):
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

    if not probed:  # warm up on the torch dropout path, then capture with the tile cache empty
        monkeypatch.setattr(fl, "USE_FUSED_DROPOUT_GEMM", False)
    # Warm up on the stream the graph is captured on: library handles / workspaces (hipBLASLt) are per
    # stream and must not be created inside the capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    if not probed:
        monkeypatch.setattr(fl, "USE_FUSED_DROPOUT_GEMM", True)
        monkeypatch.setattr(fl, "_TILES", {})
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        grads = step()
    if not probed:
        assert fl._TILES == {}, "a tile probe ran inside the graph capture"
    hs = []
    for _ in range(20):
        g.replay()
        torch.cuda.synchronize()
        hs.append(_h(grads[0]))
    assert len(set(hs)) == 20, f"mask frozen under graph replay: {len(set(hs))} distinct grads in 20 replays"


@needs_gpu
def test_torch_dropout_path_does_not_sync_with_a_device_seed():
    x = torch.randn(1000, 257, device="cuda", dtype=torch.bfloat16)
    seed = torch.tensor([4242], dtype=torch.int32, device="cuda")
    fl._seeded_dropout_torch(x, 0.1, seed)  # warm-up (allocator, kernels)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fl._seeded_dropout_torch(x, 0.1, seed)
    finally:
        torch.cuda.set_sync_debug_mode("default")


# --------------------------------------------------------------------------- recompute / checkpoint consistency
def _two_layer_grads(use_ckpt, p=0.1, seed_rng=1234):
    L, K, N, r, T = 2, 256, 256, 16, 128
    ads = [_adapter(r, K, N, p, torch.bfloat16, seed=i) for i in range(L)]
    g = torch.Generator(device="cpu").manual_seed(5)  # identical weights across calls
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
        tensor_parallel = pytest.importorskip("megatron.core.tensor_parallel")
        tracker = tensor_parallel.random.get_cuda_rng_tracker()
        if "model-parallel-rng" not in tracker.get_states():
            tracker.add("model-parallel-rng", 1)
    ref = _two_layer_grads("none")
    got = _two_layer_grads(ckpt)
    for a_, b_ in zip(ref, got):
        assert torch.equal(a_, b_), (ckpt, float((a_.float() - b_.float()).abs().max()))
    # sanity: a different RNG state really changes the masks (the test is sensitive)
    other = _two_layer_grads("none", seed_rng=99)
    assert any(not torch.equal(a_, b_) for a_, b_ in zip(ref, other))


@needs_gpu
def test_device_seed_is_a_saved_tensor():
    ad = _adapter(16, 256, 128, 0.1, torch.bfloat16)
    x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    seen = []

    def pack(t):
        seen.append((t.dtype, t.numel()))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = fl.fused_lora_apply(
            ad, x, (x * 1.0) @ torch.randn(128, 256, device="cuda", dtype=torch.bfloat16).t()
        )
    assert (torch.int32, 1) in seen, "device seed is not routed through save_for_backward"
    y.float().sum().backward()


def test_seed_tensor_normalisation():
    assert fl._as_seed_tensor(torch.tensor([5], dtype=torch.int64), "cpu").dtype == torch.int32
    assert int(fl._as_seed_tensor(2**31 + 7, "cpu")) == -(2**31) + 7  # python ints wrap to 32 bits
    assert int(fl._as_seed_tensor(-1, "cpu")) == -1
    t = torch.tensor([9], dtype=torch.int32)
    assert (
        fl._as_seed_tensor(t, "cpu") is not None and fl._as_seed_tensor(t, "cpu").data_ptr() == t.data_ptr()
    )
    # the tensor and the python-int paths scramble identically
    for s in (0, 1, 12345, 2**31 - 1, -5):
        assert int(fl._scramble_seed_tensor(torch.tensor([s], dtype=torch.int32))) == fl._scramble_seed(s)
    x = torch.randn(3000)
    assert torch.equal(
        fl.seeded_dropout(x, 0.2, 77), fl.seeded_dropout(x, 0.2, torch.tensor([77], dtype=torch.int32))
    )


# --------------------------------------------------------------------------- fallback reasons / accounting
def test_static_reasons():
    def ad(**kw):
        return SimpleNamespace(linear_in=1, linear_out=1, **kw)

    assert fl.fused_lora_static_reason(ad(), is_expert=False, tp_size=1) is None
    assert fl.can_use_fused_lora(ad(), is_expert=False, tp_size=1)
    assert fl.fused_lora_static_reason(ad(), is_expert=True, tp_size=1) == "moe_expert"
    assert fl.fused_lora_static_reason(ad(), is_expert=False, tp_size=2) == "tp>1"
    assert fl.fused_lora_static_reason(ad(use_a2a=True), is_expert=False, tp_size=1) == "a2a"
    assert (
        fl.fused_lora_static_reason(ad(activation=nn.SiLU()), is_expert=False, tp_size=1)
        == "adapter_activation"
    )
    assert (
        fl.fused_lora_static_reason(ad(disable_sequence_parallel_comm=False), is_expert=False, tp_size=1)
        == "sequence_parallel_comm"
    )
    assert fl.fused_lora_static_reason(SimpleNamespace(), is_expert=False, tp_size=1) == "adapter_layout"
    post = ad(dropout=nn.Dropout(0.1), dropout_position="post")
    assert fl.fused_lora_static_reason(post, is_expert=False, tp_size=1) == "dropout_position=post"
    post_no_dropout = ad(dropout=nn.Identity(), dropout_position="post")
    assert fl.fused_lora_static_reason(post_no_dropout, is_expert=False, tp_size=1) is None
    custom = ad(dropout=nn.AlphaDropout(0.1), dropout_position="pre")
    assert fl.fused_lora_static_reason(custom, is_expert=False, tp_size=1) == "dropout_module"


@needs_gpu
def test_runtime_reasons():
    ad = _adapter(8, 64, 32, 0.1, torch.bfloat16)
    x = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    assert fl.fused_lora_unsupported_reason(ad, x, y) is None
    assert fl.fused_lora_unsupported_reason(ad, x, y.half()) == "dtype_mismatch"
    y_t = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16).t()
    assert fl.fused_lora_unsupported_reason(ad, x, y_t) == "y_not_contiguous"
    ad.dropout_position = "post"
    assert fl.fused_lora_unsupported_reason(ad, x, y) == "dropout_position=post"
    ad.dropout_position = "pre"
    assert fl.fused_lora_path(ad, x) == "triton_dropout"
    ad.dropout.eval()  # the dropout module's own mode decides, eval -> no dropout
    assert fl.fused_lora_path(ad, x) == "p0"
    ad.dropout.train()
    ad.dropout.p = 0.0
    assert fl.fused_lora_path(ad, x) == "p0"
    big = _adapter(300, 64, 32, 0.1, torch.bfloat16)
    assert fl.fused_lora_path(big, x) == "torch_dropout"
    ad.dropout = nn.AlphaDropout(0.1)
    assert fl.fused_lora_unsupported_reason(ad, x, y) == "dropout_module"


def test_stats_report_once_with_breakdown(caplog):
    st = fl.FusedLoRAStats()
    mods = [nn.Identity() for _ in range(4)]
    for i, m in enumerate(mods):
        st.register(m, f"layer{i}")
    st.register_static_fallback("tp>1")
    with caplog.at_level(logging.INFO):
        st.note(mods[0], "triton_dropout")
        st.note(mods[1], "triton_dropout")
        st.note(mods[2], "fallback:dtype_mismatch")
        assert not st.reported and st.pending(mods[3])
        st.note(mods[3], "p0")
        assert st.reported and not st.pending(mods[3])
        st.note(mods[3], "p0")  # no second report
    msgs = [r.message for r in caplog.records if "runtime summary" in r.message]
    assert len(msgs) == 1
    assert "triton_dropout" in msgs[0] and "fallback:dtype_mismatch" in msgs[0] and "tp>1" in msgs[0]
    assert st.summary()["first_forward_paths"] == {"triton_dropout": 2, "fallback:dtype_mismatch": 1, "p0": 1}


def test_stats_report_when_an_adapter_never_runs(caplog):
    st = fl.FusedLoRAStats()
    mods = [nn.Identity() for _ in range(3)]
    for m in mods:
        st.register(m)
    with caplog.at_level(logging.INFO):
        st.note(mods[0], "p0")
        st.note(mods[1], "p0")  # mods[2] is disabled and never runs
        assert not st.reported
        st.note(mods[0], "p0")  # second forward: the first pass is over
    assert st.reported and st.summary()["first_forward_paths"] == {"p0": 2}
    unregistered = nn.Identity()
    assert not st.pending(unregistered)


def test_stats_forget_released_modules():
    st = fl.FusedLoRAStats()
    m = nn.Identity()
    st.register(m)
    st.note(m, "p0")
    del m
    import gc

    gc.collect()
    assert st.summary()["registered_fused_wrappers"] == 0


# --------------------------------------------------------------------------- Triton tile selection
def _oor():
    from triton.runtime.errors import OutOfResources

    return OutOfResources(73728, 65536, "shared memory")


@needs_gpu
def test_tile_probe_moves_to_smaller_tiles_when_a_config_does_not_fit(monkeypatch):
    first = fl._TILE_CANDIDATES["fwd"][0]
    real = fl._down_proj

    def picky(x2, a, thresh, inv_keep, seed_t, drop, tiles):
        if tiles == first:
            raise _oor()
        return real(x2, a, thresh, inv_keep, seed_t, drop, tiles)

    monkeypatch.setattr(fl, "_TILES", {})
    monkeypatch.setattr(fl, "_down_proj", picky)
    tiles = fl._kernel_tiles(32, torch.bfloat16, "cuda")
    assert tiles is not None and tiles["fwd"] == fl._TILE_CANDIDATES["fwd"][1]


@needs_gpu
def test_no_fitting_tile_falls_back_to_torch_path(monkeypatch):
    def never_fits(*a, **k):
        raise _oor()

    monkeypatch.setattr(fl, "_TILES", {})
    monkeypatch.setattr(fl, "_down_proj", never_fits)
    x2 = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(32, 256, device="cuda", dtype=torch.bfloat16)
    assert not fl.can_use_dropout_gemm(x2, a)  # no config fits -> torch path, no exception
    monkeypatch.undo()
    # and the torch path still gives correct results
    monkeypatch.setattr(fl, "_TILES", {(32, torch.bfloat16, torch.cuda.current_device()): None})
    errs = _ref_and_fused(32, T=65, K=256, N=64, p=0.1, dtype=torch.bfloat16)
    for k, (stock, fused) in errs.items():
        assert fused <= 2.0 * stock + 3e-3


@needs_gpu
def test_unexpected_probe_errors_propagate(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("not a resource problem")

    monkeypatch.setattr(fl, "_TILES", {})
    monkeypatch.setattr(fl, "_down_proj", broken)
    x2 = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(32, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="not a resource problem"):
        fl.can_use_dropout_gemm(x2, a)


# --------------------------------------------------------------------------- chunked torch path, hash structure
@needs_gpu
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
    n = 1 << 25
    idx = torch.arange(n, device="cuda", dtype=torch.int64)
    zs = {2: [], 3: [], 8192: [], 12288: []}
    for sd in range(4):
        s32, thresh, _ = fl._dropout_params(0.05, 100 + sd)
        m = ((fl._hash32(idx, s32) >> 8) >= thresh).float()
        m = m - m.mean()
        for lag in zs:
            a, b = m[:-lag], m[lag:]
            zs[lag].append(float((a * b).sum() / (a.norm() * b.norm())) * math.sqrt(a.numel()))
    for lag, v in zs.items():
        assert abs(sum(v) / len(v)) < 4.0, (lag, v)
