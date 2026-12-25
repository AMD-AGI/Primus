###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Numerics tests for the graph-split fused LoRA path (peft/fused_lora.py).

The module is loaded by file path: it only needs torch (+ optional triton), and
importing it through ``primus.backends.megatron.peft`` would pull in Megatron / TE.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parents[4] / "primus/backends/megatron/peft/fused_lora.py"
_spec = importlib.util.spec_from_file_location("primus_fused_lora_under_test", _PATH)
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make(device, dtype, T=64, k=48, n=80, r=8, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def t(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(device=device, dtype=dtype)

    return t(T, k), t(T, n), t(r, k, scale=0.2), t(n, r, scale=0.2)


def _reference(x, y0, a, b, scale, p=0.0, seed=0):
    """Stock adapter math (fp32 accumulate), using the same dropout mask."""
    # The dropout mask is a pure function of (shape, p, seed); build it once from ones so the
    # reference stays differentiable even when the GPU path uses a (non-autograd) Triton kernel.
    xh = x * fl.seeded_dropout(torch.ones_like(x), p, seed) if p > 0 else x
    return y0 + (xh @ a.t() @ b.t()) * scale


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [0.0, 0.3])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_forward_backward_matches_reference_fp32(device, p, scale):
    seed = 1234
    x, y0, a, b = _make(device, torch.float32)
    ref_in = [t.clone().requires_grad_(True) for t in (x, y0, a, b)]
    fus_in = [t.clone().requires_grad_(True) for t in (x, y0, a, b)]
    dy = torch.randn_like(y0)

    ref = _reference(ref_in[0], ref_in[1], ref_in[2], ref_in[3], scale, p, seed)
    ref.backward(dy)

    # y is modified in place, so hand it in through a non-leaf copy, like TE's output.
    y_in = fus_in[1] * 1.0
    out = fl.FusedLoRAFunction.apply(y_in, fus_in[0], fus_in[2], fus_in[3], scale, p, seed)
    assert out.data_ptr() == y_in.data_ptr(), "adapter output must land in the base output buffer"
    out.backward(dy)

    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    for name, f, r_ in zip(("dx", "dy0", "dA", "dB"), fus_in, ref_in):
        torch.testing.assert_close(f.grad, r_.grad, rtol=1e-4, atol=1e-5, msg=lambda m: f"{name}: {m}")


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck_float64(device):
    x, y0, a, b = (t.double().requires_grad_(True) for t in _make(device, torch.float32, T=6, k=5, n=7, r=3))

    def fn(x, y0, a, b):
        return fl.FusedLoRAFunction.apply(y0 * 1.0, x, a, b, 1.5, 0.0, 0)

    assert torch.autograd.gradcheck(fn, (x, y0, a, b), eps=1e-6, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_frozen_base_only_adapter_gets_grads(device):
    """The real use case: base output carries no grad, only A / B are trainable."""
    x, y0, a, b = _make(device, torch.float32)
    a.requires_grad_(True)
    b.requires_grad_(True)
    out = fl.FusedLoRAFunction.apply(y0, x, a, b, 1.0, 0.0, 0)
    out.sum().backward()
    assert a.grad is not None and b.grad is not None
    assert x.grad is None


@pytest.mark.parametrize("device", DEVICES)
def test_3d_sbh_layout(device):
    """Megatron activations are [s, b, h]; the 2-D flattening must not change results."""
    x, y0, a, b = _make(device, torch.float32, T=24)
    x3, y3 = x.view(6, 4, -1), y0.view(6, 4, -1)
    ref = _reference(x, y0, a, b, 1.0).view(6, 4, -1)
    out = fl.FusedLoRAFunction.apply(y3.clone(), x3, a, b, 1.0, 0.0, 0)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_base_output_view_created_under_no_grad(device):
    """Some base linears return a view made under no_grad.  Autograd rejects in-place accumulation
    into such a view, so the sum must go to a fresh tensor."""
    x, y0, a, b = _make(device, torch.float32, T=64, n=80)
    a.requires_grad_(True)
    b.requires_grad_(True)
    with torch.no_grad():
        big = torch.zeros(2 * y0.shape[0], y0.shape[1], device=device)
        big[: y0.shape[0]] = y0
        y_view = big[: y0.shape[0]]  # view created under no_grad
    ref = _reference(x, y0, a, b, 1.5)
    out = fl.FusedLoRAFunction.apply(y_view, x, a, b, 1.5, 0.0, 0)
    assert out.data_ptr() != y_view.data_ptr()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    out.sum().backward()
    assert a.grad is not None and b.grad is not None


@pytest.mark.parametrize("device", DEVICES)
def test_ordinary_view_output_is_updated_in_place(device):
    """A plain reshape of the base output (the usual [s, b, h] case) keeps the in-place epilogue, and the
    gradients still flow through the view into the tensor it was taken from."""
    x, _, a, b = _make(device, torch.float32, T=24, k=48, n=80)
    w = torch.randn(80, 48, device=device) * 0.1
    x_f, w_f, a_f, b_f = (t.clone().requires_grad_(True) for t in (x, w, a, b))
    x_r, w_r, a_r, b_r = (t.clone().requires_grad_(True) for t in (x, w, a, b))

    y_view = (x_f @ w_f.t()).view(6, 4, 80)
    out = fl.FusedLoRAFunction.apply(y_view, x_f.view(6, 4, 48), a_f, b_f, 1.5, 0.0, 0)
    assert out.data_ptr() == y_view.data_ptr(), "an ordinary view must be updated in place"
    ref = _reference(x_r, x_r @ w_r.t(), a_r, b_r, 1.5).view(6, 4, 80)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    dy = torch.randn_like(ref)
    out.backward(dy)
    ref.backward(dy)
    for name, f, r_ in zip(("dx", "dW", "dA", "dB"), (x_f, w_f, a_f, b_f), (x_r, w_r, a_r, b_r)):
        torch.testing.assert_close(f.grad, r_.grad, rtol=1e-4, atol=1e-5, msg=lambda m: f"{name}: {m}")


def test_leaf_output_that_requires_grad_is_not_modified():
    x, y0, a, b = _make("cpu", torch.float32)
    y_leaf = y0.clone().requires_grad_(True)
    out = fl.FusedLoRAFunction.apply(y_leaf, x, a, b, 1.0, 0.0, 0)
    assert out.data_ptr() != y_leaf.data_ptr()
    torch.testing.assert_close(y_leaf.detach(), y0)
    out.sum().backward()
    torch.testing.assert_close(y_leaf.grad, torch.ones_like(y0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bf16_not_less_accurate_than_unfused_on_gpu():
    """Fused accumulates S@B^T into Y0 with one rounding; the stock path rounds three times."""
    x, y0, a, b = _make("cuda", torch.bfloat16, T=256, k=512, n=768, r=32)
    ref = _reference(x.float(), y0.float(), a.float(), b.float(), 1.5)
    unfused = _reference(x, y0, a, b, 1.5).float()
    fused = fl.FusedLoRAFunction.apply(y0.clone(), x, a, b, 1.5, 0.0, 0).float()
    err_unfused = (unfused - ref).abs().max().item()
    err_fused = (fused - ref).abs().max().item()
    assert err_fused <= 1.5 * err_unfused + 1e-3, (err_fused, err_unfused)


def test_seeded_dropout_is_deterministic_and_unbiased():
    x = torch.ones(1 << 16)
    d1 = fl.seeded_dropout(x, 0.25, seed=7)
    d2 = fl.seeded_dropout(x, 0.25, seed=7)
    d3 = fl.seeded_dropout(x, 0.25, seed=8)
    assert torch.equal(d1, d2)
    assert not torch.equal(d1, d3)
    vals = d1.unique()
    assert vals.numel() == 2 and vals[0].item() == 0.0
    assert vals[1].item() == pytest.approx(1.0 / 0.75, rel=1e-6)
    assert abs(d1.mean().item() - 1.0) < 0.02  # inverted dropout keeps the mean


@pytest.mark.skipif(not (fl.HAVE_TRITON and torch.cuda.is_available()), reason="needs triton + GPU")
def test_triton_dropout_kernel_on_gpu():
    x = torch.randn(1 << 18, device="cuda", dtype=torch.bfloat16)
    d1 = fl.seeded_dropout(x, 0.1, seed=3)
    d2 = fl.seeded_dropout(x, 0.1, seed=3)
    assert torch.equal(d1, d2)
    kept = d1 != 0
    assert abs(kept.float().mean().item() - 0.9) < 0.01
    torch.testing.assert_close(d1[kept].float(), (x[kept].float() / 0.9), rtol=1e-2, atol=1e-2)


# --------------------------------------------------------------------------- #
# Hash-based dropout and the dropout-fused skinny GEMM kernels                #
# --------------------------------------------------------------------------- #

GPU = pytest.mark.skipif(not (fl.HAVE_TRITON and torch.cuda.is_available()), reason="needs triton + GPU")


def test_hash_mask_statistics_cpu():
    n = 1 << 20
    s32, thresh, inv_keep = fl._dropout_params(0.1, 5)
    keep = fl._keep_mask_torch((n,), thresh, s32, "cpu")
    assert abs(keep.float().mean().item() - 0.9) < 2e-3
    # adjacent flat indices must not be correlated
    k = keep.float()
    corr = ((k[:-1] - k.mean()) * (k[1:] - k.mean())).mean() / k.var()
    assert abs(corr.item()) < 5e-3
    # different seeds give (nearly) independent masks: P(both keep) ~ 0.9 * 0.9
    s32b, _, _ = fl._dropout_params(0.1, 6)
    keep_b = fl._keep_mask_torch((n,), thresh, s32b, "cpu")
    assert abs((keep & keep_b).float().mean().item() - 0.81) < 3e-3


def test_masks_of_different_seeds_are_not_shifted_copies():
    """With the seed added to the raw index, mask(s1)[i] == mask(s2)[i + d] for d = s1 - s2: two layers
    whose index windows overlap would share one (shifted) dropout pattern.  The seed enters after two
    mixing rounds, so no such shift exists."""
    n = 1 << 20
    idx = torch.arange(n, dtype=torch.int64)
    for seed_a, seed_b in ((1, 2), (5, 6), (123, 99999)):
        s1 = fl._dropout_params(0.5, seed_a)[0] & fl._M32
        s2 = fl._dropout_params(0.5, seed_b)[0] & fl._M32
        d = (s1 - s2) % 2**32
        h1 = fl._hash32(idx, s1) >> 8
        h2 = fl._hash32((idx + d) & fl._M32, s2) >> 8
        assert (h1 == h2).float().mean().item() < 1e-3, (seed_a, seed_b)
        # and the keep bits of the shifted window agree only as often as independent coin flips would
        k1, k2 = h1 >= (1 << 23), h2 >= (1 << 23)
        assert abs((k1 == k2).float().mean().item() - 0.5) < 5e-3, (seed_a, seed_b)


def test_dropout_is_unbiased_after_threshold_quantisation():
    for p in (0.01, 0.05, 0.1, 0.3):
        _, thresh, inv_keep = fl._dropout_params(p, 1)
        p_eff = thresh / float(1 << fl._THRESH_BITS)
        assert abs((1 - p_eff) * inv_keep - 1.0) < 1e-12
        assert abs(p_eff - p) < 1e-6


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_and_torch_masks_are_bit_identical(dtype):
    x = torch.randn(257, 129, device="cuda", dtype=dtype)
    got = fl._seeded_dropout_triton(x, 0.2, seed=11)
    ref = fl._seeded_dropout_torch(x, 0.2, seed=11)
    assert torch.equal(got, ref)


def _ref_fwd_bwd(x, a, b, ds_src, p, seed):
    """fp32 reference for the three dropout-fused kernels, with the shared hash mask."""
    s32, thresh, inv_keep = fl._dropout_params(p, seed)
    keep = fl._keep_mask_torch(x.shape, thresh, s32, x.device)
    xh = torch.where(keep, x.float() * inv_keep, torch.zeros((), device=x.device))
    return keep, inv_keep, xh


@GPU
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape",
    [(300, 520, 8), (1024, 1024, 16), (777, 1536, 32), (4096, 640, 48), (256, 768, 64), (130, 1024, 128)],
)
@pytest.mark.parametrize("p", [0.05, 0.3])
def test_dropout_gemm_kernels_match_reference(dtype, shape, p):
    t, k, r = shape
    seed = 4242
    g = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn(t, k, generator=g) * 0.5).to("cuda", dtype)
    a = (torch.randn(r, k, generator=g) * 0.1).to("cuda", dtype)
    ds = (torch.randn(t, r, generator=g) * 0.5).to("cuda", dtype)
    keep, inv_keep, xh = _ref_fwd_bwd(x, a, None, ds, p, seed)

    s = fl.dropout_down_proj(x, a, p, seed)
    torch.testing.assert_close(
        s.float(), xh.to(dtype).float() @ a.float().t(), rtol=2e-2, atol=2e-2 * k**0.5 * 0.05
    )

    da = fl.dropout_wgrad_a(x, ds, r, p, seed)
    torch.testing.assert_close(da.float(), ds.float().t() @ xh.to(dtype).float(), rtol=2e-2, atol=2e-1)

    dx = fl.dropout_dgrad_x(ds, a, p, seed)
    ref_dx = torch.where(keep, (ds.float() @ a.float()) * inv_keep, torch.zeros((), device="cuda"))
    torch.testing.assert_close(dx.float(), ref_dx, rtol=2e-2, atol=2e-2)
    assert torch.all(dx[~keep] == 0), "dropped positions must receive exactly zero gradient"


@GPU
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_function_with_dropout_matches_stock_math(dtype):
    """End to end through FusedLoRAFunction (fused dropout GEMMs) vs fp32 reference with the same mask."""
    t, k, n, r, p, seed, scale = 512, 640, 768, 16, 0.1, 99, 2.0
    g = torch.Generator(device="cpu").manual_seed(1)

    def mk(*sh, s=1.0):
        return (torch.randn(*sh, generator=g) * s).to("cuda", dtype)

    x, y0 = mk(t, k, s=0.5), mk(t, n)
    a, b = mk(r, k, s=0.1).requires_grad_(True), mk(n, r, s=0.1).requires_grad_(True)
    x.requires_grad_(True)
    dy = mk(t, n, s=0.5)

    out = fl.FusedLoRAFunction.apply(y0.clone(), x, a, b, scale, p, seed)
    out.backward(dy)

    keep, inv_keep, xh = _ref_fwd_bwd(x.detach(), a, b, None, p, seed)
    xh = xh.requires_grad_(True)
    af, bf = a.detach().float().requires_grad_(True), b.detach().float().requires_grad_(True)
    ref = y0.float() + (xh @ af.t() @ bf.t()) * scale
    ref.backward(dy.float())
    torch.testing.assert_close(out.float(), ref.detach(), rtol=3e-2, atol=3e-2)
    ref_dx = torch.where(keep, xh.grad * inv_keep, torch.zeros((), device="cuda"))  # d wrt x
    torch.testing.assert_close(x.grad.float(), ref_dx, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(a.grad.float(), af.grad, rtol=5e-2, atol=0.5)
    torch.testing.assert_close(b.grad.float(), bf.grad, rtol=5e-2, atol=0.5)


@GPU
def test_dropout_gemm_is_deterministic_and_seed_sensitive():
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    s1 = fl.dropout_down_proj(x, a, 0.1, 7)
    s2 = fl.dropout_down_proj(x, a, 0.1, 7)
    s3 = fl.dropout_down_proj(x, a, 0.1, 8)
    assert torch.equal(s1, s2)
    assert not torch.equal(s1, s3)


@GPU
def test_fused_dropout_gemm_can_be_disabled(monkeypatch):
    """With the switch off, FusedLoRAFunction must not launch the dropout GEMM kernels, and the torch dropout
    path must still give the stock math (same mask, as the hash is shared)."""
    monkeypatch.setattr(fl, "USE_FUSED_DROPOUT_GEMM", False)

    def no_kernel(*a, **k):
        raise AssertionError("dropout GEMM kernel launched although PRIMUS_FUSED_LORA_DROPOUT_GEMM is off")

    for name in ("_down_proj", "_wgrad_a", "_dgrad_x"):
        monkeypatch.setattr(fl, name, no_kernel)
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    assert not fl.can_use_dropout_gemm(x, a)

    t, k, n, r, p, seed, scale = 256, 384, 512, 16, 0.1, 99, 2.0
    g = torch.Generator(device="cpu").manual_seed(2)

    def mk(*sh, s=1.0):
        return (torch.randn(*sh, generator=g) * s).to("cuda", torch.bfloat16)

    x, y0 = mk(t, k, s=0.5).requires_grad_(True), mk(t, n)
    a, b = mk(r, k, s=0.1).requires_grad_(True), mk(n, r, s=0.1).requires_grad_(True)
    dy = mk(t, n, s=0.5)
    out = fl.FusedLoRAFunction.apply(y0.clone(), x, a, b, scale, p, seed)
    out.backward(dy)

    keep, inv_keep, xh = _ref_fwd_bwd(x.detach(), a, b, None, p, seed)
    xh = xh.requires_grad_(True)
    af, bf = a.detach().float().requires_grad_(True), b.detach().float().requires_grad_(True)
    ref = y0.float() + (xh @ af.t() @ bf.t()) * scale
    ref.backward(dy.float())
    torch.testing.assert_close(out.float(), ref.detach(), rtol=3e-2, atol=3e-2)
    ref_dx = torch.where(keep, xh.grad * inv_keep, torch.zeros((), device="cuda"))
    torch.testing.assert_close(x.grad.float(), ref_dx, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(a.grad.float(), af.grad, rtol=5e-2, atol=0.5)
    torch.testing.assert_close(b.grad.float(), bf.grad, rtol=5e-2, atol=0.5)


@pytest.mark.parametrize(
    "value,expected",
    [(None, True), ("", True), ("1", True), ("true", True), ("0", False), ("false", False), ("OFF", False),
     (" no ", False)],
)  # fmt: skip
def test_dropout_gemm_switch_parsing(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("PRIMUS_FUSED_LORA_DROPOUT_GEMM", raising=False)
    else:
        monkeypatch.setenv("PRIMUS_FUSED_LORA_DROPOUT_GEMM", value)
    assert fl._env_flag("PRIMUS_FUSED_LORA_DROPOUT_GEMM") is expected
