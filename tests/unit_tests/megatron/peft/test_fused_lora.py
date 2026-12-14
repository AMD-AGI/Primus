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
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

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
    out = fl.FusedLoRAFunction.apply(fus_in[0], y_in, fus_in[2], fus_in[3], scale, p, seed)
    assert out.data_ptr() == y_in.data_ptr(), "adapter output must land in the base output buffer"
    out.backward(dy)

    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    for name, f, r_ in zip(("dx", "dy0", "dA", "dB"), fus_in, ref_in):
        torch.testing.assert_close(f.grad, r_.grad, rtol=1e-4, atol=1e-5, msg=lambda m: f"{name}: {m}")


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck_float64(device):
    x, y0, a, b = (t.double().requires_grad_(True) for t in _make(device, torch.float32, T=6, k=5, n=7, r=3))

    def fn(x, y0, a, b):
        return fl.FusedLoRAFunction.apply(x, y0 * 1.0, a, b, 1.5, 0.0, 0)

    assert torch.autograd.gradcheck(fn, (x, y0, a, b), eps=1e-6, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_frozen_base_only_adapter_gets_grads(device):
    """The real use case: base output carries no grad, only A / B are trainable."""
    x, y0, a, b = _make(device, torch.float32)
    a.requires_grad_(True)
    b.requires_grad_(True)
    out = fl.FusedLoRAFunction.apply(x, y0, a, b, 1.0, 0.0, 0)
    out.sum().backward()
    assert a.grad is not None and b.grad is not None
    assert x.grad is None


@pytest.mark.parametrize("device", DEVICES)
def test_3d_sbh_layout(device):
    """Megatron activations are [s, b, h]; the 2-D flattening must not change results."""
    x, y0, a, b = _make(device, torch.float32, T=24)
    x3, y3 = x.view(6, 4, -1), y0.view(6, 4, -1)
    ref = _reference(x, y0, a, b, 1.0).view(6, 4, -1)
    out = fl.FusedLoRAFunction.apply(x3, y3.clone(), a, b, 1.0, 0.0, 0)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_base_output_view_created_under_no_grad(device):
    """v26.9 regression: the base output is a view made under no_grad.  In-place accumulation
    into such a view is rejected by autograd, so the kernel must write to a fresh tensor."""
    x, y0, a, b = _make(device, torch.float32, T=64, n=80)
    a.requires_grad_(True)
    b.requires_grad_(True)
    with torch.no_grad():
        big = torch.zeros(2 * y0.shape[0], y0.shape[1], device=device)
        big[: y0.shape[0]] = y0
        y_view = big[: y0.shape[0]]  # view created under no_grad, as in the failing run
    ref = _reference(x, y0, a, b, 1.5)
    out = fl.FusedLoRAFunction.apply(x, y_view, a, b, 1.5, 0.0, 0)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    out.sum().backward()
    assert a.grad is not None and b.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bf16_not_less_accurate_than_unfused_on_gpu():
    """Fused accumulates S@B^T into Y0 with one rounding; the stock path rounds three times."""
    x, y0, a, b = _make("cuda", torch.bfloat16, T=256, k=512, n=768, r=32)
    ref = _reference(x.float(), y0.float(), a.float(), b.float(), 1.5)
    unfused = _reference(x, y0, a, b, 1.5).float()
    fused = fl.FusedLoRAFunction.apply(x, y0.clone(), a, b, 1.5, 0.0, 0).float()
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


def _adapter(**kw):
    ns = SimpleNamespace(
        use_a2a=False,
        disable_sequence_parallel_comm=True,
        activation=nn.Identity(),
        config=SimpleNamespace(cpu_offloading=False),
        linear_in=SimpleNamespace(weight=torch.zeros(8, 16)),
        linear_out=SimpleNamespace(weight=torch.zeros(32, 8)),
    )
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_can_use_fused_lora_gating():
    ok = dict(is_expert=False, tp_size=1)
    assert fl.can_use_fused_lora(_adapter(), **ok)
    assert not fl.can_use_fused_lora(_adapter(), is_expert=True, tp_size=1)
    assert not fl.can_use_fused_lora(_adapter(), is_expert=False, tp_size=2)
    assert not fl.can_use_fused_lora(_adapter(use_a2a=True), **ok)
    assert not fl.can_use_fused_lora(_adapter(activation=nn.SiLU()), **ok)
    assert not fl.can_use_fused_lora(_adapter(disable_sequence_parallel_comm=False), **ok)
