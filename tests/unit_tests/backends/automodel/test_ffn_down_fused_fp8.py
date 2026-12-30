###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""primus_automodel::ffn_down_gated_residual_fp8 against the unfused FP8 FFN-down + gated residual (GPU), and how
``ffn_down_fused`` takes a traceable FP8 down-projection: eligibility, dispatch, the kept-op list, the fake (CPU)."""
import pytest
import torch


def _gpu():
    if not torch.cuda.is_available():
        return False, "no GPU"
    try:
        import primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl  # noqa: F401
    except ImportError as e:
        return False, str(e)
    return True, ""


_OK, _WHY = _gpu()
gpu = pytest.mark.skipif(not _OK, reason=f"needs a GPU and Primus-Turbo: {_WHY}")


def _linear(f, d, dgrad_nt):
    from primus_turbo.pytorch.core.low_precision import Format

    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        TraceableFloat8Linear,
    )

    return TraceableFloat8Linear(
        f, d, bias=True, fp8_format=Format.HYBRID, dgrad_nt=dgrad_nt, device="cuda", dtype=torch.bfloat16
    )


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


@gpu
@pytest.mark.parametrize("dgrad_nt", [False, True])
def test_matches_unfused(dgrad_nt):
    from primus.backends.automodel.models.wan import ffn_down_fused_fp8

    torch.manual_seed(0)
    b, s, f, d = 2, 384, 1024, 512
    lin = _linear(f, d, dgrad_nt)
    a = torch.randn(b, s, f, device="cuda", dtype=torch.bfloat16)
    resid = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(b, 1, d, device="cuda", dtype=torch.float32) * 0.5
    g = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)

    def unfused(a, resid, gate):
        return (resid.float() + lin(a).float() * gate).type_as(resid)

    def fused(a, resid, gate):
        return ffn_down_fused_fp8.call(lin, a, resid, gate)

    grads = []
    for fn in (unfused, fused):
        ins = [t.clone().requires_grad_(True) for t in (a, resid, gate)]
        lin.weight.grad = None
        lin.bias.grad = None
        out = fn(*ins)
        out.backward(g)
        grads.append(
            [out.detach()] + [t.grad for t in ins] + [lin.weight.grad.clone(), lin.bias.grad.clone()]
        )
    (o0, a0, r0, gt0, w0, b0), (o1, a1, r1, gt1, w1, b1) = grads
    assert torch.equal(o0, o1), "forward differs"
    assert torch.equal(a0, a1), "input gradient differs"
    assert torch.equal(r0, r1), "residual gradient differs"
    assert _rel(b1, b0) < 1e-3, "bias gradient"
    # The weight and gate gradients round differently from the unfused block's (the fused backward quantizes g and
    # applies the gate after the GEMM; the unfused one quantizes g * gate), so both are compared with fp32 math on the
    # same inputs: the fused weight gradient must be as accurate as the unfused one, and the gate gradient, which the
    # fused op takes from FP8 products instead of the bf16 projection output, within twice its error.
    dy = g.float() * gate
    w_exact = torch.einsum("bsd,bsf->df", dy, a.float())
    y = a.float() @ lin.weight.float().t() + lin.bias.float()
    gate_exact = (g.float() * y).sum(1, keepdim=True)
    assert _rel(w1, w_exact) <= 1.1 * _rel(
        w0, w_exact
    ), f"weight gradient {_rel(w1, w_exact)} vs {_rel(w0, w_exact)}"
    assert _rel(gt1, gate_exact) <= 2.0 * _rel(
        gt0, gate_exact
    ), f"gate gradient {_rel(gt1, gate_exact)} vs {_rel(gt0, gate_exact)}"


@gpu
def test_compiles():
    from primus.backends.automodel.models.wan import ffn_down_fused_fp8

    torch.manual_seed(1)
    b, s, f, d = 2, 256, 512, 256
    lin = _linear(f, d, False)
    a = torch.randn(b, s, f, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    resid = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(b, 1, d, device="cuda", dtype=torch.float32)
    torch._dynamo.reset()
    out = torch.compile(lambda a: ffn_down_fused_fp8.call(lin, a, resid, gate), fullgraph=True)(a)
    out.float().sum().backward()
    assert torch.isfinite(a.grad).all()


def _traceable(dtype=torch.bfloat16):
    from torch import nn

    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        TraceableFloat8Linear,
    )

    # Eligibility reads only the class and the weight; the constructor needs Primus-Turbo, which queries the
    # device when it is imported.
    linear = TraceableFloat8Linear.__new__(TraceableFloat8Linear)
    nn.Module.__init__(linear)
    linear.weight = nn.Parameter(torch.empty(4, 8, dtype=dtype))
    return linear


def _block(down, dropout=None):
    """A block with diffusers' own FeedForward (the fused path takes no subclass), its layers replaced."""
    from types import SimpleNamespace

    FeedForward = pytest.importorskip("diffusers.models.attention").FeedForward
    ffn = FeedForward(4, inner_dim=8, activation_fn="gelu-approximate")
    if dropout is not None:
        ffn.net[1] = dropout
    ffn.net[2] = down
    return SimpleNamespace(ffn=ffn)


def test_only_bf16_traceable_fp8_linears_are_eligible():
    from primus.backends.automodel.models.wan import ffn_down_fused_fp8

    assert ffn_down_fused_fp8.eligible_linear(_traceable())
    assert not ffn_down_fused_fp8.eligible_linear(_traceable(torch.float32))
    assert not ffn_down_fused_fp8.eligible_linear(torch.nn.Linear(8, 4, dtype=torch.bfloat16))


def test_the_ffn_down_decision_takes_a_traceable_fp8_down_projection():
    from primus.backends.automodel.models.wan import ffn_down_fused

    assert ffn_down_fused.down_projection_ok(_block(_traceable()))
    assert ffn_down_fused.down_projection_ok(_block(torch.nn.Linear(8, 4, dtype=torch.bfloat16)))
    assert not ffn_down_fused.down_projection_ok(_block(_traceable(torch.float32)))
    assert not ffn_down_fused.down_projection_ok(_block(_traceable(), dropout=torch.nn.Dropout(0.1)))
    hooked = _traceable()
    hooked.register_forward_hook(lambda *a: None)
    assert not ffn_down_fused.down_projection_ok(_block(hooked))


def test_run_sends_a_traceable_fp8_down_projection_to_the_fp8_op(monkeypatch):
    from primus.backends.automodel.models.wan import ffn_down_fused, ffn_down_fused_fp8

    calls = []
    monkeypatch.setattr(ffn_down_fused, "_state", {"in_use": True, "op": lambda *a: calls.append("bf16")})
    monkeypatch.setattr(ffn_down_fused_fp8, "call", lambda *a: calls.append("fp8"))
    ffn_down_fused.run(_traceable(), None, None, None)
    ffn_down_fused.run(torch.nn.Linear(8, 4, dtype=torch.bfloat16), None, None, None)
    assert calls == ["fp8", "bf16"]


def test_call_passes_the_linears_formats_backend_and_layout(monkeypatch):
    from primus.backends.automodel.models.wan import ffn_down_fused_fp8

    linear = _traceable()
    linear.bias = None
    linear._fwd_dtype, linear._bwd_dtype, linear._backend, linear.dgrad_nt = "fwd", "bwd", 7, True
    seen = []
    monkeypatch.setattr(ffn_down_fused_fp8, "ffn_down_gated_residual_fp8", lambda *a: seen.append(a))
    ffn_down_fused_fp8.call(linear, "a", "resid", "gate")
    assert seen == [("a", linear.weight, None, "resid", "gate", "fwd", "bwd", 7, True)]


def test_the_fp8_op_is_registered_for_the_checkpoint_policy():
    from primus.backends.automodel.distributed import activation_checkpointing as ac
    from primus.backends.automodel.models.wan import ffn_down_fused, ffn_down_fused_fp8

    assert set(ffn_down_fused_fp8.KEPT_OPS) <= set(ffn_down_fused.KEPT_OPS)
    assert len(ac.resolve_ops(ffn_down_fused_fp8.KEPT_OPS)) == 1


def test_the_fake_has_the_residual_shape():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from primus.backends.automodel.models.wan import (  # noqa: F401  registers the op
        ffn_down_fused_fp8,
    )

    with FakeTensorMode():
        a = torch.empty(2, 6, 8, dtype=torch.bfloat16)
        w = torch.empty(4, 8, dtype=torch.bfloat16)
        resid = torch.empty(2, 6, 4, dtype=torch.bfloat16)
        gate = torch.empty(2, 1, 4, dtype=torch.float32)
        out = torch.ops.primus_automodel.ffn_down_gated_residual_fp8(
            a, w, None, resid, gate, torch.float8_e4m3fn, torch.float8_e5m2, 0, False
        )
    assert out.shape == resid.shape and out.dtype == resid.dtype


class _CountOp(torch.utils._python_dispatch.TorchDispatchMode):
    """Counts the FP8 op's real executions: installed outside the checkpoint, it sees a recompute only when the keep
    policy did not hand back the saved output."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) == "primus_automodel.ffn_down_gated_residual_fp8.default":
            self.n += 1
        return func(*args, **(kwargs or {}))


@gpu
def test_the_keep_policy_keeps_the_fp8_op_output_through_the_recompute():
    """Under full activation checkpointing with the keep policy the FP8 op runs once per block (its output kept)
    instead of twice, with the gradients of an unwrapped model."""
    helpers = pytest.importorskip("nemo_automodel.components.distributed.activation_checkpointing")
    from primus.backends.automodel.distributed import activation_checkpointing as ac
    from primus.backends.automodel.models.wan import ffn_down_fused_fp8

    d, f = 256, 512

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(d, f, device="cuda", dtype=torch.bfloat16)
            self.down = _linear(f, d, dgrad_nt=False)
            self.gate = torch.nn.Parameter(torch.randn(1, 1, d, device="cuda") * 0.5)

        def forward(self, x):
            a = torch.nn.functional.gelu(self.up(x), approximate="tanh")
            gate = self.gate.expand(x.shape[0], 1, d).contiguous()
            return ffn_down_fused_fp8.call(self.down, a, x, gate)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(_Block() for _ in range(2))

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    torch.manual_seed(0)
    reference, full, keep = _Model(), _Model(), _Model()
    full.load_state_dict(reference.state_dict())
    keep.load_state_dict(reference.state_dict())
    helpers.apply_full_layer_checkpointing_to_layers(full, list(full.blocks))
    ac.apply_keeping_self_attention(
        helpers, keep, ("blocks",), log_prefix="[test]", extra_ops=ffn_down_fused_fp8.KEPT_OPS
    )
    x0 = torch.randn(2, 128, d, device="cuda", dtype=torch.bfloat16)

    def run(model):
        x = x0.clone().requires_grad_()
        with _CountOp() as count:
            model(x).float().square().sum().backward()
        return count.n, [x.grad] + [p.grad for p in model.parameters()]

    n_ref, grads_ref = run(reference)
    n_full, grads_full = run(full)
    n_keep, grads_keep = run(keep)
    assert (n_ref, n_full, n_keep) == (2, 4, 2)
    for g_ref, g_full, g_keep in zip(grads_ref, grads_full, grads_keep):
        torch.testing.assert_close(g_full, g_ref)
        torch.testing.assert_close(g_keep, g_ref)
