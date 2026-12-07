###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The carrier trick of ``primus_perf.wan_fused_gelu_bwd_bias``: gelu(linear(x, W, bias.detach())) with the bias gradient
taken
from the GELU backward must give every gradient of the stock ``gelu(linear(x, W, bias))``, and the bias exactly once.
The CPU tests replace the Turbo op by an eager reference with the same contract; the GPU test runs the real op."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.nn.functional as F  # noqa: E402

from primus.backends.automodel.models.wan import (  # noqa: E402
    fused_gelu_bwd_bias as mod,
)


def _eager_gelu_bwd_bias(grad, h):
    with torch.enable_grad():
        h32 = h.detach().float().requires_grad_()
        out = F.gelu(h32, approximate="tanh")
        (gh,) = torch.autograd.grad(out, h32, grad.float())
    gh = gh.to(h.dtype)
    return gh, gh.float().sum(0)


@pytest.fixture(autouse=True)
def _eager_op(monkeypatch):
    monkeypatch.setattr(mod, "_gelu_bwd_bias", _eager_gelu_bwd_bias)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gradients_match_stock_and_bias_counted_once(dtype):
    torch.manual_seed(0)
    Carry = mod._make_function()
    x = torch.randn(2, 12, 16, dtype=dtype, requires_grad=True)
    w = torch.randn(32, 16, dtype=dtype, requires_grad=True)
    b = torch.randn(32, dtype=dtype, requires_grad=True)
    g = torch.randn(2, 12, 32, dtype=dtype)

    ref_x, ref_w, ref_b = (t.detach().clone().requires_grad_() for t in (x, w, b))
    F.gelu(F.linear(ref_x, ref_w, ref_b), approximate="tanh").backward(g)

    h = F.linear(x, w, b.detach())
    Carry.apply(h, b).backward(g)

    tol = dict(rtol=3e-2, atol=3e-2) if dtype == torch.bfloat16 else dict(rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, ref_x.grad, **tol)
    torch.testing.assert_close(w.grad, ref_w.grad, **tol)
    torch.testing.assert_close(b.grad, ref_b.grad, **tol)


@pytest.fixture(autouse=True)
def _enabled(set_option):
    set_option("primus_perf.wan_fused_gelu_bwd_bias", True)


@pytest.fixture
def installed(monkeypatch):
    """``install()`` against a stand-in Primus-Turbo with the op; GELU.forward restored afterwards."""
    from diffusers.models import activations

    monkeypatch.setattr(activations.GELU, "forward", activations.GELU.forward)
    monkeypatch.setattr(mod, "turbo_ops", lambda tag, *names: SimpleNamespace(gelu_tanh_backward_bias=None))
    assert mod.install() is True
    return activations


def test_install_is_idempotent_and_falls_back_on_cpu(installed):
    assert mod.install() is False
    module = installed.GELU(8, 16, approximate="tanh")
    x = torch.randn(2, 4, 8)
    torch.testing.assert_close(module(x), F.gelu(module.proj(x), approximate="tanh"))  # CPU: stock path


def test_declines_without_the_turbo_op(monkeypatch, caplog):
    from diffusers.models import activations

    original = activations.GELU.forward
    monkeypatch.setattr(activations.GELU, "forward", original)
    monkeypatch.setattr(mod, "turbo_ops", lambda tag, *names: None)
    assert mod.install() is False
    assert activations.GELU.forward is original


def test_declines_a_replaced_forward(monkeypatch, caplog):
    from diffusers.models import activations

    def other(self, hidden_states):
        return hidden_states

    monkeypatch.setattr(activations.GELU, "forward", other)
    monkeypatch.setattr(mod, "turbo_ops", lambda tag, *names: SimpleNamespace(gelu_tanh_backward_bias=None))
    with caplog.at_level("WARNING"):
        assert mod.install() is False
    assert activations.GELU.forward is other
    assert "not the diffusers code" in caplog.text


class TestEligibility:
    """The wrapper calls the linear on ``proj.weight`` itself, so a projection it would bypass must be declined."""

    X = SimpleNamespace(dtype=torch.bfloat16, is_cuda=True)  # _eligible reads only these two of the input

    def _module(self):
        from diffusers.models import activations

        return activations.GELU(8, 16, approximate="tanh").to(torch.bfloat16)

    def _kept_forward(self):
        from primus.backends.automodel.models.wan import kept_linear

        return kept_linear._kept_forward

    def test_plain_and_kept_projections_qualify(self):
        from primus.backends.automodel.models.wan import kept_linear

        module = self._module()
        assert mod._eligible(module, self.X, self._kept_forward())
        assert kept_linear.route(module.proj)
        assert mod._eligible(module, self.X, self._kept_forward())

    @pytest.mark.parametrize("how", ["full_backward_hook", "backward_pre_hook"])
    def test_a_projection_with_backward_hooks_is_declined(self, how):
        """The wrapper takes the bias gradient from the fused op, so a backward hook on the projection would be skipped."""
        module = self._module()
        if how == "full_backward_hook":
            module.proj.register_full_backward_hook(lambda *a: None)
        else:
            module.proj.register_full_backward_pre_hook(lambda *a: None)
        assert not mod._eligible(module, self.X, self._kept_forward())

    def test_a_projection_with_forward_hooks_is_declined(self):
        module = self._module()
        module.proj.register_forward_pre_hook(lambda *a: None)
        assert not mod._eligible(module, self.X, self._kept_forward())

    def test_a_projection_with_a_foreign_forward_is_declined(self):
        module = self._module()
        module.proj.forward = lambda x: x
        assert not mod._eligible(module, self.X, self._kept_forward())

    def test_cpu_inputs_and_tanh_less_gelu_are_declined(self):
        module = self._module()
        assert not mod._eligible(
            module, SimpleNamespace(dtype=torch.bfloat16, is_cuda=False), self._kept_forward()
        )
        module.approximate = "none"
        assert not mod._eligible(module, self.X, self._kept_forward())


@pytest.mark.parametrize("route", [False, True])
def test_installed_wrapper_matches_stock_gradients(installed, monkeypatch, route):
    """The installed GELU.forward (plain and kept-linear projection) against diffusers' forward. CPU: the device
    check is lifted and the Turbo op is the eager reference."""
    from primus.backends.automodel.models.wan import kept_linear

    eligible = mod._eligible
    monkeypatch.setattr(
        mod, "_eligible", lambda m, x, kept: eligible(m, SimpleNamespace(dtype=x.dtype, is_cuda=True), kept)
    )
    torch.manual_seed(0)
    module = installed.GELU(16, 32, approximate="tanh").to(torch.bfloat16)
    ref = installed.GELU(16, 32, approximate="tanh").to(torch.bfloat16)
    ref.load_state_dict(module.state_dict())
    if route:
        assert kept_linear.route(module.proj)
    x = torch.randn(2, 12, 16, dtype=torch.bfloat16)
    g = torch.randn(2, 12, 32, dtype=torch.bfloat16)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    out = module(xa)
    want = F.gelu(F.linear(xb, ref.proj.weight, ref.proj.bias), approximate="tanh")
    torch.testing.assert_close(out, want)
    out.backward(g)
    want.backward(g)
    tol = dict(rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(xa.grad, xb.grad, **tol)
    torch.testing.assert_close(module.proj.weight.grad, ref.proj.weight.grad, **tol)
    torch.testing.assert_close(module.proj.bias.grad, ref.proj.bias.grad, **tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_installed_wrapper_with_the_turbo_op_on_gpu(monkeypatch):
    from diffusers.models import activations

    try:
        import primus_turbo.pytorch.ops as ops
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"primus_turbo unavailable: {exc}")
    if not hasattr(ops, "gelu_tanh_backward_bias"):
        pytest.skip("primus_turbo without gelu_tanh_backward_bias")
    monkeypatch.setattr(activations.GELU, "forward", activations.GELU.forward)
    monkeypatch.setattr(mod, "_gelu_bwd_bias", None)
    assert mod.install() is True
    torch.manual_seed(0)
    module = activations.GELU(64, 256, approximate="tanh").to("cuda", torch.bfloat16)
    x = torch.randn(2, 40, 64, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(2, 40, 256, dtype=torch.bfloat16, device="cuda")
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    w, b = (t.detach().clone().requires_grad_() for t in (module.proj.weight, module.proj.bias))
    out = module(xa)
    want = F.gelu(F.linear(xb, w, b), approximate="tanh")
    torch.testing.assert_close(out, want)
    out.backward(g)
    want.backward(g)
    tol = dict(rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(xa.grad, xb.grad, **tol)
    torch.testing.assert_close(module.proj.weight.grad, w.grad, **tol)
    torch.testing.assert_close(module.proj.bias.grad, b.grad, **tol)
