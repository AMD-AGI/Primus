###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion::kept_linear``: this backend's own copy of the AutoModel backend's kept linear (CPU). The op is the
linear, its name is in this backend's namespace, and a run with ``keep_ffn_up_outputs`` does not import
``primus.backends.automodel`` (importing it registers the AutoModel adapter), so the two backends load in one process."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    kept_linear,
    selective_ac,
)

ROOT = Path(__file__).resolve().parents[6]

#: a keep-key run: the tiny Wan with activation checkpointing and ``keep_ffn_up_outputs`` (eager, forward and backward)
KEEP_RUN = """
import sys

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed import fsdp
from primus.backends.diffusion.diffusers.models.wan.model import PrimusWanTransformer

options.load({"primus_diffusion_parallel": {"activation_checkpointing": True, "keep_ffn_up_outputs": True}})
model = PrimusWanTransformer(
    patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
    text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2,
)
model = fsdp.apply_activation_checkpointing(model)
out = model(
    hidden_states=torch.randn(1, 4, 2, 4, 4), timestep=torch.tensor([10.0]),
    encoder_hidden_states=torch.randn(1, 5, 16), return_dict=False,
)[0]
out.square().sum().backward()
assert [m for m in model.modules() if getattr(m, "_primus_ac_routed", False)], "no linear was routed"
"""


def _run(code):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600
    )


def test_the_op_is_registered_in_this_backends_namespace_and_the_policy_names_it():
    assert selective_ac.KEPT_LINEAR_OPS == ("primus_diffusion.kept_linear",)
    assert selective_ac.resolve_ops(selective_ac.KEPT_LINEAR_OPS) == {
        torch.ops.primus_diffusion.kept_linear.default
    }
    assert kept_linear.KEPT_LINEAR_OPS == ("primus_diffusion.kept_linear.default",)


@pytest.mark.parametrize("bias", [True, False])
def test_the_op_is_the_linear_forward_and_backward(bias):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    w = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    b = torch.randn(7, dtype=torch.float64, requires_grad=True) if bias else None
    ref_x, ref_w, ref_b = (
        t.detach().clone().requires_grad_(True) if t is not None else None for t in (x, w, b)
    )
    out = torch.ops.primus_diffusion.kept_linear(x, w, b)
    ref = F.linear(ref_x, ref_w, ref_b)
    torch.testing.assert_close(out, ref)
    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(x.grad, ref_x.grad)
    torch.testing.assert_close(w.grad, ref_w.grad)
    if bias:
        torch.testing.assert_close(b.grad, ref_b.grad)


class _Ctx:
    """The autograd context of the op, as ``_setup_context`` and ``_backward`` use it."""

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors


def _backward_grads(x, w, bias, grad):
    ctx = _Ctx()
    kept_linear._setup_context(ctx, (x, w, bias), None)
    ctx.needs_input_grad = (True, True, True)  # the op itself must not make a bias gradient nobody asked for
    return kept_linear._backward(ctx, grad)


def test_the_bias_gradient_is_only_made_when_the_bias_asks_for_one():
    torch.manual_seed(0)
    x, w, grad = torch.randn(4, 5), torch.randn(3, 5), torch.randn(4, 3)
    # a bias that does not ask for a gradient: the op returns none for it (and the gradients of x and w as usual)
    grad_x, grad_w, grad_b = _backward_grads(x, w, torch.randn(3), grad)
    assert grad_b is None and grad_x is not None and grad_w is not None
    assert _backward_grads(x, w, None, grad)[2] is None
    # a bias that does ask: the column sum of the output gradient
    torch.testing.assert_close(
        _backward_grads(x, w, torch.randn(3).requires_grad_(True), grad)[2], grad.sum(0)
    )
    # through autograd: x and w get their gradients next to a bias that does not require one
    xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    torch.ops.primus_diffusion.kept_linear(xg, wg, torch.randn(3)).sum().backward()
    assert xg.grad is not None and wg.grad is not None


def test_the_fake_has_the_linears_output_shape():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        out = torch.ops.primus_diffusion.kept_linear(torch.empty(2, 3, 5), torch.empty(7, 5), None)
    assert tuple(out.shape) == (2, 3, 7)


def test_autocast_casts_the_inputs_as_nn_linear_does():
    x, w, b = torch.randn(4, 5), torch.randn(3, 5), torch.randn(3)
    assert kept_linear._autocast(x, w, b)[0] is x  # no autocast region: the inputs are untouched
    with torch.autocast("cpu", torch.bfloat16):
        cast = kept_linear._autocast(x, w, b)
    assert {t.dtype for t in cast} == {torch.bfloat16}


def test_a_keep_run_does_not_import_the_automodel_backend():
    result = _run(
        KEEP_RUN + "\nassert not [m for m in sys.modules if m.startswith('primus.backends.automodel')]\n"
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_both_backends_load_in_one_process_with_their_own_op():
    code = (
        KEEP_RUN
        + """
from primus.backends.automodel.models.wan import kept_linear as automodel_kept_linear  # noqa: F401

assert torch.ops.primus_automodel.kept_linear.default is not torch.ops.primus_diffusion.kept_linear.default
"""
    )
    result = _run(code)
    assert result.returncode == 0, result.stdout + result.stderr
