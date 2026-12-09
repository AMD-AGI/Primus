###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests: a compiled block inside a keep-policy wrapper hands the recompute the kept output it computed.

WHY THIS TEST EXISTS:
  The keep policy (``apply_keeping_self_attention``) runs eagerly around each compiled block and holds the
  tensor a kept op returned. Inductor sees that tensor die inside the block and, with its in-place and buffer
  reuse on, may write a later kernel's result into it: a kept projection followed by its bias add and an
  activation got ``out + bias`` written into the kept output, and the recompute added the bias again. The loss
  barely moves over a short run, so only a gradient comparison shows it. The policy turns both reuses off; the
  GPU test fails without that (on CPU, Inductor does not reuse the buffer in this block, so the CPU test
  checks the setting only).

Needs torch and AutoModel's activation-checkpointing module; the gradient test needs a GPU.
"""

import pytest

torch = pytest.importorskip("torch")
helpers = pytest.importorskip("nemo_automodel.components.distributed.activation_checkpointing")

import torch._inductor.config as inductor_config  # noqa: E402
from torch import nn  # noqa: E402

from primus.backends.automodel.distributed import (  # noqa: E402
    activation_checkpointing as ac,
)

KEPT_OPS = ("primus_ac_reuse_test.two_output_linear.default",)


@torch.library.custom_op("primus_ac_reuse_test::two_output_linear", mutates_args=())
def two_output_linear(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x @ weight.T`` and a scalar, like a delayed-scaling FP8 linear that also returns its scale."""
    return x @ weight.t(), x.abs().amax()


@two_output_linear.register_fake
def _two_output_linear_fake(x, weight):
    return x.new_empty((*x.shape[:-1], weight.shape[0])), x.new_empty(())


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad, _):
    x, weight = ctx.saved_tensors
    return grad @ weight, grad.t() @ x


two_output_linear.register_autograd(_backward, setup_context=_setup_context)


class _Block(nn.Module):
    """A kept projection, its bias added outside the op, then GELU and a plain down-projection."""

    def __init__(self):
        super().__init__()
        self.attn1 = nn.Module()
        self.up = nn.Linear(64, 256)
        self.down = nn.Linear(256, 64)

    def forward(self, x):
        out, _ = torch.ops.primus_ac_reuse_test.two_output_linear(x, self.up.weight)
        return x + self.down(nn.functional.gelu(out + self.up.bias, approximate="tanh"))


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@pytest.fixture
def reuse_on(monkeypatch):
    """Inductor's defaults, restored after the test (the policy changes the process-wide config)."""
    monkeypatch.setattr(inductor_config, "inplace_buffers", True)
    monkeypatch.setattr(inductor_config, "allow_buffer_reuse", True)


def test_keeping_turns_off_inductor_buffer_reuse(reuse_on):
    ac.apply_keeping_self_attention(helpers, _Model(), ("blocks",), log_prefix="[test]", extra_ops=KEPT_OPS)
    assert not inductor_config.inplace_buffers
    assert not inductor_config.allow_buffer_reuse


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_compiled_block_hands_back_the_kept_output_it_computed(reuse_on):
    """Inner-compiled blocks under the keep policy: gradients bit-identical to the same blocks compiled
    without checkpointing (with Inductor's reuse on, the up-projection's and the input's gradients differ)."""

    def grads(model, x):
        x = x.clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        model(x).float().square().sum().backward()
        return [x.grad] + [p.grad for p in model.parameters()]

    torch.manual_seed(0)
    reference = _Model().to("cuda", torch.bfloat16)
    keep = _Model().to("cuda", torch.bfloat16)
    keep.load_state_dict(reference.state_dict())
    ac.apply_keeping_self_attention(helpers, keep, ("blocks",), log_prefix="[test]", extra_ops=KEPT_OPS)
    torch._dynamo.reset()
    for block in reference.blocks:
        block.compile()
    for block in keep.blocks:
        block._checkpoint_wrapped_module.compile()  # as AutoModel's per-layer compile does for plain wrappers
    x = torch.randn(512, 64, device="cuda", dtype=torch.bfloat16)
    try:
        for got, want in zip(grads(keep, x), grads(reference, x)):
            assert torch.equal(got, want)
    finally:
        torch._dynamo.reset()
