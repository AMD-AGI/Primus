###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
All Flux single blocks share one compiled graph under per-block torch.compile.

The first single block used to receive the text context and concatenate it
itself while the others got context=None, so the single block's forward was
compiled twice. DiffusionTransformerBlock now does the concatenation before
that block. These tests check that the arithmetic is unchanged (bitwise in
eager mode, and against eager in compiled mode) and that one graph fewer is
compiled.
"""

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.core.models.diffusion.common.normalization import AdaLN
from primus.backends.megatron.core.models.diffusion.flux.config import FluxConfig
from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
    FluxSingleTransformerBlock,
)
from primus.backends.megatron.core.models.diffusion.flux.model import Flux

NUM_JOINT = 2
NUM_SINGLE = 3


def _build(**overrides):
    config = FluxConfig(
        num_joint_layers=NUM_JOINT,
        num_single_layers=NUM_SINGLE,
        hidden_size=64,
        num_attention_heads=2,
        ffn_hidden_size=256,
        in_channels=4,
        context_dim=16,
        vec_in_dim=16,
        model_channels=16,
        axes_dim=(8, 12, 12),
        transformer_impl="local",
        # The flash-attention path needs a 16-bit dtype.
        params_dtype=torch.bfloat16,
        bf16=True,
        **overrides,
    )
    torch.manual_seed(0)
    return Flux(config).cuda().bfloat16()


def _inputs():
    g = torch.Generator(device="cuda").manual_seed(1)
    batch, s_img, s_txt = 2, 16, 8
    img = torch.randn(s_img, batch, 4, device="cuda", generator=g).bfloat16()
    txt = torch.randn(s_txt, batch, 16, device="cuda", generator=g).bfloat16()
    y = torch.randn(batch, 16, device="cuda", generator=g).bfloat16()
    timesteps = torch.rand(batch, device="cuda", generator=g)
    img_ids = torch.zeros(batch, s_img, 3, device="cuda")
    txt_ids = torch.zeros(batch, s_txt, 3, device="cuda")
    return img, txt, y, timesteps, img_ids, txt_ids


def _forward_backward(model):
    model.zero_grad(set_to_none=True)
    out = model(*_inputs())
    out.float().square().mean().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return out.detach(), grads


_JIT_FUSED_ADALN_METHODS = (
    "forward",
    "modulate",
    "scale_add",
    "modulated_layernorm",
    "scaled_modulated_layernorm",
)


@pytest.fixture(autouse=True)
def _plain_adaln_methods(monkeypatch):
    """Keep AdaLN's methods plain while these tests run.

    Building a model without torch.compile swaps five AdaLN methods for
    jit_fuser (torch.compile) wrappers at class level, for the rest of the
    process. A per-block compiled model built afterwards would trace into those
    wrappers. Undo an earlier swap and turn it off; monkeypatch puts the class
    back as it was after each test.
    """
    if getattr(AdaLN, "_jit_fuser_applied", False):
        for name in _JIT_FUSED_ADALN_METHODS:
            method = AdaLN.__dict__[name]
            monkeypatch.setattr(AdaLN, name, getattr(method, "__wrapped__", method))
        monkeypatch.setattr(AdaLN, "_jit_fuser_applied", False)
    monkeypatch.setattr(AdaLN, "_apply_jit_fuser", classmethod(lambda cls: None))


@pytest.fixture(autouse=True)
def _parallel(init_parallel_state):
    yield
    torch._dynamo.reset()


@pytest.fixture
def block_concatenates(monkeypatch):
    """Select the new path (True) or main's previous path (False)."""

    def _set(value: bool):
        monkeypatch.setattr(FluxSingleTransformerBlock, "concat_context_input", value)

    return _set


def test_eager_output_and_gradients_are_bitwise_unchanged(block_concatenates):
    model = _build()
    block_concatenates(False)
    out_before, grads_before = _forward_backward(model)
    block_concatenates(True)
    out_after, grads_after = _forward_backward(model)

    assert torch.equal(out_before, out_after)
    assert grads_before.keys() == grads_after.keys()
    for name in grads_before:
        assert torch.equal(grads_before[name], grads_after[name]), name


def _compiled_variants(code) -> int:
    """How many compiled entries Dynamo holds for a code object."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list

    return len(_debug_get_cache_entry_list(code))


def test_per_block_compile_builds_one_graph_for_all_single_blocks(block_concatenates):
    def eager_backend(gm, example_inputs):
        return gm.forward

    single_forward = FluxSingleTransformerBlock.forward.__code__
    variants = {}
    for value in (False, True):
        block_concatenates(value)
        torch._dynamo.reset()
        model = _build(
            enable_torch_compile=True, torch_compile_strategy="per_block", torch_compile_backend=eager_backend
        )
        model.compile_model()
        _forward_backward(model)
        variants[value] = _compiled_variants(single_forward)

    # Before: the first single block (called with a context) and the rest
    # (context=None) each had their own entry. After: one for all of them.
    assert variants == {False: 2, True: 1}


def _inductor_per_block():
    torch._dynamo.reset()
    model = _build(
        enable_torch_compile=True, torch_compile_strategy="per_block", torch_compile_backend="inductor"
    )
    model.compile_model()
    return _forward_backward(model)


def _assert_close_bf16(actual, expected):
    # Inductor fuses bf16 elementwise ops differently from eager (and from a graph
    # with a different boundary); compare at bf16 resolution.
    (out_a, grads_a), (out_e, grads_e) = actual, expected
    torch.testing.assert_close(out_a, out_e, rtol=2e-2, atol=2e-2)
    assert grads_a.keys() == grads_e.keys()
    for name, grad in grads_e.items():
        torch.testing.assert_close(grads_a[name], grad, rtol=5e-2, atol=5e-2, msg=name)


def test_inductor_per_block_matches_eager_and_the_previous_compiled_path(block_concatenates):
    block_concatenates(False)
    previous_compiled = _inductor_per_block()
    block_concatenates(True)
    eager = _forward_backward(_build())
    compiled = _inductor_per_block()

    _assert_close_bf16(compiled, eager)
    _assert_close_bf16(compiled, previous_compiled)
