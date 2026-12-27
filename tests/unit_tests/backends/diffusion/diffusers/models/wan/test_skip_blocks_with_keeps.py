###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``activation_checkpointing_skip_last_blocks`` composed with every keep option (CPU, tiny Wan).

Spending memory headroom on un-checkpointed blocks while keeping every keep option on:
fused qkv, ``keep_self_attention_outputs``, ``keep_qkv_outputs``, FFN-up routing (``ffn_dim`` != 3 * dim: shapes differ)
and ``ffn_down_fused``. With skip = s of N blocks only the first N - s blocks are checkpointed,
routed and fused; the last s keep the stock forward; the first-forward report counts N - s kept outputs and raises
no warning; gradients equal the same skip without any keep."""

import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.projection_fusion import (  # noqa: E402
    ProjectionFusionBuildHook,
)
from tests.unit_tests.backends.diffusion.diffusers.models.wan.test_fused_qkv import (  # noqa: E402,F401
    DIM,
    SEC,
    WAN,
    _step,
    ffn_down_turbo,
    load,
    spy,
    wan,
)

N = 4
SKIP = "activation_checkpointing_skip_last_blocks"
KEEPS = {
    "activation_checkpointing": True,
    "keep_self_attention_outputs": True,
    "keep_ffn_up_outputs": True,
    "keep_qkv_outputs": True,
}


def _build():
    model = ProjectionFusionBuildHook().apply(wan(layers=N, ffn_dim=48), None)
    return fsdp.apply_activation_checkpointing(model)


def _stock_forward(module):
    return "forward" not in vars(getattr(module, "_checkpoint_wrapped_module", module))


@pytest.mark.parametrize("skip", [0, 1, 2, 3])
def test_skip_composes_with_all_keeps_and_fused_qkv(load, spy, caplog, ffn_down_turbo, skip):
    caplog.set_level(logging.INFO)
    kept = N - skip
    load(**{SEC: {**KEEPS, SKIP: skip}, WAN: {"fused_qkv": True, "ffn_down_fused": True}})
    model = _build()  # ffn 48 != 3 * 32: the qkv and FFN-up shapes differ
    for i, block in enumerate(model.blocks):
        on = i < kept
        assert getattr(block.attn1.to_qkv, "_primus_ac_routed", False) is on, i
        assert getattr(block.ffn.net[0].proj, "_primus_ac_routed", False) is on, i
        assert getattr(block, "_primus_ffn_down_fused", False) is on, i
        assert _stock_forward(block.attn1.to_qkv) is not on, i
    _step(model, torch.bfloat16)
    names = [k for k, _ in spy]
    assert sum("scaled_dot_product" in k for k in names) == kept, spy
    shapes = [s for k, s in spy if "kept_linear" in k]
    assert sorted(shapes) == sorted([(3 * DIM, DIM)] * kept + [(48, DIM)] * kept), spy
    assert sum("ffn_down_gated_residual" in k for k in names) == kept, spy
    assert ffn_down_turbo["down"] == kept  # kept: no recompute; skipped: no call
    _step(model, torch.bfloat16)  # the second forward reports the first one
    text = " ".join(r.getMessage() for r in caplog.records)
    assert f"{kept} qkv output(s) over {kept} block(s)" in text, text
    assert (f"{skip} of {N} blocks run without checkpointing" in text) is bool(skip)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], caplog.records


@pytest.mark.parametrize("skip", [1, 2])
def test_gradients_equal_the_same_skip_without_keeps(load, ffn_down_turbo, skip):
    load(**{SEC: {**KEEPS, SKIP: skip}, WAN: {"fused_qkv": True, "ffn_down_fused": True}})
    model = _build()
    _step(model, torch.bfloat16)
    grads = [p.grad.clone() for p in model.parameters()]
    plain = {"activation_checkpointing": True, SKIP: skip}
    load(**{SEC: plain, WAN: {"fused_qkv": True, "ffn_down_fused": True}})
    ref = _build()
    _step(ref, torch.bfloat16)
    reference = [p.grad.clone() for p in ref.parameters()]
    assert len(grads) == len(reference) > 10
    assert all(torch.equal(g, r) for g, r in zip(grads, reference))


def test_skip_all_blocks_with_all_keeps_routes_nothing(load, spy, ffn_down_turbo):
    load(**{SEC: {**KEEPS, SKIP: N}, WAN: {"fused_qkv": True, "ffn_down_fused": True}})
    model = _build()
    assert all(_stock_forward(b) and _stock_forward(b.attn1.to_qkv) for b in model.blocks)
    _step(model, torch.bfloat16)
    assert spy == [] and ffn_down_turbo["down"] == 0
