###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for ``primus_perf.wan_fused_adaln_ln_bwd`` (``models/wan/fused_adaln_ln_bwd.py``).

WHY THIS TEST EXISTS:
  The wrapper routes norm1, norm2 + the self-attention gated residual and norm3 of ``WanTransformerBlock`` through
  single-pass Primus-Turbo backward operators. The training logs print only three decimals of the grad norm, so this
  compares the block output (bitwise) and EVERY input and parameter gradient (``scale_shift_table`` carries dscale / dshift /
  dgate, ``norm2.weight`` / ``bias`` carry dgamma / dbeta) with the stock block, on a small bf16 block, and checks the
  fallbacks (cross_attn_norm off, fp32 hidden states, idempotence).

Needs a GPU (the Triton kernels), torch, diffusers and primus_turbo.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
try:  # primus_turbo initialises the device at import, so without a GPU this is not an ImportError
    import primus_turbo.pytorch.ops as _turbo_ops
except Exception as exc:  # noqa: BLE001
    pytest.skip(f"primus_turbo unavailable: {exc}", allow_module_level=True)
if not hasattr(_turbo_ops, "adaln_modulate_bsh"):
    pytest.skip("primus_turbo without adaln_modulate_bsh", allow_module_level=True)
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from diffusers.models.transformers.transformer_wan import (  # noqa: E402
    WanTransformerBlock,
)

from primus.backends.automodel.models.wan import (  # noqa: E402
    ffn_down_fused,
    fused_adaln_ln_bwd,
)


@pytest.fixture(autouse=True)
def _enabled(set_option):
    set_option("primus_perf.wan_fused_adaln_ln_bwd", True)


@pytest.fixture
def restore_forward(monkeypatch):
    monkeypatch.setattr(WanTransformerBlock, "forward", WanTransformerBlock.forward)
    monkeypatch.setattr(ffn_down_fused, "_state", {"in_use": False, "op": None})


def _block(cross_attn_norm=True, seed=0):
    torch.manual_seed(seed)
    return WanTransformerBlock(
        dim=64, ffn_dim=128, num_heads=2, qk_norm="rms_norm_across_heads", cross_attn_norm=cross_attn_norm
    ).to("cuda", torch.bfloat16)


def _inputs(B=2, S=37, T=6, dtype=torch.bfloat16):
    torch.manual_seed(1)
    hidden = torch.randn(B, S, 64, dtype=dtype, device="cuda", requires_grad=True)
    enc = torch.randn(B, T, 64, dtype=dtype, device="cuda", requires_grad=True)
    temb = torch.randn(B, 6, 64, dtype=dtype, device="cuda", requires_grad=True)
    rot = (torch.randn(1, S, 1, 32, device="cuda"), torch.randn(1, S, 1, 32, device="cuda"))
    return hidden, enc, temb, rot


def _run(block, hidden, enc, temb, rot):
    for p in block.parameters():
        p.grad = None
    h, e, t = (x.detach().clone().requires_grad_() for x in (hidden, enc, temb))
    out = block(h, e, t, rot)
    torch.manual_seed(2)
    out.backward(torch.randn_like(out))
    return out.detach(), {
        "hidden": h.grad,
        "enc": e.grad,
        "temb": t.grad,
        **{n: p.grad for n, p in block.named_parameters()},
    }


@pytest.mark.parametrize("cross_attn_norm", [True, False])
def test_block_output_and_every_gradient_match_the_stock_block(restore_forward, cross_attn_norm):
    block, inputs = _block(cross_attn_norm), _inputs()
    out_ref, grads_ref = _run(block, *inputs)
    assert fused_adaln_ln_bwd.install() is True
    out_new, grads_new = _run(block, *inputs)
    assert torch.equal(out_new, out_ref)
    for name, ref in grads_ref.items():
        if ref is None:
            assert grads_new[name] is None, name
            continue
        denom = ref.float().norm().clamp_min(1e-6)
        assert (grads_new[name].float() - ref.float()).norm() / denom < 3e-2, name


def test_install_is_idempotent_and_declines_a_replaced_forward(restore_forward, caplog):
    assert fused_adaln_ln_bwd.install() is True
    assert fused_adaln_ln_bwd.install() is False

    def other(*a, **k):
        return None

    WanTransformerBlock.forward = other
    with caplog.at_level("WARNING"):
        assert fused_adaln_ln_bwd.install() is False
    assert WanTransformerBlock.forward is other
    assert "not the diffusers code" in caplog.text


def test_fp32_hidden_states_keep_the_stock_forward(restore_forward):
    block = _block().float()
    hidden, enc, temb, rot = _inputs(dtype=torch.float32)
    out_ref = block(hidden, enc, temb, rot)
    assert fused_adaln_ln_bwd.install() is True
    out_new = block(hidden, enc, temb, rot)
    assert torch.equal(out_new, out_ref)


def test_forward_advertises_that_it_calls_the_ffn_down_op_when_in_use(restore_forward):
    assert fused_adaln_ln_bwd.install() is True
    assert getattr(WanTransformerBlock.forward, ffn_down_fused.PROVIDED_MARKER) is True


@pytest.mark.skipif(not hasattr(_turbo_ops, "ffn_down_gated_residual"), reason="no ffn_down_gated_residual")
@pytest.mark.parametrize("ffn_first", [False, True])
def test_composes_with_ac_keep_ffn_down_fused(restore_forward, ffn_first):
    """Both orders: the fused-LN forward calls the FFN-down op once ensure() decided for it, and still matches."""
    block, inputs = _block(), _inputs()
    out_ref, grads_ref = _run(block, *inputs)
    if ffn_first:
        assert ffn_down_fused.ensure() is True
        assert fused_adaln_ln_bwd.install() is True
    else:
        assert fused_adaln_ln_bwd.install() is True
        assert ffn_down_fused.ensure() is True
    assert getattr(WanTransformerBlock.forward, fused_adaln_ln_bwd._MARKER)
    calls = []
    op = ffn_down_fused._state["op"]
    ffn_down_fused._state["op"] = lambda *a: calls.append(1) or op(*a)
    out_new, grads_new = _run(block, *inputs)
    assert calls, "the FFN-down op was not called"
    assert torch.equal(out_new, out_ref)
    for name, ref in grads_ref.items():
        if ref is None:
            assert grads_new[name] is None, name
            continue
        denom = ref.float().norm().clamp_min(1e-6)
        assert (grads_new[name].float() - ref.float()).norm() / denom < 3e-2, name


@pytest.mark.parametrize("norm", ["norm1", "norm2", "norm3"])
@pytest.mark.parametrize("how", ["forward_hook", "pre_hook", "instance_forward"])
def test_a_modified_norm_keeps_the_stock_forward(norm, how):
    """The fused forward reads the norms' parameters without calling them, so a hook or an instance forward on any of
    the three would be silently skipped."""
    block = _block()
    hidden, _, temb, _ = _inputs()
    assert fused_adaln_ln_bwd._eligible(block, hidden, temb)
    module = getattr(block, norm)
    if how == "forward_hook":
        module.register_forward_hook(lambda *a: None)
    elif how == "pre_hook":
        module.register_forward_pre_hook(lambda *a: None)
    else:
        module.forward = module.forward
    assert not fused_adaln_ln_bwd._eligible(block, hidden, temb)


@pytest.mark.parametrize("norm", ["norm1", "norm2", "norm3"])
def test_a_norm_of_another_class_keeps_the_stock_forward(norm):
    """The ops compute diffusers' FP32LayerNorm; a subclass with its own forward would be bypassed."""
    from diffusers.models.normalization import FP32LayerNorm

    class _Norm(FP32LayerNorm):
        def forward(self, inputs):
            return super().forward(inputs) * 2

    block = _block()
    hidden, _, temb, _ = _inputs()
    old = getattr(block, norm)
    affine = old.weight is not None
    setattr(block, norm, _Norm(64, old.eps, elementwise_affine=affine).to("cuda", torch.bfloat16))
    assert not fused_adaln_ln_bwd._eligible(block, hidden, temb)


def test_the_option_turned_off_for_a_later_job_keeps_the_forward_it_replaced(
    restore_forward, monkeypatch, set_option
):
    """The option is read per call: a later job in the same process that turns it off gets the stock block, and the
    fused FFN-down path still applies when that option is in use for its model."""
    block = _block()
    inputs = _inputs()
    out_ref, _ = _run(block, *inputs)
    assert fused_adaln_ln_bwd.install() is True
    set_option("primus_perf.wan_fused_adaln_ln_bwd", False)
    out_off, _ = _run(block, *inputs)
    assert torch.equal(out_off, out_ref)

    impl = pytest.importorskip("primus_turbo.pytorch.kernels.gated_residual.ffn_down_gated_residual_impl")
    original = impl._forward_impl
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(impl, "_forward_impl", counted)
    assert ffn_down_fused.ensure() is True
    _run(block, *inputs)
    assert calls  # the disabled adaLN forward falls back to the FFN-down forward, which calls the op
