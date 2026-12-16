###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for ``primus_perf.wan_ac_keep_ffn_down_fused`` (``models/wan/ffn_down_fused.py``).

WHY THIS TEST EXISTS:
  The wrapper replaces the last step of ``WanTransformerBlock.forward`` (FFN down-projection + gated residual) with a
  Primus-Turbo op whose backward forms ``dgate`` and ``dW`` without the projection output. The training logs print only
  three decimals of the grad norm, so this compares the block output bitwise and EVERY input and parameter gradient
  (``scale_shift_table`` carries ``dgate``) with the stock block, on a small bf16 block, and checks the fallbacks.

Needs torch, diffusers and primus_turbo; the CPU cases run where the Turbo op has a CPU path, the CUDA cases need a GPU.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
try:  # primus_turbo initialises the device at import, so without a GPU this is not an ImportError
    import primus_turbo.pytorch.ops as _turbo_ops
except Exception as exc:  # noqa: BLE001
    pytest.skip(f"primus_turbo unavailable: {exc}", allow_module_level=True)
if not hasattr(_turbo_ops, "ffn_down_gated_residual"):
    pytest.skip("primus_turbo without ffn_down_gated_residual", allow_module_level=True)

from diffusers.models.transformers.transformer_wan import (  # noqa: E402
    WanTransformerBlock,
)

from primus.backends.automodel.models.wan import ffn_down_fused  # noqa: E402

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")),
]


@pytest.fixture
def restore_forward(monkeypatch):
    monkeypatch.setattr(WanTransformerBlock, "forward", WanTransformerBlock.forward)
    monkeypatch.setattr(ffn_down_fused, "_state", {"in_use": False, "op": None})


def _block(device="cpu", seed=0):
    torch.manual_seed(seed)
    return WanTransformerBlock(
        dim=64, ffn_dim=128, num_heads=2, qk_norm="rms_norm_across_heads", cross_attn_norm=True
    ).to(device, torch.bfloat16)


def _inputs(device="cpu", B=2, S=16, T=6):
    torch.manual_seed(1)
    hidden = torch.randn(B, S, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    enc = torch.randn(B, T, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    temb = torch.randn(B, 6, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    rot = (torch.randn(1, S, 1, 32, device=device), torch.randn(1, S, 1, 32, device=device))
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


@pytest.mark.parametrize("device", DEVICES)
def test_block_output_and_every_gradient_match_the_stock_block(restore_forward, device):
    block, inputs = _block(device), _inputs(device)
    out_ref, grads_ref = _run(block, *inputs)
    assert ffn_down_fused.ensure() is True
    out_new, grads_new = _run(block, *inputs)
    assert torch.equal(out_new, out_ref)
    for name, ref in grads_ref.items():
        if ref is None:
            assert grads_new[name] is None, name
            continue
        denom = ref.float().norm().clamp_min(1e-6)
        assert (grads_new[name].float() - ref.float()).norm() / denom < 3e-2, name


def test_ensure_is_idempotent_and_declines_a_replaced_forward(restore_forward, caplog):
    assert ffn_down_fused.ensure() is True
    installed = WanTransformerBlock.forward
    assert ffn_down_fused.ensure() is True
    assert WanTransformerBlock.forward is installed

    # another patch replaced the forward: not the code this re-implements, so it is kept and the op is not used
    ffn_down_fused._state.update(in_use=False, op=None)

    def other(*a, **k):
        return None

    WanTransformerBlock.forward = other
    with caplog.at_level("WARNING"):
        assert ffn_down_fused.ensure() is False
    assert WanTransformerBlock.forward is other
    assert not ffn_down_fused.in_use()
    assert "not the diffusers code" in caplog.text


@pytest.mark.parametrize("device", DEVICES)
def test_ineligible_calls_use_the_stock_forward(restore_forward, device):
    block = _block(device).float()  # fp32 hidden states: not the bf16 path
    hidden, enc, temb, rot = _inputs(device)
    stock = block(hidden.float(), enc.float(), temb.float(), rot)
    ffn_down_fused.ensure()
    assert torch.equal(block(hidden.float(), enc.float(), temb.float(), rot), stock)


def test_a_non_identity_dropout_or_a_hooked_projection_is_not_eligible():
    block = _block()
    assert ffn_down_fused.down_projection_ok(block)
    block.ffn.net[1] = torch.nn.Dropout(0.1)
    assert not ffn_down_fused.down_projection_ok(block)
    block = _block()
    block.ffn.net[2].register_forward_hook(lambda *a: None)
    assert not ffn_down_fused.down_projection_ok(block)


def test_a_forward_that_already_calls_the_op_is_left_alone(restore_forward):
    def other(*a, **k):
        return None

    other._primus_fused_adaln_ln_bwd = True
    setattr(other, ffn_down_fused.PROVIDED_MARKER, True)
    WanTransformerBlock.forward = other
    assert ffn_down_fused.ensure() is True
    assert WanTransformerBlock.forward is other  # not replaced: that forward calls the op itself
    assert ffn_down_fused.in_use()


@pytest.mark.parametrize(
    "where, how",
    [(w, h) for w in ("ffn", "net", "down") for h in ("forward_hook", "pre_hook", "instance_forward")],
)
def test_a_modified_module_the_fused_forward_skips_is_not_eligible(where, how):
    """The fused forward calls ``net[0]`` and ``net[1]`` only, so a hook on ``ffn``, ``ffn.net`` or the down-projection,
    or a forward set on one of them, would be silently skipped."""
    block = _block()
    module = {"ffn": block.ffn, "net": block.ffn.net, "down": block.ffn.net[2]}[where]
    if how == "forward_hook":
        module.register_forward_hook(lambda *a: None)
    elif how == "pre_hook":
        module.register_forward_pre_hook(lambda *a: None)
    else:
        module.forward = module.forward
    assert not ffn_down_fused.down_projection_ok(block)


class _Blocks(torch.nn.Module):
    """Two Wan blocks under ``blocks``, the attribute the Wan keep policy wraps."""

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_block("cuda", seed) for seed in (0, 3))

    def forward(self, hidden, enc, temb, rot):
        for block in self.blocks:
            hidden = block(hidden, enc, temb, rot)
        return hidden


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("with_adaln", [False, True], ids=["ffn_down_fused", "with_fused_adaln_ln_bwd"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_the_kept_op_does_not_run_again_in_the_recompute(
    restore_forward, monkeypatch, set_option, with_adaln, compiled
):
    """The option's contract: under full activation checkpointing with the keep policy, the fused op runs once per
    block (forward only, its output kept) instead of twice, with the gradients of an unwrapped model; with the block
    compiled inside its checkpoint wrapper and composed with the fused adaLN forward too."""
    helpers = pytest.importorskip("nemo_automodel.components.distributed.activation_checkpointing")
    from torch._dynamo.utils import counters

    from primus.backends.automodel.distributed import activation_checkpointing as ac
    from primus.backends.automodel.models.wan import fused_adaln_ln_bwd

    impl = pytest.importorskip("primus_turbo.pytorch.kernels.gated_residual.ffn_down_gated_residual_impl")
    calls = {"n": 0}
    original = impl._forward_impl

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(impl, "_forward_impl", counted)
    if with_adaln:
        set_option("primus_perf.wan_fused_adaln_ln_bwd", True)
        assert fused_adaln_ln_bwd.install() is True
    assert ffn_down_fused.ensure() is True

    torch.manual_seed(0)
    reference, full, keep = _Blocks(), _Blocks(), _Blocks()
    full.load_state_dict(reference.state_dict())
    keep.load_state_dict(reference.state_dict())
    helpers.apply_full_layer_checkpointing_to_layers(full, list(full.blocks))
    ac.apply_keeping_self_attention(
        helpers,
        keep,
        ("blocks",),
        log_prefix="[test]",
        extra_ops=ffn_down_fused.KEPT_OPS,
        reuse_safe_ops=ffn_down_fused.REUSE_SAFE_OPS,
    )
    if compiled:
        torch._dynamo.reset()
        counters.clear()
        for block in reference.blocks:
            block.compile()
        for model in (full, keep):
            for block in model.blocks:
                block._checkpoint_wrapped_module.compile()

    hidden, enc, temb, rot = _inputs("cuda")

    def run(model):
        calls["n"] = 0
        h = hidden.detach().clone().requires_grad_()
        out = model(h, enc.detach(), temb.detach(), rot)
        out.float().square().sum().backward()
        return calls["n"], [h.grad] + [p.grad for p in model.parameters()]

    calls_ref, grads_ref = run(reference)
    calls_full, grads_full = run(full)
    calls_keep, grads_keep = run(keep)
    # two blocks: full AC runs the op in the forward and again in the recompute; the keep policy hands its output back
    assert (calls_ref, calls_full, calls_keep) == (2, 4, 2)
    if compiled:
        assert not counters["graph_break"]
    for g_ref, g_full, g_keep in zip(grads_ref, grads_full, grads_keep):
        assert (g_ref is None) == (g_keep is None)
        if g_ref is not None:
            torch.testing.assert_close(g_keep, g_ref)
            torch.testing.assert_close(g_full, g_ref)


def test_a_feed_forward_subclass_is_not_eligible():
    """The fused forward skips ``FeedForward.forward``; a subclass may compute something else there."""
    from diffusers.models.attention import FeedForward

    class _FeedForward(FeedForward):
        def forward(self, hidden_states, *args, **kwargs):
            return 2 * super().forward(hidden_states, *args, **kwargs)

    block = _block()
    old = block.ffn
    new = _FeedForward(64, inner_dim=128, activation_fn="gelu-approximate").to(torch.bfloat16)
    new.load_state_dict(old.state_dict())
    block.ffn = new
    assert not ffn_down_fused.down_projection_ok(block)


@pytest.mark.parametrize("where", ["ffn", "net", "down"])
@pytest.mark.parametrize("how", ["full_backward_hook", "backward_pre_hook"])
def test_a_backward_hook_on_a_skipped_module_is_not_eligible(where, how):
    """The fused path computes the gradients itself, so a backward hook on a module it skips would be silently dropped."""
    block = _block()
    module = {"ffn": block.ffn, "net": block.ffn.net, "down": block.ffn.net[2]}[where]
    if how == "full_backward_hook":
        module.register_full_backward_hook(lambda *a: None)
    else:
        module.register_full_backward_pre_hook(lambda *a: None)
    assert not ffn_down_fused.down_projection_ok(block)
