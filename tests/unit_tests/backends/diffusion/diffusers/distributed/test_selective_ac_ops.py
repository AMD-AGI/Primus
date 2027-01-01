###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The attention op list of selective activation checkpointing (``selective_ac.ATTENTION_FORWARD_OPS``), on CPU.

``keep_self_attention_outputs`` saves the outputs of the forward ops named in the list and recomputes everything else, so
an attention backend whose forward op is not in the list silently keeps nothing. The list is checked here as a list
(names, resolution in the running build) and through the checkpoint policy with a CPU stand-in custom op registered under
each real Primus-Turbo op name (skipped where the real op is registered); it checks the op names, not the kernels.
"""

import re

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)

F = torch.nn.functional
SEC = "primus_diffusion_parallel"
TURBO_OPS = {"flash": "attention_aiter_forward_impl", "fp8": "attention_triton_forward_impl"}


def test_the_op_list_names_both_turbo_backends_and_the_fused_sdpa_forwards():
    ops = selective_ac.ATTENTION_FORWARD_OPS
    assert len(set(ops)) == len(ops)
    assert all(re.fullmatch(r"[a-z_]+\.[A-Za-z_0-9]+", op) for op in ops)  # torch.ops "namespace.name" paths
    assert {f"primus_turbo.{name}" for name in TURBO_OPS.values()} <= set(ops)  # bf16 flash and FP8
    assert (
        "aten._scaled_dot_product_flash_attention" in ops
        and "aten._scaled_dot_product_efficient_attention" in ops
    )


def test_resolve_ops_keeps_the_registered_ops_and_skips_the_missing_ones():
    present = "aten._scaled_dot_product_efficient_attention"
    resolved = selective_ac.resolve_ops((present, "primus_turbo.no_such_op", "no_such_namespace.no_such_op"))
    assert resolved and all(str(op).startswith(present) for op in resolved)


def _split(t, heads=2):
    b, s, d = t.shape
    return t.view(b, s, heads, d // heads).transpose(1, 2)


@pytest.mark.parametrize("backend", ["flash", "fp8"])
def test_the_attention_forward_op_of_each_turbo_backend_is_kept(fresh_options, monkeypatch, backend):
    """Primus-Turbo's bf16 flash attention forwards through ``primus_turbo::attention_aiter_forward_impl`` and its FP8
    attention through ``primus_turbo::attention_triton_forward_impl``: the default op list must name both, or the option
    keeps nothing with that backend and recomputes the attention. One self-attention output is kept per block (not the
    cross-attention one, whose key length differs)."""
    import torch.utils.checkpoint as ckpt

    op_name = TURBO_OPS[backend]
    if torch._C._dispatch_has_kernel(f"primus_turbo::{op_name}"):
        pytest.skip("the real Primus-Turbo op is registered here")
    kept = []
    real = ckpt.create_selective_checkpoint_contexts

    def spy(policy, *a, **k):
        def recording(ctx, func, *args, **kwargs):
            decision = policy(ctx, func, *args, **kwargs)
            if decision == ckpt.CheckpointPolicy.MUST_SAVE and not ctx.is_recompute:
                kept.append(str(func))
            return decision

        return real(recording, *a, **k)

    monkeypatch.setattr(ckpt, "create_selective_checkpoint_contexts", spy)
    lib = torch.library.Library("primus_turbo", "FRAGMENT")
    lib.define(f"{op_name}(Tensor q, Tensor k, Tensor v) -> Tensor")
    lib.impl(op_name, lambda q, k, v: F.scaled_dot_product_attention(q, k, v), "CompositeExplicitAutograd")
    try:
        op = getattr(torch.ops.primus_turbo, op_name)

        class Attention(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v):
                ctx.save_for_backward(q, k, v)
                return op(q, k, v)

            @staticmethod
            def backward(ctx, g):
                q, k, v = (t.detach().requires_grad_() for t in ctx.saved_tensors)
                with torch.enable_grad():
                    return torch.autograd.grad(F.scaled_dot_product_attention(q, k, v), (q, k, v), g)

        class Block(torch.nn.Module):
            def __init__(self, dim=16):
                super().__init__()
                self.qkv, self.out = torch.nn.Linear(dim, 3 * dim), torch.nn.Linear(dim, dim)
                self.cq, self.ckv = torch.nn.Linear(dim, dim), torch.nn.Linear(dim, 2 * dim)

            def forward(self, x, ctx):
                q, k, v = self.qkv(x).chunk(3, -1)
                x = x + self.out(
                    Attention.apply(_split(q), _split(k), _split(v)).transpose(1, 2).reshape(x.shape)
                )
                ck, cv = self.ckv(ctx).chunk(2, -1)
                c = Attention.apply(_split(self.cq(x)), _split(ck), _split(cv))  # cross: another key length
                return x + c.transpose(1, 2).reshape(x.shape)

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(Block() for _ in range(2))

            def forward(self, x, ctx):
                for block in self.blocks:
                    x = block(x, ctx)
                return x

            def fsdp_wrap_units(self):
                return list(self.blocks)

            def activation_checkpoint_units(self):
                return list(self.blocks)

        options.load({SEC: {"activation_checkpointing": True, "keep_self_attention_outputs": True}})
        torch.manual_seed(0)
        model = fsdp.apply_activation_checkpointing(Toy())
        torch.manual_seed(1)
        x, ctx = torch.randn(2, 8, 16, requires_grad=True), torch.randn(2, 5, 16)
        model(x, ctx).sum().backward()
        assert len(kept) == 2 and all(op_name in name for name in kept)  # self-attention only, one per block
    finally:
        lib._destroy()
