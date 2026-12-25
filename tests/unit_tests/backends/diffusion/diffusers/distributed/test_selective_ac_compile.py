###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``keep_self_attention_outputs`` next to ``primus_diffusion_compile`` (CPU, tiny Wan-like blocks, a counting dynamo
backend): the checkpoint wrapper sits outside the compiled block, the block still runs compiled, the policy still
keeps the self-attention outputs (the recompute does not run the attention forward again), the combination is not
refused, and the gradients match full activation checkpointing without compile."""

import re

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)

F = torch.nn.functional
SEC = "primus_diffusion_parallel"
BLOCKS = 2


class Block(torch.nn.Module):
    """Wan-like: self-attention (SDPA), cross-attention (another key length), an FFN."""

    def __init__(self, dim=16, heads=2):
        super().__init__()
        self.heads = heads
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.cq = torch.nn.Linear(dim, dim)
        self.ckv = torch.nn.Linear(dim, 2 * dim)
        self.out = torch.nn.Linear(dim, dim)
        self.up = torch.nn.Linear(dim, 2 * dim)
        self.down = torch.nn.Linear(2 * dim, dim)

    def _split(self, t):
        b, s, d = t.shape
        return t.view(b, s, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, ctx):
        q, k, v = self.qkv(x).chunk(3, -1)
        a = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v))
        x = x + self.out(a.transpose(1, 2).reshape(x.shape))
        ck, cv = self.ckv(ctx).chunk(2, -1)
        c = F.scaled_dot_product_attention(self._split(self.cq(x)), self._split(ck), self._split(cv))
        x = x + c.transpose(1, 2).reshape(x.shape)
        return x + self.down(F.gelu(self.up(x), approximate="tanh"))


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block() for _ in range(BLOCKS))

    def forward(self, x, ctx):
        for b in self.blocks:
            x = b(x, ctx)
        return x

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def activation_checkpoint_units(self):
        return list(self.blocks)


class CountSelfAttention(TorchDispatchMode):
    """Counts the self-attention forwards that really execute: an output the checkpoint policy kept is served from
    its cache in the recompute and never reaches this (outer) mode."""

    @classmethod
    def ignore_compile_internals(cls):
        return True  # off while dynamo traces the block, on while the compiled graph runs (as the checkpoint's own modes)

    def __init__(self):
        super().__init__()
        self.ops = selective_ac.resolve_ops(selective_ac.ATTENTION_FORWARD_OPS)
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in self.ops and selective_ac.is_self_attention(args):
            self.n += 1
        return func(*args, **(kwargs or {}))


def run(keep, compiled, monkeypatch):
    """Build the toy (same weights every time), wrap it as the build hooks do (checkpointing, then compile), run one
    forward and backward. Returns ``(gradients, self-attention forwards executed, kept count of the log line,
    compiled graphs)``."""
    sec = {"activation_checkpointing": True, "keep_self_attention_outputs": keep}
    loaded = {SEC: sec}
    if compiled:
        loaded["primus_diffusion_compile"] = {"enable": True}
    options.load(loaded)
    options.validate()
    assert selective_ac.keep_options() == (keep, False)  # the pair is accepted, not refused
    lines = []
    monkeypatch.setattr(selective_ac, "_log", lines.append)
    torch.manual_seed(0)
    model = fsdp.apply_activation_checkpointing(Toy())
    graphs = []
    if compiled:

        def backend(gm, example_inputs):
            graphs.append(gm)
            return gm.forward  # the counting backend: the graph still runs eagerly, op by op

        torch._dynamo.reset()
        chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True))
        # the compile units are the blocks inside the checkpoint wrappers (the wrapper itself is not compiled)
        assert all(u._compiled_call_impl is not None for u in chook.compile_units(model))
        assert all(getattr(w, "_compiled_call_impl", None) is None for w in model.blocks)
    torch.manual_seed(1)
    x, ctx = torch.randn(2, 8, 16, requires_grad=True), torch.randn(2, 5, 16)
    with CountSelfAttention() as count:
        model(x, ctx).square().sum().backward()
    model(x, ctx)  # the first block's region opens again: the policy reports what the first forward kept
    kept = [int(m.group(1)) for line in lines if (m := re.search(r"kept (\d+) self-attention", line))]
    return [x.grad] + [p.grad.clone() for p in model.parameters()], count.n, kept, graphs


@pytest.fixture(autouse=True)
def _reset(fresh_options):
    yield
    torch._dynamo.reset()


def test_the_attention_outputs_are_kept_inside_a_compiled_block(monkeypatch):
    reference, executed_full, kept_full, _ = run(keep=False, compiled=False, monkeypatch=monkeypatch)
    # forward + recompute, nothing kept: the counter works
    assert executed_full == 2 * BLOCKS and kept_full == []

    eager, executed_eager, kept_eager, _ = run(keep=True, compiled=False, monkeypatch=monkeypatch)
    assert executed_eager == BLOCKS and kept_eager == [BLOCKS]

    grads, executed, kept, graphs = run(keep=True, compiled=True, monkeypatch=monkeypatch)
    assert graphs, "dynamo did not compile the block"
    assert kept == [BLOCKS]  # the first forward kept one self-attention output per block
    assert executed == BLOCKS  # the recompute did not run the attention forward again
    for got, want in zip(grads, reference):
        torch.testing.assert_close(got, want)
    for got, want in zip(eager, reference):
        torch.testing.assert_close(got, want)
