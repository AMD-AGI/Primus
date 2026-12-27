###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A stand-in Primus-Turbo for the CPU tests of the context-parallel attention override.

The real ``primus_turbo`` cannot import without a GPU, so ``install_stand_in`` puts fake modules into ``sys.modules``: the
ops the override imports (``flash_attn_func``, ``flash_attn_usp_func`` and the FP8 pair) and the usp helper module whose
signature the capability check reads (``helper``: ``new`` has ``s_kv`` in the class and the factory, ``old`` in neither,
``class_only`` in the class only, ``none`` has no helper module). It also makes the override take CPU tensors, which the device check of
the shape guard would send to torch SDPA. The stand-in usp kernel is a plain autograd Function that saves
its inputs, like Turbo's, and records what it really did (``Truth``), independently of any counter under test.
"""

import functools
import sys
import types
from types import SimpleNamespace

import torch


class NewHelper:
    def __init__(self, b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv=None):
        self.s_kv = s if s_kv is None else s_kv


class OldHelper:
    def __init__(self, b, s, h_q, h_kv, d_qk, d_v, seq_dim, n):
        pass


@functools.lru_cache
def new_factory(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv=None):
    return NewHelper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv)


@functools.lru_cache
def old_factory(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n):
    return OldHelper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n)


class Truth:
    """What the stand-in kernel really did, independent of the counter under test."""

    def __init__(self):
        self.calls = []  # (kernel name, q shape, k shape, ulysses group, ring group), one per forward
        self.fwd = 0
        self.bwd = 0


class FakeUspFunction(torch.autograd.Function):
    """Like Turbo's usp function: a plain autograd Function that saves its inputs (so activation checkpointing recomputes it)."""

    @staticmethod
    def forward(ctx, q, k, v, truth):
        truth.fwd += 1
        ctx.truth = truth
        ctx.save_for_backward(q, k, v)
        return q * 2

    @staticmethod
    def backward(ctx, grad):
        ctx.truth.bwd += 1
        q, k, v = ctx.saved_tensors
        return grad * 2, torch.zeros_like(k), torch.zeros_like(v), None


def install_stand_in(monkeypatch, *, helper="new", usp=True):
    """Fake ``primus_turbo`` modules. ``helper``: ``new`` (``s_kv`` in the class and the factory), ``old`` (neither),
    ``class_only`` (the class has it, the factory does not), ``none`` (no helper module at all)."""
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    monkeypatch.setattr(
        db, "_on_gpu", lambda t: True
    )  # the stand-in serves the CPU tensors of a test as device tensors
    truth = Truth()
    # A real Primus-Turbo imported earlier in this process (a GPU run) leaves its modules in ``sys.modules``, and an import of
    # ``primus_turbo.pytorch.ops.attention.usp`` finds the real ``...usp`` there whatever the fake parents are. Remove them all
    # (monkeypatch puts them back), so the helper below is the only one the code under test can see.
    for name in [n for n in sys.modules if n == "primus_turbo" or n.startswith("primus_turbo.")]:
        monkeypatch.delitem(sys.modules, name)

    def make(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    def flash_attn_func(q, k, v, softmax_scale=None, causal=False, deterministic=False, **kw):
        truth.calls.append(("plain", q.shape, k.shape, None, None))
        return q * 3

    def flash_attn_fp8_func(q, k, v, softmax_scale=None, causal=False, deterministic=False, **kw):
        truth.calls.append(("plain_fp8", q.shape, k.shape, None, None))
        return q * 3

    def make_usp(name):
        def fn(
            q,
            k,
            v,
            softmax_scale=None,
            causal=False,
            deterministic=False,
            ulysses_group=None,
            ring_group=None,
            **kw,
        ):
            truth.calls.append((name, q.shape, k.shape, ulysses_group, ring_group))
            return FakeUspFunction.apply(q, k, v, truth)

        return fn

    ops_attrs = dict(flash_attn_func=flash_attn_func, flash_attn_fp8_func=flash_attn_fp8_func)
    if usp:
        ops_attrs.update(flash_attn_usp_func=make_usp("usp"), flash_attn_fp8_usp_func=make_usp("usp_fp8"))
    pkg = make("primus_turbo")
    pytorch = make("primus_turbo.pytorch")
    ops = make("primus_turbo.pytorch.ops", **ops_attrs)
    pkg.pytorch, pytorch.ops = pytorch, ops
    if helper != "none":
        attention = make("primus_turbo.pytorch.ops.attention")
        usp_pkg = make("primus_turbo.pytorch.ops.attention.usp")
        cls, factory = {
            "new": (NewHelper, new_factory),
            "old": (OldHelper, old_factory),
            "class_only": (NewHelper, old_factory),
        }[helper]
        mod = make(
            "primus_turbo.pytorch.ops.attention.usp.attention_a2a_helper",
            AttentionCPA2AHelper=cls,
            get_attention_cp_a2a_helper=factory,
        )
        ops.attention, attention.usp, usp_pkg.attention_a2a_helper = attention, usp_pkg, mod
    return truth


class Mesh:
    def __init__(self, name):
        self.name = name

    def get_group(self):
        return f"group-{self.name}"


def parallel_config(degree=2, ring=1, **flags):
    cp = SimpleNamespace(
        _ulysses_mesh=Mesh("ulysses"),
        _ring_mesh=Mesh("ring"),
        ulysses_degree=degree,
        ring_degree=ring,
        **{"ulysses_anything": False, "ring_anything": False, **flags},
    )
    return SimpleNamespace(context_parallel_config=cp)


def bf16(s, h=2, d=8, requires_grad=False):
    return torch.zeros(1, s, h, d, dtype=torch.bfloat16, requires_grad=requires_grad)


def orig_kernel(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, window_size=None,
                return_lse=False, _parallel_config=None, **kw):  # fmt: skip
    return query * 0 + 1  # distinguishable from the kernels (q * 2 / q * 3)
