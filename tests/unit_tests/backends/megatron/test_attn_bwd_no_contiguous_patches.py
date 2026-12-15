###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches.turbo import (
    attn_bwd_no_contiguous_patches as patch_mod,
)
from primus.core.patches import PatchContext

B, S, HQ, HK, D = 2, 128, 8, 2, 64


def _sbhd(heads):
    """A [b, s, h, d] view of [s, b, h, d] storage, as Primus hands Turbo its tensors."""
    return torch.randn(S, B, heads, D).permute(1, 0, 2, 3)


@pytest.fixture
def fake_fmha(monkeypatch):
    calls = []

    def fmha_v3_bwd(dout, q, k, v, out, lse, *args):
        dq, dk, dv = args[8], args[9], args[10]
        calls.append(dict(dout=dout, q=q, k=k, v=v, out=out, dq=dq, dk=dk, dv=dv))
        dq.add_(1.0)
        dk.fill_(2.0)
        dv.fill_(3.0)

    mha = types.ModuleType("aiter.ops.mha")
    mha.fmha_v3_bwd = fmha_v3_bwd
    monkeypatch.setitem(sys.modules, "aiter", types.ModuleType("aiter"))
    monkeypatch.setitem(sys.modules, "aiter.ops", types.ModuleType("aiter.ops"))
    monkeypatch.setitem(sys.modules, "aiter.ops.mha", mha)
    return calls


def _args(dq_init=5.0):
    q, out, dout = _sbhd(HQ), _sbhd(HQ), _sbhd(HQ)
    k, v = _sbhd(HK), _sbhd(HK)
    dq = torch.full_like(q, dq_init)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    return (dout, q, k, v, out, torch.empty(B, HQ, S), dq, dk, dv, 0.125, True, 1, None)


def test_sbhd_call_passes_views_in_place(fake_fmha):
    original_calls = []
    backward = patch_mod.make_backward(lambda *a: original_calls.append(a))
    args = _args()
    dout, q, k, v, out, _, dq, dk, dv = args[:9]

    backward(*args)

    assert not original_calls
    (call,) = fake_fmha
    for name, tensor in dict(dout=dout, q=q, out=out, dq=dq, dk=dk, dv=dv).items():
        assert call[name] is tensor, name
    assert call["k"].is_contiguous() and call["v"].is_contiguous()
    assert torch.equal(call["k"], k) and torch.equal(call["v"], v)
    # dq is zeroed before the kernel accumulates into it.
    assert torch.equal(dq, torch.ones_like(dq))
    assert torch.equal(dk, torch.full_like(dk, 2.0)) and torch.equal(dv, torch.full_like(dv, 3.0))


@pytest.mark.parametrize("contiguous", ["dout", "dq", "dv"])
def test_mismatched_strides_keep_turbo_function(fake_fmha, contiguous):
    original_calls = []
    backward = patch_mod.make_backward(lambda *a: original_calls.append(a))
    args = list(_args())
    index = {"dout": 0, "dq": 6, "dv": 8}[contiguous]
    args[index] = args[index].contiguous()

    backward(*args)

    assert not fake_fmha
    assert len(original_calls) == 1 and original_calls[0][index] is args[index]


def test_install_is_idempotent_and_keeps_original():
    def original(*_):
        pass

    module = SimpleNamespace(_gfx942_gqa_hd64_bf16_atomic_backward=original)
    assert patch_mod.install(module)
    installed = module._gfx942_gqa_hd64_bf16_atomic_backward
    assert installed is not original and installed._primus_original is original
    assert patch_mod.install(module)
    assert module._gfx942_gqa_hd64_bf16_atomic_backward is installed
    assert not patch_mod.install(SimpleNamespace())


@pytest.mark.parametrize(
    "flag, turbo_attention, turbo_can_patch, expected",
    [
        (True, True, True, True),
        (False, True, True, False),
        (True, False, True, False),
        (True, True, False, False),
    ],
)
def test_enabled(monkeypatch, flag, turbo_attention, turbo_can_patch, expected):
    monkeypatch.setattr(patch_mod, "is_primus_turbo_can_patch", lambda _ctx: turbo_can_patch)
    params = SimpleNamespace(turbo_attn_bwd_no_contiguous=flag, use_turbo_attention=turbo_attention)
    ctx = PatchContext(
        backend="megatron", phase="before_train", extra={"module_config": SimpleNamespace(params=params)}
    )
    assert patch_mod._enabled(ctx) is expected
