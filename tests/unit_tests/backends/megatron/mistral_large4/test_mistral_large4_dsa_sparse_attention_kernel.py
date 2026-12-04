###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Top-k sparse attention kernels (``dsa_sparse_attention_kernel``).

On CPU: the index form, the limits, the attention's dispatch (the index form to the kernels, the mask rebuilt for
the eager path when they cannot take the call), the fallbacks and the shipped files against their checksums.
On MI355X: the kernels against the eager path, forward and backward: each of the output and the three gradients no
further from an fp32 reference than twice the eager bf16 path's error on the same call (max absolute error over the
reference's largest magnitude), with a small absolute slack."""

import dataclasses
import hashlib
import types
from pathlib import Path

import pytest
import torch

import primus.backends.megatron.core.transformer.mistral_large4.attention as attention
import primus.backends.megatron.core.transformer.mistral_large4.dsa_sparse_attention_kernel as k2
from primus.backends.megatron.core.transformer.mistral_large4.attention import (
    sparse_topk_attention,
    topk_keep_mask,
)
from primus.core.utils.gpu_arch import is_gfx950

from .test_mistral_large4 import build_config

KDIR = Path(k2.__file__).parent
TOPK, H, D = 2048, 8, 128
SCALE = D**-0.5

requires_gfx950 = pytest.mark.skipif(
    not (getattr(torch.version, "hip", None) and is_gfx950()), reason="the kernels are gfx950 code objects"
)


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(k2, "_FAILED", set())


def _topk(s, device, seed=0):
    """A top-k as the indexer returns it: per row 2048 distinct keys, the causal past first; rows with fewer than
    2048 causal keys also name keys past the query (as torch.topk over the masked scores does)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.rand(s, s, generator=g).masked_fill(
        torch.ones(s, s, dtype=torch.bool).triu_(1), float("-inf")
    )
    return scores.topk(TOPK, dim=-1).indices[None].to(device)


def _qkv(s, device, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randn(s, 1, H, D, generator=g).to(device=device, dtype=torch.bfloat16) for _ in range(3)]


def _causal(s, device):
    return torch.ones(s, s, dtype=torch.bool, device=device).tril_()


# ---- CPU ----------------------------------------------------------------------------------------------------------


def test_the_index_form_keeps_exactly_the_keep_masks_keys():
    s = 2304
    topk = _topk(s, "cpu")
    idx = k2.index_form(topk, s)
    assert idx.dtype == torch.int32 and idx.is_contiguous()
    i = torch.arange(s)[:, None]
    assert bool(((idx < 0) | (idx <= i)).all())  # nothing past the query
    assert torch.equal(topk_keep_mask(idx, s, _causal(s, "cpu")), topk_keep_mask(topk, s, _causal(s, "cpu")))


def test_the_limits(monkeypatch):
    monkeypatch.setattr(k2, "_available", lambda x: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    s = 2304
    q, k, v = _qkv(s, "cpu")
    idx = k2.index_form(_topk(s, "cpu"), s)
    assert k2.in_regime(q, k, v, idx, SCALE)
    assert not k2.in_regime(q, k, v, idx, SCALE, dropout_p=0.1)  # attention dropout
    assert not k2.in_regime(q, k, v, idx, SCALE * 1.1)  # another scale
    assert not k2.in_regime(q, k, v, idx.long(), SCALE)  # the index form is int32
    q16 = torch.randn(s, 1, 16, D, dtype=torch.bfloat16)
    assert not k2.in_regime(q16, q16, q16, idx, SCALE)  # 16 heads per rank (TP 4)
    assert not k2.in_regime(q.float(), k, v, idx, SCALE)  # dtype
    for n in (2048, 2300, 8448):  # dense, not a multiple of 256, past 8192
        qn, kn, vn = _qkv(n, "cpu")
        assert not k2.in_regime(qn, kn, vn, torch.zeros(1, n, TOPK, dtype=torch.int32), SCALE), n
    t = _topk(s, "cpu")
    assert k2.index_form_wanted(t, s, 8, SCALE, 0.0, True)
    assert not k2.index_form_wanted(t[..., :64], s, 8, SCALE, 0.0, True)  # top-k
    # 64 heads per rank (TP 1): the cached mask, never rebuilt per call
    assert not k2.index_form_wanted(t, s, 64, SCALE, 0.0, True)
    assert not k2.index_form_wanted(t, s, 8, SCALE, 0.1, True) and not k2.index_form_wanted(
        t, s, 8, SCALE * 2, 0.0, True
    )
    assert not k2.index_form_wanted(t, s, 8, SCALE, 0.0, False)  # fp32 activations
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not k2.index_form_wanted(t, s, 8, SCALE, 0.0, True)  # under graph capture
    monkeypatch.undo()
    assert not k2.index_form_wanted(t, s, 8, SCALE, 0.0, True)  # no gfx950 here
    assert k2.dsa_sparse_attention(q, k, v, idx, SCALE) is None


def _module(dropout=0.0):
    return types.SimpleNamespace(config=types.SimpleNamespace(attention_dropout=dropout), training=True)


def test_the_attention_sends_the_index_form_to_the_kernels_and_rebuilds_the_mask_when_they_cannot(
    monkeypatch,
):
    s = 2304
    q, k, v = _qkv(s, "cpu")
    topk = _topk(s, "cpu")
    idx = k2.index_form(topk, s)
    eager = attention.MistralLarge4Attention._sparse_core(
        _module(), q, k, v, topk_keep_mask(topk, s, _causal(s, "cpu")), softmax_scale=SCALE
    )
    seen = []
    monkeypatch.setattr(attention, "dsa_sparse_attention", lambda *a: seen.append(a[3].dtype) or None)
    got = attention.MistralLarge4Attention._sparse_core(_module(), q, k, v, idx, softmax_scale=SCALE)
    assert seen == [torch.int32] and torch.equal(got, eager)  # declined: the eager path on the rebuilt mask
    marker = torch.zeros(s, 1, H * D)
    monkeypatch.setattr(attention, "dsa_sparse_attention", lambda *a: marker)
    assert (
        attention.MistralLarge4Attention._sparse_core(_module(), q, k, v, idx, softmax_scale=SCALE) is marker
    )
    seen.clear()
    monkeypatch.setattr(attention, "dsa_sparse_attention", lambda *a: seen.append(1))
    attention.MistralLarge4Attention._sparse_core(
        _module(), q, k, v, topk_keep_mask(topk, s, _causal(s, "cpu")), softmax_scale=SCALE
    )
    assert not seen  # a bool mask never reaches the kernels


def test_the_keep_is_the_index_form_only_with_the_switch_on_and_the_kernels_able_to_run(monkeypatch):
    s = 2304
    topk = _topk(s, "cpu")
    for on, able, want in ((True, True, torch.int32), (True, False, torch.bool), (False, True, torch.bool)):
        monkeypatch.setattr(attention, "index_form_wanted", lambda t, n, h, sc, p, bf, able=able: able)
        layer = types.SimpleNamespace(
            config=types.SimpleNamespace(dsa_sparse_attention_kernel=on, attention_dropout=0.0, bf16=True),
            _cached=attention.MistralLarge4Attention._cached,
            training=True,
            num_attention_heads_per_partition=8,
            softmax_scale=SCALE,
        )
        ctx = {"keep": {}}
        keep = attention.MistralLarge4Attention._build_keep(layer, ctx, topk, 3)
        assert keep.dtype == want and ctx["keep"] == {3: keep}


def test_the_switch_reads_strictly():
    cfg = build_config()
    assert dataclasses.replace(cfg, dsa_sparse_attention_kernel="off").dsa_sparse_attention_kernel is False
    assert dataclasses.replace(cfg, dsa_sparse_attention_kernel="true").dsa_sparse_attention_kernel is True
    assert build_config().dsa_sparse_attention_kernel is False  # off without the preset


def test_a_failed_load_turns_the_device_off_and_a_refused_call_does_not(monkeypatch):
    monkeypatch.setattr(k2, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    s = 2304
    q, k, v = _qkv(s, "cpu")
    idx = k2.index_form(_topk(s, "cpu"), s)

    def refuse(*a):
        raise ValueError("inputs")

    monkeypatch.setattr(k2, "_arm", lambda n, d: refuse)
    assert k2.dsa_sparse_attention(q, k, v, idx, SCALE) is None and not k2._FAILED

    def broken(n, d):
        raise OSError("no code object")

    monkeypatch.setattr(k2, "_arm", broken)
    assert k2.dsa_sparse_attention(q, k, v, idx, SCALE) is None and k2._FAILED == {0}
    monkeypatch.setattr(k2, "_arm", lambda n, d: pytest.fail("tried again"))
    assert k2.dsa_sparse_attention(q, k, v, idx, SCALE) is None


def test_the_shipped_files_match_their_checksums():
    lines = (KDIR / "SHA256SUMS").read_text().splitlines()
    assert lines
    for line in lines:
        digest, name = line.split()
        assert hashlib.sha256((KDIR / name).read_bytes()).hexdigest() == digest, name


# ---- MI355X -------------------------------------------------------------------------------------------------------


def _err(x, ref):
    return float((x.float() - ref).abs().max()) / (float(ref.abs().max()) or 1.0)


def _fwd_bwd(fn, q, k, v, g):
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    o = fn(q, k, v)
    o.backward(g)
    return o.detach(), q.grad, k.grad, v.grad


@requires_gfx950
@pytest.mark.parametrize("s", [2304, 4096])
def test_the_kernels_hold_the_accepted_error_rule_forward_and_backward(s):
    q, k, v = _qkv(s, "cuda", seed=s)
    topk = _topk(s, "cuda", seed=s)
    idx = k2.index_form(topk, s)
    keep = topk_keep_mask(topk, s, _causal(s, "cuda"))
    g = torch.randn(s, 1, H * D, device="cuda").to(torch.bfloat16)
    ref = _fwd_bwd(
        lambda a, b, c: sparse_topk_attention(a.float(), b.float(), c.float(), keep, SCALE), q, k, v, g
    )
    eager = _fwd_bwd(lambda a, b, c: sparse_topk_attention(a, b, c, keep, SCALE), q, k, v, g)
    calls = []

    def kern(a, b, c):
        out = k2.dsa_sparse_attention(a, b, c, idx, SCALE)
        calls.append(out is not None)
        return out

    got = _fwd_bwd(kern, q, k, v, g)
    assert calls == [True]
    # twice the eager path's error on the same call, with 1e-3 of absolute slack: a call on which the eager path
    # is unusually accurate would otherwise fail on the kernel's ordinary error
    for name, x, e, r in zip(("o", "dq", "dk", "dv"), got, eager, ref):
        assert _err(x, r.float()) <= 2.0 * _err(e, r.float()) + 1e-3, name


@requires_gfx950
def test_the_attention_runs_the_kernels_end_to_end(monkeypatch):
    calls = []
    real = attention.dsa_sparse_attention

    def spy(*a):
        out = real(*a)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(attention, "dsa_sparse_attention", spy)
    s = 4096
    q, k, v = _qkv(s, "cuda", seed=5)
    topk = _topk(s, "cuda", seed=5)
    keep = topk_keep_mask(topk, s, _causal(s, "cuda"))
    g = torch.randn(s, 1, H * D, device="cuda").to(torch.bfloat16)
    eager = _fwd_bwd(
        lambda a, b, c: attention.MistralLarge4Attention._sparse_core(
            _module(), a, b, c, keep, softmax_scale=SCALE
        ),
        q,
        k,
        v,
        g,
    )
    got = _fwd_bwd(
        lambda a, b, c: attention.MistralLarge4Attention._sparse_core(
            _module(), a, b, c, k2.index_form(topk, s), softmax_scale=SCALE
        ),
        q,
        k,
        v,
        g,
    )
    assert calls == [
        True
    ]  # the kernels ran (a decline would rebuild the mask and match the eager path exactly)
    for name, x, e in zip(("o", "dq", "dk", "dv"), got, eager):
        assert 0 < _err(x, e.float()) < 0.05, name  # the same attention, bf16 apart


def test_a_failed_backward_launch_turns_the_device_off(monkeypatch):
    f = types.SimpleNamespace()
    monkeypatch.setattr(k2, "_ARMS", {})
    fake_kernel = types.SimpleNamespace(build=lambda s, b, h, d: f)
    monkeypatch.setitem(__import__("sys").modules, k2.__name__ + ".kernel", fake_kernel)
    monkeypatch.setattr(k2, "kernel", fake_kernel, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert k2._arm(2304, torch.device("cpu")) is f
    f.on_failure()
    assert k2._FAILED == {0}
