###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Top-k sparse attention kernels (``dsa_sparse_attention_kernel``).

On CPU: the index form, the limits, the attention's dispatch (the index form to the kernels, the mask rebuilt once
for the eager path when they cannot take the call), the fallbacks, the shipped files against their checksums and
their launch layout against the objects' own notes, and the wrapper (``kernel.py``) on a stand-in HIP runtime: the
launches it packs, the return codes it classifies, a backward whose launch is refused.
On MI355X: the kernels against the eager path, forward and backward: each of the output and the three gradients no
further from an fp32 reference than twice the eager bf16 path's error on the same call (max absolute error over the
reference's largest magnitude), with a small absolute slack."""

import ctypes
import dataclasses
import hashlib
import logging
import struct
import subprocess
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch

import primus.backends.megatron.core.transformer.mistral_large4.attention as attention
import primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel as k1
import primus.backends.megatron.core.transformer.mistral_large4.dsa_sparse_attention_kernel as k2
import primus.backends.megatron.core.transformer.mistral_large4.hip_errors as hip_errors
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
    monkeypatch.setattr(k2, "_NOTED", set())


def _topk(s, device, seed=0):
    """A top-k as the indexer returns it: per row 2048 distinct keys, the causal past first; rows with fewer than
    2048 causal keys also name keys past the query (as torch.topk over the masked scores does)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.rand(s, s, generator=g).masked_fill(
        torch.ones(s, s, dtype=torch.bool).triu_(1), float("-inf")
    )
    return scores.topk(TOPK, dim=-1).indices[None].to(device)


def _qkv(s, device, seed=1, b=1, h=H):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randn(s, b, h, D, generator=g).to(device=device, dtype=torch.bfloat16) for _ in range(3)]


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
    for h in (16, 32):  # 16 and 32 heads per rank (TP 4 and 2): in, as 8-head groups
        qh = torch.randn(s, 1, h, D, dtype=torch.bfloat16)
        assert k2.in_regime(qh, qh, qh, idx, SCALE), h
    for h in (12, 24, 64):  # not 8, 16 or 32
        qh = torch.randn(s, 1, h, D, dtype=torch.bfloat16)
        assert not k2.in_regime(qh, qh, qh, idx, SCALE), h
    q16, q8 = torch.randn(s, 1, 16, D, dtype=torch.bfloat16), torch.randn(s, 1, 8, D, dtype=torch.bfloat16)
    assert not k2.in_regime(q16, q8, q16, idx, SCALE)  # key heads other than the query's
    assert not k2.in_regime(q16, q16, q8, idx, SCALE)  # value heads other than the query's
    for b in (2, 4):  # micro-batch 2 and 4: in, one call per element
        qb, kb, vb = _qkv(s, "cpu", b=b)
        idxb = k2.index_form(torch.cat([_topk(s, "cpu", seed=i) for i in range(b)]), s)
        assert k2.in_regime(qb, kb, vb, idxb, SCALE), b
        assert not k2.in_regime(qb, kb, vb, idx, SCALE)  # the index form of another micro-batch
    qb, kb, vb = _qkv(s, "cpu", b=3)
    assert not k2.in_regime(qb, kb, vb, torch.zeros(3, s, TOPK, dtype=torch.int32), SCALE)  # micro-batch 3
    assert not k2.in_regime(q.float(), k, v, idx, SCALE)  # dtype
    for n in (2048, 2300, 8448):  # dense, not a multiple of 256, past 8192
        qn, kn, vn = _qkv(n, "cpu")
        assert not k2.in_regime(qn, kn, vn, torch.zeros(1, n, TOPK, dtype=torch.int32), SCALE), n
    t = _topk(s, "cpu")
    assert k2.index_form_wanted(t, s, 8, SCALE, 0.0, True)
    for h in (16, 32):
        assert k2.index_form_wanted(t, s, h, SCALE, 0.0, True), h
    for b in (2, 4):
        assert k2.index_form_wanted(t.expand(b, -1, -1), s, 16, SCALE, 0.0, True), b
    assert not k2.index_form_wanted(t.expand(3, -1, -1), s, 8, SCALE, 0.0, True)  # micro-batch 3
    assert not k2.index_form_wanted(t, s, 12, SCALE, 0.0, True)  # 12 heads per rank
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


# ---- CPU: micro-batch 2 and 4, 16 and 32 heads per rank (one 8-head batch-1 call per slice) ------------------------

SLICE_SHAPES = [(8, 2), (16, 1), (16, 2), (32, 1), (8, 4)]  # (heads per rank, micro-batch); 32 x 2 on the GPU


def _lse(q, k, keep):
    """Each row's log-sum-exp of its kept scores, ``[b, h, s]`` fp32."""
    sc = torch.einsum("sbhd,tbhd->bhst", q.float(), k.float()) * SCALE
    return sc.masked_fill(~keep[:, None], float("-inf")).logsumexp(-1)


class _FakeArm:
    """A stand-in for the kernels' 8-head batch-1 arm (``kernel.build(s, 1, 8, device)``): the wrapper's guards
    (contiguous ``[s, 1, 8, 128]`` bf16 q, k, v and ``[s, 1, 1024]`` output gradient, ``[1, s, 2048]`` int32 index
    form), its ``fwd``/``bwd`` split with kept state, and ``f(q, k, v, idx) -> (o, lse)`` differentiable; the math is
    the eager attention in fp32 on the slice it is given, so a result depends only on that slice."""

    def __init__(self, s, fail_at=None, error=None):
        self.s, self.fwds, self.bwds, self.calls, self.masks = s, [], 0, 0, []
        self.fail_at, self.error = fail_at, error

    def _guard(self, t, shape, dtype=torch.bfloat16):
        assert tuple(t.shape) == shape and t.dtype == dtype and t.is_contiguous(), (
            tuple(t.shape),
            t.stride(),
        )

    def fwd(self, q, k, v, idx, mask=None):
        s = self.s
        for t in (q, k, v):
            self._guard(t, (s, 1, H, D))
        self._guard(idx, (1, s, TOPK), torch.int32)
        if self.fail_at is not None and len(self.fwds) == self.fail_at:
            raise self.error
        self.fwds.append((q.data_ptr(), idx.data_ptr()))
        if mask is None:  # the key mask is built from idx only: a given one is the same idx's, reused
            mask = topk_keep_mask(idx, s, _causal(s, q.device))
            self.masks.append(idx.data_ptr())
        with torch.no_grad():
            o = sparse_topk_attention(q.float(), k.float(), v.float(), mask, SCALE).to(torch.bfloat16)
            lse = _lse(q, k, mask)
        return o, lse, mask, lse.clone()

    def bwd(self, g, q, k, v, o, mask, nl2):
        s = self.s
        self._guard(g, (s, 1, H * D))
        self._guard(o, (s, 1, H * D))
        for t in (q, k, v):
            self._guard(t, (s, 1, H, D))
        self.bwds += 1
        with torch.enable_grad():
            qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
            sparse_topk_attention(qf, kf, vf, mask, SCALE).backward(g.float())
        return tuple(t.grad.to(torch.bfloat16) for t in (qf, kf, vf))

    def __call__(self, q, k, v, idx):
        self.calls += 1
        return _FakeFn.apply(self, q, k, v, idx)


class _FakeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, arm, q, k, v, idx):
        o, lse, mask, nl2 = arm.fwd(q, k, v, idx)
        ctx.arm = arm
        ctx.save_for_backward(q, k, v, o, mask, nl2)
        ctx.mark_non_differentiable(lse)
        return o, lse

    @staticmethod
    def backward(ctx, g, _g_lse):
        return (None, *ctx.arm.bwd(g.contiguous(), *ctx.saved_tensors), None)


def _slices(h, b):
    return [(i, g) for i in range(b) for g in range(h // H)]


def _sl(x, i, g, w):
    return x[:, i : i + 1, g * w : (g + 1) * w]


def _run_on(monkeypatch, arm):
    monkeypatch.setattr(k2, "_available", lambda x: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(k2, "_arm", lambda n, d: arm)


def _batch_inputs(s, h, b, seed=3):
    q, k, v = _qkv(s, "cpu", seed=seed, b=b, h=h)
    topk = torch.cat([_topk(s, "cpu", seed=seed + 1 + i) for i in range(b)])
    g = torch.randn(s, b, h * D, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    return q, k, v, topk, g


def test_the_index_form_of_a_micro_batch_is_its_elements_index_forms():
    s = 2304
    topk = torch.cat([_topk(s, "cpu", seed=i) for i in range(4)])
    idx = k2.index_form(topk, s)
    assert idx.shape == (4, s, TOPK) and idx.dtype == torch.int32 and idx.is_contiguous()
    assert torch.equal(idx, torch.cat([k2.index_form(topk[i : i + 1], s) for i in range(4)]))


@pytest.mark.parametrize("h,b", SLICE_SHAPES)
def test_a_micro_batch_or_more_heads_is_its_slices_8_head_batch_1_calls(monkeypatch, h, b):
    s = 2304
    arm = _FakeArm(s)
    _run_on(monkeypatch, arm)
    q, k, v, topk, g = _batch_inputs(s, h, b)
    idx = k2.index_form(topk, s)
    got = _fwd_bwd(lambda a, bb, c: k2.dsa_sparse_attention(a, bb, c, idx, SCALE), q, k, v, g)
    n = len(_slices(h, b))
    assert len(arm.fwds) == n and arm.bwds == n and arm.calls == 0  # one forward and backward per slice
    # one key mask per batch element, built from its own index rows and shared by its head groups
    assert arm.masks == [idx[i : i + 1].data_ptr() for i in range(b)]
    assert len({p for _, p in arm.fwds}) == b  # each element's index rows, shared by its head groups
    assert tuple(got[0].shape) == (s, b, h * D) and got[0].dtype == torch.bfloat16
    with torch.no_grad():
        o_ng, lse = k2._Slices.apply(arm, q, k, v, idx)
    assert torch.equal(o_ng, got[0])  # a no-grad forward gives the same output
    for i, gi in _slices(h, b):
        qi, ki, vi = (_sl(t, i, gi, H).contiguous() for t in (q, k, v))
        want = _fwd_bwd(
            lambda a, bb, c: arm(a, bb, c, idx[i : i + 1])[0], qi, ki, vi, _sl(g, i, gi, H * D).contiguous()
        )
        for name, x, w, width in zip(("o", "dq", "dk", "dv"), got, want, (H * D, H, H, H)):
            assert torch.equal(_sl(x, i, gi, width), w), (name, i, gi)  # bitwise the batch-1 8-head call's
        with torch.no_grad():
            _, lse_i = arm(qi, ki, vi, idx[i : i + 1])
        assert torch.equal(lse[i : i + 1, gi * H : (gi + 1) * H], lse_i)
    # the whole call against the eager path on the whole tensors (fp32 reference: the slices are the same math)
    keep = topk_keep_mask(topk, s, _causal(s, "cpu"))
    ref = _fwd_bwd(
        lambda a, bb, c: sparse_topk_attention(a.float(), bb.float(), c.float(), keep, SCALE), q, k, v, g
    )
    for name, x, r in zip(("o", "dq", "dk", "dv"), got, ref):
        assert _err(x, r) <= 1e-2, name  # bf16 rounding of the slices' fp32 results


def test_8_heads_at_micro_batch_1_is_one_call_on_the_inputs(monkeypatch):
    s = 2304
    arm = _FakeArm(s)
    _run_on(monkeypatch, arm)
    q, k, v = _qkv(s, "cpu")
    idx = k2.index_form(_topk(s, "cpu"), s)
    o = k2.dsa_sparse_attention(q, k, v, idx, SCALE)
    assert arm.calls == 1 and len(arm.fwds) == 1 and arm.fwds[0] == (q.data_ptr(), idx.data_ptr())  # no copy
    assert torch.equal(o, arm(q, k, v, idx)[0].reshape(s, 1, -1))


def test_a_strided_value_at_16_heads(monkeypatch):
    """The value as a view into a wider tensor (as a split of a key-value projection): the slices are copied, and
    the gradient reaches only the view's half of the parent."""
    s, h, b = 2304, 16, 2
    arm = _FakeArm(s)
    _run_on(monkeypatch, arm)
    q, k, _, topk, g = _batch_inputs(s, h, b)
    idx = k2.index_form(topk, s)
    parent = torch.randn(s, b, h, 2 * D).to(torch.bfloat16).requires_grad_()
    value = parent[..., D:]
    assert not value.is_contiguous()
    o = k2.dsa_sparse_attention(q, k, value, idx, SCALE)
    o.backward(g)
    assert torch.equal(parent.grad[..., :D], torch.zeros_like(parent.grad[..., :D]))
    for i, gi in _slices(h, b):
        vi = _sl(value.detach(), i, gi, H).contiguous().requires_grad_()
        oi = arm(_sl(q, i, gi, H).contiguous(), _sl(k, i, gi, H).contiguous(), vi, idx[i : i + 1])[0]
        oi.backward(_sl(g, i, gi, H * D).contiguous())
        assert torch.equal(_sl(o.detach(), i, gi, H * D), oi.detach())
        assert torch.equal(_sl(parent.grad, i, gi, H)[..., D:], vi.grad)


@pytest.mark.parametrize(
    "error,turned_off",
    [
        (ValueError("refused"), False),
        (k2.KernelError("launch"), True),
    ],
)
def test_a_failure_on_a_later_slice_falls_back_for_the_call(monkeypatch, error, turned_off):
    """As at micro-batch 1: a refused call falls back for that call only; a launch failure turns the device off."""
    s, h, b = 2304, 16, 2
    arm = _FakeArm(s, fail_at=3, error=error)  # the last of the four slices
    _run_on(monkeypatch, arm)
    q, k, v, topk, _ = _batch_inputs(s, h, b)
    idx = k2.index_form(topk, s)
    assert k2.dsa_sparse_attention(q, k, v, idx, SCALE) is None
    assert k2._FAILED == ({0} if turned_off else set())
    if not turned_off:
        arm.fail_at = None
        assert k2.dsa_sparse_attention(q, k, v, idx, SCALE) is not None  # the next call runs the kernels


def test_only_the_loaders_own_failure_turns_the_kernels_off_while_building(monkeypatch):
    s, h, b = 2304, 16, 2
    _run_on(monkeypatch, None)

    def build(n, d):
        raise RuntimeError("HIP error at an allocation")  # a fault from elsewhere, surfacing while building

    monkeypatch.setattr(k2, "_arm", build)
    q, k, v, topk, _ = _batch_inputs(s, h, b)
    with pytest.raises(RuntimeError, match="allocation"):
        k2.dsa_sparse_attention(q, k, v, k2.index_form(topk, s), SCALE)
    assert k2._FAILED == set()

    def refused(n, d):
        raise k2.KernelError("k2v0: the runtime refused the code object k2v0_fwd.co")

    monkeypatch.setattr(k2, "_arm", refused)
    assert k2.dsa_sparse_attention(q, k, v, k2.index_form(topk, s), SCALE) is None and k2._FAILED == {0}


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("HIP error: an illegal memory access"),
        OSError("mapping"),
        torch.cuda.OutOfMemoryError("oom"),
    ],
)
def test_an_error_that_is_not_the_kernels_propagates_and_leaves_them_on(monkeypatch, error):
    s, h, b = 2304, 16, 2
    arm = _FakeArm(s, fail_at=3, error=error)
    _run_on(monkeypatch, arm)
    q, k, v, topk, _ = _batch_inputs(s, h, b)
    with pytest.raises(type(error)):
        k2.dsa_sparse_attention(q, k, v, k2.index_form(topk, s), SCALE)
    assert k2._FAILED == set()


def test_the_attention_keeps_the_index_form_at_micro_batch_2_and_16_heads(monkeypatch):
    monkeypatch.setattr(k2, "_available", lambda x: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    s = 2304
    topk = torch.cat([_topk(s, "cpu", seed=i) for i in range(2)])
    layer = types.SimpleNamespace(
        config=types.SimpleNamespace(dsa_sparse_attention_kernel=True, attention_dropout=0.0, bf16=True),
        _cached=attention.MistralLarge4Attention._cached,
        training=True,
        num_attention_heads_per_partition=16,
        softmax_scale=SCALE,
    )
    keep = attention.MistralLarge4Attention._build_keep(layer, {"keep": {}}, topk, 0)
    assert keep.dtype == torch.int32 and tuple(keep.shape) == (2, s, TOPK)
    # declined by the kernels: the eager path on the mask rebuilt from the index form, as from the top-k
    q, k, v = _qkv(s, "cpu", b=2, h=16)
    monkeypatch.setattr(attention, "dsa_sparse_attention", lambda *a: None)
    got = attention.MistralLarge4Attention._sparse_core(_module(), q, k, v, keep, softmax_scale=SCALE)
    eager = attention.MistralLarge4Attention._sparse_core(
        _module(), q, k, v, topk_keep_mask(topk, s, _causal(s, "cpu")), softmax_scale=SCALE
    )
    assert torch.equal(got, eager)


def _declines_layer(heads=16):
    return types.SimpleNamespace(
        config=types.SimpleNamespace(dsa_sparse_attention_kernel=True, attention_dropout=0.0, bf16=True),
        _cached=attention.MistralLarge4Attention._cached,
        training=True,
        num_attention_heads_per_partition=heads,
        softmax_scale=SCALE,
    )


def test_a_declined_index_form_builds_the_eager_mask_once_for_the_layers_sharing_it(monkeypatch):
    """The kernels decline every call (a device turned off, a refused call, graph capture): the full layer, its
    shared layers and a recompute of either, all on the same index form, run the eager path on one mask built once
    from it, on the stage's cached causal mask; the next full layer's top-k drops it."""
    s, b = 2304, 2
    topk = torch.cat([_topk(s, "cpu", seed=i) for i in range(b)])
    monkeypatch.setattr(attention, "index_form_wanted", lambda *a: True)
    monkeypatch.setattr(attention, "dsa_sparse_attention", lambda *a: None)
    built, causal, seen = [], [], []
    real_mask, real_causal = attention.topk_keep_mask, attention._causal_keep
    monkeypatch.setattr(attention, "topk_keep_mask", lambda *a: built.append(a[0].dtype) or real_mask(*a))
    monkeypatch.setattr(attention, "_causal_keep", lambda *a: causal.append(a[0]) or real_causal(*a))
    marker = torch.zeros(s, b, 16 * D)
    monkeypatch.setattr(
        attention, "sparse_topk_attention", lambda q, k, v, keep, sc: seen.append(keep) or marker
    )
    core = attention.MistralLarge4Attention._sparse_core
    layer, ctx = _declines_layer(), {"keep": {}}
    q = k = v = torch.zeros(s, b, 16, D, dtype=torch.bfloat16)  # read only by the stand-ins

    idx = attention.MistralLarge4Attention._build_keep(layer, ctx, topk, 0)
    assert idx.dtype == torch.int32 and ctx["keep"] == {0: idx}
    store = attention._eager_store(ctx)
    for _ in range(3):  # the full layer and two shared layers
        assert core(_module(), q, k, v, idx, softmax_scale=SCALE, eager=store) is marker
    # a checkpointed core attention's recompute: the same index form under another tensor object, the store weak
    assert core(_module(), q, k, v, idx.detach(), softmax_scale=SCALE, eager=weakref.ref(store)) is marker
    assert built == [torch.int32] and causal == [s]  # one [b, s, s] mask, one causal mask
    assert len(seen) == 4 and all(m is seen[0] for m in seen)
    assert torch.equal(seen[0], real_mask(topk, s, _causal(s, "cpu")))  # the top-k's own keep mask

    # the next full layer's index form: the held mask is dropped first, the next decline builds once more
    idx2 = attention.MistralLarge4Attention._build_keep(layer, ctx, topk.flip(0), 2)
    assert store.keep is None and attention._eager_store(ctx) is store
    core(_module(), q, k, v, idx2, softmax_scale=SCALE, eager=store)
    core(_module(), q, k, v, idx2, softmax_scale=SCALE, eager=store)
    assert built == [torch.int32] * 2 and causal == [s]  # the causal mask stays cached
    assert torch.equal(seen[-1], real_mask(topk.flip(0), s, _causal(s, "cpu")))
    # a layer that keeps the bool mask uses the same cached causal mask
    monkeypatch.setattr(attention, "index_form_wanted", lambda *a: False)
    keep = attention.MistralLarge4Attention._build_keep(layer, ctx, topk, 4)
    assert keep.dtype == torch.bool and causal == [s] and ctx["causal_keep"] is store.causal(s, "cpu")
    assert store.keep is None  # one live [b, s, s] mask per stage

    # a recompute whose forward context is gone (the weak store dead), or a direct call: for that call only
    dead = weakref.ref(attention._EagerKeep())
    assert dead() is None
    core(_module(), q, k, v, idx, softmax_scale=SCALE, eager=dead)
    core(_module(), q, k, v, idx, softmax_scale=SCALE)
    assert len(built) == 5


# ---- CPU: the wrapper (kernel.py) on a stand-in HIP runtime ---------------------------------------------------------

kernel = k2._kernel
ABI = kernel._load_abi()


def _unpack(name, params):
    """A launch's packed argument block read back: a tensor as (data pointer, element count), a scalar as its int."""
    out, i = [], 0
    for _, kind in ABI.KERNELS[name]["args"]:
        if kind == ABI.T:
            ptr = ctypes.cast(params[i], ctypes.POINTER(ctypes.c_void_p)).contents.value
            out.append((ptr, ctypes.cast(params[i + 1], ctypes.POINTER(ctypes.c_int32)).contents.value))
            i += 2
        else:
            out.append(ctypes.cast(params[i], ctypes.POINTER(ctypes.c_int32)).contents.value)
            i += 1
    assert i == len(params)
    return out


class _Runtime:
    """A stand-in for the HIP runtime's module interface: ``hipModuleLaunchKernel`` records each launch (kernel,
    grid, block, arguments read back) and returns ``codes.get(kernel, 0)``; ``hipGetLastError`` counts the clears.
    """

    def __init__(self, codes=None):
        self.codes, self.launches, self.cleared = dict(codes or {}), [], 0
        self.funcs = {name: ctypes.c_void_p(n + 1) for n, name in enumerate(ABI.KERNELS)}
        self._names = {fn.value: name for name, fn in self.funcs.items()}

    def hipModuleLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shared, stream, params, extra):
        name = self._names[fn.value]
        assert (by, bz, shared, extra) == (1, 1, 0, None)
        self.launches.append((name, (gx, gy, gz), bx, _unpack(name, params)))
        return self.codes.get(name, 0)

    def hipGetLastError(self):
        self.cleared += 1
        return 0

    def args(self, name):
        """Each launch of ``name``: its arguments by the table's names."""
        names = [a for a, _ in ABI.KERNELS[name]["args"]]
        return [dict(zip(names, vals)) for n, _, _, vals in self.launches if n == name]


def _cpu_arm(monkeypatch, s, rt):
    """``kernel.build``'s ``f`` for (s, 1, 8) on the CPU, its launches made through ``rt``."""
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: types.SimpleNamespace(cuda_stream=0))
    dev = torch.device("cpu")
    return kernel._wrap(s, 1, H, dev, kernel._launcher(rt, rt.funcs, ABI, dev))


def _run_wrapper(monkeypatch, rt):
    """``dsa_sparse_attention`` on the real ``_arm`` and wrapper, its launches made through ``rt``."""
    monkeypatch.setattr(k2, "_available", lambda x: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(k2, "_ARMS", {})
    monkeypatch.setattr(kernel, "build", lambda s, b, h, d: _cpu_arm(monkeypatch, s, rt))


def test_both_kernel_packages_share_one_hip_error_rule():
    assert kernel.KernelError is k1._kernel.KernelError is k2.KernelError is hip_errors.KernelError
    assert (
        hip_errors.STICKY == frozenset([214, 700, 702, 709, 710, 719, 999]) and hip_errors.OUT_OF_MEMORY == 2
    )


def _load_hip(rc_load, rc_function=0):
    cleared = []
    hip = types.SimpleNamespace(
        hipModuleLoadData=lambda m, i: rc_load,
        hipModuleGetFunction=lambda f, m, n: rc_function,
        hipGetLastError=lambda: cleared.append(1) or rc_load,
    )
    return hip, cleared


def test_a_refused_load_clears_the_runtimes_last_error():
    hip, cleared = _load_hip(1)  # hipErrorInvalidValue
    with pytest.raises(k2.KernelError, match="refused the code object k2v0_mask.co"):
        kernel._load(hip, ABI.KERNELS["mask"])
    assert cleared == [1]  # torch's next launch check does not see it
    hip, cleared = _load_hip(0, rc_function=500)  # hipErrorNotFound
    with pytest.raises(k2.KernelError, match="no kernel k2v0_mask_kernel"):
        kernel._load(hip, ABI.KERNELS["mask"])
    assert cleared == [1]


@pytest.mark.parametrize(
    "rc", [214, 700, 702, 709, 710, 719, 999]
)  # ECC, illegal address, launch timeout, context destroyed, assert, launch failure, unknown
def test_a_sticky_fault_surfacing_at_a_load_is_raised_and_not_cleared(rc):
    hip, cleared = _load_hip(rc)
    with pytest.raises(RuntimeError, match="device fault") as err:
        kernel._load(hip, ABI.KERNELS["fwd"])
    assert not isinstance(err.value, k2.KernelError) and cleared == []


def test_out_of_memory_at_a_load_is_raised_and_cleared_not_a_fallback():
    """hipErrorOutOfMemory (2) is no refusal: the eager path needs more memory, so it is raised (cleared first)."""
    hip, cleared = _load_hip(2)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="out of memory"):
        kernel._load(hip, ABI.KERNELS["fwd"])
    assert cleared == [1]


@pytest.mark.parametrize(
    "rc,error,cleared",
    [(1, k2.KernelError, 1), (701, k2.KernelError, 1), (2, torch.cuda.OutOfMemoryError, 1)]
    + [(rc, RuntimeError, 0) for rc in (700, 719)],
)
def test_a_launch_is_classified_as_a_load_is(monkeypatch, rc, error, cleared):
    s = 256
    rt = _Runtime({"fwd": rc})
    f = _cpu_arm(monkeypatch, s, rt)
    q, k, v = _qkv(s, "cpu")
    with pytest.raises(error) as err:
        f.fwd(q, k, v, torch.zeros(1, s, TOPK, dtype=torch.int32))
    assert (error is not RuntimeError or not isinstance(err.value, k2.KernelError)) and rt.cleared == cleared


def test_the_wrapper_packs_each_launch_as_the_table_lays_it_out(monkeypatch):
    s = 512
    rt = _Runtime()
    f = _cpu_arm(monkeypatch, s, rt)
    q, k, v = (t.requires_grad_() for t in _qkv(s, "cpu"))
    idx = torch.zeros(1, s, TOPK, dtype=torch.int32)
    o, lse = f(q, k, v, idx)
    o.backward(torch.ones_like(o))
    assert [n for n, *_ in rt.launches] == ["mask", "fwd", "delta", "kvqo"]
    assert all(block == ABI.KERNELS[n]["block"] for n, _, block, _ in rt.launches)
    (mask,) = rt.args("mask")
    (fwd,) = rt.args("fwd")
    (kvqo,) = rt.args("kvqo")
    assert mask["idx"] == (idx.data_ptr(), idx.numel()) and mask["seq_len"] == s
    assert mask["mask"][1] == s * (s // 32)  # [1, s, s/32] int32
    assert fwd["q"] == (q.data_ptr(), q.numel()) and fwd["o"] == (o.data_ptr(), o.numel())
    assert fwd["lse"] == (lse.data_ptr(), lse.numel()) and fwd["mask"] == mask["mask"]
    assert fwd["stride_q_n"] == fwd["stride_kv_n"] == H * D and fwd["head_dim"] == D
    assert kvqo["mask"] == mask["mask"] and kvqo["nl2"] == fwd["nl2"] and kvqo["dq"][1] == q.numel()


@pytest.mark.parametrize("h,b", [(16, 1), (8, 2), (32, 2)])
def test_the_slice_loop_builds_each_elements_key_bitmask_once(monkeypatch, h, b):
    """One mask launch per batch element, from that element's index rows; every forward and backward launch of its
    head groups reads that one bitmask, and the call saves one bitmask per element (and one row term per slice).
    """
    s = 256
    rt = _Runtime()
    f = _cpu_arm(monkeypatch, s, rt)
    q, k, v = (t.requires_grad_() for t in _qkv(s, "cpu", b=b, h=h))
    idx = torch.zeros(b, s, TOPK, dtype=torch.int32)
    o, _ = k2._Slices.apply(f, q, k, v, idx)
    n = len(_slices(h, b))
    assert (
        len(o.grad_fn.saved_tensors) == 4 + b + n
    )  # q, k, v, o, a bitmask per element, a row term per slice
    o.backward(torch.ones_like(o))
    masks = rt.args("mask")
    assert [m["idx"][0] for m in masks] == [idx[i : i + 1].data_ptr() for i in range(b)]
    assert len({m["mask"] for m in masks}) == b
    fwds, kvqos = rt.args("fwd"), rt.args("kvqo")
    assert len(fwds) == len(kvqos) == len(rt.args("delta")) == n
    for (i, _), fw, bw in zip(_slices(h, b), fwds, kvqos):
        assert fw["mask"] == bw["mask"] == masks[i]["mask"]


@pytest.mark.parametrize("h,b", [(8, 1), (16, 2)])  # one call on the inputs; the slice loop
def test_a_refused_backward_launch_fails_the_step_and_turns_the_device_off(monkeypatch, caplog, h, b):
    """A backward launch the runtime refuses cannot fall back (the forward ran on the kernels): the error propagates
    out of backward(), the device is turned off (later forwards return None and the eager path runs), and a warning
    is logged once, also when a second micro-batch's backward fails the same way."""
    s = 2304
    rt = _Runtime({"kvqo": 1})
    _run_wrapper(monkeypatch, rt)
    q, k, v = (t.requires_grad_() for t in _qkv(s, "cpu", b=b, h=h))
    idx = torch.zeros(b, s, TOPK, dtype=torch.int32)
    outs = [k2.dsa_sparse_attention(q, k, v, idx, SCALE) for _ in range(2)]  # two micro-batches in flight
    assert all(o is not None for o in outs) and not k2._FAILED
    with caplog.at_level(logging.INFO, logger=k2.__name__):
        for o in outs:
            with pytest.raises(k2.KernelError, match="launch of kvqo"):
                o.sum().backward()
    assert k2._FAILED == {0} and rt.cleared == 2
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1 and "backward launch failed" in warned[0].getMessage(), caplog.records
    launched = len(rt.launches)
    assert k2.dsa_sparse_attention(q, k, v, idx, SCALE) is None and len(rt.launches) == launched


def _msgpack(data, i=0):
    """``(value, next offset)``: the MessagePack subset an AMDGPU code object's metadata note uses."""
    c = data[i]
    i += 1
    if c <= 0x7F or c >= 0xE0:
        return (c if c <= 0x7F else c - 0x100), i
    if c in (0xC0, 0xC2, 0xC3):
        return {0xC0: None, 0xC2: False, 0xC3: True}[c], i
    fixed = {0xCA: ">f", 0xCB: ">d", 0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q"}
    fixed.update({0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"})
    if c in fixed:
        return struct.unpack_from(fixed[c], data, i)[0], i + struct.calcsize(fixed[c])
    sized = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I", 0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}
    sized.update({0xDC: ">H", 0xDD: ">I", 0xDE: ">H", 0xDF: ">I"})
    if c in sized:
        n = struct.unpack_from(sized[c], data, i)[0]
        i += struct.calcsize(sized[c])
    elif 0x80 <= c <= 0x9F:
        n = c & 0x0F
    elif 0xA0 <= c <= 0xBF:
        n = c & 0x1F
    else:
        raise ValueError("MessagePack type 0x%02x" % c)
    if c in (0xC4, 0xC5, 0xC6):
        return bytes(data[i : i + n]), i + n
    if 0xA0 <= c <= 0xBF or c in (0xD9, 0xDA, 0xDB):
        return bytes(data[i : i + n]).decode(), i + n
    out = []
    for _ in range(n * (2 if (0x80 <= c <= 0x8F or c in (0xDE, 0xDF)) else 1)):
        x, i = _msgpack(data, i)
        out.append(x)
    return (dict(zip(out[::2], out[1::2])) if (0x80 <= c <= 0x8F or c in (0xDE, 0xDF)) else out), i


def _amdgpu_metadata(path):
    """The code object's ``NT_AMDGPU_METADATA`` note (ELF64 ``SHT_NOTE`` sections), decoded."""
    data = path.read_bytes()
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum = struct.unpack_from("<HH", data, 58)
    for n in range(shnum):
        _, kind, _, _, off, size = struct.unpack_from("<IIQQQQ", data, shoff + n * shentsize)
        j = off
        while kind == 7 and j < off + size:
            namesz, descsz, note = struct.unpack_from("<III", data, j)
            j += 12
            name = data[j : j + namesz].rstrip(b"\0")
            j += (namesz + 3) // 4 * 4
            if name == b"AMDGPU" and note == 32:
                return _msgpack(data[j : j + descsz])[0]
            j += (descsz + 3) // 4 * 4
    raise AssertionError("no AMDGPU metadata note in %s" % path)


def _notes(value, indent=0):
    """The metadata as ``llvm-readelf --notes`` prints it (YAML, the keys in their stored order)."""
    pad, out = " " * indent, []
    items = value.items() if isinstance(value, dict) else [("-", x) for x in value]
    for key, x in items:
        sep = "" if key == "-" else ":"
        if isinstance(x, (dict, list)):
            out.append("%s%s%s\n%s" % (pad, key, sep, _notes(x, indent + 2)))
        else:
            out.append("%s%s%s %s\n" % (pad, key, sep, x))
    return "".join(out)


def test_the_launch_layout_matches_the_shipped_objects_notes(tmp_path):
    """``check_abi.py`` (the build's check of ``k2v0_abi.py``, which the wrapper packs launches by, against each
    object's notes) on the shipped code objects, their metadata notes read without the ROCm toolchain; a layout
    that differs from an object's is caught."""
    for spec in ABI.KERNELS.values():
        meta = _amdgpu_metadata(KDIR / spec["file"])
        (tmp_path / spec["file"].replace(".co", ".notes")).write_text(_notes(meta))
    check = [sys.executable, "-I", "-B", str(KDIR / "check_abi.py"), str(tmp_path)]
    run = subprocess.run(check, capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.count(" OK") == len(ABI.KERNELS), run.stdout + run.stderr
    notes = tmp_path / "k2v0_mask.notes"
    notes.write_text(notes.read_text().replace(".kernarg_segment_size: ", ".kernarg_segment_size: 1", 1))
    run = subprocess.run(check, capture_output=True, text=True)
    assert run.returncode == 1 and "mask entries" in run.stdout and "DIFFERS" in run.stdout, run.stdout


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


@requires_gfx950
@pytest.mark.parametrize("h,b", [(8, 2), (16, 1), (16, 2), (32, 1), (32, 2), (16, 4)])
def test_a_micro_batch_or_more_heads_is_bitwise_its_slices_kernel_calls(h, b):
    """The slice loop on the kernels at s=4096: o, lse, dq, dk and dv of every slice bitwise those of the 8-head
    batch-1 call on it, and the whole call within the accepted error rule against an fp32 reference."""
    s = 4096
    q, k, v = _qkv(s, "cuda", seed=10 * h + b, b=b, h=h)
    topk = torch.cat([_topk(s, "cuda", seed=10 * h + b + 1 + i) for i in range(b)])
    idx = k2.index_form(topk, s)
    g = torch.randn(s, b, h * D, device="cuda").to(torch.bfloat16)
    got = _fwd_bwd(lambda a, bb, c: k2.dsa_sparse_attention(a, bb, c, idx, SCALE), q, k, v, g)
    assert got[0] is not None and not k2._FAILED
    f = k2._arm(s, q.device)
    with torch.no_grad():
        o_ng, lse = k2._Slices.apply(f, q, k, v, idx)
    assert torch.equal(o_ng, got[0])
    for i, gi in _slices(h, b):
        qi, ki, vi = (_sl(t, i, gi, H).contiguous() for t in (q, k, v))
        want = _fwd_bwd(
            lambda a, bb, c: f(a, bb, c, idx[i : i + 1])[0], qi, ki, vi, _sl(g, i, gi, H * D).contiguous()
        )
        for name, x, w, width in zip(("o", "dq", "dk", "dv"), got, want, (H * D, H, H, H)):
            assert torch.equal(_sl(x, i, gi, width), w.reshape(_sl(x, i, gi, width).shape)), (name, i, gi)
        with torch.no_grad():
            _, lse_i = f(qi, ki, vi, idx[i : i + 1])
        assert torch.equal(lse[i : i + 1, gi * H : (gi + 1) * H], lse_i)
    keep = topk_keep_mask(topk, s, _causal(s, "cuda"))
    ref = _fwd_bwd(
        lambda a, bb, c: sparse_topk_attention(a.float(), bb.float(), c.float(), keep, SCALE), q, k, v, g
    )
    eager = _fwd_bwd(lambda a, bb, c: sparse_topk_attention(a, bb, c, keep, SCALE), q, k, v, g)
    for name, x, e, r in zip(("o", "dq", "dk", "dv"), got, eager, ref):
        assert _err(x, r.float()) <= 2.0 * _err(e, r.float()) + 1e-3, name


@requires_gfx950
@pytest.mark.parametrize("h,b", [(16, 2), (32, 2)])
def test_the_slice_loop_holds_one_slices_copies_at_a_time(h, b):
    """Peak memory of one forward and backward over what it returns (o, dq, dk, dv): one slice's copies and results
    (the backward's: g, q, k, v, o in, dq, dk, dv out, 8 x [s, 1, 8, 128] bf16), the kept state (one key bitmask
    [1, s, s/32] int32 per batch element, shared by its head groups, and one nl2 [1, 8, s] fp32 per slice) and the
    whole call's lse, plus 16 MiB for the allocator's rounding and the kernels' scratch."""
    s = 4096
    q, k, v = (t.requires_grad_() for t in _qkv(s, "cuda", seed=5, b=b, h=h))
    idx = k2.index_form(torch.cat([_topk(s, "cuda", seed=6 + i) for i in range(b)]), s)
    g = torch.randn(s, b, h * D, device="cuda").to(torch.bfloat16)

    def unit():
        o = k2.dsa_sparse_attention(q, k, v, idx, SCALE)
        o.backward(g)
        out = (o.detach(), q.grad, k.grad, v.grad)
        q.grad = k.grad = v.grad = None
        return out

    unit()  # builds the arm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = unit()
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before - sum(t.numel() * t.element_size() for t in out)
    n = len(_slices(h, b))
    one_slice = 8 * s * H * D * 2
    kept = b * s * (s // 32) * 4 + n * H * s * 4
    lse = b * h * s * 4
    assert extra <= one_slice + kept + lse + 16 * 2**20, (extra / 2**20, n)
