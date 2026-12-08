###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DSA indexer kernels (``dsa_indexer_kernel``).

On CPU: the limits, the indexer's dispatch and fallbacks, micro-batch 2 and 4 as per-element batch-1 calls (on a
stand-in for the kernels), the shipped files against their checksums and generators.
On MI355X: the code objects rebuilt from the committed text, and the selection against Megatron's
``fused_qk_topk_naive`` by the tie rule: where the two selections differ, every key in one and not the other must
score within 1e-3 x the row's scale of the row's 2048th fp32 score (the scale: the larger of that score's magnitude
and the row's median magnitude); rows with at most 2048 causal keys must select exactly the naive set. A micro-batch
of 2 or 4 must equal its elements' batch-1 calls bitwise, on the batch-1 workspace."""

import dataclasses
import hashlib
import os
import struct
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from megatron.core.transformer.experimental_attention_variant.dsa import (
    fused_qk_topk_naive,
)

import primus.backends.megatron.core.transformer.mistral_large4.attention as attention
import primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel as dsa
from primus.core.utils.gpu_arch import is_gfx950

from .test_mistral_large4 import build_config

KDIR = Path(dsa.__file__).parent
TOPK, H, D = 2048, 32, 128

requires_gfx950 = pytest.mark.skipif(
    not (getattr(torch.version, "hip", None) and is_gfx950()), reason="the kernels are gfx950 code objects"
)


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    """Each test starts with no device marked failed, nothing built or noted, and no
    workspace or last stream held. Kept across tests, once per process as in a run: the loaded code objects and the
    HIP runtime they were loaded through (``kernel._LOADED``, ``kernel._HIP``, ``hip_runtime._RESOLVED``)."""
    monkeypatch.setattr(dsa, "_FAILED", set())
    monkeypatch.setattr(dsa, "_ARMS", {})
    monkeypatch.setattr(dsa, "_NOTED", set())
    monkeypatch.setattr(dsa._kernel, "_HELD", {})
    monkeypatch.setattr(dsa._kernel, "_LAST_STREAM", {})


def _inputs(s, device, seed=0, b=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(s, b, H, D, generator=g).to(device=device, dtype=torch.bfloat16)
    k = torch.randn(s, b, D, generator=g).to(device=device, dtype=torch.bfloat16)
    w = (torch.randn(s, b, H, generator=g) * (H**-0.5) * (D**-0.5)).to(device=device)
    return q, k, w


# ---- CPU ----------------------------------------------------------------------------------------------------------


def test_the_limits(monkeypatch):
    real_available = dsa.dsa_indexer_kernel_available
    monkeypatch.setattr(dsa, "dsa_indexer_kernel_available", lambda x: True)
    q, k, w = _inputs(2304, "cpu")
    assert dsa.in_regime(q, k, w, TOPK)
    assert not dsa.in_regime(q, k, w, 1024)  # top-k
    assert not dsa.in_regime(q, k, w, None) and not dsa.in_regime(
        q, k, w, 2048.0
    )  # not an int: outside, no raise
    assert not dsa.in_regime(q.float(), k, w, TOPK)  # dtype
    assert not dsa.in_regime(q, k, w.bfloat16(), TOPK)
    for s in (2048, 2300, 8448):  # at most index_topk (dense), not a multiple of 256, past 8192
        q, k, w = _inputs(s, "cpu")
        assert not dsa.in_regime(q, k, w, TOPK), s
    for b in (2, 4):  # micro-batch 2 and 4: one kernel call per batch element
        q, k, w = _inputs(2304, "cpu", b=b)
        assert dsa.in_regime(q, k, w, TOPK), b
    for b in (3, 8):  # other micro-batch sizes: outside
        q, k, w = _inputs(2304, "cpu", b=b)
        assert not dsa.in_regime(q, k, w, TOPK), b
    q, k, w = _inputs(2304, "cpu", b=2)
    # q's batch not k's or the weights'
    assert not dsa.in_regime(q, k[:, :1], w, TOPK) and not dsa.in_regime(q, k, w[:, :1], TOPK)
    q, k, w = _inputs(2304, "cpu")
    for args in (
        (q[..., :64], k, w),  # head dim
        (q[:, :, :16], k, w[..., :16]),  # 16 index heads
        (q, k.float(), w),  # key dtype
        (q, k[:2048], w),  # key length
        (q, k, w[..., :16]),  # head weights' shape
        (q[0], k, w),  # dimensions
    ):
        assert not dsa.in_regime(*args, TOPK)
    # back to the real check only (monkeypatch.undo would also undo the autouse fixture's state)
    monkeypatch.setattr(dsa, "dsa_indexer_kernel_available", real_available)
    q, k, w = _inputs(2304, "cpu")
    assert not dsa.dsa_indexer_kernel_available(q) and dsa.dsa_indexer_topk(q, k, w, TOPK) is None


def _indexer(kernel_on):
    cfg = build_config()
    cfg.dsa_indexer_kernel = kernel_on
    return attention.MistralLarge4Indexer(cfg)


@pytest.mark.parametrize("kernel_on", [False, True])
def test_the_indexer_dispatches_and_falls_back_to_the_naive_path(monkeypatch, kernel_on):
    seen = []

    def fake(q, k, w, topk):
        seen.append((tuple(q.shape), q.dtype, k.dtype, w.dtype, topk))
        return None  # outside the limits: the naive path runs

    monkeypatch.setattr(attention, "dsa_indexer_topk", fake)
    ix = _indexer(kernel_on)
    s = 12
    x = torch.randn(s, 1, ix.config.hidden_size)
    pos = torch.arange(s)
    freqs = None
    ix.use_rope = False
    got = ix(x, pos, freqs)
    assert len(seen) == int(kernel_on)
    if kernel_on:  # q and k as the indexer computed them (no cast), the fp32 head weights, the top-k
        assert seen[0] == ((s, 1, ix.n_heads, ix.head_dim), x.dtype, x.dtype, torch.float32, ix.topk)
    monkeypatch.setattr(attention, "dsa_indexer_topk", lambda *a: torch.full((1, s, ix.topk), 7))
    other = ix(x, pos, freqs)
    if kernel_on:
        assert (other == 7).all()  # the kernel's result is the indexer's
    else:
        assert torch.equal(other, got)  # switch off: never asked


def test_the_switch_reads_strictly():
    cfg = build_config()
    assert dataclasses.replace(cfg, dsa_indexer_kernel="off").dsa_indexer_kernel is False
    assert dataclasses.replace(cfg, dsa_indexer_kernel="true").dsa_indexer_kernel is True
    assert build_config().dsa_indexer_kernel is False  # off without the preset


def test_a_failed_device_falls_back_once_and_an_out_of_memory_error_is_raised(monkeypatch, caplog):
    """No fallback on out-of-memory: the naive path needs more memory than the kernels' workspace."""
    monkeypatch.setattr(dsa, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []
    q, k, w = _inputs(2304, "cpu")

    def oom(*args):  # as _arm(s, device) while building, as the built f(q, k, w) at a call
        calls.append(args[0].size(0) if torch.is_tensor(args[0]) else args[0])
        raise torch.cuda.OutOfMemoryError("no room")

    monkeypatch.setattr(dsa, "_arm", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        dsa.dsa_indexer_topk(q, k, w, TOPK)  # while building the workspace
    monkeypatch.setattr(dsa, "_arm", lambda s, d: oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        dsa.dsa_indexer_topk(q, k, w, TOPK)  # at a call
    assert not dsa._FAILED  # an out-of-memory error turns nothing off

    def broken(s, device):
        calls.append(s)
        raise OSError("no code object")

    monkeypatch.setattr(dsa, "_arm", broken)
    q, k, w = _inputs(2560, "cpu")
    with caplog.at_level("WARNING"):
        assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None and dsa.dsa_indexer_topk(q, k, w, TOPK) is None
    # each tried once; then the device stays on the naive path
    assert calls == [2304, 2304, 2560] and dsa._FAILED == {None}
    assert sum("not loaded" in r.getMessage() for r in caplog.records) == 1


def test_a_refused_call_does_not_disable_the_kernels(monkeypatch):
    monkeypatch.setattr(dsa, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    q, k, w = _inputs(2304, "cpu")

    def refuse(*a):
        raise ValueError("inputs")

    monkeypatch.setattr(dsa, "_arm", lambda s, d: refuse)
    assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None
    assert not dsa._FAILED
    monkeypatch.setattr(dsa, "_arm", lambda s, d: lambda *a: torch.zeros(1, 2304, TOPK, dtype=torch.int32))
    assert dsa.dsa_indexer_topk(q, k, w, TOPK).dtype == torch.int64  # the next call runs the kernels


@pytest.mark.parametrize(
    "error",
    [
        dsa._kernel.KernelError("dsa_indexer_kernel: hipModuleLaunchKernel returned 1 for the score kernel"),
        dsa._kernel.KernelError("dsa_indexer_kernel: no workspace of length 2304 on cuda:0"),
    ],
)
def test_a_launch_failure_turns_the_device_off_and_drops_its_workspace(monkeypatch, caplog, error):
    monkeypatch.setattr(dsa, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls, released = [], []

    def fail(*a):
        calls.append(a)
        raise error

    monkeypatch.setattr(dsa, "_arm", lambda s, d: fail)
    monkeypatch.setattr(dsa._kernel, "release", released.append)
    q, k, w = _inputs(2304, "cpu")
    with caplog.at_level("WARNING"):
        assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None  # the failing call falls back
        assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None  # and the device stays on the naive path
    assert len(calls) == 1 and dsa._FAILED == {None} and released == [None]
    assert sum("failed on" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("error", [RuntimeError("HIP error: an illegal memory access"), OSError("mapping")])
def test_an_error_that_is_not_the_kernels_propagates_and_leaves_them_on(monkeypatch, error):
    monkeypatch.setattr(dsa, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    released = []

    def fail(*a):
        raise error

    monkeypatch.setattr(dsa, "_arm", lambda s, d: fail)
    monkeypatch.setattr(dsa._kernel, "release", released.append)
    q, k, w = _inputs(2304, "cpu")
    with pytest.raises(type(error)):
        dsa.dsa_indexer_topk(q, k, w, TOPK)  # a fault from elsewhere is not hidden behind the naive path
    assert not dsa._FAILED and not released


def test_the_causal_mask_is_built_only_when_the_naive_path_runs(monkeypatch):
    built = []

    def causal():
        built.append(1)
        return torch.full((12, 12), float("-inf")).triu_(1)

    ix = _indexer(True)
    ix.use_rope = False
    x = torch.randn(12, 1, ix.config.hidden_size)
    pos = torch.arange(12)
    monkeypatch.setattr(
        attention, "dsa_indexer_topk", lambda *a: torch.zeros(1, 12, ix.topk, dtype=torch.long)
    )
    ix(x, pos, None, causal, causal_is_plain=True)
    assert built == []  # the kernels ran: no mask
    monkeypatch.setattr(attention, "dsa_indexer_topk", lambda *a: None)
    ix(x, pos, None, causal, causal_is_plain=True)
    assert built == [1]  # the naive path ran: the mask, once


@pytest.mark.parametrize(
    "error, caught",
    [
        (RuntimeError("HIP error at the workspace"), False),
        (dsa._kernel.KernelError("hipModuleLoadData returned 1"), True),
    ],
)
def test_only_the_loaders_own_failure_turns_the_kernels_off_while_building(monkeypatch, error, caught):
    monkeypatch.setattr(dsa, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def build(s, device):
        raise error

    monkeypatch.setattr(dsa, "_arm", build)
    q, k, w = _inputs(2304, "cpu")
    if caught:
        assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None and dsa._FAILED == {None}
    else:
        with pytest.raises(RuntimeError, match="workspace"):
            dsa.dsa_indexer_topk(q, k, w, TOPK)
        assert not dsa._FAILED


def test_a_refused_load_clears_the_runtimes_last_error():
    cleared = []

    def refuse(module, image):
        return 1  # hipErrorInvalidValue

    hip = types.SimpleNamespace(hipModuleLoadData=refuse, hipGetLastError=lambda: cleared.append(1) or 1)
    with pytest.raises(dsa._kernel.KernelError, match="hipModuleLoadData returned 1"):
        dsa._kernel._load(hip, dsa._kernel._SCORE_OBJECT, dsa._kernel._SCORE_KERNEL)
    assert cleared == [1]  # torch's next launch check does not see it


@pytest.mark.parametrize(
    "rc", [700, 702, 709, 710, 719, 214, 999]
)  # illegal address, launch timeout, context destroyed, assert, launch failure, ECC, unknown
def test_a_sticky_fault_surfacing_at_a_load_is_raised_and_not_cleared(rc):
    cleared = []
    hip = types.SimpleNamespace(
        hipModuleLoadData=lambda m, i: rc, hipGetLastError=lambda: cleared.append(1) or rc
    )
    with pytest.raises(RuntimeError, match="device fault") as err:
        dsa._kernel._load(hip, dsa._kernel._SCORE_OBJECT, dsa._kernel._SCORE_KERNEL)
    assert not isinstance(err.value, dsa._kernel.KernelError) and cleared == []


def test_out_of_memory_at_a_load_is_raised_and_cleared_not_a_fallback():
    """hipErrorOutOfMemory (2) is no refusal: the naive path needs more memory, so it is raised (cleared first)."""
    cleared = []
    hip = types.SimpleNamespace(
        hipModuleLoadData=lambda m, i: 2, hipGetLastError=lambda: cleared.append(1) or 2
    )
    with pytest.raises(torch.cuda.OutOfMemoryError, match="out of memory"):
        dsa._kernel._load(hip, dsa._kernel._SCORE_OBJECT, dsa._kernel._SCORE_KERNEL)
    assert cleared == [1]


def _two_devices(monkeypatch, archs, current=0):
    """Stand-ins for a process that sees GPUs of ``archs`` (by index), ``current`` the current device."""
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)

    def props(i):
        if archs[i] is None:
            raise RuntimeError("probe failed")
        return types.SimpleNamespace(gcnArchName=archs[i])

    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    dsa._arch.cache_clear()
    return lambda index: types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", index))


def test_the_arch_check_reads_the_tensors_own_device(monkeypatch):
    on = _two_devices(monkeypatch, ["gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-"], current=0)
    try:
        assert dsa.dsa_indexer_kernel_available(on(1))  # a gfx950 device while the current one is not
        assert not dsa.dsa_indexer_kernel_available(on(0))
        assert not dsa.dsa_indexer_kernel_available(
            types.SimpleNamespace(is_cuda=True, device=torch.device("cuda"))
        )  # no index: the current device
    finally:
        dsa._arch.cache_clear()


def test_a_failing_arch_probe_is_no_gfx950_and_does_not_raise(monkeypatch):
    on = _two_devices(monkeypatch, ["gfx950", None])
    try:
        assert dsa.dsa_indexer_kernel_available(on(0)) and not dsa.dsa_indexer_kernel_available(on(1))
    finally:
        dsa._arch.cache_clear()


def test_the_capture_check_asks_the_tensors_own_device(monkeypatch):
    import contextlib

    current = [0]

    @contextlib.contextmanager
    def device(d):
        before, current[0] = current[0], torch.device(d).index
        try:
            yield
        finally:
            current[0] = before

    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: current[0] == 1
    )  # device 1 captures
    on = lambda i: types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", i))  # noqa: E731
    assert dsa._capturing(on(1)) and not dsa._capturing(on(0)) and current == [0]


@pytest.mark.parametrize(
    "rc", [1, 98, 701, 704, 716, 720]
)  # invalid value, invalid function, out of resources, peer access, (no HIP code), cooperative launch too large
def test_a_refusal_code_at_a_load_is_the_kernels_own_failure_and_cleared(rc):
    """Codes that refuse this call (701 hipErrorLaunchOutOfResources: a launch the kernels' VGPR, LDS or
    block size does not fit) are KernelError, cleared, as any refusal: the device falls back."""
    cleared = []
    hip = types.SimpleNamespace(
        hipModuleLoadData=lambda m, i: rc, hipGetLastError=lambda: cleared.append(1) or rc
    )
    with pytest.raises(dsa._kernel.KernelError):
        dsa._kernel._load(hip, dsa._kernel._SCORE_OBJECT, dsa._kernel._SCORE_KERNEL)
    assert cleared == [1]


def test_no_unambiguous_runtime_is_the_kernels_own_failure(monkeypatch, caplog):
    """hip_runtime refuses (RuntimeChoiceError): the loader raises KernelError, and the device falls back once."""
    from primus.backends.megatron.core.transformer.mistral_large4 import hip_runtime

    def refuse(who):
        raise hip_runtime.RuntimeChoiceError("%s: 2 HIP runtime copies are mapped" % who)

    monkeypatch.setattr(dsa._kernel, "_HIP", [])
    monkeypatch.setattr(dsa._kernel, "torch_hip_runtime", refuse)
    with pytest.raises(dsa._kernel.KernelError, match="2 HIP runtime copies"):
        dsa._kernel._runtime_library()
    monkeypatch.setattr(dsa, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dsa, "_arm", lambda s, d: dsa._kernel._runtime_library())
    q, k, w = _inputs(2304, "cpu")
    with caplog.at_level("WARNING"):
        assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None and dsa.dsa_indexer_topk(q, k, w, TOPK) is None
    assert dsa._FAILED == {None} and sum("not loaded" in r.getMessage() for r in caplog.records) == 1


def test_the_attentions_indexer_path_runs_the_kernels_without_building_the_mask(monkeypatch):
    """MistralLarge4Attention._keep, the kernels' one call site: with the switch on the indexer reaches the kernels
    (causal_is_plain) and the additive mask is never built."""
    seen = []
    monkeypatch.setattr(
        attention,
        "dsa_indexer_topk",
        lambda q, k, w, topk: seen.append(tuple(q.shape))
        or torch.zeros(1, q.size(0), topk, dtype=torch.long),
    )
    ix = _indexer(True)
    ix.use_rope = False
    s = 12
    layer = attention.MistralLarge4Attention.__new__(attention.MistralLarge4Attention)
    torch.nn.Module.__init__(layer)
    layer.indexer, layer.has_indexer, layer.layer_idx, layer._indexer_checked = ix, True, 0, True
    layer.config = ix.config  # the switches _keep and _build_keep read
    layer._sp_gather = lambda h: h
    ctx = {"positions": torch.arange(s), "freqs": None, "topk": {}, "keep": {}}
    keep = layer._keep(torch.randn(s, 1, ix.config.hidden_size), ctx)
    assert seen == [(s, 1, ix.n_heads, ix.head_dim)]  # the kernels ran, once
    assert "causal_add" not in ctx and tuple(keep.shape) == (1, s, s)  # no additive mask was built


def test_a_misaligned_view_reaches_the_kernels_as_an_aligned_copy(monkeypatch):
    """The score kernel reads q, k and w with 16-byte loads: a contiguous view at an offset into a larger buffer
    (which ``.contiguous()`` returns as it is) is copied before the call."""
    monkeypatch.setattr(dsa, "in_regime", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    seen = []

    def f(q, k, w):
        seen.append([t.data_ptr() % dsa._kernel.ALIGN for t in (q, k, w)])
        return torch.zeros(1, q.size(0), TOPK, dtype=torch.int32)

    monkeypatch.setattr(dsa, "_arm", lambda s, d: f)
    q, k, w = _inputs(2304, "cpu")
    big = torch.empty(q.numel() + 1, dtype=q.dtype)
    view = big[1:].view(q.shape)  # one bf16 element in: contiguous, 2 bytes off
    view.copy_(q)
    assert view.is_contiguous() and view.data_ptr() % dsa._kernel.ALIGN
    assert dsa.dsa_indexer_topk(view, k, w, TOPK) is not None
    assert seen == [[0, 0, 0]]


def test_the_kernels_run_only_on_the_plain_causal_mask(monkeypatch):
    seen = []
    monkeypatch.setattr(attention, "dsa_indexer_topk", lambda *a: seen.append(1))
    ix = _indexer(True)
    ix.use_rope = False
    s = 12
    x = torch.randn(s, 1, ix.config.hidden_size)
    pos = torch.arange(s)
    plain = torch.full((s, s), float("-inf")).triu_(1)
    window = plain.clone()
    window[torch.ones(s, s, dtype=torch.bool).tril_(-4)] = float("-inf")  # a sliding window: another mask
    ix(x, pos, None)  # no mask given: the plain causal mask
    ix(x, pos, None, plain, causal_is_plain=True)
    assert len(seen) == 2
    ix(x, pos, None, plain)  # a mask not stated plain
    ix(x, pos, None, window)
    assert len(seen) == 2  # the naive path ran with the given mask


def _fake_batch1(calls):
    """A stand-in for the kernels' batch-1 wrapper: refuses (asserts) what the wrapper refuses, a non-contiguous
    input or a batch other than 1, and returns int32 ``[1, s, 2048]`` indices, a deterministic function of its
    inputs."""

    def f(q, k, w):
        s = q.size(0)
        assert q.is_contiguous() and k.is_contiguous() and w.is_contiguous()
        assert tuple(q.shape) == (s, 1, H, D) and tuple(k.shape) == (s, 1, D) and tuple(w.shape) == (s, 1, H)
        calls.append((q, k, w))
        row = q.float().sum((1, 2, 3)) * 3 + k.float().sum((1, 2)) * 5 + w.sum((1, 2)) * 7  # [s]
        seed = (row * 1000).round().long()[:, None]
        return ((seed + torch.arange(TOPK)) % s).to(torch.int32)[None]

    return f


def _on_the_kernels(monkeypatch, calls):
    """The real limits and dispatch, with the kernels' batch-1 wrapper replaced by ``_fake_batch1`` (no GPU)."""
    monkeypatch.setattr(dsa, "dsa_indexer_kernel_available", lambda x: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    built = []

    def arm(s, device):
        built.append(s)
        return _fake_batch1(calls)

    monkeypatch.setattr(dsa, "_arm", arm)
    return built


@pytest.mark.parametrize("b", [2, 4])
def test_micro_batch_2_and_4_run_one_batch_1_call_per_element(monkeypatch, b):
    calls = []
    built = _on_the_kernels(monkeypatch, calls)
    s = 2304
    q, k, w = _inputs(s, "cpu", seed=b, b=b)
    assert not q[:, :1].is_contiguous()  # the slice the wrapper gets must be made contiguous
    got = dsa.dsa_indexer_topk(q, k, w, TOPK)
    assert got is not None and got.dtype == torch.int64 and tuple(got.shape) == (b, s, TOPK)
    assert len(calls) == b and built == [s]  # one call per element, on one length's kernels
    for i, (cq, ck, cw) in enumerate(calls):  # in order, each the element's own slice
        assert (
            torch.equal(cq, q[:, i : i + 1])
            and torch.equal(ck, k[:, i : i + 1])
            and torch.equal(cw, w[:, i : i + 1])
        )
    # equal to separate batch-1 calls on each element
    want = torch.cat(
        [
            dsa.dsa_indexer_topk(
                q[:, i : i + 1].contiguous(), k[:, i : i + 1].contiguous(), w[:, i : i + 1].contiguous(), TOPK
            )
            for i in range(b)
        ]
    )
    assert torch.equal(got, want)
    assert not torch.equal(got[0], got[1])  # the elements differ: no element's result stands in for another's


def test_batch_1_is_one_call_on_the_inputs_as_given(monkeypatch):
    calls = []
    _on_the_kernels(monkeypatch, calls)
    q, k, w = _inputs(2304, "cpu", seed=11)
    got = dsa.dsa_indexer_topk(q, k, w, TOPK)
    assert len(calls) == 1 and calls[0][0] is q and calls[0][1] is k and calls[0][2] is w  # no slice, no copy
    assert torch.equal(got, _fake_batch1([])(q, k, w).long()) and tuple(got.shape) == (
        1,
        2304,
        TOPK,
    )


@pytest.mark.parametrize("b", [3, 8])
def test_other_micro_batch_sizes_fall_back_and_name_the_batch_once(monkeypatch, caplog, b):
    calls = []
    built = _on_the_kernels(monkeypatch, calls)
    monkeypatch.setattr(dsa, "_NOTED", set())
    q, k, w = _inputs(2304, "cpu", b=b)
    with caplog.at_level("INFO", logger=dsa.log.name):
        assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None and dsa.dsa_indexer_topk(q, k, w, TOPK) is None
    assert not calls and not built  # the kernels never built nor ran
    msgs = [r.getMessage() for r in caplog.records if r.name == dsa.log.name]
    assert len(msgs) == 1, msgs  # noted once
    assert f"micro-batch {b}" in msgs[0] and "micro-batch 1, 2, 4" in msgs[0], msgs[0]  # the reason, named
    assert "fused_qk_topk_naive runs" in msgs[0]
    assert "torch.bfloat16" in msgs[0] and "torch.float32" in msgs[0] and f"top-k {TOPK}" in msgs[0]


def _fails_at(calls, at, err):
    """The stand-in batch-1 wrapper, raising ``err`` at its call number ``at`` (0-based) and running otherwise."""
    real = _fake_batch1(calls)

    def f(q, k, w):
        if len(calls) == at:
            calls.append(None)  # the failed call, counted
            raise err
        return real(q, k, w)

    return f


@pytest.mark.parametrize(
    "b, at", [(2, 1), (4, 3)]
)  # the wrapper refuses a later element: the second, the last
def test_a_refused_element_falls_back_for_that_call_only(monkeypatch, b, at):
    calls = []
    _on_the_kernels(monkeypatch, calls)
    monkeypatch.setattr(dsa, "_arm", lambda s, d: _fails_at(calls, at, ValueError("inputs")))
    q, k, w = _inputs(2304, "cpu", b=b)
    assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None
    assert len(calls) == at + 1  # the elements before ran; their results are dropped with the call
    assert not dsa._FAILED  # the device is not marked
    calls.clear()
    monkeypatch.setattr(dsa, "_arm", lambda s, d: _fake_batch1(calls))
    got = dsa.dsa_indexer_topk(q, k, w, TOPK)  # the next call runs the kernels again
    assert got is not None and tuple(got.shape) == (b, 2304, TOPK) and len(calls) == b


@pytest.mark.parametrize("b, at", [(2, 1), (4, 3)])
def test_an_out_of_memory_error_on_a_later_element_is_raised(monkeypatch, b, at):
    calls = []
    _on_the_kernels(monkeypatch, calls)
    monkeypatch.setattr(dsa, "_arm", lambda s, d: _fails_at(calls, at, torch.cuda.OutOfMemoryError("a copy")))
    q, k, w = _inputs(2304, "cpu", b=b)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        dsa.dsa_indexer_topk(q, k, w, TOPK)
    assert not dsa._FAILED


@pytest.mark.parametrize("b, at", [(2, 1), (4, 3)])
def test_a_launch_failure_on_a_later_element_turns_the_device_off_as_at_batch_1(monkeypatch, b, at):
    calls = []
    _on_the_kernels(monkeypatch, calls)
    released = []
    monkeypatch.setattr(dsa._kernel, "release", released.append)
    monkeypatch.setattr(dsa, "_arm", lambda s, d: _fails_at(calls, at, dsa._kernel.KernelError("launch")))
    q, k, w = _inputs(2304, "cpu", b=b)
    assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None
    assert (
        len(calls) == at + 1 and dsa._FAILED == {None} and released == [None]
    )  # the device (CPU: index None)
    calls.clear()
    assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None and not calls  # the naive path from then on


def test_the_shipped_files_match_their_checksums():
    for line in (KDIR / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((KDIR / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("stem", ["k1v0", "k1c2_select"])
def test_the_generators_emit_the_committed_text(stem):
    out = subprocess.run(
        [sys.executable, str(KDIR / f"gen_{stem}.py")], capture_output=True, text=True, check=True
    )
    assert out.stdout == (KDIR / f"{stem}.s").read_text()


# ---- MI355X -------------------------------------------------------------------------------------------------------

LLVM = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm" / "bin"


@pytest.mark.skipif(not (LLVM / "clang").exists(), reason="no ROCm LLVM to assemble with")
@pytest.mark.parametrize("stem", ["k1v0", "k1c2_select"])
def test_the_code_objects_rebuild_from_the_committed_text(tmp_path, stem):
    """Assembling needs only ROCm LLVM, no GPU."""
    o, co = tmp_path / f"{stem}.o", tmp_path / f"{stem}.co"
    subprocess.run(
        [
            str(LLVM / "clang"),
            "-x",
            "assembler",
            "-target",
            "amdgcn-amd-amdhsa",
            "-mcpu=gfx950",
            "-c",
            str(KDIR / f"{stem}.s"),
            "-o",
            str(o),
        ],
        check=True,
    )
    subprocess.run([str(LLVM / "ld.lld"), "-shared", str(o), "-o", str(co)], check=True)
    built, shipped = _sections(co.read_bytes()), _sections((KDIR / f"{stem}.co").read_bytes())
    # the ELF header's flags (the target ID: gfx950, xnack, sramecc) equal
    assert struct.unpack_from("<I", co.read_bytes(), 0x30) == struct.unpack_from(
        "<I", (KDIR / f"{stem}.co").read_bytes(), 0x30
    )
    # every section equal but the toolchain's own identification (.comment: the LLVM version string)
    assert set(built) == set(shipped)
    assert [n for n in built if n != ".comment" and built[n] != shipped[n]] == []


def _sections(elf):
    """{name: bytes} of an ELF64 little-endian object's sections (SHT_NOBITS ones empty)."""
    (shoff,) = struct.unpack_from("<Q", elf, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
    heads = [struct.unpack_from("<IIQQQQ", elf, shoff + i * shentsize) for i in range(shnum)]
    names_off = heads[shstrndx][4]
    out = {}
    for name, kind, _flags, _addr, off, size in heads:
        end = elf.index(b"\0", names_off + name)
        out[elf[names_off + name : end].decode()] = b"" if kind == 8 else elf[off : off + size]
    return out


def _outside_the_tie_rule(q, k, w, base, cand):
    """Rows whose selections differ by a key that does not score within 1e-3 x the row's scale of its 2048th score."""
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        _compute_index_scores,
    )

    s = q.size(0)
    scores = _compute_index_scores(q.float(), w, k.float()) + torch.full(
        (s, s), float("-inf"), device=q.device
    ).triu_(1)
    norm = lambda t: t.long().clamp(min=-1).sort(-1).values  # noqa: E731
    differ = (norm(base) != norm(cand)).any(-1)[0].nonzero().flatten().tolist()
    outside = []
    for i in differ:
        if i + 1 <= TOPK:
            outside.append(i)
            continue
        row = scores[0, i, : i + 1]
        kth = torch.topk(row, TOPK).values[-1].item()
        scale = max(abs(kth), row.abs().median().item())
        swapped = set(base[0, i].tolist()) ^ set(cand[0, i].tolist())
        if any(abs(row[j].item() - kth) > 1e-3 * scale for j in swapped):
            outside.append(i)
    return differ, outside


@requires_gfx950
@pytest.mark.parametrize("s", [2304, 4096])
def test_the_selection_is_the_naive_paths_up_to_ties(s):
    q, k, w = _inputs(s, "cuda", seed=s)
    got = dsa.dsa_indexer_topk(q, k, w, TOPK)
    assert got is not None and got.dtype == torch.int64 and tuple(got.shape) == (1, s, TOPK)
    with torch.no_grad():
        _, want = fused_qk_topk_naive(
            q.float(), k.float(), w, TOPK, mask=torch.full((s, s), float("-inf"), device="cuda").triu_(1)
        )
    differ, outside = _outside_the_tie_rule(q, k, w, want, got)
    assert not outside, f"{len(outside)} rows outside the tie rule (of {len(differ)} that differ)"
    _rows_are_selections(got, s)


def _rows_are_selections(got, s):
    """Every row with at least 2048 causal keys holds 2048 distinct keys from its causal past."""
    full = got[0, TOPK - 1 :]
    rows = torch.arange(TOPK - 1, s, device=got.device)[:, None]
    srt = full.sort(-1).values
    assert bool(((full >= 0) & (full <= rows)).all())
    assert not bool((srt[:, 1:] == srt[:, :-1]).any())


@requires_gfx950
@pytest.mark.parametrize("b", [2, 4])
def test_a_micro_batch_is_bitwise_its_elements_batch_1_calls(monkeypatch, b):
    kernel = dsa._kernel
    # a process with no workspace and no built length, whatever the tests before left
    monkeypatch.setattr(dsa, "_ARMS", {})
    monkeypatch.setattr(kernel, "_HELD", {})
    monkeypatch.setattr(kernel, "_LAST_STREAM", {})
    s = 4096
    q, k, w = _inputs(s, "cuda", seed=100 + b, b=b)
    dev = torch.cuda.current_device()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()  # the inputs, and whatever else the process holds
    got = dsa.dsa_indexer_topk(q, k, w, TOPK)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert got is not None and got.dtype == torch.int64 and tuple(got.shape) == (b, s, TOPK)
    held = kernel._HELD[dev].numel()
    assert held == s * s  # the batch-1 workspace for this length: it does not grow with the batch
    # The call's peak over the inputs: the workspace (fp32 [1, s, s]) and the int64 output [b, s, 2048], plus ONE
    # element's contiguous copies (q bf16 [s, 1, 32, 128], k bf16 [s, 1, 128], weights fp32 [s, 1, 32]) and its int32
    # result [1, s, 2048], as each element's are freed before the next call; 8 MiB for the allocator's rounding.
    # Holding a second element's result (32 MiB at s=4096, past the 8 MiB slack), or a concatenated copy, exceeds it.
    one_element = s * H * D * 2 + s * D * 2 + s * H * 4 + s * TOPK * 4
    bound = 4 * s * s + 8 * b * s * TOPK + one_element + (8 << 20)
    assert peak <= bound, (peak, bound)
    for i in range(b):
        one = dsa.dsa_indexer_topk(
            q[:, i : i + 1].contiguous(), k[:, i : i + 1].contiguous(), w[:, i : i + 1].contiguous(), TOPK
        )
        assert one is not None and torch.equal(got[i : i + 1], one), i  # bitwise, not up to ties
        _rows_are_selections(got[i : i + 1], s)
    assert dsa._kernel._HELD[dev].numel() == held  # one [1, S, S] workspace, whatever the batch


@requires_gfx950
def test_a_shorter_length_runs_correctly_on_the_longer_workspace():
    kernel = dsa._kernel
    q, k, w = _inputs(4096, "cuda", seed=1)
    assert dsa.dsa_indexer_topk(q, k, w, TOPK) is not None
    q, k, w = _inputs(2304, "cuda", seed=2)  # now on the 4096 buffer, at pitch 2304
    got = dsa.dsa_indexer_topk(q, k, w, TOPK)
    assert len(kernel._HELD) == 1 and kernel._HELD[torch.cuda.current_device()].numel() >= 4096 * 4096
    with torch.no_grad():
        _, want = fused_qk_topk_naive(
            q.float(),
            k.float(),
            w,
            TOPK,
            mask=torch.full((2304, 2304), float("-inf"), device="cuda").triu_(1),
        )
    differ, outside = _outside_the_tie_rule(q, k, w, want, got)
    assert not outside, f"{len(outside)} rows outside the tie rule (of {len(differ)} that differ)"
    _rows_are_selections(got, 2304)


@requires_gfx950
def test_under_graph_capture_the_naive_path_runs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(dsa, "_arm", lambda *a: pytest.fail("built under capture"))
    q, k, w = _inputs(2304, "cuda", seed=3)
    assert dsa.dsa_indexer_topk(q, k, w, TOPK) is None


@requires_gfx950
def test_a_longer_length_that_does_not_fit_raises_out_of_memory(monkeypatch):
    kernel = dsa._kernel
    q, k, w = _inputs(2304, "cuda", seed=4)
    assert dsa.dsa_indexer_topk(q, k, w, TOPK) is not None
    dev = torch.cuda.current_device()
    held = tuple(kernel._HELD[dev].shape)
    real = kernel._empty

    def no_room_past(shape, d):
        if shape[1] > held[1]:
            raise torch.cuda.OutOfMemoryError("no room")
        return real(shape, d)

    monkeypatch.setattr(kernel, "_empty", no_room_past)
    q8, k8, w8 = _inputs(8192, "cuda", seed=5)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        dsa.dsa_indexer_topk(q8, k8, w8, TOPK)
    assert not dsa._FAILED
    assert (
        dsa.dsa_indexer_topk(q, k, w, TOPK) is not None
    )  # the shorter length grows its workspace again and runs
    assert not dsa._FAILED and tuple(kernel._HELD[dev].shape) == held


@requires_gfx950
def test_a_new_workspace_starts_on_its_allocation_stream(monkeypatch):
    """The first call after a build, or after a longer build replaces the buffer, on another stream than the one the
    buffer was allocated on, waits for that stream and records itself on the buffer."""
    kernel = dsa._kernel
    dev = torch.cuda.current_device()
    side = torch.cuda.Stream()
    recorded = []
    real = torch.Tensor.record_stream
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, st: (recorded.append(st), real(t, st))[1])
    for s in (2304, 4096):  # the first build, then a longer one that replaces the buffer
        q, k, w = _inputs(s, "cuda", seed=s)
        kernel.build(s, 1, torch.device("cuda", dev))
        assert kernel._LAST_STREAM[dev] == torch.cuda.current_stream()
        with torch.cuda.stream(side):
            got = dsa.dsa_indexer_topk(q, k, w, TOPK)
        torch.cuda.current_stream().wait_stream(side)
        assert got is not None and recorded[-1] == side and kernel._LAST_STREAM[dev] == side
    assert len(recorded) == 2


@requires_gfx950
def test_a_call_on_another_stream_is_ordered_after_the_last_use():
    q, k, w = _inputs(4096, "cuda", seed=8)
    first = dsa.dsa_indexer_topk(q, k, w, TOPK)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        again = dsa.dsa_indexer_topk(q, k, w, TOPK)
    torch.cuda.current_stream().wait_stream(side)
    assert again is not None and torch.equal(again, first)  # the kernels against themselves: bitwise
    assert dsa._kernel._LAST_STREAM[torch.cuda.current_device()] == side


@requires_gfx950
def test_the_indexer_runs_the_kernels_end_to_end(monkeypatch):
    """The model's indexer at the release's indexer shape (32 heads of 128, top-k 2048), bf16 on MI355X: with the
    switch on its top-k comes from the kernels, and every row that differs from the switch-off top-k differs only at
    ties (the tie rule, at the kernels' own inputs)."""
    cfg = dataclasses.replace(
        build_config(), index_n_heads=H, index_head_dim=D, index_topk=TOPK, params_dtype=torch.bfloat16
    )
    ix = attention.MistralLarge4Indexer(cfg).cuda().to(torch.bfloat16)
    ix.use_rope = False
    calls = []
    real = attention.dsa_indexer_topk

    seen = []

    def spy(*a):
        out = real(*a)
        calls.append(out is not None)
        seen.append(a[:3])  # q, k, w as the kernels got them (the naive path computes from the same)
        return out

    monkeypatch.setattr(attention, "dsa_indexer_topk", spy)
    s = 2304
    x = torch.randn(s, 1, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(s, device="cuda")
    ix.config.dsa_indexer_kernel = True
    got = ix(x, pos, None)
    ix.config.dsa_indexer_kernel = False
    want = ix(x, pos, None)
    assert calls == [True]  # the kernels ran, once
    causal = lambda t, i: {j for j in t[0, i].tolist() if 0 <= j <= i}  # noqa: E731
    assert all(
        causal(got, i) == set(range(i + 1)) for i in range(0, TOPK - 1, 97)
    )  # short rows: every causal key
    assert all(
        bool((got[0, i, i + 1 :] == -1).all()) for i in range(0, TOPK - 1, 97)
    )  # and -1 in their other slots, as the naive path (the kernels write it)
    _rows_are_selections(got, s)
    q, k, w = seen[0]
    differ, outside = _outside_the_tie_rule(q, k, w, want, got)
    assert not outside, f"{len(outside)} rows outside the tie rule (of {len(differ)} that differ)"


@requires_gfx950
def test_a_built_length_grows_a_missing_or_shorter_workspace_again(monkeypatch):
    """A workspace released, or left shorter, is grown again at the call: never a launch past the buffer."""
    kernel = dsa._kernel
    dev = torch.cuda.current_device()
    f = kernel.build(4096, 1, torch.device("cuda", dev))
    q, k, w = _inputs(4096, "cuda", seed=9)
    first = f(q, k, w)
    for held in ({}, {dev: kernel._empty((1, 2304, 2304), torch.device("cuda", dev))}):
        monkeypatch.setattr(kernel, "_HELD", held)
        assert torch.equal(f(q, k, w), first) and kernel._HELD[dev].numel() >= 4096 * 4096
