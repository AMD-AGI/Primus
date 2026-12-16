###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Context-parallel attention with keys of another length than the queries (Nucleus-Image), CPU, stand-in Primus-Turbo.

A stand-in Primus-Turbo (``fixtures/turbo_stand_in.py``; the real one cannot import here) takes the place of the kernel:

* the capability check ``usp_accepts_kv_length`` reads the signature of Turbo's usp helper: present, absent, half-present,
  missing module, import failure;
* ``cp_unsupported_reason`` keeps the exact decisions of the version before the capability check when the capability is absent (a
  frozen copy of that version is the reference), and with it serves q != kv under Ulysses only, FP8 only when the
  global lengths divide by the block size;
* an installed override routes a Nucleus-shaped call to the stand-in USP kernel when the stand-in helper has ``s_kv``
  and keeps today's fallback (torch SDPA, diffusers' native backend), with today's warning, when it has not.
"""

import logging
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.turbo_stand_in import (  # noqa: E402
    bf16,
    install_stand_in,
    parallel_config,
)

REASON_4159_4095 = "keys of length 4159 meet queries of length 4095 under context parallelism"

_installed = (
    []
)  # set by _install: the registry is rebound and must be unwound (before monkeypatch restores the fake original)


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setattr(db, "_warned", set())
    monkeypatch.setattr(db, "_announced", set())
    yield
    if _installed:
        _installed.clear()
        db.uninstall_turbo_attention()


# ------------------------------------------------------------------------------------------ the capability check
@pytest.mark.parametrize(
    "helper,expected",
    [("new", True), ("old", False), ("class_only", False), ("none", False)],
)
def test_probe_reads_the_helper_signature(monkeypatch, helper, expected):
    install_stand_in(monkeypatch, helper=helper)
    assert db.usp_accepts_kv_length() is expected


def test_probe_reads_no_without_primus_turbo(monkeypatch):
    for name in [n for n in sys.modules if n.startswith("primus_turbo")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "primus_turbo", None)  # an import of it raises ImportError
    assert db.usp_accepts_kv_length() is False


def test_probe_reads_no_when_the_helper_import_fails(monkeypatch):
    class Boom(types.ModuleType):
        def __getattr__(self, name):
            raise RuntimeError("CUDA init failed")  # a CUDA-less import of the real package does this

    install_stand_in(monkeypatch, helper="none")
    monkeypatch.setitem(
        sys.modules, "primus_turbo.pytorch.ops.attention", Boom("primus_turbo.pytorch.ops.attention")
    )
    monkeypatch.delitem(sys.modules, "primus_turbo.pytorch.ops.attention.usp", raising=False)
    assert db.usp_accepts_kv_length() is False


def test_probe_follows_the_lru_cache_of_the_real_factory(monkeypatch):
    install_stand_in(monkeypatch, helper="new")
    helper = sys.modules["primus_turbo.pytorch.ops.attention.usp.attention_a2a_helper"]
    assert hasattr(
        helper.get_attention_cp_a2a_helper, "__wrapped__"
    )  # the real factory is wrapped the same way
    assert db.usp_accepts_kv_length() is True


# ------------------------------------------------------------------------------------------ the decision
def _legacy_cp_unsupported_reason(query, is_causal: bool, parallel_config, key=None):
    """The function as it was before the capability check (verbatim), the reference for "nothing changes when absent"."""
    cp = getattr(parallel_config, "context_parallel_config", None)
    if cp is None or getattr(cp, "_ulysses_mesh", None) is None or getattr(cp, "_ring_mesh", None) is None:
        return "the context-parallel config has no ulysses/ring meshes set up"
    if getattr(cp, "ulysses_anything", False) or getattr(cp, "ring_anything", False):
        return "ulysses_anything/ring_anything context parallelism is active"
    if is_causal:
        return "causal attention under context parallelism"
    shape = getattr(query, "shape", None)
    key_shape = getattr(key, "shape", None)
    degree = getattr(cp, "ulysses_degree", 1) or 1
    if shape is not None and len(shape) == 4 and shape[2] % degree:
        return f"{shape[2]} heads do not divide by the ulysses degree {degree}"
    if key_shape is not None and len(key_shape) == 4:
        if shape is not None and len(shape) == 4 and key_shape[1] != shape[1]:
            return (
                f"keys of length {key_shape[1]} meet queries of length {shape[1]} under context parallelism"
            )
        if key_shape[2] % degree:
            return f"{key_shape[2]} key heads do not divide by the ulysses degree {degree}"
    return None


def _grid():
    for degree in (1, 2, 4):
        for ring in (1, 2):
            for causal in (False, True):
                for q_len, k_len in ((40, 40), (40, 72), (4095, 4159)):
                    for heads, k_heads in ((2, 2), (3, 3), (4, 2), (2, 3)):
                        for flags in ({}, {"ulysses_anything": True}, {"ring_anything": True}):
                            yield degree, ring, causal, q_len, k_len, heads, k_heads, flags


def test_nothing_changes_without_the_capability():
    n = 0
    for degree, ring, causal, q_len, k_len, heads, k_heads, flags in _grid():
        pc = parallel_config(degree, ring, **flags)
        q, k = torch.empty(1, q_len, heads, 1, device="meta"), torch.empty(
            1, k_len, k_heads, 1, device="meta"
        )
        want = _legacy_cp_unsupported_reason(q, causal, pc, key=k)
        assert db.cp_unsupported_reason(q, causal, pc, key=k) == want
        assert db.cp_unsupported_reason(q, causal, pc, k) == want
        assert db.cp_unsupported_reason(q, causal, pc, key=k, unequal_kv=False, length_multiple=64) == want
        n += 1
    assert n > 400


def test_no_key_and_no_meshes_are_decided_as_before():
    q = torch.empty(1, 8, 2, 1, device="meta")
    assert (
        db.cp_unsupported_reason(q, False, parallel_config(2), unequal_kv=True) is None
    )  # no key to compare
    assert "no ulysses/ring meshes" in db.cp_unsupported_reason(q, False, SimpleNamespace(), unequal_kv=True)


def test_nucleus_lengths_are_served_with_the_capability_and_refused_without():
    q, k = torch.empty(1, 4095, 16, 1, device="meta"), torch.empty(1, 4159, 16, 1, device="meta")
    pc = parallel_config(8)
    assert db.cp_unsupported_reason(q, False, pc, key=k) == REASON_4159_4095
    assert db.cp_unsupported_reason(q, False, pc, key=k, unequal_kv=True) is None


def test_unequal_lengths_with_the_capability_keep_every_other_refusal():
    q, k = torch.empty(1, 40, 2, 1, device="meta"), torch.empty(1, 72, 2, 1, device="meta")
    pc = parallel_config(2)
    assert (
        db.cp_unsupported_reason(q, True, pc, key=k, unequal_kv=True)
        == "causal attention under context parallelism"
    )
    assert "ulysses_anything" in db.cp_unsupported_reason(
        q, False, parallel_config(2, ulysses_anything=True), key=k, unequal_kv=True
    )
    odd_q = torch.empty(1, 40, 3, 1, device="meta")
    assert "3 heads do not divide" in db.cp_unsupported_reason(odd_q, False, pc, key=k, unequal_kv=True)
    odd_k = torch.empty(1, 72, 3, 1, device="meta")
    assert "3 key heads do not divide" in db.cp_unsupported_reason(
        torch.empty(1, 40, 4, 1, device="meta"), False, parallel_config(2), key=odd_k, unequal_kv=True
    )


def test_unequal_lengths_with_a_ring_stay_on_the_original_kernel_with_the_old_text_first():
    q, k = torch.empty(1, 4095, 16, 1, device="meta"), torch.empty(1, 4159, 16, 1, device="meta")
    reason = db.cp_unsupported_reason(q, False, parallel_config(4, ring=2), key=k, unequal_kv=True)
    assert reason.startswith(REASON_4159_4095) and "ring degree above 1" in reason


def test_equal_lengths_with_a_ring_are_unchanged_by_the_capability():
    q = torch.empty(1, 40, 16, 1, device="meta")
    assert db.cp_unsupported_reason(q, False, parallel_config(4, ring=2), key=q, unequal_kv=True) is None


@pytest.mark.parametrize(
    "q_len,k_len,degree,served",
    [
        (128, 192, 2, True),  # global 256 / 384: multiples of 64
        (40, 72, 8, True),  # global 320 / 576
        (4095, 4159, 8, False),  # Nucleus: 32760 / 33272 are not
        (41, 72, 8, False),  # global q 328
        (40, 73, 8, False),  # global kv 584
    ],
)
def test_fp8_serves_unequal_lengths_only_when_the_global_lengths_divide_by_the_block(
    q_len, k_len, degree, served
):
    q, k = torch.empty(1, q_len, 16, 1, device="meta"), torch.empty(1, k_len, 16, 1, device="meta")
    reason = db.cp_unsupported_reason(
        q, False, parallel_config(degree), key=k, unequal_kv=True, length_multiple=db.ATTN_BLOCK
    )
    assert (reason is None) is served
    if not served:
        assert "is not a multiple of 64" in reason and "global" in reason


def test_fp8_block_does_not_touch_equal_lengths():
    q = torch.empty(
        1, 41, 16, 1, device="meta"
    )  # unaligned, equal: decided as before (the kernel's own checks apply)
    assert (
        db.cp_unsupported_reason(q, False, parallel_config(2), key=q, unequal_kv=True, length_multiple=64)
        is None
    )


# ------------------------------------------------------------------------------------------ an installed override
def _install(monkeypatch, mode="flash"):
    """Rebind diffusers' FLASH backend (a recording fake stands in for the original) to the stand-in Turbo. Returns the
    override and the calls that reached the original function and the torch SDPA fallback (also a recording fake: the real
    one needs a live Ulysses group)."""
    pytest.importorskip("diffusers")
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    originals, sdpa = [], []

    def orig(**kwargs):
        originals.append(kwargs)
        return kwargs["query"] * 0 + 1

    def native_sdpa(query, key, value, **kwargs):
        sdpa.append(kwargs)
        return query * 0 + 1

    monkeypatch.setitem(_AttentionBackendRegistry._backends, AttentionBackendName.FLASH, orig)
    monkeypatch.setattr(db, "_native_sdpa", native_sdpa)
    _installed.append(mode)
    assert db.install_turbo_attention(mode, configured_backend="flash")
    return _AttentionBackendRegistry._backends[AttentionBackendName.FLASH], originals, sdpa


def test_a_stand_in_turbo_with_the_new_signature_serves_nucleus_lengths_with_usp(monkeypatch, caplog):
    truth = install_stand_in(monkeypatch, helper="new")
    with caplog.at_level(logging.INFO, logger=db.logger.name):
        fn, originals, sdpa = _install(monkeypatch)
        out = fn(bf16(4095, h=8), bf16(4159, h=8), bf16(4159, h=8), _parallel_config=parallel_config(8))
    assert out.shape == (1, 4095, 8, 8) and not originals and not sdpa
    assert [(c[0], tuple(c[1]), tuple(c[2]), c[3], c[4]) for c in truth.calls] == [
        (
            "usp",
            (1, 4095, 8, 8),
            (1, 4159, 8, 8),
            "group-ulysses",
            "group-ring",
        )  # both groups, ring of size 1 included
    ]
    msgs = [r.getMessage() for r in caplog.records]
    assert any("keys of another length than the queries included" in m for m in msgs)
    assert any("first context-parallel call served" in m for m in msgs)
    assert not any("falling back" in m for m in msgs)


def test_a_stand_in_turbo_with_the_old_signature_keeps_the_fallback_and_its_warning(monkeypatch, caplog):
    truth = install_stand_in(monkeypatch, helper="old")
    with caplog.at_level(logging.INFO, logger=db.logger.name):
        fn, originals, sdpa = _install(monkeypatch)
        out = fn(bf16(4095, h=8), bf16(4159, h=8), bf16(4159, h=8), _parallel_config=parallel_config(8))
        fn(bf16(4095, h=8), bf16(4159, h=8), bf16(4159, h=8), _parallel_config=parallel_config(8))
    assert len(sdpa) == 2 and not originals and float(out.flatten()[0]) == 1.0 and not truth.calls
    msgs = [r.getMessage() for r in caplog.records]
    warned = [m for m in msgs if "falling back to torch SDPA" in m]
    assert len(warned) == 1 and REASON_4159_4095 in warned[0] and "backend 'flash'" in warned[0]
    assert not any("keys of another length" in m or "first context-parallel call served" in m for m in msgs)


def test_equal_lengths_are_served_by_usp_with_either_signature(monkeypatch):
    for helper in ("new", "old"):
        truth = install_stand_in(monkeypatch, helper=helper)
        fn, originals, sdpa = _install(monkeypatch)
        fn(bf16(64), bf16(64), bf16(64), _parallel_config=parallel_config(2))
        assert [c[0] for c in truth.calls] == ["usp"] and not originals and not sdpa
        db.uninstall_turbo_attention()


def test_a_ring_with_unequal_lengths_falls_back_even_with_the_capability(monkeypatch):
    truth = install_stand_in(monkeypatch, helper="new")
    fn, originals, sdpa = _install(monkeypatch)
    fn(bf16(40), bf16(72), bf16(72), _parallel_config=parallel_config(2, ring=2))
    assert (
        len(originals) == 1 and not sdpa and not truth.calls
    )  # torch SDPA cannot run a ring call: the original kernel


def test_fp8_override_serves_aligned_unequal_lengths_and_falls_back_on_nucleus_lengths(monkeypatch, caplog):
    truth = install_stand_in(monkeypatch, helper="new")
    fn, originals, sdpa = _install(monkeypatch, mode="fp8")
    fn(bf16(128), bf16(192), bf16(192), _parallel_config=parallel_config(2))
    assert [c[0] for c in truth.calls] == ["usp_fp8"] and not originals and not sdpa
    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        fn(bf16(4095, h=8), bf16(4159, h=8), bf16(4159, h=8), _parallel_config=parallel_config(8))
    assert len(sdpa) == 1 and not originals and [c[0] for c in truth.calls] == ["usp_fp8"]
    assert any("is not a multiple of 64" in r.getMessage() for r in caplog.records)


def test_a_turbo_without_usp_still_falls_back_and_says_so(monkeypatch, caplog):
    install_stand_in(monkeypatch, helper="new", usp=False)
    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        fn, originals, sdpa = _install(monkeypatch)
        fn(bf16(40), bf16(40), bf16(40), _parallel_config=parallel_config(2))
    assert len(sdpa) == 1 and not originals
    assert any("has no usp attention" in r.getMessage() for r in caplog.records)
