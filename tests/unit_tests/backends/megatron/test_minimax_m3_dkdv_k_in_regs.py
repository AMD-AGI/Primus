###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``msa_dkdv_k_in_regs``: the gfx1250 two-token dK/dV kernel (``msa_dkdv_direct_lse``) keeps two of
each wave's K fragments in registers instead of re-reading them from its LDS tile every step. A
kernel option that keeps every bit: tested bit for bit against the kernel without it
(``require_bitwise``), on the recomputing dQ path and on the ``msa_dq_from_ds`` path (whose dS
records the kernel also writes), for repeated-run identity, against the FP32 reference with
explicit tolerances, on the shapes that break kernels (ragged S, ``-1`` padded tables, early
queries, hot blocks, B > 1) and on a long sequence."""

import importlib.util
import os

import pytest
import torch

pytest.importorskip("megatron")
pytest.importorskip("flydsl")
pytest.importorskip("triton")

_here = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location(
    "_dq_from_ds_helpers", os.path.join(_here, "test_minimax_m3_dq_from_ds.py")
)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
_spec = importlib.util.spec_from_file_location(
    "_dq_early_issue_helpers", os.path.join(_here, "test_minimax_m3_dq_early_issue.py")
)
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

pytestmark = pytest.mark.skipif(
    "gfx1250" not in H._gcn_arch(), reason="options of the gfx1250 wave32 MSA kernels"
)

BLOCK = H.BLOCK
DS = dict(dq_from_ds="force", ds_chunk_store=True, dq_early_issue=True)
# the kernel the option stands in for: two tokens per step, lean masks, direct LSE
KV = dict(dkdv_two_token_steps=True, step_mask_skip=True, dkdv_direct_lse=True)
CHECK = "msa_dkdv_k_in_regs dK/dV"

CASES = [
    # S, B, Hkv, topk, kind, aligned walk, keyword arguments of the path under the option
    (4096, 2, 4, 16, "local", True, DS),  # a training shape and path, B > 1
    (4096, 1, 4, 16, "random", False, {}),  # the reference dQ path (no dS stores)
    (1024, 2, 1, 8, "hot", False, DS),  # B > 1, hot blocks that many queries select
    (1152, 3, 2, 16, "hot", True, {}),  # B > 1 and several KV heads
    (768, 1, 2, 16, "local", False, DS),  # early queries only: fewer blocks than topk, -1 padded rows
    (900, 1, 2, 4, "random", False, DS),  # S not a multiple of the block
    (641, 1, 1, 4, "random", False, {}),  # odd S: not a multiple of the tile either
    (1280, 1, 1, 4, "hostile", False, DS),  # -1 holes, rolled rows
    (4100, 1, 2, 16, "random", True, DS),  # partial last block
    (4096, 1, 1, 16, "zipf", True, DS),  # a text-like selection: few hot blocks, a long tail
    (130, 3, 1, 4, "local", False, {}),  # chunks of one, two and three entries (odd step tails)
]


@pytest.fixture
def force_checks(monkeypatch):
    """Run the kernel under test whatever the self-check says (after a failed check the
    dispatcher runs the kernel without the option, and the test would compare it with itself)."""
    from primus.backends.megatron.core.fusions import bitwise_check

    monkeypatch.setattr(bitwise_check, "passed", lambda *args, **kwargs: True)


def _built():
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl import (
        msa_token_bwd,
    )

    return any("k_in_regs" in key for key in msa_token_bwd._DKDV_CACHE)


@pytest.mark.parametrize("S, B, Hkv, topk, kind, aligned, path", CASES)
def test_backward_k_in_regs(force_checks, require_bitwise, S, B, Hkv, topk, kind, aligned, path):
    """dq / dk / dv with the option: bit-identical to the kernel without it on the same path
    (three runs: the result does not depend on scheduling), and within that path's tolerances
    against the FP32 reference."""
    q, k, v, dout, table = E._inputs(S, B, Hkv, topk, kind)
    walk = E._walk(table, aligned)
    ref = H._fp32_reference(q, k, v, dout, table)[2:]
    want = H._backward(q, k, v, dout, table, walk, dkdv_k_in_regs=False, **KV, **path)
    for _ in range(3):
        got = H._backward(q, k, v, dout, table, walk, dkdv_k_in_regs=True, **KV, **path)
        require_bitwise(E._bits_equal(got, want), "msa_dkdv_k_in_regs")
    assert _built(), "variant never built"
    tol = {"dq": 6e-3, "dk": 6e-3, "dv": 5e-3}
    for name, r, b, g in zip(["dq", "dk", "dv"], ref, want, got):
        assert torch.isfinite(g.float()).all()
        err, err_base = H._rel(g, r), H._rel(b, r)
        assert err <= tol[name], f"{name}: relative error {err:.3e} vs FP32"
        assert err <= 1.25 * err_base + 1e-6, f"{name}: {err:.3e} vs the kernel without {err_base:.3e}"


@pytest.mark.parametrize("path", [DS, {}], ids=["dq_from_ds", "reference_dq"])
def test_k_in_regs_long_sequence(force_checks, require_bitwise, path):
    """S 32768 (256 blocks, top-k 16, a zipf selection with hot blocks): bit
    for bit against the kernel without the option and identical over three runs; the dense FP32
    reference does not fit at this length."""
    q, k, v, dout, table = E._inputs(32768, 1, 1, 16, "zipf")
    walk = E._walk(table, True) if path else None
    want = H._backward(q, k, v, dout, table, walk, dkdv_k_in_regs=False, **KV, **path)
    for _ in range(3):
        got = H._backward(q, k, v, dout, table, walk, dkdv_k_in_regs=True, **KV, **path)
        require_bitwise(E._bits_equal(got, want), "msa_dkdv_k_in_regs (S 32768)")
        del got
    assert _built(), "variant never built"
    assert all(torch.isfinite(t.float()).all() for t in want)


def test_k_in_regs_dispatcher_checks_once_and_falls_back(monkeypatch):
    """The dispatcher takes the option only after a bit-identical first call, per shape; after a
    failed check it keeps the kernel without it and the results are right; it asks nothing
    where the direct-LSE kernel is not in use."""
    from primus.backends.megatron.core.fusions import bitwise_check
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl import (
        msa_token_bwd,
    )

    q, k, v, dout, table = H._inputs(1024, 1, 2, 4, "local")
    calls = []
    real = bitwise_check.passed

    def spy(name, run, reference, key=None):
        if name == CHECK:
            calls.append(key)
            return False  # a failed check: the kernel without the option is kept
        return real(name, run, reference, key=key)

    monkeypatch.setattr(bitwise_check, "passed", spy)
    want = H._backward(q, k, v, dout, table, None, dkdv_k_in_regs=False, **KV)
    assert not calls
    before = set(msa_token_bwd._DKDV_CACHE)
    got = H._backward(q, k, v, dout, table, None, **KV)  # the option is on by default
    assert len(calls) == 1 and calls[0][0] == 1024
    assert E._bits_equal(got, want)
    assert not any("k_in_regs" in key for key in set(msa_token_bwd._DKDV_CACHE) - before)
    ref = H._fp32_reference(q, k, v, dout, table)[2:]
    for name, r, g in zip(["dq", "dk", "dv"], ref, got):
        assert H._rel(g, r) <= 6e-3, name
    # without the direct-LSE kernel there is nothing to replace: no check, no kernel
    calls.clear()
    H._backward(q, k, v, dout, table, None, dkdv_two_token_steps=True, step_mask_skip=True)
    H._backward(q, k, v, dout, table, None)
    assert not calls
    ok = msa_token_bwd.dkdv_k_in_regs_eligible
    assert ok(True) and not ok(False)


def test_k_in_regs_self_check_passes(require_bitwise):
    """The real self-check, on a training shape and path (dS records included) and on the
    reference dQ path with B > 1; decided once per key."""
    from primus.backends.megatron.core.fusions import bitwise_check

    q, k, v, dout, table = H._inputs(4096, 1, 4, 16, "local")
    for _ in range(2):
        H._backward(q, k, v, dout, table, E._walk(table, True), **KV, **DS)
    q, k, v, dout, table = H._inputs(1152, 2, 2, 16, "hot")
    H._backward(q, k, v, dout, table, None, **KV)
    decided = {key: ok for (name, key), ok in bitwise_check._results.items() if name == CHECK}
    assert any(key[0] == 4096 and key[-2] for key in decided), "no check on the dS path"
    assert any(key[0] == 1152 and not key[-2] for key in decided), "no check on the reference dQ path"
    require_bitwise(all(decided.values()), "msa_dkdv_k_in_regs")
    assert _built()


def test_no_config_key_and_listed():
    from primus.backends.megatron.core.models.minimax_m3.minimax_m3_transformer_config import (
        MSATransformerConfig,
    )
    from primus.backends.megatron.core.transformer.minimax_m3 import attention

    assert "msa_dkdv_k_in_regs" not in MSATransformerConfig.__dataclass_fields__
    assert "msa_dkdv_k_in_regs" in attention._MSA_GFX1250_PATHS
