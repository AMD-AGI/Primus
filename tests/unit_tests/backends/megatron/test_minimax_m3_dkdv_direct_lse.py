###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``msa_dkdv_direct_lse``: the gfx1250 two-token dK/dV kernel with each lane's LSE / delta values
loaded straight from their buffers instead of staged in an LDS table. An MSA operator kernel
option that keeps every bit: tested bit for bit against the two-token kernel without it
(``require_bitwise``), on the recomputing dQ path and on the ``msa_dq_from_ds`` path (whose dS
records the kernel also writes), for repeated-run identity, against the FP32 reference with
explicit tolerances, and on the shapes that break kernels (ragged S, ``-1`` padded tables, early
queries, hot blocks, B > 1, a 32k sequence)."""

import importlib.util
import os
from types import SimpleNamespace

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
# the kernel the option stands in for: two tokens per step, lean masks
TWO = dict(dkdv_two_token_steps=True, step_mask_skip=True)
CHECK = "msa_dkdv_direct_lse dK/dV (against the two-token kernel with LSE / delta in LDS)"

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
def E_force(monkeypatch):
    """Run the kernel under test whatever the self-check says (after a failed check the
    dispatcher runs the kernel without the option, and the test would compare it with itself)."""
    from primus.backends.megatron.core.fusions import bitwise_check

    monkeypatch.setattr(bitwise_check, "passed", lambda *args, **kwargs: True)


def _direct_built():
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl import (
        msa_token_bwd,
    )

    return any("direct_lse" in key for key in msa_token_bwd._DKDV_CACHE)


@pytest.mark.parametrize("S, B, Hkv, topk, kind, aligned, path", CASES)
def test_backward_direct_lse(E_force, require_bitwise, S, B, Hkv, topk, kind, aligned, path):
    """dq / dk / dv with LSE / delta loaded directly: bit-identical to the two-token kernel that
    stages them in LDS, on the same path (three runs: the result does not depend on
    scheduling), and within that path's tolerances against the FP32 reference."""
    q, k, v, dout, table = E._inputs(S, B, Hkv, topk, kind)
    walk = E._walk(table, aligned)
    ref = H._fp32_reference(q, k, v, dout, table)[2:]
    base = H._backward(q, k, v, dout, table, walk)
    want = H._backward(q, k, v, dout, table, walk, **TWO, **path)
    for _ in range(3):
        got = H._backward(q, k, v, dout, table, walk, dkdv_direct_lse=True, **TWO, **path)
        require_bitwise(E._bits_equal(got, want), "msa_dkdv_direct_lse")
    assert _direct_built(), "variant never built"
    tol = {"dq": 6e-3, "dk": 6e-3, "dv": 5e-3}
    for name, r, b, g in zip(["dq", "dk", "dv"], ref, base, got):
        assert torch.isfinite(g.float()).all()
        err, err_base = H._rel(g, r), H._rel(b, r)
        assert err <= tol[name], f"{name}: relative error {err:.3e} vs FP32"
        assert err <= 1.25 * err_base + 1e-6, f"{name}: {err:.3e} vs reference kernels {err_base:.3e}"


@pytest.mark.parametrize("path", [DS, {}], ids=["dq_from_ds", "reference_dq"])
def test_direct_lse_long_sequence(E_force, require_bitwise, path):
    """S 32768 (256 blocks, top-k 16, a zipf selection with hot blocks): the per-record dS stores
    of the long shapes (a (batch, KV head) dS slice of 2 GiB) and the long chunk lists. Bit for
    bit against the two-token kernel without the option and identical over three runs; the dense
    FP32 reference does not fit at this length."""
    q, k, v, dout, table = E._inputs(32768, 1, 1, 16, "zipf")
    walk = E._walk(table, True) if path else None
    want = H._backward(q, k, v, dout, table, walk, **TWO, **path)
    for _ in range(3):
        got = H._backward(q, k, v, dout, table, walk, dkdv_direct_lse=True, **TWO, **path)
        require_bitwise(E._bits_equal(got, want), "msa_dkdv_direct_lse (S 32768)")
        del got
    assert _direct_built(), "variant never built"
    assert all(torch.isfinite(t.float()).all() for t in want)


@pytest.mark.parametrize("bounded", [False, True])
def test_direct_lse_under_both_chunk_rules(E_force, require_bitwise, bounded):
    """Chunks of the reference rule and of ``msa_bounded_plan_chunks`` (other trip counts)."""
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl import (
        msa_token_bwd,
    )
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl.msa_token_fwd_w32 import (
        msa_token_fwd_wave32,
    )

    q, k, v, dout, table = H._inputs(4096, 2, 2, 16, "hot")
    plan = msa_token_bwd.build_block_plan(table, BLOCK, bounded)
    out, lse = msa_token_fwd_wave32(q, k, v, table, None, BLOCK, False, shared_tiles=True)

    def backward(**kwargs):
        return msa_token_bwd.msa_token_bwd(
            dout, q, k, v, out, lse, table, None, BLOCK, plan=plan, shared_tiles=True, **TWO, **kwargs
        )

    want = backward()
    for _ in range(3):
        got = backward(dkdv_direct_lse=True)
        require_bitwise(E._bits_equal(got, want), "msa_dkdv_direct_lse (chunk rule)")


def test_direct_lse_dispatcher_checks_once_and_falls_back(monkeypatch):
    """The dispatcher takes the option only after a bit-identical first call, per shape; after a
    failed check it keeps the two-token kernel with LSE / delta in LDS and the results are
    right; it asks nothing where the two-token kernel with lean masks is not in use."""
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
    want = H._backward(q, k, v, dout, table, None, **TWO)
    before = set(msa_token_bwd._DKDV_CACHE)
    got = H._backward(q, k, v, dout, table, None, dkdv_direct_lse=True, **TWO)
    again = H._backward(q, k, v, dout, table, None, dkdv_direct_lse=True, **TWO)
    assert len(calls) == 2 and calls[0][0] == 1024  # the spy does not cache; the real check does
    assert E._bits_equal(got, want) and E._bits_equal(again, want)
    assert not any("direct_lse" in key for key in set(msa_token_bwd._DKDV_CACHE) - before)
    ref = H._fp32_reference(q, k, v, dout, table)[2:]
    for name, r, g in zip(["dq", "dk", "dv"], ref, got):
        assert H._rel(g, r) <= 6e-3, name
    # without the two-token kernel or without the lean masks there is nothing to replace: no
    # check, no direct kernel
    calls.clear()
    H._backward(q, k, v, dout, table, None, dkdv_direct_lse=True, step_mask_skip=True)
    H._backward(q, k, v, dout, table, None, dkdv_direct_lse=True, dkdv_two_token_steps=True)
    assert not calls
    assert not any("direct_lse" in key for key in set(msa_token_bwd._DKDV_CACHE) - before)
    ok = msa_token_bwd.dkdv_direct_lse_eligible
    assert ok(True, True) and not ok(False, True) and not ok(True, False)


def test_direct_lse_self_check_passes(require_bitwise):
    """The real self-check, on a training shape and path (dS records included) and on the
    reference dQ path with B > 1; decided once per key."""
    from primus.backends.megatron.core.fusions import bitwise_check

    q, k, v, dout, table = H._inputs(4096, 1, 4, 16, "local")
    for _ in range(2):
        H._backward(q, k, v, dout, table, E._walk(table, True), dkdv_direct_lse=True, **TWO, **DS)
    q, k, v, dout, table = H._inputs(1152, 2, 2, 16, "hot")
    H._backward(q, k, v, dout, table, None, dkdv_direct_lse=True, **TWO)
    decided = {key: ok for (name, key), ok in bitwise_check._results.items() if name == CHECK}
    assert any(key[0] == 4096 and key[-2] for key in decided), "no check on the dS path"
    assert any(key[0] == 1152 and not key[-2] for key in decided), "no check on the reference dQ path"
    require_bitwise(all(decided.values()), "msa_dkdv_direct_lse")
    assert _direct_built()


def _fake_attention(**config):
    return SimpleNamespace(config=SimpleNamespace(**config), _gfx1250=True, block_size=BLOCK)


def test_on_on_gfx1250_with_the_two_token_kernel():
    from primus.backends.megatron.core.models.minimax_m3.minimax_m3_transformer_config import (
        MSATransformerConfig,
    )
    from primus.backends.megatron.core.transformer.minimax_m3 import attention
    from primus.backends.megatron.core.transformer.minimax_m3.attention import (
        MinimaxSparseAttention,
    )

    assert "msa_dkdv_direct_lse" not in MSATransformerConfig.__dataclass_fields__
    assert "msa_dkdv_direct_lse" in attention._MSA_GFX1250_PATHS
    A = MinimaxSparseAttention
    want = {"dkdv_two_token_steps": True, "dkdv_direct_lse": True}
    assert A._dkdv_two_token_steps(_fake_attention()) == want
    assert A._dkdv_two_token_steps(_fake_attention(msa_bwd_store_ds=False)) == want
    other_gpu = _fake_attention()
    other_gpu._gfx1250 = False
    assert A._dkdv_two_token_steps(other_gpu) == {}
