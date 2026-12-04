###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``msa_index_tile_major``: the gfx1250 indexer scoring kernel (``msa_index_block_max_w32_lean``)
forms a block's scores tile by tile for all index heads instead of head by head, so that it fits
256 VGPRs. The block scores and their argmax feed the block selection, which must not change:
tested bit for bit against the kernel without the option (``require_bitwise``), for repeated-run
identity, against a PyTorch reference, on the shapes that break kernels (S not a multiple of the
block, of the query group or of the tile, B > 1, one to four index heads, ties and a hot key)
and on a long sequence."""

import pytest
import torch

pytest.importorskip("megatron")
pytest.importorskip("flydsl")


def _gcn_arch() -> str:
    if not torch.cuda.is_available():
        return ""
    return torch.cuda.get_device_properties(0).gcnArchName


pytestmark = pytest.mark.skipif(
    "gfx1250" not in _gcn_arch(), reason="an option of the gfx1250 wave32 indexer scoring kernel"
)

BLOCK, D = 128, 128
CHECK = "msa_index_tile_major index_block_max"


def _bits(t):
    return t.view(torch.int32)


def _same(got, want):
    return len(got) == len(want) and all(
        a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))
        for a, b in zip(got, want)
    )


def _inputs(S, B, H, seed=None):
    gen = torch.Generator(device="cuda").manual_seed(S if seed is None else seed)
    q = torch.randn(S, B, H, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    k = torch.randn(S, B, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    # ties and a hot key: equal scores must keep the same (first) argmax
    k[S // 3] = k[S // 3 + 1]
    k[S // 2] = 4 * k[S // 2]
    return q, k


def _ibm():
    from primus.backends.megatron.core.transformer.minimax_m3.flydsl import (
        index_block_max,
    )

    return index_block_max


def _built():
    return any("tile_major" in key for key in _ibm()._CACHE)


@pytest.fixture
def force_checks(monkeypatch):
    """Run the kernel under test whatever the self-check says (after a failed check the
    dispatcher runs the kernel without the option, and the test would compare it with itself)."""
    from primus.backends.megatron.core.fusions import bitwise_check

    monkeypatch.setattr(bitwise_check, "passed", lambda *args, **kwargs: True)


CASES = [
    # S, B, index heads
    (4096, 2, 4),  # a training shape, B > 1
    (8192, 1, 4),
    (4100, 2, 4),  # partial last block
    (1000, 3, 2),  # S not a multiple of the block or of the 64-query group
    (384, 1, 4),
    (130, 2, 1),  # one head; two blocks, the second of two keys
    (63, 1, 4),  # less than one query group
    (2148, 1, 3),  # three heads
]


@pytest.mark.parametrize("S, B, H", CASES)
@pytest.mark.parametrize("fill", [True, False, "poison"])
def test_block_max_tile_major_bitwise(require_bitwise, force_checks, S, B, H, fill):
    """Both outputs, every bit, against the lean kernel without the option, five runs; with
    ``fill=False`` only what the kernel must write (blocks up to the query's own)."""
    ibm = _ibm()
    q, k = _inputs(S, B, H)
    want = ibm.index_block_max(q, k, BLOCK, mask_skip=True, fill=fill, tile_major=False)
    n_blocks = -(-S // BLOCK)
    own = (torch.arange(S, device="cuda") // BLOCK).view(1, 1, S, 1)
    written = torch.arange(n_blocks, device="cuda").view(1, 1, 1, n_blocks) <= own
    ok = True
    for _ in range(5):  # repeats: the result must not depend on scheduling
        got = ibm.index_block_max(q, k, BLOCK, mask_skip=True, fill=fill, tile_major=True)
        if fill is False:
            ok = ok and all(
                torch.equal(_bits(a)[written.expand_as(a)], _bits(b)[written.expand_as(b)])
                for a, b in zip(got, want)
            )
        else:
            ok = ok and _same(got, want)
    require_bitwise(ok, f"msa_index_tile_major {S, B, H, fill}")
    assert _built(), "the tile-major kernel was never built"


@pytest.mark.parametrize("S, B, H", [(300, 1, 4), (1000, 2, 4), (4100, 1, 2)])
def test_block_max_tile_major_matches_pytorch(force_checks, S, B, H):
    """Against the dense PyTorch scores: the same visibility, block max within 1e-3, argmax equal
    on more than 99.9 % of the visible blocks (the reference's FP32 products round differently)."""
    q, k = _inputs(S, B, H, seed=1)
    block_max, argmax = _ibm().index_block_max(q, k, BLOCK, mask_skip=True, tile_major=True)
    kk = k.view(S, B, 1, D).permute(1, 2, 0, 3).float()
    scores = q.permute(1, 2, 0, 3).float() @ kk.transpose(-1, -2)
    pos = torch.arange(S, device="cuda")
    scores = scores.masked_fill(pos.view(1, 1, 1, S) > pos.view(1, 1, S, 1), float("-inf"))
    n_blocks = -(-S // BLOCK)
    blocks = torch.nn.functional.pad(scores, (0, n_blocks * BLOCK - S), value=float("-inf"))
    ref_max, ref_arg = blocks.view(B, H, S, n_blocks, BLOCK).max(dim=-1)
    ref_arg = ref_arg + torch.arange(n_blocks, device="cuda") * BLOCK
    visible = torch.isfinite(ref_max)
    assert torch.equal(torch.isneginf(block_max), ~visible)
    torch.testing.assert_close(block_max[visible], ref_max[visible], rtol=0, atol=1e-3)
    assert (argmax[visible] == ref_arg[visible]).float().mean() > 0.999
    assert (argmax[~visible] == -1).all()


def test_block_max_tile_major_long_sequence(require_bitwise, force_checks):
    """S 32768, B 1, four heads (256 blocks, every query group and block chunk of the grid):
    bit for bit against the kernel without the option, three runs."""
    ibm = _ibm()
    q, k = _inputs(32768, 1, 4)
    want = ibm.index_block_max(q, k, BLOCK, mask_skip=True, tile_major=False)
    for _ in range(3):
        got = ibm.index_block_max(q, k, BLOCK, mask_skip=True, tile_major=True)
        require_bitwise(_same(got, want), "msa_index_tile_major (S 32768)")
        del got


def test_tile_major_dispatcher_checks_once_and_falls_back(monkeypatch):
    """The dispatcher takes the option only after a bit-identical first call, per shape, and
    only on top of the lean kernel; after a failed check it keeps the kernel without it."""
    from primus.backends.megatron.core.fusions import bitwise_check

    ibm = _ibm()
    q, k = _inputs(1000, 2, 4)
    calls = []
    real = bitwise_check.passed

    def spy(name, run, reference, key=None):
        if name == CHECK:
            calls.append(key)
            return False  # a failed check: the kernel without the option is kept
        return real(name, run, reference, key=key)

    monkeypatch.setattr(bitwise_check, "passed", spy)
    want = ibm.index_block_max(q, k, BLOCK, mask_skip=True, tile_major=False)
    assert not calls
    before = set(ibm._CACHE)
    got = ibm.index_block_max(q, k, BLOCK, mask_skip=True)  # the option is on by default
    assert len(calls) == 1 and calls[0][0] == 1000
    assert _same(got, want)
    assert not any("tile_major" in key for key in set(ibm._CACHE) - before)
    # without the lean kernel there is nothing to replace: no check
    ibm.index_block_max(q, k, BLOCK)
    assert len(calls) == 1
    assert ibm.index_tile_major_eligible(True) and not ibm.index_tile_major_eligible(False)


def test_tile_major_self_check_passes(require_bitwise):
    """The real self-check, on a training shape and on a ragged one."""
    from primus.backends.megatron.core.fusions import bitwise_check

    ibm = _ibm()
    for S, B, H in [(4096, 2, 4), (1000, 3, 2)]:
        q, k = _inputs(S, B, H)
        ibm.index_block_max(q, k, BLOCK, mask_skip=True)
    decided = {key: ok for (name, key), ok in bitwise_check._results.items() if name == CHECK}
    assert any(key[0] == 4096 for key in decided) and any(key[0] == 1000 for key in decided)
    require_bitwise(all(decided.values()), "msa_index_tile_major")
    assert _built()


def test_no_config_key_and_listed():
    from primus.backends.megatron.core.models.minimax_m3.minimax_m3_transformer_config import (
        MSATransformerConfig,
    )
    from primus.backends.megatron.core.transformer.minimax_m3 import attention

    assert "msa_index_tile_major" not in MSATransformerConfig.__dataclass_fields__
    assert "msa_index_tile_major" in attention._MSA_GFX1250_PATHS
