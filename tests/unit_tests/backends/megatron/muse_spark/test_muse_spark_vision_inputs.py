###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the Muse Spark vision input checks: the image grid (t, h, w >= 1, h and w
multiples of the merge size), the ``pixel_values`` shape, and the checked path of
``segment_attention`` (empty bounds, key / value shapes)."""

import collections
import functools
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.core.models.muse_spark import vision_grid as vg


def _import_or_skip(module, name):
    """``module.name``, or a skip: no Megatron, or (on a host with Transformer Engine / aiter but
    no visible GPU) an import that fails in its GPU detection. With a GPU, an import error fails."""
    pytest.importorskip("megatron.core")
    try:
        return getattr(__import__(module, fromlist=[name]), name)
    except (ImportError, RuntimeError) as e:
        if torch.cuda.is_available():
            raise
        pytest.skip(f"{module} needs a GPU to import here: {e}")


def _tower_cls():
    return _import_or_skip(
        "primus.backends.megatron.core.models.muse_spark.muse_spark_vision_model", "MuseSparkVisionModel"
    )


def segment_attention(*args, **kwargs):
    fn = _import_or_skip(
        "primus.backends.megatron.core.transformer.muse_spark.vision_attention", "segment_attention"
    )
    return fn(*args, **kwargs)


BAD_GRIDS = {
    "t_zero": [[0, 2, 2], [1, 2, 2]],
    "t_negative": [[1, 2, 2], [-1, 2, 2]],
    "h_zero": [[1, 0, 2]],
    "w_zero": [[1, 2, 0]],
}


@pytest.mark.parametrize("name", sorted(BAD_GRIDS))
def test_grid_functions_reject_bad_rows(name):
    grid = torch.tensor(BAD_GRIDS[name])
    row = 0 if name in ("t_zero", "h_zero", "w_zero") else 1
    for fn in (
        vg.vision_cu_seqlens,
        lambda g: vg.vision_window_index(g, 4),
        vg.vision_position_ids,
        lambda g: vg.vision_interpolation_indices_and_weights(g, 4),
        lambda g: vg.vision_pixel_shuffle_index(g, 2),
    ):
        with pytest.raises(ValueError, match=f"row {row}"):
            fn(grid)


def test_pixel_shuffle_rejects_t_zero():
    # before the fix: (2, 12), the first row aliased the second image
    with pytest.raises(ValueError, match="row 0"):
        vg.pixel_shuffle(torch.randn(4, 3), torch.tensor([[0, 2, 2], [1, 2, 2]]), 2)


def test_pixel_shuffle_rejects_grid_not_multiple_of_merge():
    with pytest.raises(ValueError, match="merge_size=2"):
        vg.pixel_shuffle(torch.randn(6, 3), torch.tensor([[1, 2, 3]]), 2)


def test_host_to_device_keeps_the_values():
    t = torch.arange(12).view(3, 4)
    empty = torch.zeros((0,), dtype=torch.long)
    assert torch.equal(vg.host_to_device(t, "cpu"), t)
    assert vg.host_to_device(empty, torch.device("cpu")).shape == (0,)
    if not torch.cuda.is_available():
        return
    out = vg.host_to_device(t, torch.device("cuda"))  # pinned, non-blocking
    assert out.is_cuda and torch.equal(out.cpu(), t)
    assert vg.host_to_device(empty, "cuda").is_cuda
    assert vg.host_to_device(out, "cuda") is out  # already there


def test_good_and_empty_grids_pass():
    assert vg.check_vision_grid(torch.tensor([[2, 4, 6]]), 2) == [(2, 4, 6)]
    assert vg.check_vision_grid(torch.zeros((0, 3), dtype=torch.long), 2) == []
    out = vg.pixel_shuffle(torch.randn(8, 3), torch.tensor([[2, 2, 2]]), 2)
    assert out.shape == (2, 12)


def _fake_tower(in_dim=24, hidden=8, merge=2):
    """Just what ``embed`` / ``grid_plan`` / the start of ``forward`` read (no Megatron block)."""
    cfg = SimpleNamespace(pos_emb_size=4, merge_size=merge)
    tower = SimpleNamespace(
        config=cfg,
        patch_embed=torch.nn.Linear(in_dim, hidden, bias=False),
        position_embeddings=torch.nn.Embedding(16, hidden),
        _grid_plans=collections.OrderedDict(),
    )
    tower.grid_plan = functools.partial(_tower_cls().grid_plan, tower)
    return tower


def test_embed_accepts_matching_pixels():
    tower = _fake_tower()
    out = _tower_cls().embed(tower, torch.randn(8, 24), torch.tensor([[2, 2, 2]]))
    assert out.shape == (8, 8)


def test_embed_rejects_row_count_mismatch():
    with pytest.raises(ValueError, match=r"expected \(8, 24\)"):
        _tower_cls().embed(_fake_tower(), torch.randn(7, 24), torch.tensor([[2, 2, 2]]))


def test_embed_rejects_width_mismatch():
    with pytest.raises(ValueError, match=r"expected \(8, 24\)"):
        _tower_cls().embed(_fake_tower(), torch.randn(8, 12), torch.tensor([[2, 2, 2]]))


@pytest.mark.parametrize("grid", [[[0, 2, 2], [1, 2, 2]], [[1, 2, 3]]])
def test_forward_rejects_bad_grid(grid):
    tower = _fake_tower()
    tower.embed = lambda *a: pytest.fail("embed ran on a bad grid")
    with pytest.raises(ValueError, match="row 0"):
        _tower_cls().forward(tower, torch.randn(4, 24), torch.tensor(grid))


def _qkv(s=4, b=1, nh=2, hd=8):
    return [torch.randn(s, b, nh, hd) for _ in range(3)]


def test_segment_attention_checked_rejects_empty_bounds():
    q, k, v = _qkv()
    with pytest.raises(ValueError, match="empty"):
        segment_attention(q, k, v, [], 1.0, checked=True)


def test_segment_attention_checked_rejects_key_length_mismatch():
    q, k, v = _qkv()
    with pytest.raises(ValueError, match="key / value"):
        segment_attention(q, k[:3], v, [0, 4], 1.0, checked=True)


def test_segment_attention_checked_rejects_head_dim_mismatch():
    q, k, v = _qkv()
    with pytest.raises(ValueError, match="head_dim"):
        segment_attention(q, k, v[..., :4], [0, 4], 1.0, checked=True)


def test_segment_attention_checked_matches_unchecked():
    q, k, v = _qkv()
    a = segment_attention(q, k, v, [0, 2, 4], 0.5, checked=True)
    b = segment_attention(q, k, v, torch.tensor([0, 2, 4]), 0.5)
    torch.testing.assert_close(a, b)


def test_segment_attention_checks_key_value_shapes_on_both_paths():
    # fifth review of #1659: the unchecked path no longer slices a key / value of another length
    q = torch.zeros(8, 1, 2, 4)
    kv = torch.zeros(6, 1, 2, 4)
    for checked in (False, True):
        with pytest.raises(ValueError, match="key / value are"):
            segment_attention(q, kv, kv, [0, 4, 8], 0.5, checked=checked)
