###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.samplers.batching import (  # noqa: E402
    concat_conditioning,
    repeat_conditioning,
)


def test_concat_equal_shapes_and_lists():
    a = {"h": torch.ones(2, 5, 3), "shapes": [(1, 4, 4)] * 2, "flag": None, "n": 7}
    b = {"h": torch.zeros(2, 5, 3), "shapes": [(1, 4, 4)] * 2, "flag": None, "n": 7}
    out = concat_conditioning(a, b)
    assert (
        out["h"].shape == (4, 5, 3)
        and torch.equal(out["h"][:2], a["h"])
        and torch.equal(out["h"][2:], b["h"])
    )
    assert len(out["shapes"]) == 4 and out["flag"] is None and out["n"] == 7


def test_concat_pads_the_shorter_text_and_its_mask():
    a = {"h": torch.ones(1, 6, 3), "h_mask": torch.ones(1, 6, dtype=torch.long)}
    b = {"h": torch.ones(1, 4, 3), "h_mask": torch.ones(1, 4, dtype=torch.long)}
    out = concat_conditioning(a, b)
    assert out["h"].shape == (2, 6, 3) and out["h_mask"].tolist() == [[1] * 6, [1] * 4 + [0] * 2]
    assert out["h"][1, 4:].abs().sum() == 0


def test_none_masks_with_different_lengths_are_built_for_both_sides():
    a = {"h": torch.ones(1, 6, 3), "h_mask": None}
    b = {"h": torch.ones(1, 4, 3), "h_mask": None}
    out = concat_conditioning(a, b)
    assert out["h_mask"].tolist() == [[1] * 6, [1] * 4 + [0] * 2]
    assert out["h"][1, 4:].abs().sum() == 0


def test_padding_without_a_mask_key_raises():
    with pytest.raises(ValueError, match="needs padding"):
        concat_conditioning({"h": torch.ones(1, 6, 3)}, {"h": torch.ones(1, 4, 3)})


def test_zero_dim_tensors_must_be_equal():
    assert concat_conditioning({"s": torch.tensor(2.0)}, {"s": torch.tensor(2.0)})["s"] == 2.0
    with pytest.raises(ValueError, match="0-dim"):
        concat_conditioning({"s": torch.tensor(2.0)}, {"s": torch.tensor(3.0)})


def test_absent_mask_becomes_all_ones_for_the_valid_rows():
    a = {"h": torch.ones(1, 6, 3), "h_mask": None}
    b = {"h": torch.ones(1, 4, 3), "h_mask": torch.tensor([[1, 1, 1, 0]])}
    out = concat_conditioning(a, b)
    assert out["h_mask"].tolist() == [[1] * 6, [1, 1, 1, 0, 0, 0]]


def test_unbatchable_conditioning_raises():
    with pytest.raises(ValueError, match="differ in keys"):
        concat_conditioning({"a": torch.ones(1, 2)}, {"b": torch.ones(1, 2)})
    with pytest.raises(ValueError, match="cannot batch"):
        concat_conditioning({"a": torch.ones(1, 2, 3)}, {"a": torch.ones(1, 2, 4)})
    with pytest.raises(ValueError, match="cannot be batched"):
        concat_conditioning({"a": "x"}, {"a": "y"})


def test_repeat():
    out = repeat_conditioning({"h": torch.arange(3.0).view(1, 3)}, 3)
    assert out["h"].shape == (3, 3)


def test_two_d_flux_position_ids_are_kept_once_not_stacked():
    """``img_ids [N, 3]`` and ``txt_ids [L, 3]`` belong to the whole batch: stacking them would hand the transformer
    ids for twice the tokens."""
    img, txt = torch.rand(16, 3), torch.zeros(6, 3)
    a = {"h": torch.ones(1, 6, 3), "img_ids": img, "txt_ids": txt}
    b = {"h": torch.zeros(1, 6, 3), "img_ids": img.clone(), "txt_ids": txt.clone()}
    out = concat_conditioning(a, b)
    assert out["h"].shape == (2, 6, 3)
    assert torch.equal(out["img_ids"], img) and torch.equal(out["txt_ids"], txt)
    assert out["img_ids"].shape == (16, 3) and out["txt_ids"].shape == (6, 3)
    again = repeat_conditioning(out, 3)
    assert again["h"].shape == (6, 6, 3) and again["img_ids"].shape == (16, 3)


def test_three_d_position_ids_are_per_sample_and_stacked_like_any_tensor():
    ids = torch.rand(1, 16, 3)
    out = concat_conditioning({"img_ids": ids}, {"img_ids": ids.clone()})
    assert out["img_ids"].shape == (2, 16, 3)


def test_two_d_position_ids_that_differ_between_the_sides_raise():
    img = torch.rand(16, 3)
    with pytest.raises(ValueError, match="img_ids.*must be equal"):
        concat_conditioning({"img_ids": img}, {"img_ids": img + 1})
    with pytest.raises(ValueError, match="txt_ids.*must be equal"):
        concat_conditioning({"txt_ids": torch.zeros(6, 3)}, {"txt_ids": torch.zeros(4, 3)})


def test_a_two_d_tensor_under_another_name_is_still_stacked():
    """Only the two id tables are shared: ``pooled_projections [B, D]`` has one row per sample."""
    out = concat_conditioning(
        {"pooled_projections": torch.ones(1, 4)}, {"pooled_projections": torch.zeros(1, 4)}
    )
    assert out["pooled_projections"].shape == (2, 4)
