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
