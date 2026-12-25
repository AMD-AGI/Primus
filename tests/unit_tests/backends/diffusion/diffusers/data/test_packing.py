###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Variable-length packing (``data/packing.py``): lengths from masks, host-built cu_seqlens, key layouts, planner,
the adapter wrapper and the latents collate path. Pure torch, CPU."""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.data import packing as pk  # noqa: E402


def mask_of(lengths, width):
    return torch.arange(width).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)


def test_lengths_from_mask_roundtrip():
    assert pk.lengths_from_mask(mask_of([5, 2, 3], 6)) == (5, 2, 3)


def test_lengths_from_mask_accepts_int_masks():
    assert pk.lengths_from_mask(mask_of([2, 4], 4).long()) == (2, 4)


@pytest.mark.parametrize(
    "rows, msg",
    [
        ([[0, 1, 1], [1, 1, 1]], "right-padded"),  # left padding
        ([[1, 0, 1], [1, 1, 1]], "right-padded"),  # a hole
        ([[0, 0, 0], [1, 1, 1]], "no valid token"),  # empty text
    ],
)
def test_lengths_from_mask_refuses(rows, msg):
    with pytest.raises(ValueError, match=msg):
        pk.lengths_from_mask(torch.tensor(rows).bool())


def test_cu_seqlens_is_int32_and_cumulative():
    cu = pk.cu_seqlens_from_lengths([3, 1, 4])
    assert cu.dtype == torch.int32 and cu.tolist() == [0, 3, 4, 8]


def test_cu_seqlens_refuses_zero_length_segments():
    with pytest.raises(ValueError, match="at least one token"):
        pk.cu_seqlens_from_lengths([2, 0])


def test_cross_layout_counts_only_real_text_and_tolerates_a_wider_region():
    p = pk.TextPacking([3, 5], text_len=5)
    layout = pk.KeyLayout(text_width=8)  # the context was padded further after the mask was made
    assert p.cu_seqlens(layout).tolist() == [0, 3, 8] and p.max_seqlen(layout) == 5
    assert p.key_mask(layout).tolist() == [[True] * 3 + [False] * 5, [True] * 5 + [False] * 3]
    assert p.gather_index(layout).tolist() == [0, 1, 2, 8, 9, 10, 11, 12]


def test_joint_layout_appends_always_valid_extra_keys():
    p = pk.TextPacking([2, 3], text_len=3)
    layout = pk.KeyLayout(text_width=3, extra=2)  # [text(3) | image(2)], kv_len 5
    assert p.cu_seqlens(layout).tolist() == [0, 4, 9] and p.max_seqlen(layout) == 5
    assert p.key_mask(layout).tolist() == [[True, True, False, True, True], [True, True, True, True, True]]
    assert p.gather_index(layout).tolist() == [0, 1, 3, 4, 5, 6, 7, 8, 9]


def test_gather_index_picks_exactly_the_masked_rows():
    p = pk.TextPacking([2, 4, 1], text_len=4)
    layout = pk.KeyLayout(text_width=4, extra=3)
    flat_mask = p.key_mask(layout).reshape(-1)
    assert p.gather_index(layout).tolist() == torch.nonzero(flat_mask).flatten().tolist()


def test_packing_validates_lengths():
    with pytest.raises(ValueError, match="does not fit"):
        pk.TextPacking([4], text_len=3)
    with pytest.raises(ValueError, match="at least one"):
        pk.TextPacking([0, 2], text_len=3)
    with pytest.raises(ValueError, match="does not fit the key layout"):
        pk.TextPacking([4], text_len=4).cu_seqlens(pk.KeyLayout(text_width=3))


def test_as_dict_carries_tensors_for_the_engine_and_host_ints():
    d = pk.TextPacking.from_mask(mask_of([2, 4], 4)).as_dict()
    assert d["lengths"] == (2, 4) and d["text_len"] == 4 and d["max_seqlen"] == 4
    assert d["cu_seqlens"].dtype == torch.int32 and d["cu_seqlens"].tolist() == [0, 2, 6]
    assert d["mask"].dtype == torch.bool and d["mask"].shape == (2, 4)
    assert pk.TextPacking.from_dict(d).lengths == (2, 4)


def test_pack_flat_unpack_flat_roundtrip_zeroes_the_padding():
    p = pk.TextPacking([2, 3], text_len=4)
    x = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(2, 4, 2)
    flat = pk.pack_flat(x, p)
    assert flat.shape == (5, 2)
    back = pk.unpack_flat(flat, p)
    expect = x.clone()
    expect[0, 2:] = 0
    expect[1, 3:] = 0
    assert torch.equal(back, expect)


class _Inner:
    text_dim = 7

    def adapt(self, batch):
        return batch["latents"], {"encoder_hidden_states": batch["text_embeds"]}


def test_varlen_adapter_adds_the_packing_and_keeps_the_wrapped_adapter():
    mask = mask_of([2, 3], 3)
    raw = {"latents": torch.zeros(2, 1), "text_embeds": torch.zeros(2, 3, 4), "text_mask": mask}
    a = pk.VarlenAdapter(_Inner())
    lat, cond = a.adapt(raw)
    assert cond[pk.CONDITIONING_KEY]["lengths"] == (2, 3) and "encoder_hidden_states" in cond
    assert a.text_dim == 7  # attribute access falls through to the wrapped adapter


def test_varlen_adapter_accepts_the_qwen_mask_name_and_needs_a_mask():
    a = pk.VarlenAdapter(_Inner())
    raw = {
        "latents": torch.zeros(1),
        "text_embeds": torch.zeros(1, 3, 4),
        "prompt_embeds_mask": mask_of([2], 3),
    }
    assert a.adapt(raw)[1][pk.CONDITIONING_KEY]["lengths"] == (2,)
    with pytest.raises(ValueError, match="needs a text mask"):
        a.adapt({"latents": torch.zeros(1), "text_embeds": torch.zeros(1, 3, 4)})
