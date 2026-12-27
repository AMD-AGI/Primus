###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

from primus.backends.diffusion.diffusers.attention import base


def test_sdpa_default_registered():
    assert "sdpa" in base.available_processors()
    assert isinstance(base.get_processor(), base.SDPAProcessor)


def test_unknown_processor():
    with pytest.raises(ValueError, match="unknown attention processor"):
        base.get_processor("nope")


def test_register_processor_conflict():
    class P(base.AttentionProcessor):
        name = "p"

    base.register_processor("tmp-p", P)
    try:
        base.register_processor("tmp-p", P)  # same factory: fine
        with pytest.raises(ValueError, match="already registered"):
            base.register_processor("tmp-p", base.SDPAProcessor)
        assert isinstance(base.get_processor("tmp-p"), P)
    finally:
        base._PROCESSORS.pop("tmp-p", None)


def test_sdpa_matches_manual_attention():
    torch = pytest.importorskip("torch")
    q, k, v = (torch.randn(2, 5, 3, 8) for _ in range(3))
    out = base.get_processor("sdpa")(q, k, v)
    scores = torch.einsum("bshd,bthd->bhst", q, k) / 8**0.5
    ref = torch.einsum("bhst,bthd->bshd", scores.softmax(-1), v)
    assert out.shape == q.shape
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_key_error_inside_a_factory_is_not_reported_as_unknown():
    def factory():
        raise KeyError("inner")

    base.register_processor("tmp-keyerr", factory)
    try:
        with pytest.raises(KeyError, match="inner"):
            base.get_processor("tmp-keyerr")
    finally:
        base._PROCESSORS.pop("tmp-keyerr", None)
