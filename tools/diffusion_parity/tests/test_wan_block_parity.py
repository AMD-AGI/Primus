###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan block-level parity with the native Wan (CPU, tiny random models)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusion_parity import wan as parity  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.models.wan.test_wan import (  # noqa: E402
    TEXT_LEN,
    inputs,
    tiny,
)


def test_block_level_parity_fp32():
    m = tiny()
    native = parity.build_native_from_diffusers(m, text_len=TEXT_LEN)
    x, t, text = inputs()
    rep = parity.compare(m, native, x, t, text, text_len=TEXT_LEN)
    assert max(rep.block_max_rel) < 1e-4, rep
    assert rep.output_max_abs < 1e-4 and rep.output_cosine > 0.99999


def test_parity_detects_a_difference():
    m = tiny()
    native = parity.build_native_from_diffusers(m, text_len=TEXT_LEN)
    with torch.no_grad():
        native.blocks[1].ffn[0].weight.add_(0.5)
    x, t, text = inputs()
    rep = parity.compare(m, native, x, t, text, text_len=TEXT_LEN)
    assert max(rep.block_max_rel) > 1e-2  # the harness is not vacuous
