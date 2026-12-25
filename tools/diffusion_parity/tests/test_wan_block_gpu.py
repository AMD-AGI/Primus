###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan parity on a GPU in bf16: the native model needs CUDA autocast, so this cannot run on CPU."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers is installed (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.models.wan.test_wan import (  # noqa: E402
    TEXT_LEN,
    inputs,
    tiny,
)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_full_model_parity_bf16():
    from diffusion_parity import wan as parity

    m = tiny(torch.bfloat16).cuda()
    native = parity.build_native_from_diffusers(m, text_len=TEXT_LEN)
    x, t, text = (a.cuda() for a in inputs(torch.bfloat16))
    rep = parity.compare(m, native, x, t, text, text_len=TEXT_LEN)
    assert rep.output_cosine > 0.9999, rep
