###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``Float6Linear.forward_without_bias``: the MXFP6 GEMM of ``forward`` with the bias add left to the caller (Turbo's
``dit_qk_norm_rope`` adds the QKV bias itself, ``primus_diffusion_flux.fused_qk_norm_rope``). CPU, fake Primus-Turbo with
an exact ``gemm_fp6``."""

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")  # requires-diffusers

import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_qk_norm_rope as qk,
)
from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)


@pytest.fixture
def gemm_calls(monkeypatch):
    mx.install_fake_turbo(monkeypatch)
    calls = []

    def gemm_fp6(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None, **kw):
        calls.append(tuple(a.shape))
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    sys.modules["primus_turbo.pytorch.ops"].gemm_fp6 = gemm_fp6
    return calls


def test_forward_without_bias_is_forward_minus_the_bias(gemm_calls):
    lin = turbo.Float6Linear(256, 768)
    torch.nn.init.normal_(lin.bias)
    x = torch.randn(2, 128, 256)
    plain, with_bias = lin.forward_without_bias(x), lin(x)
    assert plain.shape == with_bias.shape == (2, 128, 768)
    assert len(gemm_calls) == 2  # one GEMM each, nothing quantized after it
    torch.testing.assert_close(with_bias - lin.bias, plain)
    torch.testing.assert_close(plain, F.linear(x, lin.weight), rtol=1e-5, atol=1e-5)


def test_the_processors_projection_helper_takes_it(gemm_calls):
    lin = turbo.Float6Linear(256, 768)
    x = torch.randn(2, 128, 256)
    out, bias = qk.project_without_bias(lin, x)
    assert bias is lin.bias
    assert torch.equal(out, lin.forward_without_bias(x))


def test_unpadded_tokens_and_the_tiny_token_fallback(gemm_calls):
    lin = turbo.Float6Linear(256, 768)
    x = torch.randn(1, 130, 256)  # padded to 256 for the GEMM, sliced back
    assert lin.forward_without_bias(x).shape == (1, 130, 768)
    torch.testing.assert_close(lin.forward_without_bias(x), F.linear(x, lin.weight), rtol=1e-5, atol=1e-5)
    one = torch.randn(1, 1, 256)  # below min_tokens: the plain linear, still without bias
    torch.testing.assert_close(lin.forward_without_bias(one), F.linear(one, lin.weight))


def test_eval_bf16_baseline_is_a_plain_linear(gemm_calls):
    lin = turbo.Float6Linear(256, 768)
    lin.eval_bf16 = True
    lin.eval()
    x = torch.randn(2, 128, 256)
    torch.testing.assert_close(lin.forward_without_bias(x), F.linear(x, lin.weight))
    assert gemm_calls == []  # the unquantized baseline never reaches the GEMM
