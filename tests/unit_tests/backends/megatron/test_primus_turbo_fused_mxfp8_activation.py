# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
The fused MXFP8 activation payload of the Turbo dense linears (gfx1250): a producer's MXFP8 copies of the linear's
input, attached to an unwritten carrier, run the GEMM as the bf16 input would (same output, same gradients), the
gradient flowing to the carrier; the payload is taken once.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.core.extensions import (  # noqa: E402  isort:skip
    primus_turbo as pt,
)
from primus.core.utils.gpu_arch import is_gfx1250  # noqa: E402  isort:skip


@pytest.mark.skipif(not is_gfx1250(), reason="gfx1250's MX GEMM layout")
@pytest.mark.parametrize("m, k, n", [(256, 512, 384), (8192, 8192, 1024)])
def test_the_payload_runs_the_gemm_of_the_bf16_input(monkeypatch, m, k, n):
    import primus_turbo.pytorch as turbo
    from primus_turbo.flydsl.quantization.gfx1250 import mxfp8_quant_kernel as Q
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )

    monkeypatch.setattr(pt, "warning_rank_0", lambda *a, **kw: None)
    monkeypatch.setattr(
        pt.PrimusTurboLowPrecisionGlobalStateManager,
        "get_turbo_quant_config",
        staticmethod(lambda: SimpleNamespace(mxfp8_scaling=lambda: True)),
    )
    cfg = Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        scale_dtype=ScaleDtype.E8M0,
        block_size=32,
    )
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(m, k, device="cuda", generator=gen).bfloat16()
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.05).bfloat16()
    go = torch.randn(m, n, device="cuda", generator=gen).bfloat16()

    def run(prequantized):
        xx, ww = x.clone().requires_grad_(), w.clone().requires_grad_()
        a = xx
        if prequantized:
            carrier = torch.empty_like(xx).requires_grad_()
            pt.attach_fused_mxfp8_activation(carrier, Q.quant_mxfp8(x, layout=Q.SHUF_ROW | Q.SHUF_COL))
            payload = pt._take_fused_mxfp8_activation(carrier)
            assert payload is not None and pt._take_fused_mxfp8_activation(carrier) is None
            xx, a = carrier, pt._mxfp8_activation(SimpleNamespace(), carrier, payload)
        out = turbo.ops.gemm_fp8(a, ww, trans_a=False, trans_b=True, out_dtype=None, config=cfg)
        out.backward(go)
        return out.detach(), xx.grad, ww.grad

    for got, want in zip(run(True), run(False)):
        assert torch.equal(got, want)


def test_only_mxfp8_turbo_linears_consume_the_payload():
    assert not pt.can_consume_fused_mxfp8_activation(torch.nn.Linear(8, 8))
    assert not pt.can_consume_fused_mxfp8_activation(None)
