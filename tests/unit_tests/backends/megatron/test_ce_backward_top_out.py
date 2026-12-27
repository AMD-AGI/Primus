###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``ce_backward_top_out`` : the cross-entropy backward with the FP8 top-out cast fused in
gives bitwise ``cast_rows_top_out`` of the BF16 cross-entropy gradient (the deferred cross entropy's
round-once kernel, the arithmetic of TE's ``cross_entropy_backward_kernel``) and its transpose, in every
kernel configuration, on flat and peaked logits, with an ignored label and a ragged shape. GPU only."""
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import triton  # noqa: E402

from primus.backends.megatron.core.extensions._triton.output_rowwise_dgrad import (  # noqa: E402
    cast_rows_top_out,
    ce_backward_top_out,
)
from primus.backends.megatron.patches.te_patches import (  # noqa: E402
    cross_entropy_deferred_patches as cedp,
)

F8 = torch.float8_e4m3fn


def reference(x, y, up):
    T, V = x.shape
    stats = torch.empty((T, 2), dtype=torch.float32, device="cuda")
    loss = torch.empty(T, dtype=torch.float32, device="cuda")
    cedp._loss_stats_kernel[(T,)](
        x,
        y,
        stats,
        loss,
        V,
        cedp.IGNORE_INDEX,
        min(cedp.MAX_BLOCK, triton.next_power_of_2(V)),
        num_warps=cedp.NUM_WARPS,
    )
    dy = x.clone()
    cedp._deferred_grad_kernel[(T,)](
        dy,
        y,
        stats,
        up,
        V,
        cedp.IGNORE_INDEX,
        True,
        min(cedp.GRAD_BLOCK, triton.next_power_of_2(V)),
        num_warps=cedp.GRAD_WARPS,
    )
    return stats, dy


CONFIGS = [
    dict(split=True),
    dict(split=True, stats_cfg=(4, 512, 4), write_cfg=(32, 256, 8)),
    dict(split=False),
    dict(split=False, fused_cfg=(16, 256, 8)),
    dict(split=True, fast=False),
    dict(split=False, fast=False),
]


@pytest.mark.parametrize("sigma", [0.5, 3.0])
@pytest.mark.parametrize("shape", [(256, 50304), (77, 10007)])
@pytest.mark.parametrize("cfg", CONFIGS)
def test_bitwise_to_cast_of_the_ce_gradient(sigma, shape, cfg):
    T, V = shape
    gen = torch.Generator(device="cuda").manual_seed(1)
    x = (torch.randn(T, V, device="cuda", generator=gen) * sigma).bfloat16()
    y = torch.randint(0, V, (T,), device="cuda", generator=gen)
    y[3] = cedp.IGNORE_INDEX
    x[4, y[4]] = x[4].max()  # label at the row max
    x[5] = x[5, 0]  # constant row
    up = torch.rand(T, device="cuda", generator=gen) / T
    up[6] = -up[6]
    up[8] = 0.0
    stats, dy = reference(x, y, up)
    q, s, i, v = cast_rows_top_out(dy, F8)
    fq, fqt, fs, fi, fv = ce_backward_top_out(x, y, stats[:, 0], stats[:, 1], up, F8, **cfg)
    as_bytes = lambda t: t.contiguous().view(torch.uint8)  # noqa: E731
    assert torch.equal(as_bytes(fq), as_bytes(q))
    assert torch.equal(as_bytes(fqt), as_bytes(q.t()))
    assert torch.equal(fs, s) and torch.equal(fi, i) and torch.equal(fv, v)
    fq2, none, *_ = ce_backward_top_out(x, y, stats[:, 0], stats[:, 1], up, F8, transpose=False, **cfg)
    assert none is None and torch.equal(as_bytes(fq2), as_bytes(q))
