# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""GPU bitwise check of the one-pass optimizer tail (PRIMUS_OPTFUSE) against the stock tail.

Stock: Primus's fused_adam_clip kernel (Adam with the in-kernel clip and the BF16 write-back),
then Primus-Turbo's ``weight_deosc_qdq`` on the updated master. Fused: one
``launch_adam_deosc``. Both start from the same tensors and take the same random gradients
every step, across closing steps; master, both moments, the BF16 model copy, both distance
accumulators and the ``previous`` / ``previous_qdq`` snapshots (rebuilt with ``materialize``
when stale) must match bit for bit. Covers Adam and AdamW, FP32 and BF16 moments and gradients
(the streaming and the resident kernel), an active clip, weight decay, odd shard starts and
partial 32x32 tiles.
"""

import pytest
import torch

from tests.unit_tests.backends.megatron.conftest import requires_mxfp4
from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.core.optimizer import weight_deosc  # noqa: E402  isort:skip
from primus.backends.megatron.patches.te_patches import (  # noqa: E402  isort:skip
    fused_adam_clip_patches as clip,
)

from primus.backends.megatron.patches.te_patches import optfuse_patches as optfuse  # noqa: E402  isort:skip

pytestmark = [
    requires_mxfp4,
    pytest.mark.skipif(
        weight_deosc._weight_deosc_qdq is None, reason="Primus-Turbo direct deosc QDQ unavailable"
    ),
]

PERIOD = 3
STEPS = 3 * PERIOD + 1
RATIO = 4.0
EPS = weight_deosc.WeightDeOscRunner._EPS
CHUNK = 2048 * 32
LR, BETA1, BETA2, ADAM_EPS, WD = 4.5e-4, 0.9, 0.95, 1e-5, 0.1


class _Copy:
    """One optimizer's tensors for one shard, and its four deosc slabs."""

    def __init__(self, master, exp_avg, exp_avg_sq):
        n = master.numel()
        self.master, self.exp_avg, self.exp_avg_sq = master.clone(), exp_avg.clone(), exp_avg_sq.clone()
        self.model = master.to(torch.bfloat16)
        self.prev = torch.empty(n, device="cuda", dtype=torch.bfloat16)
        self.prev_q = torch.empty(n, device="cuda", dtype=torch.bfloat16)
        self.dist_w = torch.zeros(n, device="cuda", dtype=torch.float32)
        self.dist_w_qdq = torch.zeros(n, device="cuda", dtype=torch.float32)
        self.step = -1


def _stock_deosc(c, shape, start, seed, close, rounding):
    weight_deosc._weight_deosc_qdq(
        c.master,
        c.prev,
        c.prev_q,
        c.dist_w,
        c.dist_w_qdq,
        shape[-2],
        shape[-1],
        start,
        scale_rounding_mode=rounding,
        seed=seed,
        close=close,
        ratio_threshold=RATIO,
        eps=EPS,
        reset_count=None,
        grouped=len(shape) == 3,
    )


def _stock_adam(ext, c, grad, step, mode, grad_norm, max_norm):
    lists = [[grad], [c.master], [c.exp_avg], [c.exp_avg_sq]]
    addresses, sizes, b2t, offsets, chunks, moment_dtype, grad_dtype = clip._build_metadata(
        CHUNK, lists, {c.master.data_ptr(): c.model}
    )
    ext.fused_adam_clip(
        addresses,
        sizes,
        b2t,
        offsets,
        chunks,
        CHUNK,
        LR,
        BETA1,
        BETA2,
        ADAM_EPS,
        step,
        mode,
        1,
        WD,
        moment_dtype,
        grad_dtype,
        grad_norm,
        max_norm,
        1.0,
        0,
    )


def _assert_same(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape, what
    view = torch.int32 if a.element_size() == 4 else torch.int16
    assert torch.equal(a.view(view), b.view(view)), what


@pytest.mark.parametrize("mode", [1], ids=["adamw"])  # plain Adam is refused: test_plain_adam_is_refused
@pytest.mark.parametrize(
    "moment_dtype,grad_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),  # Megatron's distributed optimizer: BF16 moments, FP32 main grads
    ],
    ids=["bf16_streaming", "fp32_resident", "mixed_resident", "bf16_moments_fp32_grad"],
)
@pytest.mark.parametrize("clipped", [False, True], ids=["noclip", "clip"])
@pytest.mark.parametrize(
    "shape,start,n",
    [
        ((3, 128, 160), 37, 40013),
        ((3, 128, 160), 64, 2 * 128 * 160),
        ((100, 96), 0, 100 * 96),
        ((100, 96), 5 * 96 + 3, 4001),
    ],
    ids=["grouped_odd_start", "grouped_aligned", "dense_partial_tile_rows", "dense_odd_start"],
)
def test_fused_tail_matches_stock(mode, moment_dtype, grad_dtype, clipped, shape, start, n):
    ext = clip._load_extension()
    rounding = 2
    gen = torch.Generator(device="cuda").manual_seed(1234)
    master = torch.randn(n, device="cuda", generator=gen) * 0.02
    exp_avg = (torch.randn(n, device="cuda", generator=gen) * 1e-4).to(moment_dtype)
    exp_avg_sq = (torch.rand(n, device="cuda", generator=gen) * 1e-7).to(moment_dtype)
    ref, fused = _Copy(master, exp_avg, exp_avg_sq), _Copy(master, exp_avg, exp_avg_sq)
    _stock_deosc(ref, shape, start, seed=True, close=False, rounding=rounding)
    _stock_deosc(fused, shape, start, seed=True, close=False, rounding=rounding)
    ref.step = fused.step = 0
    grad = torch.empty(n, device="cuda", dtype=grad_dtype)
    try:
        for step in range(1, STEPS + 1):
            # Heavy-tailed gradients, so elements cross MXFP4 bins back and forth.
            g = torch.randn(n, device="cuda", generator=gen) * 2e-4
            g.mul_(torch.rand(n, device="cuda", generator=gen).pow_(4).mul_(8.0).add_(0.5))
            grad.copy_(g)
            grad_norm = grad.float().norm().reshape(1)
            max_norm = 0.5 * grad_norm.item() if clipped else 1.0e3
            close = ref.step + 1 >= PERIOD

            _stock_adam(ext, ref, grad, step, mode, grad_norm, max_norm)
            _stock_deosc(ref, shape, start, seed=False, close=close, rounding=rounding)
            ref.step = 0 if close else ref.step + 1

            task = optfuse.ShardTask(
                "w", fused, fused.master, shape[-2], shape[-1], start, len(shape) == 3, close
            )
            task.grad, task.exp_avg, task.exp_avg_sq, task.model = (
                grad,
                fused.exp_avg,
                fused.exp_avg_sq,
                fused.model,
            )
            optfuse.launch_adam_deosc(
                [task],
                LR,
                BETA1,
                BETA2,
                ADAM_EPS,
                step,
                mode,
                1,
                WD,
                grad_norm,
                max_norm,
                rounding,
                RATIO,
                EPS,
            )
            fused.step = 0 if close else fused.step + 1

            for name in ("master", "exp_avg", "exp_avg_sq", "model", "dist_w", "dist_w_qdq"):
                _assert_same(getattr(fused, name), getattr(ref, name), f"step {step} {name}")
            # Snapshots are stale after a non-closing step. Rebuild them on every other step so
            # both the recomputed and the read-back previous_qdq paths of the kernel run.
            if close or step % 2 == 0:
                optfuse.materialize([task], rounding)
                assert not optfuse.is_stale(fused)
                _assert_same(fused.prev, ref.prev, f"step {step} previous")
                _assert_same(fused.prev_q, ref.prev_q, f"step {step} previous_qdq")
    finally:
        optfuse.set_stale(fused, False)


def test_plain_adam_is_refused():
    """Plain Adam (L2 decay in the gradient) takes the stock path: the fused launch refuses it."""
    with pytest.raises(RuntimeError, match="AdamW only"):
        optfuse.launch_adam_deosc([], LR, BETA1, BETA2, ADAM_EPS, 1, 0, 1, WD, None, 1.0, 2, RATIO, EPS)
