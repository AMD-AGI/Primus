###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Muse Spark router's top-k normalization: HF's ``s / (S + 1e-15)`` from Megatron's
``s / (S + 1e-20)`` (``moe.hf_topk_norm_eps``)."""

import pytest
import torch

pytest.importorskip("megatron.core")

from primus.backends.megatron.core.transformer.muse_spark.moe import (  # noqa: E402
    HF_TOPK_NORM_EPS,
    hf_topk_norm_eps,
)


def _megatron(logits, k):
    s = torch.sigmoid(logits.float())
    top, idx = torch.topk(s, k, dim=-1)
    probs = top / (top.sum(-1, keepdim=True) + 1e-20)
    dense = torch.zeros_like(s).scatter(1, idx, probs)
    return dense, torch.zeros_like(s, dtype=torch.bool).scatter(1, idx, True)


def _hf(logits, routing_map):
    s = torch.sigmoid(logits.float()) * routing_map
    return s / (s.sum(-1, keepdim=True) + HF_TOPK_NORM_EPS)


def test_typical_logits_are_unchanged_bit_for_bit():
    torch.manual_seed(0)
    logits = torch.randn(4096, 256) * 4
    probs, rmap = _megatron(logits, 8)
    out = hf_topk_norm_eps(logits, probs, rmap)
    assert torch.equal(out, probs)
    torch.testing.assert_close(out, _hf(logits, rmap), rtol=1e-6, atol=0)


def test_tiny_scores_take_hfs_epsilon():
    logits = torch.full((3, 16), -45.0)  # sigmoid ~ 2.9e-20 per expert: S ~ 1e-19
    logits[1] = -30.0
    logits[2, :4] = 2.0
    probs, rmap = _megatron(logits, 4)
    out = hf_topk_norm_eps(logits, probs, rmap)
    torch.testing.assert_close(out, _hf(logits, rmap), rtol=1e-6, atol=0)
    assert not torch.allclose(out[0], probs[0])  # Megatron's 1e-20 gives ~0.25 per expert there
    assert torch.equal(out[2], probs[2])
