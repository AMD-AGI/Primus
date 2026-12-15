# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The sparse row_id_map of the gather-fusion path (passes 1 and 2) against a torch reference."""

import pytest
import torch
import triton

if not torch.cuda.is_available():
    pytest.skip("Requires a GPU for the Triton permutation kernels", allow_module_level=True)

import primus.backends.transformer_engine.pytorch.triton.permutation as triton_permutation
from primus.backends.transformer_engine.pytorch.triton.permutation import (
    _make_row_id_map_prefix,
    make_row_id_map,
)


def _reference(routing_map):
    """Destination row of each (token, expert) pair, expert-major, -1 where not routed."""
    routed = routing_map.to(torch.int64).t().contiguous()  # [E, T]
    dst = torch.cumsum(routed.flatten(), 0).view_as(routed) - 1
    return torch.where(routed.bool(), dst, torch.full_like(dst, -1)).t().to(torch.int32)


def _routing_map(tokens, experts, kind):
    gen = torch.Generator(device="cuda").manual_seed(tokens * 1000 + experts)
    if kind == "empty":
        return torch.zeros(tokens, experts, dtype=torch.bool, device="cuda")
    topk = min(4, experts)
    scores = torch.rand(tokens, experts, generator=gen, device="cuda")
    if kind == "skewed":  # most tokens go to the first experts
        scores += torch.linspace(1.0, 0.0, experts, device="cuda")
    idx = scores.topk(topk, dim=1).indices
    return torch.zeros(tokens, experts, dtype=torch.bool, device="cuda").scatter_(1, idx, True)


def _unexpected(*args, **kwargs):
    raise AssertionError("row_id_map took the other path")


class _UnexpectedKernel:
    def __getitem__(self, grid):
        return _unexpected


@pytest.mark.parametrize("experts", [1, 4, 32, 128, 256])
@pytest.mark.parametrize("tokens", [1, 127, 128, 129, 32768, 65537])
@pytest.mark.parametrize("kind", ["random", "skewed", "empty"])
def test_row_id_map_prefix_matches_reference(monkeypatch, tokens, experts, kind):
    # Column passes when next_pow2(E) > 128 or next_pow2(E) * next_pow2(cdiv(T, 128)) > 16384,
    # token tiles otherwise; the path not expected raises, so each case asserts its branch.
    e_aligned = triton.next_power_of_2(experts)
    tile = e_aligned <= 128 and e_aligned * triton.next_power_of_2(triton.cdiv(tokens, 128)) <= 16384
    if tile:
        monkeypatch.setattr(triton_permutation, "_row_id_map_column_passes", _unexpected)
    else:
        monkeypatch.setattr(triton_permutation, "_row_id_map_tile_pass_1_kernel", _UnexpectedKernel())
    routing_map = _routing_map(tokens, experts, kind)
    row_id_map = _make_row_id_map_prefix(routing_map, tokens, experts)
    torch.testing.assert_close(row_id_map[:, :experts], _reference(routing_map), rtol=0, atol=0)


@pytest.mark.parametrize("experts", [4, 32])
@pytest.mark.parametrize("tokens", [129, 32768])
def test_row_id_map_prefix_matches_make_row_id_map_passes(tokens, experts):
    routing_map = _routing_map(tokens, experts, "random")
    dense = make_row_id_map(routing_map, tokens, experts)
    sparse = _make_row_id_map_prefix(routing_map, tokens, experts)[:, :experts]
    # make_row_id_map compacts each token's routed rows to the front; compare them per token.
    n_routed = dense[:, -1].to(torch.int64)
    keep = torch.arange(experts, device="cuda")[None, :] < n_routed[:, None]
    big = torch.iinfo(torch.int32).max
    want = torch.where(keep, dense[:, :experts], big).sort(dim=1).values
    got = torch.where(sparse >= 0, sparse, big).sort(dim=1).values
    assert torch.equal(want, got)


def test_row_id_map_prefix_no_tokens():
    routing_map = torch.zeros(0, 32, dtype=torch.bool, device="cuda")
    assert _make_row_id_map_prefix(routing_map, 0, 32).shape == (0, 65)
