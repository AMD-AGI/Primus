###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU checks for per-sample Llama2 loss and empty rows."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_RECIPE = Path(__file__).resolve().parents[4] / "primus/backends/megatron_bridge/recipes/mlperf_llama2_70b"


@pytest.fixture
def nemo_loss(monkeypatch):
    # Load the recipe without installing its process-wide Megatron patches.
    monkeypatch.setenv("PRIMUS_NEMO_LOSS", "0")
    monkeypatch.delenv("PRIMUS_NEMO_LOSS_CP_EVAL", raising=False)
    state = SimpleNamespace(get_context_parallel_world_size=lambda: 1, get_data_parallel_group=lambda: None)
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(parallel_state=state))
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.rerun_state_machine",
        SimpleNamespace(get_rerun_state_machine=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules, "primus.core.utils.module_utils", SimpleNamespace(log_rank_0=lambda *_: None)
    )
    spec = importlib.util.spec_from_file_location("nemo_loss", _RECIPE / "nemo_loss.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("weight", [1.0, 0.25, 0.0])
def test_masked_rows_have_zero_gradients(nemo_loss, weight):
    losses = torch.tensor([[2.0, 4.0], [1.0, 2.0]], requires_grad=True)
    mask = torch.tensor([[weight, weight], [0.0, 0.0]])
    loss, count, report = nemo_loss.nemo_masked_next_token_loss(mask, losses, check_for_nan_in_loss=False)
    loss.backward()

    expected = 3.0 if weight else 0.0
    assert loss.item() == expected
    assert count.item() == 2
    torch.testing.assert_close(report["lm loss"], torch.tensor([expected, 2.0]))
    grad = 0.5 if weight else 0.0
    torch.testing.assert_close(losses.grad, torch.tensor([[grad, grad], [0.0, 0.0]]))


@pytest.fixture
def shards():
    # [CP, batch, local sequence]. Row 1 is empty on rank 0, row 2 on both.
    masks = torch.tensor(
        [
            [[1, 0, 1], [0, 0, 0], [0, 0, 0], [1, 0, 0]],
            [[0, 1, 0], [1, 1, 0], [0, 0, 0], [0, 0, 1]],
        ],
        dtype=torch.float32,
    )
    values = torch.arange(1, masks.numel() + 1, dtype=torch.float32).view_as(masks)
    return values, masks


def _mock_collectives(monkeypatch, nemo_loss, values, masks, rank):
    state = nemo_loss.parallel_state
    state.get_context_parallel_world_size = lambda: 2
    state.get_context_parallel_group = lambda: "cp"
    state.get_data_parallel_group = lambda: "dp"
    peer = 1 - rank
    counts = masks.sum((0, 2))
    peer_means = (values[peer] * masks[peer]).sum(1) / counts.clamp_min(1)
    contributions = iter((masks[peer].sum(1), peer_means))
    calls = []

    def reduce(tensor, group=None):
        calls.append(group)
        if group == "cp":
            assert tensor.shape == (masks.size(1),)
            if tensor.requires_grad:
                assert not torch.is_grad_enabled()
            tensor.add_(next(contributions))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    return calls


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("dynamic_mask", [False, True])
@pytest.mark.parametrize("per_token", [False, True])
def test_context_parallel_gradient_matches_unsharded(
    nemo_loss, monkeypatch, shards, dense, dynamic_mask, per_token
):
    values, masks = shards
    if dense:
        masks.fill_(1)
    cp_size, batch, _ = masks.shape

    def run(x, mask):
        weight = torch.tensor(1.0, requires_grad=True)
        losses = weight * x
        losses.retain_grad()
        output = (losses, mask) if dynamic_mask else losses
        supplied = torch.ones_like(mask) if dynamic_mask else mask
        original = mask.clone()
        loss, count, report = nemo_loss.nemo_masked_next_token_loss(
            supplied, output, check_for_nan_in_loss=False
        )
        torch.testing.assert_close(mask, original)
        assert count.item() == batch
        assert not report["lm loss"].requires_grad
        torch.testing.assert_close(report["lm loss"], torch.tensor([loss.item(), batch]))
        if not per_token:
            # Megatron's 3-tuple schedule, one microbatch.
            loss /= count.clamp_min(1)
        loss.backward()
        return weight.grad, losses.grad, report["lm loss"]

    full_values = values.transpose(0, 1).reshape(batch, -1)
    full_mask = masks.transpose(0, 1).reshape(batch, -1)
    ref, ref_tokens, ref_report = run(full_values, full_mask)
    grads = []
    for rank in range(cp_size):
        calls = _mock_collectives(monkeypatch, nemo_loss, values, masks, rank)
        grad, tokens, report = run(values[rank], masks[rank])
        assert calls == ["cp", "cp"]
        torch.testing.assert_close(report, ref_report)
        torch.testing.assert_close(tokens, ref_tokens.chunk(cp_size, dim=1)[rank] * cp_size)
        grads.append(grad)

    if per_token:
        # Sum gradients, then finalize_model_grads divides by the global count.
        actual = sum(grads) / (cp_size * batch)
        ref = ref / batch
    else:
        # DDP averages across DP x CP (DP=1 here).
        actual = sum(grads) / cp_size
    torch.testing.assert_close(actual, ref)


@pytest.mark.parametrize("cp_size, disable_cp", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("drop_last", [False, True])
def test_context_parallel_validation(nemo_loss, monkeypatch, shards, cp_size, disable_cp, drop_last):
    monkeypatch.setenv("PRIMUS_NEMO_LOSS_DISABLED_CP_FOR_EVAL", str(int(disable_cp)))
    monkeypatch.setenv("PRIMUS_NEMO_LOSS_VAL_DROP_LAST", str(int(drop_last)))
    values, masks = shards
    calls = _mock_collectives(monkeypatch, nemo_loss, values, masks, rank=0)
    nemo_loss.parallel_state.get_context_parallel_world_size = lambda: cp_size
    use_cp = cp_size > 1 and not disable_cp
    with torch.no_grad():
        loss, count, report = nemo_loss.nemo_masked_next_token_loss(
            masks[0], values[0], check_for_nan_in_loss=False
        )
    expected_calls = ["cp", "cp"] if use_cp else []
    if not drop_last:
        expected_calls.append(None if disable_cp else "dp")
    assert calls == expected_calls

    if not use_cp:
        values, masks = values[:1], masks[:1]
    counts = masks.sum((0, 2))
    expected = ((values * masks).sum((0, 2)) / counts.clamp_min(1)).sum()
    valid = counts.numel() if drop_last else (counts > 0).sum().item()
    torch.testing.assert_close(loss, expected)
    assert count.item() == valid
    torch.testing.assert_close(report["lm loss"], torch.tensor([expected, valid]))


def test_context_parallel_loss_without_grad(nemo_loss, monkeypatch, shards):
    values, masks = shards
    calls = _mock_collectives(monkeypatch, nemo_loss, values, masks, rank=0)
    loss, count, _ = nemo_loss.nemo_masked_next_token_loss(masks[0], values[0], check_for_nan_in_loss=False)
    assert calls == ["cp", "cp"]
    assert count.item() == masks.size(1)
    assert not loss.requires_grad
