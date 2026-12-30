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


def test_validation_still_excludes_empty_rows(nemo_loss, monkeypatch):
    monkeypatch.setenv("PRIMUS_NEMO_LOSS_VAL_DROP_LAST", "0")
    monkeypatch.setenv("PRIMUS_NEMO_LOSS_DISABLED_CP_FOR_EVAL", "0")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group: None)
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    losses = torch.tensor([[2.0, 4.0], [1.0, 2.0]])
    with torch.no_grad():
        loss, count, report = nemo_loss.nemo_masked_next_token_loss(mask, losses, check_for_nan_in_loss=False)
    assert loss.item() == 3.0
    assert count.item() == 1
    torch.testing.assert_close(report["lm loss"], torch.tensor([3.0, 1.0]))


@pytest.mark.parametrize("dynamic_mask", [False, True])
def test_context_parallel_keeps_local_mask_for_backward(nemo_loss, monkeypatch, dynamic_mask):
    state = nemo_loss.parallel_state
    state.get_context_parallel_world_size = lambda: 2
    state.get_context_parallel_group = lambda: "cp"
    # The peer contributes one token per row with losses 4 and 5.
    # Row 1 is empty locally, but its global count is one.
    peer = iter([torch.tensor([1.0, 1.0]), torch.tensor([2.0, 5.0])])
    shapes = []

    def reduce(tensor, group):
        assert group == "cp"
        if tensor.requires_grad:
            assert not torch.is_grad_enabled()
        shapes.append(tensor.shape)
        tensor.add_(next(peer))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    losses = torch.tensor([[2.0, 3.0], [7.0, 8.0]], requires_grad=True)
    mask = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    original = mask.clone()
    output = (losses, mask) if dynamic_mask else losses
    supplied = torch.ones_like(mask) if dynamic_mask else mask
    loss, count, report = nemo_loss.nemo_masked_next_token_loss(supplied, output, check_for_nan_in_loss=False)
    assert shapes == [(2,), (2,)]
    assert count.item() == 2
    assert loss.item() == 8.0
    torch.testing.assert_close(report["lm loss"], torch.tensor([8.0, 2.0]))
    torch.testing.assert_close(mask, original)
    loss.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([[0.5, 0.0], [0.0, 0.0]]))


def test_validation_with_unsharded_context_skips_cp(nemo_loss):
    nemo_loss.parallel_state.get_context_parallel_world_size = lambda: 2
    reduction = nemo_loss.MaskedTokenLossReduction(validation_step=True, val_drop_last=True, cp_eval=1)
    batch = {"loss_mask": torch.tensor([[1.0, 0.0], [0.0, 0.0]])}
    values, _ = reduction.forward(batch, torch.tensor([[2.0, 4.0], [1.0, 2.0]]))
    torch.testing.assert_close(values, torch.tensor([2.0, 0.0]))
