# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
The logged Flux and WAN training loss is the data-parallel mean.

Megatron's ``train_step`` all-reduces a two-element ``(sum, count)`` loss over
the data-parallel group; a one-element value stays local to each rank and the
log shows the last rank's. ``_train_step_reduce`` mirrors that reduction.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

import primus.backends.megatron.training.diffusion.wan_forward_step as wan_forward_step
import primus.backends.megatron.wan_pretrain_trainer as wan_trainer_module
from primus.backends.megatron.diffusion_trainer import DiffusionPretrainTrainer
from primus.backends.megatron.training.diffusion.loss_computation import (
    compute_flow_matching_loss,
    train_loss_report,
)

NUM_MICROBATCHES = 2


def _train_step_reduce(per_rank_dicts, key="reduced_train_loss"):
    """Megatron's ``train_step`` loss reduction, with the all-reduce as a sum over ranks."""
    per_rank = [[d[key].view(-1) for d in dicts] for dicts in per_rank_dicts]
    if per_rank[-1][0].numel() == 1:
        return torch.cat(per_rank[-1]).mean()  # local mean, logged from the last rank
    total = torch.stack([torch.vstack(val).sum(dim=0) for val in per_rank]).sum(dim=0)
    return total[0] / total[1]


def _flux_loss_func(monkeypatch, pred, clean, noise):
    # A stand-in module: the real one imports the Flux model, which needs a GPU.
    monkeypatch.setitem(
        sys.modules,
        "primus.backends.megatron.training.diffusion.forward_step",
        SimpleNamespace(flux_forward_step_func=lambda *a, **k: (pred, clean, noise, None, {}, False)),
    )
    trainer = SimpleNamespace(
        _forward_step_count=0,
        scheduler=None,
        runtime_state=None,
        _get_loss_fn=lambda: compute_flow_matching_loss,
    )
    _, loss_func = DiffusionPretrainTrainer.forward_step(trainer, iter(()), SimpleNamespace(training=True))
    return loss_func


def _wan_loss_func(monkeypatch, pred, target):
    weight = torch.ones(pred.shape[0])
    monkeypatch.setattr(
        wan_forward_step,
        "wan_forward_step_func",
        lambda *a, **k: (pred, None, None, target, weight, None, {}),
    )
    trainer = SimpleNamespace(
        _training_rng_seeded=True,
        _forward_step_count=0,
        scheduler=None,
        timestep_window=None,
        boundary_timestep=None,
        loss_weighting="uniform",
        runtime_state=None,
    )
    _, loss_func = wan_trainer_module.WanPretrainTrainer.forward_step(
        trainer, iter(()), SimpleNamespace(training=True)
    )
    return loss_func


def _run_microbatch(make_loss_func, monkeypatch, gen):
    pred, a, b = (torch.randn(2, 4, 8, 8, generator=gen) for _ in range(3))
    loss, metrics = make_loss_func(monkeypatch, pred, a, b)(pred)
    expected = loss.detach().clone()
    # Megatron rescales the backward tensor in place after the loss function returns.
    loss /= NUM_MICROBATCHES
    return expected, metrics


@pytest.fixture(params=["flux", "wan"])
def make_loss_func(request):
    if request.param == "flux":
        return _flux_loss_func
    return lambda mp, pred, target, _unused: _wan_loss_func(mp, pred, target)


def test_logged_loss_is_the_data_parallel_mean(monkeypatch, make_loss_func):
    gen = torch.Generator().manual_seed(0)
    losses, per_rank_dicts = [], []
    for _ in range(2):  # data-parallel ranks
        dicts = []
        for _ in range(NUM_MICROBATCHES):
            loss, metrics = _run_microbatch(make_loss_func, monkeypatch, gen)
            losses.append(loss)
            dicts.append(metrics)
        per_rank_dicts.append(dicts)

    logged = _train_step_reduce(per_rank_dicts)

    torch.testing.assert_close(logged, torch.stack(losses).mean())
    rank1_only = torch.stack(losses[NUM_MICROBATCHES:]).mean()
    assert not torch.allclose(logged, rank1_only)


def test_logged_loss_is_unchanged_at_one_data_parallel_rank(monkeypatch, make_loss_func):
    gen = torch.Generator().manual_seed(1)
    runs = [_run_microbatch(make_loss_func, monkeypatch, gen) for _ in range(NUM_MICROBATCHES)]
    legacy = [{"reduced_train_loss": loss} for loss, _ in runs]

    logged = _train_step_reduce([[metrics for _, metrics in runs]])

    assert torch.equal(logged, _train_step_reduce([legacy]))


def test_report_is_a_copy_of_the_loss():
    loss = torch.tensor(3.0, requires_grad=True) * 1.0
    report = train_loss_report(loss)
    with torch.no_grad():
        loss /= 4

    assert torch.equal(report, torch.tensor([3.0, 1.0]))
    assert not report.requires_grad
