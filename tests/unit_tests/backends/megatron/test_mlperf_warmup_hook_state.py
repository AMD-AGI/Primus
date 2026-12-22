###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the first real step sees after the MLPerf warmup hook has run its synthetic steps.

The warmup runs the full ``train_step`` on synthetic data and then undoes it. These tests drive
the installed hook with a fake ``train_step`` that behaves like Megatron's where it matters
here (the optimizer step reads the learning rate in the param groups, then the scheduler
advances) and check the state the first real step starts from. Everything runs on the CPU against fakes: no Megatron import, no GPU.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches import mlperf_warmup_patches as wp

SAMPLES_PER_STEP = 8
WARMUP_ITERS = 4
PEAK_LR = 1.0


def _install_fake_megatron(monkeypatch, train_step):
    """Fake ``megatron.training`` with the ``train_step`` the hook wraps and a ``get_args``."""
    megatron_mod = types.ModuleType("megatron")
    training_pkg = types.ModuleType("megatron.training")
    training_mod = types.ModuleType("megatron.training.training")
    training_mod.train_step = train_step
    training_mod.training_log = lambda *a, **k: None
    training_mod.evaluate_and_print_results = lambda *a, **k: None
    margs = SimpleNamespace(
        iteration=0,
        consumed_train_samples=0,
        skipped_train_samples=0,
        transformer_impl="local",
        use_fsdp2_fp8_all_gather=False,
    )
    training_pkg.get_args = lambda: margs
    training_pkg.training = training_mod
    megatron_mod.training = training_pkg
    monkeypatch.setitem(sys.modules, "megatron", megatron_mod)
    monkeypatch.setitem(sys.modules, "megatron.training", training_pkg)
    monkeypatch.setitem(sys.modules, "megatron.training.training", training_mod)
    return training_mod, margs


class _LinearWarmupScheduler:
    """Megatron's ``OptimizerParamScheduler`` contract: ``step`` writes lr and wd into every group."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.num_steps = 0
        self.step(0)  # as the real scheduler's constructor does

    def get_lr(self):
        return PEAK_LR * min(1.0, self.num_steps / (WARMUP_ITERS * SAMPLES_PER_STEP))

    def step(self, increment):
        self.num_steps += increment
        for group in self.optimizer.param_groups:
            group["lr"] = self.get_lr()
            group["weight_decay"] = 0.1


class _Optimizer:
    """A Megatron optimizer wrapper: the torch optimizer sits in ``.optimizer``."""

    def __init__(self):
        self.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.0, weight_decay=0.1)

    def zero_grad(self, set_to_none=True):
        pass


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)


LOG = []


def _run_hook(monkeypatch):
    """Run the hook through its warmup and the first real step; return what each step saw."""
    optimizer = _Optimizer()
    scheduler = _LinearWarmupScheduler(optimizer.optimizer)
    model = _Model()
    seen = []

    def inner_train_step(forward_step_func, data_iterator, model, optimizer, sched, config, fwdbwd, **kw):
        group = optimizer.optimizer.param_groups[0]
        seen.append(
            {
                "data": "real" if data_iterator == "real" else "synthetic",
                "lr": group["lr"],
            }
        )
        sched.step(SAMPLES_PER_STEP)
        return "result"

    training_mod, margs = _install_fake_megatron(monkeypatch, inner_train_step)

    LOG.clear()
    monkeypatch.setattr(wp, "_log", LOG.append)
    # no CUDA here, a synthetic iterator that needs no dataset, and no TE / Turbo FP8 state to reset
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(wp, "_reset_fp8_local_spec", lambda models: 0)

    # the hook imports these lazily; fake the two modules so neither Megatron nor a dataset is touched
    dataloader = types.ModuleType("primus.backends.megatron.data.dataloader")
    dataloader.MegatronDataloaderWrapper = lambda loader: "synthetic-iterator"
    mock_datasets = types.ModuleType("primus.backends.megatron.data.synthetic.mock_datasets")

    class _Dataset(torch.utils.data.Dataset):
        def __init__(self, *a, **k):
            pass

        def __len__(self):
            return 8

        def __getitem__(self, i):
            return torch.zeros(1)

    mock_datasets.PreGeneratedMockFluxSchnellDataset = _Dataset
    monkeypatch.setitem(sys.modules, "primus.backends.megatron.data.dataloader", dataloader)
    monkeypatch.setitem(sys.modules, "primus.backends.megatron.data.synthetic.mock_datasets", mock_datasets)

    from primus.core.patches import PatchContext

    params = SimpleNamespace(warmup_train_steps=2, micro_batch_size=1, image_size=64)
    wp.patch_mlperf_warmup(
        PatchContext(
            backend="megatron", phase="before_train", extra={"module_config": SimpleNamespace(params=params)}
        )
    )
    forward_step = SimpleNamespace(reset_forward_step_count=lambda i: None)
    result = training_mod.train_step(
        forward_step, "real", model, optimizer, scheduler, None, None, iteration=0
    )
    return result, seen, scheduler, optimizer, margs


def test_first_real_step_runs_at_the_lr_of_step_zero(monkeypatch):
    result, seen, scheduler, optimizer, _ = _run_hook(monkeypatch)

    assert result == "result"
    assert [s["data"] for s in seen] == ["synthetic", "synthetic", "real"]
    # the warmup's own steps advance the scheduler, so the lr in the param groups moves ...
    assert seen[1]["lr"] > seen[0]["lr"]
    # ... and the first real step must start from where an unwarmed run would: step 0
    assert seen[2]["lr"] == seen[0]["lr"] == 0.0
    # the real step then advanced the scheduler from the restored count
    assert scheduler.num_steps == SAMPLES_PER_STEP
    assert optimizer.optimizer.param_groups[0]["lr"] == PEAK_LR * 1 / WARMUP_ITERS


def test_the_reset_log_line_reports_the_lr_the_first_real_step_runs_at(monkeypatch):
    """Megatron's own log shows the next step's lr, so the hook's line is the only place this shows."""
    _, seen, _, _, _ = _run_hook(monkeypatch)

    line = next(entry for entry in LOG if entry.startswith("Reset consumed_train_samples"))
    assert seen[2]["lr"] == 0.0
    assert "lr_scheduler.num_steps=0" in line and "param_group_lr=[0.0]" in line


def test_the_logged_lrs_list_each_distinct_group_value_in_order():
    """A decoupled lr gives some groups their own lr; groups that share one are listed once."""
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
    optimizer = SimpleNamespace(
        optimizer=torch.optim.SGD(
            [
                {"params": [params[0]], "lr": 0.25},
                {"params": [params[1]], "lr": 0.5},
                {"params": [params[2]], "lr": 0.25},
            ]
        )
    )
    assert wp._param_group_lrs(optimizer) == [0.25, 0.5]
    assert wp._param_group_lrs(optimizer.optimizer) == [0.25, 0.5]  # a bare torch optimizer, as in FSDP2
