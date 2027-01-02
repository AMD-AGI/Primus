# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""reference_lr_warmup must reproduce the MLPerf Flux reference schedule step for step.

The reference (torchtitan linear_warmup_stable_decay through LambdaLR, decay_ratio 0) runs
optimizer step i (0-indexed) at peak * (i + 1) / W for i < W and at peak afterwards.
Megatron's scheduler is driven exactly as training drives it: the LR used by step i is the
one get_lr returns before scheduler.step(increment=GBS) advances num_steps.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from primus.core.patches import PatchContext


def _ctx(**params):
    p = SimpleNamespace(**params)
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"backend_args": p, "module_config": SimpleNamespace(params=p)},
    )


def _reference_lr(step, peak, warmup):
    # torchtitan/components/lr_scheduler.py linear_warmup_stable_decay, decay_ratio 0
    if step < warmup:
        return peak * float(step + 1) / warmup
    return peak


@pytest.fixture
def scheduler_class(monkeypatch):
    """Megatron's scheduler with ``get_lr`` restored afterwards; ``megatron.training`` is faked."""
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    monkeypatch.setattr(OptimizerParamScheduler, "get_lr", OptimizerParamScheduler.get_lr)
    return OptimizerParamScheduler


def _fake_global_batch_size(monkeypatch, gbs):
    # the patch reads the global batch size lazily; keep it off the real (GPU-only) import
    fake = types.ModuleType("megatron.training")
    fake.get_args = lambda: SimpleNamespace(global_batch_size=gbs)
    monkeypatch.setitem(sys.modules, "megatron.training", fake)


@pytest.mark.parametrize("warmup,gbs,peak", [(800, 1024, 2.5e-4), (1600, 512, 2.0e-4), (3, 8, 1.0)])
def test_reference_warmup_matches_torchtitan(monkeypatch, scheduler_class, warmup, gbs, peak):
    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    _fake_global_batch_size(monkeypatch, gbs)
    lsp.patch_reference_lr_warmup(_ctx(reference_lr_warmup=True))
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=peak)
    sched = scheduler_class(
        opt,
        init_lr=0.0,
        max_lr=peak,
        min_lr=peak,
        lr_warmup_steps=warmup * gbs,
        lr_decay_steps=(warmup + 50) * gbs,
        lr_decay_style="constant",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=1,
        wd_incr_style="constant",
    )
    for step in range(warmup + 20):
        got = opt.param_groups[0]["lr"]
        assert got == pytest.approx(_reference_lr(step, peak, warmup), rel=1e-12, abs=0), step
        sched.step(increment=gbs)


def test_the_warmup_scales_each_groups_own_max_lr(monkeypatch, scheduler_class):
    """A decoupled lr gives a param group its own max_lr; the warmup must scale that one."""
    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    gbs, warmup, peak, decoupled_peak = 8, 4, 1.0, 0.25
    _fake_global_batch_size(monkeypatch, gbs)
    lsp.patch_reference_lr_warmup(_ctx(reference_lr_warmup=True))
    opt = torch.optim.AdamW(
        [
            {"params": [torch.nn.Parameter(torch.zeros(1))]},
            {
                "params": [torch.nn.Parameter(torch.zeros(1))],
                "max_lr": decoupled_peak,
                "min_lr": decoupled_peak,
            },
        ],
        lr=peak,
    )
    sched = scheduler_class(
        opt,
        init_lr=0.0,
        max_lr=peak,
        min_lr=peak,
        lr_warmup_steps=warmup * gbs,
        lr_decay_steps=(warmup + 10) * gbs,
        lr_decay_style="constant",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=1,
        wd_incr_style="constant",
    )
    for step in range(warmup + 2):
        assert opt.param_groups[0]["lr"] == pytest.approx(_reference_lr(step, peak, warmup), rel=1e-12)
        assert opt.param_groups[1]["lr"] == pytest.approx(
            _reference_lr(step, decoupled_peak, warmup), rel=1e-12
        )
        sched.step(increment=gbs)


def test_stock_megatron_warmup_is_not_the_reference_one(scheduler_class):
    """The reason for the key: without it the first step runs at lr 0 and every step lags one."""
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1.0)
    scheduler_class(
        opt,
        init_lr=0.0,
        max_lr=1.0,
        min_lr=1.0,
        lr_warmup_steps=4 * 8,
        lr_decay_steps=10 * 8,
        lr_decay_style="constant",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=1,
        wd_incr_style="constant",
    )
    assert opt.param_groups[0]["lr"] == 0.0 != _reference_lr(0, 1.0, 4)


def test_the_patch_itself_still_refuses_the_nemo_warmup_as_a_backstop(scheduler_class):
    """The refusal that stops a run is validate_reference_lr_warmup; this one only guards direct use."""
    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    with pytest.raises(ValueError, match="mutually exclusive"):
        lsp.patch_reference_lr_warmup(_ctx(reference_lr_warmup=True, nemo_aligned_lr_warmup=True))


def test_patch_is_off_unless_the_key_is_set():
    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    assert lsp._reference_lr_enabled(_ctx(reference_lr_warmup=True)) is True
    assert lsp._reference_lr_enabled(_ctx(reference_lr_warmup=False)) is False
    assert lsp._reference_lr_enabled(_ctx()) is False


@pytest.mark.parametrize(
    "mode,iters,samples,fraction",
    [
        # Megatron's validate_args allows only the settings of the run's own mode to be non-zero,
        # and a fraction only with a zero count in that mode
        ("iterations", 0, 0, None),
        ("iterations", 10, 0, None),
        ("iterations", 0, 0, 0.0),
        ("iterations", 0, 0, 0.05),
        ("samples", 0, 0, None),
        ("samples", 0, 8192, None),
        ("samples", 0, 0, 0.0),
        ("samples", 0, 0, 0.05),
        # a negative setting is not rejected by Megatron's validation; it builds a negative
        # lr_warmup_steps, which the patched branch never takes
        ("iterations", -5, 0, None),
        ("iterations", 0, 0, -0.1),
        ("samples", 0, -8, None),
        ("samples", 0, 0, -0.1),
    ],
)
def test_the_no_warmup_refusal_matches_the_warmup_megatrons_scheduler_is_built_with(
    monkeypatch, mode, iters, samples, fraction
):
    """The refusal must fire exactly when the scheduler is built with ``lr_warmup_steps == 0``."""
    import megatron.training.training as mt

    from primus.backends.megatron.patches.args.rocm_arg_validation import (
        _lr_warmup_configured,
    )

    args = SimpleNamespace(
        train_iters=100 if mode == "iterations" else None,
        train_samples=800 if mode == "samples" else None,
        global_batch_size=8,
        lr_decay_iters=None,
        lr_decay_samples=None,
        lr_wsd_decay_iters=None,
        lr_wsd_decay_samples=None,
        lr_warmup_iters=iters,
        lr_warmup_samples=samples,
        lr_warmup_fraction=fraction,
        lr_warmup_init=0.0,
        lr=1.0,
        min_lr=0.0,
        lr_decay_style="constant",
        lr_wsd_decay_style="exponential",
        start_weight_decay=0.1,
        end_weight_decay=0.1,
        weight_decay_incr_style="constant",
        use_checkpoint_opt_param_scheduler=False,
        override_opt_param_scheduler=False,
    )
    built = {}
    monkeypatch.setattr(mt, "get_args", lambda: args)
    monkeypatch.setattr(mt, "update_train_iters", lambda a: None)
    monkeypatch.setattr(mt, "OptimizerParamScheduler", lambda optimizer, **kw: built.update(kw))

    mt.get_optimizer_param_scheduler(None)

    assert _lr_warmup_configured(args) is (built["lr_warmup_steps"] > 0)


def test_the_install_is_recognised_only_after_the_patch_ran(scheduler_class):
    """The validator refuses the key unless get_lr is this patch's: a failed install leaves Megatron's."""
    import functools

    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    assert lsp.reference_lr_warmup_installed() is False  # Megatron's own get_lr

    lsp.patch_reference_lr_warmup(_ctx(reference_lr_warmup=True))
    assert lsp.reference_lr_warmup_installed() is True

    # another patch wrapping ours with functools.wraps keeps the install recognisable
    installed = scheduler_class.get_lr

    @functools.wraps(installed)
    def wrapped(self, param_group):
        return installed(self, param_group)

    scheduler_class.get_lr = wrapped
    assert lsp.reference_lr_warmup_installed() is True


def test_the_nemo_warmup_is_not_taken_for_the_reference_one(scheduler_class):
    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    lsp.patch_nemo_aligned_lr_warmup(_ctx(nemo_aligned_lr_warmup=True))
    assert lsp.reference_lr_warmup_installed() is False


def test_the_nemo_install_is_recognised_only_after_its_patch_ran(scheduler_class):
    """The validator refuses nemo_aligned_lr_warmup unless get_lr is this patch's: a failed install leaves Megatron's."""
    import functools

    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    assert lsp.nemo_aligned_lr_warmup_installed() is False  # Megatron's own get_lr

    lsp.patch_nemo_aligned_lr_warmup(_ctx(nemo_aligned_lr_warmup=True))
    assert lsp.nemo_aligned_lr_warmup_installed() is True

    # another patch wrapping ours with functools.wraps keeps the install recognisable
    installed = scheduler_class.get_lr

    @functools.wraps(installed)
    def wrapped(self, param_group):
        return installed(self, param_group)

    scheduler_class.get_lr = wrapped
    assert lsp.nemo_aligned_lr_warmup_installed() is True


def test_the_reference_warmup_is_not_taken_for_the_nemo_one(monkeypatch, scheduler_class):
    from primus.backends.megatron.patches import lr_schedule_patches as lsp

    _fake_global_batch_size(monkeypatch, 8)
    lsp.patch_reference_lr_warmup(_ctx(reference_lr_warmup=True))
    assert lsp.nemo_aligned_lr_warmup_installed() is False
