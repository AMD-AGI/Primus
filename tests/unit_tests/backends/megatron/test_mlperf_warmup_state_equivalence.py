###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Integration-style tests verifying that optimizer state is clean after warmup
completion.

Uses mocked Megatron training harnesses - no real GPU training loop, but
exercises the warmup helper pipeline (neuter -> restore -> reset) end-to-end.

Run:
    python -m pytest tests/unit_tests/backends/megatron/test_mlperf_warmup_state_equivalence.py -v
"""

from types import SimpleNamespace

import torch


class TestOptimizerStateCleanAfterWarmup:
    """After neuter → steps → restore → reset, optimizer should be clean."""

    def test_adam_state_clean_after_warmup_simulation(self):
        """Simulate warmup: step with real betas, then restore + reset.

        Note: production uses Apex/TE FusedAdam which supports
        bias_correction=False.  Stock PyTorch Adam doesn't, so betas=[1,1]
        causes division-by-zero.  We use SGD for the neutered phase, then
        switch to Adam to verify the reset path.
        """
        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _neuter_optimizer,
            _reset_optimizer_state,
            _restore_optimizer,
        )

        model = torch.nn.Linear(16, 8, bias=True)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01)
        wrapper = SimpleNamespace(optimizer=opt)

        for _ in range(3):
            loss = model(torch.randn(4, 16)).sum()
            loss.backward()
            opt.step()
            opt.zero_grad()

        for state in opt.state.values():
            assert state["step"].item() > 0

        saved_hyp = _neuter_optimizer(wrapper)
        assert opt.param_groups[0]["betas"] == [1.0, 1.0]
        assert opt.param_groups[0]["weight_decay"] == 0.0

        _restore_optimizer(wrapper, saved_hyp)
        _reset_optimizer_state(wrapper)

        assert list(opt.param_groups[0]["betas"]) == [0.9, 0.999]
        assert opt.param_groups[0]["weight_decay"] == 0.01

        for state in opt.state.values():
            step_val = state["step"]
            if isinstance(step_val, torch.Tensor):
                assert step_val.item() == 0
            else:
                assert step_val == 0

    def test_param_groups_step_cleared(self):
        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _neuter_optimizer,
            _reset_optimizer_state,
            _restore_optimizer,
        )

        model = torch.nn.Linear(8, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        opt.param_groups[0]["step"] = 42
        wrapper = SimpleNamespace(optimizer=opt)

        saved_hyp = _neuter_optimizer(wrapper)
        _restore_optimizer(wrapper, saved_hyp)
        _reset_optimizer_state(wrapper)

        assert opt.param_groups[0].get("step", 0) == 0


class TestLrSchedulerRestoredAfterWarmup:
    """``_restore_lr_scheduler`` puts the lr back at the restored step's value after anything stepped the scheduler."""

    def test_param_group_lr_matches_restored_step(self):
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            _restore_lr_scheduler,
        )

        model = torch.nn.Linear(16, 8, bias=True)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0, weight_decay=0.1)
        sched = OptimizerParamScheduler(
            opt,
            init_lr=0.0,
            max_lr=2.5e-4,
            min_lr=2.5e-4,
            lr_warmup_steps=800 * 1024,
            lr_decay_steps=100000 * 1024,
            lr_decay_style="constant",
            start_wd=0.1,
            end_wd=0.1,
            wd_incr_steps=1,
            wd_incr_style="constant",
        )
        first_lr = opt.param_groups[0]["lr"]
        saved = sched.num_steps

        for _ in range(2):  # something steps the scheduler and moves the lr away from the restored step's
            sched.step(1024)
        assert opt.param_groups[0]["lr"] != first_lr

        _restore_lr_scheduler(sched, saved)
        assert sched.num_steps == saved
        for group in opt.param_groups:
            assert group["lr"] == sched.get_lr(group) == first_lr


def _scheduler_with_optimizer():
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    opt = torch.optim.AdamW(torch.nn.Linear(16, 8).parameters(), lr=0.0, weight_decay=0.1)
    sched = OptimizerParamScheduler(
        opt,
        init_lr=0.0,
        max_lr=2.5e-4,
        min_lr=2.5e-4,
        lr_warmup_steps=800 * 1024,
        lr_decay_steps=100000 * 1024,
        lr_decay_style="constant",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=1,
        wd_incr_style="constant",
    )
    return opt, sched


class TestLrSchedulerGuardWarning:
    """The guard is a no-op when the warmup left the count alone, and says so loudly when it did not."""

    def test_warns_when_something_stepped_the_scheduler(self, monkeypatch):
        from primus.backends.megatron.patches import mlperf_warmup_patches as wp

        warnings = []
        monkeypatch.setattr(wp, "warning_rank_0", lambda msg, *a, **k: warnings.append(msg))
        opt, sched = _scheduler_with_optimizer()
        saved = sched.num_steps

        sched.step(1024)
        wp._restore_lr_scheduler(sched, saved)

        assert len(warnings) == 1
        assert "stepped the scheduler during the warmup" in warnings[0]
        assert f"num_steps is {saved + 1024} after the warmup but was {saved} before it" in warnings[0]
        # the restore itself is unchanged
        assert sched.num_steps == saved
        assert opt.param_groups[0]["lr"] == sched.get_lr(opt.param_groups[0])

    def test_does_not_warn_when_the_count_is_untouched(self, monkeypatch):
        from primus.backends.megatron.patches import mlperf_warmup_patches as wp

        warnings = []
        monkeypatch.setattr(wp, "warning_rank_0", lambda msg, *a, **k: warnings.append(msg))
        opt, sched = _scheduler_with_optimizer()
        saved = sched.num_steps

        wp._restore_lr_scheduler(sched, saved)

        assert warnings == []
        assert sched.num_steps == saved
