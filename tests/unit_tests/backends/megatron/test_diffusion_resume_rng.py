###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Resume continuity of the diffusion per-step RNG counter around the MLPerf warmup.

The diffusion forward step seeds its per-step RNG from a counter that a
resumed run rebuilds as ``iteration * num_microbatches``. These tests drive the
real warmup hook and the real ``DiffusionPretrainTrainer`` forward step (with
``flux_forward_step_func`` stubbed to record the ``step_count`` it receives)
and check that:

* a fresh run's first real step draws as if the warmup had not run;
* a run resumed at iteration N draws, from N on, exactly what the
  uninterrupted run drew, and skips the warmup, which would otherwise zero the
  optimizer step counters and ``consumed_train_samples`` it just loaded.

No GPU computation, but the warmup's synthetic dataset imports the Flux model,
which pulls in primus_turbo, and primus_turbo initializes CUDA at import, so
the module is skipped on a host without a GPU.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.diffusion_trainer import DiffusionPretrainTrainer
from primus.core.patches import PatchContext

NUM_MICROBATCHES = 2
WARMUP_STEPS = 3
TRAIN_ITERS = 6


class _ConcreteDiffusionTrainer(DiffusionPretrainTrainer):
    def create_model(self, *args, **kwargs):
        return None

    def create_scheduler(self, *args, **kwargs):
        return None

    def get_task_encoder(self, *args, **kwargs):
        return None


def _make_trainer():
    trainer = _ConcreteDiffusionTrainer.__new__(_ConcreteDiffusionTrainer)
    trainer._forward_step_count = 0
    trainer._forward_step_count_initialized = False
    trainer._scheduler = None
    return trainer


def _ctx(**params):
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


@pytest.fixture
def harness(monkeypatch):
    """Real warmup hook over a fake inner train_step; records each forward step's seed counter."""
    import megatron.core.num_microbatches_calculator as nmb_calc
    import megatron.training
    import megatron.training.training as mt

    from primus.backends.megatron.data.synthetic import mock_datasets
    from primus.backends.megatron.training.diffusion import forward_step as fs_module

    draws = []

    def fake_flux_forward_step_func(data_iterator, model, *, step_count, **kwargs):
        draws.append((data_iterator, step_count))
        return None, None, None, None, {}, False

    def fake_inner_train_step(
        forward_step_func,
        data_iterator,
        model,
        optimizer,
        opt_param_scheduler,
        config,
        forward_backward_func,
        iteration=None,
        **kwargs,
    ):
        for _ in range(NUM_MICROBATCHES):
            forward_step_func(data_iterator, model)

    monkeypatch.setattr(fs_module, "flux_forward_step_func", fake_flux_forward_step_func)
    monkeypatch.setattr(mt, "train_step", fake_inner_train_step)
    monkeypatch.setattr(nmb_calc, "get_num_microbatches", lambda: NUM_MICROBATCHES)
    # The synthetic warmup data is never read by the fake train step.
    monkeypatch.setattr(mock_datasets, "PreGeneratedMockFluxSchnellDataset", lambda **kwargs: list(range(8)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    def run(start_iteration, *, optimizer_step=0, consumed_train_samples=0):
        """Install the hook, then run iterations start_iteration..TRAIN_ITERS-1."""
        from primus.backends.megatron.patches.mlperf_warmup_patches import (
            patch_mlperf_warmup,
        )

        monkeypatch.setattr(mt, "train_step", fake_inner_train_step)
        draws.clear()
        megatron_args = SimpleNamespace(
            iteration=start_iteration,
            consumed_train_samples=consumed_train_samples,
            skipped_train_samples=0,
            transformer_impl="transformer_engine",
            use_fsdp2_fp8_all_gather=False,
        )
        monkeypatch.setattr(megatron.training, "get_args", lambda: megatron_args)
        patch_mlperf_warmup(_ctx(warmup_train_steps=WARMUP_STEPS, micro_batch_size=1))

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        optimizer.param_groups[0]["step"] = optimizer_step
        # The hook rewrites the optimizer's lr from the restored count with step(0).
        scheduler = SimpleNamespace(num_steps=start_iteration, step=lambda increment: None)
        forward_step_func = _make_trainer().get_forward_step()

        for iteration in range(start_iteration, TRAIN_ITERS):
            mt.train_step(
                forward_step_func,
                f"real-{iteration}",
                model,
                optimizer,
                scheduler,
                None,
                None,
                iteration=iteration,
            )
            megatron_args.iteration = iteration + 1

        real = {}
        warmup_draws = 0
        for data_iterator, step_count in draws:
            if isinstance(data_iterator, str):
                real.setdefault(data_iterator, []).append(step_count)
            else:
                warmup_draws += 1
        return real, warmup_draws, megatron_args, optimizer

    return run


def test_warmup_does_not_shift_the_first_real_steps_seeds(harness):
    real, warmup_draws, _, _ = harness(0)

    assert warmup_draws == WARMUP_STEPS * NUM_MICROBATCHES
    # Same counters a run without warmup uses: iteration * num_microbatches + 1, + 2, ...
    assert real == {
        f"real-{it}": [it * NUM_MICROBATCHES + mb + 1 for mb in range(NUM_MICROBATCHES)]
        for it in range(TRAIN_ITERS)
    }


@pytest.mark.parametrize("resume_at", [1, 3, 5])
def test_resumed_run_draws_what_the_uninterrupted_run_drew(harness, resume_at):
    uninterrupted, _, _, _ = harness(0)
    resumed, warmup_draws, megatron_args, optimizer = harness(
        resume_at, optimizer_step=7, consumed_train_samples=123
    )

    assert warmup_draws == 0, "a resumed run must not rerun the synthetic warmup"
    assert resumed == {key: uninterrupted[key] for key in resumed}
    assert sorted(resumed) == [f"real-{it}" for it in range(resume_at, TRAIN_ITERS)]
    # The warmup epilogue would have zeroed both.
    assert megatron_args.consumed_train_samples == 123
    assert optimizer.param_groups[0]["step"] == 7
