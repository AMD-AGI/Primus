###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the first real step sees after the MLPerf warmup hook has run its synthetic steps.

The warmup runs the full ``train_step`` on synthetic data and then undoes it. These tests drive
the installed hook with a fake ``train_step`` that behaves like Megatron's where it matters
here (the optimizer step reads the learning rate in the param groups, then the scheduler
advances; every step is a batch for the DDP bucket groups) and check the state the first
real step starts from. Everything runs on the CPU, without a GPU. The tests fake Megatron, except the
ones that import its real DDP and FSDP wrapper classes to pin how they relate.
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


class _FakeDdp(torch.nn.Module):
    """Stands in for ``megatron.core.distributed.DistributedDataParallel``, the chunk class with bucket groups."""


class _FsdpStyleChunk(torch.nn.Module):
    """A Megatron-FSDP / torch-FSDP2 chunk: a wrapper that is not a DDP and has no bucket groups."""

    def __init__(self):
        super().__init__()
        self.module = torch.nn.Linear(2, 2)

    def start_grad_sync(self, *unused):
        pass


def _install_fake_ddp_class(monkeypatch):
    """Fake ``megatron.core.distributed`` exposing ``_FakeDdp`` as the DDP class the reset checks against."""
    core = types.ModuleType("megatron.core")
    distributed = types.ModuleType("megatron.core.distributed")
    distributed.DistributedDataParallel = _FakeDdp
    core.distributed = distributed
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.distributed", distributed)


@pytest.fixture
def fake_ddp_class(monkeypatch):
    _install_fake_ddp_class(monkeypatch)


def _install_fake_megatron(monkeypatch, train_step):
    """Fake ``megatron.training`` with the ``train_step`` the hook wraps and a ``get_args``."""
    _install_fake_ddp_class(monkeypatch)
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

    def __init__(self, optimizer, init_lr=0.0):
        self.optimizer = optimizer
        self.init_lr = init_lr
        self.num_steps = 0
        self.step(0)  # as the real scheduler's constructor does

    def get_lr(self):
        return self.init_lr + (PEAK_LR - self.init_lr) * min(
            1.0, self.num_steps / (WARMUP_ITERS * SAMPLES_PER_STEP)
        )

    def step(self, increment):
        self.num_steps += increment
        for group in self.optimizer.param_groups:
            group["lr"] = self.get_lr()
            group["weight_decay"] = 0.1


class _Optimizer:
    """A Megatron optimizer wrapper: the torch optimizer sits in ``.optimizer``."""

    def __init__(self):
        self.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.0, weight_decay=0.1)

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def zero_grad(self, set_to_none=True):
        pass


class _BucketGroup:
    """The attributes of Megatron's ``_ParamAndGradBucketGroup`` the calibration lives in."""

    def __init__(self):
        self.is_first_batch = True
        self.golden_per_param_grad_ready_counts = {}
        self.per_param_grad_ready_counts = {}
        self.grad_reduce_handle = None
        self.waited = 0

    def wait(self):
        self.waited += 1


class _Model(_FakeDdp):
    def __init__(self, groups):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.bucket_groups = groups
        self.expert_parallel_bucket_groups = []


LOG = []


def _run_hook(monkeypatch, groups=(), model=None, init_lr=0.0):
    """Run the hook through its warmup and the first real step; return what each step saw.

    Without ``groups`` or ``model`` the chunk is FSDP-style: a DDP chunk without bucket groups is an error.
    ``init_lr`` is the schedule's lr at step zero (the nemo-aligned warmup starts above zero).
    """
    optimizer = _Optimizer()
    scheduler = _LinearWarmupScheduler(optimizer.optimizer, init_lr)
    if model is None:
        model = _Model(list(groups)) if groups else _FsdpStyleChunk()
    seen = []

    def inner_train_step(forward_step_func, data_iterator, model, optimizer, sched, config, fwdbwd, **kw):
        group = optimizer.optimizer.param_groups[0]
        seen.append(
            {
                "data": "real" if data_iterator == "real" else "synthetic",
                "lr": group["lr"],
                "weight_decay": group["weight_decay"],
                "scheduler_num_steps": scheduler.num_steps,  # the real scheduler's, wherever the step's goes
                "scheduler": sched,
                "bucket_state": [
                    (g.is_first_batch, dict(g.golden_per_param_grad_ready_counts)) for g in groups
                ],
            }
        )
        # the step was a batch: it calibrates the counts, and its reduce-scatter is in flight
        for g in groups:
            g.is_first_batch = False
            g.golden_per_param_grad_ready_counts = {"p": 2}
            g.grad_reduce_handle = g if data_iterator != "real" else None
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
    # the first real step must start from where an unwarmed run would: step 0
    assert seen[2]["lr"] == seen[0]["lr"] == 0.0
    # the real step then advanced the scheduler from step zero (the warmup never moved the count)
    assert scheduler.num_steps == SAMPLES_PER_STEP
    assert optimizer.optimizer.param_groups[0]["lr"] == PEAK_LR * 1 / WARMUP_ITERS


def test_warmup_steps_keep_weight_decay_zero_and_the_pre_warmup_lr(monkeypatch):
    """Megatron's train_step ends with ``opt_param_scheduler.step``, which writes the schedule's lr and
    weight decay into every param group. Were that the real scheduler, decoupled weight decay would act
    from warmup step 2 on, and an optimizer whose master params ``reload_model_params`` does not restore
    (the precision-aware one) would keep it. The schedule starts at a nonzero lr, as the nemo-aligned
    warmup does, so that "lr unchanged" differs from "lr forced to zero"."""
    init_lr = 0.05  # not the schedule's weight decay (0.1), so a swap of the two is seen
    _, seen, _, _, _ = _run_hook(monkeypatch, init_lr=init_lr)

    warmup, real = seen[:2], seen[2]
    assert [s["data"] for s in warmup] == ["synthetic", "synthetic"]
    assert [s["weight_decay"] for s in warmup] == [0.0, 0.0]
    # lr is not neutered; it must stay where it was before the warmup (the scheduler's value at step 0)
    assert [s["lr"] for s in warmup] == [init_lr, init_lr]
    # the first real step then runs at that lr and with the schedule's weight decay, as an unwarmed run does
    assert real["lr"] == init_lr
    assert real["weight_decay"] == 0.1
    assert real["lr"] != real["weight_decay"]


def test_the_warmup_steps_do_not_advance_the_scheduler(monkeypatch):
    """NeMo's warmup never steps the scheduler; only the first real step does."""
    _, seen, scheduler, _, _ = _run_hook(monkeypatch)

    assert [s["scheduler_num_steps"] for s in seen] == [0, 0, 0]
    assert scheduler.num_steps == SAMPLES_PER_STEP


def test_every_warmup_step_gets_the_same_noop_scheduler_and_the_real_step_the_real_one(monkeypatch):
    _, seen, scheduler, _, _ = _run_hook(monkeypatch)

    assert isinstance(seen[0]["scheduler"], wp._NoopScheduler)
    assert seen[0]["scheduler"] is seen[1]["scheduler"]
    assert seen[2]["scheduler"] is scheduler


def test_the_noop_scheduler_takes_any_step_call_and_refuses_any_other_access():
    noop = wp._NoopScheduler()
    assert noop.step(8) is None
    assert noop.step() is None
    assert noop.step(8, 1, increment=2) is None
    for name in ("num_steps", "get_lr", "optimizer"):
        with pytest.raises(AttributeError):
            getattr(noop, name)


def test_the_reset_log_line_reports_the_lr_the_first_real_step_runs_at(monkeypatch):
    """Megatron's own log shows the next step's lr, so the hook's line is the only place this shows."""
    _, seen, _, _, _ = _run_hook(monkeypatch)

    line = next(entry for entry in LOG if entry.startswith("Reset consumed_train_samples"))
    assert seen[2]["lr"] == 0.0
    assert "lr_scheduler.num_steps=0" in line and "param_group_lr=[0.0]" in line


def test_the_logged_lrs_list_each_distinct_group_value_in_order():
    """A decoupled lr gives some groups their own lr; groups that share one are listed once."""
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
    sgd = torch.optim.SGD(
        [
            {"params": [params[0]], "lr": 0.25},
            {"params": [params[1]], "lr": 0.5},
            {"params": [params[2]], "lr": 0.25},
        ]
    )
    optimizer = SimpleNamespace(optimizer=sgd, param_groups=sgd.param_groups)
    assert wp._param_group_lrs(optimizer) == [0.25, 0.5]
    assert wp._param_group_lrs(sgd) == [0.25, 0.5]  # a bare torch optimizer, as in FSDP2


def test_the_logged_lrs_of_a_chained_optimizer_come_from_the_aggregated_param_groups():
    """Megatron's ChainedOptimizer asserts on ``.optimizer`` once it holds more than one member."""

    class _Chained:
        param_groups = [{"lr": 0.5}, {"lr": 0.25}]

        @property
        def optimizer(self):
            raise AssertionError("ChainedOptimizer has more than one optimizer when accessing self.optimizer")

    assert wp._param_group_lrs(_Chained()) == [0.5, 0.25]


def test_first_real_step_calibrates_the_grad_ready_counts_afresh(monkeypatch):
    groups = [_BucketGroup(), _BucketGroup()]
    _, seen, _, _, _ = _run_hook(monkeypatch, groups)

    real_step = seen[-1]
    assert real_step["data"] == "real"
    # the real step starts every bucket group as an unwarmed run would: uncalibrated, nothing in flight
    assert real_step["bucket_state"] == [(True, {}), (True, {})]
    assert all(g.waited == 1 for g in groups)  # the warmup's outstanding reduce-scatter was drained, once
    assert all(g.grad_reduce_handle is None for g in groups)


def test_the_hook_resets_the_calibration_once_after_the_warmup_and_tolerates_models_without_groups(
    monkeypatch,
):
    """A model that is not DDP-wrapped has no bucket groups; the hook still calls the reset, once."""
    calls = []
    real_reset = wp._reset_ddp_grad_ready_calibration
    monkeypatch.setattr(
        wp,
        "_reset_ddp_grad_ready_calibration",
        lambda models: calls.append(list(models)) or real_reset(models),
    )

    result, seen, _, _, _ = _run_hook(monkeypatch, model=torch.nn.Linear(2, 2))

    assert result == "result" and [s["data"] for s in seen] == ["synthetic", "synthetic", "real"]
    assert len(calls) == 1 and len(calls[0]) == 1 and isinstance(calls[0][0], torch.nn.Linear)


def test_the_hook_refuses_a_ddp_chunk_whose_bucket_groups_it_cannot_find(monkeypatch):
    """A renamed container must stop the run, not leave the warmup's calibration behind."""
    chunk = _Model([])
    del chunk.bucket_groups, chunk.expert_parallel_bucket_groups
    with pytest.raises(RuntimeError, match="trainable parameters but has no bucket groups"):
        _run_hook(monkeypatch, model=chunk)


def test_the_hook_runs_with_an_fsdp_style_chunk_that_has_no_bucket_groups(monkeypatch):
    result, seen, _, _, _ = _run_hook(monkeypatch, model=_FsdpStyleChunk())
    assert result == "result" and [s["data"] for s in seen] == ["synthetic", "synthetic", "real"]


class TestResetDdpGradReadyCalibration:
    def test_resets_dense_and_expert_groups_and_counts_them(self):
        dense, expert = _BucketGroup(), _BucketGroup()
        for g in (dense, expert):
            g.is_first_batch = False
            g.golden_per_param_grad_ready_counts = {"p": 3}
            g.per_param_grad_ready_counts = {"p": 1}
        model = _Model([dense])
        model.expert_parallel_bucket_groups = [expert]

        assert wp._reset_ddp_grad_ready_calibration([model]) == 2
        for g in (dense, expert):
            assert g.is_first_batch is True
            assert g.golden_per_param_grad_ready_counts == {} and g.per_param_grad_ready_counts == {}

    def test_drains_an_outstanding_collective_before_resetting(self):
        group = _BucketGroup()
        group.grad_reduce_handle = group
        wp._reset_ddp_grad_ready_calibration([_Model([group])])
        assert group.waited == 1 and group.grad_reduce_handle is None

    @pytest.mark.usefixtures("fake_ddp_class")
    def test_models_that_are_not_ddp_wrapped_are_left_alone(self):
        assert wp._reset_ddp_grad_ready_calibration([torch.nn.Linear(2, 2)]) == 0

    @pytest.mark.parametrize("attribute", ["bucket_groups", "expert_parallel_bucket_groups"])
    @pytest.mark.parametrize(
        "missing", ["is_first_batch", "golden_per_param_grad_ready_counts", "per_param_grad_ready_counts"]
    )
    def test_a_group_without_the_calibration_state_is_an_error_not_a_skip(self, attribute, missing):
        """A renamed attribute must not turn the reset into a silent no-op."""
        group = _BucketGroup()
        delattr(group, missing)
        model = _Model([])
        setattr(model, attribute, [group])
        with pytest.raises(RuntimeError, match=missing):
            wp._reset_ddp_grad_ready_calibration([model])

    @pytest.mark.usefixtures("fake_ddp_class")
    @pytest.mark.parametrize("renamed", [True, False], ids=["containers missing", "containers empty"])
    def test_a_ddp_chunk_without_any_bucket_groups_is_an_error_not_a_skip(self, renamed):
        """If Megatron renamed the containers, ``getattr`` finds nothing and the reset would do nothing."""
        chunk = _Model([])
        if renamed:
            del chunk.bucket_groups, chunk.expert_parallel_bucket_groups
        with pytest.raises(RuntimeError, match="trainable parameters but has no bucket groups") as err:
            wp._reset_ddp_grad_ready_calibration([chunk])
        assert "_Model" in str(err.value) and "calibration" in str(err.value)

    @pytest.mark.usefixtures("fake_ddp_class")
    @pytest.mark.parametrize("renamed", [True, False], ids=["containers missing", "containers empty"])
    def test_a_ddp_chunk_with_only_frozen_parameters_has_nothing_to_reset(self, renamed):
        """Megatron's DDP builds no buffers for parameters without requires_grad, so no groups is expected."""
        chunk = _Model([]).requires_grad_(False)
        if renamed:
            del chunk.bucket_groups, chunk.expert_parallel_bucket_groups
        assert wp._reset_ddp_grad_ready_calibration([chunk]) == 0

    @pytest.mark.usefixtures("fake_ddp_class")
    def test_a_ddp_chunk_with_one_trainable_parameter_among_frozen_ones_is_still_an_error(self):
        chunk = _Model([])
        chunk.linear.weight.requires_grad_(False)  # the bias still trains
        with pytest.raises(RuntimeError, match="trainable parameters but has no bucket groups"):
            wp._reset_ddp_grad_ready_calibration([chunk])

    @pytest.mark.usefixtures("fake_ddp_class")
    def test_a_ddp_chunk_among_chunks_with_groups_is_still_an_error(self):
        with pytest.raises(RuntimeError, match="no bucket groups"):
            wp._reset_ddp_grad_ready_calibration([_Model([_BucketGroup()]), _Model([])])

    @pytest.mark.usefixtures("fake_ddp_class")
    def test_a_ddp_chunk_with_only_one_kind_of_group_is_fine(self):
        """Dense and expert-parallel groups count together: either one is enough."""
        dense_only = _Model([_BucketGroup()])
        del dense_only.expert_parallel_bucket_groups
        expert_only = _Model([])
        expert_only.expert_parallel_bucket_groups = [_BucketGroup()]
        assert wp._reset_ddp_grad_ready_calibration([dense_only, expert_only]) == 2

    @pytest.mark.usefixtures("fake_ddp_class")
    def test_an_fsdp_style_chunk_without_bucket_groups_is_left_alone(self):
        group = _BucketGroup()
        assert wp._reset_ddp_grad_ready_calibration([_FsdpStyleChunk(), _Model([group])]) == 1
        assert wp._reset_ddp_grad_ready_calibration([_FsdpStyleChunk()]) == 0

    def test_megatron_fsdp_wrappers_are_not_ddp_subclasses(self):
        """The reason the class check tells them apart: neither FSDP wrapper derives from the DDP class."""
        from megatron.core.distributed import (
            DistributedDataParallel,
            FullyShardedDataParallel,
            TorchFullyShardedDataParallel,
        )

        from primus.backends.megatron.core.distributed.torch_fully_sharded_data_parallel import (
            PrimusTorchFullyShardedDataParallel,
        )

        assert not issubclass(FullyShardedDataParallel, DistributedDataParallel)
        assert not issubclass(TorchFullyShardedDataParallel, DistributedDataParallel)
        # the class a Primus FSDP2 run hands the hook (torch_fsdp2_patches installs it as torch_FSDP)
        assert not issubclass(PrimusTorchFullyShardedDataParallel, DistributedDataParallel)
        assert wp._is_megatron_ddp(object.__new__(DistributedDataParallel)) is True

    def test_a_real_ddp_chunk_with_only_frozen_parameters_builds_no_groups_and_is_left_alone(self):
        """The pinned DDP skips parameters without requires_grad, so such a chunk has empty containers."""
        from megatron.core.distributed import DistributedDataParallel
        from megatron.core.distributed.param_and_grad_buffer import partition_buckets

        chunk = object.__new__(DistributedDataParallel)  # the constructor needs process groups
        torch.nn.Module.__init__(chunk)
        chunk.module = torch.nn.Linear(2, 2).requires_grad_(False)
        chunk.bucket_groups = partition_buckets([])  # what its constructor builds for no buffers
        chunk.expert_parallel_bucket_groups = partition_buckets([])
        assert wp._reset_ddp_grad_ready_calibration([chunk]) == 0

        chunk.module.requires_grad_(True)
        with pytest.raises(RuntimeError, match="trainable parameters but has no bucket groups"):
            wp._reset_ddp_grad_ready_calibration([chunk])

    def test_the_drain_also_clears_param_gather_dispatched(self):
        """As finish_grad_sync does when it waits the handle."""
        group = _BucketGroup()
        group.grad_reduce_handle = group
        group.param_gather_dispatched = True
        wp._reset_ddp_grad_ready_calibration([_Model([group])])
        assert group.param_gather_dispatched is False
