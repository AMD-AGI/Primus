###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How the Energon provider sizes validation, and when it refuses to.

The provider wraps validation-dataloader construction in an
``except Exception`` that logs, sets ``eval_iters = 0`` and carries on, so a
check inside that block would turn a refused run into one that evaluates
nothing and exits 0. The guards run ahead of it, and ahead of the rank gate:
a refusal only some ranks raise leaves the rest waiting in a collective.

A validation split that cannot be built degrades to "evaluation disabled" only
for a training run that did not size its evaluation in samples and is not an
MLPerf run; an evaluation-only run, one that set ``eval_budget_samples``, or one
with ``mlperf_mode``, fails.

The last tests build the real validation loaders over a small Energon dataset,
one simulated data-parallel rank at a time, and count which samples an
evaluation actually reads.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

import primus.backends.megatron.data.energon_dataset_provider as provider_module
from primus.backends.megatron.training.eval_budget import EvalCoverageError

DATA_PARALLEL_SIZE = 2


def _args(**overrides):
    base = dict(
        skip_train=True,
        eval_iters=3,
        eval_budget_samples=None,
        micro_batch_size=4,
        global_batch_size=8,
        eval_micro_batch_size=None,
        eval_global_batch_size=None,
        data_parallel_size=DATA_PARALLEL_SIZE,
        val_num_workers=0,
        num_workers=4,
        prefetch_factor=2,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture
def stub_provider(monkeypatch):
    """Rank plumbing for create_dataloaders; the budget handling is the real code."""
    import megatron.training

    def install(args, rank=0, dataloader_rank=True):
        monkeypatch.setattr(megatron.training, "get_args", lambda: args)
        monkeypatch.setattr(
            provider_module.EnergonDatasetProvider, "_is_dataloader_rank", lambda self: dataloader_rank
        )
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_rank", lambda: rank)
        monkeypatch.setattr(
            provider_module.parallel_state, "get_data_parallel_world_size", lambda: DATA_PARALLEL_SIZE
        )
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_group", lambda: None)

    return install


@pytest.fixture
def recording_energon(monkeypatch, stub_provider):
    """Stub the Energon entry points and record what the provider asks for."""
    calls = {"val": [], "limit": []}

    def get_val_datasets(path, **kwargs):
        calls["val"].append(kwargs)
        return [("val_ds", None)]

    def limit_dataset(dataset, *, length, worker_config, reset_after_epoch):
        calls["limit"].append((length, worker_config.num_workers))
        return dataset

    monkeypatch.setattr(provider_module, "get_val_datasets", get_val_datasets)
    monkeypatch.setattr(provider_module, "RepeatDataset", lambda dataset, worker_config: dataset)
    monkeypatch.setattr(provider_module, "LimitDataset", limit_dataset)
    monkeypatch.setattr(provider_module, "get_loader", lambda dataset, **kwargs: [dataset])
    monkeypatch.setattr(
        provider_module.EnergonDatasetProvider, "_get_data_path", lambda self, args: "dataset"
    )

    def build(args, dataloader_rank=True):
        stub_provider(args, dataloader_rank=dataloader_rank)
        provider = provider_module.EnergonDatasetProvider(task_encoder_factory=object)
        return provider.create_dataloaders(trainer_config=None, train_val_test_num_samples=[0, 0, 0])

    build.calls = calls
    return build


@pytest.fixture
def stub_training_loader(monkeypatch):
    """The training side of create_dataloaders, for tests that run it with skip_train off."""
    monkeypatch.setattr(provider_module, "get_train_dataset", lambda *args, **kwargs: "train_ds")
    monkeypatch.setattr(provider_module, "get_savable_loader", lambda dataset, **kwargs: dataset)
    monkeypatch.setattr(provider_module, "MegatronDataloaderWrapper", lambda loader, **kwargs: loader)


def _no_validation_split(*args, **kwargs):
    raise RuntimeError("no val split")


class TestValidationSizing:
    def test_sized_from_the_evaluation_batch_shape(self, recording_energon):
        """The evaluation shape differs from the training one: 4 microbatches of 2 per rank."""
        args = _args(eval_micro_batch_size=2, eval_global_batch_size=16)

        recording_energon(args)

        assert recording_energon.calls["val"][0]["batch_size"] == 2
        assert recording_energon.calls["limit"] == [(3 * 4, 0)]

    def test_validation_workers_default_to_zero_not_to_training_workers(self, recording_energon):
        recording_energon(_args(num_workers=4))

        assert recording_energon.calls["val"][0]["worker_config"].num_workers == 0

    def test_skip_train_builds_no_training_loader(self, recording_energon):
        train, valid, _ = recording_energon(_args(skip_train=True))

        assert train is None
        assert valid is not None

    def test_skip_train_does_not_require_a_dataloader_restore(self, recording_energon):
        """The restore key concerns a training loader that is never built here."""
        args = _args(skip_train=True, require_dataloader_restore=True, dataloader_save=None)

        train, valid, _ = recording_energon(args)

        assert train is None
        assert valid is not None

    def test_a_training_run_still_requires_dataloader_save_for_the_restore_key(
        self, recording_energon, stub_training_loader
    ):
        args = _args(skip_train=False, require_dataloader_restore=True, dataloader_save=None)

        with pytest.raises(RuntimeError, match="needs dataloader_save"):
            recording_energon(args)


class TestGuardsRunAheadOfTheSwallow:
    def test_a_worker_count_that_under_reads_is_refused_before_construction(self, recording_energon):
        args = _args(val_num_workers=2)

        with pytest.raises(EvalCoverageError, match="silently read fewer"):
            recording_energon(args)

        assert recording_energon.calls["val"] == []
        assert args.eval_iters == 3

    def test_an_unapplied_eval_budget_samples_is_refused_before_construction(self, recording_energon):
        args = _args(eval_budget_samples=48, eval_iters=32)

        with pytest.raises(EvalCoverageError, match="did not take effect"):
            recording_energon(args)

        assert recording_energon.calls["val"] == []

    def test_an_mlperf_run_on_injected_timesteps_is_refused_before_construction(self, recording_energon):
        args = _args(mlperf_mode=True, eval_timestep_source="equidistant")

        with pytest.raises(EvalCoverageError, match="eval_timestep_source is 'equidistant'"):
            recording_energon(args)

        assert recording_energon.calls["val"] == []
        # Zeroing the budget is what the handler around construction does, and it is
        # what would turn this refusal into a run that evaluates nothing and exits 0.
        assert args.eval_iters == 3

    def test_an_mlperf_run_on_dataset_timesteps_proceeds_to_construction(self, recording_energon):
        _, valid, _ = recording_energon(_args(mlperf_mode=True, eval_timestep_source="dataset"))

        assert len(recording_energon.calls["val"]) == 1
        assert valid is not None

    def test_a_construction_failure_is_still_swallowed(
        self, recording_energon, stub_training_loader, monkeypatch
    ):
        """A dataset with no validation split degrades rather than aborts, as before."""
        monkeypatch.setattr(provider_module, "get_val_datasets", _no_validation_split)
        args = _args(skip_train=False)

        _, valid, _ = recording_energon(args)

        assert valid is None
        assert args.eval_iters == 0

    def test_an_evaluation_only_run_fails_on_a_broken_validation_split(self, recording_energon, monkeypatch):
        """Nothing else would run, so disabling evaluation would end a successful run that did nothing."""
        monkeypatch.setattr(provider_module, "get_val_datasets", _no_validation_split)
        args = _args(skip_train=True)

        with pytest.raises(RuntimeError, match="no val split"):
            recording_energon(args)

        assert args.eval_iters == 3

    def test_a_run_that_sizes_its_evaluation_in_samples_fails_on_a_broken_validation_split(
        self, recording_energon, stub_training_loader, monkeypatch
    ):
        monkeypatch.setattr(provider_module, "get_val_datasets", _no_validation_split)
        args = _args(skip_train=False, eval_budget_samples=24, eval_iters=3)

        with pytest.raises(RuntimeError, match="no val split"):
            recording_energon(args)

        assert args.eval_iters == 3

    def test_an_mlperf_run_fails_on_a_broken_validation_split(
        self, recording_energon, stub_training_loader, monkeypatch
    ):
        """Turning evaluation off would leave the run with no evaluation and so no run_stop."""
        monkeypatch.setattr(provider_module, "get_val_datasets", _no_validation_split)
        args = _args(skip_train=False, eval_iters=3, mlperf_mode=True, eval_timestep_source="dataset")

        with pytest.raises(RuntimeError, match="no val split"):
            recording_energon(args)

        assert args.eval_iters == 3


class TestGuardsRunOnEveryRank:
    """Ranks that build no dataloader still refuse a bad shape.

    Only the first tensor-parallel rank of the first and last pipeline stage
    builds loaders. A guard behind that gate would stop those ranks alone and
    leave the others in the next collective until it times out.
    """

    def test_a_rank_without_a_dataloader_refuses_a_worker_count_that_under_reads(self, recording_energon):
        with pytest.raises(EvalCoverageError, match="silently read fewer"):
            recording_energon(_args(val_num_workers=2), dataloader_rank=False)

    def test_a_rank_without_a_dataloader_refuses_an_unapplied_eval_budget_samples(self, recording_energon):
        with pytest.raises(EvalCoverageError, match="did not take effect"):
            recording_energon(_args(eval_budget_samples=48, eval_iters=32), dataloader_rank=False)

    def test_a_rank_without_a_dataloader_names_an_indivisible_budget(self, recording_energon):
        args = _args(eval_budget_samples=50, eval_iters=32)

        with pytest.raises(EvalCoverageError, match="not divisible by eval_global_batch_size"):
            recording_energon(args, dataloader_rank=False)

    def test_a_rank_without_a_dataloader_refuses_injected_mlperf_timesteps(self, recording_energon):
        args = _args(mlperf_mode=True, eval_timestep_source="equidistant")

        with pytest.raises(EvalCoverageError, match="eval_timestep_source is 'equidistant'"):
            recording_energon(args, dataloader_rank=False)

    def test_a_rank_without_a_dataloader_returns_nothing_for_a_valid_shape(self, recording_energon):
        assert recording_energon(_args(val_num_workers=1), dataloader_rank=False) == (None, None, None)
        assert recording_energon.calls["val"] == []

    def test_the_worker_check_is_skipped_when_evaluation_is_off(self, recording_energon):
        """No loader is built with eval_iters 0, so val_num_workers decides nothing."""
        _, valid, _ = recording_energon(_args(eval_iters=0, val_num_workers=2))

        assert valid is None

    def test_the_timestep_check_is_skipped_when_evaluation_is_off(self, recording_energon):
        """With no evaluation there is no validation timestep to inject."""
        args = _args(eval_iters=0, mlperf_mode=True, eval_timestep_source="equidistant")

        _, valid, _ = recording_energon(args)

        assert valid is None


# ---------------------------------------------------------------------------
# Real Energon loaders: which samples does an evaluation read?
# ---------------------------------------------------------------------------

VAL_SAMPLES = 24  # 3 iterations x 2 ranks x 1 microbatch x 4


# Run in a fresh interpreter (see ``energon_dataset``): argv is the dataset root, then the shard names.
_PREPARE_INDEX = """\
import sys

from megatron.energon import BaseWebdatasetFactory

BaseWebdatasetFactory.prepare_dataset(
    parent_path=sys.argv[1],
    paths=sys.argv[2:],
    split_parts_patterns=[("train", "val_0.tar"), ("val", "val_.*\\\\.tar")],
    workers=1,
)
"""


@pytest.fixture(scope="module")
def energon_dataset(tmp_path_factory):
    """A validation split of 24 text samples over three shards.

    The index is built in a fresh interpreter: ``prepare_dataset`` forks a worker even with ``workers=1`` and
    waits for it without a timeout, and forking the pytest process after earlier tests started threads can
    deadlock that worker.
    """
    webdataset = pytest.importorskip("webdataset")
    energon = pytest.importorskip("megatron.energon")
    # Energon checks isinstance(dataset, SavableDataset) against the copy it was imported with. A
    # second copy, left by a test that dropped megatron.energon from sys.modules, makes it iterate the
    # dataset while building a wrapper and then fail on an empty one.
    assert energon.RepeatDataset is provider_module.RepeatDataset, (
        "megatron.energon was imported again after the provider bound it; "
        "an earlier test dropped it from sys.modules without putting it back"
    )

    root = tmp_path_factory.mktemp("energon_val")
    shards = []
    for shard, count in enumerate([9, 8, 7]):
        name = f"val_{shard}.tar"
        with webdataset.TarWriter(str(root / name)) as writer:
            for index in range(count):
                writer.write({"__key__": f"v{shard}_{index:02d}", "txt": f"sample {shard} {index}"})
        shards.append(name)
    # The child resolves the packages this session does, including the Megatron-LM path the conftest adds.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    result = subprocess.run(
        [sys.executable, "-c", _PREPARE_INDEX, str(root), *shards],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, f"Energon index build failed:\n{result.stdout}\n{result.stderr}"
    (root / ".nv-meta" / "dataset.yaml").write_text(
        "__module__: megatron.energon\n"
        "__class__: StandardWebdatasetFactory\n"
        "sample_type:\n"
        "  __module__: megatron.energon\n"
        "  __class__: TextSample\n"
        "field_map:\n"
        "  text: txt\n"
    )
    return root


def _keys_read(energon_dataset, stub_provider, args):
    """Run one evaluation's worth of batches on every simulated rank."""
    from megatron.energon import DefaultTaskEncoder

    args.data_path = str(energon_dataset)
    keys = []
    for rank in range(DATA_PARALLEL_SIZE):
        stub_provider(args, rank=rank)
        provider = provider_module.EnergonDatasetProvider(task_encoder_factory=DefaultTaskEncoder)
        _, valid, _ = provider.create_dataloaders(trainer_config=None, train_val_test_num_samples=[0, 0, 0])
        loader = valid[0]
        for _ in range(args.eval_iters * 1):
            keys.extend(next(loader).__key__)
    return keys


def test_default_worker_count_reads_every_validation_sample(energon_dataset, stub_provider):
    args = _args(eval_budget_samples=VAL_SAMPLES, eval_iters=3)

    keys = _keys_read(energon_dataset, stub_provider, args)

    assert len(keys) == VAL_SAMPLES
    assert len(set(keys)) == VAL_SAMPLES


def test_the_guarded_worker_count_really_under_reads(
    energon_dataset, stub_provider, monkeypatch, forkserver_workers
):
    """Why the provider refuses val_num_workers=2 here.

    With the guard bypassed every rank still yields eval_iters batches, so the
    loop runs to completion, but short batches leave part of the split unread.
    The evaluator's observed-sample check is the second line of defence.
    """
    monkeypatch.setattr(provider_module, "assert_val_worker_divisibility", lambda args: None)
    args = _args(eval_budget_samples=VAL_SAMPLES, eval_iters=3, val_num_workers=2)

    keys = _keys_read(energon_dataset, stub_provider, args)

    assert len(set(keys)) < VAL_SAMPLES
