###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
What EnergonDatasetProvider hands to Energon.

- No EpochizeDataset unless a recipe asks for one: a nonzero
  virtual_epoch_length makes every worker build
  list(range(virtual_epoch_length // num_workers)) before its first sample,
  while the stream repeats either way.
- energon_seed_offset reaches the training WorkerConfig only; validation keeps 0.
- The error handler is set on WorkerConfig (picklable by name), not passed as a
  ``handler`` kwarg that Energon ignores.
- A non-fork run whose Energon could not be made picklable stops before any loader.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("megatron.energon")

import primus.backends.megatron.data.energon_dataset_provider as provider_module  # noqa: E402
from primus.backends.megatron.data.energon_dataset_provider import (  # noqa: E402
    EnergonDatasetProvider,
)
from primus.backends.megatron.patches import energon_fork_patches  # noqa: E402


def _args(**overrides):
    base = dict(
        eval_iters=2,
        micro_batch_size=4,
        global_batch_size=4,
        data_parallel_size=1,
        num_workers=2,
        prefetch_factor=2,
        data_path="unused",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture
def run_provider(monkeypatch):
    """Run create_dataloaders with Energon stubbed; return what it passed to Energon."""
    import megatron.training

    def _run(args):
        calls = {"train": [], "val": [], "worker_configs": []}
        monkeypatch.setattr(megatron.training, "get_args", lambda: args)
        monkeypatch.setattr(EnergonDatasetProvider, "_is_dataloader_rank", lambda self: True)
        monkeypatch.setattr(EnergonDatasetProvider, "_get_data_path", lambda self, args: "/dev/null/dataset")
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_rank", lambda: 0)
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_world_size", lambda: 1)
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_group", lambda: None)
        monkeypatch.setattr(provider_module, "get_eval_num_microbatches", lambda args: 1)

        real_worker_config = provider_module.WorkerConfig

        def _worker_config(**kw):
            config = real_worker_config(**kw)
            calls["worker_configs"].append(config)
            return config

        monkeypatch.setattr(provider_module, "WorkerConfig", _worker_config)

        def _get_train_dataset(*a, **kw):
            calls["train"].append(kw)
            return object()

        def _get_val_datasets(*a, **kw):
            calls["val"].append(kw)
            return [(object(), None)]

        monkeypatch.setattr(provider_module, "get_train_dataset", _get_train_dataset)
        monkeypatch.setattr(provider_module, "get_val_datasets", _get_val_datasets)
        monkeypatch.setattr(provider_module, "get_savable_loader", lambda dataset, **kw: object())
        monkeypatch.setattr(provider_module, "get_loader", lambda dataset, **kw: object())
        monkeypatch.setattr(provider_module, "RepeatDataset", lambda ds, **kw: ds)
        monkeypatch.setattr(provider_module, "LimitDataset", lambda ds, **kw: ds)

        provider = EnergonDatasetProvider(task_encoder_factory=lambda: object())
        provider.create_dataloaders(trainer_config=None, train_val_test_num_samples=[0, 0, 0])
        assert len(calls["train"]) == 1 and len(calls["val"]) == 1
        return calls

    return _run


def test_no_epochize_by_default(run_provider):
    assert run_provider(_args())["train"][0]["virtual_epoch_length"] == 0


def test_an_explicit_virtual_epoch_length_is_passed_through(run_provider):
    assert run_provider(_args(virtual_epoch_length=4096))["train"][0]["virtual_epoch_length"] == 4096


def test_no_ignored_handler_kwarg(run_provider):
    calls = run_provider(_args())
    assert "handler" not in calls["train"][0]
    assert "handler" not in calls["val"][0]


def test_error_handler_is_on_the_worker_config(run_provider):
    from megatron.energon import log_exception

    for config in run_provider(_args())["worker_configs"]:
        assert config.global_error_handler is log_exception


def test_default_seed_offset_is_zero_for_both_worker_configs(run_provider):
    calls = run_provider(_args())
    assert calls["train"][0]["worker_config"].seed_offset == 0
    assert calls["val"][0]["worker_config"].seed_offset == 0


def test_seed_offset_reorders_training_only(run_provider):
    calls = run_provider(_args(energon_seed_offset=4096))
    assert calls["train"][0]["worker_config"].seed_offset == 4096
    assert calls["val"][0]["worker_config"].seed_offset == 0


@pytest.mark.parametrize("mp_context", [None, "fork", "forkserver"])
def test_the_start_method_is_pinned_for_a_fork_free_run(run_provider, monkeypatch, mp_context):
    pinned = []
    monkeypatch.setattr(
        provider_module.multiprocessing, "set_start_method", lambda m, force: pinned.append(m)
    )
    monkeypatch.setattr(provider_module.multiprocessing, "get_start_method", lambda allow_none: None)
    monkeypatch.setattr(energon_fork_patches, "is_energon_picklable", lambda: True)
    run_provider(_args(dataloader_mp_context=mp_context))
    assert pinned == ([] if mp_context in (None, "fork") else [mp_context])


def test_a_refused_no_fork_patch_stops_the_run_before_any_loader(run_provider, monkeypatch):
    """The patch runner swallows the patch's refusal; the provider must not."""

    def refuse():
        raise RuntimeError("installed megatron-energon differs from the pin")

    pinned = []
    monkeypatch.setattr(provider_module, "pin_start_method_for_workers", pinned.append)
    monkeypatch.setattr(energon_fork_patches, "is_energon_picklable", lambda: False)
    monkeypatch.setattr(energon_fork_patches, "install_picklable_energon", refuse)
    with pytest.raises(RuntimeError, match="dataloader_mp_context='forkserver'.*differs from the pin"):
        run_provider(_args(dataloader_mp_context="forkserver"))
    assert pinned == []
