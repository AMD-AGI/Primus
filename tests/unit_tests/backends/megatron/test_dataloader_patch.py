###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
import pickle
from types import SimpleNamespace

import megatron.training as megatron_training
import pytest

from primus.backends.megatron.patches import dataloader_patch


def build_pretraining_data_loader():
    def worker_init_fn(_):
        pass

    return worker_init_fn


@pytest.mark.parametrize("handler, signal", [(False, None), (True, 15)])
def test_megatron_worker_init_fn_becomes_picklable(monkeypatch, handler, signal):
    args = SimpleNamespace(exit_signal_handler=handler, exit_signal=15)
    monkeypatch.setattr(megatron_training, "get_args", lambda: args)
    local = build_pretraining_data_loader()
    with pytest.raises((AttributeError, pickle.PicklingError)):
        pickle.dumps(local)

    replaced = dataloader_patch._picklable_worker_init_fn(local)

    assert isinstance(replaced, functools.partial)
    assert replaced.func is dataloader_patch._megatron_worker_init
    assert replaced.keywords == {"exit_signal": signal}
    pickle.dumps(replaced)


def test_other_worker_init_fns_are_kept():
    def worker_init_fn(_):
        pass

    assert dataloader_patch._picklable_worker_init_fn(worker_init_fn) is worker_init_fn
    assert dataloader_patch._picklable_worker_init_fn(None) is None


@pytest.fixture
def forkserver_init(monkeypatch):
    """DataLoader.__init__ with the patch installed; records the context it passes on."""
    from torch.utils.data import DataLoader

    seen = {}

    def fake_init(self, dataset, batch_size=1, shuffle=None, sampler=None, batch_sampler=None,
                  num_workers=0, collate_fn=None, pin_memory=False, drop_last=False, timeout=0,
                  worker_init_fn=None, multiprocessing_context=None, **kwargs):  # fmt: skip
        seen["context"] = multiprocessing_context

    monkeypatch.setattr(DataLoader, "__init__", fake_init)
    dataloader_patch._install_dataloader_monkeypatch("forkserver")
    return DataLoader, seen


@pytest.mark.parametrize("requested", [None, "fork"])
def test_a_caller_asking_for_fork_gets_the_configured_context(forkserver_init, requested):
    import multiprocessing

    DataLoader, seen = forkserver_init
    DataLoader([], num_workers=2, multiprocessing_context=requested)
    assert seen["context"] == "forkserver"
    DataLoader([], num_workers=2, multiprocessing_context=multiprocessing.get_context("fork"))
    assert seen["context"] == "forkserver"


@pytest.mark.parametrize("requested", ["spawn", "forkserver"])
def test_a_deliberate_non_fork_context_is_kept(forkserver_init, requested):
    DataLoader, seen = forkserver_init
    DataLoader([], num_workers=2, multiprocessing_context=requested)
    assert seen["context"] == requested


def test_no_workers_no_context(forkserver_init):
    DataLoader, seen = forkserver_init
    DataLoader([], num_workers=0, multiprocessing_context="fork")
    assert seen["context"] == "fork"
