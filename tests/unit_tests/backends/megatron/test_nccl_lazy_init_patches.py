###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches import nccl_lazy_init_patches as patch
from primus.core.patches import PatchContext
from primus.core.utils import gpu_arch


class _Options:
    """Stand-in for ``ProcessGroupNCCL.Options`` of PyTorch 2.17."""

    def __init__(self):
        self.lazy_init = False


class _OldOptions:
    """The options of a PyTorch without ``lazy_init``."""

    __slots__ = ("is_high_priority_stream",)


def _create_group(
    ranks=None, timeout=None, backend=None, pg_options=None, use_local_synchronization=False, group_desc=None
):
    return SimpleNamespace(ranks=ranks, backend=backend, pg_options=pg_options, group_desc=group_desc)


def _torch_nccl(monkeypatch, options_cls=_Options, default_backend="nccl", world_size=1):
    monkeypatch.setattr(
        torch.distributed, "ProcessGroupNCCL", SimpleNamespace(Options=options_cls), raising=False
    )
    monkeypatch.setattr(torch.distributed, "get_backend", lambda *a, **k: default_backend)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: world_size)


def _ctx(**params):
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


@pytest.mark.parametrize(
    ("backend", "default_backend", "changed"),
    [
        (None, "nccl", True),
        ("nccl", "gloo", True),
        ("gloo", "nccl", False),
        ("mpi", "nccl", False),
        (None, "gloo", False),
        (None, "fake", False),
    ],
)
def test_only_nccl_groups_get_lazy_init(backend, default_backend, changed):
    options = patch.lazy_pg_options(backend, None, default_backend, _Options)
    assert (options is not None and options.lazy_init is True) == changed


def test_the_callers_options_are_kept():
    given = _Options()
    given.is_high_priority_stream = True
    assert patch.lazy_pg_options(None, given, "nccl", _Options) is given
    assert given.lazy_init is True and given.is_high_priority_stream is True


def test_options_without_lazy_init_are_left_alone():
    assert patch.lazy_pg_options(None, None, "nccl", _OldOptions) is None
    assert patch.lazy_pg_options(None, _OldOptions(), "nccl", _Options) is None


@pytest.mark.parametrize(
    ("option", "gfx1250", "options_cls", "world_size", "lazy"),
    [
        (None, True, _Options, 1, True),
        (None, True, _Options, 4, False),
        (None, False, _Options, 1, False),
        (True, False, _Options, 1, True),
        (True, True, _Options, 4, True),
        (None, True, _OldOptions, 1, False),
        (True, True, _OldOptions, 1, False),
    ],
)
def test_wrapped_create_group(monkeypatch, option, gfx1250, options_cls, world_size, lazy):
    _torch_nccl(monkeypatch, options_cls, world_size=world_size)
    monkeypatch.setattr(gpu_arch, "is_gfx1250", lambda: gfx1250)
    create_group = patch.wrap_create_group(_create_group, option)

    group = create_group([0, 1], group_desc="DATA_PARALLEL_GROUP")
    assert (group.pg_options is not None and group.pg_options.lazy_init is True) == lazy
    assert group.ranks == [0, 1] and group.group_desc == "DATA_PARALLEL_GROUP"

    gloo = create_group([0, 1], backend="gloo", group_desc="DATA_PARALLEL_GROUP_GLOO")
    assert gloo.pg_options is None and gloo.backend == "gloo"
    assert create_group.lazy_state == {"on": lazy, "groups": int(lazy)}


def test_a_gloo_default_group_is_left_alone(monkeypatch):
    _torch_nccl(monkeypatch, default_backend="gloo")
    monkeypatch.setattr(gpu_arch, "is_gfx1250", lambda: True)
    create_group = patch.wrap_create_group(_create_group, None)
    assert create_group([0]).pg_options is None


@pytest.mark.parametrize(("option", "applies"), [(None, True), (True, True), (False, False)])
def test_patch_condition(option, applies):
    assert patch._enabled(_ctx(nccl_lazy_init=option)) is applies
    assert patch._enabled(_ctx()) is True


def test_patch_wraps_megatron_create_group_once(monkeypatch):
    parallel_state = pytest.importorskip("megatron.core.parallel_state")
    monkeypatch.setattr(parallel_state, "create_group", _create_group)
    monkeypatch.setattr(parallel_state, "_primus_applied_patch_keys", set(), raising=False)
    _torch_nccl(monkeypatch)
    monkeypatch.setattr(gpu_arch, "is_gfx1250", lambda: True)

    patch.patch_nccl_lazy_init(_ctx(nccl_lazy_init=None))
    wrapped = parallel_state.create_group
    patch.patch_nccl_lazy_init(_ctx(nccl_lazy_init=None))
    assert parallel_state.create_group is wrapped and wrapped.__wrapped__ is _create_group
    assert parallel_state.create_group([0], group_desc="EXPERT_MODEL_PARALLEL_GROUP").pg_options.lazy_init
