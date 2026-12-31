###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import inspect
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches import nccl_low_traffic_groups_patches as patch
from primus.core.patches import PatchContext

_LOW = ("INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP", "TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP")


class _Options:
    """Stand-in for ``ProcessGroupNCCL.Options``: a ``config`` with ``max_ctas``."""

    def __init__(self):
        self.config = SimpleNamespace(max_ctas=-1)
        self.lazy_init = False


def _create_group(
    ranks=None, timeout=None, backend=None, pg_options=None, use_local_synchronization=False, group_desc=None
):
    return SimpleNamespace(ranks=ranks, backend=backend, pg_options=pg_options, group_desc=group_desc)


@pytest.fixture
def nccl(monkeypatch):
    monkeypatch.setattr(
        torch.distributed, "ProcessGroupNCCL", SimpleNamespace(Options=_Options), raising=False
    )
    monkeypatch.setattr(torch.distributed, "get_backend", lambda *a, **k: "nccl")


def test_listed_groups_get_the_cap(nccl):
    create = patch.wrap_create_group(_create_group, _LOW, 2)
    g = create([0, 1, 2, 3], group_desc="INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP")
    assert g.pg_options.config.max_ctas == 2
    assert create.low_traffic_state["groups"] == ["INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP"]


def test_other_groups_and_backends_are_left_alone(nccl):
    create = patch.wrap_create_group(_create_group, _LOW, 2)
    assert create([0, 1, 2, 3], group_desc="DATA_PARALLEL_GROUP_WITH_CP").pg_options is None
    assert create([0, 1], backend="gloo", group_desc=_LOW[0]).pg_options is None
    assert create([0, 1]).pg_options is None


def test_the_callers_options_are_kept(nccl):
    create = patch.wrap_create_group(_create_group, _LOW, 4)
    opts = _Options()
    opts.lazy_init = True
    g = create([0, 1], None, None, opts, False, _LOW[1])
    assert g.pg_options is opts and opts.lazy_init and opts.config.max_ctas == 4


def test_options_without_a_config_are_left_alone():
    assert patch.capped_pg_options("nccl", SimpleNamespace(), "nccl", _Options, 2) is None


def test_the_wrapper_keeps_the_signature(nccl):
    # other create_group wrappers (nccl_lazy_init) bind against it
    create = patch.wrap_create_group(_create_group, _LOW, 2)
    assert inspect.signature(create) == inspect.signature(_create_group)


def test_patch_wraps_megatron_create_group_once(monkeypatch, nccl):
    parallel_state = pytest.importorskip("megatron.core.parallel_state")
    monkeypatch.setattr(parallel_state, "create_group", _create_group)
    monkeypatch.setattr(parallel_state, "_primus_applied_patch_keys", set(), raising=False)
    params = SimpleNamespace(nccl_low_traffic_groups=list(_LOW), nccl_low_traffic_max_ctas=2)
    ctx = PatchContext(
        backend="megatron", phase="before_train", extra={"module_config": SimpleNamespace(params=params)}
    )
    patch.patch_nccl_low_traffic_groups(ctx)
    wrapped = parallel_state.create_group
    patch.patch_nccl_low_traffic_groups(ctx)
    assert parallel_state.create_group is wrapped and wrapped.__wrapped__ is _create_group
    assert parallel_state.create_group([0], group_desc=_LOW[0]).pg_options.config.max_ctas == 2
