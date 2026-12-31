###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the projection ModelArgs overrides in
primus.backends.torchtitan.model_builder.

The overrides are staged by the projection under
``primus_projection.model_args_overrides`` and reach ``build_model_only`` on a
JobConfig built by ``dict_to_dataclass``, which attaches non-JobConfig sections
as plain dicts. These tests cover that real shape, not just a namespace.
"""

import sys
import types
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from primus.backends.torchtitan.config_utils import dict_to_dataclass
from primus.backends.torchtitan.model_builder import (
    _apply_model_args_overrides,
    _staged_model_args_overrides,
)


@dataclass
class _MoEArgs:
    num_experts: int = 256


@dataclass
class _ModelArgs:
    n_layers: int = 61
    n_dense_layers: int = 3
    moe_args: _MoEArgs = field(default_factory=_MoEArgs)


@dataclass
class _Training:
    steps: int = 10


@dataclass
class _JobConfig:
    training: _Training = field(default_factory=_Training)


@pytest.fixture(autouse=True)
def _stub_torchtitan_logger(monkeypatch):
    """The applied-overrides log line imports TorchTitan's logger; stub it."""
    logging_mod = types.ModuleType("torchtitan.tools.logging")
    logging_mod.logger = SimpleNamespace(info=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "torchtitan", types.ModuleType("torchtitan"))
    monkeypatch.setitem(sys.modules, "torchtitan.tools", types.ModuleType("torchtitan.tools"))
    monkeypatch.setitem(sys.modules, "torchtitan.tools.logging", logging_mod)


def _job_config(staged):
    """A JobConfig shaped exactly as build_job_config_from_namespace builds it."""
    return dict_to_dataclass(
        _JobConfig,
        {"training": {"steps": 5}, "primus_projection": {"model_args_overrides": staged}},
    )


def test_section_is_attached_as_a_dict():
    # The precondition the bug hinged on: unknown sections stay plain dicts.
    jc = _job_config({"n_layers": 2})
    assert isinstance(jc.primus_projection, dict)


def test_overrides_apply_from_dict_shaped_job_config():
    jc = _job_config({"n_layers": 2, "n_dense_layers": 1, "moe_args.num_experts": 8})
    args = _ModelArgs()

    applied = _apply_model_args_overrides(args, jc)

    assert sorted(applied) == ["moe_args.num_experts", "n_dense_layers", "n_layers"]
    assert args.n_layers == 2
    assert args.n_dense_layers == 1
    assert args.moe_args.num_experts == 8


def test_nested_override_sections_are_flattened():
    jc = _job_config({"n_layers": 2, "moe_args": {"num_experts": 16}})
    args = _ModelArgs()

    _apply_model_args_overrides(args, jc)

    assert args.n_layers == 2
    assert args.moe_args.num_experts == 16


def test_namespace_shaped_config_still_works():
    jc = SimpleNamespace(primus_projection=SimpleNamespace(model_args_overrides={"n_layers": 1}))
    args = _ModelArgs()

    assert _apply_model_args_overrides(args, jc) == ["n_layers"]
    assert args.n_layers == 1


def test_attributes_the_flavor_lacks_are_skipped():
    # Llama 4's interleave_moe_layer_step does not exist on DeepSeek's ModelArgs.
    jc = _job_config({"n_layers": 2, "interleave_moe_layer_step": 2})
    args = _ModelArgs()

    assert _apply_model_args_overrides(args, jc) == ["n_layers"]
    assert not hasattr(args, "interleave_moe_layer_step")


def test_no_staged_overrides_is_a_no_op():
    args = _ModelArgs()
    assert _staged_model_args_overrides(SimpleNamespace()) == {}
    assert _apply_model_args_overrides(args, dict_to_dataclass(_JobConfig, {})) == []
    assert args.n_layers == 61
