###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The perf policy's ``has_wrap_units`` fact comes from the model class: ``PrimusDiffusionModel`` defines a
``fsdp_wrap_units`` that raises ``NotImplementedError``, so every registered model "has" the attribute, and only a class that
overrides it has wrap units (CPU)."""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, registry  # noqa: E402
from primus.backends.diffusion.diffusers.interface import (  # noqa: E402
    PrimusDiffusionModel,
)
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer  # noqa: E402


class _WithoutUnits(PrimusDiffusionModel, torch.nn.Module):
    """A model that did not implement ``fsdp_wrap_units`` (the interface marks it required)."""


class _WithUnits(PrimusDiffusionModel, torch.nn.Module):
    def fsdp_wrap_units(self):
        return []


def _resolve(fresh_options, monkeypatch, model_cls):
    """``DiffusersTrainer._resolve_perf_policy`` for a two-process FSDP run of ``model_cls`` under ``performance``."""
    components.load_all()
    fresh_options.load({"primus_diffusion_perf": {"policy": "performance"}})
    fresh_options.validate()
    pp.validate()
    monkeypatch.setitem(os.environ, "WORLD_SIZE", "2")
    monkeypatch.setattr(registry, "get_by_name", lambda name: SimpleNamespace(primus_cls=model_cls))
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)  # skip the Primus runtime constructor
    args = SimpleNamespace(model={"name": "toy"}, sections={"parallelism": {}})
    return trainer._resolve_perf_policy(args)


def test_a_model_that_does_not_override_fsdp_wrap_units_has_no_wrap_units(fresh_options, monkeypatch):
    res = _resolve(fresh_options, monkeypatch, _WithoutUnits)
    assert res.items[pp.K_COMPILE].value is False and res.items[pp.K_COMPILE].source == "pinned"
    assert "fsdp_wrap_units" in res.items[pp.K_COMPILE].note
    assert res.items[pp.K_UNITS].source == "pinned" and "fsdp_wrap_units" in res.items[pp.K_UNITS].note


def test_a_model_that_overrides_it_gets_the_performance_defaults(fresh_options, monkeypatch):
    res = _resolve(fresh_options, monkeypatch, _WithUnits)
    assert res.items[pp.K_COMPILE].value is True and res.items[pp.K_COMPILE].source == "policy"
    assert res.items[pp.K_UNITS].value == [-1] and res.items[pp.K_UNITS].source == "policy"


def test_the_registered_models_have_wrap_units():
    components.load_all()
    from primus.backends.diffusion.diffusers import models

    models.load_all()  # importing the package registers nothing: without this the loop below would run over no model
    assert registry.registered_names(), "no model is registered"
    for name in registry.registered_names():
        cls = registry.get_by_name(name).primus_cls
        assert cls.fsdp_wrap_units is not PrimusDiffusionModel.fsdp_wrap_units, name
