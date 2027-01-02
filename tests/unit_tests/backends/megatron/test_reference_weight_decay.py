# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""reference_weight_decay: no parameter is exempt from weight decay, other overrides are kept."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from megatron.core import optimizer as core_optimizer
from megatron.core.optimizer import (
    OptimizerConfig,
    _get_param_groups,
    get_standard_config_overrides,
)

from primus.backends.megatron.patches import reference_weight_decay_patches as rwd
from primus.backends.megatron.patches.reference_weight_decay_patches import (
    without_wd_skip,
)
from primus.core.patches import PatchContext


def _ctx(**params):
    p = SimpleNamespace(**params)
    return PatchContext(
        backend="megatron", phase="before_train", extra={"module_config": SimpleNamespace(params=p)}
    )


def test_standard_overrides_skip_bias_and_1d():
    overrides = get_standard_config_overrides(OptimizerConfig(weight_decay=0.1))
    assert {"wd_mult": 0.0} in [dict(v) for v in overrides.values()]


@pytest.mark.parametrize("apply_wd_to_qk_layernorm", [False, True])
def test_wd_skip_dropped_others_kept(apply_wd_to_qk_layernorm):
    config = OptimizerConfig(
        weight_decay=0.1, decoupled_lr=1e-3, apply_wd_to_qk_layernorm=apply_wd_to_qk_layernorm
    )
    overrides = get_standard_config_overrides(config)
    kept = without_wd_skip(overrides)
    assert all(dict(v).get("wd_mult", 1.0) != 0.0 for v in kept.values())
    assert len(kept) == len(overrides) - 1
    assert any("max_lr" in dict(v) for v in kept.values())


def test_the_patch_refuses_to_run_as_a_no_op(monkeypatch):
    """If no wd_mult = 0 entry stands alone, keeping the skip silently would defeat the key."""
    combined = {"key": {"wd_mult": 0.0, "max_lr": 1e-3}}
    training_pkg = types.ModuleType("megatron.training")
    training = types.ModuleType("megatron.training.training")
    training.get_standard_config_overrides = lambda config: combined
    training_pkg.training = training
    monkeypatch.setitem(sys.modules, "megatron.training", training_pkg)
    monkeypatch.setitem(sys.modules, "megatron.training.training", training)
    import megatron

    monkeypatch.setattr(megatron, "training", training_pkg, raising=False)
    monkeypatch.setattr(core_optimizer, "get_standard_config_overrides", lambda config: combined)

    rwd.patch_reference_weight_decay(_ctx(reference_weight_decay=True))

    for module in (training, core_optimizer):
        with pytest.raises(ValueError, match="hold no wd_mult = 0 entry"):
            module.get_standard_config_overrides(OptimizerConfig(weight_decay=0.1))


def test_patch_is_off_unless_the_key_is_set():
    assert rwd._enabled(_ctx(reference_weight_decay=True)) is True
    assert rwd._enabled(_ctx(reference_weight_decay=False)) is False
    assert rwd._enabled(_ctx()) is False


def test_patch_is_registered_to_run_before_training_builds_the_optimizer():
    """Any later phase would install the filter after the optimizer's param groups were built."""
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.optimizer.reference_weight_decay")

    assert patch is not None
    assert (patch.backend, patch.phase, patch.priority) == ("megatron", "before_train", 50)
    assert patch.condition is rwd._enabled
    assert patch in list(PatchRegistry.iter_patches(backend="megatron", phase="before_train"))


def test_patch_replaces_the_overrides_where_training_and_core_read_them(monkeypatch):
    # training.py imports get_standard_config_overrides by name, so both bindings must change.
    # megatron.training pulls in GPU-only imports, so a stand-in module is patched instead.
    training_pkg = types.ModuleType("megatron.training")
    training = types.ModuleType("megatron.training.training")
    training.get_standard_config_overrides = get_standard_config_overrides
    training_pkg.training = training
    monkeypatch.setitem(sys.modules, "megatron.training", training_pkg)
    monkeypatch.setitem(sys.modules, "megatron.training.training", training)
    import megatron

    monkeypatch.setattr(megatron, "training", training_pkg, raising=False)
    monkeypatch.setattr(core_optimizer, "get_standard_config_overrides", get_standard_config_overrides)

    rwd.patch_reference_weight_decay(_ctx(reference_weight_decay=True))

    config = OptimizerConfig(weight_decay=0.1, decoupled_lr=1e-3)
    for module in (training, core_optimizer):
        overrides = module.get_standard_config_overrides(config)
        assert all(dict(v).get("wd_mult", 1.0) != 0.0 for v in overrides.values())
        assert any("max_lr" in dict(v) for v in overrides.values())


def test_the_install_is_recognised_in_both_bindings_only_after_the_patch_ran(monkeypatch):
    """The validator refuses the key unless both places Megatron reads the function hold the wrapper."""
    training_pkg = types.ModuleType("megatron.training")
    training = types.ModuleType("megatron.training.training")
    training.get_standard_config_overrides = get_standard_config_overrides
    training_pkg.training = training
    monkeypatch.setitem(sys.modules, "megatron.training", training_pkg)
    monkeypatch.setitem(sys.modules, "megatron.training.training", training)
    import megatron

    monkeypatch.setattr(megatron, "training", training_pkg, raising=False)
    monkeypatch.setattr(core_optimizer, "get_standard_config_overrides", get_standard_config_overrides)

    assert rwd.bindings_without_wrapper() == [
        "megatron.training.training.get_standard_config_overrides",
        "megatron.core.optimizer.get_standard_config_overrides",
    ]

    rwd.patch_reference_weight_decay(_ctx(reference_weight_decay=True))
    assert rwd.bindings_without_wrapper() == []

    # a binding Megatron's own function has been put back on, or that was renamed away, is reported
    monkeypatch.setattr(core_optimizer, "get_standard_config_overrides", get_standard_config_overrides)
    del training.get_standard_config_overrides
    assert rwd.bindings_without_wrapper() == [
        "megatron.training.training.get_standard_config_overrides",
        "megatron.core.optimizer.get_standard_config_overrides",
    ]


@pytest.fixture
def one_rank_group():
    """Megatron builds its param groups with an all-gather across ranks; one gloo rank is enough."""
    if torch.distributed.is_initialized():
        yield
        return
    torch.distributed.init_process_group(
        backend="gloo", store=torch.distributed.HashStore(), rank=0, world_size=1
    )
    yield
    torch.distributed.destroy_process_group()


def test_param_groups_decay_biases_and_norms_only_with_the_key(one_rank_group):
    """Through Megatron's own group builder: stock skips biases and 1-D parameters, the key does not."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    config = OptimizerConfig(weight_decay=0.1, lr=1e-3, min_lr=1e-4)
    overrides = get_standard_config_overrides(config)

    def wd_mult_by_param(overrides):
        by_name = {}
        for group in _get_param_groups([model], config, overrides):
            for param in group["params"]:
                by_name[id(param)] = group["wd_mult"]
        return {name: by_name[id(p)] for name, p in model.named_parameters()}

    stock = wd_mult_by_param(overrides)
    assert stock == {"0.weight": 1.0, "0.bias": 0.0, "1.weight": 0.0, "1.bias": 0.0}
    assert set(wd_mult_by_param(without_wd_skip(overrides)).values()) == {1.0}
