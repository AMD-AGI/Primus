###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_fp8_param_gather``: what the option refuses.

The patch module is loaded by path (importing the patches package imports every patch module).
"""
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PATCHES = os.path.join(
    HERE,
    "..",
    "..",
    "..",
    "..",
    "primus",
    "backends",
    "megatron",
    "patches",
    "parallelism",
    "expert_fp8_gather_patches.py",
)
GOOD = dict(
    expert_fp8_param_gather=True,
    expert_fp8_param_gather_check=0,
    num_experts=128,
    use_distributed_optimizer=True,
    overlap_param_gather=True,
    enable_primus_turbo=True,
    use_turbo_grouped_gemm=True,
    fp8="e4m3",
    fp8_recipe="tensorwise",
)
ENV = ("MEGATRON_PARAM_GATHER_BACKEND", "ENABLE_SDMA_ALLGATHER")


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("expert_fp8_gather_patches_under_test", PATCHES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def args(**changes):
    return types.SimpleNamespace(**{**GOOD, **changes})


def patch_function(mod):
    return getattr(mod.patch_expert_fp8_gather, "__wrapped__", mod.patch_expert_fp8_gather)


def test_the_supported_configuration_is_accepted(mod, monkeypatch):
    mod.validate_expert_fp8_gather(args())
    mod.validate_expert_fp8_gather(args(expert_fp8_param_gather_check=4))
    mod.validate_expert_fp8_gather(args(fp8_recipe=types.SimpleNamespace(value="tensorwise")))  # an enum
    mod.validate_expert_fp8_gather(args(expert_fp8_param_gather=False))
    monkeypatch.setenv("ENABLE_SDMA_ALLGATHER", "0")
    monkeypatch.setenv("MEGATRON_PARAM_GATHER_BACKEND", "  ")
    mod.validate_expert_fp8_gather(args())


@pytest.mark.parametrize(
    "change, word",
    [
        (dict(num_experts=None), "a model with experts"),
        (dict(num_experts=0), "a model with experts"),
        (dict(use_distributed_optimizer=False), "the distributed optimizer"),
        (dict(overlap_param_gather=False), "overlap_param_gather"),
        (dict(overlap_param_gather_with_optimizer_step=True), "no overlap_param_gather_with_optimizer_step"),
        (dict(num_distributed_optimizer_instances=2), "one optimizer instance"),
        (dict(use_megatron_fsdp=True), "no FSDP"),
        (dict(use_torch_fsdp2=True), "no FSDP"),
        (dict(fp8_param_gather=True), "Transformer Engine fp8/fp4 parameter gather"),
        (dict(fp4_param_gather=True), "Transformer Engine fp8/fp4 parameter gather"),
        (dict(use_precision_aware_optimizer=True), "precision-aware optimizer"),
        (dict(enable_primus_turbo=False), "Primus-Turbo grouped expert weights"),
        (dict(use_turbo_grouped_gemm=False), "Primus-Turbo grouped expert weights"),
        (dict(fp8=None), "tensorwise FP8"),
        (dict(fp8_recipe="delayed"), "tensorwise FP8"),
        (dict(fp8_recipe="mxfp8"), "tensorwise FP8"),
        (dict(log_params_norm=True), "log_params_norm"),
        (dict(weight_deosc=True), "weight_deosc"),
        (dict(pp_warmup=True), "pp_warmup"),
        (dict(first_last_layers_bf16=True), "first_last_layers_bf16"),
        (
            dict(expert_fp8_param_gather_check=-1),
            "expert_fp8_param_gather_check must be a non-negative integer",
        ),
        (
            dict(expert_fp8_param_gather_check="2"),
            "expert_fp8_param_gather_check must be a non-negative integer",
        ),
        (
            dict(expert_fp8_param_gather_check=True),
            "expert_fp8_param_gather_check must be a non-negative integer",
        ),
    ],
)
def test_unsupported_configurations_are_refused(mod, change, word):
    with pytest.raises(ValueError, match=word):
        mod.validate_expert_fp8_gather(args(**change))


@pytest.mark.parametrize(
    "name, value", [("MEGATRON_PARAM_GATHER_BACKEND", "rccl_sdma"), ("ENABLE_SDMA_ALLGATHER", "1")]
)
def test_another_gather_backend_is_refused(mod, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="the native all-gather"):
        mod.validate_expert_fp8_gather(args())


def test_every_problem_is_named_at_once(mod):
    with pytest.raises(ValueError) as err:
        mod.validate_expert_fp8_gather(args(num_experts=None, pp_warmup=True, fp8=None))
    assert all(word in str(err.value) for word in ("a model with experts", "pp_warmup", "tensorwise FP8"))


def test_the_check_option_without_the_option_is_refused_from_the_patch_itself(mod, monkeypatch):
    """The refusal is reachable: the patch's condition is true for the check option alone, and
    the patch validates before it imports or installs anything."""
    values = {**GOOD, "expert_fp8_param_gather": False, "expert_fp8_param_gather_check": 3}
    monkeypatch.setattr(mod, "get_param", lambda ctx, name, default=None: values.get(name, default))
    monkeypatch.setattr(mod, "get_args", lambda ctx: types.SimpleNamespace(**values))
    assert mod._needs_patch(None)
    with pytest.raises(ValueError, match="expert_fp8_param_gather_check needs expert_fp8_param_gather"):
        patch_function(mod)(None)


def test_the_patch_does_not_run_when_nothing_is_set_and_switches_an_earlier_run_off(mod, monkeypatch):
    values = {**GOOD, "expert_fp8_param_gather": False}
    monkeypatch.setattr(mod, "get_param", lambda ctx, name, default=None: values.get(name, default))
    monkeypatch.setattr(mod, "get_args", lambda ctx: types.SimpleNamespace(**values))
    monkeypatch.delitem(sys.modules, mod._IMPL, raising=False)
    assert not mod._needs_patch(None)
    state = types.SimpleNamespace(enabled=True, calls=[])
    state.reset = lambda enabled=False, **kw: (
        state.calls.append(enabled),
        setattr(state, "enabled", enabled),
    )
    monkeypatch.setitem(sys.modules, mod._IMPL, types.SimpleNamespace(STATE=state))
    assert mod._needs_patch(None)
    patch_function(mod)(None)  # option off: nothing is imported or installed
    assert state.calls == [False] and state.enabled is False and not mod._needs_patch(None)
