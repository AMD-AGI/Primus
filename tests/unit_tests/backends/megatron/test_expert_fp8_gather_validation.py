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
    mod.validate_expert_fp8_gather(args(expert_fp8_gather_release_u8=True))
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
        (
            dict(expert_fp8_gather_release_u8="true"),
            "expert_fp8_gather_release_u8 must be true or false",
        ),
        (
            dict(expert_fp8_param_gather=False, expert_fp8_gather_release_u8=True),
            "expert_fp8_gather_release_u8 needs expert_fp8_param_gather",
        ),
        (
            dict(expert_fp8_param_gather=False, expert_fp8_gather_release_u8="false"),
            "expert_fp8_gather_release_u8 must be true or false",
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
    with pytest.raises(
        SystemExit, match="expert_fp8_param_gather_check needs expert_fp8_param_gather"
    ) as err:
        patch_function(mod)(None)
    assert isinstance(err.value.__cause__, ValueError)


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


@pytest.fixture
def registry():
    """The patch registry as it was, restored afterwards (the tests below register patches)."""
    from primus.core.patches.patch_registry import PatchRegistry

    by_phase = {
        b: {p: list(v) for p, v in phases.items()}
        for b, phases in PatchRegistry._patches_by_backend_phase.items()
    }
    everything = list(PatchRegistry._all_patches)
    yield PatchRegistry
    PatchRegistry._patches_by_backend_phase.clear()
    for backend, phases in by_phase.items():
        for phase, patches in phases.items():
            PatchRegistry._patches_by_backend_phase[backend][phase] = list(patches)
    PatchRegistry._all_patches[:] = everything


def run_through_the_runner(values):
    """The real path: the registered patch, its condition and its handler, run by run_patches as
    the training runtime runs it (no stop_on_error), with only this patch enabled."""
    from primus.core.patches import run_patches

    spec = importlib.util.spec_from_file_location("expert_fp8_gather_patches_registered", PATCHES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # registers the patch under its real id
    return run_patches(
        backend="megatron",
        phase="before_train",
        enabled_ids=[module._PATCH_KEY],
        extra={"module_config": types.SimpleNamespace(params=types.SimpleNamespace(**values))},
    )


def test_the_runner_swallows_a_plain_exception_from_a_patch(registry):
    """Why the patch escalates: run_patches, as the runtime calls it, logs an exception raised
    by a patch and goes on. If this ever changes the escalation can go."""
    from primus.core.patches import register_patch, run_patches

    ran = []

    @register_patch(
        "primus.test.expert_fp8_gather_patches.raises", backend="primus-test-backend", phase="before_train"
    )
    def raises(ctx):
        ran.append(1)
        raise ValueError("refused")

    assert (
        run_patches(backend="primus-test-backend", phase="before_train") == 0
    )  # returned: training would go on
    assert ran == [1]


@pytest.mark.parametrize(
    "change",
    [dict(overlap_param_gather=False), dict(first_last_layers_bf16=True), dict(fp8_recipe="delayed")],
)
def test_a_refused_configuration_stops_the_run_through_the_runner(registry, change):
    """A refusal raised inside the registered patch reaches the caller of run_patches as
    SystemExit, which the runner does not catch: training does not start."""
    with pytest.raises(SystemExit) as err:
        run_through_the_runner({**GOOD, **change})
    assert isinstance(err.value.__cause__, ValueError) and "expert_fp8_param_gather" in str(err.value)


def test_a_refusal_also_switches_off_what_an_earlier_training_left_on(registry, monkeypatch):
    state = types.SimpleNamespace(enabled=True)
    state.reset = lambda enabled=False, **kw: setattr(state, "enabled", enabled)
    monkeypatch.setitem(
        sys.modules,
        "primus.backends.megatron.core.distributed.expert_fp8_gather",
        types.SimpleNamespace(STATE=state),
    )
    with pytest.raises(SystemExit):
        run_through_the_runner({**GOOD, **dict(overlap_param_gather=False)})
    assert state.enabled is False


def test_nothing_set_runs_nothing_through_the_runner(registry, monkeypatch):
    monkeypatch.delitem(
        sys.modules, "primus.backends.megatron.core.distributed.expert_fp8_gather", raising=False
    )
    assert (
        run_through_the_runner({**GOOD, "expert_fp8_param_gather": False}) == 0
    )  # the condition is false: not applied


# Fields validate_args_on_rocm reads directly (with no getattr default) before the feature validators run;
# a real Megatron args namespace always has them.
ROCM_ARGS = dict(
    deterministic_mode=False,
    fp8=None,
    fp4=None,
    fp8_recipe=None,
    dump_pp_data=False,
    turbo_sync_free_moe_stage=0,
)


def test_argument_validation_refuses_too(monkeypatch):
    """The same validator runs from validate_args_on_rocm, beside the other options' checks:
    an exception there stops the run without any help from the patch runner."""
    rocm = pytest.importorskip("primus.backends.megatron.patches.args.rocm_arg_validation")
    with pytest.raises(ValueError, match="expert_fp8_param_gather requires"):
        rocm.validate_args_on_rocm(
            types.SimpleNamespace(**{**ROCM_ARGS, **GOOD, **dict(overlap_param_gather=False)})
        )
    with pytest.raises(ValueError, match="expert_fp8_param_gather_check needs expert_fp8_param_gather"):
        rocm.validate_args_on_rocm(
            types.SimpleNamespace(
                **{**ROCM_ARGS, **GOOD, "expert_fp8_param_gather": False, "expert_fp8_param_gather_check": 2}
            )
        )
    with pytest.raises(ValueError, match="expert_fp8_gather_release_u8 needs expert_fp8_param_gather"):
        rocm.validate_args_on_rocm(
            types.SimpleNamespace(
                **{
                    **ROCM_ARGS,
                    **GOOD,
                    "expert_fp8_param_gather": False,
                    "expert_fp8_gather_release_u8": True,
                }
            )
        )


def test_the_release_option_reaches_the_state_through_the_install(mod, monkeypatch):
    """expert_fp8_gather_release_u8 from the configuration reaches STATE.reset; the release option
    alone (without the option) makes the patch run, and is refused there."""
    resets = []
    impl = types.SimpleNamespace(
        STATE=types.SimpleNamespace(
            reset=lambda **kw: resets.append(kw), check_steps=0, release_u8=None, enabled=False
        ),
        make_start_param_sync=lambda f: f,
        make_post_param_sync=lambda f: f,
        make_step_with_ready_grads=lambda f: f,
        make_prepare_weights=lambda f: f,
        make_create_quantized_weight_buffers=lambda f, ext: f,
    )
    group_cls = type("_ParamAndGradBucketGroup", (), {"start_param_sync": lambda self: None})
    group_cls._post_param_sync = lambda self: None
    pgb = types.SimpleNamespace(_ParamAndGradBucketGroup=group_cls)
    dist_opt = types.SimpleNamespace(
        DistributedOptimizer=type("DistributedOptimizer", (), {"step_with_ready_grads": lambda self: None})
    )
    ext = types.SimpleNamespace(
        PrimusTurboQuantizedTensor=object,
        PrimusTurboGroupedLinear=type("PrimusTurboGroupedLinear", (), {"prepare_weights": lambda self: None}),
        _maybe_create_quantized_weight_buffers=lambda *a, **k: None,
    )
    distributed_pkg = types.SimpleNamespace(param_and_grad_buffer=pgb, expert_fp8_gather=impl)
    extensions_pkg = types.SimpleNamespace(primus_turbo=ext)
    for name, module in (
        ("megatron", types.SimpleNamespace()),
        ("megatron.core", types.SimpleNamespace()),
        ("megatron.core.distributed", distributed_pkg),
        ("megatron.core.distributed.param_and_grad_buffer", pgb),
        ("megatron.core.optimizer", types.SimpleNamespace(distrib_optimizer=dist_opt)),
        ("megatron.core.optimizer.distrib_optimizer", dist_opt),
        ("primus.backends.megatron.core.distributed", distributed_pkg),
        (mod._IMPL, impl),
        ("primus.backends.megatron.core.extensions", extensions_pkg),
        ("primus.backends.megatron.core.extensions.primus_turbo", ext),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    values = {**GOOD, "expert_fp8_gather_release_u8": True}
    monkeypatch.setattr(mod, "get_param", lambda ctx, name, default=None: values.get(name, default))
    monkeypatch.setattr(mod, "get_args", lambda ctx: types.SimpleNamespace(**values))
    patch_function(mod)(None)
    assert resets == [dict(enabled=True, check_steps=0, release_u8=True)]

    values = {**GOOD, "expert_fp8_param_gather": False, "expert_fp8_gather_release_u8": True}
    assert mod._needs_patch(None)
    with pytest.raises(SystemExit, match="expert_fp8_gather_release_u8 needs expert_fp8_param_gather"):
        patch_function(mod)(None)
