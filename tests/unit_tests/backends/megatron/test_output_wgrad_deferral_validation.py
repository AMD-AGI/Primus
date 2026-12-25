###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``defer_output_wgrad_compute``: what the option refuses, and how its patch is registered.

The patch module is loaded by path (importing the patches package imports every patch module).
"""

import ast
import functools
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
    "output_wgrad_deferral_patches.py",
)
GOOD = dict(
    defer_output_wgrad_compute=True,
    pipeline_model_parallel_size=2,
    tensor_model_parallel_size=1,
    overlap_grad_reduce=True,
    align_grad_reduce=True,
    untie_embeddings_and_output_weights=True,
    defer_output_wgrad_check=0,
    defer_output_wgrad_microbatches=0,
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("output_wgrad_deferral_patches_under_test", PATCHES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def args(**changes):
    return types.SimpleNamespace(**{**GOOD, **changes})


def patch_function(mod):
    return getattr(mod.patch_output_wgrad_deferral, "__wrapped__", mod.patch_output_wgrad_deferral)


def test_the_supported_configuration_is_accepted(mod):
    mod.validate_output_wgrad_deferral(args())
    mod.validate_output_wgrad_deferral(args(grad_accum_group=0))
    mod.validate_output_wgrad_deferral(args(grad_accum_group=1))
    mod.validate_output_wgrad_deferral(args(defer_output_wgrad_check=3, defer_output_wgrad_microbatches=2))
    mod.validate_output_wgrad_deferral(args(defer_output_wgrad_compute=False))


@pytest.mark.parametrize(
    "change, word",
    [
        (dict(grad_accum_group=2), "grad_accum_group"),
        (dict(grad_accum_group=8), "grad_accum_group"),
        (dict(pipeline_model_parallel_size=1), "two pipeline stages"),
        (dict(virtual_pipeline_model_parallel_size=2), "non-interleaved"),
        (dict(num_layers_per_virtual_pipeline_stage=4), "non-interleaved"),
        (dict(patch_zero_bubble=True), "non-interleaved"),
        (dict(patch_primus_pipeline=True), "non-interleaved"),
        (dict(enable_cuda_graph=True), "non-interleaved"),
        (dict(external_cuda_graph=True), "non-interleaved"),
        (dict(cuda_graph_impl="local"), "non-interleaved"),
        (dict(use_megatron_fsdp=True), "non-interleaved"),
        (dict(use_torch_fsdp2=True), "non-interleaved"),
        (dict(gradient_accumulation_fusion=True), "gradient_accumulation_fusion"),
        (dict(defer_embedding_wgrad_compute=True), "defer_embedding_wgrad_compute"),
        (dict(overlap_grad_reduce=False), "overlap_grad_reduce"),
        (dict(align_grad_reduce=False), "align_grad_reduce"),
        (dict(tensor_model_parallel_size=2), "tensor parallel size 1"),
        (dict(fp8_output_proj=True), "fp8_output_proj"),
        (dict(enable_fused_linear_ce=True), "fused linear cross-entropy"),
        (dict(mtp_num_layers=1), "multi-token prediction"),
        (dict(untie_embeddings_and_output_weights=False), "untie_embeddings_and_output_weights"),
        (dict(defer_output_wgrad_check=-1), "defer_output_wgrad_check must be a non-negative integer"),
        (dict(defer_output_wgrad_check="3"), "defer_output_wgrad_check must be a non-negative integer"),
        (dict(defer_output_wgrad_microbatches=-2), "defer_output_wgrad_microbatches must be a non-negative"),
        (dict(defer_output_wgrad_microbatches=1.5), "defer_output_wgrad_microbatches must be a non-negative"),
    ],
)
def test_unsupported_configurations_are_refused(mod, change, word):
    with pytest.raises(ValueError, match=word):
        mod.validate_output_wgrad_deferral(args(**change))


def test_the_fused_linear_cross_entropy_is_refused_by_its_variable_too(mod, monkeypatch):
    """It computes the output projection itself, so the output layer's forward never runs and
    nothing would be deferred (and the self-check would find no reference at the first drain)."""
    monkeypatch.setenv("FUSED_LINEAR_CE", "0")
    mod.validate_output_wgrad_deferral(args())
    monkeypatch.setenv("FUSED_LINEAR_CE", "1")
    with pytest.raises(ValueError, match="fused linear cross-entropy"):
        mod.validate_output_wgrad_deferral(args())


@pytest.mark.parametrize("side", [dict(defer_output_wgrad_check=2), dict(defer_output_wgrad_microbatches=3)])
def test_a_side_option_without_the_option_is_refused_from_the_patch_itself(mod, side, monkeypatch):
    """The refusal is reachable: the patch's condition is true for a side option alone, and the
    patch validates before it imports or installs anything."""
    values = {**GOOD, "defer_output_wgrad_compute": False, **side}
    monkeypatch.setattr(mod, "get_param", lambda ctx, name, default=None: values.get(name, default))
    monkeypatch.setattr(mod, "get_args", lambda ctx: types.SimpleNamespace(**values))
    assert mod._needs_patch(None)
    with pytest.raises(SystemExit, match="need defer_output_wgrad_compute") as err:
        patch_function(mod)(None)
    assert isinstance(err.value.__cause__, ValueError)


def test_the_patch_does_not_run_when_nothing_is_set_and_switches_an_earlier_run_off(mod, monkeypatch):
    values = {**GOOD, "defer_output_wgrad_compute": False}
    monkeypatch.setattr(mod, "get_param", lambda ctx, name, default=None: values.get(name, default))
    monkeypatch.setattr(mod, "get_args", lambda ctx: types.SimpleNamespace(**values))
    monkeypatch.delitem(sys.modules, mod._IMPL, raising=False)
    assert not mod._needs_patch(None)
    # an earlier training of this process left the deferral installed and on
    state = types.SimpleNamespace(enabled=True, calls=[])
    state.reset = lambda enabled=False, **kw: (
        state.calls.append(enabled),
        setattr(state, "enabled", enabled),
    )
    monkeypatch.setitem(sys.modules, mod._IMPL, types.SimpleNamespace(STATE=state))
    assert mod._needs_patch(None)
    patch_function(mod)(None)  # option off: nothing is imported or installed
    assert state.calls == [False] and state.enabled is False and not mod._needs_patch(None)


def test_a_wrapper_already_around_start_grad_sync_is_detected(mod):
    """On the last stage the option replaces DistributedDataParallel.start_grad_sync, so the
    patch refuses to install over a method that is not the class's own."""

    class DistributedDataParallel:
        def start_grad_sync(self, *unused):
            return None

    own = DistributedDataParallel.start_grad_sync
    assert mod.is_megatron_method(own, DistributedDataParallel, "start_grad_sync")

    def plain_wrapper(self, *a):
        return own(self, *a)

    @functools.wraps(own)
    def wraps_wrapper(self, *a):
        return own(self, *a)

    renamed = lambda self, *a: own(self, *a)  # noqa: E731
    renamed.__name__ = "start_grad_sync"
    for wrapper in (plain_wrapper, wraps_wrapper, renamed):
        assert not mod.is_megatron_method(wrapper, DistributedDataParallel, "start_grad_sync")


def test_registration_is_readable_by_the_start_grad_sync_wiring_test(mod):
    """test_defer_embedding_wgrad_patch_wiring reads every register_patch call of a module that
    mentions start_grad_sync: keyword values must be literals or module-level names, and the
    priority must stay under defer_embedding_wgrad_grad_sync's 80."""
    with open(PATCHES) as f:
        tree = ast.parse(f.read())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "register_patch"
    ]
    assert calls
    for call in calls:
        values = {}
        for kw in call.keywords:
            values[kw.arg] = (
                getattr(mod, kw.value.id) if isinstance(kw.value, ast.Name) else ast.literal_eval(kw.value)
            )
        if values.get("phase") == "before_train":
            assert values.get("priority", 50) < 80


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

    spec = importlib.util.spec_from_file_location("output_wgrad_deferral_patches_registered", PATCHES)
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
        "primus.test.output_wgrad_deferral_patches.raises",
        backend="primus-test-backend",
        phase="before_train",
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
    [dict(pipeline_model_parallel_size=1), dict(grad_accum_group=4), dict(enable_fused_linear_ce=True)],
)
def test_a_refused_configuration_stops_the_run_through_the_runner(registry, change):
    """A refusal raised inside the registered patch reaches the caller of run_patches as
    SystemExit, which the runner does not catch: training does not start."""
    with pytest.raises(SystemExit) as err:
        run_through_the_runner({**GOOD, **change})
    assert isinstance(err.value.__cause__, ValueError) and "defer_output_wgrad_compute" in str(err.value)


def test_a_refusal_also_switches_off_what_an_earlier_training_left_on(registry, monkeypatch):
    state = types.SimpleNamespace(enabled=True)
    state.reset = lambda enabled=False, **kw: setattr(state, "enabled", enabled)
    monkeypatch.setitem(
        sys.modules,
        "primus.backends.megatron.core.pipeline_parallel.output_wgrad_deferral",
        types.SimpleNamespace(STATE=state),
    )
    with pytest.raises(SystemExit):
        run_through_the_runner({**GOOD, **dict(pipeline_model_parallel_size=1)})
    assert state.enabled is False


def test_nothing_set_runs_nothing_through_the_runner(registry, monkeypatch):
    monkeypatch.delitem(
        sys.modules, "primus.backends.megatron.core.pipeline_parallel.output_wgrad_deferral", raising=False
    )
    assert (
        run_through_the_runner({**GOOD, "defer_output_wgrad_compute": False}) == 0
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
    with pytest.raises(ValueError, match="defer_output_wgrad_compute requires"):
        rocm.validate_args_on_rocm(
            types.SimpleNamespace(**{**ROCM_ARGS, **GOOD, **dict(pipeline_model_parallel_size=1)})
        )
    with pytest.raises(ValueError, match="need defer_output_wgrad_compute"):
        rocm.validate_args_on_rocm(
            types.SimpleNamespace(
                **{**ROCM_ARGS, **GOOD, "defer_output_wgrad_compute": False, "defer_output_wgrad_check": 2}
            )
        )
