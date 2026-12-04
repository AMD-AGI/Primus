###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``defer_output_wgrad_compute``: what the option refuses, and how its patch is registered.

The patch module is loaded by path (importing the patches package imports every patch module).
"""
import ast
import importlib.util
import os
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


def test_the_supported_configuration_is_accepted(mod):
    mod.validate_output_wgrad_deferral(args())
    mod.validate_output_wgrad_deferral(args(grad_accum_group=0))
    mod.validate_output_wgrad_deferral(args(grad_accum_group=1))
    mod.validate_output_wgrad_deferral(args(defer_output_wgrad_compute=False))


@pytest.mark.parametrize(
    "change, word",
    [
        (dict(grad_accum_group=2), "grad_accum_group"),
        (dict(grad_accum_group=8), "grad_accum_group"),
        (dict(pipeline_model_parallel_size=1), "two pipeline stages"),
        (dict(gradient_accumulation_fusion=True), "gradient_accumulation_fusion"),
        (dict(defer_embedding_wgrad_compute=True), "defer_embedding_wgrad_compute"),
        (dict(align_grad_reduce=False), "align_grad_reduce"),
        (dict(tensor_model_parallel_size=2), "tensor parallel size 1"),
        (dict(fp8_output_proj=True), "fp8_output_proj"),
        (dict(mtp_num_layers=1), "multi-token prediction"),
        (dict(untie_embeddings_and_output_weights=False), "untie_embeddings_and_output_weights"),
    ],
)
def test_unsupported_configurations_are_refused(mod, change, word):
    with pytest.raises(ValueError, match=word):
        mod.validate_output_wgrad_deferral(args(**change))


def test_the_side_options_need_the_main_one(mod):
    with pytest.raises(ValueError, match="need defer_output_wgrad_compute"):
        mod.validate_output_wgrad_deferral(args(defer_output_wgrad_compute=False, defer_output_wgrad_check=2))


def test_registration_is_readable_by_the_start_grad_sync_wiring_test(mod):
    """test_defer_embedding_wgrad_patch_wiring reads every register_patch call of a module that
    mentions start_grad_sync: keyword values must be literals or module-level names, and the
    priority must stay under defer_embedding_wgrad_grad_sync's 80."""
    tree = ast.parse(open(PATCHES).read())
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
