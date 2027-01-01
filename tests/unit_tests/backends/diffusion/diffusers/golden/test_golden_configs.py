###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# requires-diffusers
"""The golden cases' configs build and validate on CPU (the argument builder and the key checks of the trainer's
``setup()``), so a misspelled or removed key fails here and not on the GPU node. The reduced Flux case and the
accumulation and warm-up case are configs of their own; the other cases are the smoke configs."""

import contextlib
import copy
import importlib

import pytest

from tests.integration_tests.backends.diffusion.diffusers.e2e import golden as g
from tests.integration_tests.backends.diffusion.diffusers.e2e import smoke_support as sm


@contextlib.contextmanager
def _built(case, tmp_path):
    from primus.backends.diffusion.diffusers import components, models, options
    from primus.backends.diffusion.diffusers.args import (
        DiffusersArgBuilder,
        validate_public_keys,
    )

    options.reset_for_tests()
    try:
        models.load_all()
        components.load_all()
        # the trainer module declares primus_diffusion_objective and imports the perf policy (its own section), as setup() sees them
        importlib.import_module("primus.backends.diffusion.diffusers.trainer.trainer")
        builder = DiffusersArgBuilder()
        builder.update(sm.config_params(sm.ROOT / case.config, tmp_path, g.STEPS))
        args = builder.finalize()
        options.validate()
        validate_public_keys(args.sections)
        yield args, options
    finally:
        options.reset_for_tests()


@pytest.mark.parametrize("case", list(g.CASES.values()), ids=lambda c: c.id)
def test_every_golden_config_builds_and_its_keys_are_declared(case, tmp_path):
    with _built(case, tmp_path) as (args, _):
        assert args.sections["training"]["steps"] == g.STEPS
        assert args.sections["training"]["seed"] == 10007


@pytest.mark.parametrize("case", list(g.CASES.values()), ids=lambda c: c.id)
def test_every_golden_config_pins_the_attention_backend_the_options_select(case, tmp_path):
    """The goldens do not follow the attention default: the config pins a backend, the header records it, and the
    backend the options select is the pinned one. The tiny smoke models run on torch SDPA."""
    from primus.backends.diffusion.diffusers.attention import turbo

    params = sm.config_params(sm.ROOT / case.config, tmp_path, g.STEPS)
    pinned = g.attention_backend(params)
    assert pinned != "unset"
    if case.kind in sm.KINDS:
        assert pinned == "sdpa"
    with _built(case, tmp_path):
        assert turbo.configured_backend() == pinned


def test_g4_is_mxfp6_forward_mxfp4_backward_compiled_deterministic_and_not_sync_free(tmp_path):
    with _built(g.CASES["g4_flux_mx6_reduced"], tmp_path) as (args, options):
        assert options.string("primus_diffusion_precision.linear", "") == "mxfp6"
        assert options.string("primus_diffusion_precision.mxfp6_backward", "") == "mxfp4"
        assert options.flag("primus_diffusion_compile.enable", False) is True
        assert dict(options.get("primus_diffusion_compile.options")) == {
            "combo_kernels": True,
            "deterministic": True,
        }
        assert (
            options.flag("primus_diffusion_perf.sync_free", True) is False
        )  # grad_norm is part of the golden
        arch = args.model["config"]["arch"]
        assert (arch["num_layers"], arch["num_single_layers"]) == (2, 4)  # real width: no width keys


def test_g4_env_block_holds_exactly_the_inductor_tuning_switches():
    assert sm.env_block(sm.ROOT / g.CASES["g4_flux_mx6_reduced"].config) == {
        "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING": "0",
        "TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE": "0",
    }


def _without(params, *dotted):
    """A copy of ``params`` with the dotted keys removed."""
    out = copy.deepcopy(params)
    for path in dotted:
        *parents, leaf = path.split(".")
        node = out
        for key in parents:
            node = node.get(key, {})
        node.pop(leaf, None)
    return out


def test_g6_is_the_g1_model_with_accumulation_a_warmup_and_weight_decay(tmp_path):
    """G6 differs from G1 in the optimizer-side keys only (same model, objective, attention and data shape), and those
    keys are what the case is for: two different micro-batches per step, a warm-up that ends inside the run, weight
    decay on. The engine reads them the way the YAML says."""
    from primus.backends.diffusion.diffusers.engine.engine import EngineConfig

    g1, g6 = g.CASES["g1_flux_tiny"], g.CASES["g6_flux_tiny_accum_warmup"]
    p1 = sm.config_params(sm.ROOT / g1.config, tmp_path, g.STEPS)
    p6 = sm.config_params(sm.ROOT / g6.config, tmp_path, g.STEPS)
    keys = (
        "training.gradient_accumulation_steps",
        "training.save_steps",
        "checkpoint.resume",
        "primus_diffusion_data.synthetic.per_step",
        "optimizer.weight_decay",
        "lr_scheduler",
    )
    assert _without(p6, *keys) == _without(p1, *keys)

    assert p6["training"]["gradient_accumulation_steps"] == 2
    assert p6["primus_diffusion_data"]["synthetic"]["per_step"] is True  # different draws per micro-batch
    assert p6["checkpoint"]["resume"] is False  # a "config" case does not get the smoke runner's resume=False
    with _built(g6, tmp_path) as (args, _):
        engine = EngineConfig.from_sections(args.sections)
        assert (engine.lr_scheduler, engine.warmup_steps) == ("linear_warmup", 5)
        assert 0 < engine.warmup_steps < g.STEPS  # the schedule reaches its constant part inside the run
        assert engine.weight_decay == 0.1
        assert args.sections["training"]["gradient_accumulation_steps"] == 2


def test_the_smoke_configs_have_no_env_block():
    for case in g.CASES.values():
        if case.kind != "config":
            assert sm.env_block(sm.ROOT / case.config) == {}, case.id


def test_g5_runs_the_g1_model():
    assert g.CASES["g5_flux_tiny_fsdp2"].config == g.CASES["g1_flux_tiny"].config
    assert g.CASES["g5_flux_tiny_fsdp2"].gpus == 2


def test_a_case_with_a_committed_golden_file_is_not_marked_unrecorded():
    """The weekly mark of an unrecorded case is dropped by recording it: a committed file and the mark cannot coexist."""
    assert set(g.UNRECORDED) <= set(g.CASES)
    recorded = {c.id for c in g.CASES.values() if g.golden_path(c.id).is_file()}
    assert not recorded & set(g.UNRECORDED), sorted(recorded & set(g.UNRECORDED))
