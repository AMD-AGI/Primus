###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from types import SimpleNamespace

import pytest

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder


def _params(**extra):
    p = {"model": {"name": "wan", "impl": "diffusers", "config": {"load_from_pretrained_path": "/m"}}}
    p.update(extra)
    return p


def _build(params):
    b = DiffusersArgBuilder()
    b.update(params)
    return b.finalize()


def _validated(params):
    """``finalize()`` then the key check the trainer is to run in ``setup()`` after ``components.load_all()``."""
    from primus.backends.diffusion.diffusers.args import validate_public_keys

    args = _build(params)
    validate_public_keys(args.sections)
    return args


def test_minimal(clean_options):
    args = _build(_params())
    assert args.model == {"name": "wan", "impl": "diffusers", "config": {"load_from_pretrained_path": "/m"}}
    assert args.stage == "pretrain"
    assert set(args.sections) == {
        "training",
        "data",
        "parallelism",
        "optimizer",
        "lr_scheduler",
        "checkpoint",
    }
    assert args.primus_diffusion == {}


def test_sections_and_primus_sections_loaded(clean_options):
    args = _build(
        _params(
            stage="sft",
            training={"steps": 5},
            primus_diffusion_precision={"linear": "mxfp4"},
            sink_level=None,
            trainable=False,
        )
    )
    assert args.stage == "sft" and args.sections["training"] == {"steps": 5}
    assert options.string("primus_diffusion_precision.linear", "bf16") == "mxfp4"


def test_namespace_input(clean_options):
    ns = SimpleNamespace(model=SimpleNamespace(name="wan", impl="diffusers", config=SimpleNamespace(a=1)))
    assert _build(ns).model["config"] == {"a": 1}


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"model": {"impl": "diffusers"}}, "model.name is required"),
        ({"stage": "nope"}, "stage must be one of"),
        ({"dataset": {}}, "native-backend sections"),
        ({"trainer": {}}, "native-backend sections"),
        ({"typo_section": {}}, "unknown top-level"),
        ({"model": {"name": "wan", "impl": "diffusers", "extra": 1}}, "unknown model"),
        ({"training": 3}, "training must be a mapping"),
        ({"primus_diffusion_x": 3}, "must be a mapping"),
    ],
)
def test_rejects(clean_options, bad, match):
    params = _params()
    params.update(bad)
    with pytest.raises(ValueError, match=match):
        _build(params)


def test_requires_diffusers_impl():
    with pytest.raises(ValueError, match="requires model.impl: diffusers"):
        _build({"model": {"name": "wan"}})


def test_does_not_mutate_input(clean_options):
    params = _params(training={"steps": 5})
    _build(params)
    assert params["training"] == {"steps": 5}


def test_adapter_routes_here(clean_options):
    from primus.backends.diffusion.diffusion_adapter import DiffusionAdapter

    args = DiffusionAdapter().convert_config(_params())
    assert args.model["name"] == "wan"


def test_checkpoint_section_and_primus_passthrough(clean_options):
    args = _build(_params(checkpoint={"resume": True}, primus={"a": 1}))
    assert args.sections["checkpoint"] == {"resume": True} and args.primus == {"a": 1}


def test_register_public_section(clean_options):
    from primus.backends.diffusion.diffusers import args as args_mod

    args_mod.register_public_section("eval", ("every",))
    try:
        assert "eval" in _validated(_params(eval={"every": 5})).sections
        with pytest.raises(ValueError, match="eval.evry: unknown; did you mean eval.every"):
            _validated(_params(eval={"evry": 5}))
    finally:
        args_mod.PUBLIC_SECTIONS.remove("eval")
        del args_mod.PUBLIC_KEYS["eval"]


# ------------------------------------------------------------------ public-section key validation
@pytest.mark.parametrize(
    "section, key, hint",
    [
        ("training", "max_steps", "'steps'"),
        ("training", "save_step", "training.save_steps"),
        ("optimizer", "learning_rate", "'lr'"),
        ("optimizer", "betas1", "optimizer.betas"),
        ("checkpoint", "keep_last", "accepted"),
        ("data", "paht", "data.path"),
        ("lr_scheduler", "warmup", "lr_scheduler.warmup_steps"),
    ],
)
def test_unknown_public_key_raises_with_a_hint(clean_options, section, key, hint):
    _build(_params(**{section: {key: 1}}))  # finalize() is structural: the key check comes with setup()
    with pytest.raises(ValueError, match=f"{section}.{key}: unknown.*{hint}"):
        _validated(_params(**{section: {key: 1}}))


@pytest.mark.parametrize(
    "key",
    [
        "tp_size",
        "pp_size",
        "ep_size",
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "expert_model_parallel_size",
    ],
)
def test_tp_pp_ep_are_rejected_as_unsupported(clean_options, key):
    with pytest.raises(ValueError, match="TP/PP/EP\\) are not supported"):
        _build(_params(parallelism={key: 2}))


def test_cp_size_points_at_sp_size(clean_options):
    with pytest.raises(ValueError, match="cp_size: not a setting of this path; use sp_size"):
        _build(_params(parallelism={"cp_size": 2}))


def test_all_errors_are_reported_together(clean_options):
    with pytest.raises(ValueError) as e:
        _validated(_params(training={"max_steps": 1}, optimizer={"lrr": 1}))
    assert "training.max_steps" in str(e.value) and "optimizer.lrr" in str(e.value)


@pytest.mark.parametrize(
    "section, where", [("runtime", "primus_diffusion_<area>"), ("metrics", "primus_diffusion_<area>")]
)
def test_runtime_and_metrics_sections_are_unsupported(clean_options, section, where):
    with pytest.raises(ValueError, match=f"unsupported top-level section.*{section}.*{where}"):
        _build(_params(**{section: {"x": 1}}))


def test_every_key_the_trainer_reads_is_accepted(clean_options):
    args = _validated(
        _params(
            training={
                "steps": 1,
                "gradient_accumulation_steps": 1,
                "output_dir": "o",
                "save_steps": 0,
                "seed": 1,
            },
            data={"source": "latents", "path": "p", "rejected_path": "q"},
            parallelism={"dp_replicate": 1, "sp_size": 4, "ring_degree": 2},
            optimizer={"lr": 1, "weight_decay": 0, "betas": [0.9, 0.99], "eps": 1e-8, "max_grad_norm": 1.0},
            lr_scheduler={"type": "constant", "warmup_steps": 1},
            checkpoint={"resume": True},
        )
    )
    assert args.sections["parallelism"]["ring_degree"] == 2


def test_component_declared_public_keys_are_accepted_through_the_real_adapter_to_setup_order(
    clean_options, tmp_path
):
    """A data source that reads ``data.<key>`` declares it at import. ``convert_config`` (finalize) runs before
    ``components.load_all()``, so the key check must be in ``setup()``: finalize accepts the key, setup knows it.
    """
    from primus.backends.diffusion.diffusers import args as args_mod
    from primus.backends.diffusion.diffusion_adapter import DiffusionAdapter

    params = _params(data={"source": "x", "my_new_key": 1})
    args = DiffusionAdapter().convert_config(params)  # no declaration yet: structural checks only
    with pytest.raises(ValueError, match="data.my_new_key: unknown"):
        args_mod.validate_public_keys(args.sections)  # what setup() does if nobody declared it
    args_mod.declare_public_keys("data", "my_new_key")  # a component's import-time declaration
    try:
        args_mod.validate_public_keys(args.sections)
    finally:
        args_mod.PUBLIC_KEYS["data"].discard("my_new_key")


def test_explicit_model_seed_wins_over_training_seed(clean_options):
    args = _build(
        {
            "model": {"name": "flux", "impl": "diffusers", "config": {"init": "torchtitan", "seed": 7}},
            "training": {"seed": 10007},
        }
    )
    assert args.model["config"]["seed"] == 7


def _flux(config, **extra):
    return _build({"model": {"name": "flux", "impl": "diffusers", "config": config}, **extra})


def test_default_seed_skipped_for_non_torchtitan_init(clean_options):
    args = _flux({"init": "default"}, training={"seed": 1})
    assert "seed" not in args.model["config"]


def test_unset_init_is_torchtitan_for_flux(clean_options):
    args = _flux({}, training={"seed": 1})
    assert args.model["config"]["seed"] == 1


def test_pretrained_path_gets_no_seed_even_with_torchtitan_init(clean_options):
    # otherwise load rejects ['init', 'seed'] and blames a seed the user never wrote
    args = _flux({"init": "torchtitan", "load_from_pretrained_path": "/m"}, training={"seed": 1})
    assert "seed" not in args.model["config"]


@pytest.mark.parametrize("name", ["wan", "qwen_image"])
def test_other_models_never_get_a_seed(name, clean_options):
    args = _build(
        {
            "model": {"name": name, "impl": "diffusers", "config": {"init": "torchtitan"}},
            "training": {"seed": 1},
        }
    )
    assert "seed" not in args.model["config"]


def test_no_training_seed_leaves_the_model_error_as_guard(clean_options):
    args = _flux({"init": "torchtitan"})
    assert "seed" not in args.model["config"]
