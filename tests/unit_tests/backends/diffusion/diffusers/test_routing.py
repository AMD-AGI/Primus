###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Routing of ``model.impl`` and the prepare hook (CPU only; diffusers is not needed)."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from primus.backends.diffusion.diffusers import get_impl, uses_diffusers_impl
from primus.backends.diffusion.diffusion_adapter import DiffusionAdapter


def _params(**model):
    return {"model": {"name": "wan", "config": {"model_type": "t2v"}, **model}}


def test_impl_defaults_to_native():
    assert get_impl(_params()) == "native"
    assert get_impl(_params(impl="")) == "native"  # an unset ${VAR:}
    assert get_impl(_params(impl="  ")) == "native"
    assert get_impl(_params(impl=None)) == "native"
    assert not uses_diffusers_impl(_params())


@pytest.mark.parametrize("value", ["diffusers", "Diffusers", " diffusers "])
def test_impl_diffusers(value):
    assert get_impl(_params(impl=value)) == "diffusers"


def test_impl_from_namespace():
    ns = SimpleNamespace(model=SimpleNamespace(name="wan", impl="diffusers"))
    assert uses_diffusers_impl(ns)


def test_impl_rejects_unknown_value():
    with pytest.raises(ValueError, match="Unsupported model.impl"):
        get_impl(_params(impl="megatron"))


def test_adapter_native_config_unchanged():
    """impl: native and no impl resolve to the same args as before."""
    explicit = DiffusionAdapter().convert_config(_params(impl="native"))
    implicit = DiffusionAdapter().convert_config(_params())
    # Without an impl key the resolved config is exactly what the native builder produced before.
    assert implicit.model == _params()["model"]
    assert explicit.model == {**_params()["model"], "impl": "native"}
    assert explicit.trainer == implicit.trainer
    assert explicit.dataset == implicit.dataset


def test_adapter_diffusers_uses_diffusers_builder():
    args = DiffusionAdapter().convert_config(_params(impl="diffusers"))
    assert args.model["impl"] == "diffusers" and args.model["name"] == "wan"


def test_load_trainer_class_follows_impl():
    pytest.importorskip("torch")
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    adapter = DiffusionAdapter()
    adapter._impl = "diffusers"  # set by convert_config in a real run
    assert adapter.load_trainer_class(stage="pretrain") is DiffusersTrainer
    with pytest.raises(ValueError, match="Invalid stage"):
        adapter.load_trainer_class(stage="bogus")


def test_convert_then_load_trainer_class_sequence():
    """The runtime calls convert_config then load_trainer_class on one adapter."""
    pytest.importorskip("torch")
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer
    from primus.backends.diffusion.diffusion_pretrain_trainer import (
        DiffusionPretrainTrainer,
    )

    native = DiffusionAdapter()
    native.convert_config(_params())
    assert native.load_trainer_class(stage="pretrain") is DiffusionPretrainTrainer

    hf = DiffusionAdapter()
    hf.convert_config(_params(impl="diffusers"))
    assert hf.load_trainer_class(stage="pretrain") is DiffusersTrainer


def test_diffusers_package_import_is_light():
    import subprocess
    import sys

    code = (
        "import sys; import primus.backends.diffusion.diffusers as m; "
        "assert not {'diffusers','transformers','torch'} & set(sys.modules), sorted(sys.modules)"
    )
    root = str(Path(__file__).resolve().parents[5])
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root, env={**os.environ, "PYTHONPATH": root})


def _native_example_configs():
    from pathlib import Path

    root = Path(__file__).resolve().parents[5]
    files = sorted((root / "examples/diffusion/configs").glob("*/*.yaml"))
    files += sorted((root / "examples/mlperf/flux1").glob("*.yaml"))
    return [f for f in files if "_diffusers" not in f.name]


def _diffusers_example_configs(configs=None):
    """Every ``*_diffusers*.yaml`` under ``examples/diffusion/configs``, at any depth: later branches add their
    examples in subdirectories of a platform directory."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[5]
    return sorted((configs or root / "examples/diffusion/configs").rglob("*_diffusers*.yaml"))


def test_the_diffusers_example_list_reaches_every_directory_depth(tmp_path):
    for depth in ("a", "a/b", "a/b/c"):
        (tmp_path / depth).mkdir(parents=True, exist_ok=True)
        (tmp_path / depth / "x_diffusers-run.yaml").write_text("{}\n")
    (tmp_path / "a" / "x-native.yaml").write_text("{}\n")  # not a diffusers example
    assert [p.relative_to(tmp_path).as_posix() for p in _diffusers_example_configs(tmp_path)] == [
        "a/b/c/x_diffusers-run.yaml",
        "a/b/x_diffusers-run.yaml",
        "a/x_diffusers-run.yaml",
    ]


def test_every_shipped_diffusers_example_is_in_the_list_the_setup_test_runs():
    """A count from a second walk of the tree (``os.walk``, not ``rglob``): a config the list misses is a config whose
    values ``setup()`` never sees in CI."""
    import fnmatch
    from pathlib import Path

    root = Path(__file__).resolve().parents[5] / "examples/diffusion/configs"
    walked = sorted(
        Path(dirpath, name)
        for dirpath, _, names in os.walk(root)
        for name in names
        if fnmatch.fnmatch(name, "*_diffusers*.yaml")
    )
    assert walked, "no diffusers example config found"
    assert walked == _diffusers_example_configs()


@pytest.mark.parametrize("path", _native_example_configs(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_native_example_stays_native(path, tmp_path, monkeypatch):
    """No shipped config selects the new path, and all of them still resolve."""
    monkeypatch.chdir(tmp_path)  # the native convert_config creates output/local in the working directory
    pytest.importorskip("yaml")
    from primus.core.config.primus_config import get_module_config, load_primus_config

    cfg = load_primus_config(path)
    checked = 0
    for module_name in ("pre_trainer", "post_trainer"):
        try:
            module_cfg = get_module_config(cfg, module_name)
        except Exception:
            continue
        assert get_impl(module_cfg.params) == "native"
        DiffusionAdapter().convert_config(module_cfg.params)
        checked += 1
    assert checked, f"{path.name}: no module was checked"


@pytest.mark.parametrize("path", _diffusers_example_configs(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_diffusers_examples_resolve_to_the_diffusers_builder(path, tmp_path, monkeypatch):
    """Every *_diffusers* example selects the new path and passes the argument builder."""
    pytest.importorskip("yaml")
    # the model registry fills only where diffusers imports; the module itself stays collected (it also holds the tests
    # that must run without diffusers), so the tests that need it skip here, as the setup test below does
    pytest.importorskip("diffusers")
    from primus.core.config.primus_config import get_module_config, load_primus_config

    monkeypatch.setenv("PRIMUS_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "run"))  # keeps the run directory under tmp_path
    cfg = load_primus_config(path)
    module = "post_trainer" if "posttrain" in path.name else "pre_trainer"
    module_cfg = get_module_config(cfg, module)
    assert get_impl(module_cfg.params) == "diffusers"
    args = DiffusionAdapter().convert_config(module_cfg.params)
    from primus.backends.diffusion.diffusers import (
        components,
        models,
        options,
        registry,
    )

    models.load_all()
    components.load_all()
    assert args.model["name"] in registry.registered_names()
    assert args.stage == ("posttrain" if module == "post_trainer" else "pretrain")
    assert args.sections["training"]["steps"]
    from primus.backends.diffusion.diffusers.args import validate_public_keys
    from primus.backends.diffusion.diffusers.trainer import trainer  # noqa: F401

    # the trainer module declares primus_diffusion_objective: without importing it the check below fails when this
    # test runs alone and passes only after another test imported the trainer
    validate_public_keys(args.sections)  # the setup() key check, after the components declared theirs
    options.validate()  # every option in the example is declared by a loaded package


def _turbo_ops_import():
    try:
        import primus_turbo.pytorch.ops  # noqa: F401
    except (ImportError, RuntimeError):  # RuntimeError: Turbo initializes CUDA at import
        return False
    return True


@pytest.mark.parametrize("path", _diffusers_example_configs(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_diffusers_examples_pass_the_trainer_setup_checks(path, tmp_path, monkeypatch):
    """The key-name check above reads names only. ``setup()`` also reads the values (perf policy, run options, engine
    options, sharding, context parallel, the callbacks' setup checks, the model's capability requests): run it on every
    shipped example, with the process group left out, so an example whose value setup refuses fails here and not on
    the first launch."""
    pytest.importorskip("yaml")
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.trainer import trainer as trainer_module
    from primus.core.config.primus_config import get_module_config, load_primus_config

    monkeypatch.setenv("PRIMUS_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(trainer_module.DiffusersTrainer, "_build_parallel_mesh", lambda self: None)
    options.reset_for_tests()
    try:
        module = "post_trainer" if "posttrain" in path.name else "pre_trainer"
        module_cfg = get_module_config(load_primus_config(path), module)
        trainer = object.__new__(trainer_module.DiffusersTrainer)
        trainer.backend_args = DiffusionAdapter().convert_config(module_cfg.params)
        try:
            trainer.setup()
        except ValueError as exc:
            # an example that asks for Primus-Turbo ops (``expert_backend: grouped_mm``, ``ffn_down_fused`` and the like)
            # cannot pass setup where those ops do not import; where they do, the refusal still fails the test
            if "Primus-Turbo" in str(exc) and not _turbo_ops_import():
                pytest.skip(f"the example needs Primus-Turbo ops, which do not import here: {exc}")
            raise
        assert trainer.registration.name == trainer.backend_args.model["name"]
    finally:
        options.reset_for_tests()


def test_generate_smoke_config_is_read_by_the_generation_cli(tmp_path):
    """``smoke/generate`` holds a generation-CLI config (section ``primus_diffusion_generate``), which the glob of the
    run-config examples above does not match: parse it as the documented command line does."""
    pytest.importorskip("yaml")
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.generate import cli

    root = Path(__file__).resolve().parents[5]
    configs = sorted((root / "examples/diffusion/configs/smoke/generate").glob("*.yaml"))
    assert configs, "no generate smoke config shipped"
    model_dir = tmp_path / "model"
    for path in configs:
        args = cli.parse_args(
            [
                "--config",
                str(path),
                "--set",
                f"model_path={model_dir}",
                "--set",
                f"pipeline_path={model_dir}",
                "--set",
                f"output_dir={tmp_path / 'out'}",
            ]
        )
        config = cli.build_config(args)
        assert config.model_path == str(model_dir) and config.output_dir == str(tmp_path / "out")
        assert config.model and config.num_steps > 0
