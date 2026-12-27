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


def _diffusers_example_configs():
    from pathlib import Path

    root = Path(__file__).resolve().parents[5]
    return sorted((root / "examples/diffusion/configs").glob("*/*_diffusers*.yaml"))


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

    validate_public_keys(args.sections)  # the setup() key check, after the components declared theirs
    options.validate()  # every option in the example is declared by a loaded package
