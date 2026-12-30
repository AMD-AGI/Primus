###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The FLUX.1-schnell AutoModel-parity example preset: every key is declared (a misspelled key would be ignored
otherwise), the option set is exactly the AutoModel recipe's reshard policy and precision settings (read from the recipe
files, so a change to the recipe fails the test), there is no keep list (the recipe has no activation checkpointing), and
the data cell is that of the synthetic Flux preset."""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402

ROOT = Path(__file__).resolve().parents[7]
EXAMPLES = ROOT / "examples/diffusion/configs/MI355X"
PRESET = EXAMPLES / "flux.1_schnell_t2i_diffusers-automodel-parity-256px-pretrain.yaml"
BASE = EXAMPLES / "flux.1_schnell_t2i_diffusers-synthetic-pretrain.yaml"
#: the AutoModel recipe the preset follows: the EXP file overrides the module config it names
RECIPE = (
    ROOT / "examples/automodel/configs/MI355X/diffusion/flux_1_schnell_sq256_synthetic-BF16-pretrain.yaml"
)
RECIPE_MODULE = ROOT / "primus/configs/modules/automodel/flux_synth_pre_trainer.yaml"

#: AutoModel recipe key -> the preset key that states the same setting
RECIPE_TO_PRESET = {
    "fsdp.activation_checkpointing": ("primus_diffusion_parallel", "activation_checkpointing"),
    "fsdp.reshard_after_forward": ("primus_diffusion_parallel", "reshard_after_forward"),
    "fsdp.reduce_dtype": ("primus_diffusion_parallel", "reduce_dtype"),
    "model.torch_dtype": (
        "primus_diffusion_parallel",
        "param_dtype",
    ),  # bf16 storage and compute: no autocast
    "primus_train.defer_host_sync": ("primus_diffusion_perf", "sync_free"),
}


def _merge(base, over):
    """``over`` deep-merged onto ``base``, as the launcher merges an EXP file's overrides onto the module config."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def recipe():
    """``(settings, env)`` of the AutoModel recipe run: the EXP overrides merged onto the module config, and the EXP env."""
    exp = yaml.safe_load(RECIPE.read_text())
    merged = _merge(yaml.safe_load(RECIPE_MODULE.read_text()), exp["modules"]["pre_trainer"]["overrides"])
    return merged, exp["env"]


def recipe_value(settings, dotted):
    for key in dotted.split("."):
        settings = settings[key]
    return settings


#: the sections this test validates (the others are declared by components loaded lazily by the trainer)
OWN = ("primus_diffusion_parallel", "primus_diffusion_perf")


def sections(path=PRESET):
    modules = yaml.safe_load(path.read_text())["modules"]
    overrides = {k: v for m in modules.values() for k, v in (m.get("overrides") or {}).items()}
    return {k: v for k, v in overrides.items() if k.startswith("primus_diffusion_")}


def test_the_option_sets_are_exactly_the_automodel_settings():
    s = sections()
    settings, _ = recipe()
    for dotted, (section, key) in RECIPE_TO_PRESET.items():
        assert s[section][key] == recipe_value(settings, dotted), dotted
    # the recipe applies one bf16 parameter policy to every unit, the root included: the preset says so with this key
    assert (
        recipe_value(settings, "model.torch_dtype")
        == recipe_value(settings, "model.compute_dtype")
        == "bfloat16"
    )
    assert s["primus_diffusion_parallel"] == {
        "activation_checkpointing": False,
        "reshard_after_forward": False,
        "reduce_dtype": "bfloat16",
        "bf16_all_gather": True,
        "param_dtype": "bfloat16",
    }  # no other key: the five above map to the recipe, bf16_all_gather states the one-policy rule
    assert s["primus_diffusion_perf"] == {"policy": "performance", "sync_free": True}
    # the AutoModel recipe sets no compile mode: the key stays unset (torch.compile default)
    assert "primus_diffusion_compile" not in s
    assert not any(k.startswith("keep_") for k in s["primus_diffusion_parallel"])  # no AC, no keep list


def test_the_env_block_is_the_automodel_recipes():
    _, recipe_env = recipe()
    assert recipe_env and yaml.safe_load(PRESET.read_text())["env"] == recipe_env


def test_every_key_is_declared_and_the_policy_resolves(fresh_options):
    models.load_all()
    components.load_all()
    options.load({k: v for k, v in sections().items() if k in OWN})
    options.validate()  # raises on an undeclared (misspelled) key
    pp.validate()
    assert (
        fsdp.bf16_gather_mode_from_options() == "all"
    )  # the root is gathered in bf16 too, as AutoModel does
    assert options.flag("primus_diffusion_parallel.reshard_after_forward", True) is False
    res = pp.resolve(pp.Facts(fsdp=True), {})
    assert res.value(pp.K_COMPILE) is recipe_value(recipe()[0], "fsdp.enable_compile")  # per-block compile on
    assert res.items[pp.K_SYNC].source == "explicit" and res.value(pp.K_SYNC) is True


def test_the_data_cell_is_the_synthetic_flux_preset():
    own, base = sections(), sections(BASE)
    assert (
        own["primus_diffusion_data"] == base["primus_diffusion_data"]
    )  # batch 32, 16 x 32 x 32 latents, 256 text tokens
    assert own["primus_diffusion_objective"] == base["primus_diffusion_objective"]
    assert own["primus_diffusion_attention"] == base["primus_diffusion_attention"]
