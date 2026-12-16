###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Checks the FLUX.3 Image Klein presets resolve to what the recipe will run.

Loading the YAML (``test_example_configs.py``) catches a broken preset chain but
not a wrong value or a dataloader key the recipe would reject at startup. So the
example is taken through the trainer's own conversion and AutoModel's loader, and
its dataloader through ``RecipeConfig.resolve_diffusion_dataloader``, which
rejects unknown fields.
"""

import os
from pathlib import Path

import pytest

from primus.backends.automodel.argument_builder import (
    export_params_to_yaml,
    namespace_to_dict,
    strip_primus_keys,
)
from primus.core.config.primus_config import load_primus_config
from primus.core.utils import file_utils

ROOT = Path(__file__).resolve().parents[4]
EXAMPLE = ROOT / "examples/automodel/configs/MI355X/diffusion/flux_3_klein_base-synthetic.yaml"


@pytest.fixture(scope="module")
def params():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(file_utils, "create_path_if_not_exists", lambda *args, **kwargs: None)
        cfg = load_primus_config(EXAMPLE, None)
    (module,) = cfg.modules
    return strip_primus_keys(namespace_to_dict(module.params))


def test_the_model_is_built_from_a_local_config_directory(params):
    model = params["model"]
    assert model["mode"] == "pretrain"
    assert model["model_type"] == "flux3"
    assert model["pipeline_spec"] == {
        "transformer_cls": "Flux3Transformer2DModel",
        "subfolder": "transformer",
        "load_full_pipeline": False,
    }
    assert model["pretrained_model_name_or_path"].startswith(
        "/"
    ), "a repo id would trigger a snapshot download"
    assert (model["torch_dtype"], model["compute_dtype"]) == ("float32", "bfloat16")


def test_the_flow_matching_values_are_the_upstream_recipe_s(params):
    flow = params["flow_matching"]
    assert flow["adapter_type"] == "flux3"
    assert {k: flow[k] for k in ("timestep_sampling", "flow_shift", "mix_uniform_ratio")} == {
        "timestep_sampling": "uniform",
        "flow_shift": 6.93,
        "mix_uniform_ratio": 0.0,
    }
    assert flow["cfg_dropout_prob"] == 0.0
    assert flow["use_loss_weighting"] is False
    assert flow["i2v_prob"] == 0.0


def test_the_parallel_layout_has_no_axis_flux3_cannot_take(params):
    fsdp = params["fsdp"]
    assert (fsdp["tp_size"], fsdp["cp_size"], fsdp["pp_size"]) == (1, 1, 1)
    assert fsdp["activation_checkpointing"] is True
    assert "ddp" not in params


def test_the_example_is_a_text_to_image_overfit_at_1024_px(params):
    loader = params["data"]["dataloader"]
    assert (loader["grid_h"], loader["grid_w"], loader["in_channels"]) == (64, 64, 128)
    assert loader["text_seq_len"] % 80 == 0
    assert loader["drop_last"] is True
    assert loader["share_text_features"] is False
    assert params["step_scheduler"]["max_steps"] == 60


def test_the_recipe_accepts_the_dataloader(params):
    """The trainer's own path: params -> YAML -> AutoModel ConfigNode -> typed loader config."""
    pytest.importorskip("nemo_automodel")
    from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
    from nemo_automodel.recipes._typed_config import RecipeConfig

    from primus.backends.automodel.models.flux3.data.synthetic import (
        SyntheticFlux3DataloaderConfig,
    )

    yaml_path = export_params_to_yaml(params)
    try:
        cfg = parse_args_and_load_config(yaml_path, argv=[])
    finally:
        os.unlink(yaml_path)
    loader = RecipeConfig.resolve_diffusion_dataloader(cfg.get("data.dataloader"))
    assert isinstance(loader, SyntheticFlux3DataloaderConfig)
    assert (loader.num_samples, loader.grid_h, loader.text_seq_len) == (256, 64, 160)
