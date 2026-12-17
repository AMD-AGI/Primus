###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Checks the Qwen-Image-2.1 presets resolve to what the recipe will run.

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
EXAMPLE = ROOT / "examples/automodel/configs/MI355X/diffusion/qwen_image_21-synthetic.yaml"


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
    assert model["pipeline_spec"] == {
        "transformer_cls": "QwenImage21Transformer2DModel",
        "subfolder": "transformer",
        "load_full_pipeline": False,
    }
    assert model["pretrained_model_name_or_path"].startswith(
        "/"
    ), "the preset expects the local directory the config tool writes"
    assert (model["torch_dtype"], model["compute_dtype"]) == ("float32", "bfloat16")


def test_no_attention_backend_is_set_since_training_ignores_it(params):
    assert "attention_backend" not in params["model"]


def test_the_flow_matching_values_are_the_upstream_recipe_s(params):
    flow = params["flow_matching"]
    assert flow["adapter_type"] == "qwen_image_21"
    assert {
        k: flow[k]
        for k in ("timestep_sampling", "logit_mean", "logit_std", "flow_shift", "mix_uniform_ratio")
    } == {
        "timestep_sampling": "logit_normal",
        "logit_mean": 0.0,
        "logit_std": 1.0,
        "flow_shift": 2.0,
        "mix_uniform_ratio": 0.0,
    }
    assert (flow["sigma_min"], flow["sigma_max"], flow["num_train_timesteps"]) == (0.0, 1.0, 1000)
    assert flow["cfg_dropout_prob"] == 0.0
    assert flow["use_loss_weighting"] is False
    assert flow["i2v_prob"] == 0.0


def test_the_parallel_layout_has_no_axis_qwen_image_21_cannot_take(params):
    fsdp = params["fsdp"]
    assert (fsdp["tp_size"], fsdp["cp_size"], fsdp["pp_size"]) == (1, 1, 1)
    assert fsdp["activation_checkpointing"] is True
    assert fsdp["enable_compile"] is False
    assert "ddp" not in params


def test_the_example_is_a_text_to_image_overfit_at_1024_px(params):
    loader = params["data"]["dataloader"]
    assert (loader["grid_h"], loader["grid_w"], loader["in_channels"]) == (64, 64, 64)
    assert (loader["text_seq_len"], loader["text_dim"]) == (256, 4096)
    assert loader["min_text_seq_len"] is None
    assert loader["drop_last"] is True
    assert loader["share_text_features"] is False
    scheduler = params["step_scheduler"]
    assert scheduler["max_steps"] == 60
    assert (scheduler["local_batch_size"], scheduler["global_batch_size"]) == (2, 16)


def test_the_recipe_accepts_the_dataloader(params):
    """The trainer's own path: params -> YAML -> AutoModel ConfigNode -> typed loader config."""
    pytest.importorskip("nemo_automodel")
    from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
    from nemo_automodel.recipes._typed_config import RecipeConfig

    from primus.backends.automodel.models.qwen_image_21.data.synthetic import (
        SyntheticQwenImage21DataloaderConfig,
    )

    yaml_path = export_params_to_yaml(params)
    try:
        cfg = parse_args_and_load_config(yaml_path, argv=[])
    finally:
        os.unlink(yaml_path)
    loader = RecipeConfig.resolve_diffusion_dataloader(cfg.get("data.dataloader"))
    assert isinstance(loader, SyntheticQwenImage21DataloaderConfig)
    assert (loader.num_samples, loader.grid_h, loader.text_seq_len, loader.min_text_seq_len) == (
        256,
        64,
        256,
        None,
    )
