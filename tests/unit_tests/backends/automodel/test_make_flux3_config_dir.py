###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the weightless FLUX.3 Image Klein base config-directory tool.

Needs the diffusers that has FLUX.3. Everything is built on the meta device, so
nothing is allocated.
"""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_flux3")

TOOL = Path(__file__).resolve().parents[4] / "tools" / "automodel" / "make_flux3_config_dir.py"

# The released base transformer, written out independently of the tool's constants.
RELEASED_BASE = {
    "in_channels": 128,
    "cond_in_channels": 128,
    "num_layers": 5,
    "num_single_layers": 28,
    "attention_head_dim": 128,
    "num_attention_heads": 24,
    "joint_attention_dim": 20480,
    "timestep_channels": 256,
    "mlp_ratio": 3.0,
    "axes_dims_rope": [32, 32, 32, 32],
    "rope_theta": 10000,
    "eps": 1e-06,
    "flow_map": False,
}


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("make_flux3_config_dir", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _written(out):
    return json.loads((out / "transformer" / "config.json").read_text())


def test_it_writes_the_released_base_config(tool, tmp_path):
    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out)]) == 0
    config = _written(out)
    assert {key: config[key] for key in RELEASED_BASE} == RELEASED_BASE
    assert config["_class_name"] == "Flux3Transformer2DModel"


def test_the_written_config_rebuilds_the_full_size_model(tool, tmp_path):
    import torch
    from diffusers import Flux3Transformer2DModel

    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out)]) == 0
    config = Flux3Transformer2DModel.load_config(str(out), subfolder="transformer")
    with torch.device("meta"):
        model = Flux3Transformer2DModel.from_config(config)
    assert sum(p.numel() for p in model.parameters()) == 5_538_458_368
    assert len(model.single_transformer_blocks) == 28
    assert len(model.txt_mode_blocks) == 5
    assert set(model.mode_blocks) == {"image", "image_cond"}


def test_overrides_shrink_the_model(tool, tmp_path):
    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out), "--overrides", '{"num_layers": 1, "num_single_layers": 4}']) == 0
    config = _written(out)
    assert (config["num_layers"], config["num_single_layers"]) == (1, 4)
    assert config["joint_attention_dim"] == 20480


@pytest.mark.parametrize("overrides", ['{"not_a_config_key": 1}', '{"flow_map": true}'])
def test_a_refused_override_fails_without_writing(tool, tmp_path, overrides):
    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out), "--overrides", overrides]) == 2
    assert not out.exists()


def test_the_overrides_must_be_a_json_object(tool, tmp_path):
    assert tool.main(["--out", str(tmp_path / "cfg"), "--overrides", "[1]"]) == 2
