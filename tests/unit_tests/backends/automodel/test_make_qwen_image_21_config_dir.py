###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the weightless Qwen-Image-2.1 config-directory tool.

The tests that build a model need the diffusers that has Qwen-Image-2.1; the
refusal tests do not, because the tool refuses before it imports diffusers.
Everything is built on the meta device, so nothing is allocated.
"""

import importlib.util
import json
from pathlib import Path

import pytest


def _has_qwen_image_21():
    try:
        return importlib.util.find_spec("diffusers.models.transformers.transformer_qwenimage21") is not None
    except ModuleNotFoundError:
        return False


requires_qwen_image_21 = pytest.mark.skipif(
    not _has_qwen_image_21(), reason="diffusers has no Qwen-Image-2.1 transformer"
)

TOOL = Path(__file__).resolve().parents[4] / "tools" / "automodel" / "make_qwen_image_21_config_dir.py"

# The released transformer/config.json, written out independently of the tool's constants.
RELEASED = {
    "patch_size": 1,
    "in_channels": 64,
    "out_channels": 64,
    "num_layers": 32,
    "attention_head_dim": 128,
    "num_attention_heads": 32,
    "context_in_dim": 4096,
    "mlp_ratio": 3,
    "axes_dims_rope": [16, 56, 56],
    "eps": 1e-06,
    "causal_condition": True,
}


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("make_qwen_image_21_config_dir", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _written(out):
    return json.loads((out / "transformer" / "config.json").read_text())


@requires_qwen_image_21
def test_it_writes_the_released_config(tool, tmp_path):
    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out)]) == 0
    config = _written(out)
    assert {key: config[key] for key in RELEASED} == RELEASED
    assert config["_class_name"] == "QwenImage21Transformer2DModel"


@requires_qwen_image_21
def test_the_written_config_rebuilds_the_full_size_model(tool, tmp_path):
    import torch
    from diffusers import QwenImage21Transformer2DModel

    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out)]) == 0
    config = QwenImage21Transformer2DModel.load_config(str(out), subfolder="transformer")
    with torch.device("meta"):
        model = QwenImage21Transformer2DModel.from_config(config)
    # The size and tensor count of the released transformer weights' shard index (bf16).
    assert sum(p.numel() for p in model.parameters()) == 7_115_124_736
    assert len(model.state_dict()) == 297
    assert len(model.transformer_blocks) == 32


@requires_qwen_image_21
def test_overrides_shrink_the_model(tool, tmp_path):
    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out), "--overrides", '{"num_layers": 4}']) == 0
    config = _written(out)
    assert config["num_layers"] == 4
    assert config["context_in_dim"] == 4096


@pytest.mark.parametrize(
    "overrides",
    [
        '{"not_a_config_key": 1}',
        '{"causal_condition": false}',
        '{"causal_condition": "true"}',
        '{"patch_size": 2}',
        '{"num_layers": "32"}',
        '{"num_layers": true}',
        '{"mlp_ratio": 2.5}',
        '{"axes_dims_rope": [16, 56.0, 56]}',
        '{"axes_dims_rope": [64, 64]}',
        '{"num_layers": 0}',
        '{"num_attention_heads": 0}',
        '{"context_in_dim": -1}',
        '{"attention_head_dim": 32, "axes_dims_rope": [7, 13, 12]}',
        '{"attention_head_dim": 112, "axes_dims_rope": [0, 56, 56]}',
        '{"attention_head_dim": 64}',
        '{"out_channels": 16}',
        '{"eps": 0}',
        '{"eps": 0.0}',
        '{"eps": -1e-6}',
        '{"eps": NaN}',
    ],
)
def test_a_refused_override_fails_without_writing(tool, tmp_path, overrides):
    out = tmp_path / "cfg"
    assert tool.main(["--out", str(out), "--overrides", overrides]) == 2
    assert not out.exists()


def test_the_overrides_must_be_a_json_object(tool, tmp_path):
    assert tool.main(["--out", str(tmp_path / "cfg"), "--overrides", "[1]"]) == 2


def test_a_directory_holding_weights_is_refused(tool, tmp_path):
    snapshot = tmp_path / "snapshot" / "transformer"
    snapshot.mkdir(parents=True)
    (snapshot / "diffusion_pytorch_model-00001-of-00004.safetensors").write_bytes(b"")
    assert tool.main(["--out", str(snapshot.parent)]) == 2
    assert not (snapshot / "config.json").exists()


@requires_qwen_image_21
def test_a_config_that_reloads_differently_fails(tool, tmp_path, monkeypatch):
    from diffusers import QwenImage21Transformer2DModel

    load_config = QwenImage21Transformer2DModel.load_config

    def reload_with_a_default(*args, **kwargs):
        return {**load_config(*args, **kwargs), "num_layers": 7}

    monkeypatch.setattr(QwenImage21Transformer2DModel, "load_config", reload_with_a_default)
    assert tool.main(["--out", str(tmp_path / "cfg"), "--overrides", '{"num_layers": 4}']) == 1


def test_a_consistent_tiny_model_is_accepted(tool):
    config = tool.resolve_config(
        {
            "num_layers": 2,
            "num_attention_heads": 2,
            "attention_head_dim": 32,
            "axes_dims_rope": [8, 12, 12],
            "context_in_dim": 32,
            "in_channels": 8,
            "out_channels": 8,
            "mlp_ratio": 2,
            "eps": 1e-5,
        }
    )
    assert (config["attention_head_dim"], config["axes_dims_rope"], config["in_channels"]) == (
        32,
        [8, 12, 12],
        8,
    )
    assert config["causal_condition"] is True
