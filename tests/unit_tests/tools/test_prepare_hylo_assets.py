###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[3] / "tools" / "hybrid" / "prepare_hylo_assets.py"


@pytest.fixture(scope="module")
def assets():
    spec = importlib.util.spec_from_file_location("prepare_hylo_assets", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_teachers_convert_to_the_legacy_torch_format(assets, monkeypatch, tmp_path):
    # The upcycler and the HyLo teacher loader read only legacy torch checkpoints.
    from primus.backends.megatron.checkpoint import native_convert_common as common
    from primus.backends.megatron.checkpoint import native_loader_llama

    calls = []
    monkeypatch.setattr(common, "ensure_megatron_on_path", lambda: None)
    monkeypatch.setattr(common, "apply_convert_patches", lambda **kwargs: None)
    monkeypatch.setattr(native_loader_llama, "convert", lambda *args, **kwargs: calls.append(kwargs))
    assets._convert(tmp_path / "hf", tmp_path / "megatron")
    assert len(calls) == 1
    assert calls[0]["ckpt_format"] == "torch"
    assert (calls[0]["tensor_parallel_size"], calls[0]["pipeline_parallel_size"]) == (1, 1)
