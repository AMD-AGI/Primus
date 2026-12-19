###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DeepSpeed adapter registration, trainer loading, version gating and YAML wiring."""

import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_registry_resolves_deepspeed_adapter():
    from primus.backends.deepspeed.deepspeed_adapter import DeepSpeedAdapter
    from primus.core.backend.backend_registry import BackendRegistry

    adapter = BackendRegistry.get_adapter("deepspeed")
    assert isinstance(adapter, DeepSpeedAdapter)
    assert adapter.third_party_dir_name == "DeepSpeed"


def test_load_trainer_class():
    from primus.backends.deepspeed.deepspeed_adapter import DeepSpeedAdapter

    adapter = DeepSpeedAdapter()
    cls = adapter.load_trainer_class("pretrain")
    assert cls.__name__ == "DeepSpeedPretrainTrainer"
    with pytest.raises(ValueError, match="unsupported stage"):
        adapter.load_trainer_class("sft")


@pytest.mark.parametrize("version, ok", [("0.20.2", True), ("0.20.2+df62f05", True), ("0.0.0", False), ("0.18.1", False)])
def test_detect_backend_version_gates_series(monkeypatch, version, ok):
    from primus.backends.deepspeed.deepspeed_adapter import DeepSpeedAdapter

    monkeypatch.setitem(sys.modules, "deepspeed", types.SimpleNamespace(__version__=version))
    if ok:
        assert DeepSpeedAdapter().detect_backend_version() == version
    else:
        with pytest.raises(RuntimeError, match="0.20"):
            DeepSpeedAdapter().detect_backend_version()


def test_example_config_resolves_to_deepspeed_params(monkeypatch, tmp_path):
    monkeypatch.setenv("PRIMUS_WORKSPACE", str(tmp_path))  # config loading creates the workspace dir
    from primus.backends.deepspeed.argument_builder import build_deepspeed_args
    from primus.core.config.primus_config import get_module_config, load_primus_config

    cfg = load_primus_config(REPO_ROOT / "examples/deepspeed/configs/MI355X/qwen3_30B_A3B-BF16-pretrain.yaml", None)
    mod = get_module_config(cfg, "pre_trainer")
    assert mod.framework == "deepspeed"
    args = build_deepspeed_args(mod.params, world_size=8)
    assert args.hf_config["model_type"] == "qwen3_moe"
    assert args.hf_config["num_experts"] == 128
    assert args.micro_batch_size == 4 and args.global_batch_size == 256
    assert args.gradient_accumulation_steps == 8
    assert args.zero_stage == 1
    assert args.autoep_enabled is True and args.expert_parallel_size == 8
    assert args.autoep_compile_non_moe is True
    assert args.ds_config["expert_parallel"] == {"enabled": True, "autoep_size": 8, "gate_up_impl": "fused"}
    assert args.ds_config["compile"] == {"autoep_non_moe": True}
    assert args.lr == 1e-5 and args.lr_warmup_iters == 2
    assert args.init_method_std == 0.008


def test_pinned_submodule_is_v0_20_2():
    lock = (REPO_ROOT / "primus/_thirdparty.lock").read_text()
    assert "third_party/DeepSpeed" in lock
    assert "df62f05630635be9288d1291c791e80b555d6c29" in lock  # v0.20.2
