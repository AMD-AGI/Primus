###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The hybrid HF converters read the norm epsilon a checkpoint was trained with.

Megatron's ``--norm-epsilon`` flag sets ``layernorm_epsilon``, so that is the field a
checkpoint's saved ``args`` carries. ``norm_epsilon`` is only what older Primus configs
wrote, and nothing read it. The converters take ``layernorm_epsilon`` first, fall back to
``norm_epsilon`` for a namespace that lacks it, and use their own default last.
"""

import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("torch")

TOOLS = Path(__file__).resolve().parents[3] / "tools" / "hybrid"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


zebra = _load("convert_zebra_llama_to_hf")
mamba = _load("convert_mamba_hybrid_to_fla_hf")

# (what the checkpoint's args hold, what a converter must read)
_ORDER = [
    pytest.param({"layernorm_epsilon": 1e-6}, 1e-6, id="layernorm_epsilon-only"),
    # a checkpoint trained before the key was renamed carries both; training used the first
    pytest.param({"layernorm_epsilon": 1e-6, "norm_epsilon": 1e-5}, 1e-6, id="layernorm_epsilon-wins"),
    pytest.param(
        {"layernorm_epsilon": 1e-5, "norm_epsilon": 1e-6}, 1e-5, id="layernorm_epsilon-wins-at-default"
    ),
    pytest.param({"layernorm_epsilon": None, "norm_epsilon": 3e-6}, 3e-6, id="none-falls-back"),
    pytest.param({"norm_epsilon": 2e-6}, 2e-6, id="norm_epsilon-fallback"),
]


@pytest.mark.parametrize("ckpt_args, expected", _ORDER)
def test_zebra_converter_reads_layernorm_epsilon_first(ckpt_args, expected):
    cli = Namespace(hidden_size=64, num_layers=2, num_attention_heads=4, vocab_size=128)
    config = zebra.create_config_from_checkpoint({"args": Namespace(**ckpt_args)}, cli)
    assert config["layernorm_epsilon"] == expected


def test_zebra_converter_defaults_when_the_checkpoint_has_no_epsilon():
    cli = Namespace(hidden_size=64, num_layers=2, num_attention_heads=4, vocab_size=128)
    config = zebra.create_config_from_checkpoint({"args": Namespace()}, cli)
    assert config["layernorm_epsilon"] == 1e-5


@pytest.mark.parametrize("ckpt_args, expected", _ORDER)
def test_mamba_converter_reads_layernorm_epsilon_first(ckpt_args, expected):
    primus_args = mamba.primus_args_from_checkpoint(
        Namespace(hidden_size=64, ffn_hidden_size=128, **ckpt_args)
    )
    cfg = mamba.build_fla_config(primus_args, base_attn_cfg={})
    assert cfg["norm_eps"] == expected


def test_mamba_converter_defaults_when_the_checkpoint_has_no_epsilon():
    primus_args = mamba.primus_args_from_checkpoint(Namespace(hidden_size=64, ffn_hidden_size=128))
    assert mamba.build_fla_config(primus_args, base_attn_cfg={})["norm_eps"] == 1e-6
    assert mamba.primus_args_from_checkpoint(None) == {}
