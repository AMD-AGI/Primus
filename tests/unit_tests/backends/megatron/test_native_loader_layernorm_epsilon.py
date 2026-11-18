###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""HF ``rms_norm_eps`` reaches Megatron as ``layernorm_epsilon`` in the native loaders.

Megatron generates ``--norm-epsilon`` from ``TransformerConfig.layernorm_epsilon``, so the
args namespace has no ``norm_epsilon`` for anything to read: setting that attribute left
every converted checkpoint with the 1e-5 default, whatever the HF model used.
"""

import ast
import importlib
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

# distinct from every loader default (1e-5, 1e-6), so a lost value cannot look right
EPS = 2.5e-7

_BASE = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "max_position_embeddings": 128,
    "intermediate_size": 128,
    "rms_norm_eps": EPS,
}
_DEEPSEEK = dict(
    _BASE,
    vocab_size=256,
    kv_lora_rank=16,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    v_head_dim=8,
    n_routed_experts=4,
    num_experts_per_tok=2,
)
_CASES = [
    pytest.param("llama", _BASE, id="llama"),
    pytest.param("qwen3", _BASE, id="qwen3"),
    pytest.param("deepseek", _DEEPSEEK, id="deepseek"),
]


@pytest.fixture
def fake_megatron_arguments(monkeypatch):
    """Megatron's argument module needs a GPU to import, and these loaders only set attributes."""
    arguments = types.ModuleType("megatron.training.arguments")
    arguments.add_megatron_arguments = lambda parser: parser
    arguments.validate_args = lambda m, *a, **k: m
    for name, module in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.training", types.ModuleType("megatron.training")),
        ("megatron.training.arguments", arguments),
    ):
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)


def _loader_args():
    return Namespace(
        hf_dir="hf",
        save_dir="out",
        dtype="bf16",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        ckpt_format="torch_dist",
        seq_length=128,
        make_vocab_size_divisible_by=128,
    )


@pytest.mark.parametrize("family, hf_cfg", _CASES)
def test_derived_fields_name_the_megatron_field(family, hf_cfg):
    conv = importlib.import_module(f"primus.backends.megatron.checkpoint.native_loader_{family}")
    fields = conv.derive_megatron_fields(dict(hf_cfg))
    assert fields["layernorm_epsilon"] == EPS
    assert "norm_epsilon" not in fields


@pytest.mark.parametrize("family, hf_cfg", _CASES)
def test_build_margs_sets_layernorm_epsilon_on_the_megatron_args(family, hf_cfg, fake_megatron_arguments):
    conv = importlib.import_module(f"primus.backends.megatron.checkpoint.native_loader_{family}")
    margs = conv.build_margs(conv.derive_megatron_fields(dict(hf_cfg)), _loader_args())
    assert margs.layernorm_epsilon == EPS
    assert not hasattr(margs, "norm_epsilon")


def test_megatron_norm_epsilon_flag_is_the_layernorm_epsilon_field():
    # the premise of the rename, read from the pinned Megatron source (no import: that needs a GPU)
    source = (
        Path(__file__).resolve().parents[4]
        / "third_party/Megatron-LM/megatron/core/transformer/transformer_config.py"
    )
    if not source.exists():
        pytest.skip("Megatron-LM submodule is not checked out")
    tree = ast.parse(source.read_text())
    config = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TransformerConfig")
    fields = {
        n.target.id: ast.get_source_segment(source.read_text(), n)
        for n in config.body
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    }
    assert "--norm-epsilon" in fields["layernorm_epsilon"]
    assert "norm_epsilon" not in fields
