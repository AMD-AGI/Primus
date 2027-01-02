# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""
Unit tests for Flux._init_single_block_linears_as_reference (single_block_reference_init).

The reference SingleStreamBlock applies xavier_uniform_ to its fused linear1 [3H + F, H] and
linear2 [H, H + F]; Primus holds those as four bf16 pieces. Every piece must follow U(-b, b)
with the fused bound b: right bound, right spread and no bias. The bias test is the one that
matters: Tensor.uniform_ drawn directly into a bf16 tensor has a mean of about -0.002 b.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.core.models.diffusion.flux.model import Flux

H, F = 1024, 4096  # the Flux 3072 / 12288 ratio, small enough for a CPU test


def _single_block(dtype):
    def lin(out_f, in_f):
        return SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(out_f, in_f, dtype=dtype)))

    return SimpleNamespace(
        self_attention=SimpleNamespace(linear_qkv=lin(3 * H, H), linear_proj=lin(H, H)),
        mlp=SimpleNamespace(linear_fc1=lin(F, H), linear_fc2=lin(H, F)),
    )


JOINT_SENTINEL = 7.0


def _init(dtype, n_single=8):
    torch.manual_seed(0)
    joint = _single_block(dtype)
    for p in joint_pieces(joint):
        p.data.fill_(JOINT_SENTINEL)
    blocks = [_single_block(dtype) for _ in range(n_single)]
    fake = SimpleNamespace(
        config=SimpleNamespace(num_joint_layers=1),
        transformer=SimpleNamespace(layers=[joint] + blocks),
    )
    Flux._init_single_block_linears_as_reference(fake)
    return blocks, joint


def joint_pieces(block):
    return [
        block.self_attention.linear_qkv.weight,
        block.self_attention.linear_proj.weight,
        block.mlp.linear_fc1.weight,
        block.mlp.linear_fc2.weight,
    ]


def _fused(blocks):
    linear1 = torch.cat(
        [
            torch.cat([b.self_attention.linear_qkv.weight, b.mlp.linear_fc1.weight]).float().flatten()
            for b in blocks
        ]
    )
    linear2 = torch.cat(
        [
            torch.cat([b.self_attention.linear_proj.weight, b.mlp.linear_fc2.weight], 1).float().flatten()
            for b in blocks
        ]
    )
    return linear1, linear2


def test_fused_xavier_bounds_spread_and_no_bias():
    blocks, _ = _init(torch.bfloat16)
    b1 = math.sqrt(6.0 / (H + 3 * H + F))  # linear1: fan_in H, fan_out 3H + F
    b2 = math.sqrt(6.0 / (H + F + H))  # linear2: fan_in H + F, fan_out H
    for w, b in zip(_fused(blocks), (b1, b2)):
        std = b / math.sqrt(3.0)
        # bf16 rounding of the fp32 draw can land one ulp beyond b
        assert w.abs().max().item() <= b * (1 + 2**-8)
        assert abs(w.std().item() / std - 1) < 2e-3
        # unbiased: within 4 standard errors (a bf16-native draw sits 11-22 out here)
        assert abs(w.mean().item()) < 4 * std / math.sqrt(w.numel())


def test_pieces_keep_their_dtype():
    for blk in _init(torch.bfloat16)[0]:
        for w in (
            blk.self_attention.linear_qkv.weight,
            blk.self_attention.linear_proj.weight,
            blk.mlp.linear_fc1.weight,
            blk.mlp.linear_fc2.weight,
        ):
            assert w.dtype == torch.bfloat16


def test_only_single_blocks_are_redrawn_and_blocks_are_independent():
    blocks, joint = _init(torch.bfloat16, n_single=2)
    assert not torch.equal(
        blocks[0].self_attention.linear_qkv.weight, blocks[1].self_attention.linear_qkv.weight
    )
    # the joint layer is a real block here, so redrawing it would show: it keeps its values
    for w in joint_pieces(joint):
        assert torch.all(w == JOINT_SENTINEL)


def _build_trainer(monkeypatch, **params):
    """A FluxPretrainTrainer with the Megatron base class stubbed out, as the trainer tests do."""
    from primus.backends.megatron.flux_pretrain_trainer import FluxPretrainTrainer

    def dummy_init(self, backend_args=None):
        self.backend_args = backend_args

    monkeypatch.setattr(
        "primus.backends.megatron.megatron_base_trainer.MegatronBaseTrainer.__init__", dummy_init
    )
    monkeypatch.setattr("primus.backends.megatron.flux_pretrain_trainer.log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr("primus.backends.megatron.diffusion_trainer.log_rank_0", lambda *a, **k: None)
    return FluxPretrainTrainer(backend_args=SimpleNamespace(**params))


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallelism_is_refused_at_trainer_startup(monkeypatch, tp):
    """The model cannot see the TP size (FluxConfig is never given it), so the trainer refuses."""
    with pytest.raises(ValueError, match="single_block_reference_init requires tensor_model_parallel_size=1"):
        _build_trainer(monkeypatch, single_block_reference_init=True, tensor_model_parallel_size=tp)


@pytest.mark.parametrize("pp", [2, 4])
def test_pipeline_parallelism_is_refused_at_trainer_startup(monkeypatch, pp):
    """The single blocks are picked by their position in the whole model, which PP splits by stage."""
    with pytest.raises(
        ValueError, match="single_block_reference_init requires pipeline_model_parallel_size=1"
    ):
        _build_trainer(monkeypatch, single_block_reference_init=True, pipeline_model_parallel_size=pp)


@pytest.mark.parametrize(
    "params",
    [
        {"single_block_reference_init": True, "tensor_model_parallel_size": 1},
        {"single_block_reference_init": True},
        {"single_block_reference_init": True, "tensor_model_parallel_size": None},
        {"single_block_reference_init": True, "pipeline_model_parallel_size": None},
        {"single_block_reference_init": False, "tensor_model_parallel_size": 2},
        {"single_block_reference_init": False, "pipeline_model_parallel_size": 2},
    ],
)
def test_other_settings_start_normally(monkeypatch, params):
    _build_trainer(monkeypatch, **params)


@pytest.mark.parametrize("value,expected", [(None, False), (False, False), (True, True)])
def test_the_key_reaches_the_flux_config(value, expected):
    from primus.backends.megatron.flux_pretrain_trainer import FluxPretrainTrainer

    params = dict(
        transformer_impl="local",
        num_joint_layers=1,
        num_single_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        num_layers=2,
    )
    if value is not None:
        params["single_block_reference_init"] = value
    config = FluxPretrainTrainer._build_flux_config_from_yaml(
        SimpleNamespace(backend_args=SimpleNamespace(**params))
    )
    assert config.single_block_reference_init is expected


def _fake_for_init_weights(flag, redraw):
    """Just enough of a Flux for ``Flux.init_weights`` to run on the CPU; ``redraw`` stands in for the redraw."""
    linear = lambda: torch.nn.Linear(4, 4)  # noqa: E731
    embedder = lambda: SimpleNamespace(in_layer=linear(), out_layer=linear())  # noqa: E731
    return SimpleNamespace(
        config=SimpleNamespace(single_block_reference_init=flag, num_joint_layers=0),
        img_embed=linear(),
        txt_embed=linear(),
        timestep_embedding=SimpleNamespace(time_embedding=embedder()),
        vector_embedding=embedder(),
        guidance_embed=False,
        transformer=SimpleNamespace(layers=[]),
        proj_out=linear(),
        norm_out=SimpleNamespace(
            adaLN_modulation=[linear()], norm=SimpleNamespace(reset_parameters=lambda: None)
        ),
        _init_mlpembedder=Flux._init_mlpembedder,
        _init_single_block_linears_as_reference=redraw,
    )


@pytest.mark.parametrize("flag,calls", [(False, 0), (True, 1)])
def test_init_weights_redraws_only_when_the_key_is_on(flag, calls):
    seen = []
    Flux.init_weights(_fake_for_init_weights(flag, lambda: seen.append(1)))
    assert len(seen) == calls


@pytest.mark.parametrize("flag", [False, True])
def test_init_weights_log_says_whether_the_draws_are_nemos(monkeypatch, flag):
    """With the key on the single blocks are redrawn, so the line must not call the whole init NeMo-matched."""
    lines = []
    monkeypatch.setattr("primus.core.utils.module_utils.log_rank_0", lines.append)

    Flux.init_weights(_fake_for_init_weights(flag, lambda: None))

    (line,) = [entry for entry in lines if entry.startswith("Applied custom weight initialization")]
    if flag:
        assert "NeMo RNG-matched except the single blocks, which single_block_reference_init redraws" in line
    else:
        assert "NeMo RNG-matched" in line
        # the redraw wording belongs to the key being on
        assert "except" not in line and "redraw" not in line and "single_block_reference_init" not in line
