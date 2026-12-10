###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan head-sharded attention on CPU: gloo equivalence at tp 2 and 4 (fp32), the I2V attention, the
mutants that must be killed, and every head-sharding refusal (see ``tp_wan_heads_worker.py``)."""

import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import tp  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_wan_heads_worker as w,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world, tpd):
    mp.spawn(w.run, args=(world, _free_port(), case, tpd), nprocs=world, join=True)


@pytest.mark.parametrize("world,tpd", [(2, 2), (4, 4)])
def test_wan_head_sharding_output_loss_gradients_state_dict_and_placements_equal_the_single_process_model(
    world, tpd
):
    _spawn("equiv", world, tpd)


def test_wan_i2v_added_kv_attention_is_head_sharded_and_equal_to_the_single_process_model():
    _spawn("equiv_i2v", 2, 2)


@pytest.mark.parametrize("case", ["mut_norm", "mut_heads", "mut_sync"])
def test_mutants_without_the_norm_all_reduce_with_unrewritten_heads_or_with_a_summed_sync_are_killed(case):
    _spawn(case, 2, 2)


# ------------------------------------------------------------------ plan and refusals (no process group)
def _wan(**kw):
    return tm.TinyWan(**dict(w.CFG, **kw))


def test_the_wan_plan_shards_qkv_out_and_the_ffn_of_every_block():
    model = _wan()
    plan = model.tp_plan()
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    for b in range(w.CFG["num_layers"]):
        for a in ("attn1", "attn2"):
            for leaf in ("to_q", "to_k", "to_v"):
                assert isinstance(plan[f"blocks.{b}.{a}.{leaf}"], ColwiseParallel)
            assert isinstance(plan[f"blocks.{b}.{a}.to_out.0"], RowwiseParallel)
        assert isinstance(plan[f"blocks.{b}.ffn.net.0.proj"], ColwiseParallel)
    assert len(plan) == w.CFG["num_layers"] * (2 * 4 + 2)
    assert not any("add_k_proj" in n for n in plan)  # T2V: no image K/V
    assert any("blocks.0.attn2.add_k_proj" in n for n in _wan(**w.I2V_CFG_EXTRA).tp_plan())
    hp = model.tp_head_plan()
    assert hp.heads == w.H and "blocks.1.attn2" in hp.attention and "blocks.0.attn1.norm_k" in hp.norms


def test_legal_tp_for_wan_1_3b_is_2_or_4_and_8_is_refused_with_the_head_count():
    cfg = dict(
        patch_size=(1, 2, 2),
        num_attention_heads=12,
        attention_head_dim=128,
        in_channels=16,
        out_channels=16,
        text_dim=4096,
        freq_dim=256,
        ffn_dim=8960,
        num_layers=30,
    )
    with torch.device("meta"):
        model = tm.TinyWan(**cfg)
    for ok in (2, 4):
        assert tp.check_plan(model, ok)
    with pytest.raises(
        ValueError, match=r"attention heads 12 are not divisible by tp_size 8.*\[2, 3, 4, 6, 12\]"
    ):
        tp.check_plan(model, 8)


def test_heads_that_do_not_divide_by_tp_are_refused_even_when_every_linear_divides():
    model = _wan(num_attention_heads=6)  # inner 96 and ffn 48 divide by 4; 6 heads do not
    with pytest.raises(ValueError, match="attention heads 6 are not divisible by tp_size 4") as e:
        tp.check_plan(model, 4)
    assert "not divisible by tp_size 4" in str(e.value) and "to_q: out_features" not in str(e.value)
    with pytest.raises(ValueError, match="attention heads 4 are not divisible by tp_size 8"):
        tp.check_plan(_wan(), 8)


def test_local_heads_must_divide_by_the_ulysses_degree():
    assert tp.check_plan(_wan(), 2, ulysses=2)
    with pytest.raises(
        ValueError, match=r"local heads 2 \(= 4 / tp_size 2\) are not divisible by the Ulysses degree 4"
    ):
        tp.check_plan(_wan(), 2, ulysses=4)
    assert tp.check_plan(_wan(), 2, ulysses=1)


def test_dropout_above_zero_is_refused():
    model = _wan()
    model.blocks[0].attn1.to_out[1].p = 0.1
    with pytest.raises(ValueError, match=r"blocks.0.attn1.to_out.1: dropout p=0.1 is refused under TP"):
        tp.check_plan(model, 2)


def test_fused_projections_are_refused():
    model = _wan()
    model.blocks[0].attn1.fuse_projections()
    with pytest.raises(ValueError, match="blocks.0.attn1: fused QKV projections are refused"):
        tp.check_plan(model, 2)


def test_a_fused_across_heads_qk_norm_op_is_refused_because_it_would_normalise_the_local_slice():
    class FusedAcrossHeadsRMSNorm(
        torch.nn.RMSNorm
    ):  # stands in for Turbo's qk_rmsnorm_rope_across_heads module
        pass

    model = _wan()
    norm = model.blocks[1].attn2.norm_k
    model.blocks[1].attn2.norm_k = FusedAcrossHeadsRMSNorm(norm.normalized_shape, eps=norm.eps)
    with pytest.raises(
        ValueError, match=r"blocks.1.attn2.norm_k: is a FusedAcrossHeadsRMSNorm, not a plain nn.RMSNorm"
    ):
        tp.check_plan(model, 2)


def test_qwen_image_has_a_head_plan_that_keeps_attn_heads_and_sums_the_norm_gradients():
    model = tm.TinyQwenImage(**tm.QWEN_CONFIG)
    hp = model.tp_head_plan()
    assert (
        hp.rewrite_heads is False
        and not hp.norms
        and "transformer_blocks.1.attn.norm_added_k" in hp.partial_grad_norms
    )
    assert tp.check_plan(model, 2)
