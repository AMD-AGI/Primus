###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Qwen-Image and Flux head-sharded attention (plans read from diffusers 0.43.0's ``_tp_plan``) on CPU: gloo equivalence
at tp 2 and 4 (fp32), the partial-gradient sum rule for the per-head norm weights, the mutants that must be killed and the
refusals (see ``tp_heads_models_worker.py``)."""

import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers import components  # noqa: E402,F401
from primus.backends.diffusion.diffusers.distributed import tp  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_heads_models_worker as w,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, world, tpd):
    mp.spawn(w.run, args=(world, _free_port(), case, tpd), nprocs=world, join=True)


@pytest.mark.parametrize("kind", ["qwen", "flux"])
@pytest.mark.parametrize("world,tpd", [(2, 2), (4, 4)])
def test_head_sharded_output_loss_gradients_state_dict_and_placements_equal_the_single_process_model(
    kind, world, tpd
):
    _spawn(f"equiv_{kind}", world, tpd)


@pytest.mark.parametrize(
    "case",
    [
        "mut_avg_qwen",
        "mut_avg_flux",
        "mut_nosync_qwen",
        "mut_nosync_flux",
        "mut_heads_qwen",
        "mut_noreduce_flux",
        "mut_gradavg_flux",
    ],
)
def test_mutants_averaging_the_partial_gradients_skipping_the_sync_or_the_reduce_are_killed(case):
    _spawn(case, 2, 2)


# ------------------------------------------------------------------ plans and refusals (no process group)
def test_the_qwen_plan_is_the_diffusers_tp_plan_read_as_data():
    from diffusers import QwenImageTransformer2DModel

    model = w._make("qwen")
    plan = model.tp_plan()
    assert set(QwenImageTransformer2DModel._tp_plan) >= {"transformer_blocks.*.attn.to_q"}
    for i in range(2):
        for leaf in ("attn.to_q", "attn.to_add_out", "img_mlp.net.2", "txt_mlp.net.0.proj"):
            assert f"transformer_blocks.{i}.{leaf}" in plan
    assert len(plan) == 2 * 12
    assert tp.check_plan(model, 2) and tp.check_plan(model, 4)


def test_the_flux_plan_has_packed_proj_out_and_every_block_attention():
    model = w._make("flux")
    plan, hp = model.tp_plan(), model.tp_head_plan()
    assert len(plan) == 2 * 12 + 2 * 4  # double: 8 attention + 4 ffn linears; single: to_q/k/v + proj_mlp
    assert (
        "single_transformer_blocks.1.proj_mlp" in plan and "single_transformer_blocks.1.proj_out" not in plan
    )
    assert dict(hp.packed_rowwise) == {
        "single_transformer_blocks.0.proj_out": (w.H * w.D, 4 * w.H * w.D),
        "single_transformer_blocks.1.proj_out": (w.H * w.D, 4 * w.H * w.D),
    }
    assert tp.check_plan(model, 2) and tp.check_plan(model, 4)


@pytest.mark.parametrize("kind", ["qwen", "flux"])
def test_heads_that_do_not_divide_by_tp_are_refused(kind):
    model = w._make(kind)
    with pytest.raises(ValueError, match="attention heads 4 are not divisible by tp_size 8"):
        tp.check_plan(model, 8)
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    odd = (
        tm.TinyQwenImage(**dict(tm.QWEN_CONFIG, num_attention_heads=6))
        if kind == "qwen"
        else type(model)(**dict(w._cfg("flux"), num_attention_heads=6))
    )
    with pytest.raises(ValueError, match="attention heads 6 are not divisible by tp_size 4"):
        tp.check_plan(odd, 4)


def test_a_diffusers_plan_entry_that_matches_nothing_or_has_an_unknown_style_raises():
    from primus.backends.diffusion.diffusers.distributed.tp_packed import (
        read_diffusers_tp_plan,
    )

    model = w._make("qwen")
    model._tp_plan = dict(type(model)._tp_plan, **{"nope.*.x": "colwise"})
    with pytest.raises(ValueError, match="matches no module"):
        read_diffusers_tp_plan(model)
    model._tp_plan = {"transformer_blocks.*.attn.to_q": "rowwise_split_input"}
    with pytest.raises(ValueError, match="unsupported style"):
        read_diffusers_tp_plan(model)


def test_the_packed_blocks_must_divide_by_tp():
    from primus.backends.diffusion.diffusers.distributed.tp_packed import check_packed

    lin = torch.nn.Linear(20, 4)
    assert check_packed("x", lin, (4, 16), 2) == []
    assert any("packed block 4 is not divisible" in e for e in check_packed("x", lin, (4, 16), 8))
    assert any("do not sum" in e for e in check_packed("x", lin, (4, 8), 2))
