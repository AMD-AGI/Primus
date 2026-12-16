###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""EP folded over data-parallel x context-parallel ranks: the mesh arithmetic and refusals in one process; the multi-process
equivalence cases and mutants run ``ep_cp_worker.py`` on gloo / CPU / fp32 (token-choice routing, a toy attention that needs the CP
group)."""

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
    resolve_dims,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_cp_worker as worker,
)


def _load(**sections):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(sections)
    options.validate()


def _validate(**kw):
    base = dict(ep=4, sharding="zero3", dp_replicate=1, cp=2, lora=False, quantized=False)
    base.update(kw)
    ep.validate_ep(**base)


# ---------------------------------------------------------------- mesh arithmetic


def test_ep_may_exceed_dp_shard_when_cp_ranks_are_folded():
    dims = resolve_dims(8, cp=4, ep=8)  # dp 2 x cp 4
    assert (dims.dp_shard, dims.cp, dims.ep, dims.ep_fold_size) == (2, 4, 8, 8)
    assert resolve_dims(8, cp=4, ep=4).ep == 4 and resolve_dims(8, cp=4, ep=2).ep == 2
    assert resolve_dims(4, cp=4, ep=4).dp_size == 1  # dp 1 x cp 4: ep 4 > dp 1


@pytest.mark.parametrize("world,cp,ep", [(8, 4, 16), (6, 2, 4), (12, 3, 8), (8, 2, 3)])
def test_ep_not_dividing_the_folded_rank_count_is_refused(world, cp, ep):
    with pytest.raises(ValueError, match="must divide the data-parallel size"):
        resolve_dims(world, cp=cp, ep=ep)


def test_the_folded_count_is_dp_times_cp():
    assert ParallelDims(2, 1, 2, ep=2).ep_fold_size == 4  # dp 2 x cp 2


# ---------------------------------------------------------------- refusals


def test_expert_choice_x_cp_is_refused_with_the_reason(fresh_options):
    _load(primus_diffusion_parallel={"sharding": "zero3"})
    with pytest.raises(ValueError, match="context parallelism.*expert-choice routing picks the top tokens"):
        _validate()
    _load(primus_diffusion_parallel={"sharding": "zero3"}, primus_diffusion_moe={"router": "expert_choice"})
    with pytest.raises(ValueError, match="context parallelism"):
        _validate()


def test_expert_choice_x_cp_is_refused_at_ep_size_1_for_a_model_with_moe_layers(fresh_options):
    """At ``ep_size: 1`` the model's own expert-choice layers run on the sequence shard of each CP rank: a silent routing change."""
    _load(primus_diffusion_parallel={"sharding": "zero3"})
    with pytest.raises(
        ValueError,
        match="a model with MoE layers is refused with context parallelism.*expert-choice routing picks the top tokens",
    ):
        _validate(ep=1, cp=2, moe=True)
    _validate(ep=1, cp=2)  # a model without MoE layers (Flux, Wan): the router option means nothing to it
    _validate(ep=1, cp=1, moe=True)  # no CP: nothing to refuse
    _load(
        primus_diffusion_parallel={"sharding": "zero3"},
        primus_diffusion_moe={"router": "token_choice", "expert_backend": "loop"},
    )
    _validate(ep=1, cp=2, moe=True)  # token choice routes every token on its own


def test_token_choice_x_cp_is_accepted(fresh_options):
    _load(
        primus_diffusion_parallel={"sharding": "zero3"},
        primus_diffusion_moe={"router": "token_choice", "expert_backend": "loop"},
    )
    _validate(world_size=4)
    _validate(ep=2, cp=4, world_size=4)


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(ep=3, world_size=4), "must divide the folded rank count"),
        (dict(ep=8, world_size=4), "must divide the folded rank count"),
        (dict(dp_replicate=2), "HSDP"),
    ],
)
def test_token_choice_x_cp_refusals(fresh_options, kw, match):
    _load(
        primus_diffusion_parallel={"sharding": "zero3"},
        primus_diffusion_moe={"router": "token_choice", "expert_backend": "loop"},
    )
    with pytest.raises(ValueError, match=match):
        _validate(**kw)


def test_num_experts_not_divisible_by_ep_is_still_refused_under_cp():
    from torch import nn

    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    class _Axis:
        def size(self):
            return 3

    moe = tc.TokenChoiceMoE(16, 12, tc.TokenChoiceConfig(8, 2))
    with pytest.raises(ValueError, match="not divisible by parallelism.ep_size"):
        tc.apply_token_choice_ep(nn.Sequential(moe), {"ep": _Axis()}, cp_group=object())


# ---------------------------------------------------------------- aux loss statistics over the CP group, one process


def test_the_aux_loss_with_cp_group_none_is_unchanged():
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    gate = tc.TokenChoiceGate(16, tc.TokenChoiceConfig(8, 2, aux_loss_coeff=0.1))
    x = torch.randn(24, 16)
    scores = gate.scores(x)
    load = torch.bincount(torch.topk(scores, 2).indices.flatten(), minlength=8)
    f = load.float() * 8 / (2 * 24)
    torch.testing.assert_close(gate.aux_loss(scores, load), (f * scores.mean(0)).sum())


# ---------------------------------------------------------------- multi-process equivalence and mutants

_EQUIV = [c for c in worker.CASES if not worker.CASES[c].get("mutant")]
_MUTANTS = [c for c in worker.CASES if worker.CASES[c].get("mutant")]


def _spawn(case, root=None):
    worker.spawn_case(case, root)


@pytest.mark.parametrize("case", _EQUIV)
def test_ep_folded_over_dp_x_cp_equals_the_unsharded_reference(case):
    """Loss, aux values, gate bias, every gradient at step 0 and every final weight equal the single-process run."""
    _spawn(case)


@pytest.mark.parametrize("case", _MUTANTS)
def test_mutants_are_killed(case):
    with tempfile.TemporaryDirectory() as root:
        _spawn(case, root)
        world = worker.case_world(case)
        survived = [r for r in range(world) if os.path.exists(os.path.join(root, f"survived_{r}"))]
        killed = [r for r in range(world) if os.path.exists(os.path.join(root, f"killed_{r}"))]
        assert killed and not survived, f"mutant {case}: killed on {killed}, survived on {survived}"


def test_the_cpu_launcher_runs_selected_cases_and_returns_zero(capsys):
    assert worker.main(["--device", "cpu", "--cases", "dp1_cp4_ep4"]) == 0
    assert "PASS dp1_cp4_ep4" in capsys.readouterr().out
