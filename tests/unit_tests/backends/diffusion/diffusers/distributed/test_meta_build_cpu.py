###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The meta-device build through the real build hooks on 4 and 8 gloo processes (see ``meta_worker.py``): pipeline stages
x FSDP2 shards (Wan) and pipeline stages x expert parallelism x ``ep_shard`` (Nucleus-Image MoE). Every sharded
parameter gathered over its mesh equals the full model's seeded init bitwise, the hooks run on a meta model that is already
trimmed, and the first step equals the step of a stage built by materialising the whole meta model first."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    meta_worker,
)


def test_wan_pp2_x_fsdp2_stages_hold_their_blocks_sharded_with_the_full_models_weights():
    meta_worker.spawn_case("wan_pp2_fsdp2")


def test_wan_pp4_x_fsdp2_with_two_blocks_per_stage():
    meta_worker.spawn_case("wan_pp4_fsdp2")


def test_nucleus_pp2_x_ep2_builds_only_the_local_experts_and_equals_the_full_models_weights():
    meta_worker.spawn_case("nucleus_pp2_ep2")


def test_nucleus_pp2_x_ep2_x_ep_shard2_holds_expert_columns_of_the_full_models_rows():
    meta_worker.spawn_case("nucleus_pp2_ep2_shard2")


def test_nucleus_pp4_x_ep2_with_a_dense_only_first_stage():
    meta_worker.spawn_case("nucleus_pp4_ep2")


def test_wan_pp2_x_fsdp3_with_activation_checkpointing_and_uneven_non_empty_shards():
    meta_worker.spawn_case("wan_pp2_fsdp3_ac")


def test_nucleus_pp2_x_ep2_with_activation_checkpointing():
    meta_worker.spawn_case("nucleus_pp2_ep2_ac")


def test_token_choice_nucleus_pp2_x_ep2_builds_on_meta_and_equals_the_full_models_weights():
    """The token-choice swap (build hook 271) replaces the gate and class-swaps the experts on the meta model: the router weight and the
    expert rows still get the init of the non-meta build, bitwise, and no parameter is left without an init rule.
    """
    meta_worker.spawn_case("nucleus_tc_pp2_ep2")
