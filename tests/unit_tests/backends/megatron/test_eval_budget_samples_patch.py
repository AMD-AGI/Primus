###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for the build_args patch that derives eval_iters from eval_budget_samples.

``eval_budget_samples`` is not a Megatron argument, and MegatronArgBuilder
drops every key Megatron's parser does not define. The runtime merges the
leftover Primus-only params into backend_args only *after* the build_args
phase, so a patch that read it straight off args would see it as unset and
silently leave eval_iters alone.
"""

from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest

from primus.backends.megatron.patches.args import eval_budget_samples_patches
from primus.backends.megatron.patches.args.eval_budget_samples_patches import (
    _eval_budget_samples_set,
    patch_eval_budget_samples,
)
from primus.backends.megatron.training.eval_budget import EvalCoverageError
from primus.core.patches import PatchContext

SPLIT_SAMPLES = 29696


@pytest.fixture(autouse=True)
def _silence_patch_logging():
    """The Primus logger is not initialised outside a real run."""
    with mock_patch.object(eval_budget_samples_patches, "log_kv_rank_0", lambda *a, **k: None):
        yield


def _megatron_args(**overrides):
    """backend_args as MegatronArgBuilder produces them: no Primus-only keys."""
    base = dict(
        data_parallel_size=8,
        micro_batch_size=64,
        global_batch_size=512,
        eval_global_batch_size=None,
        eval_micro_batch_size=None,
        eval_iters=32,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _ctx(args, **primus_only):
    module_config = SimpleNamespace(params=SimpleNamespace(**primus_only))
    return PatchContext(
        backend="megatron",
        phase="build_args",
        extra={"backend_args": args, "module_config": module_config},
    )


class TestCondition:
    def test_runs_only_when_eval_budget_samples_is_set(self):
        """Every other run, LLM or diffusion, keeps its eval_iters untouched."""
        assert _eval_budget_samples_set(_ctx(_megatron_args(), eval_budget_samples=SPLIT_SAMPLES))
        assert not _eval_budget_samples_set(_ctx(_megatron_args(), eval_budget_samples=None))
        assert not _eval_budget_samples_set(_ctx(_megatron_args()))


class TestPrimusOnlyKeysReachThePatch:
    def test_eval_budget_samples_from_module_config_derives_eval_iters(self):
        args = _megatron_args()

        patch_eval_budget_samples(_ctx(args, eval_budget_samples=SPLIT_SAMPLES))

        assert args.eval_iters == 58

    def test_a_budget_that_cannot_be_reached_is_refused(self):
        args = _megatron_args(global_batch_size=768)

        with pytest.raises(EvalCoverageError, match="not divisible by eval_global_batch_size"):
            patch_eval_budget_samples(_ctx(args, eval_budget_samples=SPLIT_SAMPLES))

        assert args.eval_iters == 32

    def test_the_validation_worker_count_is_left_to_the_dataloader_provider(self):
        """The patch only derives eval_iters; val_num_workers is checked where Energon loaders are built."""
        args = _megatron_args()

        patch_eval_budget_samples(_ctx(args, eval_budget_samples=SPLIT_SAMPLES, val_num_workers=8))

        assert args.eval_iters == 58

    def test_args_value_wins_over_module_config(self):
        args = _megatron_args(eval_budget_samples=SPLIT_SAMPLES)

        patch_eval_budget_samples(_ctx(args, eval_budget_samples=512))

        assert args.eval_budget_samples == SPLIT_SAMPLES
        assert args.eval_iters == 58

    def test_counts_in_evaluation_global_batches(self):
        args = _megatron_args(eval_global_batch_size=1024, eval_micro_batch_size=128)

        patch_eval_budget_samples(_ctx(args, eval_budget_samples=SPLIT_SAMPLES))

        assert args.eval_iters == 29

    def test_without_eval_budget_samples_eval_iters_is_left_alone(self):
        args = _megatron_args(eval_iters=58)

        patch_eval_budget_samples(_ctx(args))

        assert args.eval_iters == 58

    def test_no_backend_args_is_a_no_op(self):
        patch_eval_budget_samples(PatchContext(backend="megatron", phase="build_args", extra={}))
