###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Tests for the shared evaluation budget derivation.

The worked shape is a 29,696-sample validation split (the Flux text-to-image
one) at global batch 512, micro batch 64, data parallel 8. Energon reads
all of it with 0, 1, 2, 29 or 58 validation workers per rank, and silently
reads 27,776 samples with 16 workers and 28,928 with 8.
"""

from types import SimpleNamespace

import pytest

from primus.backends.megatron.training.eval_batch import (
    get_eval_micro_batch_size,
    get_eval_num_microbatches,
)
from primus.backends.megatron.training.eval_budget import (
    DEFAULT_VAL_NUM_WORKERS,
    EvalCoverageError,
    assert_eval_budget_samples_applied,
    assert_val_worker_divisibility,
    get_data_parallel_size,
    get_val_num_workers,
    resolve_eval_iters,
)

SPLIT_SAMPLES = 29696


def _args(**overrides):
    base = dict(
        data_parallel_size=8,
        micro_batch_size=64,
        global_batch_size=512,
        eval_iters=58,
        eval_budget_samples=None,
        val_num_workers=0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestValNumWorkers:
    def test_defaults_to_zero_not_to_training_num_workers(self):
        args = _args(val_num_workers=None)
        args.num_workers = 16
        assert get_val_num_workers(args) == DEFAULT_VAL_NUM_WORKERS == 0

    def test_explicit_value_is_used(self):
        assert get_val_num_workers(_args(val_num_workers=2)) == 2

    def test_negative_rejected(self):
        with pytest.raises(EvalCoverageError, match="must be >= 0"):
            get_val_num_workers(_args(val_num_workers=-1))


class TestWorkerDivisibility:
    @pytest.mark.parametrize("workers", [0, 1, 2, 29, 58])
    def test_accepts_the_shapes_that_cover_the_set(self, workers):
        assert_val_worker_divisibility(_args(val_num_workers=workers), SPLIT_SAMPLES)

    @pytest.mark.parametrize(
        "workers, observed",
        [
            (16, 27776),
            (8, 28928),
        ],
    )
    def test_rejects_worker_counts_that_under_read(self, workers, observed):
        with pytest.raises(EvalCoverageError, match="silently read fewer") as excinfo:
            assert_val_worker_divisibility(_args(val_num_workers=workers), SPLIT_SAMPLES)

        message = str(excinfo.value)
        assert f"val_num_workers     = {workers}" in message
        # The error must offer a way out, not just refuse.
        assert "Valid val_num_workers for this shape: [0, 1, 2, 29, 58]" in message

    def test_default_worker_count_does_not_divide_by_zero(self):
        """max(1, val_num_workers) is what keeps the default of 0 usable."""
        assert_val_worker_divisibility(_args(val_num_workers=0), SPLIT_SAMPLES)


class TestResolveEvalIters:
    def test_null_eval_budget_samples_leaves_eval_iters_alone(self):
        assert resolve_eval_iters(_args(eval_budget_samples=None)) is None

    def test_derives_from_samples(self):
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=0)
        assert resolve_eval_iters(args) == 58

    def test_agreeing_eval_iters_is_accepted(self):
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=58)
        assert resolve_eval_iters(args) == 58

    def test_eval_budget_samples_overrides_an_inherited_eval_iters(self):
        """eval_budget_samples wins rather than conflicting.

        trainer_base.yaml gives every module an eval_iters, and Megatron's
        parser defaults it too, so a recipe opting into eval_budget_samples always
        carries some inherited eval_iters as well. Treating that as a conflict
        would reject every such recipe at startup.
        """
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=10)
        assert resolve_eval_iters(args) == 58

    def test_override_holds_for_the_trainer_base_default(self):
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=32)
        assert resolve_eval_iters(args) == 58

    def test_indivisible_sample_count_reports_nearest_reachable(self):
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=0, global_batch_size=768)
        with pytest.raises(EvalCoverageError, match="not divisible by eval_global_batch_size") as excinfo:
            resolve_eval_iters(args)
        assert "29184" in str(excinfo.value) and "29952" in str(excinfo.value)

    def test_non_positive_sample_count_rejected(self):
        with pytest.raises(EvalCoverageError, match="must be positive"):
            resolve_eval_iters(_args(eval_budget_samples=0, eval_iters=0))

    def test_derivation_also_enforces_coverage(self):
        """Deriving a correct iteration count is not enough if workers under-read."""
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=0, val_num_workers=8)
        with pytest.raises(EvalCoverageError, match="silently read fewer"):
            resolve_eval_iters(args)

    def test_derivation_tracks_global_batch_size(self):
        """The point of eval_budget_samples: the same coverage at a different batch size."""
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=0, global_batch_size=1024)
        assert resolve_eval_iters(args) == 29


class TestBudgetReconstruction:
    """The sample count the dataloader reconstructs must be the one asked for.

    The validation set has to be sized with the evaluation microbatch size: a
    recipe overriding it evaluates at that width, so reaching for the training
    micro_batch_size understates the budget by the ratio between the two and
    then hands the wrong number to a divisibility check built from the eval
    width.
    """

    @staticmethod
    def _reconstruct(args) -> int:
        """The provider's arithmetic, in the terms eval_budget defines it."""
        eval_iters = resolve_eval_iters(args)
        return (
            eval_iters
            * get_eval_num_microbatches(args)
            * get_eval_micro_batch_size(args)
            * get_data_parallel_size(args)
        )

    @pytest.mark.parametrize(
        "eval_micro_batch_size, eval_global_batch_size",
        [(32, 256), (64, 512), (128, 1024)],
    )
    def test_reconstruction_is_exact(self, eval_micro_batch_size, eval_global_batch_size):
        args = _args(
            micro_batch_size=32,
            global_batch_size=256,
            eval_budget_samples=SPLIT_SAMPLES,
            eval_micro_batch_size=eval_micro_batch_size,
            eval_global_batch_size=eval_global_batch_size,
        )

        assert self._reconstruct(args) == SPLIT_SAMPLES

    def test_wider_eval_width_is_not_rejected(self):
        """128 covers the split exactly; only the understated count made it fail.

        29696 / (8 x 1 x 128) is 29 whole microbatches per rank. Reconstructing the
        budget from a training micro_batch_size of 32 instead gave 7424, which leaves
        a remainder of 256 against that same divisor and raised EvalCoverageError on
        a shape that reads every sample.
        """
        args = _args(
            micro_batch_size=32,
            global_batch_size=256,
            eval_budget_samples=SPLIT_SAMPLES,
            eval_micro_batch_size=128,
            eval_global_batch_size=1024,
        )

        assert_val_worker_divisibility(args, self._reconstruct(args))


class TestDataParallelSizeBeforeProcessGroups:
    """build_args runs before Megatron sets data_parallel_size."""

    def test_uses_the_value_when_megatron_has_set_it(self):
        assert get_data_parallel_size(_args(data_parallel_size=4)) == 4

    def test_derives_it_from_world_size_and_model_parallel_sizes(self):
        args = SimpleNamespace(
            world_size=64,
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            context_parallel_size=2,
        )
        assert get_data_parallel_size(args) == 8

    def test_does_not_guess_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("WORLD_SIZE", "16")
        with pytest.raises(EvalCoverageError, match="Cannot size the evaluation"):
            get_data_parallel_size(SimpleNamespace(tensor_model_parallel_size=4))

    def test_divides_out_the_gtp_weight_remat_axis(self):
        """Megatron's data_parallel_size excludes the GTP axis (world / (tp x pp x cp x gtp))."""
        args = SimpleNamespace(world_size=64, tensor_model_parallel_size=2, gtp_weight_remat_size=4)
        assert get_data_parallel_size(args) == 8

    def test_derives_gtp_from_the_weight_shards_before_megatron_does(self):
        """At build_args only the user-facing tensor_parallel_num_weight_shards is set."""
        args = SimpleNamespace(
            world_size=64, tensor_model_parallel_size=2, tensor_parallel_num_weight_shards=8
        )
        assert get_data_parallel_size(args) == 8

    def test_refuses_an_indivisible_layout(self):
        args = SimpleNamespace(world_size=6, tensor_model_parallel_size=4)
        with pytest.raises(EvalCoverageError, match="not divisible"):
            get_data_parallel_size(args)


class TestEvalSamplesApplied:
    """The guard that catches a build_args patch failure the runner swallowed."""

    def test_no_eval_budget_samples_is_not_checked(self):
        assert_eval_budget_samples_applied(_args(eval_budget_samples=None, eval_iters=3))

    def test_derived_budget_passes(self):
        assert_eval_budget_samples_applied(_args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=58))

    @pytest.mark.parametrize("eval_iters", [0, 32])
    def test_an_unapplied_derivation_is_refused(self, eval_iters):
        with pytest.raises(EvalCoverageError, match="did not take effect"):
            assert_eval_budget_samples_applied(
                _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=eval_iters)
            )

    def test_uses_the_evaluation_global_batch(self):
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=29, eval_global_batch_size=1024)
        assert_eval_budget_samples_applied(args)
