###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Tests for the shared evaluation budget derivation.

The worked shape is a 29,696-sample validation split (the Flux text-to-image
one) at global batch 512, micro batch 64, data parallel 8: 58 batches per
rank. Energon reads all of it with 0, 1, 2, 29 or 58 validation workers per
rank, and silently reads 27,776 samples with 16 workers and 28,928 with 8.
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
    assert_mlperf_timestep_source,
    assert_val_worker_divisibility,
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
        assert_val_worker_divisibility(_args(val_num_workers=workers))

    @pytest.mark.parametrize(
        "workers, observed",
        [
            (16, 27776),
            (8, 28928),
        ],
    )
    def test_rejects_worker_counts_that_under_read(self, workers, observed):
        with pytest.raises(EvalCoverageError, match="silently read fewer") as excinfo:
            assert_val_worker_divisibility(_args(val_num_workers=workers))

        message = str(excinfo.value)
        assert f"val_num_workers       = {workers}" in message
        assert "batches per rank      = 58" in message
        # The error must offer a way out, not just refuse.
        assert "Valid val_num_workers for this shape: [0, 1, 2, 29, 58]" in message

    def test_default_worker_count_does_not_divide_by_zero(self):
        """max(1, val_num_workers) is what keeps the default of 0 usable."""
        assert_val_worker_divisibility(_args(val_num_workers=0))

    def test_the_gtp_axis_shrinks_the_per_rank_quota(self):
        """Every GTP peer reads its own microbatch, so a rank runs fewer of them.

        Data parallel 2, GTP 2, micro batch 1, global batch 8: one iteration is
        2 microbatches per rank, and 4 workers cannot split 2 batches. A check
        that left the GTP width out would see 4 and pass.
        """
        args = _args(
            data_parallel_size=2,
            gtp_weight_remat_size=2,
            micro_batch_size=1,
            global_batch_size=8,
            eval_iters=1,
            val_num_workers=4,
        )

        with pytest.raises(EvalCoverageError, match="silently read fewer than 8 samples") as excinfo:
            assert_val_worker_divisibility(args)

        message = str(excinfo.value)
        assert "microbatches per rank = 2 per iteration" in message
        assert "batches per rank      = 2" in message
        assert "Valid val_num_workers for this shape: [0, 1, 2]" in message

    @pytest.mark.parametrize("workers", [0, 1, 2])
    def test_the_gtp_axis_accepts_the_workers_that_split_the_quota(self, workers):
        assert_val_worker_divisibility(
            _args(
                data_parallel_size=2,
                gtp_weight_remat_size=2,
                micro_batch_size=1,
                global_batch_size=8,
                eval_iters=1,
                val_num_workers=workers,
            )
        )

    def test_the_quota_is_eval_iters_times_the_microbatches_of_an_iteration(self):
        """3 iterations x 4 microbatches = 12 batches: 4 workers split it, 5 do not."""
        shape = dict(data_parallel_size=2, micro_batch_size=1, global_batch_size=8, eval_iters=3)
        assert_val_worker_divisibility(_args(val_num_workers=4, **shape))
        with pytest.raises(EvalCoverageError, match="batches per rank      = 12"):
            assert_val_worker_divisibility(_args(val_num_workers=5, **shape))


class TestMlperfTimestepSource:
    """The one combination that reports a plausible number instead of failing.

    Injected timesteps give a correct-looking loss whatever fraction of the
    split was read, so under mlperf_mode the setting is refused rather than
    trusted to the recipe. trainer_base.yaml still defaults to equidistant,
    which the non-MLPerf diffusion recipes depend on.
    """

    def test_an_mlperf_run_on_dataset_timesteps_is_accepted(self):
        assert_mlperf_timestep_source(_args(mlperf_mode=True, eval_timestep_source="dataset"))

    @pytest.mark.parametrize("source", ["equidistant", "dataset", None])
    def test_a_non_mlperf_run_is_left_alone(self, source):
        assert_mlperf_timestep_source(_args(mlperf_mode=False, eval_timestep_source=source))

    def test_a_run_that_never_set_mlperf_mode_is_left_alone(self):
        """Recipes with no annotated split keep running unchanged."""
        assert_mlperf_timestep_source(_args(eval_timestep_source="equidistant"))

    def test_an_mlperf_run_on_injected_timesteps_is_refused(self):
        args = _args(mlperf_mode=True, eval_timestep_source="equidistant")

        with pytest.raises(EvalCoverageError, match="eval_timestep_source is 'equidistant'") as excinfo:
            assert_mlperf_timestep_source(args)

        # Refusing is only half of it: the message has to name the setting to
        # change and the config that produces shards the setting can be met on.
        message = str(excinfo.value)
        assert "eval_timestep_source: dataset" in message
        assert "mlperf_flux1_val.yaml" in message

    def test_an_absent_setting_fails_closed(self):
        """An MLPerf recipe that inherits nothing must not be read as 'dataset'."""
        with pytest.raises(EvalCoverageError, match="eval_timestep_source is None"):
            assert_mlperf_timestep_source(_args(mlperf_mode=True))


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

    def test_derivation_does_not_check_the_worker_count(self):
        """Only the Energon provider reads val_num_workers, and only it checks them.

        The derivation also runs for datasets that have no Energon workers, and
        in the build_args phase, before Megatron has computed the data-parallel
        layout the check needs.
        """
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=0, val_num_workers=8)
        assert resolve_eval_iters(args) == 58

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
            * args.data_parallel_size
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
        """128 covers the split exactly: 29 whole microbatches per rank, 29 workers.

        The worker check works from the evaluation width, not the training
        micro_batch_size of 32, which would have given 116 batches per rank.
        """
        args = _args(
            micro_batch_size=32,
            global_batch_size=256,
            eval_budget_samples=SPLIT_SAMPLES,
            eval_micro_batch_size=128,
            eval_global_batch_size=1024,
            val_num_workers=29,
        )
        args.eval_iters = resolve_eval_iters(args)

        assert_val_worker_divisibility(args)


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

    def test_an_indivisible_budget_is_refused_with_its_own_reason(self):
        """The derivation failed because the budget cannot be reached, not because it did not run.

        A patch failure is only logged, so this guard is where the run stops;
        saying "did not take effect" here would send the reader to a log line
        that holds the real reason.
        """
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=32, global_batch_size=768)

        with pytest.raises(EvalCoverageError, match="not divisible by eval_global_batch_size") as excinfo:
            assert_eval_budget_samples_applied(args)

        assert "did not take effect" not in str(excinfo.value)
        assert "29184" in str(excinfo.value) and "29952" in str(excinfo.value)

    @pytest.mark.parametrize("eval_iters", [0, 32])
    def test_a_non_positive_budget_is_refused_with_its_own_reason(self, eval_iters):
        """Including a budget of 0 next to eval_iters 0, which would otherwise agree."""
        with pytest.raises(EvalCoverageError, match="must be positive"):
            assert_eval_budget_samples_applied(_args(eval_budget_samples=0, eval_iters=eval_iters))

    def test_uses_the_evaluation_global_batch(self):
        args = _args(eval_budget_samples=SPLIT_SAMPLES, eval_iters=29, eval_global_batch_size=1024)
        assert_eval_budget_samples_applied(args)
