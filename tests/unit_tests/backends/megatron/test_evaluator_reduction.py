###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the validation reduction and the sample accounting around it.

These cover the code that produces the number the run actually reports. Two
properties matter and neither is visible from the per-microbatch loss function:
the reported loss must be a ratio of globally summed numerator and denominator
rather than an average of per-rank ratios, and the reduced denominator must
survive as a true sample count so an under-read can be detected instead of
being papered over with the count the configuration intended.
"""

import gc
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import primus.backends.megatron.training.eval_session as eval_session
from primus.backends.megatron.training.evaluator import (
    VAL_LOSS_KEY,
    _record_consumed_valid_samples,
    primus_evaluate,
    reduce_eval_losses,
)

GROUP = object()
EVALUATOR = "primus.backends.megatron.training.evaluator"


class FakeAllReduce:
    """Stand-in for the DP all-reduce that can add other ranks' contributions."""

    def __init__(self, other_ranks=()):
        self.other_ranks = other_ranks
        self.buffers = []
        self.groups = []

    def __call__(self, tensor, op=None, group=None):
        self.buffers.append(tensor.clone())
        self.groups.append(group)
        for contribution in self.other_ranks:
            tensor += torch.tensor(contribution, dtype=tensor.dtype, device=tensor.device)

    @property
    def call_count(self):
        return len(self.buffers)


def _accumulators(pairs):
    """Build the (numerator, denominator) dicts the eval loop accumulates."""
    numerators = {key: torch.tensor(num) for key, (num, _) in pairs.items()}
    denominators = {key: torch.tensor(float(den)) for key, (_, den) in pairs.items()}
    return numerators, denominators


class TestReduction:
    def test_loss_is_the_ratio_of_the_summed_pair(self):
        numerators, denominators = _accumulators({VAL_LOSS_KEY: (150.0, 300.0)})
        with patch("torch.distributed.all_reduce", FakeAllReduce()):
            losses, _ = reduce_eval_losses(numerators, denominators, GROUP)

        assert losses[VAL_LOSS_KEY].item() == pytest.approx(0.5)

    def test_ratio_of_sums_not_the_mean_of_per_rank_ratios(self):
        """Sample-weighted across ranks.

        Rank 0 reports 100/200 = 0.5 and rank 1 reports 900/100 = 9.0. The
        correct sample-weighted answer is 1000/300 = 3.33, not the 4.75 an
        average of the two per-rank ratios would give.
        """
        numerators, denominators = _accumulators({VAL_LOSS_KEY: (100.0, 200.0)})
        other_rank = FakeAllReduce(other_ranks=[[900.0, 100.0]])
        with patch("torch.distributed.all_reduce", other_rank):
            losses, _ = reduce_eval_losses(numerators, denominators, GROUP)

        assert losses[VAL_LOSS_KEY].item() == pytest.approx(1000.0 / 300.0, rel=1e-6)
        assert losses[VAL_LOSS_KEY].item() != pytest.approx((0.5 + 9.0) / 2)

    def test_one_reduction_no_matter_how_many_keys(self):
        numerators, denominators = _accumulators({"loss": (1.0, 2.0), "aux": (3.0, 4.0), "extra": (5.0, 6.0)})
        fake = FakeAllReduce()
        with patch("torch.distributed.all_reduce", fake):
            reduce_eval_losses(numerators, denominators, GROUP)

        assert fake.call_count == 1

    def test_no_per_value_host_sync_before_the_reduction(self, monkeypatch):
        """Packing must not read each accumulator back to the host (float() / .item())."""
        numerators, denominators = _accumulators({"loss": (1.0, 2.0), "aux": (3.0, 4.0)})

        def host_read(self, *args):
            raise AssertionError("an accumulator was read back to the host before the reduction")

        fake = FakeAllReduce()
        with patch("torch.distributed.all_reduce", fake):
            monkeypatch.setattr(torch.Tensor, "__float__", host_read)
            monkeypatch.setattr(torch.Tensor, "item", host_read)
            losses, _ = reduce_eval_losses(numerators, denominators, GROUP)
            monkeypatch.undo()

        assert fake.buffers[0].tolist() == [3.0, 4.0, 1.0, 2.0]
        assert losses["loss"].item() == pytest.approx(0.5)

    def test_python_number_accumulators_are_packed_too(self):
        """Keys whose loss function returns plain numbers still reduce in the same buffer."""
        fake = FakeAllReduce()
        with patch("torch.distributed.all_reduce", fake):
            losses, _ = reduce_eval_losses(
                {"aux": 3.0, "loss": torch.tensor(1.0)}, {"aux": 4, "loss": torch.tensor(2.0)}, GROUP
            )

        assert fake.buffers[0].tolist() == [3.0, 4.0, 1.0, 2.0]
        assert losses["aux"].item() == pytest.approx(0.75)

    def test_buffer_is_fp64(self):
        """bf16 accumulators must not decide the precision of the reported loss."""
        numerators = {VAL_LOSS_KEY: torch.tensor(150.0, dtype=torch.bfloat16)}
        denominators = {VAL_LOSS_KEY: torch.tensor(300.0, dtype=torch.bfloat16)}
        fake = FakeAllReduce()
        with patch("torch.distributed.all_reduce", fake):
            reduce_eval_losses(numerators, denominators, GROUP)

        assert fake.buffers[0].dtype == torch.float64

    def test_keys_are_packed_as_sorted_pairs(self):
        """Packing order is what lets one flat buffer be unpacked per key."""
        numerators, denominators = _accumulators({"loss": (1.0, 2.0), "aux": (3.0, 4.0)})
        fake = FakeAllReduce()
        with patch("torch.distributed.all_reduce", fake):
            reduce_eval_losses(numerators, denominators, GROUP)

        assert fake.buffers[0].tolist() == [3.0, 4.0, 1.0, 2.0]

    def test_each_key_keeps_its_own_ratio(self):
        numerators, denominators = _accumulators({"loss": (1.0, 2.0), "aux": (9.0, 3.0)})
        with patch("torch.distributed.all_reduce", FakeAllReduce()):
            losses, _ = reduce_eval_losses(numerators, denominators, GROUP)

        assert losses["loss"].item() == pytest.approx(0.5)
        assert losses["aux"].item() == pytest.approx(3.0)

    def test_empty_denominator_yields_zero_rather_than_nan(self):
        numerators, denominators = _accumulators({VAL_LOSS_KEY: (0.0, 0)})
        with patch("torch.distributed.all_reduce", FakeAllReduce()):
            losses, observed = reduce_eval_losses(numerators, denominators, GROUP)

        assert losses[VAL_LOSS_KEY].item() == 0.0
        assert not torch.isnan(losses[VAL_LOSS_KEY])
        assert observed == 0

    def test_result_is_a_zero_dim_tensor(self):
        """Megatron's evaluate_and_print_results and the benchmark logger call .item()."""
        numerators, denominators = _accumulators({VAL_LOSS_KEY: (1.0, 2.0)})
        with patch("torch.distributed.all_reduce", FakeAllReduce()):
            losses, _ = reduce_eval_losses(numerators, denominators, GROUP)

        assert losses[VAL_LOSS_KEY].shape == ()
        assert losses[VAL_LOSS_KEY].dtype == torch.float32

    def test_reduces_over_the_group_it_was_given(self):
        numerators, denominators = _accumulators({VAL_LOSS_KEY: (1.0, 2.0)})
        fake = FakeAllReduce()
        with patch("torch.distributed.all_reduce", fake):
            reduce_eval_losses(numerators, denominators, GROUP)

        assert fake.groups == [GROUP]


class TestObservedSampleCount:
    def test_is_the_globally_summed_denominator(self):
        """29,696 total across 8 ranks of 3,712."""
        numerators, denominators = _accumulators({VAL_LOSS_KEY: (2000.0, 3712)})
        seven_more = FakeAllReduce(other_ranks=[[2000.0, 3712.0]] * 7)
        with patch("torch.distributed.all_reduce", seven_more):
            _, observed = reduce_eval_losses(numerators, denominators, GROUP)

        assert observed == 29696

    def test_is_an_integer_not_a_float(self):
        numerators, denominators = _accumulators({VAL_LOSS_KEY: (1.0, 512)})
        with patch("torch.distributed.all_reduce", FakeAllReduce()):
            _, observed = reduce_eval_losses(numerators, denominators, GROUP)

        assert isinstance(observed, int)

    def test_absent_without_the_val_loss_key(self):
        """A microbatch-counting metric shape must not masquerade as a count."""
        numerators, denominators = _accumulators({"lm loss": (1.0, 2.0)})
        with patch("torch.distributed.all_reduce", FakeAllReduce()):
            _, observed = reduce_eval_losses(numerators, denominators, GROUP)

        assert observed is None


class TestConsumedValidSamples:
    """The accounting that turns a short read into a failure instead of a log line.

    The counter itself always advances by the configured count, on every rank;
    the observed count only checks it.
    """

    @staticmethod
    def _args(consumed=0):
        return SimpleNamespace(consumed_valid_samples=consumed)

    @staticmethod
    def _record(args, observed, eval_iters=58, eval_batch_size=512, cp_size=1):
        with patch(
            "primus.backends.megatron.training.evaluator.parallel_state." "get_context_parallel_world_size",
            return_value=cp_size,
        ):
            _record_consumed_valid_samples(args, observed, eval_iters, eval_batch_size)

    def test_full_coverage_advances_by_the_configured_count(self):
        args = self._args()
        self._record(args, observed=29696)

        assert args.consumed_valid_samples == 29696

    def test_accumulates_across_evaluations(self):
        args = self._args(consumed=29696)
        self._record(args, observed=29696)

        assert args.consumed_valid_samples == 2 * 29696

    def test_under_read_is_an_error_naming_the_shortfall(self):
        """What 16 validation workers per rank read of a 29,696-sample split."""
        args = self._args()
        with pytest.raises(RuntimeError, match="read 27776 samples"):
            self._record(args, observed=27776)

    def test_under_read_error_points_at_the_worker_count(self):
        args = self._args()
        with pytest.raises(RuntimeError, match="val_num_workers"):
            self._record(args, observed=27776)

    def test_under_read_still_advances_by_the_configured_count(self):
        """Ranks that cannot see the observed count advance by the configured one."""
        args = self._args()
        with pytest.raises(RuntimeError):
            self._record(args, observed=27776)

        assert args.consumed_valid_samples == 29696

    def test_every_rank_advances_identically_whether_or_not_it_sees_the_count(self):
        """The loss stage and the other pipeline stages must not drift apart."""
        loss_stage, other_stage = self._args(consumed=100), self._args(consumed=100)
        self._record(loss_stage, observed=29696)
        self._record(other_stage, observed=None)

        assert loss_stage.consumed_valid_samples == other_stage.consumed_valid_samples == 100 + 29696

    def test_over_read_is_also_an_error(self):
        """Double-counting is as wrong as under-counting, and just as silent."""
        args = self._args()
        with pytest.raises(RuntimeError, match="read 59392 samples"):
            self._record(args, observed=2 * 29696)

    def test_context_parallelism_counts_each_sample_once(self):
        """Every CP rank of a sample reports it, so the reduced count is cp_size times too large."""
        args = self._args()
        with patch("primus.backends.megatron.training.evaluator.log_rank_0") as log:
            self._record(args, observed=2 * 29696, cp_size=2)

        assert args.consumed_valid_samples == 29696
        assert "covered 29696 samples" in log.call_args[0][0]

    def test_context_parallelism_logs_a_mismatch_instead_of_raising(self):
        args = self._args()
        with patch("primus.backends.megatron.training.evaluator.log_rank_0") as log:
            self._record(args, observed=2 * 27776, cp_size=2)

        assert args.consumed_valid_samples == 29696
        assert "read 27776 samples" in log.call_args[0][0]
        assert "context_parallel_size=2" in log.call_args[0][0]

    def test_context_parallelism_logs_a_remainder_instead_of_flooring_it_silently(self):
        """A reduced count cp_size does not divide cannot be whole samples; say so."""
        args = self._args()
        with patch("primus.backends.megatron.training.evaluator.log_rank_0") as log:
            self._record(args, observed=2 * 29696 + 1, cp_size=2)

        messages = [call[0][0] for call in log.call_args_list]
        assert any("59393 is not a multiple of context_parallel_size=2" in m for m in messages)
        assert args.consumed_valid_samples == 29696

    def test_no_observation_falls_back_to_the_configured_budget(self):
        """Stages with no loss still have to advance the counter."""
        args = self._args()
        self._record(args, observed=None)

        assert args.consumed_valid_samples == 58 * 512

    def test_fallback_does_not_raise_on_a_mismatch_it_cannot_see(self):
        args = self._args()
        self._record(args, observed=None, eval_iters=1, eval_batch_size=7)

        assert args.consumed_valid_samples == 7


class TestPrimusEvaluate:
    """primus_evaluate end to end, over a real one-rank gloo group on CPU."""

    @pytest.fixture
    def process_group(self, tmp_path):
        import torch.distributed as dist

        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
        try:
            yield dist.group.WORLD
        finally:
            dist.destroy_process_group()
            # destroy_process_group only unregisters the group; its gloo threads stop
            # when the last reference goes. A reference left in a reference cycle
            # lives until the next garbage collection, which may then run in a
            # forked child (Energon's DataLoader workers call gc.collect()), where
            # the group's destructor waits for threads that were not forked and
            # hangs. Free it here, in this process.
            gc.collect()

    @staticmethod
    def _args(**overrides):
        base = dict(
            vision_pretraining=False,
            vision_pretraining_type=None,
            global_batch_size=8,
            micro_batch_size=4,
            eval_global_batch_size=None,
            eval_micro_batch_size=None,
            data_parallel_size=1,
            seq_length=16,
            decoder_seq_length=None,
            cuda_graph_impl="none",
            eval_iters=3,
            eval_budget_samples=None,
            empty_unused_memory_level=0,
            exit_duration_in_mins=None,
            consumed_valid_samples=0,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def _evaluate(self, args, process_group, microbatch_dicts, *, start_times=None, expect_timed_out=False):
        calls = []

        def forward_backward_func(**kwargs):
            calls.append(kwargs)
            return microbatch_dicts(kwargs)

        with patch(f"{EVALUATOR}.get_args", return_value=args), patch(f"{EVALUATOR}.get_timers"), patch(
            f"{EVALUATOR}.get_rerun_state_machine"
        ), patch(f"{EVALUATOR}.ft_integration"), patch(
            f"{EVALUATOR}.get_forward_backward_func", return_value=forward_backward_func
        ), patch(
            f"{EVALUATOR}.is_pipeline_stage_containing_loss", return_value=True
        ), patch(
            # A plain function, not a MagicMock(return_value=...): a mock sits in a
            # reference cycle and would keep the group alive after the test.
            "megatron.core.mpu.get_data_parallel_group",
            new=lambda *args, **kwargs: process_group,
        ), patch(
            f"{EVALUATOR}.parallel_state.get_context_parallel_world_size", return_value=1
        ), patch(
            f"{EVALUATOR}.get_train_start_time", side_effect=start_times
        ), patch(
            f"{EVALUATOR}.log_rank_0"
        ):
            losses, _, timed_out = primus_evaluate(
                forward_step_func=lambda *a, **k: None,
                data_iterator=None,
                model=[MagicMock()],
                process_non_loss_data_func=None,
                config=SimpleNamespace(timers=None),
            )
        assert timed_out == expect_timed_out
        return losses, calls

    def test_diffusion_samples_are_checked_against_the_observed_count(self, process_group):
        """Three iterations of two microbatches of 4 samples each: 24 samples."""
        args = self._args()

        def per_microbatch(kwargs):
            mbs = kwargs["micro_batch_size"]
            return [
                {VAL_LOSS_KEY: (torch.tensor(0.5 * mbs), torch.tensor(float(mbs)))}
                for _ in range(kwargs["num_microbatches"])
            ]

        losses, calls = self._evaluate(args, process_group, per_microbatch)

        assert [c["num_microbatches"] for c in calls] == [2, 2, 2]
        assert losses[VAL_LOSS_KEY].item() == pytest.approx(0.5)
        assert args.consumed_valid_samples == 24

    def test_a_time_limit_exit_counts_the_iterations_already_evaluated(self, process_group, monkeypatch):
        """Two of three iterations run before the time limit: 2 x 8 samples are consumed.

        A time-limited job checkpoints on this exit, and the counter is part of
        what it saves.
        """
        args = self._args(exit_duration_in_mins=1)
        # The time-limit flag is built on the GPU; the gloo group here is CPU only.
        real_tensor = torch.tensor
        monkeypatch.setattr(torch, "tensor", lambda *a, device=None, **k: real_tensor(*a, **k))

        def per_microbatch(kwargs):
            return [{VAL_LOSS_KEY: (torch.tensor(1.0), torch.tensor(4.0))} for _ in range(2)]

        # Within the limit after the first iteration, past it after the second.
        losses, calls = self._evaluate(
            args,
            process_group,
            per_microbatch,
            start_times=[time.time(), 0],
            expect_timed_out=True,
        )

        assert len(calls) == 2
        assert losses is None
        assert args.consumed_valid_samples == 2 * 8

    def test_a_short_read_fails_the_evaluation(self, process_group):
        args = self._args()

        def one_sample_short(kwargs):
            return [
                {VAL_LOSS_KEY: (torch.tensor(1.0), torch.tensor(3.0))},
                {VAL_LOSS_KEY: (torch.tensor(1.0), torch.tensor(4.0))},
            ]

        with pytest.raises(RuntimeError, match="read 21 samples"):
            self._evaluate(args, process_group, one_sample_short)

    def test_evaluation_batch_shape_comes_from_the_eval_settings(self, process_group):
        args = self._args(eval_global_batch_size=16, eval_micro_batch_size=8)

        def per_microbatch(kwargs):
            mbs = kwargs["micro_batch_size"]
            return [
                {VAL_LOSS_KEY: (torch.tensor(1.0 * mbs), torch.tensor(float(mbs)))}
                for _ in range(kwargs["num_microbatches"])
            ]

        _, calls = self._evaluate(args, process_group, per_microbatch)

        assert {(c["num_microbatches"], c["micro_batch_size"]) for c in calls} == {(2, 8)}
        assert args.consumed_valid_samples == 48

    def test_llm_token_weighted_loss_is_unchanged(self, process_group):
        """The pretrain_gpt [loss_sum, num_tokens] shape: same ratio, configured sample count."""
        args = self._args()
        sums = iter([3.0, 5.0, 7.0, 11.0, 13.0, 17.0])
        tokens = iter([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

        def per_microbatch(kwargs):
            return [{"lm loss": torch.tensor([next(sums), next(tokens)])} for _ in range(2)]

        losses, _ = self._evaluate(args, process_group, per_microbatch)

        assert losses["lm loss"].item() == pytest.approx(56.0 / 210.0)
        assert args._eval_val_loss == pytest.approx(56.0 / 210.0)
        assert args.consumed_valid_samples == 24

    def test_an_unapplied_eval_budget_samples_is_refused_before_evaluating(self, process_group):
        args = self._args(eval_budget_samples=48, eval_iters=3)

        with pytest.raises(Exception, match="did not take effect"):
            self._evaluate(args, process_group, lambda kwargs: [])

    # Every evaluation must announce itself before it reads anything. The diffusion
    # trainer derives its validation RNG index from this signal, so that two
    # evaluations at the same training step -- the in-loop one that ends a run and
    # the one pretrain runs afterwards -- reproduce each other rather than drawing
    # fresh noise. That only holds if the evaluator opens a session, and the
    # trainer cannot tell that it failed to.

    @pytest.fixture(autouse=True)
    def _isolate_eval_session(self):
        """Driving primus_evaluate advances process-wide state."""
        saved = eval_session._eval_session
        yield
        eval_session._eval_session = saved

    def _sessions_seen(self, process_group):
        seen = []

        def per_microbatch(kwargs):
            seen.append(eval_session.current_eval_session())
            return [{VAL_LOSS_KEY: (torch.tensor(1.0), torch.tensor(4.0))} for _ in range(2)]

        self._evaluate(self._args(), process_group, per_microbatch)
        return seen

    def test_a_session_is_open_before_the_first_forward_step(self, process_group):
        before = eval_session.current_eval_session()

        seen = self._sessions_seen(process_group)

        assert seen, "the evaluation ran no forward steps"
        assert all(session > before for session in seen)

    def test_every_forward_step_of_one_evaluation_sees_the_same_session(self, process_group):
        assert len(set(self._sessions_seen(process_group))) == 1

    def test_consecutive_evaluations_open_different_sessions(self, process_group):
        first = self._sessions_seen(process_group)
        second = self._sessions_seen(process_group)

        assert set(first).isdisjoint(second)
