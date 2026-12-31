###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Evaluation with its own batch shape (eval_global_batch_size / eval_micro_batch_size).

Covers the shape helpers, the evaluation loop (one GPU, a stand-in schedule), and the
Primus loaders that size the validation set: the MLPerf validation sampling patch and the
Energon and synthetic dataset providers.
"""

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.training.eval_batch import (
    eval_micro_batch_size_scope,
    get_eval_global_batch_size,
    get_eval_micro_batch_size,
    get_eval_num_microbatches,
)


def _args(**overrides):
    base = dict(
        micro_batch_size=4,
        global_batch_size=8,
        eval_micro_batch_size=None,
        eval_global_batch_size=None,
        data_parallel_size=1,
        gtp_weight_remat_size=1,
        eval_iters=3,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestShapeHelpers:
    def test_defaults_to_the_training_shape(self):
        args = _args()
        assert get_eval_micro_batch_size(args) == 4
        assert get_eval_global_batch_size(args) == 8
        assert get_eval_num_microbatches(args) == 2

    def test_missing_attributes_default_too(self):
        args = SimpleNamespace(micro_batch_size=2, global_batch_size=16, data_parallel_size=2)
        assert get_eval_micro_batch_size(args) == 2
        assert get_eval_global_batch_size(args) == 16
        assert get_eval_num_microbatches(args) == 4

    def test_overrides(self):
        args = _args(eval_micro_batch_size=2, eval_global_batch_size=24, data_parallel_size=3)
        assert get_eval_micro_batch_size(args) == 2
        assert get_eval_global_batch_size(args) == 24
        assert get_eval_num_microbatches(args) == 4

    def test_gtp_weight_remat_peers_count_towards_the_breadth(self):
        assert get_eval_num_microbatches(_args(global_batch_size=16, gtp_weight_remat_size=2)) == 2

    def test_floor_divides_like_megatron_evaluate(self):
        # 12 // (4 * 1 * 2) = 1: the remainder is dropped, no error.
        args = _args(global_batch_size=12, micro_batch_size=4, gtp_weight_remat_size=2)
        assert get_eval_num_microbatches(args) == 1

    def test_zero_override_is_not_replaced_by_the_default(self):
        assert get_eval_micro_batch_size(_args(eval_micro_batch_size=0)) == 0


class TestEvalMicroBatchSizeScope:
    def test_sets_the_eval_value_and_restores_the_training_value(self):
        args = _args(eval_micro_batch_size=2)
        with eval_micro_batch_size_scope(args):
            assert args.micro_batch_size == 2
        assert args.micro_batch_size == 4

    def test_restores_on_exception(self):
        args = _args(eval_micro_batch_size=2)
        raised = False
        try:
            with eval_micro_batch_size_scope(args):
                raise RuntimeError("boom")
        except RuntimeError:
            raised = True
        assert raised
        assert args.micro_batch_size == 4

    @pytest.mark.parametrize("eval_size", [None, 4])
    def test_no_change_when_unset_or_equal(self, eval_size):
        args = _args(eval_micro_batch_size=eval_size)
        with eval_micro_batch_size_scope(args):
            assert args.micro_batch_size == 4
        assert args.micro_batch_size == 4

    def test_missing_eval_attribute_is_a_no_op(self):
        args = SimpleNamespace(micro_batch_size=3)
        with eval_micro_batch_size_scope(args):
            assert args.micro_batch_size == 3
        assert args.micro_batch_size == 3


class TestEvalMicroBatchSizeStartupCheck:
    @staticmethod
    def _validate(**overrides):
        from primus.backends.megatron.patches.args.rocm_arg_validation import (
            validate_eval_micro_batch_size,
        )

        validate_eval_micro_batch_size(
            _args(
                eval_micro_batch_size=2,
                turbo_sync_free_moe_stage=0,
                tp_comm_overlap=False,
                cuda_graph_impl="none",
                **overrides,
            )
        )

    def test_plain_run_passes(self):
        self._validate()

    @pytest.mark.parametrize(
        "overrides, option",
        [
            (dict(turbo_sync_free_moe_stage=2), "turbo_sync_free_moe_stage"),
            (dict(turbo_sync_free_moe_stage=3), "turbo_sync_free_moe_stage"),
            (dict(tp_comm_overlap=True), "tp_comm_overlap"),
            (dict(cuda_graph_impl="local"), "cuda_graph_impl=local"),
            (dict(cuda_graph_impl="transformer_engine"), "cuda_graph_impl=transformer_engine"),
        ],
    )
    def test_init_sized_buffers_are_rejected(self, overrides, option):
        from primus.backends.megatron.patches.args.rocm_arg_validation import (
            validate_eval_micro_batch_size,
        )

        base = dict(turbo_sync_free_moe_stage=0, tp_comm_overlap=False, cuda_graph_impl="none")
        base.update(overrides)
        with pytest.raises(ValueError, match=option):
            validate_eval_micro_batch_size(_args(eval_micro_batch_size=2, **base))

    @pytest.mark.parametrize("eval_size", [None, 4])
    def test_same_micro_batch_size_passes_with_the_options_on(self, eval_size):
        from primus.backends.megatron.patches.args.rocm_arg_validation import (
            validate_eval_micro_batch_size,
        )

        validate_eval_micro_batch_size(
            _args(
                eval_micro_batch_size=eval_size,
                turbo_sync_free_moe_stage=3,
                tp_comm_overlap=True,
                cuda_graph_impl="local",
            )
        )

    @pytest.mark.parametrize("stage, impl", [(1, "none"), (0, "full_iteration")])
    def test_stage_one_and_full_iteration_graphs_pass(self, stage, impl):
        from primus.backends.megatron.patches.args.rocm_arg_validation import (
            validate_eval_micro_batch_size,
        )

        validate_eval_micro_batch_size(
            _args(
                eval_micro_batch_size=2,
                turbo_sync_free_moe_stage=stage,
                tp_comm_overlap=False,
                cuda_graph_impl=impl,
            )
        )


# ---------------------------------------------------------------------------
# primus_evaluate
# ---------------------------------------------------------------------------

SAMPLES = 48
SAMPLE_DIM = 5


def _samples():
    gen = torch.Generator().manual_seed(1234)
    return torch.randn(SAMPLES, SAMPLE_DIM, generator=gen, dtype=torch.float64)


def _batches(samples, micro_batch_size):
    """Cyclic stream of microbatches over `samples`, in order."""
    while True:
        for start in range(0, SAMPLES, micro_batch_size):
            yield samples[start : start + micro_batch_size].cuda()


class _Schedule:
    """Stand-in for Megatron's forward-only schedule: records the shape it is asked
    for and returns a sample-weighted [numerator, denominator] per microbatch."""

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        forward_step_func,
        data_iterator,
        model,
        num_microbatches,
        seq_length,
        micro_batch_size,
        decoder_seq_length,
        forward_only,
        collect_non_loss_data=False,
        **kwargs,
    ):
        self.calls.append((num_microbatches, micro_batch_size, collect_non_loss_data))
        # Megatron's get_batch sizes the TP receive buffers from this.
        from megatron.training import get_args

        assert get_args().micro_batch_size == micro_batch_size
        losses = []
        for _ in range(num_microbatches):
            batch = next(data_iterator)
            assert batch.shape[0] == micro_batch_size
            if collect_non_loss_data:
                losses.append(batch.shape[0])
                continue
            per_sample = (batch**2).mean(dim=1)
            losses.append(
                {
                    "lm loss": torch.stack(
                        [per_sample.sum(), torch.tensor(float(batch.shape[0]), device="cuda")]
                    )
                }
            )
        return losses


class _Timers:
    def __call__(self, *args, **kwargs):
        return self

    def start(self, *args, **kwargs):
        pass

    def stop(self, *args, **kwargs):
        pass

    def log(self, *args, **kwargs):
        pass


@pytest.fixture
def evaluate_env(init_parallel_state, monkeypatch):
    from megatron.training.global_vars import set_args

    from primus.backends.megatron.training import evaluator

    schedule = _Schedule()
    monkeypatch.setattr(evaluator, "get_forward_backward_func", lambda *a, **k: schedule)
    monkeypatch.setattr(evaluator, "get_timers", _Timers)
    # One stage, no pipeline: this rank holds the loss.
    monkeypatch.setattr(evaluator, "is_pipeline_stage_containing_loss", lambda: True)

    def run(train_mbs, train_gbs, eval_mbs=None, eval_gbs=None, eval_iters=3, non_loss=False):
        args = SimpleNamespace(
            micro_batch_size=train_mbs,
            global_batch_size=train_gbs,
            eval_micro_batch_size=eval_mbs,
            eval_global_batch_size=eval_gbs,
            data_parallel_size=1,
            gtp_weight_remat_size=1,
            eval_iters=eval_iters,
            seq_length=1,
            decoder_seq_length=None,
            vision_pretraining=False,
            cuda_graph_impl="none",
            empty_unused_memory_level=0,
            exit_duration_in_mins=None,
            consumed_valid_samples=0,
        )
        set_args(args)
        schedule.calls.clear()
        data = _batches(_samples(), get_eval_micro_batch_size(args))
        model = [torch.nn.Identity()]
        result = evaluator.primus_evaluate(
            forward_step_func=None,
            data_iterator=data,
            model=model,
            process_non_loss_data_func=(lambda *a: None) if non_loss else None,
            config=SimpleNamespace(timers=None),
            verbose=False,
        )
        assert args.micro_batch_size == train_mbs
        return result, args, list(schedule.calls)

    return run


def _reference_loss(num_samples):
    """Mean over the first `num_samples` samples of the per-sample loss."""
    return (_samples()[:num_samples] ** 2).mean(dim=1).mean().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="primus_evaluate reduces on the GPU")
class TestPrimusEvaluate:
    def test_explicit_training_shape_matches_the_default_bitwise(self, evaluate_env):
        (default, _, _), _, default_calls = evaluate_env(4, 8)
        (explicit, _, _), _, explicit_calls = evaluate_env(4, 8, eval_mbs=4, eval_gbs=8)
        assert default_calls == explicit_calls == [(2, 4, False)] * 3
        assert default["lm loss"].item() == explicit["lm loss"].item()
        assert default["lm loss"].item() == pytest.approx(_reference_loss(24), rel=1e-6)

    def test_own_micro_batch_reads_the_same_samples(self, evaluate_env):
        (train_shape, _, _), _, _ = evaluate_env(4, 8)
        (narrow, _, _), args, calls = evaluate_env(4, 8, eval_mbs=2)
        # Same 8 samples per iteration, cut into 4 microbatches of 2.
        assert calls == [(4, 2, False)] * 3
        assert narrow["lm loss"].item() == pytest.approx(train_shape["lm loss"].item(), rel=1e-6)
        assert args.consumed_valid_samples == 24

    def test_own_global_batch_sizes_each_iteration(self, evaluate_env):
        (wide, _, _), args, calls = evaluate_env(4, 8, eval_mbs=8, eval_gbs=16, eval_iters=2)
        assert calls == [(2, 8, False)] * 2
        assert wide["lm loss"].item() == pytest.approx(_reference_loss(32), rel=1e-6)
        assert args.consumed_valid_samples == 32

    def test_non_loss_data_uses_the_eval_shape(self, evaluate_env, monkeypatch):
        from primus.backends.megatron.training import evaluator

        monkeypatch.setattr(evaluator, "is_last_rank", lambda: True)
        _, _, calls = evaluate_env(4, 8, eval_mbs=2, eval_iters=1, non_loss=True)
        assert calls == [(4, 2, False), (4, 2, True)]


# ---------------------------------------------------------------------------
# Validation loaders
# ---------------------------------------------------------------------------


@pytest.fixture
def megatron_args():
    import megatron.training.global_vars as gvars

    previous = gvars._GLOBAL_ARGS

    def install(args):
        gvars._GLOBAL_ARGS = args
        return args

    yield install
    gvars._GLOBAL_ARGS = previous


class TestMlperfValidationSampling:
    def test_num_samples_use_the_eval_global_batch(self, megatron_args, monkeypatch):
        import megatron.training.training as training_module

        from primus.backends.megatron.patches import (
            validation_data_sampling_patches as patches,
        )

        monkeypatch.setattr(training_module, "get_train_valid_test_num_samples", None)
        megatron_args(
            _args(
                eval_global_batch_size=24,
                eval_micro_batch_size=2,
                train_samples=None,
                train_iters=10,
                full_validation=False,
                phase_transition_iterations=None,
            )
        )
        patches.patch_validation_num_samples(ctx=None)
        assert training_module.get_train_valid_test_num_samples() == (80, 72, 72)

    @pytest.mark.parametrize("eval_mbs, eval_gbs, expected", [(None, None, (4, 24)), (2, 16, (2, 48))])
    def test_loader_uses_the_eval_micro_batch(self, megatron_args, monkeypatch, eval_mbs, eval_gbs, expected):
        import megatron.training.training as training_module
        from megatron.core import mpu
        from megatron.core.datasets.utils import Split

        try:
            from megatron.training.datasets import data_samplers as samplers_module
        except ImportError:
            from megatron.legacy.data import data_samplers as samplers_module

        from primus.backends.megatron.patches import (
            validation_data_sampling_patches as patches,
        )

        monkeypatch.setattr(samplers_module, "build_pretraining_data_loader", lambda *a, **k: None)
        monkeypatch.setattr(training_module, "build_pretraining_data_loader", None)
        monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
        monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda: 1)
        megatron_args(
            _args(
                eval_micro_batch_size=eval_mbs,
                eval_global_batch_size=eval_gbs,
                eval_iters=3,
                num_workers=0,
            )
        )
        patches.patch_validation_data_loader(ctx=None)

        dataset = type("Valid", (), {"split": Split.valid, "__len__": lambda self: 1000})()
        loader = training_module.build_pretraining_data_loader(dataset, consumed_samples=123)
        sampler = loader.batch_sampler
        assert (sampler.micro_batch_size, sampler.total_samples) == expected
        assert sampler.consumed_samples == 0


class TestSyntheticProvider:
    def test_validation_loader_batches_at_the_eval_micro_batch(self, megatron_args, monkeypatch):
        from primus.backends.megatron.data.synthetic_dataset_provider import (
            SyntheticDatasetProvider,
        )

        class Dataset(torch.utils.data.Dataset):
            def __init__(self, num_samples, **kwargs):
                self.num_samples = num_samples

            def __len__(self):
                return self.num_samples

            def __getitem__(self, index):
                return torch.tensor([index])

        provider = SyntheticDatasetProvider(dataset_config={"class": "unused.Dataset"})
        monkeypatch.setattr(provider, "_import_dataset_class", lambda: Dataset)
        megatron_args(_args(eval_micro_batch_size=2))
        _, val_loader, _ = provider.create_dataloaders(SimpleNamespace(seed=1), [0, 0, 0])
        assert next(val_loader).shape == (2, 1)

    def test_validation_size_covers_the_eval_microbatches(self, megatron_args, monkeypatch):
        from primus.backends.megatron.data.synthetic_dataset_provider import (
            SyntheticDatasetProvider,
        )

        sizes = []

        class Dataset(torch.utils.data.Dataset):
            def __init__(self, num_samples, is_validation=False, **kwargs):
                if is_validation:
                    sizes.append(num_samples)
                self.num_samples = num_samples

            def __len__(self):
                return self.num_samples

            def __getitem__(self, index):
                return torch.tensor([index])

        provider = SyntheticDatasetProvider(dataset_config={"class": "unused.Dataset"})
        monkeypatch.setattr(provider, "_import_dataset_class", lambda: Dataset)
        # 100 iterations x (8 // 2 = 4 microbatches) x microbatch 2 = 800 samples.
        megatron_args(_args(eval_micro_batch_size=2, eval_iters=100))
        provider.create_dataloaders(SimpleNamespace(seed=1), [0, 0, 0])
        assert sizes == [800]


class TestEnergonProvider:
    @pytest.mark.parametrize("eval_mbs, eval_gbs, expected", [(None, None, (4, 6)), (2, 16, (2, 24))])
    def test_validation_set_uses_the_eval_shape(
        self, megatron_args, monkeypatch, eval_mbs, eval_gbs, expected
    ):
        pytest.importorskip("megatron.energon")
        from primus.backends.megatron.data import energon_dataset_provider as module

        seen = {}

        def get_val_datasets(path, batch_size, **kwargs):
            seen["batch_size"] = batch_size
            return [("val", None)]

        def limit(dataset, length, **kwargs):
            seen["length"] = length
            return dataset

        monkeypatch.setattr(module, "get_train_dataset", lambda *a, **k: [])
        monkeypatch.setattr(module, "get_savable_loader", lambda *a, **k: [])
        monkeypatch.setattr(module, "get_val_datasets", get_val_datasets)
        monkeypatch.setattr(module, "RepeatDataset", lambda dataset, **k: dataset)
        monkeypatch.setattr(module, "LimitDataset", limit)
        monkeypatch.setattr(module, "get_loader", lambda *a, **k: [])
        provider = module.EnergonDatasetProvider(task_encoder_factory=lambda: None)
        monkeypatch.setattr(provider, "_is_dataloader_rank", lambda: True)
        monkeypatch.setattr(module.parallel_state, "get_data_parallel_rank", lambda: 0)
        monkeypatch.setattr(module.parallel_state, "get_data_parallel_world_size", lambda: 1)
        monkeypatch.setattr(provider, "_create_worker_config", lambda args, **kwargs: None)
        monkeypatch.setattr(provider, "_get_data_path", lambda args: "unused")
        megatron_args(_args(eval_micro_batch_size=eval_mbs, eval_global_batch_size=eval_gbs, eval_iters=3))

        _, valid, _ = provider.create_dataloaders(None, [0, 0, 0])
        assert valid is not None
        assert (seen["batch_size"], seen["length"]) == expected
