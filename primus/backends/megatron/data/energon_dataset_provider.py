# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
EnergonDatasetProvider: Megatron Energon dataset provider.

Provides Energon-based dataloaders for multimodal and diffusion models,
using WebDataset format with distributed loading via WorkerConfig.

Reference:
    Megatron-LM examples/multimodal/dataloader_provider.py
"""

import multiprocessing
from typing import Any, Callable, List, Optional, Tuple

from megatron.core import parallel_state
from megatron.core.parallel_state import (
    get_pipeline_model_parallel_rank,
    get_pipeline_model_parallel_world_size,
    get_tensor_model_parallel_rank,
)
from megatron.energon import (
    LimitDataset,
    RepeatDataset,
    WorkerConfig,
    get_loader,
    get_savable_loader,
    get_train_dataset,
    get_val_datasets,
    log_exception,
)

from primus.backends.megatron.data.dataloader import (
    MegatronDataloaderWrapper,
    restore_dataloader_state_from_checkpoint,
)
from primus.backends.megatron.data.dataset_provider import DatasetProvider
from primus.backends.megatron.data.diffusion.validation_split import (
    assert_validation_split_carries_timesteps,
)
from primus.backends.megatron.training.eval_batch import (
    get_eval_global_batch_size,
    get_eval_micro_batch_size,
    get_eval_num_microbatches,
)
from primus.backends.megatron.training.eval_budget import (
    assert_eval_budget_samples_applied,
    assert_mlperf_timestep_source,
    assert_val_worker_divisibility,
    get_val_num_workers,
)
from primus.core.utils.module_utils import log_rank_0


def pin_start_method_for_workers(mp_context: Optional[str]) -> None:
    """Make ``mp_context`` the process-wide start method when it is not fork.

    ``dataloader_mp_context`` replaces the context Energon passes to its
    DataLoader, but Energon's savable loader also builds multiprocessing objects
    of its own under the default context, and handing one of those to a worker
    in another context fails with "A SemLock created in a fork context is being
    shared with a process in a spawn context". Pinning the default before any
    Energon loader exists keeps both in the same context. Done here rather than
    in a patch so that only runs building Energon loaders are affected.
    """
    if mp_context is None or mp_context == "fork":
        return
    current = multiprocessing.get_start_method(allow_none=True)
    if current == mp_context:
        return
    multiprocessing.set_start_method(mp_context, force=True)
    log_rank_0(f"Energon: process start method {current!r} -> {mp_context!r}")


class EnergonDatasetProvider(DatasetProvider):
    """
    Dataset provider for multimodal/diffusion models using Megatron Energon.

    Uses:
        - Megatron Energon (WebDataset format)
        - Task encoders (model-specific, injected via factory)
        - WorkerConfig for distributed data loading

    Architecture:
        - Task encoder factory is called during setup() to create encoder
        - WorkerConfig handles rank-based data sharding automatically
        - Dataloaders are only created on specific ranks (first TP, first/last PP)

    Reference:
        Megatron-LM examples/multimodal/dataloader_provider.py
    """

    def __init__(self, task_encoder_factory: Callable[[], Any]):
        """
        Initialize Energon dataset provider.

        Args:
            task_encoder_factory: Function that creates task encoder
                Signature: () -> TaskEncoder
                Example: lambda: EncodedDiffusionTaskEncoder(...)

                The factory pattern is used because task encoders may need
                access to trainer state (e.g., self.module_config) which
                isn't available during __init__.
        """
        self.task_encoder_factory = task_encoder_factory

    def create_dataloaders(
        self, trainer_config: Any, train_val_test_num_samples: List[int], vp_stage: Optional[int] = None
    ) -> Tuple[Any, Any, Any]:
        """
        Build train, validation, and test dataloaders using Energon.

        This closely follows the pattern from Megatron-LM multimodal examples,
        with adaptations for Primus configuration style.
        """
        from megatron.training import get_args

        args = get_args()

        # Every rank runs the evaluation guards, ahead of the rank gate (all but
        # the last depend on the arguments alone; the last can read a validation
        # sample): a refusal that only the dataloader ranks raise leaves the
        # other ranks waiting in the next collective until it times out, instead
        # of failing the run.
        self._check_evaluation_config(args)

        # Check if we should create dataloaders on this rank
        # (Only first TP rank and first/last PP stage)
        if not self._is_dataloader_rank():
            log_rank_0(
                "Skipping dataloader creation on this rank (not first TP rank or not first/last PP stage)"
            )
            return None, None, None

        # Under skip_train no training loader is built, so there is no loader
        # position to restore and the restore key is not read: an evaluation-only
        # run can reuse a training config that sets it.
        skip_train = bool(getattr(args, "skip_train", False))
        require_restore = False if skip_train else self._require_dataloader_restore(args)
        mp_context = getattr(args, "dataloader_mp_context", None)
        if mp_context is not None and mp_context != "fork":
            from primus.backends.megatron.patches.energon_fork_patches import (
                require_picklable_energon,
            )

            # The patch runner only logs a failed patch; stop here, before any loader
            # exists, rather than at worker start with an opaque pickling error.
            require_picklable_energon(mp_context)
        pin_start_method_for_workers(mp_context)

        # Create task encoder using factory
        task_encoder = self.task_encoder_factory()
        log_rank_0(f"Created task encoder: {type(task_encoder).__name__}")

        # Create worker configs for distributed loading. Validation gets its own:
        # energon_seed_offset changes the training data order only, so validation keeps
        # offset 0 and the evaluation set and its order stay fixed; and the worker count
        # decides how many samples an evaluation actually reads (see eval_budget), so
        # validation uses val_num_workers rather than the training value.
        train_seed_offset = int(getattr(args, "energon_seed_offset", 0) or 0)
        worker_config = self._create_worker_config(args, seed_offset=train_seed_offset)
        val_worker_config = self._create_worker_config(
            args, seed_offset=0, num_workers=get_val_num_workers(args)
        )
        if train_seed_offset:
            log_rank_0(f"Energon training seed_offset: {train_seed_offset} (validation keeps 0)")

        # Get data path
        data_path = self._get_data_path(args)

        prefetch_factor = getattr(args, "prefetch_factor", 2)
        log_rank_0(f"Dataloader prefetch_factor: {prefetch_factor}")

        # Megatron drops the train iterator under --skip-train, so building one
        # is wasted work, and fatal for a dataset that holds only a validation
        # split, which is a legitimate shape for an evaluation-only run.
        if skip_train:
            train_dataloader = None
            log_rank_0("skip_train is set: not creating a training dataset")
        else:
            # Create training dataset using Energon
            log_rank_0(f"Creating training dataset from: {data_path}")
            # virtual_epoch_length falls back to Energon's own default, 0: no EpochizeDataset.
            # A nonzero length makes every worker materialise list(range(length // num_workers))
            # before its first sample (see EpochizeDataset.__iter__), which for a "never ends"
            # value such as 1e9 costs seconds of GIL-held CPU and gigabytes of memory per worker.
            # The training stream repeats either way and the trainer stops on its iteration
            # count, so the samples and their order do not depend on it. An explicit value is
            # still passed through.
            train_dataset = get_train_dataset(
                data_path,
                batch_size=args.micro_batch_size,
                task_encoder=task_encoder,
                worker_config=worker_config,
                virtual_epoch_length=getattr(args, "virtual_epoch_length", 0),
                max_samples_per_sequence=getattr(args, "max_samples_per_sequence", 100),
                shuffle_buffer_size=getattr(args, "shuffle_buffer_size", None),
                # Defaults match Energon's own defaults. A fully deterministic sample
                # order (WAN cross-implementation parity runs) needs all four shuffle
                # knobs off together: max_samples_per_sequence=null, shuffle_buffer_size=null,
                # shuffle_over_epochs_multiplier=null and parallel_shard_iters=1, the
                # last being required once shard shuffling is disabled.
                shuffle_over_epochs_multiplier=getattr(args, "shuffle_over_epochs_multiplier", 1),
                parallel_shard_iters=getattr(args, "parallel_shard_iters", None),
            )

            # Wrap in savable loader for checkpointing support
            train_dataloader = get_savable_loader(
                train_dataset, worker_config=worker_config, prefetch_factor=prefetch_factor
            )
            # The state envelope and its strict checks exist only for runs that need
            # exact continuation; otherwise the saved state is the plain Energon state.
            dp_rank = parallel_state.get_data_parallel_rank()
            if require_restore:
                train_dataloader = MegatronDataloaderWrapper(
                    train_dataloader,
                    data_parallel_rank=dp_rank,
                    data_parallel_world_size=parallel_state.get_data_parallel_world_size(),
                )
            else:
                train_dataloader = MegatronDataloaderWrapper(train_dataloader)
            self._restore_train_dataloader_state(args, train_dataloader, dp_rank)
            log_rank_0("Created training dataloader")

        # Create validation dataloaders if evaluation is enabled
        valid_dataloaders = None
        if args.eval_iters > 0:
            log_rank_0(
                f"Validation budget: {args.eval_iters} iterations x {get_eval_num_microbatches(args)} "
                f"microbatches x {get_eval_micro_batch_size(args)} per rank, "
                f"{args.eval_iters * get_eval_global_batch_size(args)} samples across data-parallel ranks, "
                f"val_num_workers={get_val_num_workers(args)}"
            )

            try:
                log_rank_0("Creating validation dataloaders...")
                val_datasets = get_val_datasets(
                    data_path,
                    batch_size=get_eval_micro_batch_size(args),
                    task_encoder=task_encoder,
                    worker_config=val_worker_config,
                )

                # Limit validation datasets to the batches one evaluation reads per rank:
                # eval_iters x evaluation microbatches.
                val_datasets_limited = [
                    LimitDataset(
                        RepeatDataset(val_ds, worker_config=val_worker_config),
                        length=args.eval_iters * get_eval_num_microbatches(args),
                        worker_config=val_worker_config,
                        reset_after_epoch=True,
                    )
                    for val_ds, _src_ds in val_datasets
                ]

                valid_dataloaders = [
                    MegatronDataloaderWrapper(
                        get_loader(valid_ds, worker_config=val_worker_config, prefetch_factor=prefetch_factor)
                    )
                    for valid_ds in val_datasets_limited
                ]
                log_rank_0(f"Created {len(valid_dataloaders)} validation dataloaders")
            except Exception as e:
                # An evaluation-only run has nothing else to do, a recipe that sized the
                # evaluation in samples asked for that evaluation, and an MLPerf run is
                # stopped by its evaluation: for any of them a broken validation split is an
                # error, not a reason to finish having done nothing (no evaluation, no run_stop).
                if (
                    skip_train
                    or getattr(args, "eval_budget_samples", None) is not None
                    or getattr(args, "mlperf_mode", False)
                ):
                    raise
                log_rank_0("=" * 80)
                log_rank_0("WARNING: Could not create validation dataloaders")
                log_rank_0(f"Reason: {e}")
                log_rank_0("")
                log_rank_0("This typically means:")
                log_rank_0("  - The dataset does not have a validation split")
                log_rank_0("  - The dataset path is incorrect")
                log_rank_0("")
                log_rank_0("AUTOMATIC FIX: Disabling evaluation (setting eval_iters = 0)")
                log_rank_0("To enable evaluation, provide a dataset with validation split")
                log_rank_0("=" * 80)
                valid_dataloaders = None

                # Automatically disable evaluation when no validation data exists
                args.eval_iters = 0

        # Test dataloaders not implemented for Energon
        test_dataloader = None

        return train_dataloader, valid_dataloaders, test_dataloader

    @staticmethod
    def _check_evaluation_config(args: Any) -> None:
        """Refuse an evaluation shape that would not read what it reports.

        The checks all run before anything is built and outside the block in
        ``create_dataloaders`` that turns validation construction errors into
        "evaluation disabled". All but the last are pure functions of the
        arguments; the last can read the first sample of the first validation
        shard that holds samples. The worker and timestep checks are skipped
        when evaluation is off, as no loader is built.

        Reading every sample is not enough if they are read at timesteps the
        split never paired them with, hence the timestep checks: one on the
        configured source, one on the split itself.
        """
        assert_eval_budget_samples_applied(args)
        if args.eval_iters > 0:
            assert_val_worker_divisibility(args)
            assert_mlperf_timestep_source(args)
            assert_validation_split_carries_timesteps(args)

    @staticmethod
    def _require_dataloader_restore(args: Any) -> bool:
        """Read and validate ``require_dataloader_restore`` (a bool that needs ``dataloader_save``)."""
        require_restore = getattr(args, "require_dataloader_restore", False)
        if not isinstance(require_restore, bool):
            raise TypeError(f"require_dataloader_restore must be a boolean, got {require_restore!r}")
        if require_restore and not getattr(args, "dataloader_save", None):
            raise RuntimeError(
                "require_dataloader_restore needs dataloader_save: without it Megatron "
                "writes no dataloader state to restore from"
            )
        return require_restore

    def _restore_train_dataloader_state(
        self, args: Any, train_dataloader: MegatronDataloaderWrapper, data_parallel_rank: Optional[int] = None
    ) -> Optional[str]:
        """Restore this rank's Energon position when resuming a training run.

        Megatron writes each data-parallel rank's loader state under
        ``dataloader_save`` at every checkpoint, but only this restore reads it
        back, so without the key a resumed run restarts every rank at the head
        of its shard. With
        ``require_dataloader_restore: true`` a resumed run (a non-finetune load
        with ``iteration > 0``) restores the state saved at that iteration and
        fails if it is missing, malformed or saved under another data-parallel
        layout. A run that starts from scratch has nothing to restore and is
        left alone, so one config can serve every segment of a job. The key
        also requires ``dataloader_save``, so that every segment leaves the
        state the next one needs, and only with the key is the saved state
        wrapped in a topology envelope: every segment of a job needs the key,
        and a plain state saved without it is refused on restore.

        Without the key the behaviour is unchanged: a resumed run logs that
        the loader position is not restored.
        """
        require_restore = self._require_dataloader_restore(args)
        dataloader_save = getattr(args, "dataloader_save", None)

        load_path = getattr(args, "load", None)
        finetune = bool(getattr(args, "finetune", False))
        iteration = getattr(args, "iteration", 0)
        resumed = (
            bool(load_path)
            and not finetune
            and isinstance(iteration, int)
            and not isinstance(iteration, bool)
            and iteration > 0
        )
        if not resumed:
            return None

        if not require_restore:
            log_rank_0(
                f"WARNING: Resuming at iteration {iteration} without require_dataloader_restore; "
                "the Energon dataloader replays its sample order from the start"
            )
            return None

        checkpoint_path = restore_dataloader_state_from_checkpoint(
            train_dataloader,
            str(dataloader_save),
            iteration,
            parallel_state.get_data_parallel_rank() if data_parallel_rank is None else data_parallel_rank,
        )
        log_rank_0(f"Restored Energon dataloader state from: {checkpoint_path}")
        return str(checkpoint_path)

    @property
    def is_distributed(self) -> bool:
        """
        Energon dataloaders are distributed (handle sharding internally).

        Returns True to tell Megatron to bypass indexed dataset logic.
        """
        return True

    def _is_dataloader_rank(self) -> bool:
        """
        Check if we should have the dataloader on this rank.

        Energon dataloaders should only run on:
            - First tensor parallel rank (data will be broadcast to others)
            - First or last pipeline parallel stage (where embeddings/outputs are)

        Reference:
            Megatron-LM examples/multimodal/dataloader_provider.py:is_dataloader_rank()
        """
        # Run dataloader only on first tensor parallel rank
        is_first_tp_rank = get_tensor_model_parallel_rank() == 0

        # Check pipeline parallel stage
        pp_size = get_pipeline_model_parallel_world_size()
        if pp_size == 1:
            # No pipeline parallelism
            is_valid_pp_stage = True
        else:
            # With pipeline parallelism, run on first and last stage
            pp_rank = get_pipeline_model_parallel_rank()
            is_valid_pp_stage = pp_rank in (0, pp_size - 1)

        return is_first_tp_rank and is_valid_pp_stage

    def _create_worker_config(
        self, args, *, seed_offset: int = 0, num_workers: Optional[int] = None
    ) -> WorkerConfig:
        """
        Create Energon WorkerConfig for distributed loading.

        WorkerConfig tells Energon how to shard data across workers.

        Args:
            args: Megatron arguments.
            seed_offset: Energon's data-order seed (``WorkerConfig.seed_offset``),
                which seeds the shard slicing and shuffling. 0 is Energon's default.
            num_workers: Override the worker count (default: ``num_workers``).
                Validation passes its own so it does not inherit the training
                value (see eval_budget).
        """
        rank = parallel_state.get_data_parallel_rank()
        world_size = parallel_state.get_data_parallel_world_size()
        data_parallel_group = parallel_state.get_data_parallel_group()

        return WorkerConfig(
            rank=rank,
            world_size=world_size,
            num_workers=getattr(args, "num_workers", 4) if num_workers is None else num_workers,
            data_parallel_group=data_parallel_group,
            seed_offset=seed_offset,
            # Error handling belongs here, not on get_train_dataset/get_val_datasets: those
            # pop a ``handler`` kwarg and warn that they ignore it. log_exception prints the
            # traceback, the shard and the offending sample, then continues; it is also
            # Energon's default, so this only pins the behaviour. Whatever goes here must be
            # picklable by name: WorkerConfig is sent to the dataloader workers, which under
            # forkserver/spawn unpickle it, so a lambda would fail at loader construction.
            global_error_handler=log_exception,
        )

    def _get_data_path(self, args) -> str:
        """
        Extract data path from args.

        Handles both string and list formats.
        Energon's get_train_dataset() can accept either:
        - Directory path (will look for .nv-meta/dataset.yaml or dataset.yaml)
        - Direct path to dataset.yaml file

        This method returns the path as-is, letting Energon handle the resolution.
        """
        from pathlib import Path

        data_path = args.data_path
        if isinstance(data_path, list):
            data_path = data_path[0]

        if not data_path:
            raise ValueError("data_path not found in configuration")

        data_path = str(data_path)
        path_obj = Path(data_path)

        # Check if path exists
        if not path_obj.exists():
            raise ValueError(
                f"data_path does not exist: {data_path}\n"
                f"Please verify the path is correct and the dataset has been prepared."
            )

        # If it's a directory, check for dataset.yaml indicators
        if path_obj.is_dir():
            dataset_yaml = path_obj / "dataset.yaml"
            nv_meta_yaml = path_obj / ".nv-meta" / "dataset.yaml"

            if not dataset_yaml.exists() and not nv_meta_yaml.exists():
                log_rank_0("=" * 80)
                log_rank_0("WARNING: No dataset.yaml found in dataset directory")
                log_rank_0(f"  Directory: {data_path}")
                log_rank_0(f"  Expected: {dataset_yaml} or {nv_meta_yaml}")
                log_rank_0("")
                log_rank_0("This dataset may not be properly indexed with Energon.")
                log_rank_0("Run: energon prepare <dataset_dir> --num-workers 4")
                log_rank_0("=" * 80)
            elif nv_meta_yaml.exists():
                log_rank_0(f"Found Energon metadata at: {nv_meta_yaml}")
            elif dataset_yaml.exists():
                log_rank_0(f"Found dataset.yaml at: {dataset_yaml}")

        log_rank_0(f"Using data path: {data_path}")
        return data_path


__all__ = ["EnergonDatasetProvider", "pin_start_method_for_workers"]
