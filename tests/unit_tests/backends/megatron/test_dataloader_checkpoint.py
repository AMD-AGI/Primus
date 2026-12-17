###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only tests for rank-local Energon dataloader checkpoint restore.

The last tests run a real Energon loader over a small WebDataset: the batches a
resumed run draws after restoring the state Megatron saved at iteration N must
equal the batches an uninterrupted run draws after iteration N.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.data import energon_dataset_provider as provider_module
from primus.backends.megatron.data.dataloader import (
    DATALOADER_STATE_FORMAT_VERSION,
    DATALOADER_STATE_KEY,
    DATALOADER_STATE_PAYLOAD_KEY,
    MegatronDataloaderWrapper,
    restore_dataloader_state_from_checkpoint,
)
from primus.backends.megatron.data.energon_dataset_provider import (
    EnergonDatasetProvider,
)
from primus.core.patches import PatchContext


class _StatefulLoader:
    def __init__(self):
        self.position = 0
        self.restored_states = []

    def __iter__(self):
        return iter([self.position])

    def restore_state_rank(self, state):
        self.restored_states.append(state)
        self.position = state["position"]


class _StatelessLoader:
    def __iter__(self):
        return iter([0])


class _SequentialStatefulLoader:
    def __init__(self):
        self.position = 0

    def __iter__(self):
        while True:
            sample_id = self.position
            self.position += 1
            yield sample_id

    def save_state_rank(self):
        return {"position": self.position}

    def restore_state_rank(self, state):
        self.position = state["position"]


def test_restore_dataloader_state_uses_rank_specific_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "train_dataloader_dprank003.pt"
    checkpoint_path.touch()
    calls = []

    def checkpoint_name(root, iteration, **kwargs):
        calls.append((root, iteration, kwargs))
        return str(checkpoint_path)

    loader = _StatefulLoader()
    wrapper = MegatronDataloaderWrapper(loader)

    restored_path = restore_dataloader_state_from_checkpoint(
        wrapper,
        str(tmp_path),
        iteration=17,
        data_parallel_rank=3,
        checkpoint_name_fn=checkpoint_name,
        load_fn=lambda path: {"dataloader_state_dict": {"position": 41}},
    )

    assert restored_path == checkpoint_path
    assert loader.restored_states == [{"position": 41}]
    assert next(wrapper) == 41
    assert calls == [
        (
            str(tmp_path),
            17,
            {
                "tensor_rank": 0,
                "pipeline_rank": 0,
                "expert_parallel": False,
                "expert_rank": 0,
                "basename": "train_dataloader_dprank003.pt",
            },
        )
    ]


def test_restore_dataloader_state_fails_when_rank_file_is_missing(tmp_path):
    missing_path = tmp_path / "missing.pt"
    wrapper = MegatronDataloaderWrapper(_StatefulLoader())

    with pytest.raises(FileNotFoundError, match="data_parallel_rank=2"):
        restore_dataloader_state_from_checkpoint(
            wrapper,
            str(tmp_path),
            iteration=8,
            data_parallel_rank=2,
            checkpoint_name_fn=lambda *args, **kwargs: str(missing_path),
        )


def test_restore_dataloader_state_fails_when_payload_key_is_missing(tmp_path):
    checkpoint_path = tmp_path / "state.pt"
    checkpoint_path.touch()
    wrapper = MegatronDataloaderWrapper(_StatefulLoader())

    with pytest.raises(KeyError, match="dataloader_state_dict"):
        restore_dataloader_state_from_checkpoint(
            wrapper,
            str(tmp_path),
            iteration=8,
            data_parallel_rank=0,
            checkpoint_name_fn=lambda *args, **kwargs: str(checkpoint_path),
            load_fn=lambda path: {"wrong_key": {}},
        )


def test_restore_dataloader_state_rejects_empty_state(tmp_path):
    checkpoint_path = tmp_path / "state.pt"
    checkpoint_path.touch()
    wrapper = MegatronDataloaderWrapper(_StatefulLoader())

    with pytest.raises(RuntimeError, match="empty state"):
        restore_dataloader_state_from_checkpoint(
            wrapper,
            str(tmp_path),
            iteration=8,
            data_parallel_rank=0,
            checkpoint_name_fn=lambda *args, **kwargs: str(checkpoint_path),
            load_fn=lambda path: {DATALOADER_STATE_KEY: None},
        )


def test_restore_dataloader_state_rejects_changed_data_parallel_topology():
    source = MegatronDataloaderWrapper(
        _SequentialStatefulLoader(),
        data_parallel_rank=3,
        data_parallel_world_size=8,
    )
    state = source.save_state()

    assert state == {
        "format_version": DATALOADER_STATE_FORMAT_VERSION,
        "data_parallel_rank": 3,
        "data_parallel_world_size": 8,
        DATALOADER_STATE_PAYLOAD_KEY: {"position": 0},
    }

    matching = MegatronDataloaderWrapper(
        _SequentialStatefulLoader(),
        data_parallel_rank=3,
        data_parallel_world_size=8,
    )
    assert matching.restore_state(state, strict=True)

    changed_world_size = MegatronDataloaderWrapper(
        _SequentialStatefulLoader(),
        data_parallel_rank=3,
        data_parallel_world_size=4,
    )
    with pytest.raises(RuntimeError, match="topology does not match"):
        changed_world_size.restore_state(state, strict=True)


def test_restore_dataloader_state_requires_restore_capability(tmp_path):
    checkpoint_path = tmp_path / "state.pt"
    checkpoint_path.touch()
    wrapper = MegatronDataloaderWrapper(_StatelessLoader())

    with pytest.raises(RuntimeError, match="does not support restore_state_rank"):
        restore_dataloader_state_from_checkpoint(
            wrapper,
            str(tmp_path),
            iteration=8,
            data_parallel_rank=0,
            checkpoint_name_fn=lambda *args, **kwargs: str(checkpoint_path),
            load_fn=lambda path: {"dataloader_state_dict": {}},
        )


def test_restore_dataloader_state_real_path_and_torch_round_trip(tmp_path, monkeypatch):
    from megatron.training import checkpointing

    monkeypatch.setattr(checkpointing.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(checkpointing.mpu, "get_expert_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(checkpointing.mpu, "get_expert_model_parallel_rank", lambda: 0)

    uninterrupted_loader = _SequentialStatefulLoader()
    uninterrupted = MegatronDataloaderWrapper(uninterrupted_loader)
    assert [next(uninterrupted) for _ in range(5)] == list(range(5))
    state = uninterrupted.save_state()
    expected_tail = [next(uninterrupted) for _ in range(5)]

    checkpoint_path = Path(
        checkpointing.get_checkpoint_name(
            str(tmp_path),
            5,
            pipeline_parallel=False,
            tensor_rank=0,
            pipeline_rank=0,
            expert_parallel=False,
            expert_rank=0,
            basename="train_dataloader_dprank000.pt",
        )
    )
    checkpoint_path.parent.mkdir(parents=True)
    torch.save({DATALOADER_STATE_KEY: state}, checkpoint_path)

    resumed = MegatronDataloaderWrapper(_SequentialStatefulLoader())
    restored_path = restore_dataloader_state_from_checkpoint(
        resumed,
        str(tmp_path),
        iteration=5,
        data_parallel_rank=0,
    )

    assert restored_path == checkpoint_path
    assert [next(resumed) for _ in range(5)] == expected_tail == list(range(5, 10))


def test_provider_restores_before_first_resumed_batch(monkeypatch, tmp_path):
    provider = EnergonDatasetProvider(lambda: None)
    loader = MegatronDataloaderWrapper(_SequentialStatefulLoader())
    calls = []

    def restore(dataloader, checkpoint_root, iteration, data_parallel_rank):
        calls.append((checkpoint_root, iteration, data_parallel_rank))
        dataloader.restore_state({"position": 5}, strict=True)
        return tmp_path / "train_dataloader_dprank003.pt"

    monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_rank", lambda: 3)
    monkeypatch.setattr(provider_module, "restore_dataloader_state_from_checkpoint", restore)
    args = SimpleNamespace(
        load="/checkpoints",
        dataloader_save="/dataloader-state",
        iteration=5,
        finetune=False,
        require_dataloader_restore=True,
    )

    restored_path = provider._restore_train_dataloader_state(args, loader)

    assert restored_path == str(tmp_path / "train_dataloader_dprank003.pt")
    assert calls == [("/dataloader-state", 5, 3)]
    assert next(loader) == 5


def test_provider_skips_restore_when_exact_continuation_is_not_required(
    monkeypatch,
):
    provider = EnergonDatasetProvider(lambda: None)
    loader = MegatronDataloaderWrapper(_SequentialStatefulLoader())
    args = SimpleNamespace(
        load="/checkpoints",
        dataloader_save="/dataloader-state",
        iteration=5,
        finetune=False,
        require_dataloader_restore=False,
    )

    def unexpected_restore(*args, **kwargs):
        raise AssertionError("optional resume must not partially restore rank state")

    monkeypatch.setattr(
        provider_module,
        "restore_dataloader_state_from_checkpoint",
        unexpected_restore,
    )

    assert provider._restore_train_dataloader_state(args, loader) is None
    assert next(loader) == 0


@pytest.mark.parametrize(
    "args",
    [
        # Fresh run, with or without the key: nothing to restore.
        SimpleNamespace(load=None, iteration=0, finetune=False, dataloader_save="/s"),
        SimpleNamespace(
            load=None, iteration=0, finetune=False, dataloader_save="/s", require_dataloader_restore=True
        ),
        # A load that did not resume an iteration (no checkpoint yet).
        SimpleNamespace(
            load="/checkpoints",
            iteration=0,
            finetune=False,
            dataloader_save="/s",
            require_dataloader_restore=True,
        ),
        # Finetuning starts a new run on loaded weights.
        SimpleNamespace(
            load="/checkpoints",
            iteration=5,
            finetune=True,
            dataloader_save="/s",
            require_dataloader_restore=True,
        ),
    ],
)
def test_provider_leaves_runs_that_do_not_resume_alone(monkeypatch, args):
    provider = EnergonDatasetProvider(lambda: None)
    loader = MegatronDataloaderWrapper(_SequentialStatefulLoader())

    def unexpected_restore(*args, **kwargs):
        raise AssertionError("a run that does not resume has no state to restore")

    monkeypatch.setattr(provider_module, "restore_dataloader_state_from_checkpoint", unexpected_restore)
    assert provider._restore_train_dataloader_state(args, loader) is None
    assert next(loader) == 0


@pytest.mark.parametrize("resumed", [False, True])
def test_provider_requires_dataloader_save(resumed):
    provider = EnergonDatasetProvider(lambda: None)
    loader = MegatronDataloaderWrapper(_StatefulLoader())
    args = SimpleNamespace(
        load="/checkpoints" if resumed else None,
        iteration=5 if resumed else 0,
        finetune=False,
        require_dataloader_restore=True,
    )

    with pytest.raises(RuntimeError, match="needs dataloader_save"):
        provider._restore_train_dataloader_state(args, loader)


def test_provider_propagates_missing_rank_state(monkeypatch):
    provider = EnergonDatasetProvider(lambda: None)
    loader = MegatronDataloaderWrapper(_StatefulLoader())
    args = SimpleNamespace(
        load="/checkpoints",
        dataloader_save="/dataloader-state",
        iteration=5,
        finetune=False,
        require_dataloader_restore=True,
    )

    monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_rank", lambda: 7)

    def missing(*args, **kwargs):
        raise FileNotFoundError("train_dataloader_dprank007.pt")

    monkeypatch.setattr(provider_module, "restore_dataloader_state_from_checkpoint", missing)
    with pytest.raises(FileNotFoundError, match="dprank007"):
        provider._restore_train_dataloader_state(args, loader)


def test_provider_rejects_non_boolean_required_flag():
    provider = EnergonDatasetProvider(lambda: None)
    args = SimpleNamespace(require_dataloader_restore="true")

    with pytest.raises(TypeError, match="must be a boolean"):
        provider._restore_train_dataloader_state(args, MegatronDataloaderWrapper(_StatefulLoader()))


@pytest.mark.parametrize(
    ("iteration", "data_parallel_rank", "message"),
    [
        (-1, 0, "iteration must be non-negative"),
        (0, -1, "data_parallel_rank must be non-negative"),
    ],
)
def test_restore_dataloader_state_rejects_invalid_coordinates(
    tmp_path: Path, iteration: int, data_parallel_rank: int, message: str
):
    with pytest.raises(ValueError, match=message):
        restore_dataloader_state_from_checkpoint(
            MegatronDataloaderWrapper(_StatefulLoader()),
            str(tmp_path),
            iteration=iteration,
            data_parallel_rank=data_parallel_rank,
        )


# ---------------------------------------------------------------------------
# Real Energon loader: resume continues the uninterrupted batch sequence
# ---------------------------------------------------------------------------

_DATASET_YAML = """\
__module__: megatron.energon
__class__: StandardWebdatasetFactory
sample_type:
  __module__: megatron.energon
  __class__: TextSample
field_map:
  text: txt
"""

# Run in a fresh interpreter (see ``energon_dataset``): argv is the dataset root, then the shard names.
_PREPARE_INDEX = """\
import sys

from megatron.energon import BaseWebdatasetFactory

BaseWebdatasetFactory.prepare_dataset(
    parent_path=sys.argv[1],
    paths=sys.argv[2:],
    split_parts_ratio=[("train", 1.0), ("val", 0.0), ("test", 0.0)],
    workers=1,
)
"""


@pytest.fixture(scope="module")
def energon_dataset(tmp_path_factory):
    """Four shards of 16 text samples each, indexed for Energon.

    The index is built in a fresh interpreter: ``prepare_dataset`` runs a process pool even with one worker,
    and forking the pytest process after earlier tests started threads can deadlock.
    """
    webdataset = pytest.importorskip("webdataset")
    pytest.importorskip("megatron.energon")

    root = tmp_path_factory.mktemp("energon_ds")
    shards = []
    for shard in range(4):
        name = f"shard_{shard}.tar"
        with webdataset.TarWriter(str(root / name)) as writer:
            for index in range(16):
                writer.write({"__key__": f"s{shard}_{index:03d}", "txt": f"sample {shard} {index}"})
        shards.append(name)
    # The child resolves the packages this session does, including the Megatron-LM path the conftest adds.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    result = subprocess.run(
        [sys.executable, "-c", _PREPARE_INDEX, str(root), *shards],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, f"Energon index build failed:\n{result.stdout}\n{result.stderr}"
    (root / ".nv-meta" / "dataset.yaml").write_text(_DATASET_YAML)
    return root


def _energon_wrapper(dataset_path, rank, world_size, num_workers=2):
    """Build the train loader the way EnergonDatasetProvider does."""
    from megatron.energon import WorkerConfig, get_savable_loader, get_train_dataset

    worker_config = WorkerConfig(rank=rank, world_size=world_size, num_workers=num_workers)
    dataset = get_train_dataset(
        str(dataset_path),
        batch_size=2,
        worker_config=worker_config,
        shuffle_buffer_size=8,
        max_samples_per_sequence=4,
        virtual_epoch_length=0,
    )
    loader = get_savable_loader(dataset, worker_config=worker_config)
    return MegatronDataloaderWrapper(loader, data_parallel_rank=rank, data_parallel_world_size=world_size)


_MISSING = object()


def _energon_patch_targets():
    """The Energon classes and modules ``install_picklable_energon`` rewrites or adds names to."""
    from megatron.energon.flavors import crude
    from megatron.energon.flavors.webdataset import default_generic_webdataset as dgw
    from megatron.energon.worker import WorkerConfig

    return [crude, crude.CrudeWebdataset, dgw, dgw.DefaultGenericWebdatasetFactory, WorkerConfig]


def _restore_namespace(obj, saved):
    """Put back ``obj``'s own attributes as they were in ``saved`` (a copy of ``vars(obj)``)."""
    current = vars(obj)
    for name in [name for name in current if name not in saved]:
        delattr(obj, name)
    for name, value in saved.items():
        if current.get(name, _MISSING) is not value:
            setattr(obj, name, value)


@pytest.fixture
def forkserver_workers():
    """Start Energon's workers with forkserver, as ``dataloader_mp_context: forkserver`` runs them.

    In a pytest session where earlier tests built Megatron's parallel state on the GPU, a forked DataLoader
    worker dies with SIGSEGV, so these tests would pass alone and fail in the full unit suite. The forkserver
    daemon is a fresh process. Energon's datasets are made picklable for it (``energon_fork_patches``).
    Afterwards Energon's classes and modules, DataLoader and the start method are restored, so the rest of
    the session (including the no-fork patch's own tests) sees an unpatched Energon. The forkserver daemon is
    started with torch preloaded, as the ``dataloader_mp_context: forkserver`` patch starts it, because later
    tests reuse it.
    """
    import multiprocessing

    from torch.utils.data import DataLoader

    from primus.backends.megatron.patches import dataloader_patch, energon_fork_patches

    saved_energon = [(obj, dict(vars(obj))) for obj in _energon_patch_targets()]
    stock_init = DataLoader.__init__
    previous = multiprocessing.get_start_method(allow_none=True)
    try:
        assert energon_fork_patches.install_picklable_energon() or energon_fork_patches.is_energon_picklable()
        dataloader_patch._preload_forkserver_torch()
        dataloader_patch._install_dataloader_monkeypatch("forkserver")
        provider_module.pin_start_method_for_workers("forkserver")
        # _install_dataloader_monkeypatch keeps an earlier patch of DataLoader.__init__, whatever its context.
        context = DataLoader(range(2), num_workers=1).multiprocessing_context
        assert context is not None and context.get_start_method() == "forkserver", context
        yield
    finally:
        DataLoader.__init__ = stock_init
        multiprocessing.set_start_method(previous, force=True)
        for obj, saved in saved_energon:
            _restore_namespace(obj, saved)


def _keys(iterator, count):
    return [tuple(next(iterator).__key__) for _ in range(count)]


@pytest.fixture
def single_process_group(tmp_path):
    """A one-rank gloo group, so Megatron's own save path can run on CPU."""
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg_store'}", rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def test_energon_resume_matches_uninterrupted_run(
    energon_dataset, tmp_path, monkeypatch, single_process_group, forkserver_workers
):
    """Save through Megatron's checkpoint hook at N, restore through the provider."""
    from megatron.core.rerun_state_machine import RerunDataIterator
    from megatron.training import checkpointing

    monkeypatch.setattr(checkpointing.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_rank", lambda: 0)
    save_root = tmp_path / "dataloader_state"
    group = single_process_group
    steps_before, steps_after = 5, 6

    # Uninterrupted run: Megatron hands the train iterator to the checkpoint hook
    # wrapped in a RerunDataIterator and saves `iterable.save_state()`.
    uninterrupted = RerunDataIterator(_energon_wrapper(energon_dataset, rank=0, world_size=1))
    _keys(uninterrupted, steps_before)
    checkpointing.maybe_save_dataloader_state(
        uninterrupted, steps_before, str(save_root), tp_group=group, pp_group=group, dp_group=group
    )
    expected = _keys(uninterrupted, steps_after)

    args = SimpleNamespace(
        load="/checkpoints",
        iteration=steps_before,
        finetune=False,
        dataloader_save=str(save_root),
        require_dataloader_restore=True,
    )
    resumed = _energon_wrapper(energon_dataset, rank=0, world_size=1)
    EnergonDatasetProvider(lambda: None)._restore_train_dataloader_state(args, resumed)
    assert _keys(resumed, steps_after) == expected

    # Without the key the resumed run replays the start of the sample order.
    args.require_dataloader_restore = False
    replayed = _energon_wrapper(energon_dataset, rank=0, world_size=1)
    EnergonDatasetProvider(lambda: None)._restore_train_dataloader_state(args, replayed)
    assert _keys(replayed, steps_after) != expected


def test_energon_resume_is_rank_local(energon_dataset, tmp_path, monkeypatch, forkserver_workers):
    """Each data-parallel rank restores its own position from its own file."""
    from megatron.training import checkpointing

    monkeypatch.setattr(checkpointing.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    world_size, steps_before, steps_after = 2, 3, 5
    save_root = tmp_path / "dataloader_state"

    expected = {}
    for rank in range(world_size):
        uninterrupted = _energon_wrapper(energon_dataset, rank=rank, world_size=world_size)
        # Ranks stop at different positions, as they would if their shards differed in length.
        _keys(uninterrupted, steps_before + rank)
        path = Path(
            checkpointing.get_checkpoint_name(
                str(save_root),
                steps_before,
                pipeline_parallel=False,
                tensor_rank=0,
                pipeline_rank=0,
                expert_parallel=False,
                expert_rank=0,
                basename=f"train_dataloader_dprank{rank:03d}.pt",
            )
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({DATALOADER_STATE_KEY: uninterrupted.save_state()}, path)
        expected[rank] = _keys(uninterrupted, steps_after)
    assert expected[0] != expected[1]

    for rank in range(world_size):
        resumed = _energon_wrapper(energon_dataset, rank=rank, world_size=world_size)
        restore_dataloader_state_from_checkpoint(resumed, str(save_root), steps_before, rank)
        assert _keys(resumed, steps_after) == expected[rank]

    # Rank 1 must not accept rank 0's state, and a different DP size is refused.
    wrong_rank = _energon_wrapper(energon_dataset, rank=1, world_size=world_size)
    rank0_state = torch.load(
        save_root / f"iter_{steps_before:07d}" / "mp_rank_00" / "train_dataloader_dprank000.pt",
        weights_only=False,
    )[DATALOADER_STATE_KEY]
    with pytest.raises(RuntimeError, match="topology does not match"):
        wrong_rank.restore_state(rank0_state, strict=True)


# ---------------------------------------------------------------------------
# require_dataloader_restore keeps the one-batch data prefetch off
# ---------------------------------------------------------------------------


@pytest.fixture
def prefetch_patch(monkeypatch):
    """Install patch_grad_zero_and_data_prefetch on a fake train_step without touching CUDA."""
    import megatron.core.distributed as mcd
    import megatron.training

    from primus.backends.megatron.data import cuda_prefetch
    from primus.backends.megatron.patches import delayed_fp8_scaling_patches as dfp

    built = []

    class _RecordingPrefetch:
        def __init__(self, iterator, compute_dtype=None):
            built.append(iterator)
            self._iterator = iterator

    class _Stream:
        def wait_stream(self, other):
            pass

    monkeypatch.setattr(cuda_prefetch, "CudaPrefetchIterator", _RecordingPrefetch)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: _Stream())
    monkeypatch.setattr(
        mcd.DistributedDataParallel, "zero_grad_buffer", mcd.DistributedDataParallel.zero_grad_buffer
    )
    monkeypatch.setattr(dfp, "_PREFETCH_HANDLE", {})

    def install(**params):
        fake_mt = SimpleNamespace()

        def inner_train_step(*args, **kwargs):
            forward_backward_func = args[6]
            return forward_backward_func(data_iterator=args[1])

        fake_mt.train_step = inner_train_step
        monkeypatch.setitem(sys.modules, "megatron.training.training", fake_mt)
        monkeypatch.setattr(megatron.training, "training", fake_mt, raising=False)
        dfp.patch_grad_zero_and_data_prefetch(
            PatchContext(
                backend="megatron",
                phase="before_train",
                extra={
                    "module_config": SimpleNamespace(
                        params=SimpleNamespace(tensor_model_parallel_size=1, bf16=True, **params)
                    )
                },
            )
        )

        def fake_forward_backward_func(*, data_iterator):
            return data_iterator

        return fake_mt.train_step(None, "real-iterator", None, None, None, None, fake_forward_backward_func)

    return install, built


def test_data_prefetch_stays_on_by_default(prefetch_patch):
    install, built = prefetch_patch
    seen = install()
    assert built == ["real-iterator"]
    assert seen != "real-iterator"


def test_require_dataloader_restore_turns_data_prefetch_off(prefetch_patch):
    install, built = prefetch_patch
    seen = install(require_dataloader_restore=True)
    assert built == []
    assert seen == "real-iterator"


# ---------------------------------------------------------------------------
# The envelope exists only with require_dataloader_restore
# ---------------------------------------------------------------------------


class _NoStateLoader(_SequentialStatefulLoader):
    def save_state_rank(self):
        return None


def test_wrapper_without_coordinates_saves_the_plain_state():
    wrapper = MegatronDataloaderWrapper(_SequentialStatefulLoader())
    assert wrapper.save_state() == {"position": 0}


def test_wrapper_without_coordinates_accepts_none_state():
    assert MegatronDataloaderWrapper(_NoStateLoader()).save_state() is None


def test_wrapper_with_coordinates_refuses_none_state():
    wrapper = MegatronDataloaderWrapper(_NoStateLoader(), data_parallel_rank=0, data_parallel_world_size=1)
    with pytest.raises(RuntimeError, match="returned no state"):
        wrapper.save_state()


def test_envelope_wrapper_refuses_plain_legacy_state():
    wrapper = MegatronDataloaderWrapper(
        _SequentialStatefulLoader(), data_parallel_rank=0, data_parallel_world_size=1
    )
    with pytest.raises(RuntimeError, match="no topology-aware state envelope"):
        wrapper.restore_state({"position": 3}, strict=True)


def test_envelope_wrapper_names_unsupported_format_version():
    wrapper = MegatronDataloaderWrapper(
        _SequentialStatefulLoader(), data_parallel_rank=0, data_parallel_world_size=1
    )
    state = {
        "format_version": 2,
        "data_parallel_rank": 5,
        "data_parallel_world_size": 9,
        DATALOADER_STATE_PAYLOAD_KEY: {"position": 3},
    }
    with pytest.raises(RuntimeError, match="Unsupported dataloader state format 2; start a new run"):
        wrapper.restore_state(state, strict=True)


def _provider_args(**overrides):
    base = dict(
        load=None,
        iteration=0,
        finetune=False,
        dataloader_save="/s",
        require_dataloader_restore=False,
        prefetch_factor=2,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("require", [False, True])
def test_provider_passes_coordinates_only_with_the_key(monkeypatch, require):
    """create_dataloaders builds an envelope wrapper only when the key is set."""
    import megatron.training

    provider = EnergonDatasetProvider(lambda: None)
    built = []

    class _Wrapper:
        def __init__(self, loader, **kwargs):
            built.append(kwargs)

    args = _provider_args(
        require_dataloader_restore=require, eval_iters=0, micro_batch_size=1, dataloader_mp_context=None
    )
    monkeypatch.setattr(megatron.training, "get_args", lambda: args)
    monkeypatch.setattr(provider, "_is_dataloader_rank", lambda: True)
    monkeypatch.setattr(provider, "_create_worker_config", lambda *a, **k: object())
    monkeypatch.setattr(provider, "_get_data_path", lambda *a, **k: "/data")
    monkeypatch.setattr(provider, "_restore_train_dataloader_state", lambda *a, **k: None)
    monkeypatch.setattr(provider_module, "pin_start_method_for_workers", lambda *a, **k: None)
    monkeypatch.setattr(provider_module, "get_train_dataset", lambda *a, **k: object())
    monkeypatch.setattr(provider_module, "get_savable_loader", lambda *a, **k: object())
    monkeypatch.setattr(provider_module, "MegatronDataloaderWrapper", _Wrapper)
    monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_rank", lambda: 2)
    monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_world_size", lambda: 4)

    provider.create_dataloaders(SimpleNamespace(), [1, 1, 1])

    assert built == [{"data_parallel_rank": 2, "data_parallel_world_size": 4} if require else {}]


def test_provider_validates_key_before_building_loader():
    args = _provider_args(require_dataloader_restore=True, dataloader_save=None)
    with pytest.raises(RuntimeError, match="needs dataloader_save"):
        EnergonDatasetProvider._require_dataloader_restore(args)


def test_key_on_restore_refuses_state_saved_without_the_key(tmp_path):
    """A plain state from a key-off segment (possibly one batch ahead) is not restored."""
    checkpoint_path = tmp_path / "state.pt"
    checkpoint_path.touch()
    wrapper = MegatronDataloaderWrapper(
        _SequentialStatefulLoader(), data_parallel_rank=0, data_parallel_world_size=1
    )
    with pytest.raises(RuntimeError, match="no topology-aware state envelope"):
        restore_dataloader_state_from_checkpoint(
            wrapper,
            str(tmp_path),
            iteration=5,
            data_parallel_rank=0,
            checkpoint_name_fn=lambda *a, **k: str(checkpoint_path),
            load_fn=lambda path: {DATALOADER_STATE_KEY: {"position": 5}},
        )


# ---------------------------------------------------------------------------
# Save/restore path parity through Megatron's own save hook
# ---------------------------------------------------------------------------


def _stub_parallel_layout(monkeypatch, checkpointing, *, pp=2, ep=4, tp=2, ep_rank=2):
    """Megatron's mpu answers as a PP=2, EP=4, TP=2 job whose first-stage TP0 rank saves."""
    mpu = checkpointing.mpu
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: pp)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_expert_model_parallel_world_size", lambda: ep)
    monkeypatch.setattr(mpu, "get_expert_model_parallel_rank", lambda: ep_rank)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "is_pipeline_first_stage", lambda ignore_virtual=False: True)


def _save_with_megatron(wrapper, iteration, root, group):
    from megatron.core.rerun_state_machine import RerunDataIterator
    from megatron.training import checkpointing

    checkpointing.maybe_save_dataloader_state(
        RerunDataIterator(wrapper), iteration, str(root), tp_group=group, dp_group=group
    )


def _envelope_wrapper(loader, rank=0, world_size=1):
    return MegatronDataloaderWrapper(loader, data_parallel_rank=rank, data_parallel_world_size=world_size)


def test_save_and_restore_paths_agree_under_pp_ep_tp(tmp_path, monkeypatch, single_process_group):
    """Megatron's save hook and the provider's restore resolve the same file with PP=2, EP=4, TP=2."""
    from megatron.training import checkpointing

    _stub_parallel_layout(monkeypatch, checkpointing)
    source = _envelope_wrapper(_SequentialStatefulLoader())
    assert [next(source) for _ in range(5)] == list(range(5))
    _save_with_megatron(source, 5, tmp_path, single_process_group)
    expected_tail = [next(source) for _ in range(3)]

    saved = tmp_path / "iter_0000005" / "mp_rank_00_000" / "train_dataloader_dprank000.pt"
    assert saved.is_file()
    assert [p.name for p in saved.parent.parent.iterdir()] == ["mp_rank_00_000"]  # no expert suffix
    payload = torch.load(saved, weights_only=False)[DATALOADER_STATE_KEY]
    assert payload[DATALOADER_STATE_PAYLOAD_KEY] == {"position": 5}

    # The restoring rank is a non-first-stage, TP1 rank of PP stage 1; the file must still
    # resolve to the TP0/PP0 slot, so restore has to pass tensor_rank=0 and pipeline_rank=0.
    mpu = checkpointing.mpu
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(mpu, "is_pipeline_first_stage", lambda ignore_virtual=False: False)
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda ignore_virtual=False: True)

    resumed = _envelope_wrapper(_SequentialStatefulLoader())
    assert restore_dataloader_state_from_checkpoint(resumed, str(tmp_path), 5, 0) == saved
    assert [next(resumed) for _ in range(3)] == expected_tail == [5, 6, 7]


def test_restore_refuses_state_saved_under_another_dp_size(tmp_path, monkeypatch, single_process_group):
    from megatron.training import checkpointing

    _stub_parallel_layout(monkeypatch, checkpointing)
    source = _envelope_wrapper(_SequentialStatefulLoader(), rank=0, world_size=1)
    _save_with_megatron(source, 5, tmp_path, single_process_group)

    resumed = _envelope_wrapper(_SequentialStatefulLoader(), rank=0, world_size=2)
    with pytest.raises(RuntimeError, match="topology does not match"):
        restore_dataloader_state_from_checkpoint(resumed, str(tmp_path), 5, 0)


def test_none_payload_is_saved_without_a_file_and_refused_with_the_key(
    tmp_path, monkeypatch, single_process_group
):
    """Megatron skips the file for a None state; a keyed wrapper refuses to save one at all."""
    from megatron.training import checkpointing

    _stub_parallel_layout(monkeypatch, checkpointing)
    _save_with_megatron(MegatronDataloaderWrapper(_NoStateLoader()), 5, tmp_path, single_process_group)
    assert not list(tmp_path.rglob("train_dataloader_dprank*.pt"))

    with pytest.raises(RuntimeError, match="returned no state"):
        _save_with_megatron(_envelope_wrapper(_NoStateLoader()), 5, tmp_path, single_process_group)


def test_legacy_state_saved_without_the_key_is_refused_with_the_key(
    tmp_path, monkeypatch, single_process_group
):
    from megatron.training import checkpointing

    _stub_parallel_layout(monkeypatch, checkpointing)
    legacy = MegatronDataloaderWrapper(_SequentialStatefulLoader())  # key off: plain state
    _save_with_megatron(legacy, 5, tmp_path, single_process_group)

    resumed = _envelope_wrapper(_SequentialStatefulLoader())
    with pytest.raises(RuntimeError, match="no topology-aware state envelope"):
        restore_dataloader_state_from_checkpoint(resumed, str(tmp_path), 5, 0)
