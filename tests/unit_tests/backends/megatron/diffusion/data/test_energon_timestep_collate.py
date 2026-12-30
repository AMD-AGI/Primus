# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""A malformed validation timestep must reach the evaluation as an error, through a real Energon loader.

Energon runs ``task_encoder.batch`` inside an error handler. Any exception it raises is
passed to the loader's ``global_error_handler`` (``log_exception`` for the provider's
validation loader), the batch is skipped, and the loader reads on; it re-raises only a
``FatalSampleError``, or after 100 failures in a row. So a collate check that raises a plain
``ValueError`` still passes a unit test that calls ``batch`` directly, while in a run it logs a
traceback and the evaluation reads a different, partly repeated set of samples.

These tests build a one-shard split from sidecars written the way ingest writes them, read it
through the provider's own validation loader, and expect the second microbatch (the one with the
bad sample) to raise instead of returning another batch.
"""

import io
import json
import os
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

import primus.backends.megatron.data.energon_dataset_provider as provider_module
from primus.backends.megatron.data.diffusion.task_encoders.image import (
    EncodedDiffusionTaskEncoder,
)

MICRO_BATCH = 4
_ABSENT = object()  # a sidecar without the field, as a shard ingested before the column was carried

GOOD_FIRST_BATCH = [0, 4, 0, 4]

# Run in a fresh interpreter (see ``_write_split``): argv is the dataset root, then the shard paths.
_PREPARE_INDEX = """\
import sys

from megatron.energon import BaseWebdatasetFactory

BaseWebdatasetFactory.prepare_dataset(
    parent_path=sys.argv[1],
    paths=sys.argv[2:],
    split_parts_patterns=[("val", "val/.*\\\\.tar")],
    workers=1,
)
"""


def _npy(shape, fill):
    buf = io.BytesIO()
    np.save(buf, np.full(shape, fill, dtype=np.uint16))
    return buf.getvalue()


def _write_split(root, timesteps):
    """One val shard in the layout ``_arrow_to_tar`` writes, with the given sidecar timesteps."""
    energon = pytest.importorskip("megatron.energon")
    assert energon.RepeatDataset is provider_module.RepeatDataset, (
        "megatron.energon was imported again after the provider bound it; "
        "an earlier test dropped it from sys.modules without putting it back"
    )
    (root / "val").mkdir(parents=True)
    shard = root / "val" / "shard_000000.tar"
    with tarfile.open(str(shard), "w") as tar:

        def add(name, data):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        for index, timestep in enumerate(timesteps):
            key = f"k{index}"
            add(f"{key}.t5.bytes", _npy((3, 4), index))
            add(f"{key}.clip.bytes", _npy((4,), index))
            add(f"{key}.mean.bytes", _npy((2, 2, 2), index))
            add(f"{key}.logvar.bytes", _npy((2, 2, 2), index))
            sidecar = {"key": key}
            if timestep is not _ABSENT:
                sidecar["timestep"] = timestep
            add(f"{key}.json", json.dumps(sidecar).encode())
    # In a fresh interpreter: prepare_dataset forks a worker even with workers=1 and waits for it
    # without a timeout, and forking the pytest process after earlier tests started threads can
    # deadlock that worker. The child resolves the packages this session does.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    result = subprocess.run(
        [sys.executable, "-c", _PREPARE_INDEX, str(root), "val/shard_000000.tar"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, f"Energon index build failed:\n{result.stdout}\n{result.stderr}"
    (root / ".nv-meta" / "dataset.yaml").write_text(
        "__module__: megatron.energon\n"
        "__class__: CrudeWebdataset\n"
        "subflavors:\n"
        "  encoding: preencoded_numpy\n"
    )
    return root


@pytest.fixture
def validation_loader(tmp_path, monkeypatch):
    """The provider's real validation loader over a split with the given sidecar timesteps."""
    import megatron.training

    def build(timesteps):
        root = _write_split(tmp_path / "ds", timesteps)
        args = SimpleNamespace(
            skip_train=True,
            eval_iters=2,
            eval_budget_samples=None,
            micro_batch_size=MICRO_BATCH,
            global_batch_size=MICRO_BATCH,
            eval_micro_batch_size=None,
            eval_global_batch_size=None,
            data_parallel_size=1,
            val_num_workers=0,
            num_workers=0,
            prefetch_factor=None,
            data_path=str(root),
            mlperf_mode=False,
        )
        monkeypatch.setattr(megatron.training, "get_args", lambda: args)
        monkeypatch.setattr(provider_module.EnergonDatasetProvider, "_is_dataloader_rank", lambda self: True)
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_rank", lambda: 0)
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_world_size", lambda: 1)
        monkeypatch.setattr(provider_module.parallel_state, "get_data_parallel_group", lambda: None)
        provider = provider_module.EnergonDatasetProvider(task_encoder_factory=EncodedDiffusionTaskEncoder)
        _, valid, _ = provider.create_dataloaders(trainer_config=None, train_val_test_num_samples=[0, 0, 0])
        return valid[0]

    return build


def test_a_well_formed_split_reads_both_microbatches_in_order(validation_loader):
    loader = validation_loader(GOOD_FIRST_BATCH + [1, 5, 2, 6])

    first, second = next(loader), next(loader)

    assert first["timestep"].tolist() == GOOD_FIRST_BATCH
    assert second["timestep"].tolist() == [1, 5, 2, 6]


@pytest.mark.parametrize(
    "bad_batch,message",
    [
        # Every case but `absent` is refused in the cooker (the sidecar helper), before the sample
        # reaches collate; the patterns for the range cases are the cooker's wording ("sample 'k7'
        # carries 9"), which collate's own message does not match. Collate's checks are covered
        # directly in test_task_encoders.py.
        pytest.param([1, _ABSENT, 2, 6], "1 of 4 samples lack a 'timestep' field.*k5", id="absent"),
        pytest.param([1, 5, 2, 9], r"must be in \[0, 7\]; sample 'k7' carries 9", id="out-of-range"),
        pytest.param([1, 5, -1, 6], r"must be in \[0, 7\]; sample 'k6' carries -1", id="negative"),
        pytest.param([1, 5, 2, 2**70], r"must be in \[0, 7\]; sample 'k7' carries", id="beyond-int64"),
        pytest.param([1, 5, 2.5, 6], r"one integer per sample.*'k6' carries 2\.5", id="float"),
        pytest.param([1, 5, 2, True], r"one integer per sample.*'k7' carries True", id="bool"),
        pytest.param([1, 5, [2, 3], 6], r"one integer per sample.*'k6' carries \[2, 3\]", id="not-a-scalar"),
        pytest.param([1, 5, None, 6], "one integer per sample.*'k6' carries None", id="null"),
        pytest.param([1, "5", 2, 6], "one integer per sample.*'k5' carries '5'", id="string"),
        pytest.param([1, 5, 2, {"t": 7}], "one integer per sample.*'k7' carries", id="object"),
    ],
)
def test_a_malformed_timestep_raises_instead_of_the_batch_being_skipped(
    validation_loader, bad_batch, message
):
    from megatron.energon.errors import FatalSampleError

    loader = validation_loader(GOOD_FIRST_BATCH + bad_batch)
    assert next(loader)["timestep"].tolist() == GOOD_FIRST_BATCH

    # Before the checks raised FatalSampleError this returned the first batch again (collate) or a
    # short batch (cooker).
    with pytest.raises(FatalSampleError, match=message):
        next(loader)
