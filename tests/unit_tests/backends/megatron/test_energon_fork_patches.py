###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
energon_fork_patches against the installed Energon.

The patch rewrites Energon source it was written against (the version pinned in
requirements.txt) and refuses on any other. These tests build a small dataset,
apply the patch to the Energon that is actually installed, and read the dataset
through Energon's own loaders under forkserver. A version bump that moves the
rewritten code therefore fails here rather than in a training run.
"""

import contextlib
import io
import multiprocessing
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
import threading

import pytest

energon = pytest.importorskip("megatron.energon")

from megatron.energon import (  # noqa: E402
    Cooker,
    DefaultTaskEncoder,
    TextSample,
    WorkerConfig,
    basic_sample_keys,
    get_loader,
    get_savable_loader,
    get_train_dataset,
    stateless,
)

from primus.backends.megatron.data.energon_dataset_provider import (  # noqa: E402
    pin_start_method_for_workers,
)
from primus.backends.megatron.patches import (  # noqa: E402
    dataloader_patch,
    energon_fork_patches,
)

NUM_SAMPLES = 24
NUM_WORKERS = 2
BATCH_SIZE = 4


@stateless
def cook_text(sample: dict) -> TextSample:
    """Module-level, so the task encoder pickles."""
    return TextSample(**basic_sample_keys(sample), text=sample["txt"])


class _CrudeTextEncoder(DefaultTaskEncoder):
    cookers = [Cooker(cook_text)]


def _write_shard(path, start, stop):
    with tarfile.open(path, "w") as tar:
        for i in range(start, stop):
            for ext, payload in (("txt", f"sample {i}"), ("cls", str(i % 3))):
                data = payload.encode()
                info = tarfile.TarInfo(f"{i:06d}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


_DATASET_YAMLS = {
    # CrudeWebdataset: the identity sample loader and the part_filter default.
    "crude.yaml": "__module__: megatron.energon\n__class__: CrudeWebdataset\n",
    # CrudeWebdataset with an explicit part list: the part_filter closure.
    "crude_parts.yaml": (
        "__module__: megatron.energon\n__class__: CrudeWebdataset\npart_filter: [txt, cls]\n"
    ),
    # field_map: the field-map sample loader, its part_filter and the keyed loader.
    "field_map.yaml": (
        "sample_type:\n  __module__: megatron.energon\n  __class__: TextSample\n" "field_map:\n  text: txt\n"
    ),
}


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("energon_ds")
    half = NUM_SAMPLES // 2
    _write_shard(root / "shard-000000.tar", 0, half)
    _write_shard(root / "shard-000001.tar", half, NUM_SAMPLES)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from megatron.energon.cli.main import main; sys.exit(main())",
            "prepare",
            str(root),
            "--non-interactive",
            "--split-ratio",
            "1,0,0",
            "--skip-dataset-yaml",
            "--no-progress",
        ],
        check=True,
        capture_output=True,
    )
    for name, text in _DATASET_YAMLS.items():
        (root / ".nv-meta" / name).write_text(text)
    return root


@pytest.fixture(scope="module")
def patched():
    """Apply the patch once, to the installed Energon.

    Before applying it, the dataset classes must still be unpicklable, otherwise
    the tests below would pass whether or not the patch did anything.
    """
    from megatron.energon.flavors import crude

    if not getattr(WorkerConfig, energon_fork_patches._PATCHED_ATTR, False):
        default = crude.CrudeWebdataset.__init__.__kwdefaults__["part_filter"]
        with pytest.raises((AttributeError, pickle.PicklingError, TypeError)):
            pickle.dumps(default)
        assert energon_fork_patches.install_picklable_energon()
    assert not energon_fork_patches.install_picklable_energon()  # idempotent


def _dataset(dataset_dir, yaml_name, seed_offset=0):
    worker_config = WorkerConfig(rank=0, world_size=1, num_workers=NUM_WORKERS, seed_offset=seed_offset)
    task_encoder = _CrudeTextEncoder() if yaml_name.startswith("crude") else DefaultTaskEncoder()
    dataset = get_train_dataset(
        str(dataset_dir),
        dataset_config=yaml_name,
        batch_size=BATCH_SIZE,
        task_encoder=task_encoder,
        worker_config=worker_config,
        shuffle_buffer_size=None,
        max_samples_per_sequence=2,
        virtual_epoch_length=0,
    )
    return dataset, worker_config


def _texts(loader, n_batches):
    out = []
    for batch, _ in zip(loader, range(n_batches)):
        out.extend(batch.text)
    return out


def _fork_reference(job, *args):
    """Run one fork-reference read in a fresh interpreter and return its result.

    Energon hardcodes the fork start method. Forking DataLoader workers from the
    pytest process, which by then has a GPU runtime and many threads, inherits
    locks held by those threads and the workers block forever. A new process is
    single-threaded, as it is when this file runs alone. The timeout turns a
    future hang into a failure.
    """
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "result.pt")
        subprocess.run(
            [sys.executable, os.path.abspath(__file__), job, out, *map(str, args)],
            check=True,
            timeout=_FORK_REFERENCE_TIMEOUT_S,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
        )
        # torch.save, not pickle: the results hold tensors, and plain pickle stores their
        # storages in torch's legacy byte format. Megatron-LM's safe_globals replaces
        # torch's loader for that format with a weights_only=True one, which refuses it.
        return torch.load(out, weights_only=True)


_FORK_REFERENCE_TIMEOUT_S = 300


# Captured before any test patches it, for the fork reference run.
from torch.utils.data import DataLoader  # noqa: E402

_STOCK_DATALOADER_INIT = DataLoader.__init__


@contextlib.contextmanager
def _forkserver_dataloaders():
    """What the two patches set up for a run: DataLoader.__init__ replacing
    Energon's hardcoded fork, and forkserver as the process start method."""
    previous = multiprocessing.get_start_method(allow_none=True)
    dataloader_patch._install_dataloader_monkeypatch("forkserver")
    pin_start_method_for_workers("forkserver")
    try:
        yield
    finally:
        DataLoader.__init__ = _STOCK_DATALOADER_INIT
        multiprocessing.set_start_method(previous, force=True)


def test_the_patch_refuses_an_energon_it_was_not_written_for():
    class NotEnergon:
        def __init__(self):
            self.x = 1

    with pytest.raises(RuntimeError, match="megatron-energon==7.3.2"):
        energon_fork_patches._check_anchors("NotEnergon", NotEnergon, [("lambda sample: sample", "x")])


@pytest.fixture
def unpatched_energon(monkeypatch):
    """Make the process look as if the no-fork patch had not been applied yet."""
    from megatron.energon.worker import WorkerConfig

    monkeypatch.setattr(WorkerConfig, energon_fork_patches._PATCHED_ATTR, False, raising=False)


def test_a_refusal_changes_nothing_and_require_raises_it(monkeypatch, unpatched_energon):
    """run_patches only logs a failing patch, so the provider-side check must raise the refusal."""
    from megatron.energon.flavors import crude
    from megatron.energon.flavors.webdataset import default_generic_webdataset as dgw

    crude_init = crude.CrudeWebdataset.__init__
    generic_init = dgw.DefaultGenericWebdatasetFactory.__init__
    # A tree in which the second class does not match: the first must not be rewritten either.
    monkeypatch.setattr(
        energon_fork_patches,
        "_GENERIC_WEBDATASET_REPLACEMENTS",
        [("this fragment is not in any Energon\n", "x")],
    )

    with pytest.raises(RuntimeError, match="megatron-energon==7.3.2"):
        energon_fork_patches.install_picklable_energon()
    assert crude.CrudeWebdataset.__init__ is crude_init
    assert dgw.DefaultGenericWebdatasetFactory.__init__ is generic_init

    with pytest.raises(RuntimeError, match="dataloader_mp_context='forkserver'.*megatron-energon==7.3.2"):
        energon_fork_patches.require_picklable_energon("forkserver")


def test_require_refuses_python_before_3_11(monkeypatch, unpatched_energon):
    from types import SimpleNamespace

    monkeypatch.setattr(energon_fork_patches, "sys", SimpleNamespace(version_info=(3, 10, 14)))
    with pytest.raises(RuntimeError, match="Python 3.11"):
        energon_fork_patches.require_picklable_energon("spawn")


def test_require_is_a_no_op_for_fork_and_once_applied(monkeypatch):
    def must_not_run():
        raise AssertionError("install_picklable_energon should not run")

    monkeypatch.setattr(energon_fork_patches, "install_picklable_energon", must_not_run)
    energon_fork_patches.require_picklable_energon(None)
    energon_fork_patches.require_picklable_energon("fork")
    monkeypatch.setattr(energon_fork_patches, "is_energon_picklable", lambda: True)
    energon_fork_patches.require_picklable_energon("forkserver")


def test_the_pinned_version_is_what_requirements_pin():
    from pathlib import Path

    requirements = Path(__file__).resolve().parents[4] / "requirements.txt"
    pins = [line.strip() for line in requirements.read_text().splitlines()]
    assert f"megatron-energon=={energon_fork_patches.ENERGON_PINNED_VERSION}" in pins


def test_worker_config_drops_what_does_not_pickle(patched):
    config = WorkerConfig(rank=0, world_size=1, num_workers=1, data_parallel_group=threading.Lock())
    clone = pickle.loads(pickle.dumps(config))
    assert clone.data_parallel_group is None
    assert (clone.rank, clone.world_size, clone.num_workers) == (0, 1, 1)


@pytest.mark.parametrize("yaml_name", sorted(_DATASET_YAMLS))
def test_dataset_pickles(patched, dataset_dir, yaml_name):
    dataset, _ = _dataset(dataset_dir, yaml_name)
    pickle.loads(pickle.dumps(dataset))


@pytest.mark.parametrize("yaml_name", sorted(_DATASET_YAMLS))
@pytest.mark.parametrize("savable", [False, True], ids=["get_loader", "get_savable_loader"])
def test_forkserver_reads_what_fork_reads(patched, dataset_dir, yaml_name, savable):
    """Same samples, same order, with the workers started by forkserver instead of fork."""
    make_loader = get_savable_loader if savable else get_loader
    n_batches = NUM_SAMPLES // BATCH_SIZE

    # Reference: Energon's own (hardcoded) fork path, in a fresh process.
    expected = _fork_reference("texts", dataset_dir, yaml_name, int(savable))
    assert sorted(expected) == sorted(f"sample {i}" for i in range(NUM_SAMPLES))

    # As EnergonDatasetProvider does: the savable loader builds its own
    # multiprocessing objects, which must come from the same context.
    with _forkserver_dataloaders():
        dataset, worker_config = _dataset(dataset_dir, yaml_name)
        loader = make_loader(dataset)
        assert loader.multiprocessing_context.get_start_method() == "forkserver"
        got = _texts(loader, n_batches)
    assert got == expected


def test_seed_offset_changes_the_order_not_the_samples(patched, dataset_dir):
    n_batches = NUM_SAMPLES // BATCH_SIZE
    orders = []
    with _forkserver_dataloaders():
        for seed_offset in (0, 4096):
            dataset, _ = _dataset(dataset_dir, "crude.yaml", seed_offset=seed_offset)
            orders.append(_texts(get_loader(dataset), n_batches))
    assert sorted(orders[0]) == sorted(orders[1])
    assert orders[0] != orders[1]


# The Flux training path: EncodedDiffusionTaskEncoder on a pre-encoded CrudeWebdataset
# (subflavor encoding: preencoded), read through get_savable_loader as EnergonDatasetProvider
# does. On rocm/primus:v26.8 Energon's forked workers abort ("Memory critical error ... Memory
# in use") once Inductor's coordinate_descent_tuning has run in the parent, so this is the
# loader that has to start its workers with forkserver.

_FLUX_KEYS = ("latents", "mean", "logvar", "prompt_embeds", "pooled_prompt_embeds")


def _write_flux_shard(path, start, stop):
    """The parts of a resample-encoded Flux sample (as /data/coco_schnell_256_resample_encoded)."""
    import torch

    with tarfile.open(path, "w") as tar:
        for i in range(start, stop):
            g = torch.Generator().manual_seed(i)
            shapes = {"latents": (4, 4, 4), "mean": (4, 4, 4), "logvar": (4, 4, 4)}
            shapes.update(prompt_embeds=(8, 16), pooled_prompt_embeds=(16,))
            for key in _FLUX_KEYS:
                buf = io.BytesIO()
                torch.save(torch.randn(*shapes[key], generator=g), buf)
                info = tarfile.TarInfo(f"{i:06d}.{key}.pth")
                info.size = buf.tell()
                buf.seek(0)
                tar.addfile(info, buf)


@pytest.fixture(scope="module")
def flux_dataset_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("energon_flux_ds")
    half = NUM_SAMPLES // 2
    _write_flux_shard(root / "000000.tar", 0, half)
    _write_flux_shard(root / "000001.tar", half, NUM_SAMPLES)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from megatron.energon.cli.main import main; sys.exit(main())",
            "prepare",
            str(root),
            "--non-interactive",
            "--split-ratio",
            "1,0,0",
            "--skip-dataset-yaml",
            "--no-progress",
        ],
        check=True,
        capture_output=True,
    )
    (root / ".nv-meta" / "dataset.yaml").write_text(
        "__module__: megatron.energon\n__class__: CrudeWebdataset\nsubflavors:\n  encoding: preencoded\n"
    )
    return root


def _flux_batches(dataset_dir, n_batches):
    from primus.backends.megatron.data.diffusion.task_encoders import (
        EncodedDiffusionTaskEncoder,
    )

    dataset = get_train_dataset(
        str(dataset_dir),
        batch_size=BATCH_SIZE,
        task_encoder=EncodedDiffusionTaskEncoder(worker_config=None),  # as FluxPretrainTrainer
        worker_config=WorkerConfig(rank=0, world_size=1, num_workers=NUM_WORKERS),
        shuffle_buffer_size=None,
        max_samples_per_sequence=2,
        virtual_epoch_length=0,
    )
    loader = get_savable_loader(dataset)
    batches = [batch for batch, _ in zip(loader, range(n_batches))]
    return loader.multiprocessing_context.get_start_method(), batches


def test_flux_preencoded_batches_are_the_same_under_forkserver(patched, flux_dataset_dir):
    import torch

    n_batches = NUM_SAMPLES // BATCH_SIZE
    method, expected = _fork_reference("flux", flux_dataset_dir)  # Energon's hardcoded context
    assert method == "fork"
    assert set(expected[0]) == set(_FLUX_KEYS)

    with _forkserver_dataloaders():
        method, got = _flux_batches(flux_dataset_dir, n_batches)
    assert method == "forkserver"
    assert len(got) == len(expected) == n_batches
    for b_got, b_exp in zip(got, expected):
        assert b_got.keys() == b_exp.keys()
        for key in b_exp:
            assert torch.equal(b_got[key], b_exp[key]), key


def _fork_reference_main(job, out, dataset_dir, *rest):
    """Entry point of _fork_reference: energon's own fork path, patch applied as in the tests."""
    energon_fork_patches.install_picklable_energon()
    if job == "texts":
        yaml_name, savable = rest
        make_loader = get_savable_loader if int(savable) else get_loader
        dataset, _ = _dataset(dataset_dir, yaml_name)
        loader = make_loader(dataset)
        assert loader.multiprocessing_context.get_start_method() == "fork"
        result = _texts(loader, NUM_SAMPLES // BATCH_SIZE)
    else:
        result = _flux_batches(dataset_dir, NUM_SAMPLES // BATCH_SIZE)
    import torch

    torch.save(result, out)


if __name__ == "__main__":
    _fork_reference_main(*sys.argv[1:])
