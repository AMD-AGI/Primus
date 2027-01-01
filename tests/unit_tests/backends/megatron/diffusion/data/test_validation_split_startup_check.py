# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""A validation split without per-sample timesteps must be refused at startup, not at the first evaluation.

``eval_timestep_source: dataset`` needs every validation sample to carry the ``timestep`` of its
sidecar. A split ingested before the ingest carried that column through has none, and before the startup
check the run trained up to its first evaluation (step 512 in the shipped recipes) and stopped there.

The splits here are real Energon datasets: shards written in the layout ``_arrow_to_tar`` writes,
indexed by Energon's own ``prepare_dataset`` in a fresh interpreter (the helpers of
``test_energon_timestep_collate``), and read back through ``WebdatasetMeta``, as the loader does.
"""

import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from megatron.energon.errors import FatalSampleError

import primus
import primus.backends.megatron.data.diffusion.validation_split as validation_split
import primus.backends.megatron.data.energon_dataset_provider as provider_module
from primus.backends.megatron.training.eval_budget import EvalCoverageError
from tests.unit_tests.backends.megatron.diffusion.data.test_energon_timestep_collate import (
    _ABSENT,
    _PREPARE_INDEX,
    _npy,
    _write_split,
)

OLD_SPLIT = [_ABSENT] * 4
NEW_SPLIT = [0, 4, 0, 4]


def _args(root, **overrides):
    base = dict(
        eval_iters=2,
        eval_budget_samples=None,
        micro_batch_size=4,
        global_batch_size=4,
        eval_micro_batch_size=None,
        eval_global_batch_size=None,
        data_parallel_size=1,
        val_num_workers=0,
        mlperf_mode=False,
        eval_timestep_source="dataset",
        data_path=str(root),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _write_tar(path, prefix, timesteps):
    """One shard in the layout ``_arrow_to_tar`` writes: a sample per timestep, keys ``<prefix>k<index>``."""
    with tarfile.open(str(path), "w") as tar:

        def add(member, data):
            info = tarfile.TarInfo(name=member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        for index, timestep in enumerate(timesteps):
            key = f"{prefix}k{index}"
            add(f"{key}.t5.bytes", _npy((3, 4), index))
            add(f"{key}.clip.bytes", _npy((4,), index))
            add(f"{key}.mean.bytes", _npy((2, 2, 2), index))
            add(f"{key}.logvar.bytes", _npy((2, 2, 2), index))
            sidecar = {"key": key}
            if timestep is not _ABSENT:
                sidecar["timestep"] = timestep
            add(f"{key}.json", json.dumps(sidecar).encode())


def _write_shards(root, shards, split_parts=None, exclude=()):
    """A real split of val shards, one list of sidecar timesteps per shard, with an explicit ``split.yaml``.

    ``split_parts`` replaces the ``val`` entry Energon wrote (for a brace pattern); ``exclude`` is
    written as the split's ``exclude`` list.
    """
    pytest.importorskip("megatron.energon")
    (root / "val").mkdir(parents=True)
    names = []
    for shard_index, timesteps in enumerate(shards):
        name = f"val/shard_{shard_index:06d}.tar"
        names.append(name)
        _write_tar(root / name, f"s{shard_index}", timesteps)
    result = subprocess.run(
        [sys.executable, "-c", _PREPARE_INDEX, str(root), *names],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)},
    )
    assert result.returncode == 0, f"Energon index build failed:\n{result.stdout}\n{result.stderr}"
    (root / ".nv-meta" / "dataset.yaml").write_text(
        "__module__: megatron.energon\n__class__: CrudeWebdataset\nsubflavors:\n  encoding: preencoded_numpy\n"
    )
    if split_parts is not None or exclude:
        listed = split_parts if split_parts is not None else names
        lines = ["split_parts:", "  val:"] + [f"  - {entry}" for entry in listed]
        if exclude:
            lines += ["exclude:"] + [f"  - {entry}" for entry in exclude]
        else:
            lines.append("exclude: []")
        (root / ".nv-meta" / "split.yaml").write_text("\n".join(lines) + "\n")
    return root


def _rewrite_first_shard(root, members):
    """Replace the first shard of a split with a tar of the given ``(name, bytes)`` members."""
    with tarfile.open(str(root / "val" / "shard_000000.tar"), "w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _set_shard_count(root, shard, count):
    """Edit the sample count Energon's index holds for a shard."""
    info_path = root / ".nv-meta" / ".info.json"
    info = json.loads(info_path.read_text())
    assert shard in info["shard_counts"]
    info["shard_counts"][shard] = count
    info_path.write_text(json.dumps(info))


@pytest.fixture
def logged(monkeypatch):
    """The lines the check logs."""
    lines = []
    monkeypatch.setattr(validation_split, "log_rank_0", lines.append)
    return lines


@pytest.fixture
def split_reads(monkeypatch):
    """What the check touched: each resolution of a split and each read of a shard, in order.

    Recorded rather than made to fail: the check skips a dataset it cannot resolve, so a failure
    raised from inside the resolution would be swallowed and the test would pass on code that reads.
    """
    reads = []
    real_from_config = validation_split.WebdatasetMeta.from_config
    real_first_sidecar = validation_split._first_sidecar

    def from_config(*args, **kwargs):
        reads.append("resolve")
        return real_from_config(*args, **kwargs)

    def first_sidecar(*args, **kwargs):
        reads.append("read")
        return real_first_sidecar(*args, **kwargs)

    monkeypatch.setattr(validation_split.WebdatasetMeta, "from_config", staticmethod(from_config))
    monkeypatch.setattr(validation_split, "_first_sidecar", first_sidecar)
    return reads


check = provider_module.EnergonDatasetProvider._check_evaluation_config


class TestTheFirstSidecarDecides:
    def test_a_split_without_the_column_is_refused_and_the_message_names_the_fix(self, tmp_path):
        root = _write_split(tmp_path / "ds", OLD_SPLIT)

        with pytest.raises(EvalCoverageError) as caught:
            check(_args(root))

        message = str(caught.value)
        assert str(root) in message
        assert "shard_000000.tar" in message
        assert "'k0'" in message
        assert "carries no 'timestep'" in message
        # The cause is a condition ("If this is ..., ingested before ..."), not a fact: a split that never had
        # the column gets the same message.
        assert (
            "If this is the MLPerf validation split, ingested before that column was carried through, "
            "replace it as follows."
        ) in message
        assert "was ingested before" not in message
        # The steps: re-ingest with the val-only config, then either use that directory for an
        # evaluation-only run or move the old val/ out of the dataset the run trains on, move the new val/
        # in and re-index with the command that reproduces what ingest wrote. Pointing a training run's
        # data_path at the val-only directory is not offered: its train split is empty.
        assert "Re-ingest the validation split into a fresh directory with" in message
        assert "mlperf_flux1_val.yaml" in message
        assert "For an evaluation-only run, point data_path at the new directory" in message
        assert f"Otherwise move the old val/ out of {root}" in message
        assert f"move the new val/ into {root}" in message
        assert (
            f"re-index with `energon prepare {root} --split-parts 'train:train/.*' "
            "--split-parts 'val:val/.*' --force-overwrite --skip-dataset-yaml`"
        ) in message
        assert "a plain energon prepare asks for a train/val/test ratio" in message
        assert "primus/configs/data/megatron/diffusion/README.md" in message
        assert "and point data_path at it" not in message
        assert "re-run energon prepare" not in message

    def test_a_root_with_a_space_is_quoted_in_the_command(self, tmp_path):
        root = _write_split(tmp_path / "my dataset", OLD_SPLIT)

        with pytest.raises(EvalCoverageError) as caught:
            check(_args(root))

        assert f"`energon prepare '{root}' --split-parts" in str(caught.value)

    def test_every_repo_path_and_flag_the_message_names_exists(self, tmp_path):
        # The drift that would break the message: a file it names renamed, or a flag it gives that energon
        # prepare does not have or the docs do not show. Prose in the docs is free to change.
        from megatron.energon.tools.prepare import command as energon_prepare

        root = _write_split(tmp_path / "ds", OLD_SPLIT)
        with pytest.raises(EvalCoverageError) as caught:
            check(_args(root))
        message = str(caught.value).replace(str(root), "<root>")

        repo = Path(primus.__file__).parent.parent
        paths = {path.rstrip(".") for path in re.findall(r"primus/[\w./-]+", message)}
        assert {Path(path).name for path in paths} == {"mlperf_flux1_val.yaml", "README.md"}
        for path in paths:
            assert (repo / path).is_file(), f"the message names {path}, which is not in the repo"

        flags = set(re.findall(r"--[a-z][a-z-]*", message))
        assert flags == {"--split-parts", "--force-overwrite", "--skip-dataset-yaml"}
        energon_flags = {
            opt for param in energon_prepare.params for opt in (*param.opts, *param.secondary_opts)
        }
        assert flags <= energon_flags, f"energon prepare has no {sorted(flags - energon_flags)}"
        for path in paths:
            text = (repo / path).read_text()
            assert all(flag in text for flag in flags), f"{path} does not show {sorted(flags)}"

    def test_a_split_with_the_column_is_accepted(self, tmp_path, logged):
        root = _write_split(tmp_path / "ds", NEW_SPLIT)

        check(_args(root))

        assert logged == ["Validation split carries timesteps (checked sample 'k0' of val/shard_000000.tar)"]

    def test_mlperf_mode_reads_the_split_too(self, tmp_path):
        root = _write_split(tmp_path / "ds", OLD_SPLIT)

        with pytest.raises(EvalCoverageError, match="carries no 'timestep'"):
            check(_args(root, mlperf_mode=True))

    @pytest.mark.parametrize(
        "first,message",
        [
            pytest.param(9, r"must be in \[0, 7\]; sample 'k0' carries 9", id="out-of-range"),
            pytest.param(-1, r"must be in \[0, 7\]; sample 'k0' carries -1", id="negative"),
            pytest.param(None, "one integer per sample.*'k0' carries None", id="null"),
            pytest.param(2.5, r"one integer per sample.*'k0' carries 2\.5", id="float"),
            pytest.param(True, "one integer per sample.*'k0' carries True", id="bool"),
            pytest.param("3", "one integer per sample.*'k0' carries '3'", id="string"),
        ],
    )
    def test_a_value_the_cookers_refuse_is_refused_at_startup(self, tmp_path, first, message):
        from megatron.energon.errors import FatalSampleError

        root = _write_split(tmp_path / "ds", [first, 1, 2, 3])

        with pytest.raises(FatalSampleError, match=message):
            check(_args(root))

    def test_exactly_one_sidecar_is_read(self, tmp_path, monkeypatch):
        root = _write_split(tmp_path / "ds", NEW_SPLIT)
        extracted = []
        real = tarfile.TarFile.extractfile
        monkeypatch.setattr(
            tarfile.TarFile,
            "extractfile",
            lambda self, member: extracted.append(member.name) or real(self, member),
        )

        check(_args(root))

        assert extracted == ["k0.json"]

    def test_a_first_shard_without_any_sidecar_is_refused_with_the_fix(self, tmp_path):
        root = _write_shards(tmp_path / "ds", [NEW_SPLIT])
        _rewrite_first_shard(root, [("k0.t5.bytes", b"\x00" * 8)])

        with pytest.raises(EvalCoverageError, match="holds no JSON sidecar") as caught:
            check(_args(root))

        message = str(caught.value)
        assert "the shard may be truncated" in message and "Restore the shard." in message
        assert "Re-ingest the validation split into a fresh directory" in message

    def test_a_truncated_first_shard_is_reported_as_one_that_may_be_truncated(self, tmp_path):
        # tarfile ends its iteration silently at a header cut off after the first member, so the shard
        # looks like one without a sidecar; the message must not assert that as the cause.
        root = _write_shards(tmp_path / "ds", [NEW_SPLIT])
        shard = root / "val" / "shard_000000.tar"
        shard.write_bytes(shard.read_bytes()[:1500])

        with pytest.raises(EvalCoverageError, match="holds no JSON sidecar") as caught:
            check(_args(root))

        assert "may be truncated" in str(caught.value)

    @pytest.mark.parametrize("case", ["missing-column", "no-sidecar", "unreadable", "unparseable"])
    def test_every_refusal_that_offers_the_replacement_says_when_it_applies(self, tmp_path, case):
        if case == "missing-column":
            root = _write_split(tmp_path / "ds", OLD_SPLIT)
        else:
            root = _write_shards(tmp_path / "ds", [NEW_SPLIT])
            shard = root / "val" / "shard_000000.tar"
            if case == "no-sidecar":
                _rewrite_first_shard(root, [("k0.t5.bytes", b"\x00" * 8)])
            elif case == "unreadable":
                shard.write_bytes(b"not a tar file" * 100)
            else:
                _rewrite_first_shard(root, [("k0.json", b'{"key": "k0", "timestep": ')])

        with pytest.raises(EvalCoverageError) as caught:
            check(_args(root))

        message = str(caught.value)
        assert "If this is the MLPerf validation split" in message
        assert message.lower().count("re-ingest the validation split") == 1
        assert f"move the old val/ out of {root}" in message
        assert f"`energon prepare {root} --split-parts" in message
        if case != "missing-column":
            assert "Restore the shard." in message

    def test_an_unreadable_first_shard_raises_an_error_that_names_the_dataset_and_the_shard(self, tmp_path):
        # The first evaluation would fail on it too, so it is not skipped like an unresolvable dataset.
        root = _write_shards(tmp_path / "ds", [NEW_SPLIT])
        (root / "val" / "shard_000000.tar").write_bytes(b"not a tar file" * 100)

        with pytest.raises(EvalCoverageError) as caught:
            check(_args(root))

        message = str(caught.value)
        assert str(root) in message and "val/shard_000000.tar" in message
        assert "cannot be read (ReadError" in message
        assert "Restore the shard." in message
        assert isinstance(caught.value.__cause__, tarfile.ReadError)

    @pytest.mark.parametrize(
        "sidecar,cause",
        [
            pytest.param(b'{"key": "k0", "timestep": ', json.JSONDecodeError, id="truncated"),
            pytest.param(b"\xff\xfe not utf-8", UnicodeDecodeError, id="not-utf8"),
        ],
    )
    def test_a_corrupt_first_sidecar_raises_an_error_that_names_the_dataset_and_the_shard(
        self, tmp_path, sidecar, cause
    ):
        root = _write_shards(tmp_path / "ds", [NEW_SPLIT])
        _rewrite_first_shard(root, [("k0.json", sidecar)])

        with pytest.raises(EvalCoverageError) as caught:
            check(_args(root))

        message = str(caught.value)
        assert str(root) in message and "val/shard_000000.tar" in message and "sample 'k0'" in message
        assert "cannot be parsed" in message
        assert "Restore the shard." in message
        assert isinstance(caught.value.__cause__, cause)

    def test_a_value_the_cookers_refuse_is_still_the_cookers_own_error(self, tmp_path):
        # Not wrapped: it names the sample and the value already.
        root = _write_split(tmp_path / "ds", [9, 1, 2, 3])

        with pytest.raises(FatalSampleError, match="sample 'k0' carries 9") as caught:
            check(_args(root))

        assert not isinstance(caught.value, EvalCoverageError)

    def test_a_first_shard_the_index_counts_as_empty_is_not_the_one_that_decides(self, tmp_path, split_reads):
        # Energon's prepare refuses an empty shard, so this takes edited metadata: shard 0 is emptied and
        # counted as 0 in the index. The counts are already loaded, so skipping it costs no read.
        old = _write_shards(tmp_path / "old", [NEW_SPLIT, OLD_SPLIT])
        new = _write_shards(tmp_path / "new", [OLD_SPLIT, NEW_SPLIT])
        for root in (old, new):
            _rewrite_first_shard(root, [])
            _set_shard_count(root, "val/shard_000000.tar", 0)

        with pytest.raises(EvalCoverageError, match=r"first shard val/shard_000001.tar, sample 's1k0'"):
            check(_args(old))
        check(_args(new))
        assert split_reads == ["resolve", "read", "resolve", "read"]

    def test_only_the_first_sample_decides(self, tmp_path):
        # Documented limit: a later sample without the column is not seen here; the collate stops the
        # first evaluation on it (test_energon_timestep_collate).
        root = _write_split(tmp_path / "ds", [0, 1, 2, _ABSENT])

        check(_args(root))


class TestWhenTheCheckRuns:
    def test_a_split_is_resolved_and_read_once_when_the_check_applies(self, tmp_path, split_reads):
        root = _write_split(tmp_path / "ds", NEW_SPLIT)

        check(_args(root))

        assert split_reads == ["resolve", "read"]

    def test_the_equidistant_source_does_not_read_the_split(self, tmp_path, split_reads):
        root = _write_split(tmp_path / "ds", OLD_SPLIT)

        check(_args(root, eval_timestep_source="equidistant"))

        assert split_reads == []

    def test_an_unset_source_does_not_read_the_split(self, tmp_path, split_reads):
        root = _write_split(tmp_path / "ds", OLD_SPLIT)
        args = _args(root)
        del args.eval_timestep_source

        check(args)

        assert split_reads == []

    def test_an_evaluation_that_is_off_does_not_read_the_split(self, tmp_path, split_reads):
        root = _write_split(tmp_path / "ds", OLD_SPLIT)

        check(_args(root, eval_iters=0))

        assert split_reads == []


class TestSplitResolution:
    @pytest.mark.parametrize(
        "listed",
        [
            pytest.param(["val/shard_000000.tar", "val/shard_000001.tar"], id="explicit-list"),
            pytest.param(["val/shard_{000000..000001}.tar"], id="brace-pattern"),
        ],
    )
    def test_the_first_shard_of_either_split_yaml_form_is_read(self, tmp_path, listed):
        # Shard 0 carries the column, shard 1 does not: a check on the wrong shard would pass or fail
        # the other way round.
        old_first = _write_shards(tmp_path / "old_first", [OLD_SPLIT, NEW_SPLIT], split_parts=listed)
        new_first = _write_shards(tmp_path / "new_first", [NEW_SPLIT, OLD_SPLIT], split_parts=listed)
        # The form under test is what the loader reads: Energon's own prepare writes a brace pattern,
        # so the split.yaml is the one this test wrote.
        written = (old_first / ".nv-meta" / "split.yaml").read_text()
        assert ("{" in written) == ("{" in listed[0])

        with pytest.raises(EvalCoverageError, match=r"first shard val/shard_000000.tar, sample 's0k0'"):
            check(_args(old_first))
        check(_args(new_first))

    def test_an_excluded_first_shard_is_skipped(self, tmp_path):
        root = _write_shards(
            tmp_path / "ds",
            [OLD_SPLIT, NEW_SPLIT],
            split_parts=["val/shard_{000000..000001}.tar"],
            exclude=["val/shard_000000.tar"],
        )

        check(_args(root))

    def test_the_first_entry_of_a_data_path_list_is_read(self, tmp_path):
        root = _write_split(tmp_path / "ds", OLD_SPLIT)

        with pytest.raises(EvalCoverageError, match="carries no 'timestep'"):
            check(_args(root, data_path=[str(root), str(tmp_path / "other")]))

    def test_a_metadataset_file_is_skipped_with_a_log_line(self, tmp_path, logged):
        metadataset = tmp_path / "blend.yaml"
        metadataset.write_text("__module__: megatron.energon\n__class__: MetadatasetV2\n")

        check(_args(metadataset))

        assert len(logged) == 1 and "Validation split not checked at startup" in logged[0]

    def test_a_dataset_without_a_val_split_is_skipped_so_that_the_loader_decides(self, tmp_path, logged):
        # Without this, a training run on a train-only dataset with the dataset source would stop here
        # instead of reaching the handler that turns evaluation off.
        root = _write_split(tmp_path / "ds", NEW_SPLIT)
        (root / ".nv-meta" / "split.yaml").write_text("split_parts:\n  train:\n  - val/shard_000000.tar\n")

        check(_args(root))

        assert len(logged) == 1 and "Validation split not checked at startup" in logged[0]

    def test_a_missing_path_is_skipped_so_that_the_loader_names_it(self, tmp_path, logged):
        check(_args(tmp_path / "does_not_exist"))

        assert len(logged) == 1 and "Validation split not checked at startup" in logged[0]

    def test_no_data_path_is_skipped(self, tmp_path, logged):
        args = _args(tmp_path)
        del args.data_path

        check(args)

        assert logged == ["Validation split not checked at startup: no data_path"]


class TestRefusalBeforeAnyLoader:
    @pytest.fixture
    def provider(self, monkeypatch):
        """``create_dataloaders`` with the rank plumbing stubbed and every loader entry point a failure."""
        import megatron.training

        def loader_built(*args, **kwargs):
            raise AssertionError("a loader was built before the startup check")

        for name in ("get_train_dataset", "get_val_datasets", "get_savable_loader", "get_loader"):
            monkeypatch.setattr(provider_module, name, loader_built)

        def build(args, dataloader_rank=True):
            monkeypatch.setattr(megatron.training, "get_args", lambda: args)
            monkeypatch.setattr(
                provider_module.EnergonDatasetProvider, "_is_dataloader_rank", lambda self: dataloader_rank
            )
            instance = provider_module.EnergonDatasetProvider(task_encoder_factory=object)
            return instance.create_dataloaders(trainer_config=None, train_val_test_num_samples=[0, 0, 0])

        return build

    def test_an_old_split_stops_create_dataloaders_before_any_loader_is_built(self, tmp_path, provider):
        root = _write_split(tmp_path / "ds", OLD_SPLIT)

        with pytest.raises(EvalCoverageError, match="carries no 'timestep'"):
            provider(_args(root, skip_train=True))

    def test_a_rank_without_a_dataloader_refuses_too(self, tmp_path, provider):
        # A refusal only the dataloader ranks raise would leave the others waiting in a collective.
        root = _write_split(tmp_path / "ds", OLD_SPLIT)

        with pytest.raises(EvalCoverageError, match="carries no 'timestep'"):
            provider(_args(root, skip_train=True), dataloader_rank=False)

    def test_a_rank_without_a_dataloader_accepts_a_new_split(self, tmp_path, provider):
        root = _write_split(tmp_path / "ds", NEW_SPLIT)

        assert provider(_args(root, skip_train=True), dataloader_rank=False) == (None, None, None)


@pytest.mark.skipif(shutil.which("energon") is None, reason="the energon CLI is not installed")
class TestTheReplacementStepsWork:
    """The training-run steps of the refusal, followed on a real train+val Energon dataset.

    The command is the one the message gives, run as a user would run it: no stdin, so any prompt (for a
    train/val/test ratio, or for a new dataset.yaml) aborts it.
    """

    DATASET_YAML = "__module__: megatron.energon\n__class__: CrudeWebdataset\nsubflavors:\n  encoding: preencoded_numpy\n"

    @staticmethod
    def _energon(*argv):
        return subprocess.run(
            ["energon", *argv], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600
        )

    @classmethod
    def _dataset(cls, root):
        """A train+val dataset, as ingest writes it, whose val split has no ``timestep``."""
        (root / "train").mkdir(parents=True)
        (root / "val").mkdir()
        (root / ".nv-meta").mkdir()
        (root / ".nv-meta" / "dataset.yaml").write_text(cls.DATASET_YAML)
        _write_tar(root / "train" / "shard_000000.tar", "t", [0, 1, 2, 3])
        _write_tar(root / "val" / "shard_000000.tar", "v", OLD_SPLIT)
        result = cls._energon(
            "prepare",
            str(root),
            "--split-parts",
            "train:train/.*",
            "--split-parts",
            "val:val/.*",
            "--force-overwrite",
            "--skip-dataset-yaml",
            "--num-workers",
            "1",
            "--no-progress",
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return root

    @staticmethod
    def _message(root):
        with pytest.raises(EvalCoverageError) as caught:
            check(_args(root))
        return str(caught.value)

    @staticmethod
    def _command_of(message):
        return shlex.split(re.search(r"re-index with `([^`]+)`", message).group(1))[1:]

    def test_the_command_in_the_message_replaces_the_val_split_of_a_training_dataset(self, tmp_path):
        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors import WebdatasetMeta

        root = self._dataset(tmp_path / "mlperf_flux1")
        command = self._command_of(self._message(root))
        shutil.move(str(root / "val"), str(tmp_path / "val_old"))  # out of the dataset, as the message says
        (root / "val").mkdir()
        _write_tar(root / "val" / "shard_000000.tar", "v", NEW_SPLIT)  # the same keys as the old shard

        result = self._energon(*command)

        assert result.returncode == 0, result.stdout + result.stderr
        check(_args(root))  # the replaced split carries timesteps
        for part in ("train", "val"):
            assert len(WebdatasetMeta.from_config(EPath(str(root)), split_part=part).shards) == 1
        # dataset.yaml is kept, subflavors included (a rewrite loses them: "No cooker found for subflavors")
        assert (root / ".nv-meta" / "dataset.yaml").read_text() == self.DATASET_YAML

    def test_the_old_val_kept_inside_the_dataset_is_why_the_message_says_to_move_it_out(self, tmp_path):
        root = self._dataset(tmp_path / "mlperf_flux1")
        command = self._command_of(self._message(root))
        shutil.move(str(root / "val"), str(root / "val.old"))  # kept under another name inside the dataset
        (root / "val").mkdir()
        _write_tar(root / "val" / "shard_000000.tar", "v", NEW_SPLIT)

        result = self._energon(*command)

        assert result.returncode != 0
        assert "duplicate keys" in result.stdout + result.stderr
