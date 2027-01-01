# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
The ``diffusion-ingest`` command must not report success for a split with a hole in it.

The pipeline skips a file that fails to download or convert and goes on, so one run reports every
failure. What the command does with them is decided in ``_prepare_ingest``: a split that lacks a
file is still loadable, and finalizing it (or exiting 0) hands the next step a dataset that looks
complete, whose hole shows only at the first evaluation. These tests run the real command body and
the real pipeline over local Arrow files; only the manifest fetch and the download are replaced.
"""

import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

import primus.backends.megatron.data.diffusion.preprocessing.commands as commands
import primus.backends.megatron.data.diffusion.preprocessing.finalize as finalize_module
import primus.backends.megatron.data.diffusion.preprocessing.pipelines.ingest as ingest_module
from primus.backends.megatron.data.diffusion.preprocessing.pipelines.ingest import (
    _arrow_to_tar,
)
from tests.unit_tests.backends.megatron.diffusion.data.preprocessing.test_ingest import (
    _TENSOR_FEATURES,
    _read_tar,
    _write_arrow,
)

GOOD = [0, 3, 7]


class _Remote:
    """Arrow files by manifest and name; records the downloads."""

    def __init__(self, tmp_path, monkeypatch):
        self.dir = tmp_path / "remote"
        self.dir.mkdir()
        self.manifests = {}
        self.downloads = []
        monkeypatch.setattr(ingest_module, "fetch_manifest", self._fetch_manifest)
        monkeypatch.setattr(ingest_module, "download_with_backoff", self._download)

    def publish(self, manifest, files):
        """List ``files`` (name -> timesteps of its rows) in ``manifest`` and write them."""
        self.manifests[manifest] = list(files)
        for name, timesteps in files.items():
            self.write(name, timesteps)

    def write(self, name, timesteps):
        keys = [f"{name}-{i}" for i in range(len(timesteps))]
        _write_arrow(self.dir / name, keys=keys, timesteps=timesteps)

    def _fetch_manifest(self, url, suffix_filter=None):
        return "https://remote.invalid", [("", name) for name in self.manifests[url]]

    def _download(self, url, dest, expected_md5=None, **kwargs):
        name = Path(url).name
        self.downloads.append(name)
        dest.write_bytes((self.dir / name).read_bytes())


@pytest.fixture
def remote(tmp_path, monkeypatch):
    return _Remote(tmp_path, monkeypatch)


@pytest.fixture
def finalized(monkeypatch):
    calls = []
    monkeypatch.setattr(finalize_module, "finalize_energon_dataset", lambda **kwargs: calls.append(kwargs))
    return calls


def _config(tmp_path, *datasets, empty_encodings=False):
    """A config file with ``(manifest, split_name)`` datasets and the args ``_prepare_ingest`` gets."""
    lines = ["datasets:"]
    for manifest, split_name in datasets:
        lines += [f"  - name: {split_name}", f"    manifest_url: {manifest}", f"    split_name: {split_name}"]
    lines += [
        "output:",
        f"  output_dir: {tmp_path / 'ds'}",
        "pipeline:",
        "  max_workers: 1",
        "  prefetch_depth: 2",
    ]
    if empty_encodings:
        lines += ["empty_encodings:", "  manifest_url: https://remote.invalid/encodings.uri"]
    path = tmp_path / "ingest.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def _args(config, **overrides):
    base = dict(
        config=str(config),
        output_dir=None,
        input_dir=None,
        max_workers=None,
        prefetch_depth=None,
        max_files=None,
        no_finalize=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _shards(tmp_path, split):
    return sorted(p.name for p in (tmp_path / "ds" / split).glob("shard_*.tar"))


class TestAFailedFileFailsTheCommand:
    def test_a_file_that_fails_conversion_raises_and_nothing_is_finalized(self, tmp_path, remote, finalized):
        # A null timestep in a file whose schema carries the column: the conversion refuses the file.
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [3, None, 5], "f2.arrow": [6, 7]})
        config = _config(tmp_path, ("val.uri", "val"))

        with pytest.raises(RuntimeError) as caught:
            commands._prepare_ingest(_args(config))

        manifest = tmp_path / "ds" / "val" / "failed_files.json"
        message = str(caught.value)
        assert "1 file(s) failed to download or convert" in message
        assert str(manifest) in message
        assert "not finalized" in message
        assert "retries only the failed files" in message
        assert finalized == []
        # The other files are kept, and the manifest names the failure.
        assert _shards(tmp_path, "val") == ["shard_000000.tar", "shard_000002.tar"]
        failures = json.loads(manifest.read_text())
        assert [(f["filename"], f["stage"]) for f in failures] == [("f1.arrow", "conversion")]

    def test_a_file_that_fails_to_download_raises_and_nothing_is_finalized(
        self, tmp_path, remote, finalized, monkeypatch
    ):
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": GOOD})
        config = _config(tmp_path, ("val.uri", "val"))
        real = remote._download

        def flaky(url, dest, **kwargs):
            if Path(url).name == "f1.arrow":
                raise RuntimeError("HTTP 500")
            real(url, dest, **kwargs)

        monkeypatch.setattr(ingest_module, "download_with_backoff", flaky)

        with pytest.raises(RuntimeError, match=r"1 file\(s\) failed to download or convert"):
            commands._prepare_ingest(_args(config))

        assert finalized == []
        assert _shards(tmp_path, "val") == ["shard_000000.tar"]

    def test_no_finalize_does_not_excuse_a_failed_file(self, tmp_path, remote, finalized):
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [3, None, 5]})
        config = _config(tmp_path, ("val.uri", "val"))

        with pytest.raises(RuntimeError, match="1 file"):
            commands._prepare_ingest(_args(config, no_finalize=True))

        assert finalized == []

    def test_every_dataset_runs_before_the_command_fails_and_the_failed_split_is_named(
        self, tmp_path, remote, finalized, monkeypatch
    ):
        remote.publish("train.uri", {"t0.arrow": GOOD, "t1.arrow": GOOD})
        remote.publish("val.uri", {"v0.arrow": [1, None, 2]})
        downloaded_encodings = []
        monkeypatch.setattr(
            commands, "_download_empty_encodings", lambda config: downloaded_encodings.append(1)
        )
        config = _config(tmp_path, ("train.uri", "train"), ("val.uri", "val"), empty_encodings=True)

        with pytest.raises(RuntimeError) as caught:
            commands._prepare_ingest(_args(config))

        message = str(caught.value)
        assert str(tmp_path / "ds" / "val" / "failed_files.json") in message
        assert str(tmp_path / "ds" / "train" / "failed_files.json") not in message
        assert _shards(tmp_path, "train") == ["shard_000000.tar", "shard_000001.tar"]
        # Fetched before the command stops, so that the re-run does not need it.
        assert downloaded_encodings == [1]
        assert finalized == []

    def test_a_complete_ingest_finalizes_and_returns(self, tmp_path, remote, finalized):
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [1, 2]})
        config = _config(tmp_path, ("val.uri", "val"))

        assert commands._prepare_ingest(_args(config)) is None

        assert len(finalized) == 1
        assert finalized[0]["output_dir"] == str(tmp_path / "ds")
        assert finalized[0]["encoding"] == "preencoded_numpy"
        assert _shards(tmp_path, "val") == ["shard_000000.tar", "shard_000001.tar"]

    def test_a_complete_ingest_with_no_finalize_returns_without_finalizing(self, tmp_path, remote, finalized):
        remote.publish("val.uri", {"f0.arrow": GOOD})
        config = _config(tmp_path, ("val.uri", "val"))

        assert commands._prepare_ingest(_args(config, no_finalize=True)) is None

        assert finalized == []

    def test_a_re_run_retries_only_the_failed_file_and_then_finalizes(
        self, tmp_path, remote, finalized, monkeypatch
    ):
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [3, None, 5], "f2.arrow": [6, 7]})
        config = _config(tmp_path, ("val.uri", "val"))
        manifest = tmp_path / "ds" / "val" / "failed_files.json"
        with pytest.raises(RuntimeError):
            commands._prepare_ingest(_args(config))
        assert sorted(remote.downloads) == ["f0.arrow", "f1.arrow", "f2.arrow"]
        assert manifest.exists()
        remote.downloads.clear()

        remote.write("f1.arrow", [3, 4, 5])  # the file is corrected at the source
        messages = []
        monkeypatch.setattr(ingest_module.logger, "info", lambda message, *a, **k: messages.append(message))
        assert commands._prepare_ingest(_args(config)) is None

        assert remote.downloads == ["f1.arrow"]
        assert _shards(tmp_path, "val") == ["shard_000000.tar", "shard_000001.tar", "shard_000002.tar"]
        assert len(finalized) == 1
        # The record of the earlier failure is gone: "failed_files.json next to the shards" means incomplete.
        assert not manifest.exists()
        assert [m for m in messages if m.startswith(f"Removed {manifest} of an earlier run")]

    def test_a_run_that_fails_again_keeps_a_manifest_of_its_own_failures(self, tmp_path, remote, finalized):
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [3, None, 5], "f2.arrow": [6, 9]})
        config = _config(tmp_path, ("val.uri", "val"))
        manifest = tmp_path / "ds" / "val" / "failed_files.json"
        with pytest.raises(RuntimeError, match="2 file"):
            commands._prepare_ingest(_args(config))
        assert [f["filename"] for f in json.loads(manifest.read_text())] == ["f1.arrow", "f2.arrow"]
        remote.write("f1.arrow", [3, 4, 5])  # one of the two is corrected

        with pytest.raises(RuntimeError, match="1 file"):
            commands._prepare_ingest(_args(config))

        assert [f["filename"] for f in json.loads(manifest.read_text())] == ["f2.arrow"]

    def test_a_limited_run_keeps_the_manifest_of_an_earlier_run_and_says_so(
        self, tmp_path, remote, finalized, monkeypatch
    ):
        # max_files looks at the first files only, so it says nothing about the files the manifest names.
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [3, None, 5]})
        config = _config(tmp_path, ("val.uri", "val"))
        manifest = tmp_path / "ds" / "val" / "failed_files.json"
        with pytest.raises(RuntimeError):
            commands._prepare_ingest(_args(config))
        messages = []
        monkeypatch.setattr(ingest_module.logger, "info", lambda message, *a, **k: messages.append(message))

        commands._prepare_ingest(_args(config, max_files=1))

        assert manifest.exists()
        assert [m for m in messages if m.startswith(f"Kept {manifest} of an earlier run")]
        assert not [m for m in messages if m.startswith("Removed")]

    def test_a_first_clean_run_has_no_manifest(self, tmp_path, remote, finalized):
        remote.publish("val.uri", {"f0.arrow": GOOD})

        commands._prepare_ingest(_args(_config(tmp_path, ("val.uri", "val"))))

        assert not (tmp_path / "ds" / "val" / "failed_files.json").exists()


class TestTheCommandExitCode:
    @pytest.fixture
    def run_cli(self, monkeypatch):
        import primus.cli.main as cli_main

        primus_logger = logging.getLogger("primus")
        monkeypatch.setattr(primus_logger, "level", primus_logger.level)  # main() sets it; restore after

        def run(config):
            monkeypatch.setattr(sys, "argv", ["primus", "data", "diffusion-ingest", "--config", str(config)])
            cli_main.main()

        return run

    def test_a_failed_file_exits_non_zero(self, tmp_path, remote, finalized, run_cli):
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [3, None, 5]})

        with pytest.raises(SystemExit) as caught:
            run_cli(_config(tmp_path, ("val.uri", "val")))

        assert caught.value.code == 1
        assert finalized == []

    def test_a_complete_ingest_exits_zero(self, tmp_path, remote, finalized, run_cli):
        remote.publish("val.uri", {"f0.arrow": GOOD})

        run_cli(_config(tmp_path, ("val.uri", "val")))

        assert len(finalized) == 1


def _write_timestep_arrow(path, timesteps, arrow_type):
    """An Arrow file whose ``timestep`` column has the given type (``_write_arrow`` writes int32 only)."""
    keys = [f"k{i}" for i in range(len(timesteps))]
    columns = {"__key__": pa.array(keys, pa.string())}
    for col in _TENSOR_FEATURES:
        columns[col] = pa.array([f"{col}:{key}".encode() for key in keys], pa.binary())
    columns["timestep"] = pa.array(timesteps, arrow_type)
    table = pa.table(columns)
    with pa.ipc.new_stream(str(path), table.schema) as writer:
        writer.write_table(table)


class TestTheTimestepRangeIsCheckedAtIngest:
    @pytest.mark.parametrize("value", [0, 7])
    def test_the_ends_of_the_range_are_written(self, tmp_path, value):
        arrow = tmp_path / "in.arrow"
        _write_arrow(arrow, keys=["a", "b"], timesteps=[value, 3])

        _arrow_to_tar(arrow, tmp_path / "out.tar", 0)

        assert json.loads(_read_tar(tmp_path / "out.tar")["a.json"]) == {"key": "a", "timestep": value}

    @pytest.mark.parametrize(
        "values,arrow_type,row,shown",
        [
            pytest.param([1, 8], pa.int32(), 1, "8 (int)", id="above-range"),
            pytest.param([1, -1], pa.int32(), 1, "-1 (int)", id="negative"),
            pytest.param([1, 2**31 - 1], pa.int32(), 1, "2147483647 (int)", id="int32-max"),
            pytest.param([True, False], pa.bool_(), 0, "True (bool)", id="bool"),
            pytest.param([2.0, 1.0], pa.float32(), 0, "2.0 (float)", id="float"),
        ],
    )
    def test_a_value_the_sidecar_reader_would_refuse_is_refused_naming_the_sample(
        self, tmp_path, values, arrow_type, row, shown
    ):
        arrow = tmp_path / "in.arrow"
        _write_timestep_arrow(arrow, values, arrow_type)

        message = re.escape(f"integer in [0, 7]; sample 'k{row}' (row {row}) carries {shown}")
        with pytest.raises(ValueError, match=message):
            _arrow_to_tar(arrow, tmp_path / "out.tar", 0)

    def test_a_refused_file_fails_the_ingest_through_the_command(self, tmp_path, remote, finalized):
        remote.publish("val.uri", {"f0.arrow": GOOD, "f1.arrow": [1, 9, 2]})
        config = _config(tmp_path, ("val.uri", "val"))

        with pytest.raises(RuntimeError, match="1 file"):
            commands._prepare_ingest(_args(config))

        failures = json.loads((tmp_path / "ds" / "val" / "failed_files.json").read_text())
        assert failures[0]["filename"] == "f1.arrow"
        assert "carries 9" in failures[0]["error"]
        assert finalized == []
