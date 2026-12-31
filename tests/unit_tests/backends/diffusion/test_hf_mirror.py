###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The blob-mirror fallback for Hugging Face repos the hub stops serving."""

from __future__ import annotations

import hashlib
from pathlib import Path

import huggingface_hub
import pytest

from primus.backends.diffusion.utils import download

REPO = "genmo/mochi-1-preview"


def _publish(mirror: Path, files: dict[str, bytes], *, lie_about: str | None = None) -> None:
    lines = []
    for name, body in files.items():
        path = mirror / REPO / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        digest = hashlib.sha256(b"not this" if name == lie_about else body).hexdigest()
        lines.append(f"{digest}  {name}")
    (mirror / REPO / download.MIRROR_MANIFEST).write_text("\n".join(lines) + "\n")


@pytest.fixture
def hub_is_gone(monkeypatch, tmp_path):
    def gone(**_kwargs):
        raise RuntimeError("401 Client Error: Repository Not Found")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", gone)
    monkeypatch.setenv("PRIMUS_HF_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv(download.MIRROR_SAS_ENV, raising=False)
    mirror = tmp_path / "mirror"
    monkeypatch.setenv(download.MIRROR_URL_ENV, mirror.as_uri())
    return mirror


def test_a_repo_missing_from_the_hub_comes_from_the_mirror(hub_is_gone):
    _publish(
        hub_is_gone, {"dit.safetensors": b"dit", "encoder.safetensors": b"vae", "decoder.safetensors": b"x"}
    )

    checkpoint = download.materialize_pretrained("mochi-1", "")

    root = Path(checkpoint).parent
    assert Path(checkpoint).read_bytes() == b"dit"
    assert (root / "encoder.safetensors").read_bytes() == b"vae"
    # Only what the model's download patterns ask for.
    assert not (root / "decoder.safetensors").exists()


def test_a_mirror_file_that_fails_its_checksum_is_rejected(hub_is_gone):
    _publish(
        hub_is_gone, {"dit.safetensors": b"dit", "encoder.safetensors": b"vae"}, lie_about="dit.safetensors"
    )

    with pytest.raises(ValueError, match="sha256"):
        download.materialize_pretrained("mochi-1", "")

    leftovers = list((Path(download.huggingface_home()) / "mirror").rglob("dit.safetensors*"))
    assert leftovers == []


def test_without_a_mirror_the_hub_error_is_raised(hub_is_gone, monkeypatch):
    monkeypatch.delenv(download.MIRROR_URL_ENV)

    with pytest.raises(RuntimeError, match="Repository Not Found"):
        download.materialize_pretrained("mochi-1", "")


def test_the_hub_is_still_tried_first(monkeypatch, tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "dit.safetensors").write_bytes(b"hub")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **_kwargs: str(snapshot))
    monkeypatch.setenv("PRIMUS_HF_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv(download.MIRROR_URL_ENV, (tmp_path / "unused").as_uri())

    assert download.materialize_pretrained("mochi-1", "") == str(snapshot / "dit.safetensors")
