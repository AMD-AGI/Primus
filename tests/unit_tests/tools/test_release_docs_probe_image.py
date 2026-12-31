###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""tools/release_docs/probe_image.py: image sizes and IDs that do not depend on the
host's docker image store.

rocm/jax-training:maxtext-v26.11 was probed on a host whose docker used a classic
graphdriver store: `docker images` showed 36.2 GB where a host with the containerd
image store shows 53.0 GB, and the image ID was the config digest instead of the
manifest digest. Pure CPU: docker is faked.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = REPO_ROOT / "tools" / "release_docs" / "probe_image.py"

IMAGE = "registry.example.com/utd/ci:jax_ci_3ef3cce"
MANIFEST = "sha256:60855df0aa020cd50c514bb0feca20e7d3789ebe4b9cc878ab35067d787bb5b0"
CONFIG = "sha256:7c44f814c210aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
LAYERS = [6_000_000_000, 5_000_000_000, 5_238_683_549]  # 16,238,683,549 bytes compressed


@pytest.fixture
def probe():
    spec = importlib.util.spec_from_file_location("probe_image_under_test", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_docker(
    mod,
    monkeypatch,
    *,
    store,
    inspect_id,
    inspect_size,
    images_size,
    manifest=True,
    podman=False,
    info_fails=False,
    repo_digests=None,
):
    """Fake `docker` for one image on a host with the given image store."""
    image_id = inspect_id.split(":", 1)[-1]

    def run(cmd, **kwargs):
        out, rc = "", 0
        if cmd[:2] == ["docker", "--version"]:
            out = "podman version 5.0" if podman else "Docker version 29.1.3"
        elif cmd[:3] == ["docker", "image", "inspect"]:
            out = json.dumps(
                {
                    "Id": inspect_id,
                    "Created": "2026-12-11T05:00:00Z",
                    "Size": inspect_size,
                    "RepoDigests": (
                        [f"{IMAGE.rsplit(':', 1)[0]}@{MANIFEST}"] if repo_digests is None else repo_digests
                    ),
                }
            )
        elif cmd[:2] == ["docker", "info"] and info_fails:
            out, rc = "permission denied while trying to connect to the docker API", 1
        elif cmd[:2] == ["docker", "info"]:
            out = (
                'overlayfs|[["driver-type","io.containerd.snapshotter.v1"]]'
                if store == "containerd"
                else 'overlay2|[["Backing Filesystem","extfs"]]'
            )
        elif cmd[:3] == ["docker", "manifest", "inspect"]:
            if not manifest:
                out, rc = "", 1
            else:
                out = json.dumps(
                    [
                        {
                            "Descriptor": {"platform": {"architecture": "amd64", "os": "linux"}},
                            "OCIManifest": {"layers": [{"size": s} for s in LAYERS]},
                        },
                        {
                            "Descriptor": {"platform": {"architecture": "unknown", "os": "unknown"}},
                            "OCIManifest": {"layers": [{"size": 12972}]},
                        },
                    ]
                )
        elif cmd[:2] == ["docker", "images"]:
            out = f"sha256:{image_id} {images_size}\n"
        return subprocess.CompletedProcess(cmd, rc, out, "")

    monkeypatch.setattr(mod, "run", run)


def test_containerd_store_records_the_on_disk_size_and_the_registry_size(probe, monkeypatch, capsys):
    fake_docker(
        probe,
        monkeypatch,
        store="containerd",
        inspect_id=MANIFEST,
        inspect_size=sum(LAYERS),
        images_size="53GB",
    )
    info = probe.inspect_image(IMAGE)
    assert info["store"] == "containerd"
    assert info["size_display"] == "53.0 GB"  # on disk, as the release tables quote it
    assert info["compressed_size"] == sum(LAYERS)  # the amd64 manifest only
    assert info["image_id"] == MANIFEST.split(":")[1][:12]  # the digest the image is pulled by
    assert "WARNING" not in capsys.readouterr().err


def test_graphdriver_store_records_no_on_disk_size_and_the_manifest_id(probe, monkeypatch, capsys):
    """The v26.11 JAX case: a classic store's numbers are not comparable with the tables."""
    fake_docker(
        probe,
        monkeypatch,
        store="graphdriver",
        inspect_id=CONFIG,
        inspect_size=36_231_538_538,
        images_size="36.2GB",
    )
    info = probe.inspect_image(IMAGE)
    assert info["store"] == "graphdriver:overlay2"
    assert info["size_display"] is None  # not 36.2 GB
    assert info["image_id"] == "60855df0aa02"  # not the config digest 7c44f814c210
    assert info["content_size"] == sum(LAYERS)  # the registry's compressed size
    assert "not the containerd image store" in capsys.readouterr().err


def test_failed_docker_info_is_an_unknown_store(probe, monkeypatch, capsys):
    """Not reported as a graphdriver store; the size is not trusted, the ID still comes from the repo digest."""
    fake_docker(
        probe,
        monkeypatch,
        store="containerd",
        inspect_id=MANIFEST,
        inspect_size=sum(LAYERS),
        images_size="53GB",
        info_fails=True,
    )
    info = probe.inspect_image(IMAGE)
    assert info["store"] == "unknown"
    assert info["size_display"] is None
    assert info["image_id"] == "60855df0aa02"
    assert "`docker info` failed: permission denied" in capsys.readouterr().err


@pytest.mark.parametrize(
    "repo_digests",
    [
        [],  # loaded or built locally, never pulled
        [f"rocm/jax-training@{MANIFEST}", f"other.example/ci@{MANIFEST}"],  # none for the probed repository
    ],
)
def test_graphdriver_store_without_the_manifest_digest_records_no_image_id(
    probe, monkeypatch, capsys, repo_digests
):
    """The config digest is not recorded as the image ID."""
    fake_docker(
        probe,
        monkeypatch,
        store="graphdriver",
        inspect_id=CONFIG,
        inspect_size=36_231_538_538,
        images_size="36.2GB",
        repo_digests=repo_digests,
    )
    info = probe.inspect_image(IMAGE)
    assert info["image_id"] is None
    assert "the image ID is not recorded" in capsys.readouterr().err


def test_graphdriver_store_with_the_registry_unreachable_records_no_content_size(probe, monkeypatch):
    """Neither inspect's Size (not the compressed size on this store) nor a made-up 0."""
    fake_docker(
        probe,
        monkeypatch,
        store="graphdriver",
        inspect_id=CONFIG,
        inspect_size=36_231_538_538,
        images_size="36.2GB",
        manifest=False,
    )
    info = probe.inspect_image(IMAGE)
    assert info["content_size"] is None and info["compressed_size"] is None


def test_containerd_size_that_disagrees_with_the_registry_is_flagged(probe, monkeypatch, capsys):
    fake_docker(
        probe,
        monkeypatch,
        store="containerd",
        inspect_id=MANIFEST,
        inspect_size=36_231_538_538,
        images_size="53GB",
    )
    probe.inspect_image(IMAGE)
    assert "check the host's image store" in capsys.readouterr().err


def test_registry_unreachable_keeps_the_local_numbers(probe, monkeypatch):
    fake_docker(
        probe,
        monkeypatch,
        store="containerd",
        inspect_id=MANIFEST,
        inspect_size=sum(LAYERS),
        images_size="53GB",
        manifest=False,
    )
    info = probe.inspect_image(IMAGE)
    assert info["compressed_size"] is None and info["size_display"] == "53.0 GB"


def test_podman_records_no_size(probe, monkeypatch):
    fake_docker(
        probe,
        monkeypatch,
        store="containerd",
        inspect_id=MANIFEST,
        inspect_size=1,
        images_size="1GB",
        podman=True,
    )
    info = probe.inspect_image(IMAGE)
    assert info["store"] == "podman" and info["size_display"] is None


@pytest.mark.parametrize(
    "image,want",
    [
        ("registry.example.com/utd/ci:jax_ci_3ef3cce", "60855df0aa02"),
        (f"registry.example.com/utd/ci@{MANIFEST}", "60855df0aa02"),
        ("other/repo:tag", "60855df0aa02"),  # one digest only: that one
    ],
)
def test_manifest_digest(probe, image, want):
    digests = [f"registry.example.com/utd/ci@{MANIFEST}"]
    assert probe.manifest_digest(image, digests)[:12] == want


def test_release_notes_refuse_a_snapshot_without_a_size():
    """No size (podman or a graphdriver store): the image table is not rendered with "None"."""
    spec = importlib.util.spec_from_file_location(
        "release_notes_under_test", REPO_ROOT / "tools" / "release_docs" / "release_notes.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    snapshot = {
        "family": "jax",
        "version": "v26.11",
        "image": "rocm/jax-training:maxtext-v26.11",
        "image_id": "60855df0aa02",
        "built": "2026-12-11",
        "size": None,
        "docker_store": "graphdriver:overlay2",
    }
    with pytest.raises(SystemExit, match="containerd image store"):
        mod.render_image_block(snapshot)
