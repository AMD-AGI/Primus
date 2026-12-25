###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The shared ``subfolder`` rule of the Wan, Qwen-Image and Flux loaders (CPU, tmp dirs)."""

import pytest

from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder


def test_explicit_subfolder_wins_even_when_empty(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    assert resolve_subfolder(tmp_path, "") == ""
    assert resolve_subfolder(tmp_path, "transformer_2") == "transformer_2"
    assert resolve_subfolder("org/hub-id", "") == ""
    assert resolve_subfolder(tmp_path / "typo", "x") == "x"  # no existence check when explicit


def test_root_config_loads_from_the_root(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model_index.json").write_text("{}")  # config.json at the root still wins
    assert resolve_subfolder(tmp_path) is None
    assert resolve_subfolder(str(tmp_path)) is None


def test_pipeline_layouts_use_transformer(tmp_path):
    idx = tmp_path / "idx"
    idx.mkdir()
    (idx / "model_index.json").write_text("{}")
    assert resolve_subfolder(idx) == "transformer"
    snap = tmp_path / "snap"  # partial snapshot: no model_index.json
    (snap / "transformer").mkdir(parents=True)
    (snap / "transformer" / "config.json").write_text("{}")
    assert resolve_subfolder(snap) == "transformer"


def test_hub_id_uses_transformer(tmp_path):
    assert resolve_subfolder("Wan-AI/Wan2.1-T2V-14B-Diffusers") == "transformer"
    assert resolve_subfolder("org/name") == "transformer"  # relative, looks like org/name: a hub id
    assert (
        resolve_subfolder("some-local-id") == "transformer"
    )  # a bare name that is not a path here: a hub id


@pytest.mark.parametrize("prefix", ["", "./", "../", "~/"])
def test_a_missing_path_that_looks_like_a_path_raises_does_not_exist(tmp_path, prefix, monkeypatch):
    monkeypatch.chdir(tmp_path)
    missing = str(tmp_path / "typo") if prefix == "" else f"{prefix}typo_dir_that_is_not_there"
    for p in (missing, tmp_path / "typo"):
        with pytest.raises(ValueError, match="does not exist") as e:
            resolve_subfolder(p)
        assert str(p) in str(e.value)
    for p in (".", ".."):
        assert resolve_subfolder(p, "") == ""  # explicit subfolder still wins, no check
    with pytest.raises(ValueError, match="does not exist"):
        resolve_subfolder("./missing/pipeline")


def test_unrecognised_existing_paths_raise_with_the_path_and_checks(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    (tmp_path / "empty_transformer").mkdir()
    (tmp_path / "empty_transformer" / "transformer").mkdir()  # transformer/ without config.json
    afile = tmp_path / "weights.bin"
    afile.write_text("x")
    for p in (bare, tmp_path / "empty_transformer", afile):
        with pytest.raises(ValueError) as e:
            resolve_subfolder(p)
        msg = str(e.value)
        assert (
            str(p) in msg
            and "config.json" in msg
            and "model_index.json" in msg
            and "transformer/config.json" in msg
        )


def _tiny_loaders():
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from primus.backends.diffusion.diffusers.models.qwen_image.model import (
        PrimusQwenImageTransformer,
    )
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    return [PrimusWanTransformer, PrimusQwenImageTransformer, PrimusFluxTransformer]


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_every_loader_uses_the_shared_rule(tmp_path, monkeypatch, idx):
    """Each loader hands the helper's answer to ``from_pretrained`` and raises on a mistyped local dir."""
    pytest.importorskip("diffusers")  # the loaders are diffusers models; the rule tests above need none
    cls = _tiny_loaders()[idx]
    seen = []
    monkeypatch.setattr(
        cls, "from_pretrained", classmethod(lambda c, p, subfolder=None, **kw: seen.append(subfolder))
    )
    snap = tmp_path / "snap"
    (snap / "transformer").mkdir(parents=True)
    (snap / "transformer" / "config.json").write_text("{}")
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.json").write_text("{}")
    for path, given, want in (
        (snap, {}, "transformer"),
        (root, {}, None),
        (root, {"subfolder": ""}, ""),
        ("a/b", {}, "transformer"),
    ):
        seen.clear()
        try:
            cls.load({"load_from_pretrained_path": str(path), **given})
        except Exception:  # the fake returns None: anything after from_pretrained is out of scope
            pass
        assert seen == [want], (cls.__name__, path, given)
    typo = tmp_path / "bare"
    typo.mkdir()
    with pytest.raises(ValueError, match="not a diffusers model directory"):
        cls.load({"load_from_pretrained_path": str(typo)})
