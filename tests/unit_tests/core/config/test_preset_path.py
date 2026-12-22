###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from primus.core.config.preset_loader import PresetLoader


@pytest.fixture
def configs(tmp_path):
    """A primus/configs tree in tmp_path with one preset, models/fw/my_model.yaml (a: 1)."""
    models = tmp_path / "configs" / "models"
    (models / "fw").mkdir(parents=True)
    (models / "fw" / "my_model.yaml").write_text("a: 1\n")
    with patch("primus.core.config.preset_loader.MODELS_ROOT") as root:
        root.__file__ = str(models / "__init__.py")
        yield models / "fw"


def test_preset_path_is_the_file_load_reads(configs):
    want = str(configs / "my_model.yaml")
    assert PresetLoader.preset_path("my_model", "fw") == want
    assert PresetLoader.preset_path("my_model.yaml", "fw") == want
    assert PresetLoader.preset_path("my_model.yml", "fw") == str(configs / "my_model.yml")
    assert PresetLoader.preset_path(Path("my_model"), "fw") == want
    with pytest.raises(ValueError, match="path traversal"):
        PresetLoader.preset_path("../../../../etc/passwd", "fw")
    with patch("primus.core.config.preset_loader.parse_yaml", return_value={"a": 1}) as mock_parse:
        assert PresetLoader.load("my_model", "fw") == {"a": 1}
        mock_parse.assert_called_once_with(want)


class _BytesPath:
    def __fspath__(self):
        return b"my_model"


@pytest.mark.parametrize("name", [None, 3, b"my_model", _BytesPath()])
def test_preset_path_refuses_a_name_that_is_not_text(name):
    with pytest.raises(TypeError, match="preset name must be a str"):
        PresetLoader.preset_path(name, "fw")
    with pytest.raises(TypeError, match="preset name must be a str"):
        PresetLoader.load(name, "fw")


@pytest.mark.parametrize("name", ["", "foo/", ".yaml", "dir/.yaml"])
def test_load_reports_the_path_it_looked_at_for_a_name_without_a_file(configs, name):
    """A malformed name is a missing preset: load's 'not found ... Expected: <path>' error, as on main."""
    filename = name if name.endswith(".yaml") else f"{name}.yaml"
    path = os.path.abspath(os.path.join(str(configs), filename))
    with pytest.raises(FileNotFoundError, match="Expected: " + re.escape(path)):
        PresetLoader.load(name, "fw")


@pytest.mark.parametrize("name", [" my_model", "my_model\n", "my_model.yaml "])
def test_preset_path_keeps_whitespace_as_load_always_did(configs, name):
    """No silent strip: the name is used exactly as given."""
    filename = name if name.endswith(".yaml") else name + ".yaml"
    want = os.path.join(str(configs), filename)
    assert PresetLoader.preset_path(name, "fw") == want
    with pytest.raises(FileNotFoundError, match="Expected: " + re.escape(want)):
        PresetLoader.load(name, "fw")


def test_preset_path_joins_framework_and_type_as_load_always_did(configs):
    """A nested framework (e.g. megatron/diffusion) resolves as on main; only a path that leaves
    primus/configs is refused."""
    nested = configs / "diffusion"
    nested.mkdir()
    (nested / "x.yaml").write_text("b: 2\n")
    assert PresetLoader.preset_path("x", "fw/diffusion") == str(nested / "x.yaml")
    with pytest.raises(ValueError, match="path traversal"):
        PresetLoader.preset_path("my_model", "../../..")


def test_preset_path_in_category_refuses_another_category(configs):
    """in_category: a name that resolves into another category (through '..') is refused; the
    default keeps load's rule (anywhere under primus/configs)."""
    other = configs.parent.parent / "modules" / "fw"
    other.mkdir(parents=True)
    assert PresetLoader.preset_path("../../modules/fw/x", "fw") == str(other / "x.yaml")
    with pytest.raises(ValueError, match="leaves primus/configs/models/fw"):
        PresetLoader.preset_path("../../modules/fw/x", "fw", in_category=True)
    assert PresetLoader.preset_path("my_model", "fw", in_category=True) == str(configs / "my_model.yaml")
    # a category that collapses onto (or leaves) primus/configs is refused
    for framework, config_type in (
        ("..", "models"),
        ("x/../..", "models"),
        ("fw/..", "models"),  # collapses onto primus/configs/models/
        ("../modules/fw", "models"),  # another config type's directory
        ("fw/../../modules/fw", "models"),
    ):
        with pytest.raises(ValueError, match="Invalid preset category"):
            PresetLoader.preset_path("x", framework, config_type, in_category=True)
    # a config_type that collapses onto primus/configs is named as such
    with pytest.raises(ValueError, match="Invalid preset config_type '.'"):
        PresetLoader.preset_path("x", "fw", ".", in_category=True)
    # leaving primus/configs altogether is the traversal error, with or without in_category
    for framework, config_type in (("../..", "models"), ("fw", "..")):
        with pytest.raises(ValueError, match="path traversal"):
            PresetLoader.preset_path("x", framework, config_type, in_category=True)


def test_an_absolute_name_outside_configs_is_a_traversal(configs):
    """main's message for any path that leaves primus/configs, absolute names included."""
    with pytest.raises(ValueError, match="path traversal"):
        PresetLoader.preset_path(Path("/tmp/a.yaml"), "fw")
    # an absolute path inside primus/configs resolves as on main
    inside = str(configs / "my_model.yaml")
    assert PresetLoader.preset_path(inside, "fw") == inside


@pytest.mark.parametrize("name", ["", ".yaml", "foo/", ".", "dir/.yaml"])
def test_preset_path_in_category_refuses_a_name_without_a_file(configs, name):
    """in_category: a name with no file stem is refused as such; without it, load's rule is
    unchanged (a 'not found' error naming the path, above)."""
    with pytest.raises(ValueError, match="no file name"):
        PresetLoader.preset_path(name, "fw", in_category=True)


def test_preset_path_in_category_refuses_an_empty_framework(configs):
    """in_category with framework '' would read primus/configs/models/<name>: refused as a
    category that is not strictly inside primus/configs/models/ (as '..' is)."""
    for framework in ("", ".", ".."):
        with pytest.raises(ValueError, match="Invalid preset category"):
            PresetLoader.preset_path("x", framework, in_category=True)


def test_preset_path_in_category_follows_symlinks(configs, tmp_path):
    """in_category resolves symlinks: a link inside the category to a file elsewhere is refused."""
    outside = tmp_path / "elsewhere.yaml"
    outside.write_text("a: 2\n")
    (configs / "linked.yaml").symlink_to(outside)
    with pytest.raises(ValueError, match="leaves primus/configs/models/fw"):
        PresetLoader.preset_path("linked", "fw", in_category=True)
    assert PresetLoader.preset_path("my_model", "fw", in_category=True) == str(configs / "my_model.yaml")


def test_in_category_returns_the_checked_file(configs):
    """pub-d197d566f1: a symlink followed by '..' resolves (realpath) inside the category but
    lexically (abspath) outside it: refused; the path returned is the resolved one checked."""
    deep = configs / "_a" / "b"
    deep.mkdir(parents=True)
    (configs / "_link").symlink_to(deep)
    # realpath: fw/_a/b/../../x.yaml = fw/x.yaml (inside); abspath: models/x.yaml (outside the category)
    (configs / "x.yaml").write_text("a: 3\n")
    assert os.path.realpath(configs / "_link" / ".." / ".." / "x.yaml") == os.path.realpath(
        configs / "x.yaml"
    )
    with pytest.raises(ValueError, match="leaves primus/configs/models/fw"):
        PresetLoader.preset_path("_link/../../x", "fw", in_category=True)
    # a symlink to a file inside the category: the resolved path is returned
    (configs / "alias.yaml").symlink_to(configs / "my_model.yaml")
    assert PresetLoader.preset_path("alias", "fw", in_category=True) == os.path.realpath(
        configs / "my_model.yaml"
    )


def test_load_in_category_reads_the_checked_file(configs, tmp_path):
    """load(in_category=True) refuses what preset_path(in_category=True) refuses and reads the
    resolved file; without it, load keeps the launcher's resolution."""
    outside = tmp_path / "elsewhere.yaml"
    outside.write_text("a: 2\n")
    (configs / "linked.yaml").symlink_to(outside)
    with pytest.raises(ValueError, match="leaves primus/configs/models/fw"):
        PresetLoader.load("linked", "fw", in_category=True)
    assert PresetLoader.load("linked", "fw") == {"a": 2}
    assert PresetLoader.load("my_model", "fw", in_category=True) == {"a": 1}
