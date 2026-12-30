###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from types import SimpleNamespace

import pytest

from primus.core.utils.flag_utils import bool_flag, config_flag, is_unset


@pytest.mark.parametrize(
    "value,want",
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("true", True),
        ("TRUE", True),
        (" Yes ", True),
        ("on", True),
        ("1", True),
        ("false", False),
        ("No", False),
        (" off ", False),
        ("0", False),
    ],
)
def test_bool_flag_values(value, want):
    assert bool_flag(value, "k") is want
    assert bool_flag(value, "k", not want) is want  # a set value wins over the opposite default


@pytest.mark.parametrize("value", [None, "", "   "])
@pytest.mark.parametrize(
    "default,want", [(True, True), (False, False), ("on", True), ("false", False), (None, False), ("", False)]
)
def test_bool_flag_unset_is_the_default(value, default, want):
    """None and a blank string are unset."""
    assert bool_flag(value, "k", default) is want


@pytest.mark.parametrize("value", ["ture", "maybe", "none", "null", "~", "2", 2, -1, 1.0, [True]])
def test_bool_flag_refuses_typos(value):
    with pytest.raises(ValueError, match=r"^k=.* is not a boolean"):
        bool_flag(value, "k")


@pytest.mark.parametrize("default", ["maybe", "ture", 2, 1.0])
def test_a_bad_default_is_reported_as_the_callers_bug_when_unset(default):
    """A bad default raises only when the value is unset (as before the move), with a message
    about the default, not the config value; a set value is returned without reading it."""
    for value in (None, ""):
        with pytest.raises(
            ValueError, match=r"^k=.* is not a boolean: it is the calling code's default for an unset k"
        ):
            bool_flag(value, "k", default)
    assert bool_flag(True, "k", default) is True
    assert bool_flag("false", "k", default) is False


def test_numpy_bools_are_converted():
    np = pytest.importorskip("numpy")
    for value, want in ((np.bool_(True), True), (np.bool_(False), False)):
        got = bool_flag(value, "k")
        assert got is want and type(got) is bool
    assert bool_flag(None, "k", np.bool_(True)) is True


def test_config_flag_reads_the_attribute():
    assert config_flag(SimpleNamespace(k="yes"), "k", False) is True
    assert config_flag(SimpleNamespace(k="false"), "k", True) is False
    for default in (True, False):  # unset or missing: the default, either way
        assert config_flag(SimpleNamespace(k=None), "k", default) is default
        assert config_flag(SimpleNamespace(k=""), "k", default) is default
        assert config_flag(SimpleNamespace(), "k", default) is default
    with pytest.raises(ValueError, match="^k="):
        config_flag(SimpleNamespace(k="ture"), "k", False)
    # a falsy set value is a value, not "unset": it wins over a True default
    for falsy in (False, 0, "0", "false", "off"):
        assert config_flag(SimpleNamespace(k=falsy), "k", True) is False


def test_config_flag_reads_a_mapping_by_key():
    """A dict / Mapping config is read with ``.get`` (before, getattr silently gave the default)."""
    assert config_flag({"k": False}, "k", True) is False
    assert config_flag({"k": "on"}, "k", False) is True
    assert config_flag({}, "k", True) is True
    assert config_flag({"k": None}, "k", True) is True
    with pytest.raises(ValueError, match="^k="):
        config_flag({"k": "ture"}, "k", False)


@pytest.mark.parametrize(
    "value,unset", [(None, True), ("", True), ("  ", True), ("0", False), (0, False), ([], False)]
)
def test_is_unset(value, unset):
    """None or blank text is unset; any other value (an empty list included) is a value."""
    assert is_unset(value) is unset
