###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The digest that decides whether a diffusers function is the code a Primus forward copies."""

import functools

import pytest

from primus.backends.diffusion.diffusers.models import pinned_source as ps

BASE = '''
def f(self, x: int, *rest: int, **kw: int) -> int:
    """The docstring."""
    # a comment
    y = x + 1
    return y * 2
'''


def test_docstring_annotations_comments_and_layout_do_not_change_the_digest():
    reformatted = """
def f(self, x, *rest, **kw):
    y = (x + 1)
    return y * 2
"""
    assert ps.digest_source(BASE) == ps.digest_source(reformatted) is not None


@pytest.mark.parametrize("changed", ["y = x + 2", "y = x - 1", "y = x + 1.0"])
def test_a_changed_statement_changes_the_digest(changed):
    assert ps.digest_source(BASE.replace("y = x + 1", changed)) != ps.digest_source(BASE)


def test_an_unparsable_source_has_no_digest():
    assert ps.digest_source("def f(:") is None


def test_a_wrapped_function_has_no_digest():
    def inner(x):
        return x

    @functools.wraps(inner)
    def outer(x):
        return inner(x)

    assert ps.digest(inner) is not None and ps.digest(outer) is None


def test_require_names_the_option_and_the_versions():
    def fn(x):
        return x

    ps.require("primus_diffusion_wan.thing", "Block.forward", fn, ps.digest(fn), "0.1 to 0.2")
    with pytest.raises(
        ValueError, match=r"thing re-implements diffusers' Block.forward as of diffusers 0.1 to 0.2"
    ):
        ps.require("primus_diffusion_wan.thing", "Block.forward", fn, "0" * 64, "0.1 to 0.2")
