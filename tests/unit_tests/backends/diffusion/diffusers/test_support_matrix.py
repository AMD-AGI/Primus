###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The support matrix page is generated from the registry and must not drift (CPU)."""

import importlib.util
from pathlib import Path

import pytest

# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

ROOT = Path(__file__).resolve().parents[5]
GEN = ROOT / "docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py"


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("gen_support_matrix", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_matrix_is_current(gen):
    text = gen.TARGET.read_text()
    assert gen.splice(text, gen.render()) == text, "support_matrix.md is stale: run gen_support_matrix.py"


def test_every_registered_model_has_a_row_and_every_capability_a_column(gen):
    import dataclasses

    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.interface import Capabilities

    block = gen.render()
    for name in registry.registered_names():
        assert f"| `{name}` |" in block
    for f in dataclasses.fields(Capabilities):
        assert f"`{f.name}`" in block


def test_a_declared_capability_shows_as_yes(gen, isolated_registry_for_matrix):
    from diffusers import WanTransformer3DModel

    from primus.backends.diffusion.diffusers.interface import Capabilities
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    class Extra(PrimusWanTransformer):
        capabilities = Capabilities(tp=True)

    # The matrix lists only in-tree model classes, so give the probe an in-tree module name.
    Extra.__module__ = "primus.backends.diffusion.diffusers.models.matrix_probe"
    isolated_registry_for_matrix.register_model(WanTransformer3DModel, name="matrix-probe")(Extra)
    row = next(ln for ln in gen.render().splitlines() if ln.startswith("| `matrix-probe`"))
    cells = [c.strip() for c in row.strip("|").split("|")[3:]]
    assert cells.count("yes") == 1 and cells[1] == "yes"  # the `tp` column (cp, tp, ...)


def test_splice_requires_the_markers(gen):
    with pytest.raises(SystemExit):
        gen.splice("no markers here", "x")


@pytest.fixture
def isolated_registry_for_matrix():
    from primus.backends.diffusion.diffusers import registry

    state = registry.snapshot()
    yield registry
    registry.restore(state)
