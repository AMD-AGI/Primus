###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The diffusers package does not depend on the native diffusion backend: no import statement reaches
``primus.backends.diffusion`` outside ``primus.backends.diffusion.diffusers``, and importing every module of the
package loads no native module (the parity tools that compare against native live in ``tools/diffusion_parity``)."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import primus.backends.diffusion.diffusers as pkg  # noqa: E402

NATIVE = "primus.backends.diffusion"
OWN = NATIVE + ".diffusers"


def _is_native(name: str) -> bool:
    return (name == NATIVE or name.startswith(NATIVE + ".")) and not (
        name == OWN or name.startswith(OWN + ".")
    )


def _absolute_module(node, package: str):
    """The absolute module name an ``ImportFrom`` refers to (relative imports resolved against ``package``)."""
    if node.level == 0:
        return node.module
    parts = package.split(".")
    if node.level - 1 > len(parts):
        return None
    base = parts[: len(parts) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def _imported_names(tree, package: str = OWN):
    """Every module name an import statement of ``tree`` (anywhere, including function-local) refers to, with
    relative imports resolved to absolute names. ``package`` is the package that contains the file."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = _absolute_module(node, package)
            if not module:
                continue
            yield module
            # ``from primus.backends.diffusion import utils`` / ``from ... import utils`` imports a submodule
            yield from (f"{module}.{a.name}" for a in node.names if a.name != "*")


def _package_of(path: Path, root: Path) -> str:
    parts = list(
        path.relative_to(root).parent.parts
    )  # a module's package is its directory (``__init__.py`` too)
    return ".".join([OWN, *parts])


def _native_in(source: str, package: str):
    return [n for n in _imported_names(ast.parse(source), package) if _is_native(n)]


def test_no_import_statement_reaches_the_native_backend():
    root = Path(pkg.__file__).parent
    files = [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]
    assert len(files) > 50, f"only {len(files)} files found under {root}"
    hits = [
        f"{p.relative_to(root)}: {name}"
        for p in files
        for name in _imported_names(ast.parse(p.read_text(), str(p)), _package_of(p, root))
        if _is_native(name)
    ]
    assert not hits, "\n".join(hits)


@pytest.mark.parametrize(
    "source, package",
    [
        ("import primus.backends.diffusion.utils", OWN),
        ("def f():\n    from primus.backends.diffusion.utils import sampling", OWN),
        ("from primus.backends.diffusion import utils", OWN),
        # relative imports, module level and function-local: ``...`` from OWN.objectives reaches primus.backends.diffusion
        ("from ... import utils", OWN + ".objectives"),
        ("from ...utils import sampling", OWN + ".objectives"),
        ("def f():\n    from ...utils import sampling", OWN + ".objectives"),
        ("def f():\n    from ...schedulers import flow_match", OWN + ".objectives"),
    ],
)
def test_the_ast_check_catches_absolute_and_relative_native_imports(source, package):
    assert _native_in(source, package), source


@pytest.mark.parametrize(
    "source, package",
    [
        ("from .. import utils", OWN + ".objectives"),  # OWN.utils
        ("def f():\n    from ..models import registry", OWN + ".objectives"),
        ("from . import profiles", OWN + ".objectives"),
        ("import torch", OWN),
    ],
)
def test_the_ast_check_passes_imports_inside_the_package(source, package):
    assert not _native_in(source, package), source


_PROBE = """
import importlib, json, pkgutil, sys
import primus.backends.diffusion  # the parent package (and what its __init__ loads) is not the package's doing
before = set(sys.modules)
import primus.backends.diffusion.diffusers as pkg
n = 0
for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
    try:
        importlib.import_module(info.name)
    except ImportError:  # an optional dependency (triton, aiter, ...) is missing on this host
        continue
    n += 1
print(json.dumps({"n": n, "modules": sorted(set(sys.modules) - before)}))
"""


def test_importing_the_package_loads_no_native_module():
    """Run in a fresh interpreter: in this process pytest collection has already imported the package modules."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, check=True, timeout=600
    ).stdout
    result = json.loads(out.strip().splitlines()[-1])
    assert result["n"] > 50, f"only {result['n']} modules imported"
    loaded = [m for m in result["modules"] if _is_native(m)]
    assert not loaded, loaded
