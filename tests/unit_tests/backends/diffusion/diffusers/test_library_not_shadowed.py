###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The package ``primus.backends.diffusion.diffusers`` shares its name with the external ``diffusers`` library.

Absolute imports must keep resolving the library: no sys.path entry may expose a ``diffusers`` directory that
belongs to this repository (pytest's ``prepend`` import mode adds the first parent without an ``__init__.py`` to
sys.path, which is why the test trees carry ``__init__.py`` up to the repository root), and no module inside the
package may import the package itself by its bare name.
"""

import ast
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[5]
PKG = ROOT / "primus" / "backends" / "diffusion" / "diffusers"


def _inside_repo(path: pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def test_no_sys_path_entry_exposes_a_repo_diffusers_directory():
    bad = []
    for entry in sys.path:
        base = pathlib.Path(entry or ".")
        if not _inside_repo(base):
            continue
        for name in ("diffusers", "diffusers.py"):
            if (base / name).exists():
                bad.append(str(base / name))
    assert not bad, f"these would shadow the diffusers library: {bad}"


def test_import_diffusers_resolves_to_the_library_not_the_package():
    # the two tests that import the library skip where there is none; the others run
    pytest.importorskip("diffusers")
    import diffusers

    origin = pathlib.Path(diffusers.__file__)
    assert not _inside_repo(origin), f"import diffusers resolved to {origin}"
    assert hasattr(diffusers, "__version__")
    import primus.backends.diffusion.diffusers as pkg

    assert pkg is not diffusers
    assert pkg.__name__ == "primus.backends.diffusion.diffusers"


def _fresh_import(cwd: pathlib.Path):
    """``python -c`` in ``cwd``: where do ``diffusers`` and the Primus package resolve to?"""
    code = (
        "import diffusers, pathlib;print(diffusers.__file__);"
        "import primus.backends.diffusion.diffusers as p;print(p.__file__)"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + [e for e in sys.path if e and not _inside_repo(pathlib.Path(e))]
    )
    return subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )


def test_fresh_interpreter_from_the_repo_root_gets_the_library():
    pytest.importorskip("diffusers")
    out = _fresh_import(ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    lib, pkg = (pathlib.Path(x) for x in out.stdout.split("\n")[:2])
    assert not _inside_repo(lib), lib
    assert pkg.parent == PKG


def test_documented_hazard_cwd_primus_backends_diffusion_shadows_the_library():
    """Known, documented hazard (README, Compatibility): with cwd ``primus/backends/diffusion/`` the empty
    ``sys.path[0]`` entry exposes this package as the top-level name ``diffusers``. The name is the price of
    ``model.impl: diffusers``; the test pins the hazard so a change in it is noticed."""
    code = "import diffusers;print(diffusers.__file__)"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([e for e in sys.path if e and not _inside_repo(pathlib.Path(e))])
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=PKG.parent, env=env, capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert pathlib.Path(out.stdout.strip()).resolve() == (PKG / "__init__.py").resolve()


def test_integration_tree_has_the_init_chain():
    """The integration tests are collected only when that directory is given on the command line; guard their ``__init__.py`` chain here."""
    tree = ROOT / "tests" / "integration_tests" / "backends" / "diffusion" / "diffusers"
    assert tree.is_dir()
    d = tree
    missing = []
    while d != ROOT:
        if not (d / "__init__.py").exists():
            missing.append(str(d.relative_to(ROOT)))
        d = d.parent
        if d.name == "tests" and d.parent == ROOT:
            if not (d / "__init__.py").exists():
                missing.append("tests")
            break
    assert not missing, f"missing __init__.py (pytest would put the parent on sys.path): {missing}"
    # every directory above a python file is a package, so a directory without .py files between two packages
    # (``newdir/sub/test_x.py`` with no ``newdir/__init__.py``) is caught too
    for py in tree.rglob("*.py"):
        d = py.parent
        while d != tree.parent:
            assert (d / "__init__.py").exists(), d.relative_to(ROOT)
            d = d.parent


def test_no_module_imports_the_package_by_its_bare_name():
    """A relative import of a sibling called ``diffusers`` inside the package would shadow the library."""
    offenders = []
    for path in PKG.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                names = [a.name for a in node.names]
                if (node.module or "").split(".")[0] == "diffusers" or (
                    node.module is None and "diffusers" in names
                ):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, f"relative import of 'diffusers' inside the package: {offenders}"
