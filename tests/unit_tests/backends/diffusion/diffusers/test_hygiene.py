###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The shipped diffusers-path files must not mention internal repositories, people, paths or tooling."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[5]
TREES = (
    "primus/backends/diffusion/diffusers",
    "tests/unit_tests/backends/diffusion/diffusers",
    "tests/integration_tests/backends/diffusion/diffusers",
    "examples/diffusion",
    "tools/diffusion_parity",
)
MIN_FILES = 150  # a wrong root finds nothing and must fail, not pass
GLOBS = ("primus/configs/models/diffusion/*diffusers*",)
# generic patterns only; split so this file does not match itself
_WORDS = [
    re.escape("/home" + "/"),
    r"(?<![A-Za-z])~" + "/[A-Za-z]",  # a home-relative path (not ``N~/N``)
]
# a PR number says nothing to a reader outside the team
_LABELS = [r"\bPR ?\d+[a-z]?\b"]
# shared files: only the lines about the diffusers path are scanned
SHARED = (".github/workflows/ci.yaml", ".github/CODEOWNERS")
SCOPE = re.compile("diffusion|diffusers")
FORBIDDEN = re.compile("|".join(_WORDS + _LABELS), re.IGNORECASE)
_TEXT = {".py", ".md", ".yaml", ".yml", ".sh", ".txt", ".toml", ".json", ""}


def _files():
    for tree in TREES:
        yield from (p for p in (ROOT / tree).rglob("*") if p.is_file())
    for g in GLOBS:
        yield from ROOT.glob(g)


def _scanned():
    n, hits = 0, []
    for path in _files():
        if path.suffix not in _TEXT or "__pycache__" in path.parts:
            continue
        n += 1
        _scan(path, hits, None)
    for rel in SHARED:
        path = ROOT / rel
        n += 1
        _scan(path, hits, SCOPE)
    return n, hits


def _scan(path, hits, scope):
    for i, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
        if (scope is None or scope.search(line)) and FORBIDDEN.search(line):
            hits.append(f"{path.relative_to(ROOT)}:{i}: {line.strip()[:100]}")


def test_no_internal_references_in_the_shipped_tree():
    n, hits = _scanned()
    assert n >= MIN_FILES, f"only {n} files scanned: is ROOT ({ROOT}) the repository root?"
    assert not hits, "\n".join(hits)
