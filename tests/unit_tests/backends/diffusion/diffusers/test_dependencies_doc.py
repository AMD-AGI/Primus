###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``docs/04-technical-guides/diffusion-models/diffusers/dependencies.md`` agrees with ``diffusers/requirements.txt`` and the doc set is linked (CPU)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
DOCS = ROOT / "docs/04-technical-guides/diffusion-models/diffusers"
REQ = ROOT / "primus/backends/diffusion/diffusers/requirements.txt"


def _requirement_pins():
    pins = {}
    for line in REQ.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*(==|>=)\s*([^\s#]+)", line.strip())
        if m:
            pins[m.group(1).lower()] = m.group(2) + m.group(3)
    return pins


def _doc_pins():
    pins = {}
    section = (DOCS / "dependencies.md").read_text().split("## Pins", 1)[1].split("##", 1)[0]
    for line in section.splitlines():
        m = re.match(r"^\|\s*([A-Za-z0-9_.-]+)\s*\|\s*(==|>=)?\s*([0-9][^\s|]*)\s*\|", line)
        if m and m.group(1).lower() != "package":
            pins[m.group(1).lower()] = (m.group(2) or "==") + m.group(3)
    return pins


def test_pin_table_equals_requirements_txt():
    assert _requirement_pins() and _doc_pins() == _requirement_pins()


def test_index_links_the_other_pages_and_they_exist():
    index = (DOCS / "index.md").read_text()
    for page in ("support_matrix.md", "dependencies.md"):
        assert f"]({page})" in index and (DOCS / page).exists()


def test_every_path_the_docs_name_exists():
    paths = set()
    for page in DOCS.glob("*.md"):
        paths |= set(
            re.findall(
                r"`((?:examples|tests|primus|runner|docs|tools|\.github)/[A-Za-z0-9_./-]+)`", page.read_text()
            )
        )
    missing = sorted(p for p in paths if not p.endswith("/") and "*" not in p and not (ROOT / p).exists())
    assert not missing, missing
