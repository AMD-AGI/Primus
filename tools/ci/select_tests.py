###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Print the E2E suites that a PR's changed files (stdin, one path per line) need, or "all".

    git diff --name-only --no-renames "$BASE" HEAD | python tools/ci/select_tests.py

E2E suites, the tests/trainer/test_<name>_trainer.py files:

  - A backend's code, examples, configs, hooks and trainer test run its own suite and those of the backends
    that import it. For some backends, such as automodel, that is none.
  - Docs, unit tests and the rest of NO_E2E run none.
  - Anything else runs every suite: shared code, the runner, CI, requirements and unknown paths.

The reasons go to stderr.
"""

import functools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

NO_E2E = re.compile(
    r".*\.md|LICENSE|CITATION\.cff|\.git(attributes|ignore|leaks\.toml)|\.pre-commit-config\.yaml"
    r"|(docs|skills|benchmark|\.agents|\.claude|\.cursor|examples/mlperf)/.*"
    r"|\.github/(?!workflows/(ci\.yaml|docker/)|scripts/).*"
    r"|tests/(unit_tests|runner|integration_tests|scripts)/.*"
    r"|tools/(perf|release_docs|backend_gap_report|automodel)/.*"
)
BACKEND = re.compile(
    r"(?:primus/backends|examples|primus/configs/(?:data|models|modules)|runner/helpers/hooks/train/\w+)/(\w+)/"
    r"|tests/trainer/test_(\w+)_trainer"
)


def imports(file, text):
    """The dotted names that a Python file imports, also in code it keeps in a string, or quotes."""
    code = re.sub(r"#.*", "", text)
    package = file.split("/")[:-1]
    for source, what in re.findall(
        r"""(?:^|["';])\s*from\s+([\w.]+)\s+import\s+(\([^)]*\)|.+)""", code, re.M
    ):
        name = source.lstrip(".")
        if level := len(source) - len(name):
            name = ".".join([*package[: len(package) - level + 1], *filter(None, [name])])
        yield name
        yield from (f"{name}.{word}" for word in re.findall(r"\w+", what))
    for what in re.findall(r"""(?:^|["';])\s*import\s+([\w., ]+)""", code, re.M):
        yield from re.findall(r"[\w.]+", what)
    yield from re.findall(r"""["']((?:primus|tests|tools)\.[\w.]+)""", text)


def reach(origin, *edges):
    """Adds to ``origin``, {item: what led to it}, all that the items in it lead to."""
    todo = list(origin)
    for item in todo:
        for user in (user for users in edges for user in users.get(item, ())):
            if user not in origin:
                origin[user] = item
                todo.append(user)
    return origin


@functools.lru_cache(maxsize=None)
def backend_users():
    """backend -> itself and the backends that import it, directly or through others."""
    root = ROOT / "primus/backends"
    users = {p.name: set() for p in root.iterdir() if p.is_dir()}
    for path in root.glob("*/**/*.py"):
        file = path.relative_to(ROOT).as_posix()
        for name in imports(file, path.read_text(encoding="utf-8")):
            used = re.match(r"primus\.backends\.(\w+)", name)
            if used and used[1] in users:
                users[used[1]].add(file.split("/")[2])
    return {backend: set(reach({backend: None}, users)) for backend in users}


def select_e2e(files, suites, log=lambda line: None):
    if not files:
        log("no changed files: every suite")
        return suites
    users, selected = backend_users(), set()
    for file in files:
        match = BACKEND.match(file)
        backend = match and (match[1] or match[2])
        if NO_E2E.fullmatch(file):
            found, why = set(), "no E2E run uses it"
        elif backend in users or backend in suites:
            found, why = users.get(backend, {backend}) & suites, f"used by backend {backend}"
        else:
            found, why = suites, "shared or unknown"
        log(f"{file}: {why} -> {' '.join(sorted(found)) or 'none'}")
        selected |= found
    return selected


def main():
    files, log = sys.stdin.read().splitlines(), lambda line: print(line, file=sys.stderr)
    suites = {p.stem[len("test_") : -len("_trainer")] for p in ROOT.glob("tests/trainer/test_*_trainer.py")}
    selected = select_e2e(files, suites, log)
    print("all" if selected == suites else " ".join(sorted(selected)))


if __name__ == "__main__":
    main()
