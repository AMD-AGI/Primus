###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Print the E2E suites or the unit tests that a PR's changed files (stdin, one path per line) need, or "all".

    git diff --name-only --no-renames "$BASE" HEAD | python tools/ci/select_tests.py [e2e|unit]

E2E suites, the tests/trainer/test_<name>_trainer.py files:

  - A backend's code, examples, configs, hooks and trainer test run its own suite and those of the backends
    that import it. For some backends, such as automodel, that is none.
  - Projection and the agents run the Megatron suite, the only one that starts them.
  - Docs, unit tests, tools and the rest of NO_E2E run none.
  - Anything else runs every suite: shared code, the runner, CI, requirements and unknown paths.

Unit tests, the tests/unit_tests/**/test_*.py files:

  - A file runs the tests that import it or name it, directly or through other files, and those that name its
    top directory and so may read it. A recipe in examples/ runs only those that name it or may read any recipe.
  - A backend's patch runs the tests that import or name it, apply patches, look them up or launch training.
  - A backend's adapter or trainer runs those that import it, get it from the registry or launch training.
  - The runner runs those that name it or its files, or launch training.
  - Code of a backend that no test uses runs the tests in the directories named after the backend.
  - EVERY_TEST, and other files that no test uses, run them all; docs, examples, the runner and tools do not.
  - Not seen: other modules that a test finds by a name put together at run time.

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
    r"|requirements-(maxdiffusion|torchft)\.txt"
    # A hook runs the script in tools/hybrid.
    r"|tools/(?!ci/select_tests\.py|hybrid/patch_fla_triton_autotune_hang\.sh).*|primus/tools/(metrics|preflight)/.*"
)
MEGATRON_E2E = re.compile(r"primus/(agents|core/projection)/.*")
BACKEND = re.compile(
    r"(?:primus/backends|examples|primus/configs/(?:data|models|modules)|runner/helpers/hooks/train/\w+)/(\w+)/"
    r"|tests/trainer/test_(\w+)_trainer"
)
# How CI installs Primus and runs the tests.
EVERY_TEST = re.compile(
    r"\.github/(workflows/(ci\.yaml|docker/.*)|scripts/.*)|\.gitmodules|third_party/.*|primus/_thirdparty\.lock"
    r"|pyproject\.toml|requirements(-jax)?\.txt|tools/ci/select_tests\.py"
)
# Every test imports a module of these packages. That does not take what the package itself imports: names to pass
# on, or a backend's adapter, trainers and patches to register. A name imported from the package leads to its
# module. What gets the registered ones by name, or launches training, depends on them all. (A docstring writes
# ``run_patches(...)``.)
BACKENDS = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("primus/backends/*/__init__.py")}
PATCHES = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("primus/backends/*/patches/__init__.py")}
CORE_PATCHES = "primus/core/patches/__init__.py"
PACKAGES = {"primus/__init__.py", CORE_PATCHES} | BACKENDS | PATCHES
USES_PATCHES = re.compile(r"(?<!`)\brun_patches\(|\bPatchRegistry\b")
# A test that lists a directory or puts a file name together.
READS_ANY_RECIPE = re.compile(r"\b(r?glob|iterdir|listdir|walk)\(|(\}[^\"'\n{}]*|[\"'])\.yaml")
NEEDS_NO_TEST = re.compile(rf"(examples|runner|tests)/|{NO_E2E.pattern}")
UNIT_TEST = re.compile(r"tests/unit_tests/(.*/)?test_[^/]*\.py")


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
        elif MEGATRON_E2E.fullmatch(file):
            found, why = {"megatron"}, "used by the Megatron suite"
        elif backend in users:
            found, why = users[backend] & suites, f"used by backend {backend}"
        else:
            found, why = suites, "shared or unknown"
        log(f"{file}: {why} -> {' '.join(sorted(found)) or 'none'}")
        selected |= found
    return selected


def patches_used(file, text, imported):
    """Those of ``PATCHES`` whose patches a Python file applies, looks up or, as a test, launches."""
    in_tests = file.startswith("tests/")
    uses = USES_PATCHES.search(text) or in_tests and "primus-cli" in text
    if not uses or file.startswith("primus/core/patches/"):
        return set()
    found = {p for p in PATCHES if p.replace("/__init__.py", "").replace("/", ".") in imported}
    if in_tests:
        found |= {p for p in PATCHES if p.split("/")[2] in file.split("/")}
    # Shared code, such as the training runtime, gets the backend's name from the config.
    return {CORE_PATCHES} | (found or (set() if file.startswith("primus/backends/") else PATCHES))


@functools.lru_cache(maxsize=None)
def exports(package):
    """name -> the dotted names it may stand for, for what the ``__init__.py`` of a package imports."""
    found = {}
    for name in imports(package, (ROOT / package).read_text(encoding="utf-8")):
        found.setdefault(name.rpartition(".")[2], set()).add(name)
    return found


def modules(name, folder):
    """The files that importing a dotted name may run: the module, the packages above it, a file in ``folder``."""
    parts = name.split(".")
    for base in ["/".join(parts[:i]) for i in range(1, len(parts) + 1)] + [f"{folder}/{parts[0]}"]:
        yield from (f"{base}.py", f"{base}/__init__.py")
    package, path = "/".join(parts[:-1]) + "/__init__.py", ROOT.joinpath(*parts)
    if package in PACKAGES and not (path.is_dir() or path.with_suffix(".py").is_file()):
        for source in exports(package).get(parts[-1], ()):
            yield from modules(source, folder)


@functools.lru_cache(maxsize=None)
def scan():
    """file -> the files it may import, the file names it quotes and, for a test, the words that tell what it reads.

    Covers the Python files and the recipes in examples/, which name the configs they extend or use. The extra
    key "<package> in use" holds what a package of ``PACKAGES`` imports.
    """
    found = {}
    for path in (p for top in ("primus", "runner", "tests", "tools") for p in (ROOT / top).rglob("*.py")):
        file, text = path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")
        folder, imported = file.rpartition("/")[0], set(imports(file, text))
        used, words = {f"{package} in use" for package in patches_used(file, text, imported)}, set()
        for name in imported:
            used.update(modules(name, folder))
        if re.search(r"\b(walk_packages|iter_modules)\(", text):
            used |= {p.relative_to(ROOT).as_posix() for p in path.parent.rglob("*.py")}
        names = set(re.findall(r"""([\w.-]+)["'\n]""", text))
        if "}.py" in text:  # f"{name}.py"
            names |= {f"{name}.py" for name in names}
        if file.startswith("tests/"):
            used |= {
                f"{parent}/{name}.py" for parent in Path(file).parents for name in ("conftest", "__init__")
            }
            used |= {f"{folder}/{name}" for name in names if name.startswith("test_")}  # for its helpers
            words = set(re.findall(r"""["'/](\w+)(?=["'/])""", text))
            if "primus-cli" in text:
                words.add("runner")
            if re.search(r"BackendRegistry\.get_|primus-cli", text):  # by the name of the backend
                used |= {
                    f"{package} in use" for package in BACKENDS if package.split("/")[2] in file.split("/")
                }
            if re.search(r"\b(PresetLoader\.|load_primus_config\()", text):
                words.add("any config")
            if "examples" in words and READS_ANY_RECIPE.search(text):
                words.add("any recipe")
        elif "spec_from_file_location" not in text:  # then the name of a module is just a mention
            names = {name for name in names if not name.endswith(".py")}
        if file in PACKAGES:
            found[f"{file} in use"], used = (used, set(), set()), set()
        found[file] = used, names, words
    for path in ROOT.glob("examples/**/*.yaml"):
        names = re.findall(r"^[^#\n]*?([\w.-]+\.yaml)", path.read_text(encoding="utf-8"), re.M)
        found[path.relative_to(ROOT).as_posix()] = set(), set(names), set()
    return found


def read_by(file):
    """The words of a test that may read ``file`` without naming it."""
    if file.startswith("primus/configs/"):  # the recipes use them
        return {"primus", "configs", "examples", "any config"}
    if re.fullmatch(r"examples/.*\.yaml", file):
        return {"any recipe"}
    return set() if file.endswith(".md") else {file.split("/")[0]}


def dependents(changed):
    """The unit tests, file -> the files that use it, and changed file -> the tests that may read it."""
    files, named, users, readers = {*scan(), *changed}, {}, {}, {}
    for file in files:
        if not re.search(r"/(__init__|conftest|test_[^/]*)\.py$", file):
            named.setdefault(file.split("/")[-1], set()).add(file)
    for file, (used, names, words) in scan().items():
        for f in (used & files).union(*(named[name] for name in names & named.keys())) - {file}:
            users.setdefault(f, set()).add(file)
        for f in changed:
            if words & read_by(f):
                readers.setdefault(f, set()).add(file)
    return set(filter(UNIT_TEST.fullmatch, scan())), users, readers


def select_unit(files, log=lambda line: None):
    """The test files to run, None for all of them."""
    everything = next(filter(EVERY_TEST.fullmatch, files), None)
    if everything or not files:
        log(f"{everything or 'no changed files'}: every unit test")
        return None
    tests, users, readers = dependents(files)
    selected = set()
    for file in files:
        origin = reach({file: "changed"}, users)
        untested = not tests & origin.keys() and not NEEDS_NO_TEST.match(file)
        if file.startswith("primus/configs/"):  # only what reads the directory
            untested = not tests & reach(dict(origin), users, readers).keys()
        backend = BACKEND.match(file)
        if untested and backend:
            origin |= {test: file for test in tests if backend[1] in test.split("/")}
        if untested and not tests & origin.keys():
            log(f"{file}: no test seems to use it: every unit test")
            return None
        found = tests & reach(origin, users, readers).keys()
        log(f"{file}: {len(found)} test files")
        for test in sorted(found - selected):
            log(f"  {test} <- {origin[test]}")
        selected |= found
    log(f"{len(selected)} of {len(tests)} unit test files")
    return selected


def main():
    files, log = sys.stdin.read().splitlines(), lambda line: print(line, file=sys.stderr)
    if sys.argv[1:] == ["unit"]:
        selected = select_unit(files, log)
        print("all" if selected is None else " ".join(sorted(selected)) or "none")
        return
    suites = {p.stem[len("test_") : -len("_trainer")] for p in ROOT.glob("tests/trainer/test_*_trainer.py")}
    selected = select_e2e(files, suites, log)
    print("all" if selected == suites else " ".join(sorted(selected)))


if __name__ == "__main__":
    main()
