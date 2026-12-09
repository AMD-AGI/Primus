###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""K2 v0, written new (no third party's text): makes the byte-equal seed copies importable under the library's
own package names, and nothing else importable under them.

The seed is Primus-Turbo at commit SEED_COMMIT. The adapted sources import two of its files at build time (the
buffer load/store helper and the small primitives file); they name each other by the library's package name. A
job's image may hold another version of that library installed as a regular package, which the interpreter would
prefer. So, BEFORE any source is imported, this module registers the package names as empty packages whose only
search location is the seed directory: every import of that package name resolves inside the seed directory or
fails. install() holds the two imported files to their sha256 at SEED_COMMIT; check() then holds every loaded
module of that name to a file under that directory. It never writes into the seed directory. Build-time only:
kernel.py does not import it.
"""
import hashlib
import importlib.machinery
import importlib.util
import os
import re
import sys
import types

PKG = "primus_turbo"
_SUBPKGS = (PKG, PKG + ".flydsl", PKG + ".flydsl.utils", PKG + ".flydsl.attention")
SEED_COMMIT = "badfdfaefd100a1644062734724c5a32013c287c"
# the files the build imports, as they stand at SEED_COMMIT
SEED_SHA256 = {
    "flydsl/utils/buffer_ops.py": "a604f1b672acad304ac03b2ab55669c4d6d6cb36f25047fd8cce107734c51dd7",
    "flydsl/utils/prims.py": "8ac411b3e127b18b00c6ace1464892a0758f6cc643b2dd501b85dae0b81d9eda",
}


def _installed_root():
    """The directory that holds the installed package, when its recorded build commit is SEED_COMMIT (the
    package's own `_build_info.py`, read as text: the package itself is not imported), else None."""
    spec = importlib.util.find_spec(PKG)
    if spec is None or not spec.submodule_search_locations:
        return None
    pkg_dir = list(spec.submodule_search_locations)[0]
    try:
        with open(os.path.join(pkg_dir, "_build_info.py")) as fh:
            m = re.search(r'__git_commit__ = "([0-9a-f]+)"', fh.read())
    except OSError:
        return None
    return os.path.dirname(pkg_dir) if m and m.group(1) == SEED_COMMIT else None


def seed_root():
    """The directory that holds the copies under their original paths: $K2V0_SEED_ROOT, the seed/ directory
    beside this file, the third_party/primus-turbo-badfdfa directory, or the installed package's own files when
    it was built from SEED_COMMIT."""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("K2V0_SEED_ROOT", ""), os.path.join(here, "seed"),
             os.path.normpath(os.path.join(here, "..", "..", "..", "..", "..", "third_party", "primus-turbo-badfdfa"))]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, PKG, "flydsl", "utils", "buffer_ops.py")):
            return os.path.realpath(c)
    installed = _installed_root()
    if installed:
        return os.path.realpath(installed)
    raise RuntimeError("k2v0: no seed directory found (Primus-Turbo %s; see BUILD.md)" % SEED_COMMIT)


def install():
    root = seed_root()
    for rel, want in SEED_SHA256.items():
        with open(os.path.join(root, PKG, *rel.split("/")), "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        if got != want:
            raise RuntimeError("k2v0: %s/%s in %s is not Primus-Turbo %s's (sha256 %s)" % (PKG, rel, root, SEED_COMMIT, got))
    for name in _SUBPKGS:
        if name in sys.modules:
            raise RuntimeError("k2v0: %s was imported before the loader ran" % name)
        path = os.path.join(root, *name.split("."))
        mod = types.ModuleType(name)
        mod.__path__ = [path]
        mod.__package__ = name
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        mod.__spec__.submodule_search_locations = [path]
        sys.modules[name] = mod
    return root


def check(root):
    bad = []
    for name, mod in list(sys.modules.items()):
        if name == PKG or name.startswith(PKG + "."):
            f = getattr(mod, "__file__", None)
            if f is None:
                if name not in _SUBPKGS:
                    bad.append(name)
            elif not os.path.realpath(f).startswith(os.path.join(root, PKG) + os.sep):
                bad.append(name)
    if bad:
        raise RuntimeError("k2v0: modules outside the seed directory: %s" % ", ".join(sorted(bad)))
    return sorted(n for n in sys.modules if n.startswith(PKG + ".") and n not in _SUBPKGS)
