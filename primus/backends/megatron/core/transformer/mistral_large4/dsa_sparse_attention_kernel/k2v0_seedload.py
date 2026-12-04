###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""K2 v0, written new (no third party's text): makes the staged byte-equal seed copies importable under the
library's own package names, and nothing else importable under them.

The three copies the build imports (the tile-pieces file is imported only through the adapted sources' own
needs; the two helper files by their own import lines) name each other by the library's package name. A job's
image may hold another version of that library installed as a regular package, which the interpreter would
prefer. So, BEFORE any source is imported, this module registers the package names as empty packages whose only
search location is the staged seed directory: every import of that package name resolves inside the staged
seed directory or fails. check() then holds every loaded module of that name to a file under that directory.
It never writes into the seed directory. Build-time only: kernel.py does not import it.
"""
import importlib.machinery
import os
import sys
import types

PKG = "primus_turbo"
_SUBPKGS = (PKG, PKG + ".flydsl", PKG + ".flydsl.utils", PKG + ".flydsl.attention")


def seed_root():
    """The directory that holds the copies under their original paths: $K2V0_SEED_ROOT, the seed/ directory
    beside this file, or (before staging) the third_party/primus-turbo-d7ae81a directory."""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("K2V0_SEED_ROOT", ""), os.path.join(here, "seed"),
             os.path.normpath(os.path.join(here, "..", "..", "..", "..", "..", "third_party", "primus-turbo-d7ae81a"))]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, PKG, "flydsl", "utils", "buffer_ops.py")):
            return os.path.realpath(c)
    raise RuntimeError("k2v0: no staged seed directory found")


def install():
    root = seed_root()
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
            elif not os.path.realpath(f).startswith(root + os.sep):
                bad.append(name)
    if bad:
        raise RuntimeError("k2v0: modules outside the staged seed directory: %s" % ", ".join(sorted(bad)))
    return sorted(n for n in sys.modules if n.startswith(PKG + ".") and n not in _SUBPKGS)
