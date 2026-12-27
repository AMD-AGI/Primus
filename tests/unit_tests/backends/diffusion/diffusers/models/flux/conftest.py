###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Clear dynamo's memo of traced imports after a Flux test that grew it.

torch 2.14 and 2.15 memoize every import dynamo traces (``symbolic_convert._import_module``, a ``functools.cache``)
and write an ``__import_primus_turbo...`` alias into the module globals the traced code lives in. A Flux compile test
that traces ``import primus_turbo.pytorch.ops`` under a fake Turbo therefore pins the fake for the rest of the process,
although the fake itself is a ``monkeypatch``: a later test that traces the same import, in this directory or in
another one run in the same process (the AutoModel traceable-FP8 test), gets the fake's module and misses the real
one's attributes. Both the memo and the aliases have to go; clearing only one of them leaves the other. A torch
without the memo (2.16) is left alone.
"""

import sys

import pytest


def _memo():
    symbolic_convert = sys.modules.get("torch._dynamo.symbolic_convert")
    return getattr(symbolic_convert, "_import_module", None)


def _memo_size():
    info = getattr(_memo(), "cache_info", None)
    return None if info is None else info().currsize


@pytest.fixture(autouse=True)
def _forget_traced_imports():
    before = _memo_size()
    yield
    if _memo_size() == before:
        return
    _memo().cache_clear()
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if isinstance(namespace, dict):
            for name in [
                n for n in namespace if isinstance(n, str) and n.startswith("__import_primus_turbo")
            ]:
                del namespace[name]
