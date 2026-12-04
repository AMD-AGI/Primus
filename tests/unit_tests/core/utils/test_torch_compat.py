###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for ``primus.core.utils.torch_compat.ensure_torch_jit_script``."""

import torch
import torch.jit

from primus.core.utils.torch_compat import ensure_torch_jit_script


def test_restores_alias_when_torch_drops_it(monkeypatch):
    monkeypatch.delattr(torch.jit, "script", raising=False)
    assert not hasattr(torch.jit, "script")

    ensure_torch_jit_script()

    from torch.jit._script import script

    assert torch.jit.script is script


def test_keeps_an_existing_alias(monkeypatch):
    existing = object()
    monkeypatch.setattr(torch.jit, "script", existing, raising=False)

    ensure_torch_jit_script()

    assert torch.jit.script is existing


def test_alias_is_present_during_the_test_session():
    # tests/conftest.py restores it in pytest_configure, before collection imports
    # test modules that pull in megatron.core (whose jit.py calls torch.jit.script).
    assert callable(getattr(torch.jit, "script", None))


def _report_torch_jit_script(queue):
    import torch.jit

    queue.put(callable(getattr(torch.jit, "script", None)))


def test_alias_is_present_in_spawned_workers():
    # Spawned workers (torch.multiprocessing.spawn, MultiProcessTestCase) never run
    # tests/conftest.py; tests/__init__.py restores the alias when they re-import
    # their test module.
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_report_torch_jit_script, args=(queue,))
    proc.start()
    try:
        assert queue.get(timeout=300) is True
    finally:
        proc.join(timeout=60)
    assert proc.exitcode == 0
