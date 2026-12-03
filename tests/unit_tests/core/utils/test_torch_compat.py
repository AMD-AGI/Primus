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
