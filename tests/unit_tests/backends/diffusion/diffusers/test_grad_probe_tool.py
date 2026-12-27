###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Import / argparse smoke of the TP gradient-probe launcher (``tools/diffusion/train_with_grad_probe.py``, a
diagnostic outside the product package). It is not run in CI (a real run needs GPUs)."""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

TOOLS = pathlib.Path(__file__).resolve().parents[5] / "tools" / "diffusion"


def test_grad_probe_module_imports_and_exposes_install():
    spec = importlib.util.spec_from_file_location("grad_probe_tool", TOOLS / "grad_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.install) and callable(mod.grad_probe_config)


def test_launcher_help_runs_without_training():
    out = subprocess.run(
        [sys.executable, str(TOOLS / "train_with_grad_probe.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(TOOLS.parents[1]),
    )
    assert out.returncode == 0, out.stderr[-800:]
    assert "usage" in out.stdout.lower()


def test_install_before_options_load_enables_probe_at_train_begin(monkeypatch):
    """The launcher installs the probe at import time, before the YAML is loaded: the options must be read in on_train_begin."""
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers import options

    spec = importlib.util.spec_from_file_location("grad_probe_tool_lazy", TOOLS / "grad_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    registered = []
    monkeypatch.setattr(mod, "register_step_callback", registered.append)
    mod.install()  # options not loaded yet
    (cb,) = registered
    assert not cb.enabled

    options.load(
        {
            "primus_diffusion_metrics": {
                "grad_probe_params": ["blocks.0.ffn.net.2.weight"],
                "grad_probe_input_modules": ["blocks.0.ffn"],
                "grad_probe_step": 3,
            }
        }
    )
    import torch

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.blocks[0].ffn = torch.nn.Linear(2, 2)

    engine = SimpleNamespace(module=M(), grad_probe=None, global_step=0)
    cb.on_train_begin(SimpleNamespace(engine=engine, output_dir="/tmp/grad_probe_test_unused"))
    assert cb.enabled
    assert cb.params == ("blocks.0.ffn.net.2.weight",)
    assert cb.input_modules == ("blocks.0.ffn",)
    assert cb.step == 3
    assert engine.grad_probe is not None
    cb.on_train_end(None)
    options.reset_for_tests()


def test_the_probe_step_counts_skipped_steps_like_the_loop(monkeypatch):
    """The loop numbers a step ``global_step + skipped_steps + 1``; after a non-finite skip the hooks must still fire on
    the step ``on_step_end`` reports, not one later."""
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("grad_probe_tool_skip", TOOLS / "grad_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cb = mod.GradProbeCallback(params=("w",), step=2)
    cb._engine = SimpleNamespace(
        global_step=0, skipped_steps=1, grad_probe=None
    )  # loop step 2: step 1 was skipped
    assert cb._active()
    cb._engine.skipped_steps = 0
    assert not cb._active()  # loop step 1
