###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Helpers shared by the FLUX.2 and Mochi model tests (CPU, tiny): a train run through the real trainer, a fake-backend
precision swap, and a gradient check."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization.hook import (  # noqa: E402
    apply_precision,
)
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    DiffusersTrainer,
    data_source,
    register_data_source,
)


class FakeLinear(nn.Linear):
    """Stands in for a Turbo linear: same math, plus a call counter."""

    calls = 0

    def forward(self, x):
        FakeLinear.calls += 1
        return super().forward(x)


class FakeBackend:
    def check(self, p):
        pass

    def fp8(self, p):
        def convert(lin):
            lin.__class__ = FakeLinear

        return convert


def linears(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}


def fp8_swap(model, declare_fp8=True):
    """Swap the filtered linears with the fake backend; return ``(swapped names, report)``. By default the instance
    declares ``fp8`` here, which Mochi-1 does not declare (its loss check failed), to exercise the filter selection;
    ``declare_fp8=False`` keeps the model's own capabilities (FLUX.2 declares ``fp8``, Mochi-1 is then refused).
    """
    import dataclasses

    from primus.backends.diffusion.diffusers import options

    if declare_fp8:
        model.capabilities = dataclasses.replace(type(model).capabilities, fp8=True)

    options.load({"primus_diffusion_precision": {"linear": "fp8"}})
    try:
        report = apply_precision(model, prec.Precision.from_options(), FakeBackend())
    finally:
        options.reset_for_tests()  # loaded values are process-wide: later tests must not see fp8
    return {n for n, m in linears(model).items() if isinstance(m, FakeLinear)}, report


def run_trainer(tmp_path, model_name, model, raw_batch, steps=30, lr=3e-3, extra=None, synthetic=None):
    """Train ``model`` (saved to a diffusers directory first) for ``steps`` steps through ``DiffusersTrainer``. By default
    on a two-batch toy source built by the model's own adapter; with ``synthetic`` (a ``primus_diffusion_data.synthetic``
    mapping) on the real in-tree ``synthetic_latents`` source, so the batch layout of the data plumbing is exercised.
    Returns ``(losses, trainer, output_dir)``."""
    model.save_pretrained(tmp_path / "model")
    adapter = model.conditioning_adapter()

    def factory(model=None, config=None, **_kw):
        return CallableSource(
            lambda i: dict(zip(("latents", "conditioning"), adapter.adapt(raw_batch(i % 2))))
        )

    components.load_all()  # the real sources register once; the snapshot below must include them
    saved = dict(data_source._SOURCES)
    if synthetic is None:
        register_data_source("tiny-breadth", factory)
    try:
        params = {
            "model": {
                "name": model_name,
                "impl": "diffusers",
                "config": {"load_from_pretrained_path": str(tmp_path / "model")},
            },
            "training": {"steps": steps, "output_dir": str(tmp_path / "out"), "save_steps": steps},
            "data": {"source": "tiny-breadth" if synthetic is None else "synthetic_latents"},
            "optimizer": {"lr": lr},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
        }
        if synthetic is not None:
            params["primus_diffusion_data"] = {"batch_size": 2, "synthetic": dict(synthetic)}
        params.update(extra or {})
        b = DiffusersArgBuilder()
        b.update(params)
        t = DiffusersTrainer.__new__(DiffusersTrainer)
        t.backend_args, t.loop, t.engine = b.finalize(), None, None
        t.setup()
        t.init()
        t.train()
    finally:
        data_source._SOURCES.clear()
        data_source._SOURCES.update(saved)
    losses = [h["loss"] if isinstance(h, dict) else h for h in t.loop.history]
    return losses, t, tmp_path / "out"


def assert_grads_finite(model, x, t, cond, skip=(), guidance=None):
    """One forward/backward through ``predict``: loss finite, every parameter has a finite gradient (names starting
    with a ``skip`` prefix are expected to get none)."""
    model.train()
    model.zero_grad()
    out = model.predict(x, t, cond, guidance=guidance)
    loss = out.float().pow(2).mean()
    assert torch.isfinite(loss)
    loss.backward()
    missing = []
    for n, p in model.named_parameters():
        if n.startswith(tuple(skip)):
            continue
        if p.grad is None:
            missing.append(n)
        else:
            assert torch.isfinite(p.grad).all(), n
    assert not missing, f"no gradient: {missing}"
