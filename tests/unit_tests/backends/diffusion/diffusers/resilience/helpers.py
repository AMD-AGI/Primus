###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Shared builders for the resilience tests: a tiny-Wan engine and loop on CPU."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def make_batch(i, model="wan"):
    x0, _, cond = (tm.qwen_batch if model == "qwen" else tm.wan_batch)(seed=i % 4)
    return {"latents": x0, "conditioning": cond}


def build_engine(ext=None, lr=3e-3, seed=0, model="wan"):
    """The real Wan (default) or Qwen-Image class (``model="qwen"``) from the tiny config."""
    net = tm.tiny_qwen_image(seed) if model == "qwen" else tm.tiny_wan(seed)
    eng = DiffusersEngine(net, EngineConfig(lr=lr), extension_points=ext or ExtensionPoints())
    eng.initialize()
    return eng


def build_loop(steps, out=None, save_steps=0, ext=None, make=None, seed=7, engine=None, model="wan", **kw):
    ext = ext or ExtensionPoints()
    eng = engine or build_engine(ext, model=model)
    make = make or (lambda i: make_batch(i, model))
    return TrainerLoop(
        eng,
        FlowMatchingObjective(),
        CallableSource(make),
        steps=steps,
        save_steps=save_steps,
        output_dir=str(out) if out else None,
        seed=seed,
        extension_points=ext,
        **kw,
    )


def params(engine):
    return {n: p.detach().clone() for n, p in engine.module.named_parameters()}


def sharded_ext():
    """A fresh ``ExtensionPoints`` carrying the globally registered model-build hooks.

    FSDP is applied by the model-build hook that ``distributed/register.py`` puts on the global
    ``extension_points``; a bare ``ExtensionPoints()`` builds an unsharded engine. Multi-rank workers use this.
    """
    from primus.backends.diffusion.diffusers.protocols import extension_points

    ext = ExtensionPoints()
    for hook in extension_points.model_build_hooks:
        ext.add_model_build_hook(hook)
    return ext
