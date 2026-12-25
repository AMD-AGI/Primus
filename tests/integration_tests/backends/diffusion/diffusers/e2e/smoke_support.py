###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Support for the end-to-end smokes: tiny model directories and the smoke configs of
``examples/diffusion/configs/smoke/`` run through ``DiffusersTrainer``.

``python -m tests.integration_tests.backends.diffusion.diffusers.e2e.smoke_support <wan|qwen_image> <dir>`` writes the
tiny model directory a smoke config's ``TINY_MODEL_DIR`` points at (Flux needs none: its config is a random-init
``arch``).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

ROOT = Path(__file__).resolve().parents[6]
CONFIGS = ROOT / "examples/diffusion/configs/smoke"
PRESETS = ROOT / "primus/configs/models/diffusion"
KINDS = ("wan", "qwen_image", "flux")
STEPS, SAVE_AT = 20, 10


def _load(path: Path, values: Mapping[str, str]) -> Dict[str, Any]:
    """YAML with ``${VAR:default}`` resolved from ``values`` (else the default): the Primus runtime's interpolation,
    without the runtime."""
    text = re.sub(
        r"\$\{([A-Za-z_0-9]+):([^}]*)\}", lambda m: str(values.get(m.group(1), m.group(2))), path.read_text()
    )
    return yaml.safe_load(text)


def config_params(path: Path, workdir: Path, steps: int = STEPS) -> Dict[str, Any]:
    """The ``DiffusersArgBuilder`` params of a diffusers YAML config (the ``${VAR:default}`` ones: ``TINY_MODEL_DIR``,
    ``OUTPUT_DIR``, ``MAX_STEPS``): the model preset plus the module overrides (the same plain merge ``test_args.py``
    uses), with the model directory and the output directory under ``workdir``.
    """
    values = {
        "TINY_MODEL_DIR": str(workdir / "model"),
        "OUTPUT_DIR": str(workdir / "out"),
        "MAX_STEPS": str(steps),
    }
    cfg = _load(path, values)
    mod = cfg["modules"]["pre_trainer"]
    params = {**_load(PRESETS / mod["model"], {}), **(mod.get("overrides") or {})}
    params["stage"] = "pretrain"
    return params


def env_block(path: Path) -> Dict[str, str]:
    """The ``env`` block of a config: settings the Primus runtime puts into a launched run's environment before any
    device call. A run that skips the runtime (the tests) must have them in the process environment from its start, so
    the launcher of a worker process passes them (importing torch first would read the Inductor ones too early).
    """
    return {str(k): str(v) for k, v in (yaml.safe_load(path.read_text()).get("env") or {}).items()}


def smoke_params(kind: str, workdir: Path, steps: int = STEPS) -> Dict[str, Any]:
    """The params of ``tiny_<kind>_diffusers-smoke.yaml`` (see :func:`config_params`)."""
    return config_params(CONFIGS / f"tiny_{kind}_diffusers-smoke.yaml", workdir, steps)


def write_tiny_model(kind: str, path: Path) -> None:
    """A tiny random-init diffusers-format model directory (the real Primus class, tiny config)."""
    import torch

    from primus.backends.diffusion.diffusers.models.qwen_image.model import (
        PrimusQwenImageTransformer,
    )
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    torch.manual_seed(0)
    if kind == "wan":
        PrimusWanTransformer(**tm.WAN_CONFIG).save_pretrained(path)
    elif kind == "qwen_image":
        PrimusQwenImageTransformer(**tm.QWEN_CONFIG).save_pretrained(path)
    else:
        raise ValueError(f"no model directory for {kind!r} (Flux is random-init from the config)")


def run_params(params: Dict[str, Any]) -> Dict[int, Dict[str, float]]:
    """Train ``params`` (see :func:`config_params`) through ``DiffusersTrainer`` and return ``{step: metrics}`` of the
    steps this run executed (``loss`` and ``grad_norm``; the sync-free loop reports ``grad_norm`` one step late).
    Device: CUDA when available (the trainer decides), else CPU. Under ``torchrun`` every rank calls this; the
    rank-local metrics are returned.
    """
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    options.reset_for_tests()
    builder = DiffusersArgBuilder()
    builder.update(params)
    t = DiffusersTrainer.__new__(
        DiffusersTrainer
    )  # skip the Primus runtime constructor (as the unit tests do)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    try:
        t.setup()
        t.init()
        t.train()
        return {s: {k: float(v) for k, v in m.items()} for s, m in zip(t.loop.history_steps, t.loop.history)}
    finally:
        options.reset_for_tests()


def run_smoke_metrics(
    kind: str, workdir: Path, steps: int = STEPS, resume: bool = True
) -> Dict[int, Dict[str, float]]:
    """Run the smoke config for ``steps`` steps in ``workdir`` (resuming a checkpoint found there) and return
    ``{step: metrics}`` of the steps this run executed."""
    if kind != "flux" and not (workdir / "model").exists():
        write_tiny_model(kind, workdir / "model")
    params = smoke_params(kind, workdir, steps)
    params.setdefault("checkpoint", {})["resume"] = resume
    return run_params(params)


def run_smoke(kind: str, workdir: Path, steps: int = STEPS, resume: bool = True) -> Dict[int, float]:
    """:func:`run_smoke_metrics` reduced to ``{step: loss}``."""
    return {s: m["loss"] for s, m in run_smoke_metrics(kind, workdir, steps, resume).items()}


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs)


def first_last_means(losses: Mapping[int, float], k: int = 5) -> tuple:
    steps = sorted(losses)
    return mean([losses[s] for s in steps[:k]]), mean([losses[s] for s in steps[-k:]])


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] not in ("wan", "qwen_image"):
        print(__doc__)
        return 2
    write_tiny_model(argv[0], Path(argv[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
