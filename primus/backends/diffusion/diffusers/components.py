###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Discovery of components that register themselves with the trainer.

A package under ``diffusers/`` joins the trainer by providing a module named ``register`` that registers its
build hooks, state providers, step callbacks or data sources at import time. ``load_all`` imports each
one, so adding attention, quantization, wrapping, resilience or data support never edits the trainer.

Strict loading: an import failure of a component raises ``ImportError`` with the package name. A silently
skipped ``distributed`` would train unsynchronised replicas whose logged loss still looks healthy, and a skipped
``resilience`` or ``metrics`` would drop checkpoint/watchdog/MFU support without a trace. Every component package
is core. A package may be non-strict only by being listed in ``OPTIONAL_PACKAGES`` (a component that needs an
extra such as Turbo and has a fallback); none is today. ``strict=True`` also raises for those (CI import check).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import pkgutil
from typing import List

import primus.backends.diffusion.diffusers as _hf

_LOG = logging.getLogger(__name__)

#: The component packages that must always load: ``load_all`` raises if one fails to import.
CORE_PACKAGES = frozenset(
    {
        "attention",
        "compile",
        "data",
        "distributed",
        "export",
        "generate",
        "metrics",
        "mlperf",
        "objectives",
        "quantization",
        "resilience",
        "samplers",
    }
)
#: Component packages whose import failure is only a warning (declared optional, e.g. needs an extra). Empty today.
OPTIONAL_PACKAGES: frozenset = frozenset()


def _hook_names():
    from primus.backends.diffusion.diffusers.protocols import extension_points

    return {h.name for h in extension_points.model_build_hooks}


def _callback_kinds():
    from primus.backends.diffusion.diffusers.protocols import extension_points

    return {type(c).__name__ for c in extension_points.step_callbacks}


def _providers():
    from primus.backends.diffusion.diffusers.protocols import extension_points

    return set(extension_points.state_providers)


def _sources():
    from primus.backends.diffusion.diffusers.trainer import data_source

    return set(data_source._SOURCES)


def _objectives():
    from primus.backends.diffusion.diffusers.objectives import factory

    return set(factory._OBJECTIVES)


def _samplers():
    from primus.backends.diffusion.diffusers.samplers import factory

    return set(factory._SAMPLERS)


def _guards():
    from primus.backends.diffusion.diffusers.protocols import extension_points

    return {type(g).__name__ for g in extension_points.step_guards}


def _export_options():
    from primus.backends.diffusion.diffusers import options

    return set(options.snapshot_declarations().get("primus_diffusion_export", ()))


#: What each core package must have registered once its ``register`` module ran: ``package -> [(what, lookup, names)]``.
#: A register module that imports but registers nothing (an edit that dropped a call) is as bad as a missing one.
REQUIRES = {
    "attention": [("model build hooks", _hook_names, {"attention", "context_parallel"})],
    "compile": [("model build hook", _hook_names, {"compile"})],
    "distributed": [
        ("model build hooks", _hook_names, {"activation_checkpointing", "ddp", "fsdp", "projection_fusion"})
    ],
    "quantization": [
        ("model build hook", _hook_names, {"quantization"}),
        ("state provider", _providers, {"precision"}),
        ("step callback", _callback_kinds, {"FpropSwitchSchedule"}),
    ],
    "resilience": [
        ("step callback", _callback_kinds, {"ResilienceCallback"}),
        ("step guard", _guards, {"_SpikeGuardAdapter"}),
    ],
    "metrics": [("step callback", _callback_kinds, {"MetricsCallback"})],
    "mlperf": [
        ("step callback", _callback_kinds, {"MLPerfCallback"}),
        ("step guard", _guards, {"MLPerfStopGuard"}),
    ],
    "data": [("data sources", _sources, {"latents", "online"})],
    "objectives": [("objective", _objectives, {"dpo"})],
    "samplers": [("sampler", _samplers, {"flow_match"})],
    "export": [("options", _export_options, {"dtype"})],
    "generate": [("step callback", _callback_kinds, {"ValidationSampler"})],
}


def _check_registrations(loaded: List[str]) -> None:
    for package in sorted(CORE_PACKAGES & set(loaded)):
        for what, lookup, expected in REQUIRES.get(package, ()):
            missing = expected - lookup()
            if missing:
                raise ImportError(
                    f"core component package {package!r} imported but did not register its {what}: "
                    f"{sorted(missing)} missing"
                )


def load_all(strict: bool = False) -> List[str]:
    loaded: List[str] = []
    for info in pkgutil.iter_modules(_hf.__path__):
        if not info.ispkg or info.name in ("models",):
            continue
        name = f"{_hf.__name__}.{info.name}.register"
        kind = "core component" if info.name in CORE_PACKAGES else "component"
        try:
            spec = importlib.util.find_spec(name)  # may import the package: a broken __init__ fails here
        except ImportError as exc:
            spec, error = None, exc
        else:
            error = None
            if spec is not None:
                try:
                    importlib.import_module(name)
                    loaded.append(info.name)
                    continue
                except ImportError as exc:
                    error = exc
        if spec is None and error is None:  # no register module
            if info.name in CORE_PACKAGES:
                raise ImportError(f"{kind} package {info.name!r} has no register module ({name})")
            continue
        if strict or info.name not in OPTIONAL_PACKAGES:
            raise ImportError(
                f"{kind} package {info.name!r} failed to import ({error}); refusing to continue without it "
                f"(it provides hooks the run depends on, e.g. FSDP wrapping, checkpointing or metrics)",
                name=getattr(error, "name", None),
            ) from error
        _LOG.warning("diffusers-path component %r not loaded: %s", info.name, error)
    absent = CORE_PACKAGES - set(loaded)
    if absent:
        raise ImportError(
            f"core component package(s) {sorted(absent)} not found under {_hf.__name__} "
            "(missing or renamed directory); refusing to continue without them"
        )
    _check_registrations(loaded)
    return loaded
