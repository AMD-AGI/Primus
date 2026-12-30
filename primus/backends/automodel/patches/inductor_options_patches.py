###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Turn on Inductor options from ``primus_perf`` keys, before any model is compiled.

Two Inductor options were reachable only through ``TORCHINDUCTOR_*`` environment variables, and some
PyTorch builds read no variable for ``combo_kernels`` at all. The Megatron backend sets them from
``torch_compile`` keys named after the options. Here they become ``primus_perf`` keys named ``inductor_``
followed by the option's name, both false by default:

- ``primus_perf.inductor_combo_kernels``: launch independent kernels of a compiled graph (small
  reductions, casts, copies) as one combined kernel. Not bit-identical to separate kernels: a combined
  reduction can use a different block size and so a different summation order.
- ``primus_perf.inductor_coordinate_descent_tuning``: tune each generated Triton kernel's launch
  parameters by coordinate descent. Faster kernels, longer compile.

A key set to true turns ``torch._inductor.config.<option>`` on; every rank then logs one line,
``[PrimusInductorOptions] on: <names>``. A key left false does not touch the option, so PyTorch's own
setting (its default, or one set from the environment) stays as it was, and with both keys false the
patch is skipped and nothing changes. The Megatron backend's ``torch_compile`` keys do the same.

The patch is model-agnostic. It runs in ``before_train``, before the trainer builds the AutoModel recipe,
whose setup builds, parallelizes and compiles the model, so the options are in place before anything is
compiled. Inductor's config is process-wide: an option turned on here also applies to anything else
compiled in the process, such as a compiled optimizer step.
"""

from primus.backends.automodel import options
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_all

# Inductor options that a primus_perf.inductor_<option> key turns on, in the order the log line names them,
# with their keys. The keys are written out in full, so that the settings test, which finds the keys the
# code reads by their string literals, sees each one read and declared.
KEYS = {
    "combo_kernels": "primus_perf.inductor_combo_kernels",
    "coordinate_descent_tuning": "primus_perf.inductor_coordinate_descent_tuning",
}
INDUCTOR_OPTIONS = tuple(KEYS)
LOG_PREFIX = "[PrimusInductorOptions]"

options.declare("primus_perf", "inductor_combo_kernels", "inductor_coordinate_descent_tuning")


def requested() -> list:
    """The Inductor options whose key is true. Raises on a value that is neither true nor false."""
    return [name for name in INDUCTOR_OPTIONS if options.flag(KEYS[name])]


def _inductor_config():
    import torch._inductor.config as inductor_config

    return inductor_config


def apply_inductor_options() -> list:
    """Turn on the requested Inductor options and log them; return their names.

    With no key true this returns at once, without importing Inductor or logging.
    """
    names = requested()
    if not names:
        return []
    inductor_config = _inductor_config()
    for name in names:
        setattr(inductor_config, name, True)
    log_rank_all(f"{LOG_PREFIX} on: {', '.join(names)}")
    return names


def _enabled(ctx: PatchContext) -> bool:
    return bool(requested())


@register_patch(
    "automodel.inductor_options",
    backend="automodel",
    phase="before_train",
    description="Turn on Inductor options before compiling (primus_perf.inductor_*)",
    condition=_enabled,
    priority=10,
)
def apply(ctx: PatchContext) -> None:
    apply_inductor_options()
