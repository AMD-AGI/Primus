###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Primus Turbo MegaMoE compiled-launch patch.

The MegaMoE dispatch prologue (``_compiled_dispatch_prologue``) is a ``flyc.jit`` launcher behind
Primus-Turbo's EP-safe ``Autotuner``. On a cache hit that autotuner runs the chosen config through a
plain ``@jit`` call, and flydsl (0.5.x) traces the whole launcher in Python on every such call
before it looks up any compiled artifact. The prologue unrolls ``grid_blocks x 3`` loads per expert
inside its loops, so one trace costs ~0.35 s of host time. It runs once per MoE layer per
micro-batch: at 1 GPU, mbs 8, gbs 2048 that is 48 x 256 traces per forward pass and the GPU sits
at ~1% busy.

This patch keeps a ``CompiledFunction`` per (launcher, config, tensor signature, Constexpr values)
on the autotuner and launches through it, the way flydsl's own autotuner times candidates and the
way Turbo's attention launchers (``flash_attn_utils._run_compiled``) already do. The key includes
each tensor's dtype, shape, strides, and contiguity so a differently-strided input is not reused.

Only the launchers named in ``PRIMUS_MEGA_MOE_COMPILED_LAUNCH`` (comma-separated function names)
take this path. Default is off; ``PRIMUS_MEGA_MOE_COMPILED_LAUNCH=1`` (or
``_compiled_dispatch_prologue``) enables the dispatch-prologue launcher. Launchers with
``reset_to_zero`` keep the original path.
"""

import inspect
import os

from primus.backends.megatron.patches.turbo.mega_moe_patches import (
    _is_turbo_mega_moe_can_patch,
)
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.gpu_arch import is_gfx1250
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_DEFAULT_LAUNCHERS = "_compiled_dispatch_prologue"


def _enabled_launchers():
    # Opt-in: unset / 0 / false leaves MegaMoE launches on Turbo's autotuner path.
    value = os.environ.get("PRIMUS_MEGA_MOE_COMPILED_LAUNCH", "0").strip()
    if value in ("", "0", "false", "False", "off"):
        return frozenset()
    if value in ("1", "true", "True", "on"):
        value = _DEFAULT_LAUNCHERS
    return frozenset(name.strip() for name in value.split(",") if name.strip())


def _is_compiled_launch_enabled(ctx: PatchContext) -> bool:
    return is_gfx1250() and bool(_enabled_launchers()) and _is_turbo_mega_moe_can_patch(ctx)


@register_patch(
    "megatron.turbo.mega_moe_compiled_launch",
    backend="megatron",
    phase="before_train",
    description="Launch MegaMoE autotuned flydsl kernels through a cached CompiledFunction (no per-call retrace)",
    condition=_is_compiled_launch_enabled,
)
def patch_mega_moe_compiled_launch(ctx: PatchContext):
    try:
        import torch
        from flydsl.compiler import jit_function as flyc_jit
        from flydsl.compiler.kernel_function import CompilationContext
        from flydsl.expr.typing import Constexpr
        from primus_turbo.flydsl.mega import tune_utils
    except ImportError as exc:
        warning_rank_0(f"[Patch:megatron.turbo.mega_moe_compiled_launch] skipped: {exc}")
        return

    autotuner_cls = tune_utils.Autotuner
    if getattr(autotuner_cls, "_primus_compiled_launch", False):
        return

    launchers = _enabled_launchers()
    original_run_config = autotuner_cls._run_config
    constexpr_pos = {}

    def _launcher_name(fn):
        func = getattr(fn, "func", None)
        return getattr(func, "__name__", None)

    def _constexpr_positions(fn):
        pos = constexpr_pos.get(fn)
        if pos is None:
            params = inspect.signature(fn.func).parameters.values()
            pos = constexpr_pos[fn] = frozenset(
                i
                for i, p in enumerate(params)
                if isinstance(p.annotation, type) and issubclass(p.annotation, Constexpr)
            )
        return pos

    def _launch_key(fn, config, values):
        pos = _constexpr_positions(fn)
        sig = []
        for i, value in enumerate(values):
            if isinstance(value, torch.Tensor):
                sig.append(
                    (
                        "T",
                        value.dtype,
                        tuple(value.shape),
                        tuple(value.stride()),
                        value.is_contiguous(),
                        value.device,
                    )
                )
            elif i in pos:
                sig.append(("C", value))
            else:
                # runtime scalar / stream: its value is an argument, not code
                sig.append(("R", type(value)))
        return (repr(sorted(config.all_kwargs().items())), tuple(sig))

    def _run_config(self, config, args, kwargs):
        fn = self.fn
        if (
            self.reset_to_zero
            or not isinstance(fn, flyc_jit.JitFunction)
            or _launcher_name(fn) not in launchers
        ):
            return original_run_config(self, config, args, kwargs)

        merged = dict(kwargs)
        merged.update(config.all_kwargs())
        bound = self._signature.bind(*args, **merged)
        bound.apply_defaults()
        values = tuple(bound.arguments.values())

        cache = self.__dict__.get("_primus_compiled")
        if cache is None:
            cache = self.__dict__["_primus_compiled"] = {}
        key = _launch_key(fn, config, values)
        compiled = cache.get(key)
        if compiled is not None:
            return compiled(*values)

        # First launch for this key: compile and launch once, keep the CompiledFunction.
        with CompilationContext.compile_hints(config.compiler_opts() or {}):
            compiled = flyc_jit._compile_impl(fn, *args, **merged)
        if compiled is not None:
            cache[key] = compiled
            log_rank_0(
                "[Patch:megatron.turbo.mega_moe_compiled_launch] cached CompiledFunction for "
                f"{_launcher_name(fn)} ({len(cache)} specialization(s))"
            )
        return None

    autotuner_cls._run_config = _run_config
    autotuner_cls._primus_compiled_launch = True
    log_rank_0(
        "[Patch:megatron.turbo.mega_moe_compiled_launch] Patched primus_turbo.flydsl.mega.tune_utils."
        f"Autotuner._run_config to reuse CompiledFunctions for: {', '.join(sorted(launchers))}"
    )
