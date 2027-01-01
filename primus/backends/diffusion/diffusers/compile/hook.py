###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` of each wrap unit, as a model-build hook that runs after FSDP.

Order convention (``protocols.ExtensionPoints``): attention 100 < quantization 200 < LoRA 250 < context parallelism
260 < compile prepare 290 < activation checkpointing 300 < FSDP wrapping 400 < compile 500.

``prepare_for_compile()`` runs twice: first by the ``compile_prepare`` hook (order 290, before activation
checkpointing and FSDP change the block classes, so it can swap them) and again at 500 from ``apply_compile``, where
it only verifies (a model that cannot be prepared raises).

Native (``trainers/fsdp2.py``) compiles the blocks in place with ``block.compile(...)`` before ``fully_shard``; here
the hook runs after it and does the same call. ``nn.Module.compile`` compiles the module's ``_call_impl`` and reads
its hooks at call time, so the order makes no difference to the result: FSDP's pre/post-forward hooks are part of
that call, and dynamo does not trace them (``skip_fsdp_hooks``), so they run eagerly. A checkpoint-wrapped unit is
compiled inside its wrapper (native compiles the wrapper): same maths, a different graph.

Recompile budget: ``nn.Module.compile`` makes each block class its own compile unit (one code object per class: a Flux
model has two, the double block and the single block), and every code object has its own cache of
``torch._dynamo.config.recompile_limit`` (default 8) entries. The budget is therefore per block class, not shared
across them. Each distinct input shape, stride layout and grad mode (train / eval) is one entry. What happens at the
limit depends on ``fullgraph``: with ``fullgraph=True`` (the default) hitting it always raises
(``FailOnRecompileLimitHit``, "Hard failure due to fullgraph=True"); only with ``fullgraph=False`` does dynamo fall back
to eager silently. The hook warns once at build; watch ``TORCH_LOGS=recompiles`` for the entries. A model can implement
``prepare_for_compile()`` (called before compiling) to keep its block inputs shape- and stride-stable: Flux's single
blocks return slices of a joint tensor, which would otherwise be a second entry per mode (see ``models/flux/model.py``).
"""

from __future__ import annotations

import logging
import types
from typing import Any, List

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.compile.config import (
    SECTION,
    CompileConfig,
    check_context_parallel,
    moe_fullgraph_error,
)

COMPILE_PREPARE_HOOK_ORDER = 290
COMPILE_HOOK_ORDER = 500

_LOG = logging.getLogger(__name__)

_RECOMPILE_NOTE = (
    "[compile] each compiled block class (a Flux model has two: double and single) has its own cache of 8 entries "
    "(dynamo's recompile limit); every distinct input shape, stride layout and grad mode (train / eval) is one entry. "
    "Reaching the limit raises with fullgraph=True and silently runs the block eagerly with fullgraph=False. Check "
    "TORCH_LOGS=recompiles; keep shapes static (MLPerf warm-up with the real shapes, no compile after the timed run "
    "starts)."
)
_warned = False


def _warn_recompile_budget_once() -> None:
    global _warned
    if not _warned:
        _warned = True
        _LOG.warning(_RECOMPILE_NOTE)


def compile_units(model: Any) -> List[Any]:
    """The modules to compile: the model's ``fsdp_wrap_units()`` (after wrapping these are the FSDP modules or the
    checkpoint wrappers), each looked through a checkpoint wrapper to the block itself."""
    return [getattr(u, "_checkpoint_wrapped_module", u) for u in model.fsdp_wrap_units()]


def _compile_forward_only(model: Any) -> bool:
    """True when the units are compiled through ``forward`` rather than ``nn.Module.compile``: only for a model the
    ``zero1_flat`` build hook attached its flat-bucket manager to (see ``apply_compile``). The attached manager decides,
    not the option: a single-process run with ``sharding: zero1_flat`` has no manager and no hook to keep out of the
    traced region."""
    from primus.backends.diffusion.diffusers.distributed.flat_buckets import flat_of

    return flat_of(model) is not None


def moe_layers(model: Any) -> List[Any]:
    """The mixture-of-experts layers of the model (its ``ep_plan()``, token-choice layers included); empty for a model without one."""
    plan = getattr(model, "ep_plan", None)
    return list(plan() or ()) if callable(plan) else []


def run_eagerly(layer: Any) -> None:
    """Make ``layer``'s forward a deliberate graph break of the compiled block around it: ``torch.compiler.disable`` on the layer's class
    function, set on the instance as a bound method (a ``deepcopy`` of the layer rebinds it to the copy). The layer's router, dispatch,
    experts and combine then run eagerly and no routing value (the expert token counts are read on the host) enters a compiled graph; the
    block's compiled parts see the layer's ``[B, S, D]`` output only. Idempotent."""
    if getattr(layer.forward, "_primus_run_eagerly", False):
        return
    disabled = torch.compiler.disable(type(layer).forward)
    disabled._primus_run_eagerly = True
    layer.forward = types.MethodType(disabled, layer)


#: the first line of the graph-break reason dynamo counts for a function wrapped by ``torch.compiler.disable``: the deliberate break of a
#: MoE layer run eagerly (:func:`run_eagerly`)
DELIBERATE_BREAK = "Skip calling `torch.compiler.disable()`d function"


def unexpected_graph_breaks() -> List[str]:
    """The first lines of the graph-break reasons dynamo has counted in this process other than the deliberate break of a MoE layer run
    eagerly. A MoE model compiles with ``fullgraph: false`` for every block, so a new break anywhere (an attention part, the dense block)
    would otherwise run part of a compiled block eagerly without a word. A break of another ``torch.compiler.disable``d function counts
    as the deliberate one (same first line)."""
    from torch._dynamo.utils import counters

    reasons = {str(key).split("\n", 1)[0] for key in counters["graph_break"]}
    reasons.discard(DELIBERATE_BREAK)
    return sorted(reasons)


def warn_unexpected_graph_breaks() -> List[str]:
    """Log one warning (the caller decides which rank and when: once, after the first compiled step) when
    :func:`unexpected_graph_breaks` is not empty; returns the reasons."""
    reasons = unexpected_graph_breaks()
    if reasons:
        _LOG.warning(
            "[compile] graph break(s) other than a MoE layer run eagerly: %s. Part of a compiled block runs eagerly and the graph is split "
            "(more cache entries); find the cause with TORCH_LOGS=graph_breaks.",
            "; ".join(reasons),
        )
    return reasons


def apply_compile(model: Any, cfg: CompileConfig, lora: bool = False) -> Any:
    """``lora``: the model has LoRA that the options do not say (an engine built directly with ``EngineConfig(lora=...)``)."""
    import torch

    from primus.backends.diffusion.diffusers.distributed import selective_ac

    # a keep key with LoRA needs Inductor options that keep a kept output intact (the logged kwargs show them); the user's
    # ``options`` (``cfg.compile_kwargs()``) are the caller's: the helper only fills in what the caller left unset
    kwargs = selective_ac.kept_output_compile_kwargs(cfg.compile_kwargs(), lora=lora, warn=True)
    layers = moe_layers(model)
    if layers:
        # a MoE block has one deliberate graph break, at its MoE layer: the block compiles with ``fullgraph=False``
        if options.explicit(f"{SECTION}.fullgraph") and cfg.fullgraph:
            raise ValueError(moe_fullgraph_error())
        kwargs["fullgraph"] = False
    _warn_recompile_budget_once()
    if not hasattr(model, "fsdp_wrap_units"):
        raise ValueError("primus_diffusion_compile.enable is set but the model has no fsdp_wrap_units()")
    prepare = getattr(model, "prepare_for_compile", None)
    if prepare is not None:
        prepare()  # model-specific input stabilisation (e.g. Flux single blocks: contiguous outputs)
    for layer in layers:
        run_eagerly(layer)
    n = 0
    forward_only = _compile_forward_only(model)
    for unit in compile_units(model):
        if forward_only:
            # ``sharding: zero1_flat``: the all-gather wait is a forward-pre-hook on the unit, which ``nn.Module.compile``
            # (it compiles ``_call_impl``, hooks included) would put inside the traced region. Compiling ``forward``
            # leaves the hooks eager and the graph the same.
            unit.forward = torch.compile(unit.forward, **kwargs)
        else:
            unit.compile(**kwargs)
        n += 1
    if n == 0:
        raise ValueError("primus_diffusion_compile.enable is set but the model has no fsdp_wrap_units()")
    _LOG.info(
        "[compile] compiled %d wrap units (strategy=%s, %s)%s",
        n,
        cfg.strategy,
        kwargs,
        f"; {len(layers)} MoE layers run eagerly (one graph break each)" if layers else "",
    )
    return model


class CompileBuildHook:
    name = "compile"
    order = COMPILE_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return CompileConfig.from_options().enable  # also validates the section

    def apply(self, model: Any, config: Any) -> Any:
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        pmesh = get_parallel_mesh()
        check_context_parallel(pmesh.dims.cp if pmesh is not None else 1)
        if not options.explicit("primus_diffusion_compile.enable") and not (
            hasattr(model, "fsdp_wrap_units") and compile_units(model)
        ):
            # enabled by the perf policy, not by the user: a model without wrap units runs eagerly (logged)
            _LOG.warning("perf policy: compile left off: the model has no fsdp_wrap_units()")
            return model
        lora = (getattr(getattr(config, "lora", None), "rank", 0) or 0) > 0  # the engine's own LoRA setting
        return apply_compile(model, CompileConfig.from_options(), lora=lora)


class CompilePrepareBuildHook:
    """Runs the model's ``prepare_for_compile()`` before activation checkpointing (300) and FSDP (400) wrap the blocks.
    Applies exactly when the compile hook does (the model has ``prepare_for_compile``)."""

    name = "compile_prepare"
    order = COMPILE_PREPARE_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        if getattr(model, "prepare_for_compile", None) is None or not CompileConfig.from_options().enable:
            return False
        # enabled by the perf policy, not by the user: a model without wrap units is left eager by the compile hook
        return options.explicit("primus_diffusion_compile.enable") or bool(
            hasattr(model, "fsdp_wrap_units") and compile_units(model)
        )

    def apply(self, model: Any, config: Any) -> Any:
        model.prepare_for_compile()
        return model
