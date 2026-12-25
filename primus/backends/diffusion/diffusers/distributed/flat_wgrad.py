###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.flat_fused_wgrad``: the weight gradients of ``zero1_flat`` written where they are reduced.

Without the key every weight gradient is a tensor the backward allocates and the gradient hook then copies into the
parameter's view of the bucket's flat gradient buffer: a copy kernel per weight, the bytes of the whole gradient moved
twice. With it, the weights that Primus-Turbo's ops can write by themselves get ``weight.main_grad`` (their own view of
``grad_buf``) and ``weight.grad_added_to_main_grad = True``; the op stores the gradient into ``main_grad`` as the GEMM's
output (``wgrad_overwrite=True``: beta = 0, the buffer is not cleared first) and hands autograd a cached placeholder,
which the gradient hook drops. The sites:

* every ``Float6Linear`` (``gemm_fp6``, and so the weights Turbo's ``mlp_fp6`` / ``mlp_proj_fp6`` / ``linear_act_fp6`` take: the
  double blocks' feed-forwards, the single blocks' ``proj_mlp`` / ``proj_out_attn`` / ``proj_out_mlp`` or, with ``fused_linear1``,
  ``linear1`` and ``proj_out``, the attention projections);
* every ``MainGradLinear``: the bf16 adaLN modulation linears (``models/flux/main_grad_linear.py``), Turbo's
  ``linear_main_grad``.

The biases stay on the normal path (``bgrad_into_main_grad=False``; a bias gradient is small and goes through
``flat_small_grad_bytes``), as do the weights of every other linear (the embedders, ``proj_out``). The call sites read one
static flag per module (``quantization.wgrad_args.FUSED_WGRAD_FLAG``, set here at build) and pass constant keyword arguments, so
each site compiles once and with the key off the calls are exactly what they were.

What keeps it safe:

* **overwrite, not accumulate**: gradient accumulation (``no_sync``) is refused at setup and again at run time;
* **a store that does not happen is caught**: ``zero_grad`` tells Turbo's ``core.grad_ownership`` which views were left
  uncleared, every op that stores reports it, and ``_launch_ready`` checks before each reduce-scatter that every fused
  view of the bucket was overwritten in this step (``validate_overwritten`` raises instead of reducing stale values);
* a Parameter that two modules (or one module registered twice) reach, a weight that is not a trainable flat parameter,
  an unaligned view, a Turbo without the API, and a CUDA graph around the backward (``compile.mode`` that captures one;
  the hook checks too) are refused;
* a weight that one module uses twice in a step would have the first gradient erased by the store. Turbo cannot see that
  and neither can this module: no Flux module does it.

Import-light: no torch at module level.
"""

from __future__ import annotations

import inspect
import logging
from collections import Counter
from typing import Any, Dict, List, Tuple

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
    KEY_FUSED_WGRAD,
    PARAM_ALIGN,
)

_LOG = logging.getLogger(__name__)

#: the arguments each Turbo op must take (signature probe) and the ``core.grad_ownership`` functions
TURBO_API: Dict[str, Tuple[str, ...]] = {
    "gemm_fp6": ("fuse_bgrad_accum_pattern", "wgrad_overwrite"),
    "mlp_fp6": ("fuse_bgrad_accum_pattern", "wgrad_overwrite", "bgrad_into_main_grad"),
    "mlp_proj_fp6": ("fuse_bgrad_accum_pattern", "wgrad_overwrite", "bgrad_into_main_grad"),
    "linear_main_grad": ("fuse_bgrad_accum_pattern", "wgrad_overwrite"),
}
#: the extra signature check with ``primus_diffusion_flux.fused_linear1`` (read by name: no Flux import otherwise): the producer of the
#: fused first linear, whose one weight takes ``main_grad``
FUSED_LINEAR1_API: Dict[str, Tuple[str, ...]] = {
    "linear_act_fp6": ("fuse_bgrad_accum_pattern", "wgrad_overwrite", "bgrad_into_main_grad"),
}
FUSED_LINEAR1_KEY = "primus_diffusion_flux.fused_linear1"
OWNERSHIP_API = ("begin_step", "note_skipped", "validate_overwritten")
#: ``primus_diffusion_compile.mode`` values that run the compiled blocks in CUDA graphs
CUDA_GRAPH_MODES = ("reduce-overhead", "max-autotune")
#: ``primus_diffusion_compile.backend`` values whose compiled backward calls the ops that mutate ``main_grad`` in place: Inductor
#: reinplaces them, and dynamo alone leaves them alone. AOTAutograd without Inductor (``aot_eager``) functionalizes them: the op then
#: runs on a clone of the buffer view
IN_PLACE_BACKENDS = ("inductor", "eager")


def check_turbo() -> None:
    """Raise ``ValueError`` unless this Primus-Turbo has the ops that write ``main_grad`` and ``core.grad_ownership``: the
    arguments of each are probed by signature, not by version. With ``fused_linear1`` on, ``linear_act_fp6`` is probed too.
    """
    try:
        import primus_turbo.pytorch.ops as ops
    except ImportError as exc:
        raise ValueError(f"{KEY_FUSED_WGRAD}: Primus-Turbo is not importable ({exc})") from exc
    try:
        from primus_turbo.pytorch.core import grad_ownership
    except ImportError:
        grad_ownership = None
    missing: List[str] = []
    wanted_ops = {**TURBO_API, **(FUSED_LINEAR1_API if options.flag(FUSED_LINEAR1_KEY, False) else {})}
    for name, wanted in wanted_ops.items():
        fn = getattr(ops, name, None)
        if fn is None:
            missing.append(f"ops.{name}")
            continue
        try:
            have = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            missing.append(f"ops.{name} (no signature)")
            continue
        absent = [a for a in wanted if a not in have]
        if absent:
            missing.append(f"ops.{name} without {', '.join(absent)}")
    missing += [f"core.grad_ownership.{n}" for n in OWNERSHIP_API if not hasattr(grad_ownership, n)]
    if missing:
        raise ValueError(
            f"{KEY_FUSED_WGRAD}: this Primus-Turbo cannot write weight gradients into main_grad: {'; '.join(missing)}. "
            "It needs the version with the main_grad ops (gemm_fp6 / mlp_fp6 / mlp_proj_fp6 wgrad_overwrite, "
            "linear_main_grad); turn the key off or update Primus-Turbo"
        )


def validate_setup(grad_accum: int) -> None:
    """The refusals of ``flat_fused_wgrad`` that need no model: gradient accumulation (the ops overwrite their buffer),
    a compile mode that runs the blocks in CUDA graphs (a store inside a captured graph is not reported to
    ``core.grad_ownership``), a compile backend that would run the ops on a clone of the buffer, and a Turbo without the API. Called by ``validate_flat`` when the key is on.
    """
    if grad_accum > 1:
        raise ValueError(
            f"{KEY_FUSED_WGRAD}: the fused weight gradients overwrite their buffer, so gradient accumulation is not "
            f"supported (training.gradient_accumulation_steps is {grad_accum}); use 1 or turn the key off"
        )
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    compile_cfg = CompileConfig.from_options()
    if compile_cfg.enable and compile_cfg.mode in CUDA_GRAPH_MODES:
        raise ValueError(
            f"{KEY_FUSED_WGRAD}: primus_diffusion_compile.mode: {compile_cfg.mode} runs the compiled blocks in CUDA "
            "graphs, and Turbo reports its stores to core.grad_ownership only outside a capture; use the default mode "
            "or max-autotune-no-cudagraphs, or turn the key off"
        )
    if compile_cfg.enable and compile_cfg.backend not in IN_PLACE_BACKENDS:
        raise ValueError(
            f"{KEY_FUSED_WGRAD}: primus_diffusion_compile.backend: {compile_cfg.backend} functionalizes the ops that write "
            "main_grad without reinplacing them (they would run on a clone of the buffer view); use inductor (the "
            "default) or turn the key off"
        )
    check_turbo()


def wire_fused_wgrad(base: Any, flat: Any) -> int:
    """Give every fused weight its ``main_grad`` (its view of the bucket's gradient buffer) and the static flags, and tell
    ``flat`` which parameters are fused. ``base`` is the model whose parameters ``flat`` took over. Returns the number of
    fused weights. Raises ``ValueError`` for a model with no site, a site whose weight is not a trainable flat parameter,
    a parameter or module reachable twice, or a view that is not 16-byte aligned."""
    from primus.backends.diffusion.diffusers.quantization.turbo import (
        Float6Linear,
        MainGradLinear,
    )
    from primus.backends.diffusion.diffusers.quantization.wgrad_args import (
        FUSED_WGRAD_FLAG,
    )

    check_turbo()
    info_of = {id(info.param): info for info in flat.params}
    params_seen = Counter(id(p) for _, p in base.named_parameters(remove_duplicate=False))
    modules_seen = Counter(id(m) for _, m in base.named_modules(remove_duplicate=False))
    sites: List[Tuple[str, Any, Any]] = []
    for name, module in base.named_modules():
        if not isinstance(module, (Float6Linear, MainGradLinear)):
            continue
        info = info_of.get(id(module.weight))
        if info is None:
            raise ValueError(
                f"{KEY_FUSED_WGRAD}: {name}.weight is not a trainable flat parameter (frozen, or not floating point); the "
                "fused ops write the gradient of every MXFP6 / adaLN-modulation weight into the flat buffer"
            )
        if params_seen[id(module.weight)] > 1 or modules_seen[id(module)] > 1:
            raise ValueError(
                f"{KEY_FUSED_WGRAD}: {name}.weight is reachable from two modules (or {name} is registered twice); a "
                "fused weight has one owner, since a second use would overwrite the first gradient"
            )
        if info.offset % PARAM_ALIGN or info.view.data_ptr() % 16 or not info.view.is_contiguous():
            raise ValueError(
                f"{KEY_FUSED_WGRAD}: the gradient view of {name}.weight is not aligned ({info.offset} elements into its "
                f"bucket; a multiple of {PARAM_ALIGN} is needed)"
            )
        sites.append((name, module, info))
    if not sites:
        raise ValueError(
            f"{KEY_FUSED_WGRAD}: the model has no weight Turbo can write into main_grad (no MXFP6 linear and no adaLN "
            "modulation linear): it needs primus_diffusion_precision.linear: mxfp6 on the Flux model; remove the key"
        )
    for _name, module, info in sites:
        info.param.main_grad = info.view
        info.param.grad_added_to_main_grad = True  # static: the overwrite is validated every step instead
        setattr(module, FUSED_WGRAD_FLAG, True)
    flat.mark_fused([info for _n, _m, info in sites])
    kinds = Counter(type(m).__name__ for _n, m, _i in sites)
    _LOG.info("[diffusers] flat_fused_wgrad: %s", dict(kinds))
    return len(sites)
