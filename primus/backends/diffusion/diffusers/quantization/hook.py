###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The quantization model-build hook (order 200: after attention, before LoRA, checkpointing, FSDP).

Applies when ``primus_diffusion_precision.linear`` asks for a precision. The model must declare the
capability for it (``fp8`` for ``fp8``; ``mx`` for ``mxfp8``, ``mxfp6`` and ``mxfp4``, with the format in its ``mx_formats``; a tw_fp8
MXFP4 band also ``fp8``), and ``model.quant_filters()`` says which linears may be swapped.

LoRA (slot 250) runs after this hook and wraps the swapped linears: they are ``nn.Linear`` subclasses,
so PEFT's ``all-linear`` and name-based targets still match, and the adapter's base layer is the
low-precision linear (the LoRA branch itself stays in the compute dtype).
"""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Sequence

from primus.backends.diffusion.diffusers.interface import (
    MX_FORMATS,
    declared_mx_formats,
    has_capability,
)
from primus.backends.diffusion.diffusers.quantization import precision as prec
from primus.backends.diffusion.diffusers.quantization.swap import (
    Chooser,
    SwapReport,
    swap_linears,
)

logger = logging.getLogger(__name__)

QUANTIZATION_HOOK_ORDER = 200


def _aligned(linear, multiple: int) -> bool:
    return linear.in_features % multiple == 0 and linear.out_features % multiple == 0


def _a6w4_chooser(p: prec.Precision, choice, multiple: int) -> Chooser:
    """The chooser of an ``mxfp6`` linear with ``mxfp6_fprop_weight: mxfp4`` (the A6W4 forward). A linear the MXFP6 recipe
    cannot take (not 256-aligned) is kept, as it is there. One the MXFP6 recipe takes but A6W4 cannot (``in_features`` not a
    multiple of 1024) is refused: it would otherwise run A6W6, or stay bf16, inside a run that asks for A6W4.
    """
    in_multiple = p.in_feature_multiple()

    def choose(name, lin):
        if not _aligned(lin, multiple):
            return None
        if lin.in_features % in_multiple:
            raise ValueError(
                f"{prec.SECTION}.mxfp6_fprop_weight=mxfp4: {name} (in_features={lin.in_features}, out_features="
                f"{lin.out_features}) cannot run the A6W4 forward: in_features must be a multiple of {in_multiple}. "
                "Put the linear in another mode with a groups entry, or use mxfp6_fprop_weight: mxfp6"
            )
        return choice

    return choose


def make_chooser(p: prec.Precision, backend: Any, linear_names) -> Chooser:
    """Decide per linear: the mode's low-precision linear if its GEMM shapes are aligned, else keep it."""
    multiple = p.feature_multiple()
    if p.linear in ("fp8", "mxfp8"):
        choice = (p.linear, backend.fp8(p))
        return lambda name, lin: choice if _aligned(lin, multiple) else None

    if p.linear == "mxfp6":
        choice = ("mxfp6", backend.fp6(p))
        if p.mxfp6_fprop_weight == "mxfp4":
            return _a6w4_chooser(p, choice, multiple)
        return lambda name, lin: choice if _aligned(lin, multiple) else None

    main = ("mxfp4", backend.fp4(p))
    counts = prec.count_blocks(linear_names) if p.band else {}
    band_choice = ("fp8_band", backend.band_fp8()) if p.band and p.band_precision == "tw_fp8" else None

    def choose(name, lin):
        if p.band and prec.in_band(name, counts, p.band_start, p.band_end):
            return band_choice if band_choice is not None and _aligned(lin, prec.FP8_ALIGN) else None
        return main if _aligned(lin, multiple) else None

    return choose


def group_resolver(p: prec.Precision, groups: Dict[str, Sequence[str]]) -> Callable[[str], str]:
    """``module name -> mode``: the mode of the first listed group whose globs match, else ``p.linear``."""
    unknown = [name for name, _ in p.groups if name not in groups]
    if unknown:
        raise ValueError(
            f"primus_diffusion_precision.groups names {unknown} that the model does not define "
            f"(it defines: {', '.join(groups)})"
        )

    def resolve(name: str) -> str:
        for group, mode in p.groups:
            if any(fnmatch.fnmatchcase(name, pat) for pat in groups[group]):
                return mode
        return p.linear

    return resolve


def make_group_chooser(
    p: prec.Precision, backend: Any, linear_names, resolve: Callable[[str], str]
) -> Chooser:
    """Like :func:`make_chooser` with a mode per module: each mode gets the chooser it would have as ``linear``
    (so alignment and the MXFP4 sensitive band apply per mode); ``bf16`` keeps the linear."""
    choosers: Dict[str, Chooser] = {}

    def choose(name, lin):
        mode = resolve(name)
        if mode == "bf16":
            return None
        if mode not in choosers:
            choosers[mode] = make_chooser(replace(p, linear=mode), backend, linear_names)
        return choosers[mode](name, lin)

    return choose


def apply_precision(model: Any, p: prec.Precision, backend: Any) -> SwapReport:
    """Swap the model's linears for ``p`` (no-op for bf16). Raises when the model lacks the capability."""
    if not p.enabled:
        return SwapReport()
    caps = getattr(model, "capabilities", None)
    requests = p.capability_requests()
    for need, wanted in requests.items():
        if wanted and need not in MX_FORMATS and (caps is None or not has_capability(caps, need)):
            raise ValueError(
                f"primus_diffusion_precision.linear={p.linear} needs capabilities.{need}=True, which "
                f"{type(model).__name__} does not declare"
            )
    formats = [f for f in MX_FORMATS if requests.get(f) and caps is not None and not has_capability(caps, f)]
    if formats:  # ``mx`` is declared, but not for every MX format the recipe runs
        raise ValueError(
            f"primus_diffusion_precision.linear={p.linear} runs MX GEMMs in {', '.join(formats)}, and "
            f"capabilities.mx_formats of {type(model).__name__} declares {', '.join(declared_mx_formats(caps))} only"
        )
    if "mxfp6" in p.modes_in_use():
        # gemm_fp6 returns bf16 only: a float16 model would fail at the first forward, after load and sharding
        half = next((n for n, q in model.named_parameters() if str(q.dtype) == "torch.float16"), None)
        if half is not None:
            raise ValueError(
                f"primus_diffusion_precision: an mxfp6 linear computes in bf16, but parameter {half} is float16; "
                "load the model in float32 or bfloat16"
            )
    for mode in p.modes_in_use():
        backend.check(replace(p, linear=mode) if mode != p.linear else p)
    import torch.nn as nn

    from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel

    if getattr(type(model), "quant_filters", None) is PrimusDiffusionModel.quant_filters:
        raise ValueError(
            f"{type(model).__name__} does not override quant_filters(): the default swaps every nn.Linear, "
            "including the timestep/text embedders, modulation linears and the output projection, which must "
            "stay in high precision. Override quant_filters() with the model's include/exclude globs "
            "(see the Precision note in diffusers/README.md)."
        )
    filters = model.quant_filters()
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if p.groups:
        groups_fn = getattr(model, "precision_groups", None)
        if groups_fn is None:
            raise ValueError(
                f"primus_diffusion_precision.groups is set but {type(model).__name__} defines no "
                "precision_groups()"
            )
        chooser = make_group_chooser(p, backend, names, group_resolver(p, groups_fn()))
    else:
        chooser = make_chooser(p, backend, names)
    report = swap_linears(model, filters, chooser)
    if p.eval_precision == "bf16":  # read by the Turbo linears: ``eval()`` mode runs the unquantized forward
        for module_names in report.converted.values():
            for name in module_names:
                model.get_submodule(name).eval_bf16 = True
    if "mxfp4" in p.modes_in_use() and p.band:
        for list_name, n in prec.count_blocks(names).items():
            if p.band_start + p.band_end >= n:
                logger.warning(
                    "the mxfp4 sensitive band (first %d + last %d) covers all %d blocks of %s: none runs MXFP4",
                    p.band_start,
                    p.band_end,
                    n,
                    list_name,
                )
    recipe = " (A6W4 forward: mxfp6_fprop_weight=mxfp4)" if p.mxfp6_fprop_weight != "mxfp6" else ""
    logger.info("[precision] %s%s on %s: %s", p.linear, recipe, type(model).__name__, report.summary())
    if report.total == 0:
        logger.warning(
            "[precision] linear=%s but no linear was swapped; check quant_filters() and alignment (%d)",
            p.linear,
            p.feature_multiple(),
        )
    return report


class QuantizationBuildHook:
    """Model-build hook for ``primus_diffusion_precision`` (see the module docstring)."""

    name = "quantization"
    order = QUANTIZATION_HOOK_ORDER

    def __init__(self, backend: Optional[Any] = None):
        self._backend = backend
        self.last_report: Optional[SwapReport] = None

    @property
    def backend(self):
        if self._backend is None:
            from primus.backends.diffusion.diffusers.quantization.turbo import (
                TurboBackend,
            )

            self._backend = TurboBackend()
        return self._backend

    def capability_requests(self, config: Any = None) -> dict:
        return prec.Precision.from_options().capability_requests()

    def applies(self, model: Any, config: Any) -> bool:
        return prec.Precision.from_options().enabled

    def apply(self, model: Any, config: Any) -> Any:
        self.last_report = apply_precision(model, prec.Precision.from_options(), self.backend)
        return model
