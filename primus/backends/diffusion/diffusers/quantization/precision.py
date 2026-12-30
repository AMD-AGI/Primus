###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The ``primus_diffusion_precision`` options: which linear precision to run and how.

Torch-free, so the choices are validated (and a typo fails) before Primus-Turbo is touched.

``linear``            ``bf16`` (default, no swap) | ``fp8`` | ``mxfp8`` | ``mxfp4``
``fp8_granularity``   ``tensorwise`` (the only one supported; rowwise and blockwise are refused)
``fp8_format``        ``e4m3`` (default) | ``e5m2`` | ``hybrid``: the format of ``fp8`` and ``mxfp8`` linears; MXFP8
                      takes ``e4m3`` only (another value is refused: the MXFP8 GEMM was not checked with the others).
                      Turbo's ``gemm_fp8`` uses the same format for the backward: ``e4m3`` quantizes the output gradient
                      as E4M3 too, ``e5m2`` runs the forward in E5M2, and ``hybrid`` is E4M3 forward with E5M2 gradients,
                      the recipe of ``mxfp4_backward: fp8`` and of the sensitive band. The effect of the default
                      ``e4m3`` gradients on training has not been measured
``mxfp4_backward``    ``mxfp4`` (default) | ``fp8`` | ``bf16``: precision of both backward GEMMs. ``fp8`` is tensorwise
                      with the output gradient in E5M2 and the weight and the activation in E4M3, the recipe of
                      ``fp8_format: hybrid`` in Turbo's FP8 backward, so it is the same before and after
                      ``fprop_switch_step``
``mxfp4_gradient_sr`` false: stochastic rounding of the backward gradient quantization
``mxfp4_preshuffle``  true: preshuffled layout; selects AITER (needs 256-aligned features) over HIPBLASLT (128)
``mxfp4_sensitive_layers``   false: keep a band of blocks above MXFP4
``mxfp4_sensitive_start`` / ``_end``  2 / 8: leading / trailing blocks of each ``*blocks`` list in the band
``mxfp4_sensitive_precision``  ``tw_fp8`` (default) | ``bf16``: what the band runs in (tw_fp8 also needs the
                              model's ``fp8`` capability)

``groups``            ``{group: mode}`` (mapping, first listed group wins): run the named groups of the model's linears
                      (``model.precision_groups()``, FQN globs) in ``mode`` (``fp8`` | ``mxfp8`` | ``mxfp4`` | ``bf16``)
                      instead of ``linear``; unlisted eligible linears keep ``linear``. ``linear`` must not be bf16 then.
``fprop_switch_step`` 0 (off): the step from which the MXFP4 linears run their forward in ``fprop_after_switch``
``fprop_after_switch`` ``fp8`` (default) | ``bf16``. Only today's Turbo ops exist for this, so it must equal
                      ``mxfp4_backward``: a forward-only switch with an MXFP4 backward needs one op with per-pass
                      precision (not in Primus-Turbo yet) and is refused
``eval_precision``    ``same`` (default) | ``bf16``: forward precision of the quantized linears in ``eval()`` mode
``autocast_dtype``    ``bf16`` (default) | ``fp32``: the compute dtype over the fp32 master weights; ``fp32`` turns
                      autocast off (fp32 compute). Refused with a low-precision linear (they quantize bf16
                      activations) and, at setup, with the options that need bf16 autocast and with bf16 parameter
                      storage, which runs no autocast (:meth:`Precision.validate_autocast_compat`)

Capabilities a mode needs: ``fp8`` -> ``fp8``; ``mxfp8`` and ``mxfp4`` -> ``mx`` and the format itself in the model's
``mx_formats`` (a model that declares ``mx`` alone covers every MX format). An ``mxfp4`` linear whose backward runs in
FP8 (``mxfp4_backward: fp8``, or the tw_fp8 sensitive band) needs ``fp8`` as well.

A key that no linear of the recipe reads is accepted and has no effect: the ``mxfp4_*`` keys without an MXFP4 linear, the
band keys with ``mxfp4_sensitive_layers`` off, ``mxfp4_gradient_sr`` unless ``mxfp4_backward`` is ``mxfp4``, and
``fp8_format`` without an FP8 or MXFP8 linear (the tensorwise FP8 of an MXFP4 recipe's sensitive band and FP8 backward
has a fixed recipe, so ``fp8_format`` does not reach it either). Setting one to a non-default value logs one warning
naming the keys and why.

Which linears are eligible is the model's call (``quant_filters()``); the alignment each GEMM needs is
checked on top of that (:meth:`Precision.feature_multiple`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from primus.backends.diffusion.diffusers import options

logger = logging.getLogger(__name__)

SECTION = "primus_diffusion_precision"
options.declare(
    SECTION,
    "linear",
    "fp8_granularity",
    "fp8_format",
    "mxfp4_backward",
    "mxfp4_gradient_sr",
    "mxfp4_preshuffle",
    "mxfp4_sensitive_layers",
    "mxfp4_sensitive_start",
    "mxfp4_sensitive_end",
    "mxfp4_sensitive_precision",
    "groups",
    "fprop_switch_step",
    "fprop_after_switch",
    "eval_precision",
    "autocast_dtype",
)

_GRANULARITY_REFUSED = (
    "Primus-Turbo's rowwise FP8 GEMM can fault with an illegal memory access for small K or a single token, and "
    "blockwise FP8 was never validated on this path. Use fp8_granularity: tensorwise, or linear: mxfp8 / mxfp4."
)

MODES = ("bf16", "fp8", "mxfp8", "mxfp4")
FP8_GRANULARITIES = ("tensorwise",)
FP8_FORMATS = ("e4m3", "e5m2", "hybrid")
BACKWARD_PRECISIONS = ("mxfp4", "fp8", "bf16")
BAND_PRECISIONS = ("tw_fp8", "bf16")
GROUP_MODES = MODES  #: what a group may run in
AFTER_SWITCH = ("fp8", "bf16")
EVAL_PRECISIONS = ("same", "bf16")
AUTOCAST_DTYPES = ("bf16", "fp32")  #: fp32 = autocast off, compute in the (fp32) parameter dtype

#: Options of other components that run only under bf16 autocast, refused with ``autocast_dtype: fp32``
#: (:meth:`Precision.validate_autocast_compat`): ``(option, value that needs bf16, why)``; ``True`` means "any enabled
#: flag". Each key is declared by its own component; a component that is not in this tree leaves its key unset, so its
#: row is inert until it lands. A component that needs bf16 autocast adds one row here.
_FLUX_FUSED_WHY = (
    "the fused Flux Turbo ops take BF16 operands; only bf16 autocast casts the fp32 masters for them "
    "(without it they raise at the first step)"
)
BF16_AUTOCAST_ONLY = (
    (
        "primus_diffusion_objective.name",
        "flux_mlperf",
        "the flux_mlperf objective builds the model inputs in bf16 (the MLPerf reference recipe)",
    ),
    ("primus_diffusion_moe.expert_backend", "grouped_mm", "Turbo grouped_gemm needs bf16"),
    ("primus_diffusion_wan.ffn_down_fused", True, "the fused FFN-down needs bf16 autocast"),
    ("primus_diffusion_flux.fused_gelu", True, _FLUX_FUSED_WHY),
    ("primus_diffusion_flux.fused_adaln", True, _FLUX_FUSED_WHY),
    ("primus_diffusion_flux.fused_adaln_dual", True, _FLUX_FUSED_WHY),
    (
        "primus_diffusion_parallel.param_dtype",
        "bfloat16",
        "bf16 parameter storage computes in bf16 and runs no autocast, so fp32 compute cannot happen "
        "(fp32 compute needs param_dtype: float32)",
    ),
    (
        "primus_diffusion_parallel.sharding",
        "zero1_flat",
        "zero1_flat trains bf16 views of its flat buckets (the fp32 masters are sharded) and runs no autocast, so it "
        "computes in bf16 and fp32 compute cannot happen (fp32 compute needs another sharding, such as zero1)",
    ),
)

#: Every Turbo FP8 GEMM works on multiples of 16 (the MFMA tile); MXFP8 scales blocks of 32 along K.
FP8_ALIGN = 16
MXFP8_ALIGN = 32
#: MXFP4 packs two values per byte: HIPBLASLT needs 128, AITER needs the contraction dim a multiple of 256.
FP4_ALIGN = 128
AITER_K_MULTIPLE = 256

#: option key -> ``Precision`` field, for the keys whose name differs from the field's
_KEY_FIELD = {
    "mxfp4_sensitive_layers": "band",
    "mxfp4_sensitive_start": "band_start",
    "mxfp4_sensitive_end": "band_end",
    "mxfp4_sensitive_precision": "band_precision",
}
_BAND_KEYS = ("mxfp4_sensitive_start", "mxfp4_sensitive_end", "mxfp4_sensitive_precision")
_MXFP4_KEYS = (
    "mxfp4_backward",
    "mxfp4_gradient_sr",
    "mxfp4_preshuffle",
    "mxfp4_sensitive_layers",
) + _BAND_KEYS
#: the inert keys already warned about in this process (``from_options`` runs at setup, in the hooks and at every save)
_warned_inert: set = set()

# ``blocks.N.`` and prefixed forms such as ``transformer_blocks.N.``
_BLOCK_RE = re.compile(r"(?:^|\.)((?:\w+_)*blocks)\.(\d+)(?:\.|$)")


def _choice(key: str, default: str, allowed: Tuple[str, ...]) -> str:
    """Raise on a value outside ``allowed``: a typo must not silently train in another precision."""
    value = options.string(f"{SECTION}.{key}", default).lower()
    if key == "fp8_granularity" and value in ("rowwise", "blockwise"):
        raise ValueError(f"{SECTION}.fp8_granularity={value} is not supported: {_GRANULARITY_REFUSED}")
    if value not in allowed:
        raise ValueError(f"{SECTION}.{key}={value!r} invalid; expected one of {', '.join(allowed)}")
    return value


def _count(key: str, default: int) -> int:
    value = options.integer(f"{SECTION}.{key}", default)
    if value < 0:
        raise ValueError(f"{SECTION}.{key}={value} invalid; expected 0 or a positive number")
    return value


def _groups() -> Tuple[Tuple[str, str], ...]:
    """``groups`` as ordered ``(group, mode)`` pairs; a non-mapping or an unknown mode raises."""
    raw = options.get(f"{SECTION}.groups")
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ValueError(f"{SECTION}.groups must be a mapping of group name to mode, got {raw!r}")
    out = []
    for name, mode in raw.items():
        mode = str(mode).strip().lower()
        if mode not in GROUP_MODES:
            raise ValueError(
                f"{SECTION}.groups.{name}={mode!r} invalid; expected one of {', '.join(GROUP_MODES)}"
            )
        out.append((str(name), mode))
    return tuple(out)


@dataclass(frozen=True)
class Precision:
    """The resolved ``primus_diffusion_precision`` settings."""

    linear: str = "bf16"
    fp8_granularity: str = "tensorwise"
    fp8_format: str = "e4m3"
    mxfp4_backward: str = "mxfp4"
    mxfp4_gradient_sr: bool = False
    mxfp4_preshuffle: bool = True
    band: bool = False
    band_start: int = 2
    band_end: int = 8
    band_precision: str = "tw_fp8"
    groups: Tuple[Tuple[str, str], ...] = ()
    fprop_switch_step: int = 0
    fprop_after_switch: str = "fp8"
    eval_precision: str = "same"
    autocast_dtype: str = "bf16"

    @classmethod
    def from_options(cls) -> "Precision":
        p = cls(
            linear=_choice("linear", "bf16", MODES),
            fp8_granularity=_choice("fp8_granularity", "tensorwise", FP8_GRANULARITIES),
            fp8_format=_choice("fp8_format", "e4m3", FP8_FORMATS),
            mxfp4_backward=_choice("mxfp4_backward", "mxfp4", BACKWARD_PRECISIONS),
            mxfp4_gradient_sr=options.flag(f"{SECTION}.mxfp4_gradient_sr"),
            mxfp4_preshuffle=options.flag(f"{SECTION}.mxfp4_preshuffle", True),
            band=options.flag(f"{SECTION}.mxfp4_sensitive_layers"),
            band_start=_count("mxfp4_sensitive_start", 2),
            band_end=_count("mxfp4_sensitive_end", 8),
            band_precision=_choice("mxfp4_sensitive_precision", "tw_fp8", BAND_PRECISIONS),
            groups=_groups(),
            fprop_switch_step=_count("fprop_switch_step", 0),
            fprop_after_switch=_choice("fprop_after_switch", "fp8", AFTER_SWITCH),
            eval_precision=_choice("eval_precision", "same", EVAL_PRECISIONS),
            autocast_dtype=_choice("autocast_dtype", "bf16", AUTOCAST_DTYPES),
        )
        p.validate_recipe()
        p.warn_inert_settings()
        return p

    def validate_recipe(self) -> None:
        """Combinations that cannot run on today's Turbo ops fail here, before any model is touched."""
        if self.autocast_dtype != "bf16" and self.linear != "bf16":
            raise ValueError(
                f"{SECTION}.autocast_dtype={self.autocast_dtype} with linear={self.linear}: the low-precision "
                "linears quantize bf16 activations; run them with autocast_dtype: bf16"
            )
        if self.groups and self.linear == "bf16":
            raise ValueError(
                f"{SECTION}.groups needs {SECTION}.linear to be the default mode of the unlisted linears "
                "(fp8, mxfp8 or mxfp4); list a group as bf16 to keep it in high precision"
            )
        if "mxfp8" in self.modes_in_use() and self.fp8_format != "e4m3":
            raise ValueError(
                f"{SECTION}.fp8_format={self.fp8_format} is not supported with mxfp8 (linear or a group): "
                "MXFP8 runs e4m3; e5m2 and hybrid are validated for the tensorwise fp8 path only"
            )
        if self.fprop_switch_step == 0:
            if options.get(f"{SECTION}.fprop_after_switch") is not None:
                raise ValueError(f"{SECTION}.fprop_after_switch is set but fprop_switch_step is 0 (off)")
            return
        if "mxfp4" not in self.modes_in_use():
            raise ValueError(f"{SECTION}.fprop_switch_step switches MXFP4 forwards, but no linear runs mxfp4")
        if self.fprop_after_switch != self.mxfp4_backward:
            raise ValueError(
                f"{SECTION}.fprop_after_switch={self.fprop_after_switch} with mxfp4_backward="
                f"{self.mxfp4_backward}: switching only the forward of an MXFP4 linear (keeping an MXFP4 "
                "backward) needs a Turbo op with per-pass precision, which does not exist yet. Today's "
                "ops switch forward and backward together: set mxfp4_backward to the same value."
            )

    def inert_settings(self) -> Tuple[Tuple[str, str], ...]:
        """``(key, why)`` for every key set to a non-default value that no linear of this recipe reads."""
        modes = self.modes_in_use()
        if not modes:
            return ()  # no low-precision linear at all: the recipe is off, its keys may be kept for a switch back on
        mx4 = "mxfp4" in modes
        inert = []
        if not mx4:
            inert += [(key, "no linear runs mxfp4") for key in _MXFP4_KEYS]
        else:
            if self.mxfp4_backward != "mxfp4":
                inert.append(("mxfp4_gradient_sr", f"mxfp4_backward is {self.mxfp4_backward}, not mxfp4"))
            if not self.band:
                inert += [(key, "mxfp4_sensitive_layers is off") for key in _BAND_KEYS]
        if not {"fp8", "mxfp8"} & set(modes):
            # the FP8 of an MXFP4 recipe (the sensitive band, the fp8 backward) is tensorwise hybrid, whatever fp8_format says
            fixed = [
                name
                for name, on in (
                    ("the sensitive band", self.band and self.band_precision == "tw_fp8"),
                    ("the fp8 backward", self.mxfp4_backward == "fp8"),
                )
                if on
            ]
            why = (
                f"no fp8 or mxfp8 linear; the FP8 of {' and '.join(fixed)} is tensorwise hybrid, not this format"
                if fixed
                else "no linear runs fp8 or mxfp8"
            )
            inert.append(("fp8_format", why))
        defaults = type(self).__dataclass_fields__
        return tuple(
            (key, why)
            for key, why in inert
            if options.explicit(f"{SECTION}.{key}")
            and getattr(self, _KEY_FIELD.get(key, key)) != defaults[_KEY_FIELD.get(key, key)].default
        )

    def warn_inert_settings(self) -> None:
        """Log once per process which set keys have no effect (see :meth:`inert_settings`)."""
        inert = self.inert_settings()
        names = tuple(key for key, _ in inert)
        if names and names not in _warned_inert:
            _warned_inert.add(names)
            logger.warning(
                "%s: set, but no linear of this recipe reads it, so it has no effect: %s",
                SECTION,
                "; ".join(f"{key} ({why})" for key, why in inert),
            )

    def torch_autocast_dtype(self):
        """The engine's autocast dtype: ``torch.bfloat16``, or ``None`` (autocast off) for ``fp32``."""
        import torch

        return torch.bfloat16 if self.autocast_dtype == "bf16" else None

    def validate_autocast_compat(self, model: Any = None) -> None:
        """``autocast_dtype: fp32`` runs the model without autocast: refuse, at setup, what needs bf16 autocast.

        ``model`` (the registered class, or an instance) is the model the run trains: with the attention key unset the
        backend it runs depends on it (``sdpa`` for a model that does not use diffusers' attention dispatch, Mochi), so
        the check asks for that backend, not for the default of a model that is not the run's.

        Run after the perf policy: under ``performance`` it pins the bf16 all-gather off for ``fp32`` (an explicit
        ``bf16_all_gather`` stays and is refused here). MLPerf mode knows the key (``mlperf/logging.py``
        ``UNDERSTOOD_KEYS``) and refuses a non-bf16 engine in its run check."""
        if self.autocast_dtype == "bf16":
            return
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )
        from primus.backends.diffusion.diffusers.distributed.fsdp import (
            bf16_gather_mode_from_options,
        )

        what = f"{SECTION}.autocast_dtype={self.autocast_dtype}"
        backend = attention_turbo.installed_backend(
            model
        ).lower()  # the key unset: the default, if Turbo can serve it and the model dispatches through it
        if backend != "sdpa":
            raise ValueError(
                f"{what} with primus_diffusion_attention.backend={backend}: the fp8 / custom attention kernels take "
                "bf16 inputs cast by autocast; use backend: sdpa or autocast_dtype: bf16"
            )
        if bf16_gather_mode_from_options() != "off":
            gather = options.get("primus_diffusion_parallel.bf16_all_gather")
            raise ValueError(
                f"{what} with primus_diffusion_parallel.bf16_all_gather={gather!r}: the gather would silently "
                "stay fp32 (no autocast dtype to gather in); set bf16_all_gather: false"
            )
        for path, needs, why in BF16_AUTOCAST_ONLY:
            if options.flag(path) if needs is True else options.string(path, "").lower() == needs:
                setting = path if needs is True else f"{path}={needs}"
                raise ValueError(f"{what} with {setting}: {why}; use autocast_dtype: bf16")

    @property
    def enabled(self) -> bool:
        return self.linear != "bf16"

    def modes_in_use(self) -> Tuple[str, ...]:
        """The modes some linear may run in: ``linear`` and the group modes (``bf16`` omitted)."""
        modes = [self.linear] + [m for _, m in self.groups]
        return tuple(dict.fromkeys(m for m in modes if m != "bf16"))

    def required_capability(self) -> Optional[str]:
        """The ``Capabilities`` field a model must set for this mode (``None`` for bf16)."""
        return {"bf16": None, "fp8": "fp8", "mxfp8": "mx", "mxfp4": "mx"}[self.linear]

    def capability_requests(self) -> Dict[str, bool]:
        """``registry.validate_requests`` entries for this mode: every capability it needs is requested.

        ``mxfp4`` with a tw_fp8 sensitive band also runs FP8 kernels (the band), and so does ``mxfp4`` with
        ``mxfp4_backward: fp8`` (tensorwise FP8 backward GEMMs), so both need ``fp8`` too. The MX formats of the GEMMs
        the run uses (``mxfp8``, ``mxfp4``) are requested one by one, so a model that declares ``mx_formats`` refuses a
        recipe that runs a format it did not declare."""
        modes = self.modes_in_use()
        band_fp8 = "mxfp4" in modes and self.band and self.band_precision == "tw_fp8"
        backward_fp8 = "mxfp4" in modes and self.mxfp4_backward == "fp8"
        switch_fp8 = self.fprop_switch_step > 0 and self.fprop_after_switch == "fp8"
        return {
            "fp8": "fp8" in modes or band_fp8 or backward_fp8 or switch_fp8,
            "mx": "mxfp8" in modes or "mxfp4" in modes,
            "mxfp8": "mxfp8" in modes,
            "mxfp4": "mxfp4" in modes,
        }

    def feature_multiple(self) -> int:
        """Multiple ``in_features`` and ``out_features`` must have for the main GEMM of this mode."""
        if self.linear == "mxfp4":
            return AITER_K_MULTIPLE if self.mxfp4_preshuffle else FP4_ALIGN
        if self.linear == "mxfp8":
            return MXFP8_ALIGN
        return FP8_ALIGN


def block_index(name: str) -> Tuple[Optional[str], Optional[int]]:
    """``blocks.7.attn.to_q`` -> ``("blocks", 7)``; ``proj_out`` -> ``(None, None)``."""
    match = _BLOCK_RE.search(name)
    return (match.group(1), int(match.group(2))) if match else (None, None)


def count_blocks(names) -> Dict[str, int]:
    """Block count of each ``*blocks`` list that ``names`` (module names) reach into."""
    counts: Dict[str, int] = {}
    for name in names:
        list_name, idx = block_index(name)
        if list_name is not None:
            counts[list_name] = max(counts.get(list_name, 0), idx + 1)
    return counts


def in_band(name: str, counts: Dict[str, int], start: int, end: int) -> bool:
    """Whether ``name`` is in the first ``start`` or last ``end`` blocks of its block list."""
    list_name, idx = block_index(name)
    if list_name is None:
        return False
    return idx < start or idx >= counts[list_name] - end
