###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Shared policy and configuration for the MX linear.

Separated from the module swap for the reason ``_fp4_common.py`` is: it is all *policy* -- which settings are
valid, which layers convert, and which Primus-Turbo configuration they select -- and the layer in
``mx_linear.py`` takes the result as arguments and decides nothing.

WHERE THE SETTINGS ARE CHECKED:
  ``resolve_settings`` is called by the swap, ``mx_linear.replace_linears``, and not by the patch. A patch
  that fails is logged and the run goes on in bf16, so a requested MX run with a bad setting would train in
  the wrong precision with one error line to show for it. The swap runs while AutoModel builds the model, and
  an exception there stops the run. The device's MX support is not checked there: Primus-Turbo checks it at
  the first forward.

WHERE THE GEMMS ARE:
  Every GEMM of the layer is one call of Primus-Turbo's ``gemm_fp8`` with the configuration built by
  ``build_gemm_config``: an MXFP8 forward and, through ``dgrad_format`` and ``wgrad_format``, an MXFP4
  backward. Primus-Turbo quantizes, pads the token count and traces the operation under ``torch.compile``.

ALIGNMENT:
  A Linear whose input and output sizes are not both multiples of ``FEATURE_MULTIPLE`` stays bf16
  (``is_mx_training_safe_linear``). The forward sums over the input size and the input gradient over the
  output size, and FlyDSL, the library the layer asks for first, runs them in tiles of that size. The weight
  gradient sums over the tokens, which ``gemm_fp8`` pads to a multiple of 128 itself; it needs the input and
  output sizes to be multiples of 32.

Kept free of torch at import time so the patch condition and the unit tests can run without it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

from primus.backends.automodel import options
from primus.backends.automodel.quantization import _common

logger = logging.getLogger(__name__)

BACKEND_NAME = "turbo_mx"

# FlyDSL's tile along the input size (summed by the forward) and the output size (summed by the input
# gradient). The tokens, which the weight gradient sums over, are padded by ``gemm_fp8``.
FEATURE_MULTIPLE = 256

# The block of both formats, in elements along the summed dimension.
MX_BLOCK_SIZE = 32

# Conditioning projections kept in bf16 by default, as the other low-precision swaps do. On Flux the prefix
# matches nothing, because AutoModel's own check already keeps Flux's conditioning layers.
DEFAULT_KEEP_BF16 = ("condition_embedder.",)

FORWARD_FORMATS = ("mxfp8",)
BACKWARD_FORMATS = ("mxfp4",)
SCALE_ROUNDING_MODES = (0, 1, 2)
# Mode 1 raises a block's E8M0 scale whenever the block's largest value would not fit in MXFP4, so it never
# clips that value. Primus-Turbo's default, mode 0, clips it when its mantissa lies between 1.5 and 1.75.
DEFAULT_SCALE_ROUNDING_MODE = 1
GEMM_BACKENDS = ("flydsl",)

# The combinations of forward format and backward format that the layer can run. Every value is checked
# against its own list first, so this only matters once a list grows past one value.
SUPPORTED_COMBINATIONS = (("mxfp8", "mxfp4"),)


@dataclass(frozen=True)
class MXSettings:
    """The resolved settings of one swap, as the layers hold them."""

    forward: str
    backward: str
    scale_rounding_mode: int
    gemm_backend: str
    keep_bf16: Tuple[str, ...]


def _one_of(name: str, default: str, allowed: Tuple[str, ...]) -> str:
    """Read a setting and reject anything not in ``allowed``.

    Raising beats falling back to the default: a typo in a precision setting that silently trains in another
    precision leaves no trace in the logs.
    """
    raw = options.string(name, default)
    if raw.lower() not in allowed:
        raise ValueError(f"{name}={raw!r} invalid; expected one of {', '.join(allowed)}")
    return raw.lower()


def is_enabled() -> bool:
    """Whether the MX linear was requested. Not the same as it being active."""
    return options.flag("primus_turbo.mx_linear")


def forward_format() -> str:
    return _one_of("primus_turbo.mx_forward", "mxfp8", FORWARD_FORMATS)


def backward_format() -> str:
    return _one_of("primus_turbo.mx_backward", "mxfp4", BACKWARD_FORMATS)


def gemm_backend() -> str:
    return _one_of("primus_turbo.mx_gemm_backend", "flydsl", GEMM_BACKENDS)


def scale_rounding_mode() -> int:
    """The E8M0 scale-rounding mode of the MXFP4 quantizers of the backward."""
    name = "primus_turbo.mx_scale_rounding_mode"
    allowed = ", ".join(str(mode) for mode in SCALE_ROUNDING_MODES)
    try:
        value = options.integer(name, DEFAULT_SCALE_ROUNDING_MODE)
    except ValueError as exc:
        raise ValueError(f"{name}={options.get(name)!r} invalid; expected one of {allowed}") from exc
    if value not in SCALE_ROUNDING_MODES:
        raise ValueError(f"{name}={value!r} invalid; expected one of {allowed}")
    return value


def keep_bf16() -> Tuple[str, ...]:
    """Name prefixes of the layers kept in bf16, from a list or from a comma-separated string.

    The string form is what a launch-line override produces. An empty list keeps nothing in bf16 beyond
    AutoModel's own check and the multiple of 256, and an empty string reads as unset, like the other
    accessors.
    """
    name = "primus_turbo.mx_keep_bf16"
    value = options.get(name)
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_KEEP_BF16
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)) or not all(isinstance(p, str) and p.strip() for p in value):
        raise ValueError(
            f"{name}={value!r} invalid; expected a list of non-empty name prefixes "
            "or a comma-separated string of them"
        )
    return tuple(prefix.strip() for prefix in value)


def resolve_settings() -> MXSettings:
    """Read every setting and check each value, and then the combination, against what is supported."""
    settings = MXSettings(
        forward=forward_format(),
        backward=backward_format(),
        scale_rounding_mode=scale_rounding_mode(),
        gemm_backend=gemm_backend(),
        keep_bf16=keep_bf16(),
    )
    combination = (settings.forward, settings.backward)
    if combination not in SUPPORTED_COMBINATIONS:
        supported = "; ".join(" + ".join(c) for c in SUPPORTED_COMBINATIONS)
        raise ValueError(
            f"primus_turbo.mx_forward={settings.forward!r} and "
            f"primus_turbo.mx_backward={settings.backward!r} are not a supported combination; "
            f"supported: {supported}"
        )
    return settings


def is_mx_training_safe_linear(name: str, linear, keep_bf16_prefixes=None) -> bool:
    """Whether a Linear converts.

    Three gates: AutoModel's own FP8-safety predicate, so the set kept in bf16 is a superset of the TE path's
    rather than a competing opinion; then the name prefixes in ``keep_bf16_prefixes`` (the setting, when
    None); then both sides a multiple of ``FEATURE_MULTIPLE``.
    """
    from nemo_automodel._diffusers.auto_diffusion_pipeline import (
        _is_fp8_training_safe_linear,
    )

    if not _is_fp8_training_safe_linear(name, linear):
        return False
    prefixes = keep_bf16() if keep_bf16_prefixes is None else keep_bf16_prefixes
    if name.startswith(tuple(prefixes)):
        return False
    return linear.weight.shape[0] % FEATURE_MULTIPLE == 0 and linear.weight.shape[1] % FEATURE_MULTIPLE == 0


def require_turbo() -> None:
    """Raise unless the installed Primus-Turbo has the public pieces the layer calls.

    The layer needs ``gemm_fp8`` and a ``Float8QuantConfig`` that can name an MXFP4 backward, which
    Primus-Turbo pull requests #800 and #826 add. The fields are checked for existence because this code runs
    against a Primus-Turbo it was not written against, and a missing field would otherwise surface as a
    ``TypeError`` from the first layer's constructor, or worse, as an MXFP8 backward.
    """
    needs = (
        "The MX linear needs a Primus-Turbo whose gemm_fp8 can run an MXFP4 backward, which "
        "AMD-AGI/Primus-Turbo#800 and #826 add"
    )
    try:
        from primus_turbo.pytorch.core.low_precision import (
            Float4QuantConfig,
            Float8QuantConfig,
        )
        from primus_turbo.pytorch.ops import gemm_fp8  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"{needs}: {exc}") from exc
    required = (
        (Float8QuantConfig, {"default_backend", "dgrad_format", "wgrad_format", "fp4_backward"}),
        (Float4QuantConfig, {"use_preshuffle", "use_gradient_sr", "scale_rounding_mode", "default_backend"}),
    )
    for config, fields in required:
        missing = fields - config.__dataclass_fields__.keys()
        if missing:
            raise RuntimeError(f"{needs}; {config.__name__} has no {', '.join(sorted(missing))}")


def warn_if_backend_overridden(backend: str, log_prefix: str) -> None:
    """Warn when Primus-Turbo's own GEMM backend setting moves the MX GEMMs off ``backend``.

    Primus-Turbo ranks its setting, made in code with ``GlobalBackendManager.set_gemm_backend`` or in the
    job's ``PRIMUS_TURBO_GEMM_BACKEND``, above the ``default_backend`` the layer passes, so a value exported
    in the shell would silently change the library. A pinned library also wins over auto-tune, so auto-tune
    picks the library only for a stage the setting leaves unpinned, and that gets its own warning. A
    malformed ``PRIMUS_TURBO_GEMM_BACKEND`` raises Primus-Turbo's parse error here, which stops the run at
    the swap instead of at the first GEMM.
    """
    from primus_turbo.pytorch.core.backend import (
        BackendType,
        GlobalBackendManager,
        PrecisionType,
    )

    wanted = BackendType[backend.upper()]
    tuned = []
    for precision, stage in ((PrecisionType.FP8, "forward"), (PrecisionType.FP4, "backward")):
        choice = GlobalBackendManager.get_gemm_backend(precision)
        pinned = getattr(choice, "backend", choice)
        if pinned is not None:
            if pinned != wanted:
                logger.warning(
                    "%s Primus-Turbo's GEMM backend setting (PRIMUS_TURBO_GEMM_BACKEND or set_gemm_backend) "
                    "pins the MX linear's %s GEMMs to %s, which overrides primus_turbo.mx_gemm_backend=%s.",
                    log_prefix,
                    stage,
                    pinned.name,
                    backend,
                )
        elif getattr(choice, "auto_tune", False) or GlobalBackendManager.auto_tune_enabled():
            tuned.append(stage)
    if tuned:
        logger.warning(
            "%s Primus-Turbo auto-tune picks the library of the MX linear's %s GEMMs per shape, so "
            "primus_turbo.mx_gemm_backend=%s applies there only where auto-tune finds none.",
            log_prefix,
            " and ".join(tuned),
            backend,
        )


def build_gemm_config(settings: MXSettings):
    """The ``Float8QuantConfig`` of one layer: an MXFP8 forward and an MXFP4 backward.

    Stochastic rounding of the output gradient is not part of this recipe, and preshuffled scales are AITER's
    layout, which FlyDSL refuses, so neither is a setting: both are fixed off here. ``mx_scale_rounding_mode``
    reaches the MXFP4 quantizers of the backward, and the MXFP8 quantizer takes no such mode. The library
    named by ``mx_gemm_backend`` is the default of the forward GEMM through the outer configuration and of
    both backward GEMMs through ``fp4_backward``. It is a default only: Primus-Turbo's own GEMM backend
    setting and its auto-tune both take precedence, and the swap warns when either does
    (``warn_if_backend_overridden``).
    """
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import (
        Float4QuantConfig,
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )

    backend = BackendType[settings.gemm_backend.upper()]
    return Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=MX_BLOCK_SIZE,
        scale_dtype=ScaleDtype.E8M0,
        default_backend=backend,
        dgrad_format=Format.E2M1_X2,
        wgrad_format=Format.E2M1_X2,
        fp4_backward=Float4QuantConfig(
            use_gradient_sr=False,
            use_preshuffle=False,
            scale_rounding_mode=settings.scale_rounding_mode,
            default_backend=backend,
        ),
    )


# Registered here rather than alongside MXLinear so that the selector, and the patch condition that consults
# it, stay usable without torch. Above the Primus-Turbo MXFP4 swap (20) and the FP8 swap (10), so a request
# for the MX linear alongside either gives the MX linear. Below the TE MXFP4 swap (30), which names both a
# precision and an implementation: the gap between the two keeps their order independent of import order.
_common.register_backend(
    BACKEND_NAME,
    precedence=28,
    is_requested=is_enabled,
    description="Primus-Turbo MX linear (MXFP8 forward, MXFP4 backward)",
)
