###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Primus-Turbo FP8 linear swap for the AutoModel diffusion recipe.

WHY NOT TRANSFORMER ENGINE:
  Config-only TE FP8 does not train the diffusion models on this path with the
  currently shipped TE and ROCm. Per-tensor delayed and current scaling have no
  hipBLASLt FP8 backward GEMM on gfx950, and MXFP8 has no bias support.
  Primus-Turbo's ``Float8Linear`` sidesteps both: it is AITER-backed
  (``gemm_fp8``), carries its own autograd forward and backward, and applies bias
  OUTSIDE the FP8 GEMM.

WHAT (NO AutoModel fork):
  Rebinds AutoModel's ``_replace_linear_with_transformer_engine`` so the existing
  config seam (``model.transformer_engine_linear``, which the patch turns on)
  swaps ``torch.nn.Linear`` for ``Float8Linear`` instead of TE Linear. The swap
  runs on the built transformer BEFORE FSDP2 wrapping, mirroring the TE path
  exactly.

  AutoModel's own ``_is_fp8_training_safe_linear`` skip-list is applied
  unconditionally. That predicate names the FLUX module tree: ``time_text_embed.``,
  ``norm_out.``, and the adaptive-norm modulation linears (``.norm``, ``.norm1``,
  ``.norm1_context``), plus any Linear whose dimensions are not 16-aligned.
  Wan's matching layers are not in that tree. They live under
  ``condition_embedder.`` (the timestep embedder, the text embedder, and the
  projection that produces every block's shift, scale and gate), so the predicate
  would convert them. They are kept in bf16 here as well. The MXFP4 swap already
  excludes the same prefix, they run on one vector per sample or on the text
  tokens, and leaving them out does not change the validated FLUX recipe:
  ``proj_out``, ``x_embedder`` and ``context_embedder`` stay eligible. The recipe
  ties its own ``fp8_safe_only`` flag to ``transformer_engine_fp8``, which this
  path keeps off, so that argument is accepted for signature compatibility and
  deliberately ignored.

Leave ``model.transformer_engine_fp8`` off: it would wrap the swapped layers in
TE's FP8 autocast as well.

Settings (module config, ``primus_turbo:`` section):
  fp8_linear: false                   enable the swap (default off = no-op)
  fp8_linear_granularity: tensorwise  rowwise|tensorwise|blockwise|mx_blockwise
  fp8_linear_format: e4m3             e4m3|e5m2|hybrid
  fp8_linear_block_size: 128          blockwise only
  fp8_linear_impl: turbo              turbo (Float8Linear) | traceable (tensorwise:
                                      _fp8_linear_traceable.py, no graph break, native GEMM layouts;
                                      mx_blockwise: _mx_linear_traceable.py)
  fp8_linear_mx_backward: mxfp8       traceable mx_blockwise only: mxfp8 | mxfp4, the backward GEMMs' format
  fp8_linear_mx_chunk: auto           traceable mx_blockwise only: auto | quantize | gemm | off, row slices
                                      that keep MX operands under 2^30 elements (see _mx_linear_traceable.py)
  fp8_linear_mx_backend: flydsl       traceable mx_blockwise only: the MXFP8 GEMMs' default Primus-Turbo backend
  fp8_linear_dgrad_layout: nn         traceable tensorwise only: nn | nt (input-gradient GEMM layout)
  fp8_linear_bf16_names: ""           regular expression: linears whose name inside the transformer it
                                      matches (re.search, unanchored) stay in bf16, e.g. "ffn[.]net[.]2$"
                                      for the FFN down-projection; either fp8_linear_impl
  fp8_linear_delayed_scaling, fp8_linear_amax_warmup_steps, fp8_linear_amax_refresh_interval,
  fp8_linear_inductor_cast, fp8_linear_shared_input_scales, fp8_linear_gemm_backend
                                      traceable tensorwise only; documented in ``_fp8_delayed_scaling``
  fp8_linear_delayed_gradient_scale: false
                                      traceable with delayed scaling: true casts the output
                                      gradient with a stored scale too (see ``_fp8_linear_traceable``)

  The traceable MX linear refuses every tensorwise-only setting above changed from its default, and
  the other swaps refuse the ``fp8_linear_mx_*`` settings, rather than ignore them.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

from primus.backends.automodel import options
from primus.backends.automodel.quantization import _common

logger = logging.getLogger(__name__)

BACKEND_NAME = "turbo_fp8"
_LOG_PREFIX = "[PrimusTurbo-FP8]"

_GRANULARITIES = ("ROWWISE", "TENSORWISE", "BLOCKWISE", "MX_BLOCKWISE")
_FORMATS = ("E4M3", "E5M2", "HYBRID")
_IMPLS = ("turbo", "traceable")
_DGRAD_LAYOUTS = ("nn", "nt")

# See the module docstring. Same prefix the MXFP4 swap excludes, for the same
# reason: AutoModel's predicate does not know this name.
_EXTRA_BF16_PREFIXES = ("condition_embedder.",)


def should_convert(name: str, linear) -> bool:
    """Whether a Linear is eligible for the FP8 swap.

    AutoModel's predicate first, then the Wan conditioning prefix it does not
    name, then ``primus_turbo.fp8_linear_bf16_names``. A layer the predicate
    already keeps in bf16 stays in bf16.
    """
    from nemo_automodel._diffusers.auto_diffusion_pipeline import (
        _is_fp8_training_safe_linear,
    )

    if name.startswith(_EXTRA_BF16_PREFIXES):
        return False
    pattern = bf16_names_pattern()
    if pattern is not None and pattern.search(name):
        return False
    if _mx_traceable_requested() and (linear.in_features % 32 or linear.out_features % 32):
        return False  # MX blocks are 32 wide
    return _is_fp8_training_safe_linear(name, linear)


def _mx_traceable_requested() -> bool:
    return (
        options.string("primus_turbo.fp8_linear_impl", "turbo").lower() == "traceable"
        and options.string("primus_turbo.fp8_linear_granularity", "tensorwise").upper() == "MX_BLOCKWISE"
    )


def bf16_names_pattern() -> Optional["re.Pattern[str]"]:
    """``primus_turbo.fp8_linear_bf16_names`` compiled, or None when unset."""
    text = options.string("primus_turbo.fp8_linear_bf16_names", "")
    if not text:
        return None
    try:
        return re.compile(text)
    except re.error as exc:
        raise ValueError(
            f"primus_turbo.fp8_linear_bf16_names is not a valid regular expression: {exc}"
        ) from exc


def is_enabled() -> bool:
    """Whether the FP8 swap was requested. Not the same as it being active."""
    return options.flag("primus_turbo.fp8_linear")


# Lowest precedence of the low-precision swaps: FP8 is the fallback when a
# narrower format was also asked for. Registration happens on import; see
# _common.register_backend for why that is separate from activation.
_common.register_backend(
    BACKEND_NAME,
    precedence=10,
    is_requested=is_enabled,
    description="Primus-Turbo Float8Linear (AITER gemm_fp8)",
)


# The settings of ``_fp8_delayed_scaling`` and their defaults. That module reads them; they are listed here
# because it imports torch and patch conditions must not.
DELAYED_SCALING_SETTINGS = {
    "fp8_linear_delayed_scaling": False,
    "fp8_linear_amax_warmup_steps": 2,
    "fp8_linear_amax_refresh_interval": 16,
    "fp8_linear_inductor_cast": False,
    "fp8_linear_shared_input_scales": False,
    "fp8_linear_gemm_backend": "hipblaslt",
    "fp8_linear_scale_log": "",
}


def _read_setting(key: str, default: Any) -> Any:
    path = f"primus_turbo.{key}"
    if isinstance(default, bool):
        return options.flag(path, default)
    if isinstance(default, int):
        return options.integer(path, default)
    return options.string(path, default).lower()


# Traceable-linear settings outside ``DELAYED_SCALING_SETTINGS``, and their defaults. Like those, they apply
# to the tensorwise traceable linear only.
TRACEABLE_ONLY_SETTINGS = {
    "fp8_linear_dgrad_layout": "nn",
    "fp8_linear_delayed_gradient_scale": False,
}

# Settings of the traceable MX linear (``_mx_linear_traceable``), and their defaults.
MX_ONLY_SETTINGS = {
    "fp8_linear_mx_backward": "mxfp8",
    "fp8_linear_mx_chunk": "auto",
    "fp8_linear_mx_backend": "flydsl",
}


def _changed(settings) -> list:
    """The keys of ``settings`` whose configured value differs from the default."""
    return [key for key, default in settings.items() if _read_setting(key, default) != default]


# Settings that apply to either FP8 linear, and their defaults.
COMMON_SETTINGS = {"fp8_linear_bf16_names": ""}


def warn_if_traceable_settings_unused() -> None:
    """Report traceable-linear settings, and ``fp8_linear_bf16_names``, changed from their defaults while this
    swap is not applied.

    They are read and checked only when the swap runs, so without this a run that
    set them would show no sign that they did nothing.
    """
    unused = _changed(
        {**DELAYED_SCALING_SETTINGS, **TRACEABLE_ONLY_SETTINGS, **MX_ONLY_SETTINGS, **COMMON_SETTINGS}
    )
    if options.string("primus_turbo.fp8_linear_impl", "turbo").lower() != "turbo":
        unused.insert(0, "fp8_linear_impl")
    if unused:
        logger.warning(
            "%s %s set, but the FP8 linear swap is not applied (primus_turbo.fp8_linear is off or "
            "another precision takes precedence), so they have no effect and are not checked.",
            _LOG_PREFIX,
            ", ".join(f"primus_turbo.{key}" for key in unused),
        )


def resolve_config():
    """Build a Float8QuantConfig from the settings (defaults: TENSORWISE, E4M3, dynamic).

    Raises on an unrecognised value rather than falling back to the default. A
    typo in a precision knob that silently trains in a different format is worse
    than a failed launch, and the failure is otherwise invisible.

    The names are checked before primus_turbo is imported, so a typo is reported
    as a typo instead of surfacing as whatever the import happens to fail with.
    """
    gran_name = options.string("primus_turbo.fp8_linear_granularity", "TENSORWISE").upper()
    fmt_name = options.string("primus_turbo.fp8_linear_format", "E4M3").upper()
    if gran_name not in _GRANULARITIES:
        raise ValueError(
            f"primus_turbo.fp8_linear_granularity={gran_name.lower()!r} invalid; expected one of "
            f"{', '.join(g.lower() for g in _GRANULARITIES)}"
        )
    if fmt_name not in _FORMATS:
        raise ValueError(
            f"primus_turbo.fp8_linear_format={fmt_name.lower()!r} invalid; expected one of "
            f"{', '.join(f.lower() for f in _FORMATS)}"
        )

    from primus_turbo.pytorch.core.low_precision import (
        MXFP8_BLOCK_SIZE,
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )

    # Still go through getattr rather than trusting the lists above to match the
    # installed library, so version skew is a clear error and not a wrong config.
    try:
        granularity = getattr(ScalingGranularity, gran_name)
        fmt = getattr(Format, fmt_name)
    except AttributeError as exc:
        raise ValueError(
            f"granularity={gran_name!r} format={fmt_name!r} is not available in the "
            "installed primus_turbo; check the library version"
        ) from exc
    # The two blockwise granularities carry extra required fields, and Float8QuantConfig
    # asserts on them in __post_init__. Without this, the two of the four granularities
    # advertised above that need a block size fail inside primus_turbo with a bare
    # AssertionError, which reads like a library bug rather than a missing setting.
    extra = {}
    if granularity is ScalingGranularity.BLOCKWISE:
        extra["block_size"] = options.integer("primus_turbo.fp8_linear_block_size", 128)
    elif granularity is ScalingGranularity.MX_BLOCKWISE:
        # Not knobs: the MX format fixes both, and any other value is rejected. They
        # are set here rather than asked for so the granularity alone is enough.
        extra["block_size"] = MXFP8_BLOCK_SIZE
        extra["scale_dtype"] = ScaleDtype.E8M0

    return Float8QuantConfig(format=fmt, granularity=granularity, **extra)


def resolve_impl(cfg) -> str:
    """The ``fp8_linear_impl`` setting, checked against the granularity it needs."""
    impl = options.string("primus_turbo.fp8_linear_impl", "turbo").lower()
    if impl not in _IMPLS:
        raise ValueError(
            f"primus_turbo.fp8_linear_impl={impl!r} invalid; expected one of {', '.join(_IMPLS)}"
        )
    if impl == "traceable" and getattr(cfg.granularity, "name", None) not in ("TENSORWISE", "MX_BLOCKWISE"):
        raise ValueError(
            "primus_turbo.fp8_linear_impl=traceable supports fp8_linear_granularity=tensorwise and "
            f"mx_blockwise only, got {getattr(cfg.granularity, 'name', cfg.granularity)!r}"
        )
    return impl


def resolve_dgrad_layout(traceable: bool) -> str:
    """The ``fp8_linear_dgrad_layout`` setting (traceable linear only).

    ``nt`` without the traceable linear raises: Float8Linear picks its own layouts, so it would be ignored.
    """
    layout = options.string("primus_turbo.fp8_linear_dgrad_layout", "nn").lower()
    if layout not in _DGRAD_LAYOUTS:
        raise ValueError(
            f"primus_turbo.fp8_linear_dgrad_layout={layout!r} invalid; expected one of "
            f"{', '.join(_DGRAD_LAYOUTS)}"
        )
    if layout != "nn" and not traceable:
        raise ValueError(
            f"primus_turbo.fp8_linear_dgrad_layout: {layout} needs primus_turbo.fp8_linear_impl: traceable"
        )
    return layout


def resolve_delayed_gradient_scale(traceable: bool, delayed_scaling: bool) -> bool:
    """The ``fp8_linear_delayed_gradient_scale`` setting (default false).

    True needs the traceable linear and delayed scaling.
    """
    delayed_gradient_scale = options.flag("primus_turbo.fp8_linear_delayed_gradient_scale", False)
    if delayed_gradient_scale and not (traceable and delayed_scaling):
        raise ValueError(
            "primus_turbo.fp8_linear_delayed_gradient_scale: true needs fp8_linear_impl: traceable and "
            "fp8_linear_delayed_scaling: true"
        )
    return delayed_gradient_scale


def replace_linears(module, module_name: str, *, fp8_safe_only: bool = False) -> int:
    """Drop-in replacement for AutoModel's TE swap, using Float8Linear or TraceableFloat8Linear.

    ``fp8_safe_only`` is accepted for signature compatibility with the symbol
    being replaced and is ignored: the skip-list is always applied.
    """
    from primus_turbo.pytorch.modules import Float8Linear

    from primus.backends.automodel.quantization import _fp8_delayed_scaling
    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        TraceableFloat8Linear,
    )

    cfg = resolve_config()
    impl = resolve_impl(cfg)
    if impl == "traceable" and cfg.granularity.name == "MX_BLOCKWISE":
        return _replace_linears_mx(module, module_name, cfg)
    mx_settings = _changed(MX_ONLY_SETTINGS)
    if mx_settings:
        raise ValueError(
            ", ".join(f"primus_turbo.{key}" for key in mx_settings)
            + ": only for fp8_linear_impl: traceable with fp8_linear_granularity: mx_blockwise"
        )
    traceable = impl == "traceable"
    dgrad_layout = resolve_dgrad_layout(traceable)
    # Validates the delayed-scaling, cast and backend settings, and binds them for the traceable linear.
    settings = _fp8_delayed_scaling.resolve(traceable)
    delayed_gradient_scale = resolve_delayed_gradient_scale(
        traceable, settings is not None and settings.delayed_scaling
    )
    gemm_backend = _fp8_delayed_scaling.gemm_backend_id(settings.gemm_backend) if traceable else None

    def factory(linear):
        if traceable:
            return TraceableFloat8Linear(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                fp8_format=cfg.format,
                dgrad_nt=dgrad_layout == "nt",
                delayed_scaling=settings.delayed_scaling,
                inductor_cast=settings.inductor_cast,
                delayed_gradient_scale=delayed_gradient_scale,
                gemm_backend=gemm_backend,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
        return Float8Linear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            config=cfg,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )

    converted, skipped = _common.replace_linears(
        module,
        module_name,
        factory=factory,
        should_convert=should_convert,
        already_converted=(Float8Linear, TraceableFloat8Linear),
        log_prefix=_LOG_PREFIX,
    )
    if converted and traceable and settings.delayed_scaling:
        _fp8_delayed_scaling.install_step_counter(
            module, discover_shared_input_scales=settings.shared_input_scales
        )
    linear_name = f"TraceableFloat8Linear (dgrad {dgrad_layout})" if traceable else "Float8Linear"
    logger.info(
        "%s replaced %d torch.nn.Linear with %s in %s; skipped=%d " "(granularity=%s format=%s)",
        _LOG_PREFIX,
        converted,
        linear_name,
        module_name,
        skipped,
        getattr(cfg.granularity, "name", cfg.granularity),
        getattr(cfg.format, "name", cfg.format),
    )
    return converted


def _replace_linears_mx(module, module_name: str, cfg) -> int:
    """The swap for ``fp8_linear_impl: traceable`` with MX_BLOCKWISE: TraceableMXLinear."""
    from primus_turbo.pytorch.modules import Float8Linear

    from primus.backends.automodel.quantization import _fp8_delayed_scaling
    from primus.backends.automodel.quantization._mx_linear_traceable import (
        TraceableMXLinear,
        check_settings,
    )

    # The delayed-scaling, dgrad-layout and gradient-scale settings belong to the tensorwise linear.
    refused = _changed({**DELAYED_SCALING_SETTINGS, **TRACEABLE_ONLY_SETTINGS})
    if refused:
        raise ValueError(
            "fp8_linear_impl: traceable with mx_blockwise takes none of the tensorwise traceable linear's "
            "settings (the GEMM backend is fp8_linear_mx_backend); got "
            + ", ".join(f"primus_turbo.{key}" for key in refused)
        )
    chunk = options.string("primus_turbo.fp8_linear_mx_chunk", "auto").lower()
    backward = options.string("primus_turbo.fp8_linear_mx_backward", "mxfp8").lower()
    check_settings(chunk, backward)  # here as well, so a bad value raises even when no linear is swapped
    backend_name = options.string("primus_turbo.fp8_linear_mx_backend", "flydsl").lower()
    try:
        backend = _fp8_delayed_scaling.gemm_backend_id(backend_name)
    except ValueError as exc:
        raise ValueError(
            f"primus_turbo.fp8_linear_mx_backend={backend_name!r} is not available in the installed "
            "primus_turbo"
        ) from exc

    def factory(linear):
        return TraceableMXLinear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            fp8_format=cfg.format,
            gemm_backend=backend,
            chunk=chunk,
            backward=backward,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )

    converted, skipped = _common.replace_linears(
        module,
        module_name,
        factory=factory,
        should_convert=should_convert,
        already_converted=(Float8Linear, TraceableMXLinear),
        log_prefix=_LOG_PREFIX,
    )
    logger.info(
        "%s replaced %d torch.nn.Linear with TraceableMXLinear in %s; skipped=%d (format=%s, backward=%s, "
        "chunk=%s, backend=%s)",
        _LOG_PREFIX,
        converted,
        module_name,
        skipped,
        getattr(cfg.format, "name", cfg.format),
        backward,
        chunk,
        backend_name,
    )
    return converted


def install(model_config: Optional[Any] = None) -> bool:
    """Rebind AutoModel's TE swap symbol to the FP8 swap (see ``_common.install_linear_swap``)."""
    # Raise before rebinding anything if primus_turbo is missing: the patch runner
    # logs the failure as an error and the run stays in bf16, rather than
    # installing a swap that would fail later or look like it worked.
    import primus_turbo.pytorch.modules  # noqa: F401

    _common.install_linear_swap(replace_linears, _LOG_PREFIX, model_config)
    return True
