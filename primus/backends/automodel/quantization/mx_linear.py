###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""MX linear swap for the AutoModel diffusion recipe: an MXFP8 forward and an MXFP4 backward.

``MXLinear`` is a ``torch.nn.Linear`` subclass whose forward GEMM runs in MXFP8 and whose two backward GEMMs
run in MXFP4. It is a thin layer over Primus-Turbo's ``gemm_fp8``: the quantization, the token padding, the
saved tensors and the backward are all the operation's, selected by one ``Float8QuantConfig`` per layer
(``_mx_common.build_gemm_config``). The bias is added OUTSIDE the low-precision GEMM, in the compute dtype,
because the MX GEMMs take none.

Needs a Primus-Turbo whose ``gemm_fp8`` takes an MXFP4 backward (``dgrad_format`` and ``wgrad_format``
``E2M1_X2``), which AMD-AGI/Primus-Turbo#800 and #826 add. The swap refuses one without it.

How it differs from the others that share the name or the seam:
  * the FP8 swap in its MX mode (``primus_turbo.fp8_linear_granularity: mx_blockwise``) runs all three GEMMs
    in MXFP8, and the Primus-Turbo MXFP4 swap runs all three in MXFP4, or MXFP4 with an FP8 backward;
  * the TorchTitan backend's MX linear lives in another backend, reads that backend's own job config, and
    runs MXFP8 in all three GEMMs.

Uses the same seam as every other precision -- see ``_common.py`` for the seam and the precedence selector,
and ``_mx_common.py`` for the settings, the configuration and the rule for which layers convert.

Settings (module config, ``primus_turbo:`` section). Any other value, and any combination of forward and
backward that is not listed, raises at swap time:
  mx_linear: false                 enable the swap (default off = no-op)
  mx_forward: mxfp8                mxfp8 only in this version
  mx_backward: mxfp4               mxfp4 only
  mx_scale_rounding_mode: 1        0, 1 or 2; the E8M0 scale rule of the MXFP4 quantizers of the backward
  mx_gemm_backend: flydsl          flydsl only; the default library of every GEMM
  mx_keep_bf16: [condition_embedder.]
                                   name prefixes kept in bf16, as a list or a comma-separated string, beyond
                                   AutoModel's own check and the multiple of 256 on both sides

Run it with ``PRIMUS_TURBO_AUTO_TUNE=0`` and ``PRIMUS_TURBO_STRICT_DISPATCH=1``: the first keeps repeated
runs identical, and the second turns a silent fallback to another library into an error. The layer sets
neither, because Primus-Turbo caches them process-wide at their first read. The library itself needs no
variable: ``mx_gemm_backend`` sets the ``default_backend`` of every GEMM the layer calls. Primus-Turbo's GEMM
backend setting, made in code or in ``PRIMUS_TURBO_GEMM_BACKEND``, overrides ``mx_gemm_backend``, and the
swap warns when it does.

Leave ``model.transformer_engine_fp8`` off: it would wrap the swapped layers in TE's FP8 autocast as well.

Primus-Turbo is imported inside functions, never at module level: the selector's discovery imports every
module of this package in every AutoModel run, and importing Primus-Turbo's quantization configs initialises
the device.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn as nn

from primus.backends.automodel.quantization import _common, _mx_common

logger = logging.getLogger(__name__)

# Registration lives in _mx_common so that the selector works without torch; re-exported here because this is
# where a reader looks for it.
BACKEND_NAME = _mx_common.BACKEND_NAME
_LOG_PREFIX = "[PrimusTurbo-MX]"


class MXLinear(nn.Linear):
    """Linear whose forward GEMM runs in MXFP8 and whose backward GEMMs run in MXFP4."""

    def __init__(self, in_features, out_features, bias=True, settings=None, **kwargs):
        super().__init__(in_features, out_features, bias, **kwargs)
        self.settings = settings if settings is not None else _mx_common.resolve_settings()
        # One configuration per layer, built once: it is a small immutable record that the operation reads.
        self.gemm_config = _mx_common.build_gemm_config(self.settings)
        # Replaced by the full module path when the swap builds the layer, so an error names it.
        self.layer_name = type(self).__name__

    def _gemm_2d(self, x):
        """The MX GEMM of ``x`` against the weight, without the bias, as ``[tokens, out_features]``."""
        if x.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16 or x.device != self.weight.device:
            raise ValueError(
                f"{self.layer_name}: the MX linear needs BF16 operands on one device, got "
                f"x={x.dtype} on {x.device} and weight={self.weight.dtype} on {self.weight.device}"
            )
        from primus_turbo.pytorch.ops import gemm_fp8

        # The operation raises on a non-contiguous operand instead of copying it.
        x_2d = x.reshape(-1, self.in_features).contiguous()
        return gemm_fp8(
            x_2d, self.weight, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=self.gemm_config
        )

    def forward_no_bias(self, x):
        """The forward without its bias add, for a caller that fuses the bias into the op that follows and
        then owns the bias and its gradient: the FLUX q/k norm + RoPE op, with ``flux_qkv_bias_in_op``."""
        out = self._gemm_2d(x)
        return out.view(*x.shape[:-1], self.out_features)

    def forward(self, x):
        out = self._gemm_2d(x)
        if self.bias is not None:
            # Outside the low-precision GEMM, in the compute dtype.
            out = out + self.bias
        return out.view(*x.shape[:-1], self.out_features)

    def extra_repr(self):
        return f"{super().extra_repr()}, forward={self.settings.forward}, backward={self.settings.backward}"


def replace_linears(module, module_name: str, *, fp8_safe_only: bool = False) -> int:
    """Drop-in replacement for AutoModel's TE swap, using ``MXLinear``.

    ``fp8_safe_only`` is accepted for signature compatibility with the symbol being replaced and is ignored:
    the conversion rule is always applied. Returns the number of layers converted.

    The settings are checked here first, then the Primus-Turbo operation and the fields of its configuration,
    all before the walk, because an exception here stops the run. Whether the device supports MX is
    Primus-Turbo's to check: an unsupported GPU fails at the first forward, with the operation's own reason.
    After the walk, and only if a layer was converted, the swap warns when Primus-Turbo's own GEMM backend
    setting or its auto-tune moves the GEMMs off ``mx_gemm_backend``. A malformed setting raises there.
    """
    settings = _mx_common.resolve_settings()
    _mx_common.require_turbo()

    def factory(linear):
        return MXLinear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            settings=settings,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )

    def should_convert(name, linear):
        return _mx_common.is_mx_training_safe_linear(name, linear, settings.keep_bf16)

    converted, kept = _common.replace_linears(
        module,
        module_name,
        factory=factory,
        should_convert=should_convert,
        already_converted=(MXLinear,),
        log_prefix=_LOG_PREFIX,
    )
    for name, child in module.named_modules():
        if isinstance(child, MXLinear):
            child.layer_name = f"{module_name}.{name}"

    logger.info(
        "%s %s: %d -> MXLinear, %d kept in bf16 (forward=%s backward=%s "
        "scale_rounding_mode=%d gemm_backend=%s keep_bf16=%s)",
        _LOG_PREFIX,
        module_name,
        converted,
        kept,
        settings.forward,
        settings.backward,
        settings.scale_rounding_mode,
        settings.gemm_backend,
        ",".join(settings.keep_bf16) or "none",
    )
    if converted:
        _mx_common.warn_if_backend_overridden(settings.gemm_backend, _LOG_PREFIX)
    return converted


def install(model_config: Optional[Any] = None) -> bool:
    """Rebind AutoModel's TE swap symbol to the MX swap (see ``_common.install_linear_swap``)."""
    _common.install_linear_swap(replace_linears, _LOG_PREFIX, model_config)
    return True
