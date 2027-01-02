###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The ``primus_diffusion_precision`` options: which linear precision to run and how.

Torch-free, so the choices are validated (and a typo fails) before Primus-Turbo is touched.

``linear``            ``bf16`` (default, no swap) | ``fp8`` | ``mxfp8`` | ``mxfp6`` | ``mxfp4``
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
``mxfp6_backward``    ``mxfp6`` (default, MXFP6 in all three passes) | ``mxfp4``: format of both backward GEMMs of an
                      ``mxfp6`` linear. ``mxfp4`` is the MXFP6-forward / MXFP4-backward recipe, expressed as
                      ``dgrad_format`` / ``wgrad_format`` on Turbo's ``Float6QuantConfig`` (it needs a Primus-Turbo that has
                      them); the MXFP4 operands are written by Turbo's MXFP6 packers (round to nearest, no preshuffle
                      choice), so ``mxfp4_gradient_sr`` and ``mxfp4_preshuffle`` do not apply to them
``mxfp6_fprop_weight`` (experimental, like Turbo's ``fprop_weight_format`` it sets) ``mxfp6`` (default, the A6W6 forward) | ``mxfp4``: format of the weight in the forward GEMM of an ``mxfp6``
                      linear. ``mxfp4`` is the A6W4 forward (an MXFP6 activation by an MXFP4 weight, both on Turbo's 16-point
                      Hadamard along K), expressed as ``fprop_weight_format=E2M1_X2`` on Turbo's ``Float6QuantConfig`` (it
                      needs a Primus-Turbo that has the field). The recipe's backward is MXFP4 on the same Hadamard, so it
                      needs ``mxfp6_backward: mxfp4``; Turbo's A6W4 GEMMs are FlyDSL kernels, so ``mxfp6_backend`` is
                      ``default`` or ``flydsl``. The Flux fused MLP keys (``primus_diffusion_flux.fused_mlp`` /
                      ``fused_single_mlp`` / ``fused_single_act_pack``, and the keys that ride on them) run Turbo's A6W4
                      branches of ``mlp_fp6`` / ``mlp_proj_fp6`` under it; the single block keeps ``proj_out`` whole there.
                      ``mxfp6_prequant_gather`` takes it under FSDP2 (A6W4 shard packs,
                      ``distributed/mx6_prequant_gather.py``); ``primus_diffusion_parallel.sharding: zero1_flat`` is refused
                      with it (the zero1_flat buckets have no A6W4 weight kind, and Turbo's A6W4 ops write no weight
                      gradient into ``main_grad``). Every ``mxfp6`` linear takes it; Turbo's
                      A6W4 operand rules need ``in_features`` a multiple of 1024 and ``out_features`` a multiple of 256 (a
                      256-aligned linear that is not is refused, not left in A6W6)
``mxfp6_backend``     ``default`` (Turbo's built-in MXFP6 backend) | ``flydsl`` | ``aiter`` | ``flydsl_hybrid``: the
                      ``Float6QuantConfig.default_backend`` of an ``mxfp6`` linear (a default, not a pin)
``mxfp4_gradient_sr`` false: stochastic rounding of the backward gradient quantization
``mxfp4_preshuffle``  true: preshuffled layout; selects AITER (needs 256-aligned features) over HIPBLASLT (128)
``mxfp4_sensitive_layers``   false: keep a band of blocks above MXFP4
``mxfp4_sensitive_start`` / ``_end``  2 / 8: leading / trailing blocks of each ``*blocks`` list in the band
``mxfp4_sensitive_precision``  ``tw_fp8`` (default) | ``bf16``: what the band runs in (tw_fp8 also needs the
                              model's ``fp8`` capability)

``groups``            ``{group: mode}`` (mapping, first listed group wins): run the named groups of the model's linears
                      (``model.precision_groups()``, FQN globs) in ``mode`` (``fp8`` | ``mxfp8`` | ``mxfp6`` | ``mxfp4`` | ``bf16``)
                      instead of ``linear``; unlisted eligible linears keep ``linear``. ``linear`` must not be bf16 then.
``fprop_switch_step`` 0 (off): the step from which the forwards of the MXFP4 linears and of the A6W4 linears (``mxfp6`` with
                      ``mxfp6_fprop_weight: mxfp4``) run in ``fprop_after_switch``; steps ``0 .. N-1`` run the original forward
``fprop_after_switch`` ``fp8`` (default) | ``bf16``. An MXFP4 linear keeps its backward, so it must equal ``mxfp4_backward`` (a
                      forward-only switch with an MXFP4 backward needs one op with per-pass precision in tensorwise fp8 or bf16, and
                      Turbo has none for an MXFP4 linear: refused). The A6W4 linears switch to Turbo's tensorwise FP8 forward with the
                      same MXFP4 backward as the A6W4 one (``Float8QuantConfig(TENSORWISE, dgrad_format=wgrad_format=E2M1_X2)``, the
                      native recipe), so for them only ``fp8`` exists; ``bf16`` is refused
``fprop_switch_scaling`` ``delayed`` (default, the only value): the scale of the FP8 forward of the A6W4 switch, the native recipe's.
                      Every step casts the activation and the weight of each linear with the scales Turbo's ``DelayedScaling.step()``
                      made from the previous step's maxima, with no maximum measured before the cast. Turbo has no tensorwise FP8
                      forward with an MXFP4 backward on dynamic scales, so ``dynamic`` is refused. Refused unless an A6W4 linear switches
                      (it would be ignored)
                      The Flux fused MLP keys (``fused_mlp``, ``fused_single_mlp``, ``fused_single_act_pack``, ``fused_linear1`` and the
                      keys that ride on them) may be on with the A6W4 switch: they run Turbo's fused A6W4 ops for steps ``0 .. N-1`` and are
                      off from step ``N`` on, where the blocks run the stock expression over the linears in FP8 (``turbo.forward_switched``).
                      With ``mxfp6_prequant_gather: true`` the weights' FSDP2 gather changes with the switch: A6W4 payloads before it, FP8 payloads
                      (the weight's current global amax as the scale, not a delayed one) after it (``distributed/mx6_prequant_switch.py``)
``eval_precision``    ``same`` (default) | ``bf16``: forward precision of the quantized linears in evaluation mode.
                      After the A6W4 switch, ``same`` evaluates in FP8 on the scales of the last training step, the MLPerf evaluation
                      stepping them after each batch, and the pass puts them back when it ends (validation sampling and the MLPerf
                      evaluation; ``quantization/schedule.py``)
``autocast_dtype``    ``bf16`` (default) | ``fp32``: the compute dtype over the fp32 master weights; ``fp32`` turns
                      autocast off (fp32 compute). Refused with a low-precision linear (they quantize bf16
                      activations) and, at setup, with the options that need bf16 autocast and with bf16 parameter
                      storage, which runs no autocast (:meth:`Precision.validate_autocast_compat`)
``mxfp6_prequant_gather``  false (default): pack each FSDP2 shard of the ``mxfp6`` linears' weights on the all-gather stream and
                      gather the MXFP6 / MXFP4 packs instead of the bf16 weight (``distributed/mx6_prequant_gather.py``). The
                      gathered packs are bit for bit those the forward packs from the bf16 weight (an eager run is bitwise the
                      same with and without the key; per-block ``torch.compile`` is equal to compile noise only). Needs ``linear: mxfp6`` with
                      ``mxfp6_backward: mxfp4`` and ``mxfp6_backend: flydsl_hybrid`` (the two packs it carries; the A6W4
                      forward, ``mxfp6_fprop_weight: mxfp4``, carries the forward and dgrad MXFP4 packs on ``default`` or
                      ``flydsl``), no ``eval_precision: bf16`` (the quantized weight has no bf16 copy), and, in ``primus_diffusion_parallel``,
                      FSDP2 with ``bf16_all_gather: blocks`` or ``true``
``mxfp6_prequant_gather_one_pass_copy_out``  true (default): the A6W4 FSDP2 gather (``mxfp6_fprop_weight: mxfp4``) hands FSDP2
                      uint8 payloads that Primus-Turbo's one-pass all-gather output function copies out, installed after the
                      FSDP wrapping (``distributed/mx6_prequant_gather.py``), and a weight needs shards of 32 rows instead of 64.
                      The bytes are those of the bf16 payloads. A Turbo or torch with no way to install it keeps the bf16 payloads
                      (and warns) when the key is left at its default, and refuses an explicit true; false keeps them everywhere.
                      Refused unless ``mxfp6_prequant_gather: true`` and ``mxfp6_fprop_weight: mxfp4`` are on (an explicit value
                      would be ignored). Refused false with the A6W4 -> FP8 switch: the FP8 gather of a torch with AllGatherInput has no bf16 payloads
                      (the check does not look at the torch)

Capabilities a mode needs: ``fp8`` -> ``fp8``; ``mxfp8``, ``mxfp6`` and ``mxfp4`` -> ``mx`` and the format itself in the
model's ``mx_formats`` (a model that declares ``mx`` alone covers every MX format). An ``mxfp6`` linear with
``mxfp6_backward: mxfp4`` also runs MXFP4 GEMMs, so it needs ``mxfp4`` as well. An ``mxfp4`` linear whose backward runs in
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
#: the A6W4 FSDP2 gather's one-pass copy-out switch (a key of the ``mxfp6_prequant_gather`` family, default on): its name in the section, and
#: the path ``options`` reads. The distributed modules import ``ONE_PASS_KEY``; this is its only definition.
ONE_PASS_FIELD = "mxfp6_prequant_gather_one_pass_copy_out"
ONE_PASS_KEY = f"{SECTION}.{ONE_PASS_FIELD}"
#: read by name: the parallel section is not imported from here
SHARDING_KEY = "primus_diffusion_parallel.sharding"
options.declare(
    SECTION,
    "linear",
    "fp8_granularity",
    "fp8_format",
    "mxfp4_backward",
    "mxfp6_backward",
    "mxfp6_fprop_weight",
    "mxfp6_backend",
    "mxfp4_gradient_sr",
    "mxfp4_preshuffle",
    "mxfp4_sensitive_layers",
    "mxfp4_sensitive_start",
    "mxfp4_sensitive_end",
    "mxfp4_sensitive_precision",
    "groups",
    "fprop_switch_step",
    "fprop_after_switch",
    "fprop_switch_scaling",
    "eval_precision",
    "autocast_dtype",
    "mxfp6_prequant_gather",
    ONE_PASS_FIELD,
)

_GRANULARITY_REFUSED = (
    "Primus-Turbo's rowwise FP8 GEMM can fault with an illegal memory access for small K or a single token, and "
    "blockwise FP8 was never validated on this path. Use fp8_granularity: tensorwise, or linear: mxfp8 / mxfp4."
)

MODES = ("bf16", "fp8", "mxfp8", "mxfp6", "mxfp4")
FP8_GRANULARITIES = ("tensorwise",)
FP8_FORMATS = ("e4m3", "e5m2", "hybrid")
BACKWARD_PRECISIONS = ("mxfp4", "fp8", "bf16")
MXFP6_BACKWARD_FORMATS = ("mxfp6", "mxfp4")
#: ``Float6QuantConfig.fprop_weight_format`` choices: ``mxfp6`` leaves it unset (E2M3, the A6W6 forward), ``mxfp4`` is E2M1_X2 (A6W4)
MXFP6_FPROP_WEIGHTS = ("mxfp6", "mxfp4")
#: ``Float6QuantConfig.default_backend`` choices; ``default`` leaves it unset (Turbo's built-in backend)
MXFP6_BACKENDS = ("default", "flydsl", "aiter", "flydsl_hybrid")
BAND_PRECISIONS = ("tw_fp8", "bf16")
GROUP_MODES = MODES  #: what a group may run in
AFTER_SWITCH = ("fp8", "bf16")
#: ``fprop_switch_scaling``: the scale of the A6W4 -> FP8 forward switch (Turbo's ``ScalingStrategy.DELAYED``, the only one its
#: tensorwise FP8 forward with an MXFP4 backward has)
FPROP_SWITCH_SCALINGS = ("delayed",)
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
#: Turbo's ``gemm_fp6`` needs M (tokens), N and K multiples of 256 because dgrad and wgrad write K and N as outputs
MXFP6_ALIGN = 256
#: The A6W4 forward (``mxfp6_fprop_weight: mxfp4``) needs ``in_features`` (the contraction K) a multiple of 1024 and
#: ``out_features`` (N) a multiple of 256 (Turbo's ``gemm_fp6`` A6W4 operand rules); M (tokens) is padded to 256 by the linear
A6W4_IN_ALIGN = 1024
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
    if key == "fprop_switch_scaling" and value == "dynamic":
        raise ValueError(
            f"{SECTION}.fprop_switch_scaling=dynamic is not supported: Turbo's tensorwise FP8 forward with an MXFP4 backward takes "
            "delayed scales only (ScalingStrategy.DELAYED); use delayed, the default"
        )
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
    mxfp6_backward: str = "mxfp6"
    mxfp6_fprop_weight: str = "mxfp6"
    mxfp6_backend: str = "default"
    mxfp4_gradient_sr: bool = False
    mxfp4_preshuffle: bool = True
    band: bool = False
    band_start: int = 2
    band_end: int = 8
    band_precision: str = "tw_fp8"
    groups: Tuple[Tuple[str, str], ...] = ()
    fprop_switch_step: int = 0
    fprop_after_switch: str = "fp8"
    fprop_switch_scaling: str = "delayed"
    eval_precision: str = "same"
    autocast_dtype: str = "bf16"
    mxfp6_prequant_gather: bool = False
    mxfp6_prequant_gather_one_pass_copy_out: bool = True

    @classmethod
    def from_options(cls) -> "Precision":
        p = cls(
            linear=_choice("linear", "bf16", MODES),
            fp8_granularity=_choice("fp8_granularity", "tensorwise", FP8_GRANULARITIES),
            fp8_format=_choice("fp8_format", "e4m3", FP8_FORMATS),
            mxfp4_backward=_choice("mxfp4_backward", "mxfp4", BACKWARD_PRECISIONS),
            mxfp6_backward=_choice("mxfp6_backward", "mxfp6", MXFP6_BACKWARD_FORMATS),
            mxfp6_fprop_weight=_choice("mxfp6_fprop_weight", "mxfp6", MXFP6_FPROP_WEIGHTS),
            mxfp6_backend=_choice("mxfp6_backend", "default", MXFP6_BACKENDS),
            mxfp4_gradient_sr=options.flag(f"{SECTION}.mxfp4_gradient_sr"),
            mxfp4_preshuffle=options.flag(f"{SECTION}.mxfp4_preshuffle", True),
            band=options.flag(f"{SECTION}.mxfp4_sensitive_layers"),
            band_start=_count("mxfp4_sensitive_start", 2),
            band_end=_count("mxfp4_sensitive_end", 8),
            band_precision=_choice("mxfp4_sensitive_precision", "tw_fp8", BAND_PRECISIONS),
            groups=_groups(),
            fprop_switch_step=_count("fprop_switch_step", 0),
            fprop_after_switch=_choice("fprop_after_switch", "fp8", AFTER_SWITCH),
            fprop_switch_scaling=_choice("fprop_switch_scaling", "delayed", FPROP_SWITCH_SCALINGS),
            eval_precision=_choice("eval_precision", "same", EVAL_PRECISIONS),
            autocast_dtype=_choice("autocast_dtype", "bf16", AUTOCAST_DTYPES),
            mxfp6_prequant_gather=options.flag(f"{SECTION}.mxfp6_prequant_gather", False),
            mxfp6_prequant_gather_one_pass_copy_out=options.flag(ONE_PASS_KEY, True),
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
                "(fp8, mxfp8, mxfp6 or mxfp4); list a group as bf16 to keep it in high precision"
            )
        if "mxfp8" in self.modes_in_use() and self.fp8_format != "e4m3":
            raise ValueError(
                f"{SECTION}.fp8_format={self.fp8_format} is not supported with mxfp8 (linear or a group): "
                "MXFP8 runs e4m3; e5m2 and hybrid are validated for the tensorwise fp8 path only"
            )
        if self.mxfp6_backward != "mxfp6" and "mxfp6" not in self.modes_in_use():
            raise ValueError(
                f"{SECTION}.mxfp6_backward={self.mxfp6_backward} but no linear runs mxfp6 (set linear: "
                "mxfp6 or a groups entry with mxfp6)"
            )
        if self.mxfp6_backend != "default" and "mxfp6" not in self.modes_in_use():
            raise ValueError(
                f"{SECTION}.mxfp6_backend={self.mxfp6_backend} but no linear runs mxfp6 (set linear: "
                "mxfp6 or a groups entry with mxfp6)"
            )
        if self.mxfp6_fprop_weight != "mxfp6":
            self._validate_a6w4()
        if self.mxfp6_prequant_gather:
            self._validate_prequant_gather()
        if options.explicit(ONE_PASS_KEY) and not (
            self.mxfp6_prequant_gather and self.mxfp6_fprop_weight == "mxfp4"
        ):
            raise ValueError(
                f"{ONE_PASS_KEY} chooses the payload format of the A6W4 FSDP2 gather and would be ignored: it needs "
                f"{SECTION}.mxfp6_prequant_gather: true and {SECTION}.mxfp6_fprop_weight: mxfp4"
            )
        modes = self.modes_in_use()
        if self.mxfp4_gradient_sr and "mxfp6" in modes and not self._other_fp4_backward():
            raise ValueError(
                f"{SECTION}.mxfp4_gradient_sr applies to the MXFP4 backward of mxfp4 linears; "
                "the backward of an mxfp6 linear (MXFP6, or the MXFP4 operands Turbo's MXFP6 packers write) "
                "rounds to nearest, so no linear would use it"
            )
        if "mxfp6" in modes and "mxfp4" not in modes:
            # these keys act on mxfp4 linears only; accepting them next to mxfp6 would silently do nothing
            ignored = [
                k
                for k in (
                    "mxfp4_sensitive_layers",
                    "mxfp4_sensitive_start",
                    "mxfp4_sensitive_end",
                    "mxfp4_sensitive_precision",
                    "mxfp4_preshuffle",
                )
                if options.explicit(f"{SECTION}.{k}")
            ]
            if ignored:
                raise ValueError(
                    f"{SECTION}.{', '.join(ignored)} apply to mxfp4 linears only, and no linear runs mxfp4 "
                    "(an mxfp6 linear has no sensitive band, and Turbo's MXFP6 packers choose the FP4 layout); "
                    "remove the key or add an mxfp4 group"
                )
        if self.fprop_switch_step == 0:
            for key in ("fprop_after_switch", "fprop_switch_scaling"):
                if options.get(f"{SECTION}.{key}") is not None:
                    raise ValueError(f"{SECTION}.{key} is set but fprop_switch_step is 0 (off)")
            return
        if "mxfp4" not in self.modes_in_use() and not self.a6w4_forward:
            raise ValueError(
                f"{SECTION}.fprop_switch_step switches MXFP4 forwards, but no linear runs mxfp4 (nor the A6W4 forward: "
                "mxfp6 linears with mxfp6_fprop_weight: mxfp4)"
            )
        if "mxfp4" in self.modes_in_use() and self.fprop_after_switch != self.mxfp4_backward:
            raise ValueError(
                f"{SECTION}.fprop_after_switch={self.fprop_after_switch} with mxfp4_backward="
                f"{self.mxfp4_backward}: switching only the forward of an MXFP4 linear (keeping an MXFP4 "
                "backward) needs a Turbo op that runs the forward in tensorwise fp8 or bf16 with an MXFP4 backward; "
                "gemm_fp6 gives an MXFP6 forward with an MXFP4 backward, and no Turbo op gives this forward. Set "
                "mxfp4_backward to the same value."
            )
        if self.a6w4_forward:
            self._validate_a6w4_switch()
        elif options.get(f"{SECTION}.fprop_switch_scaling") is not None:
            raise ValueError(
                f"{SECTION}.fprop_switch_scaling is the scale of the A6W4 -> FP8 forward switch, and no linear runs the "
                "A6W4 forward (mxfp6 with mxfp6_fprop_weight: mxfp4), so it would be ignored: remove it"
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
            # the FP8 of an MXFP4 recipe (the sensitive band, the fp8 backward) is tensorwise hybrid, whatever fp8_format says;
            # without an MXFP4 linear neither runs, so there is no FP8 to name. The forward of the A6W4 linears after the
            # switch is another FP8 that fp8_format does not reach: E4M3 tensorwise (Turbo refuses a hybrid forward with an
            # MXFP4 backward)
            fixed = [
                name
                for name, on in (
                    ("the sensitive band", mx4 and self.band and self.band_precision == "tw_fp8"),
                    ("the fp8 backward", mx4 and self.mxfp4_backward == "fp8"),
                )
                if on
            ]
            runs = []
            if fixed:
                runs.append(f"the FP8 of {' and '.join(fixed)} is tensorwise hybrid, not this format")
            if self.a6w4_fp8_switch:
                runs.append(
                    "the forward of the A6W4 linears after fprop_switch_step is E4M3 tensorwise FP8, not this format"
                )
            why = "no fp8 or mxfp8 linear; " + "; ".join(runs) if runs else "no linear runs fp8 or mxfp8"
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

    def _validate_a6w4(self) -> None:
        """``mxfp6_fprop_weight: mxfp4`` (the A6W4 forward) needs Turbo's recipe around it: every combination Turbo has no
        kernel for is refused here, naming the key, rather than run as A6W6 (which would change the numerics).
        """
        key = f"{SECTION}.mxfp6_fprop_weight={self.mxfp6_fprop_weight}"
        if "mxfp6" not in self.modes_in_use():
            raise ValueError(
                f"{key} but no linear runs mxfp6 (set linear: mxfp6 or a groups entry with mxfp6)"
            )
        if self.mxfp6_backward != "mxfp4":
            raise ValueError(
                f"{key} is the A6W4 recipe, whose backward is MXFP4 on the same Hadamard: set "
                f"{SECTION}.mxfp6_backward: mxfp4 (got {self.mxfp6_backward})"
            )
        if self.mxfp6_backend not in ("default", "flydsl"):
            raise ValueError(
                f"{key}: Turbo's A6W4 GEMMs are FlyDSL kernels, so {SECTION}.mxfp6_backend must be default or flydsl "
                f"(got {self.mxfp6_backend})"
            )
        # the one refusal of the A6W4 forward on zero1_flat (its buckets have no A6W4 kind, Turbo's A6W4 ops no main_grad)
        if options.string(SHARDING_KEY, "zero3").lower() == "zero1_flat":
            raise ValueError(
                f"{key} with {SHARDING_KEY}: zero1_flat is not supported: the zero1_flat buckets have no A6W4 weight kind and "
                "Turbo's A6W4 ops write no weight gradient into main_grad. Run the A6W4 forward on FSDP2 "
                f"({SHARDING_KEY}: zero3 or zero2, with {SECTION}.mxfp6_prequant_gather: true), or "
                f"{SECTION}.mxfp6_fprop_weight: mxfp6 on zero1_flat"
            )

    def _validate_a6w4_switch(self) -> None:
        """``fprop_switch_step`` with the A6W4 forward: the linears switch to Turbo's tensorwise FP8 forward with the A6W4 MXFP4
        backward. Every combination that op has no recipe for is refused here, naming the key (the switch must not quietly not
        happen, or happen in another precision).
        """
        key = f"{SECTION}.fprop_switch_step={self.fprop_switch_step}"
        if self.fprop_after_switch != "fp8":
            raise ValueError(
                f"{key} with the A6W4 forward switches to Turbo's tensorwise FP8 forward with an MXFP4 backward: set "
                f"{SECTION}.fprop_after_switch: fp8 (got {self.fprop_after_switch}; there is no bf16 forward with an MXFP4 backward)"
            )
        if self.mxfp6_prequant_gather and not self.mxfp6_prequant_gather_one_pass_copy_out:
            raise ValueError(
                f"{key} with {SECTION}.mxfp6_prequant_gather: true gathers the weights as A6W4 payloads before the switch and as FP8 payloads "
                f"after it, and the FP8 payloads exist only as the uint8 ones of Turbo's one-pass copy-out on a torch whose FSDP2 has AllGatherInput "
                f"(this check does not look at the torch): {ONE_PASS_KEY}: false is refused (leave it at its default, true)"
            )

    @property
    def a6w4_forward(self) -> bool:
        """Whether some linear runs the A6W4 forward: ``mxfp6_fprop_weight: mxfp4`` acts on every ``mxfp6`` linear."""
        return self.mxfp6_fprop_weight == "mxfp4" and "mxfp6" in self.modes_in_use()

    @property
    def a6w4_fp8_switch(self) -> bool:
        """Whether the A6W4 linears switch to the FP8 forward at ``fprop_switch_step`` (validated to need ``fp8``)."""
        return self.fprop_switch_step > 0 and self.a6w4_forward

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

    def _validate_prequant_gather(self) -> None:
        """``mxfp6_prequant_gather`` carries the forward MXFP6 pack and the MXFP4 dgrad pack in the tilescale layout, and the
        weight has no bf16 copy: every other recipe is refused rather than run on a weight that cannot serve it.
        """
        key = f"{SECTION}.mxfp6_prequant_gather"
        if "mxfp6" not in self.modes_in_use():
            raise ValueError(
                f"{key} packs the weights of mxfp6 linears, but no linear runs mxfp6 (set linear: mxfp6)"
            )
        if self.mxfp6_backward != "mxfp4":
            raise ValueError(
                f"{key} carries the MXFP4 dgrad pack of each weight: set {SECTION}.mxfp6_backward: mxfp4 (got "
                f"{self.mxfp6_backward})"
            )
        # the A6W4 forward is checked by ``_validate_a6w4`` (default or flydsl: its FlyDSL kernels read the A6W4 planes as they are)
        if self.mxfp6_fprop_weight != "mxfp4" and self.mxfp6_backend != "flydsl_hybrid":
            raise ValueError(
                f"{key} carries the tilescale layout, which only the FLYDSL_HYBRID GEMMs read: set "
                f"{SECTION}.mxfp6_backend: flydsl_hybrid (got {self.mxfp6_backend})"
            )
        if self.eval_precision == "bf16":
            raise ValueError(
                f"{key} holds no bf16 copy of the weights, so {SECTION}.eval_precision: bf16 cannot run"
            )

    def _other_fp4_backward(self) -> bool:
        """Whether a non-mxfp6 linear runs an MXFP4 backward (the ones ``mxfp4_gradient_sr`` applies to)."""
        return "mxfp4" in self.modes_in_use()

    @property
    def enabled(self) -> bool:
        return self.linear != "bf16"

    def modes_in_use(self) -> Tuple[str, ...]:
        """The modes some linear may run in: ``linear`` and the group modes (``bf16`` omitted)."""
        modes = [self.linear] + [m for _, m in self.groups]
        return tuple(dict.fromkeys(m for m in modes if m != "bf16"))

    def required_capability(self) -> Optional[str]:
        """The ``Capabilities`` field a model must set for this mode (``None`` for bf16)."""
        return {"bf16": None, "fp8": "fp8", "mxfp8": "mx", "mxfp6": "mx", "mxfp4": "mx"}[self.linear]

    def capability_requests(self) -> Dict[str, bool]:
        """``registry.validate_requests`` entries for this mode: every capability it needs is requested.

        ``mxfp4`` with a tw_fp8 sensitive band also runs FP8 kernels (the band), and so does ``mxfp4`` with
        ``mxfp4_backward: fp8`` (tensorwise FP8 backward GEMMs), so both need ``fp8`` too. The MX formats
        of the GEMMs the run uses (``mxfp8``, ``mxfp6``, ``mxfp4``) are requested one by one, so a model that declares
        ``mx_formats`` refuses a recipe that runs a format it did not declare: an ``mxfp6`` linear whose backward is
        ``mxfp4`` runs MXFP4 GEMMs, so it requests ``mxfp4`` as well as ``mxfp6``."""
        modes = self.modes_in_use()
        band_fp8 = "mxfp4" in modes and self.band and self.band_precision == "tw_fp8"
        backward_fp8 = "mxfp4" in modes and self.mxfp4_backward == "fp8"
        switch_fp8 = self.fprop_switch_step > 0 and self.fprop_after_switch == "fp8"
        fp4_in_fp6 = "mxfp6" in modes and self.mxfp6_backward == "mxfp4"
        return {
            "fp8": "fp8" in modes or band_fp8 or backward_fp8 or switch_fp8,
            "mx": "mxfp8" in modes or "mxfp6" in modes or "mxfp4" in modes,
            "mxfp8": "mxfp8" in modes,
            "mxfp6": "mxfp6" in modes,
            "mxfp4": "mxfp4" in modes or fp4_in_fp6,
        }

    def feature_multiple(self) -> int:
        """Multiple ``in_features`` and ``out_features`` must have for the GEMMs of this mode (all three passes)."""
        if self.linear == "mxfp4":
            return AITER_K_MULTIPLE if self.mxfp4_preshuffle else FP4_ALIGN
        if self.linear == "mxfp8":
            return MXFP8_ALIGN
        if self.linear == "mxfp6":  # all three GEMMs, whatever the backward format
            return MXFP6_ALIGN
        return FP8_ALIGN

    def in_feature_multiple(self) -> int:
        """Multiple ``in_features`` (the contraction dim of the forward) must have: :meth:`feature_multiple`, except for
        the A6W4 forward of an ``mxfp6`` linear (``mxfp6_fprop_weight: mxfp4``), whose Turbo operand rules need 1024.
        """
        if self.linear == "mxfp6" and self.mxfp6_fprop_weight == "mxfp4":
            return A6W4_IN_ALIGN
        return self.feature_multiple()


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
