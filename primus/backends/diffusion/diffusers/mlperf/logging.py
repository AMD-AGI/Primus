###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The MLPerf log (``mllog``) and the v6.1 disclosure keys for the diffusers path.

``mlperf_logging`` is imported lazily (:func:`open_logger`), so the package is only needed in MLPerf mode. The wrapper
:class:`MLLog` takes any object with ``start`` / ``end`` / ``event`` and a constants namespace, which is how the tests
drive it with a fake logger.

Disclosure (the MLPerf 6.1 ruleset keys of the native Flux launcher): the lowest numerical precision used for the
linears, the attention and the communication is **derived** from the run's options, not typed by hand:

* linear: ``primus_diffusion_precision.linear`` (``bf16`` -> ``bfloat16``, ``fp8`` and ``mxfp8`` -> ``fp8``,
  ``mxfp4`` -> ``mxfp4``);
* attention: ``fp8`` for ``primus_diffusion_attention.backend: fp8``, else ``bfloat16``;
* communication: the lowest of the parameter all-gather dtype (bfloat16 with ``primus_diffusion_parallel.bf16_all_gather``,
  else the module's own parameter dtype), the gradient reduce dtype (``primus_diffusion_parallel.reduce_dtype``, float32 by
  default) and, with ``primus_diffusion_precision.mxfp6_prequant_gather``, the payload of the pre-quantized gather (FSDP2 or
  ``sharding: zero1_flat``): the
  gathered weights are the MXFP6 forward packs and the MXFP4 gradient packs (the key needs ``mxfp6_backward: mxfp4``), or,
  with ``mxfp6_fprop_weight: mxfp4``, the MXFP4 forward packs and the MXFP4 gradient packs, so the lowest precision on the wire
  is ``mxfp4`` either way. From ``fprop_switch_step`` the forward runs in ``fprop_after_switch`` (tensorwise FP8 for an A6W4
  linear; for an MXFP4 linear its ``mxfp4_backward``, fp8 or bf16): a higher precision than before the switch. The A6W4 backward
  stays MXFP4 and the pre-quantized gather carries FP8 rows of the weight next to the same MXFP4 gradient planes, so both
  disclosed values, the lowest over the run, are those of the run before the switch. Options the derivation does not know are
  refused
  (:func:`check_understood`).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

# mlperf_logging 6.1.0 ruleset (the enum of the three lowest_numerical_precision_* keys)
ALLOWED_NUMERICAL_PRECISIONS = frozenset(
    {
        "fp64", "fp32", "tf32", "fp16", "fp8", "mxfp6", "nvfp4", "mxfp4", "bfloat16",
        "Graphcore FLOAT 16.16", "int8", "uint8", "int4", "uint4",
    }
)  # fmt: skip

_LINEAR = {"bf16": "bfloat16", "fp8": "fp8", "mxfp8": "fp8", "mxfp6": "mxfp6", "mxfp4": "mxfp4"}
_DTYPE = {
    "float32": "fp32",
    "bfloat16": "bfloat16",
}  # parameter dtypes whose all-gather the derivation understands
#: the options of the sections the derivation reads that it accounts for; any other loaded key could change a
#: precision, so the disclosure is refused instead of guessed
UNDERSTOOD_KEYS = {
    # the reshard keys only move memory (the perf policy resolves them by default), no value is rounded differently
    "primus_diffusion_parallel": {
        "activation_checkpointing", "reshard_after_forward", "bf16_all_gather",
        "reshard_root_after_forward", "no_reshard_units",
        "ddp_bucket_cap_mb",  # the DDP bucket size: precision-neutral
        # transport of the same parameter bytes (RCCL copy-engine all-gather): no value is rounded differently
        "all_gather_backend", "sdma_modules",
        # which tensors are replicated or partitioned, not their dtype: the gather and reduce dtypes are derived below
        "sharding",
        # the gradient reduce-scatter dtype, read by the derivation
        "reduce_dtype",
        # zero1_flat bucket layout and the batched gradient copy-in: the same bf16 bytes, no value is rounded differently
        "flat_bucket_size_mb", "flat_small_grad_bytes",
        # where the same bf16 gradients are written (the flat buffer's ``main_grad``) and how the sharded masters are stepped (stock,
        # overlapped or fused): no gather or reduce dtype changes
        "flat_fused_wgrad", "flat_optimizer",
        # the parameter storage dtype: read from the module by the derivation, so no option changes what it reports
        "param_dtype",
    },
    "primus_diffusion_precision": {
        "linear", "fp8_granularity", "fp8_format", "mxfp4_backward", "mxfp6_backward", "mxfp6_backend", "mxfp4_gradient_sr", "mxfp4_preshuffle",
        # the A6W4 forward multiplies MXFP4 weights, which makes the linear's lowest precision mxfp4 by itself: the disclosure reads this key
        "mxfp6_fprop_weight",
        "mxfp4_sensitive_layers", "mxfp4_sensitive_start", "mxfp4_sensitive_end", "mxfp4_sensitive_precision",
        "autocast_dtype",  # bf16 is the recipe; the run check refuses a non-bf16 engine, so fp32 never starts a run
        # the weights are gathered as MXFP6 / MXFP4 packs: accounted for in the ``comm`` derivation
        "mxfp6_prequant_gather",
        # the A6W4 gather's payload format (uint8 views or bf16 views of the same shard bits): no value is rounded differently
        "mxfp6_prequant_gather_one_pass_copy_out",
        # from ``fprop_switch_step`` the forward runs in ``fprop_after_switch`` (tensorwise FP8 for an A6W4 linear, scaled as
        # ``fprop_switch_scaling``; for an MXFP4 linear its ``mxfp4_backward``, fp8 or bf16), a higher precision than before it: the A6W4
        # backward stays MXFP4 and the A6W4 gather keeps the MXFP4 gradient planes next to the FP8 rows, so the lowest ``linear`` and
        # ``comm`` precisions over the run are those of the run before the switch
        "fprop_switch_step", "fprop_after_switch", "fprop_switch_scaling",
    },
    "primus_diffusion_attention": {"backend", "deterministic"},
}  # fmt: skip
_RANK = {"fp32": 3, "bfloat16": 2, "mxfp6": 1, "mxfp4": 0}  # lower = lower precision


def check_understood(sections: Mapping[str, Mapping[str, Any]]) -> None:
    """Raise when a loaded option of a section the disclosure reads is one this derivation does not know."""
    for section, known in UNDERSTOOD_KEYS.items():
        unknown = sorted(set(sections.get(section) or {}) - known)
        if unknown:
            raise ValueError(
                f"{section}.{', '.join(unknown)}: the MLPerf precision disclosure does not account for this option "
                "(it could lower the precision of a linear, the attention or the communication); extend "
                "mlperf/logging.py before running MLPerf mode with it"
            )


def derived_precisions(
    precision_linear: str,
    attention_backend: str,
    bf16_all_gather: bool,
    param_dtype: str = "float32",
    mxfp6_backward: str = "mxfp6",
    mxfp6_fprop_weight: str = "mxfp6",
    mxfp6_prequant_gather: bool = False,
    reduce_dtype: str = "float32",
) -> Dict[str, str]:
    """``{"linear", "attn", "comm"}`` lowest numerical precisions (see the module docstring); checked against the enum.

    ``comm`` is the lowest of the parameter all-gather dtype (bfloat16 with ``bf16_all_gather`` true or ``blocks``, else the module's own
    parameter dtype ``param_dtype``), the gradient reduce dtype ``reduce_dtype`` and, with ``mxfp6_prequant_gather``, the
    payload of the pre-quantized gather (``mxfp4``: it carries the MXFP4 gradient pack). An ``mxfp6`` linear with
    ``mxfp6_backward: mxfp4`` runs MXFP4 GEMMs in its backward, and one with ``mxfp6_fprop_weight: mxfp4`` multiplies MXFP4
    weights in its forward: either makes its lowest linear precision ``mxfp4`` (each on its own, so that no refusal between
    the two options is what the disclosure depends on).
    """
    if precision_linear not in _LINEAR:
        raise ValueError(f"unknown primus_diffusion_precision.linear {precision_linear!r}")
    if param_dtype not in _DTYPE:
        raise ValueError(
            f"the parameter dtype {param_dtype!r} has no known disclosure value ({sorted(_DTYPE)})"
        )
    if reduce_dtype not in _DTYPE:
        raise ValueError(
            f"the reduce dtype {reduce_dtype!r} has no known disclosure value ({sorted(_DTYPE)})"
        )
    if mxfp6_prequant_gather and precision_linear != "mxfp6":
        raise ValueError(
            "mxfp6_prequant_gather gathers MXFP6 packs: it needs primus_diffusion_precision.linear: mxfp6"
        )
    wire = ["bfloat16" if bf16_all_gather else _DTYPE[param_dtype], _DTYPE[reduce_dtype]]
    if mxfp6_prequant_gather:
        wire.append("mxfp4")
    out = {
        "linear": (
            "mxfp4"
            if precision_linear == "mxfp6" and "mxfp4" in (mxfp6_backward, mxfp6_fprop_weight)
            else _LINEAR[precision_linear]
        ),
        "attn": "fp8" if attention_backend == "fp8" else "bfloat16",
        "comm": min(wire, key=_RANK.__getitem__),
    }
    bad = {k: v for k, v in out.items() if v not in ALLOWED_NUMERICAL_PRECISIONS}
    if bad:
        raise ValueError(f"MLPerf 6.1 does not allow these lowest-precision values: {bad}")
    return out


def disclosure(
    *,
    precisions: Mapping[str, str],
    tensor_parallelism: int,
    pipeline_parallelism: int,
    context_parallelism: int,
    expert_parallelism: int,
    micro_batch_size: int,
    config_filename: str,
) -> Dict[str, object]:
    """The 6.1 disclosure events in compliance-log order (same keys and order as the native launcher helper)."""
    out: Dict[str, object] = {
        f"lowest_numerical_precision_in_{part}": precisions[part] for part in ("linear", "attn", "comm")
    }
    out["tensor_parallelism"] = int(tensor_parallelism)
    out["pipeline_parallelism"] = int(pipeline_parallelism)
    out["context_parallelism"] = int(context_parallelism)
    out["expert_parallelism"] = int(expert_parallelism)
    out["micro_batch_size"] = int(micro_batch_size)
    out["config_filename"] = config_filename
    return out


class MLLog:
    """Thin wrapper over an mllog logger and its ``constants`` module; ``None`` metadata is omitted."""

    def __init__(self, logger: Any, constants: Any):
        self._logger, self.c = logger, constants

    def _kw(self, key, value, metadata):
        kw = {"key": key}
        if value is not None:
            kw["value"] = value
        if metadata is not None:
            kw["metadata"] = metadata
        return kw

    def start(self, key: str, value: Any = None, metadata: Optional[dict] = None) -> None:
        self._logger.start(**self._kw(key, value, metadata))

    def end(self, key: str, value: Any = None, metadata: Optional[dict] = None) -> None:
        self._logger.end(**self._kw(key, value, metadata))

    def event(self, key: str, value: Any = None, metadata: Optional[dict] = None) -> None:
        self._logger.event(**self._kw(key, value, metadata))


def import_mllog():
    """``(mllog, constants)`` from ``mlperf_logging``; a clear error when the package is missing."""
    try:
        from mlperf_logging import mllog
        from mlperf_logging.mllog import constants
    except ImportError as exc:
        raise ImportError(
            "primus_diffusion_mlperf.enable needs the `mlperf_logging` package "
            "(pip install -r requirements.txt of Primus, or pip install mlperf-logging)"
        ) from exc
    return mllog, constants


def open_logger(output_file: str, mllog: Any = None, constants: Any = None) -> MLLog:
    """Configure mllog to write ``output_file`` and return the wrapper (``default_stack_offset=2``: the library default is 1 and the wrapper adds one frame, so file / line name the callback line).

    ``mllog.config(filename=...)`` adds a file handler to the shared logger on every call, so a second call in one
    process (two runs, a test) would write every line twice, and to the first run's file too. The file handlers an
    earlier call added are removed first; nothing else adds one to this logger."""
    if mllog is None:
        mllog, constants = import_mllog()
    shared = getattr(mllog.get_mllogger(), "logger", None)
    for handler in [h for h in getattr(shared, "handlers", ()) if isinstance(h, logging.FileHandler)]:
        shared.removeHandler(handler)
        handler.close()
    mllog.config(filename=output_file, default_stack_offset=2)
    return MLLog(mllog.get_mllogger(), constants)
