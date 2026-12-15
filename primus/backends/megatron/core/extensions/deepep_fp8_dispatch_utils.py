###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Parts of ``turbo_deepep_fp8_dispatch`` that need only torch (docs/features/turbo_deepep_fp8_dispatch.md).

- ``local_amax`` / ``ep_amax``: the abs-max the FP8 dispatch casts with, all-reduced (MAX) over the
  dispatcher's TP x EP group. Every rank calls it once per FP8 dispatch; a rank with no tokens
  contributes 0 instead of failing before the collective, which would leave the others waiting in it.
- ``require_turbo_internals``: the FP8 dispatch calls Primus-Turbo functions that are not part of
  its public ops (the dispatch, permute and quantize kernels). A Primus-Turbo without them, or with
  other keyword names, is refused when the dispatcher is built, with the names that are missing,
  instead of failing in the first forward.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Iterable, List, Mapping, Tuple

import torch
import torch.distributed as dist

# module -> names the FP8 dispatch (its forward and backward) imports from it
FP8_DISPATCH_TURBO_SYMBOLS: Mapping[str, Tuple[str, ...]] = {
    "primus_turbo.pytorch.core.backend": ("BackendType",),
    "primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils": ("group_offs_from_lens",),
    "primus_turbo.pytorch.kernels.moe.moe_dispatch_combine_impl": ("moe_dispatch_impl", "moe_combine_impl"),
    "primus_turbo.pytorch.kernels.moe.moe_permute_impl": (
        "moe_permute_impl",
        "moe_permute_process_impl",
        "moe_unpermute_impl",
    ),
    "primus_turbo.pytorch.kernels.quantization.quantization_impl": ("quantize_fp8_tensorwise_pad_impl",),
    "primus_turbo.pytorch.ops.utils": ("_get_fp8_dtype",),
}

# (module, function) -> keyword arguments the FP8 forward dispatch passes by name
FP8_DISPATCH_TURBO_KWARGS: Mapping[Tuple[str, str], Tuple[str, ...]] = {
    ("primus_turbo.pytorch.kernels.quantization.quantization_impl", "quantize_fp8_tensorwise_pad_impl"): (
        "k_align",
        "amax_partials",
    ),
    ("primus_turbo.pytorch.kernels.moe.moe_dispatch_combine_impl", "moe_dispatch_impl"): (
        "topk_idx",
        "token_weights",
        "num_experts",
        "async_finish",
        "allocate_on_comm_stream",
        "num_worst_tokens",
    ),
}


def local_amax(x: torch.Tensor) -> torch.Tensor:
    """Abs-max of ``x`` as a one-element float32 tensor; 0 when ``x`` is empty."""
    if x.numel() == 0:
        return torch.zeros(1, dtype=torch.float32, device=x.device)
    lo, hi = torch.aminmax(x.detach())
    return torch.maximum(hi, lo.neg()).float().reshape(1)


def ep_amax(x: torch.Tensor, group) -> torch.Tensor:
    """Abs-max of ``x`` over every rank of ``group``, as a one-element float32 tensor."""
    amax = local_amax(x)
    dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=group)
    return amax


def missing_turbo_internals(
    symbols: Mapping[str, Iterable[str]], kwargs: Mapping[Tuple[str, str], Iterable[str]] = None
) -> List[str]:
    """The ``module.name`` (and ``module.name(keyword=)``) of ``symbols`` and ``kwargs`` that cannot
    be imported or that do not take that keyword. Empty when everything is there."""
    missing = []
    for module_name, names in symbols.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001  ImportError, or whatever the package raises at import
            missing.extend(f"{module_name}.{name} ({type(exc).__name__}: {exc})" for name in names)
            continue
        missing.extend(f"{module_name}.{name}" for name in names if not hasattr(module, name))
    for (module_name, name), keywords in (kwargs or {}).items():
        try:
            func = getattr(importlib.import_module(module_name), name)
        except Exception:  # noqa: BLE001
            continue  # listed above with the reason
        try:
            params = inspect.signature(func).parameters
        except (TypeError, ValueError):
            continue  # a builtin without a signature: nothing to check
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            continue
        missing.extend(f"{module_name}.{name}({kw}=)" for kw in keywords if kw not in params)
    return missing


def require_turbo_internals(
    option: str,
    symbols: Mapping[str, Iterable[str]],
    kwargs: Mapping[Tuple[str, str], Iterable[str]] = None,
) -> None:
    """Raise a ``RuntimeError`` that names ``option`` and what is missing, if anything is."""
    missing = missing_turbo_internals(symbols, kwargs)
    if missing:
        raise RuntimeError(
            f"{option}=True calls Primus-Turbo internals that the installed Primus-Turbo does not have: "
            f"{', '.join(missing)}. Install Primus-Turbo at b7898205 (PRIMUS_TURBO_COMMIT in "
            f".github/workflows/ci.yaml) or later, or set {option}=False."
        )
