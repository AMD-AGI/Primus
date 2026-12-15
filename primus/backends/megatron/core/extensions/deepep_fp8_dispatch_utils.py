###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Parts of ``turbo_deepep_fp8_dispatch`` that need only torch (docs/features/turbo_deepep_fp8_dispatch.md).

- ``local_amax`` / ``ep_amax``: the abs-max the FP8 dispatch casts with, all-reduced (MAX) over the
  dispatcher's TP x EP group. Every rank calls it once per FP8 dispatch; a rank with no tokens
  contributes 0 instead of failing before the collective, which would leave the others waiting in it.
- ``EarlyEPAmax``: the hand-off of ``turbo_deepep_fp8_early_amax``, an EP amax all-reduce started
  before the router and taken by the dispatch.
- ``require_turbo_internals``: the FP8 dispatch calls Primus-Turbo functions that are not part of
  its public ops (the dispatch, permute and quantize kernels). A Primus-Turbo without them, or with
  other keyword names, is refused when the dispatcher is built, with the names that are missing,
  instead of failing in the first forward.
"""

from __future__ import annotations

import importlib
import inspect
import warnings
from typing import Iterable, List, Mapping, Optional, Tuple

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

# What turbo_deepep_fp8_dispatch_bwd adds: the combine's FP8 backward and fc2's grouped GEMM whose
# backward takes the FP8 gradient (a subclass of Turbo's FP8GroupedGemmTensorFunc).
FP8_DISPATCH_BWD_TURBO_SYMBOLS: Mapping[str, Tuple[str, ...]] = {
    "primus_turbo.pytorch.core.quantized_tensor": ("check_quantized_tensor",),
    "primus_turbo.pytorch.core.utils": ("is_gfx950",),
    "primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_fp8_impl": ("grouped_gemm_fp8_impl",),
    "primus_turbo.pytorch.ops.grouped_gemm_fp8": (
        "FP8GroupedGemmTensorFunc",
        "_grouped_gemm_fp8_variable_k_impl_wrapper",
    ),
}

FP8_DISPATCH_BWD_TURBO_KWARGS: Mapping[Tuple[str, str], Tuple[str, ...]] = {
    ("primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_fp8_impl", "grouped_gemm_fp8_impl"): (
        "trans_a",
        "trans_b",
        "out_dtype",
        "granularity",
        "num_cu",
        "default_backend",
        "n_real",
    ),
    ("primus_turbo.pytorch.ops.grouped_gemm_fp8", "_grouped_gemm_fp8_variable_k_impl_wrapper"): (
        "trans_a",
        "trans_b",
        "trans_c",
        "out_dtype",
        "granularity",
        "num_cu",
        "default_backend",
        "inplace_add_to_out",
        "out",
        "m_real",
        "n_real",
    ),
    ("primus_turbo.pytorch.kernels.moe.moe_dispatch_combine_impl", "moe_combine_impl"): (
        "async_finish",
        "allocate_on_comm_stream",
    ),
}

# The ctx fields of Turbo's FP8GroupedGemmTensorFunc.forward that the FP8-gradient backward reads.
FP8_GROUPED_GEMM_CTX_FIELDS: Tuple[str, ...] = (
    "trans_a",
    "trans_b",
    "config",
    "out_dtype",
    "num_cu",
    "k_real",
    "n_real",
    "fuse_bgrad_accum",
    "main_grad",
)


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


class EarlyEPAmax:
    """``turbo_deepep_fp8_early_amax``: the EP amax all-reduce of the MoE layer's input, started
    asynchronously before the router (``start``) and taken by the FP8 dispatch (``take``).

    ``start`` keeps a reference to the input, so its memory cannot be handed to another tensor
    while the all-reduce is pending, and notes its version counter. ``take`` uses the pending
    value only for that same input, unchanged: same storage, same first element, same number of
    elements, and no in-place write since ``start`` (a view, such as the dispatcher's reshape,
    shares the version counter). Anything else waits for the pending all-reduce, discards it and
    runs a blocking one on the tensor given, as without the option; which branch runs depends only
    on what the model does between the router and the dispatch, the same on every rank, never on
    where the allocator put a tensor. Every started all-reduce is waited for exactly once.
    """

    def __init__(self):
        self._pending: Optional[tuple] = None
        self.reused = 0
        self.discarded = 0

    @staticmethod
    def _key(x: torch.Tensor) -> tuple:
        return (x.untyped_storage().data_ptr(), x.data_ptr(), x.numel(), x._version)

    def start(self, x: torch.Tensor, group) -> None:
        """Start the all-reduce of ``x``'s abs-max over ``group`` (a pending one is drained first)."""
        self.drain()
        amax = local_amax(x)
        work = dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=group, async_op=True)
        self._pending = (x, self._key(x), amax, work)

    def drain(self) -> None:
        """Wait for and discard a pending all-reduce, if there is one."""
        pending, self._pending = self._pending, None
        if pending is not None:
            pending[3].wait()

    def take(self, x: torch.Tensor, group) -> torch.Tensor:
        """The EP amax of ``x``: the pending one when it was started on ``x``, else a blocking one."""
        pending, self._pending = self._pending, None
        if pending is not None:
            _, key, amax, work = pending
            work.wait()
            if key == self._key(x):
                self.reused += 1
                return amax
            self.discarded += 1
            if self.discarded == 1:
                warnings.warn(
                    "turbo_deepep_fp8_early_amax: the tokens the FP8 dispatch casts are not the MoE "
                    "layer's input (copied or changed between the router and the dispatch); its early "
                    "all-reduce is discarded and the dispatch runs its own, so the option gains nothing.",
                    stacklevel=2,
                )
        return ep_amax(x, group)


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
