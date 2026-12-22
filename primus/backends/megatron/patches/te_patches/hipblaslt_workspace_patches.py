###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Transformer Engine hipBLASLt GEMM workspace patches.

TE fixes its GEMM workspace at 64 MiB on gfx950 (32 MiB elsewhere) with no way
to change it. That is too small for a weight-gradient GEMM whose reduction axis
is long while its output is small and square: hipBLASLt answers such a shape
with a split-K solution, the number of splits grows with the reduction length,
and each split needs its own ``M x N x 4`` accumulator. Once the splits no
longer fit, the call fails outright instead of falling back::

    RuntimeError: rocm_gemm.hip:1707 in function hipblaslt_gemm: HIPBLASLT Error: 6

WAN 2.1 T2V-1.3B hits this in its 1536 -> 1536 linears from roughly 70,000
tokens up (micro_batch_size 7 at 10,920 tokens per sample); 1536 -> 8960 and
8960 -> 1536 are unaffected because their larger outputs rule split-K out
anyway. Seen on rocm/primus:v26.5 (TE 2.15.0.dev0).

Set ``PRIMUS_TE_GEMM_WORKSPACE_MIB`` to enlarge the workspace; 128 clears the
WAN shapes. Unset, this patch touches nothing, so a bigger workspace never
silently changes hipBLASLt's solution choice for runs that do not need it.
When TE's current size can be read, it only enlarges: a workspace that is
already at least that size, such as the one GLM-5's patch sets, is left alone.
When TE's current size cannot be read, the request is installed as asked,
with a warning that it could be below TE's default: an explicit request from
the user is honoured rather than dropped (main's behaviour, owner decision
dec-705e5e06).

TE keeps the getter in ``transformer_engine.pytorch.cpp_extensions.gemm``
(``get_cublas_workspace``, memoized with ``lru_cache``) or, in other TE
releases (e.g. TE 2.8 on rocm/primus images), in
``transformer_engine.pytorch.module.base`` (``get_workspace`` over the module
global ``_cublas_workspace``, and ``get_multi_stream_cublas_workspace`` over
``_multi_stream_cublas_workspace``, the per-stream workspaces of
``GroupedLinear``); ``te_gemm_module`` returns the first of the two that has
the API. Before this module searched ``module.base``, the variable did nothing
on such a TE.

Set, the variable changes hipBLASLt's workspace for every GEMM of the run:
the single workspace and each per-stream one are dropped and allocated again
at the new size, so the memory cost is ``mib x (1 + number of cuBLAS
streams)`` per GPU (more with userbuffers, which repeat the workspace), and
hipBLASLt may pick other solutions. That is what the variable is for; a run
that does not set it is not touched.

A model patch that needs a larger workspace by default (its own patch,
limited to that model, e.g. Mistral Large 4's) calls
``requested_workspace_mib`` / ``te_gemm_module`` / ``enlarge_te_gemm_workspace``
directly instead of writing the variable; for other models, unset still means
untouched.
"""

import importlib
import numbers
import os
import traceback

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

ENV_VAR = "PRIMUS_TE_GEMM_WORKSPACE_MIB"
_BYTES_PER_MIB = 1024 * 1024


def requested_workspace_mib(warn: bool = True):
    """The workspace ``PRIMUS_TE_GEMM_WORKSPACE_MIB`` asks for, in MiB; None when it is unset or
    not a positive whole number (then, with ``warn``, a warning names the value)."""
    raw = os.getenv(ENV_VAR, "").strip()
    if not raw:
        return None
    try:
        requested = int(raw)
    except ValueError:
        requested = 0
    if requested > 0:
        return requested
    if warn:
        warning_rank_0(f"{ENV_VAR}={raw!r} is not a positive whole number of MiB (e.g. 128); ignored")
    return None


# appended to every warning that skips a resize (te_gemm_module / enlarge_te_gemm_workspace)
_SKIP_HINT = "GEMMs that need a larger workspace can fail with 'HIPBLASLT Error: 6'"


# a missing module with one of these names means this environment has no TE PyTorch module that
# could hold the getter (TE not installed, a JAX- or core-only build)
_TE_ABSENT_MODULES = (
    "transformer_engine",
    "transformer_engine.pytorch",
    "transformer_engine.pytorch.cpp_extensions",
    "transformer_engine.pytorch.cpp_extensions.gemm",
    "transformer_engine.pytorch.module",
    "transformer_engine.pytorch.module.base",
)

# the modules that hold TE's workspace getter, searched in this order (the getter moved between
# TE releases: cpp_extensions.gemm, or module.base on TE 2.8)
TE_WORKSPACE_MODULES = (
    "transformer_engine.pytorch.cpp_extensions.gemm",
    "transformer_engine.pytorch.module.base",
)

# the size getter enlarge_te_gemm_workspace replaces
_SIZE_GETTER = "get_cublas_workspace_size_bytes"
# the workspace getter: the memoized one (cpp_extensions.gemm) or module.base's, whose workspace is
# the module global _cublas_workspace
_WORKSPACE_GETTERS = ("get_cublas_workspace", "get_workspace")


def _missing_workspace_api(te_gemm) -> list:
    """What ``te_gemm`` lacks of the API ``enlarge_te_gemm_workspace`` needs: the size getter and
    one of the workspace getters (empty when it has both)."""
    missing = [] if hasattr(te_gemm, _SIZE_GETTER) else [_SIZE_GETTER]
    if not any(hasattr(te_gemm, n) for n in _WORKSPACE_GETTERS):
        missing.append(" or ".join(_WORKSPACE_GETTERS))
    return missing


def _import_module(name):
    """``importlib.import_module`` (a seam: the tests replace it so the image's TE is never touched)."""
    return importlib.import_module(name)


def te_gemm_module(source: str):
    """The first module of ``TE_WORKSPACE_MODULES`` that imports and has the workspace API (the size
    getter ``get_cublas_workspace_size_bytes`` and ``get_cublas_workspace`` or ``get_workspace``);
    otherwise None, with one warning naming ``source`` (who asks for the resize, e.g.
    ``"PRIMUS_TE_GEMM_WORKSPACE_MIB=128"``) and the reason: no TE module (``_TE_ABSENT_MODULES``),
    modules without the API, or a TE that fails to import (any ``Exception``: an undefined symbol,
    its compiled extension, a dependency, a version check), logged with its traceback. Never raises
    an ``Exception``: a broken or absent TE only skips the resize (with a warning) instead of
    failing the before_train patch that asks for it."""
    asks = f"{source} asks for a larger TE GEMM workspace"
    reasons, broken = [], None
    for name in TE_WORKSPACE_MODULES:
        try:
            module = _import_module(name)
        except Exception as exc:  # noqa: BLE001 - a broken TE install is reported below, not raised
            absent = getattr(exc, "name", None) in _TE_ABSENT_MODULES and (
                isinstance(exc, ModuleNotFoundError) or "cannot import name" in str(exc)
            )
            if absent:
                reasons.append(f"{name}: not installed ({exc})")
            elif broken is None:
                broken = exc
            continue
        missing = _missing_workspace_api(module)
        if not missing:
            return module
        reasons.append(f"{name} has no {', '.join(missing)}")
    if broken is not None:
        warning_rank_0(
            f"{asks} but Transformer Engine fails to import; TE's GEMM workspace is not "
            f"resized ({_SKIP_HINT}):\n"
            + "".join(traceback.format_exception(type(broken), broken, broken.__traceback__))
        )
    else:
        warning_rank_0(
            f"{asks} but no Transformer Engine module has the GEMM workspace API ({'; '.join(reasons)}); "
            f"TE's GEMM workspace is not resized ({_SKIP_HINT})"
        )
    return None


def _needs_te_gemm_workspace_patch(_ctx: PatchContext) -> bool:
    """True when the variable is set to a positive whole number and TE's GEMM module has the
    workspace API (``te_gemm_module``). Otherwise False, with one warning when the variable is set:
    an invalid value, or no usable TE GEMM module (absent, without the API, or failing to import),
    so an explicit request is never dropped silently and the patch is not reported as applied.

    Not gated on model_type: any model opts in by setting the variable."""
    requested = requested_workspace_mib()
    if requested is None:
        return False
    return te_gemm_module(f"{ENV_VAR}={requested}") is not None


BASE_PATCH_ID = "megatron.te.hipblaslt_gemm_workspace"


def _byte_count(value):
    """``value`` as an int byte count (any ``numbers.Integral`` but bool, e.g. a numpy int), else None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        return None
    return int(value)


def _held_bytes(t):
    """Bytes of a held workspace tensor, None when ``t`` is not a tensor."""
    if t is None or not hasattr(t, "numel") or not hasattr(t, "element_size"):
        return None
    return t.numel() * t.element_size()


def _drop_allocated_workspace(te_gemm, requested_bytes: int) -> list:
    """Make the next workspace request allocate with the new size. Returns the workspaces it could
    not drop (empty when every allocated one was dropped, or none was allocated).

    * every workspace getter memoized with ``lru_cache`` (``cpp_extensions.gemm``'s
      ``get_cublas_workspace``; ``get_workspace`` / ``get_multi_stream_cublas_workspace`` if a TE
      memoizes them): ``cache_clear``;
    * ``module.base`` (TE 2.8): the module global ``_cublas_workspace`` (one tensor, read by
      ``get_workspace``) is set to None when smaller than the request, and the list
      ``_multi_stream_cublas_workspace`` (read by ``get_multi_stream_cublas_workspace``, the
      workspaces of ``GroupedLinear``, i.e. the grouped expert GEMMs) is emptied in place when any
      of its tensors is smaller, so both are allocated again with the new size."""
    cleared = False
    for name in _WORKSPACE_GETTERS + ("get_multi_stream_cublas_workspace",):
        getter = getattr(te_gemm, name, None)
        if getter is not None and hasattr(getter, "cache_clear"):
            getter.cache_clear()
            cleared = True
    held_module = hasattr(te_gemm, "_cublas_workspace") or hasattr(te_gemm, "_multi_stream_cublas_workspace")
    held = getattr(te_gemm, "_cublas_workspace", None)
    size = _held_bytes(held)
    if size is not None and size < requested_bytes:
        te_gemm._cublas_workspace = None
    streams = getattr(te_gemm, "_multi_stream_cublas_workspace", None)
    if isinstance(streams, list) and any((_held_bytes(t) or 0) < requested_bytes for t in streams):
        streams.clear()  # in place: the module's functions read this same list object
    if cleared or held_module:
        return []
    return [f"{' / '.join(n for n in _WORKSPACE_GETTERS if hasattr(te_gemm, n))} (no cache_clear)"]


def enlarge_te_gemm_workspace(te_gemm, mib: int, source: str, patch_id: str = BASE_PATCH_ID) -> None:
    """Make TE hand hipBLASLt a ``mib`` MiB workspace for every GEMM, unless it is already at
    least that large: with a readable current size it only enlarges (an unreadable one: below). ``te_gemm`` is the module ``te_gemm_module`` returned;
    ``source`` names the request in the log, as for ``te_gemm_module``; ``patch_id`` is the patch
    that asks (log lines are tagged ``[Patch:<patch_id>]``). Warns and skips, never raises: a
    ``mib`` that is not a positive int, or a module without the API ``te_gemm_module`` checks,
    leaves everything unchanged with a warning.

    When the current size cannot be read (the getter, TE's own or a replacement, raised or returned
    something other than an integral byte count, e.g. a numpy integer counts as one), the request
    is installed as asked (logged as ``unknown -> <mib> MiB``) with a warning that it could be
    below TE's default: an explicit request is honoured, not dropped (main's behaviour). Model
    patches that call this with their own default (e.g. Mistral Large 4's 512 MiB) ask for more
    than any TE default.

    After the getter is replaced, the allocated workspaces are dropped
    (``_drop_allocated_workspace``: memoized getters, module.base's single and multi-stream
    workspaces). The success line is logged only when the getter now gives the new size (a module
    that ignores the assignment keeps the old one) and every allocated workspace could be dropped;
    otherwise a warning says what keeps its old size."""
    tag = f"[Patch:{patch_id}]"
    if isinstance(mib, bool) or not isinstance(mib, numbers.Integral) or mib <= 0:
        warning_rank_0(
            f"{tag} {source} asks for {mib!r} MiB, not a positive whole number; TE's GEMM workspace "
            f"is not resized ({_SKIP_HINT})"
        )
        return
    mib = int(mib)
    missing = _missing_workspace_api(te_gemm)
    if missing:
        warning_rank_0(
            f"{tag} {te_gemm!r} has no {', '.join(missing)} (not TE's GEMM module, see te_gemm_module); "
            f"TE's GEMM workspace is not resized ({_SKIP_HINT})"
        )
        return
    try:
        raw = te_gemm.get_cublas_workspace_size_bytes()
        previous_bytes = _byte_count(raw)
        reason = None if previous_bytes is not None else f"the getter returned {raw!r}"
    except Exception as exc:  # noqa: BLE001 - unknown size: see the docstring
        previous_bytes, reason = None, f"{type(exc).__name__}: {exc}"
    if previous_bytes is None:
        warning_rank_0(
            f"{tag} TE GEMM workspace size cannot be read ({reason}); "
            f"installing the {mib} MiB {source} asks for, which could be below TE's default"
        )
    requested_bytes = mib * _BYTES_PER_MIB

    # Another patch may already have enlarged it (GLM-5's, through its own variable).
    if previous_bytes is not None and previous_bytes >= requested_bytes:
        log_rank_0(
            f"{tag} TE GEMM workspace is already {previous_bytes // _BYTES_PER_MIB} MiB, at least the "
            f"{mib} MiB {source} asks for; left as is"
        )
        return

    te_gemm.get_cublas_workspace_size_bytes = lambda: requested_bytes
    was = "unknown" if previous_bytes is None else f"{previous_bytes // _BYTES_PER_MIB} MiB"
    not_dropped = _drop_allocated_workspace(te_gemm, requested_bytes)
    # the getter is read back: a module that ignores attribute assignment keeps the old one
    try:
        now = _byte_count(te_gemm.get_cublas_workspace_size_bytes())
    except Exception:  # noqa: BLE001 - reported below
        now = None
    if now != requested_bytes:
        warning_rank_0(
            f"{tag} TE GEMM workspace resize to {mib} MiB did not take effect (the size getter "
            f"now gives {now!r} bytes) ({source}; {_SKIP_HINT})"
        )
        return
    if not_dropped:
        # the getter gives the new size, but a workspace this TE already allocated keeps its old one
        warning_rank_0(
            f"{tag} TE GEMM workspace {was} -> {mib} MiB for new workspaces only: "
            f"{', '.join(not_dropped)} keeps an already-allocated workspace at its size ({source}; {_SKIP_HINT})"
        )
        return
    log_rank_0(f"{tag} TE GEMM workspace {was} -> {mib} MiB ({source})")


@register_patch(
    BASE_PATCH_ID,
    backend="megatron",
    phase="before_train",
    description="Resize TE's hipBLASLt GEMM workspace (PRIMUS_TE_GEMM_WORKSPACE_MIB)",
    condition=_needs_te_gemm_workspace_patch,
)
def patch_te_gemm_workspace_size(ctx: PatchContext):
    """Enlarge the workspace TE hands to hipBLASLt for every GEMM."""
    del ctx
    requested = requested_workspace_mib(warn=False)  # the condition has warned about a bad value
    if requested is None:
        # the condition held, so the variable changed since: say so, do not report a resize
        warning_rank_0(
            f"[Patch:{BASE_PATCH_ID}] {ENV_VAR}={os.getenv(ENV_VAR)!r} is unset or invalid now; "
            "workspace not resized"
        )
        return
    source = f"{ENV_VAR}={requested}"
    # the condition has checked the module; None here only if it changed since: it has said why
    te_gemm = te_gemm_module(source)
    if te_gemm is not None:
        enlarge_te_gemm_workspace(te_gemm, requested, source)
