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
already at least that size, such as one another patch set, is left alone.
When TE's size getter cannot be read, the size of the workspace TE already
holds is used instead (so a request does not shrink it); when TE holds none
either, a request of at least TE's 64 MiB default is installed, with a warning,
and a smaller one is not applied.

TE keeps the getter in ``transformer_engine.pytorch.cpp_extensions.gemm``
(``get_cublas_workspace``, memoized with ``lru_cache``; TE 2.21 in the rocm/primus
images) or, in older TE releases (e.g. TE 2.8), in
``transformer_engine.pytorch.module.base`` (``get_workspace`` over the module
global ``_cublas_workspace``, and ``get_multi_stream_cublas_workspace`` over
``_multi_stream_cublas_workspace``, the per-stream workspaces of
``GroupedLinear``); ``te_gemm_module`` returns the first of the two that has
the API.

Set, the variable changes hipBLASLt's workspace for every GEMM of the run:
the single workspace and each per-stream one are dropped and allocated again
at the new size, in every TE module that holds one (``cpp_extensions.gemm`` and
``module.base`` each hold their own single workspace when both are loaded), so
the memory cost is ``mib x (number of modules holding a single workspace +
number of cuBLAS streams)`` per GPU: ``mib x (1 + streams)`` with one module,
``mib x (2 + streams)`` with both. With userbuffers (tp_comm_overlap) the
single workspace is TE's repeated one, allocated again at ``mib x`` its repeat
count. hipBLASLt may pick other solutions. That is what the variable is for; a run
that does not set it is not touched.

A model patch that needs a larger workspace by default (its own patch,
limited to that model) calls ``requested_workspace_mib`` / ``te_gemm_module`` /
``enlarge_te_gemm_workspace`` directly instead of writing the variable; for
other models, unset still means untouched.
"""

import importlib
import numbers
import os
import re
import sys
import traceback
from types import ModuleType
from typing import Optional, Tuple

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

ENV_VAR = "PRIMUS_TE_GEMM_WORKSPACE_MIB"
_BYTES_PER_MIB = 1024 * 1024


def parse_workspace_mib(name: str, warn: bool = True) -> Tuple[str, Optional[int]]:
    """The workspace size environment variable ``name`` (in MiB) as ``(state, mib)``: ``("unset", None)``
    when it is unset or blank, ``("value", n)`` for a positive whole number n, ``("off", None)`` for a whole
    number <= 0, and ``("malformed", None)`` otherwise (``int()``'s rule; with ``warn``, one warning per
    variable and value names it)."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return "unset", None
    try:
        value = int(raw)
    except ValueError:
        if warn:
            # once per value and process: several patches read the variable in the same phase
            _warn_once(f"{name}={raw!r} is not a whole number of MiB (e.g. 128); ignored")
        return "malformed", None
    return ("value", value) if value > 0 else ("off", None)


def requested_workspace_mib(warn: bool = True) -> Optional[int]:
    """The workspace ``PRIMUS_TE_GEMM_WORKSPACE_MIB`` asks for, in MiB; None when it is unset or
    not a positive whole number (then, with ``warn``, a warning names the value)."""
    state, mib = parse_workspace_mib(ENV_VAR, warn=warn)
    if state == "off" and warn:
        _warn_once(
            f"{ENV_VAR}={os.getenv(ENV_VAR, '').strip()!r} is not a positive whole number of MiB; ignored"
        )
    return mib


# TE's hipBLASLt GEMM workspace default on ROCm, in MiB: the floor when TE's own size cannot be read
_TE_DEFAULT_MIB = 64

# appended to every warning that skips a resize (te_gemm_module / enlarge_te_gemm_workspace)
_SKIP_HINT = "GEMMs that need a larger workspace can fail with 'HIPBLASLT Error: 6'"


# the modules that hold TE's workspace getter, searched in this order (the getter moved between
# TE releases: cpp_extensions.gemm, or module.base on older TE such as 2.8)
TE_WORKSPACE_MODULES = (
    "transformer_engine.pytorch.cpp_extensions.gemm",
    "transformer_engine.pytorch.module.base",
)

# a missing module with one of these names means this environment has no TE PyTorch module that
# could hold the getter (TE not installed, a JAX- or core-only build): each getter module and its
# parent packages
_TE_ABSENT_MODULES = tuple(
    dict.fromkeys(
        ".".join(parts[:i])
        for parts in (name.split(".") for name in TE_WORKSPACE_MODULES)
        for i in range(1, len(parts) + 1)
    )
)

# the size getter enlarge_te_gemm_workspace replaces
_SIZE_GETTER = "get_cublas_workspace_size_bytes"
# the workspace getter: the memoized one (cpp_extensions.gemm) or module.base's, whose workspace is
# the module global _cublas_workspace
_WORKSPACE_GETTERS = ("get_cublas_workspace", "get_workspace")
# module.base's (TE 2.8) per-stream workspace getter (GroupedLinear's) and the module globals TE keeps
# the workspaces in: the single one (repeated with userbuffers) and the per-stream list
_MULTI_STREAM_GETTER = "get_multi_stream_cublas_workspace"
_WORKSPACE_GLOBAL = "_cublas_workspace"
_MULTI_STREAM_WORKSPACE_GLOBAL = "_multi_stream_cublas_workspace"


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


def _te_module_absent(exc) -> bool:
    """Whether the import failure ``exc`` only means a TE module of ``_TE_ABSENT_MODULES`` is not
    there: a ``ModuleNotFoundError`` naming one of them, or ``cannot import name 'X' from 'P'`` where
    ``P.X`` is one of them (a TE package without that submodule). A missing name that is not one of
    these modules (a function or class inside TE: an API rename, a partial build) is a broken TE."""
    name = getattr(exc, "name", None)
    if isinstance(exc, ModuleNotFoundError):
        return name in _TE_ABSENT_MODULES
    if not isinstance(exc, ImportError) or name not in _TE_ABSENT_MODULES:
        return False
    m = re.search(r"cannot import name '([^']+)'", str(exc))
    return m is not None and f"{name}.{m.group(1)}" in _TE_ABSENT_MODULES


# the import failures already logged (the condition and the patch body both call te_gemm_module)
_LOGGED_FAILURES = set()


def _warn_broken(message: str, exc) -> None:
    """``message`` with the traceback of ``exc`` (a TE module that fails to import), once per
    message and failure in a process."""
    key = (message, type(exc).__name__, str(exc))
    if key in _LOGGED_FAILURES:
        return
    _LOGGED_FAILURES.add(key)
    warning_rank_0(message + ":\n" + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def _warn_once(message: str) -> None:
    """``message`` once per process (the condition and the patch body both call te_gemm_module)."""
    if message in _LOGGED_FAILURES:
        return
    _LOGGED_FAILURES.add(message)
    warning_rank_0(message)


def te_gemm_module(source: str) -> Optional[ModuleType]:
    """The first module of ``TE_WORKSPACE_MODULES`` that imports and has the workspace API (the size
    getter ``get_cublas_workspace_size_bytes`` and ``get_cublas_workspace`` or ``get_workspace``);
    otherwise None, with one warning naming ``source`` (who asks for the resize, e.g.
    ``"PRIMUS_TE_GEMM_WORKSPACE_MIB=128"``) and the reason: no TE module (``_TE_ABSENT_MODULES``),
    modules without the API, or a TE that fails to import (any ``Exception``: an undefined symbol,
    its compiled extension, a dependency, a version check), logged with its traceback. Never raises
    an ``Exception``: a broken or absent TE only skips the resize (with a warning) instead of
    failing the before_train patch that asks for it. When an earlier candidate fails to import for
    another reason than being absent and a later one is usable, that later module is returned with
    a warning naming the failure."""
    asks = f"{source} asks for a larger TE GEMM workspace"
    reasons, broken = [], None
    for name in TE_WORKSPACE_MODULES:
        try:
            module = _import_module(name)
        except Exception as exc:  # noqa: BLE001 - a broken TE install is reported below, not raised
            if _te_module_absent(exc):
                reasons.append(f"{name}: not installed ({exc})")
            elif broken is None:
                broken = exc
            continue
        missing = _missing_workspace_api(module)
        if not missing:
            if broken is not None:
                # an earlier candidate failed to import for another reason than being absent
                _warn_broken(
                    f"{source}: one Transformer Engine module fails to import; {name} is used", broken
                )
            return module
        reasons.append(f"{name} has no {', '.join(missing)}")
    if broken is not None:
        _warn_broken(
            f"{asks} but Transformer Engine fails to import; TE's GEMM workspace is not resized "
            f"({_SKIP_HINT})",
            broken,
        )
    else:
        _warn_once(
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


def _as_int(value):
    """``value`` as an int (any ``numbers.Integral`` but bool, e.g. a numpy int), else None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        return None
    return int(value)


def _held_bytes(t):
    """Bytes of a held workspace tensor, None when ``t`` is not a tensor."""
    if t is None or not hasattr(t, "numel") or not hasattr(t, "element_size"):
        return None
    return t.numel() * t.element_size()


def _ub_repeats(te_gemm) -> int:
    """How many copies of the single workspace ``te_gemm._cublas_workspace`` holds: TE's
    ``initialize_ub`` (userbuffers, tp_comm_overlap) sets the module global ``_ub_communicators``
    and repeats the workspace ``_NUM_MAX_UB_STREAMS`` times, so that count; 1 without userbuffers;
    0 when userbuffers are active but the repeat count cannot be read (the caller, ``_enlarge_one``,
    then changes nothing if a workspace is already held; otherwise it still installs the new size
    getter)."""
    if getattr(te_gemm, "_ub_communicators", None) is None:
        return 1
    k = _as_int(getattr(te_gemm, "_NUM_MAX_UB_STREAMS", None))
    # userbuffers active but no readable repeat count (e.g. a TE that renamed it): 0, "unknown";
    # the held workspace is then left as it is (TE would rebuild only a single copy)
    return k if k is not None and k >= 1 else 0


def _drop_allocated_workspace(te_gemm, requested_bytes: int, k: int) -> list:
    """Make the next workspace request allocate with the new size: clear every ``lru_cache``-memoized
    workspace getter, and drop (or, for the userbuffers' copies, re-allocate) the module-global
    workspaces smaller than the request. Returns ``[]`` when the module has a memoized getter or the
    workspace globals (what it can reset); otherwise one entry naming the getters it cannot reset
    (no ``cache_clear`` and no globals), whether or not they have allocated yet. ``k`` is
    ``_ub_repeats(te_gemm)`` as the caller read it; the caller (``_enlarge_one``) has already
    returned when userbuffers are active with an unreadable repeat count (k 0) and a workspace is
    held.

    * every workspace getter memoized with ``lru_cache`` (``cpp_extensions.gemm``'s
      ``get_cublas_workspace``; ``get_workspace`` / ``get_multi_stream_cublas_workspace`` if a TE
      memoizes them): ``cache_clear``;
    * ``module.base`` (TE 2.8): the module global ``_cublas_workspace`` (one tensor, read by
      ``get_workspace``) is set to None when smaller than the request, and the list
      ``_multi_stream_cublas_workspace`` (read by ``get_multi_stream_cublas_workspace``, the
      workspaces of ``GroupedLinear``, i.e. the grouped expert GEMMs) is emptied in place when any
      of its tensors is smaller, so both are allocated again with the new size;
    * with userbuffers (tp_comm_overlap; ``_ub_repeats``), TE's ``initialize_ub`` has already
      replaced ``_cublas_workspace`` by k copies of the single workspace and does not build it
      again: it is allocated again at k x the new size on its device instead of being dropped,
      so the overlapped GEMMs keep one workspace per stream."""
    held = getattr(te_gemm, _WORKSPACE_GLOBAL, None)
    size = _held_bytes(held)
    if k > 1 and size is not None and size < k * requested_bytes:
        # the userbuffers' repeated workspace: same layout (k per-stream slices), new size. Allocated
        # first, before any memoized getter is cleared and before the old copies are released: TE does
        # not rebuild it, so a failed allocation (out of memory) leaves every workspace as it was; the
        # peak is old + new for this one call
        setattr(te_gemm, _WORKSPACE_GLOBAL, held.new_empty(k * requested_bytes // held.element_size()))
    elif k == 1 and size is not None and size < requested_bytes:
        setattr(te_gemm, _WORKSPACE_GLOBAL, None)
    cleared = False
    for name in _WORKSPACE_GETTERS + (_MULTI_STREAM_GETTER,):
        getter = getattr(te_gemm, name, None)
        if getter is not None and hasattr(getter, "cache_clear"):
            getter.cache_clear()
            cleared = True
    has_workspace_globals = hasattr(te_gemm, _WORKSPACE_GLOBAL) or hasattr(
        te_gemm, _MULTI_STREAM_WORKSPACE_GLOBAL
    )
    streams = getattr(te_gemm, _MULTI_STREAM_WORKSPACE_GLOBAL, None)
    if isinstance(streams, list) and any((_held_bytes(t) or 0) < requested_bytes for t in streams):
        streams.clear()  # in place: the module's functions read this same list object
    if cleared or has_workspace_globals:
        return []
    return [f"{' / '.join(n for n in _WORKSPACE_GETTERS if hasattr(te_gemm, n))} (no cache_clear)"]


def _enlarge_one(te_gemm, mib: int, source: str, patch_id: str = BASE_PATCH_ID) -> None:
    """Make TE hand hipBLASLt a ``mib`` MiB workspace for every GEMM, unless it is already at
    least that large. ``te_gemm`` is the module ``te_gemm_module`` returned; ``source`` names the
    request in the log, as for ``te_gemm_module``; ``patch_id`` is the patch that asks (log lines
    are tagged ``[Patch:<patch_id>]``). Warns and skips, never raises: a ``mib`` that is not a
    positive int, a module without the API ``te_gemm_module`` checks, or a failure while the
    allocated workspaces are dropped or allocated again (the old getter is put back) leaves the
    size unchanged with a warning.

    The current size is the size getter's (an integral byte count; a numpy integer counts as
    one). When the getter cannot be read, the size of the workspace TE already holds is used;
    when TE holds none either, a request of at least ``_TE_DEFAULT_MIB`` (TE's ROCm default) is
    installed as asked (logged as ``unknown -> <mib> MiB``) and a smaller one is not applied, so the
    workspace never shrinks below TE's default.

    After the getter is replaced, the allocated workspaces are dropped
    (``_drop_allocated_workspace``: memoized getters, module.base's single and multi-stream
    workspaces). The success line is logged only when the getter now gives the new size (a module
    that ignores the assignment keeps the old one) and every allocated workspace could be dropped;
    otherwise a warning says what keeps its old size."""
    tag = f"[Patch:{patch_id}]"
    value = _as_int(mib)
    if value is None or value <= 0:
        warning_rank_0(
            f"{tag} {source} asks for {mib!r} MiB, not a positive whole number; TE's GEMM workspace "
            f"is not resized ({_SKIP_HINT})"
        )
        return
    mib = value
    missing = _missing_workspace_api(te_gemm)
    if missing:
        warning_rank_0(
            f"{tag} {te_gemm!r} has no {', '.join(missing)} (not TE's GEMM module, see te_gemm_module); "
            f"TE's GEMM workspace is not resized ({_SKIP_HINT})"
        )
        return
    # copies of the single workspace TE holds (1 without userbuffers; 0: unknown), read once
    repeats = _ub_repeats(te_gemm)
    if repeats == 0 and getattr(te_gemm, _WORKSPACE_GLOBAL, None) is not None:
        # userbuffers active with an unreadable repeat count: the held repeated workspace cannot be
        # rebuilt at the new size, so the size getter is not replaced either (it would over-report
        # the per-stream workspace the overlapped GEMMs get); nothing is changed
        warning_rank_0(
            f"{tag} userbuffers are active but their repeat count (_NUM_MAX_UB_STREAMS) cannot be read: "
            f"the held repeated _cublas_workspace cannot be resized, so TE's GEMM workspace is not resized "
            f"({source}; {_SKIP_HINT})"
        )
        return
    try:
        raw = te_gemm.get_cublas_workspace_size_bytes()
        previous_bytes = _as_int(raw)
        reason = None if previous_bytes is not None else f"the getter returned {raw!r}"
    except Exception as exc:  # noqa: BLE001 - unknown size: see the docstring
        previous_bytes, reason = None, f"{type(exc).__name__}: {exc}"
    if previous_bytes is None:
        # the workspace TE already holds tells its size: a request at or below it is not a resize
        held = _held_bytes(getattr(te_gemm, _WORKSPACE_GLOBAL, None))
        # a held workspace implies repeats >= 1 here: repeats 0 with a held one returned above
        if held is not None:
            previous_bytes = held // repeats
            log_rank_0(
                f"{tag} TE GEMM workspace size getter unreadable ({reason}); the held workspace is "
                f"{previous_bytes // _BYTES_PER_MIB} MiB"
            )
        elif mib < _TE_DEFAULT_MIB:
            # the size is unknown and nothing is held: a request below TE's default could shrink the
            # workspace and cause the very 'HIPBLASLT Error: 6' this patch exists to avoid
            warning_rank_0(
                f"{tag} TE GEMM workspace size cannot be read ({reason}) and {source} asks for {mib} MiB, "
                f"below TE's {_TE_DEFAULT_MIB} MiB default; not resized"
            )
            return
        else:
            warning_rank_0(
                f"{tag} TE GEMM workspace size cannot be read ({reason}); installing the {mib} MiB "
                f"{source} asks for"
            )
    requested_bytes = mib * _BYTES_PER_MIB

    # Another patch may already have enlarged it.
    if previous_bytes is not None and previous_bytes >= requested_bytes:
        log_rank_0(
            f"{tag} TE GEMM workspace is already {previous_bytes // _BYTES_PER_MIB} MiB, at least the "
            f"{mib} MiB {source} asks for; left as is"
        )
        return

    old_getter = te_gemm.get_cublas_workspace_size_bytes
    te_gemm.get_cublas_workspace_size_bytes = lambda: requested_bytes
    was = "unknown" if previous_bytes is None else f"{previous_bytes // _BYTES_PER_MIB} MiB"
    # the getter is read back before any workspace is dropped: a module that ignores attribute
    # assignment keeps the old one, and then its allocated workspaces are left as they are
    try:
        now = _as_int(te_gemm.get_cublas_workspace_size_bytes())
    except Exception:  # noqa: BLE001 - reported below
        now = None
    if now != requested_bytes:
        te_gemm.get_cublas_workspace_size_bytes = old_getter
        warning_rank_0(
            f"{tag} TE GEMM workspace resize to {mib} MiB did not take effect (the size getter "
            f"now gives {now!r} bytes); the size getter is restored and the allocated workspaces are left "
            f"as they are ({source}; {_SKIP_HINT})"
        )
        return
    has_held = hasattr(te_gemm, _WORKSPACE_GLOBAL)
    old_held = getattr(te_gemm, _WORKSPACE_GLOBAL, None)
    try:
        not_dropped = _drop_allocated_workspace(te_gemm, requested_bytes, repeats)
    except Exception as exc:  # noqa: BLE001 - e.g. out of memory for the userbuffers' copies
        # the getter and the held single workspace go back together, so they agree on the size; the
        # memoized getters and module.base's per-stream workspaces were already cleared and are rebuilt
        # lazily at the restored size
        te_gemm.get_cublas_workspace_size_bytes = old_getter
        if has_held:
            setattr(te_gemm, _WORKSPACE_GLOBAL, old_held)
        warning_rank_0(
            f"{tag} TE GEMM workspace resize to {mib} MiB failed while the allocated workspaces were "
            f"replaced ({type(exc).__name__}: {exc}); the size getter and the held workspace are restored, "
            f"the other workspaces are rebuilt at that size ({source}; {_SKIP_HINT})"
        )
        return
    if not_dropped:
        # the getter gives the new size, but a workspace this TE already allocated keeps its old one
        warning_rank_0(
            f"{tag} TE GEMM workspace {was} -> {mib} MiB for new workspaces only: "
            f"{', '.join(not_dropped)} cannot be reset, so a workspace it may already have allocated keeps "
            f"its size ({source}; {_SKIP_HINT})"
        )
        return
    log_rank_0(f"{tag} TE GEMM workspace {was} -> {mib} MiB ({source})")


def _loaded_module(name: str):
    """The module ``name`` if it is already imported, else None (nothing is imported here)."""
    return sys.modules.get(name)


def _other_workspace_modules(te_gemm) -> list:
    """The other modules of ``TE_WORKSPACE_MODULES`` that are already imported (``sys.modules``:
    nothing new is imported here) and have the workspace API: a TE where both
    ``cpp_extensions.gemm`` and ``module.base`` hold a getter (``module.base``'s serves
    ``GroupedLinear``'s per-stream workspaces) has both resized."""
    others = []
    for name in TE_WORKSPACE_MODULES:
        module = _loaded_module(name)
        if module is None or module is te_gemm or getattr(te_gemm, "__name__", None) == name:
            continue
        if not _missing_workspace_api(module):
            others.append(module)
    return others


def enlarge_te_gemm_workspace(te_gemm, mib: int, source: str, patch_id: str = BASE_PATCH_ID) -> None:
    """``_enlarge_one`` on ``te_gemm`` (the module ``te_gemm_module`` returned), then on every other
    TE workspace module with the API (``_other_workspace_modules``), so each getter TE reads is
    resized, not only the first one found, all to one size: ``mib`` or the largest a module already
    has. Same rules and messages as ``_enlarge_one`` for each; warns and skips, never raises."""
    modules = [te_gemm, *_other_workspace_modules(te_gemm)]
    value = _as_int(mib)
    if value is not None and value > 0:
        # one size for every module: the request, or the largest size a module already has
        largest = max((s for s in (_readable_mib(m) for m in modules) if s is not None), default=0)
        mib = max(value, largest)
    for module in modules:
        _enlarge_one(module, mib, source, patch_id)


def _readable_mib(module) -> Optional[int]:
    """The size ``module``'s getter gives, in whole MiB, or None when it cannot be read."""
    try:
        size = _as_int(module.get_cublas_workspace_size_bytes())
    except Exception:  # noqa: BLE001 - unreadable: no size
        return None
    return None if size is None else size // _BYTES_PER_MIB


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
    requested = requested_workspace_mib(
        warn=False
    )  # a value changed since the condition is reported just below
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
