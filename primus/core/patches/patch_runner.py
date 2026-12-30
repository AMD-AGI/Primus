###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Patch Execution Runner.

This module selects and executes patches based on the given PatchContext.
"""

import os
import traceback
from typing import Any, Dict, List, Optional

from primus.core.patches.context import PatchContext
from primus.core.patches.patch_registry import PatchRegistry
from primus.core.utils.module_utils import error_rank_0, log_rank_0

# -----------------------------------------------------------------------------
# Parse PRIMUS_PATCHES Environment Variable
# -----------------------------------------------------------------------------


def _parse_enabled_patches_from_env() -> Optional[List[str]]:
    """
    Environment variable: PRIMUS_PATCHES

        "all" or ""   -> enable all patches (default)
        "none"        -> disable all patches
        "a,b,c"       -> enable only {a, b, c}
    """
    raw = os.getenv("PRIMUS_PATCHES", "").strip()
    if not raw or raw.lower() == "all":
        return None
    if raw.lower() == "none":
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


# -----------------------------------------------------------------------------
# Run Patches
# -----------------------------------------------------------------------------


# Outcome of each run_patches() call, keyed "<backend>/<phase>". Kept because a
# gate being SET is not the same as its patch having APPLIED: a patch that
# raised is logged and the run carries on, so a config recorded from the gates
# alone reports a fusion as on when it never installed. Anything recording what
# a run actually did -- run tracking, a benchmark's provenance -- needs the
# difference.
#
# ACCUMULATED across calls for a key, not overwritten. One phase can be
# dispatched more than once per job -- AutoModel dispatches before_train twice,
# from AutoModelPretrainTrainer.init and again from train_runtime -- and most
# patches are idempotent, returning early on the second pass and reporting
# "applied". Accumulating is what keeps a patch that RAISED on the first pass
# in the failed list once the second pass reports success.
#
# A patch that failed once and later applied appears in BOTH lists. That is the
# honest reading: it did raise, and it did eventually install. Dropping it from
# failed would hide the first fact, which is the one nothing else records.
_RESULTS: Dict[str, Dict[str, List[str]]] = {}


def _merge_results(key: str, applied_ids: List[str], failed_ids: List[str]) -> None:
    """Fold one call's outcome into the record for ``key``.

    Order-preserving and duplicate-free, so the published value stays a stable
    comma-joined list rather than reordering between runs.
    """
    record = _RESULTS.setdefault(key, {"applied": [], "failed": []})
    for kind, ids in (("applied", applied_ids), ("failed", failed_ids)):
        existing = record.setdefault(kind, [])
        for patch_id in ids:
            if patch_id not in existing:
                existing.append(patch_id)


def reset_patch_results() -> None:
    """Forget every recorded outcome.

    For tests, and for a harness running several jobs in one process: the record
    is process-wide and otherwise never cleared, so a later job would publish
    an earlier one's patches as its own.
    """
    _RESULTS.clear()


def patch_results() -> Dict[str, Dict[str, List[str]]]:
    """Applied and failed patch ids per ``"<backend>/<phase>"``, as a copy."""
    return {key: {kind: list(ids) for kind, ids in value.items()} for key, value in _RESULTS.items()}


def run_patches(
    *,
    backend: str,
    phase: str,
    backend_version: Optional[str] = None,
    primus_version: Optional[str] = None,
    model_name: Optional[str] = None,
    module_name: Optional[str] = None,
    platform: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    enabled_ids: Optional[List[str]] = None,
    dry_run: bool = False,
    stop_on_error: bool = False,
) -> int:
    """
    Execute all applicable patches for the given context.

    Returns the number of patches applied (or would-be-applied in dry_run).
    """

    ctx = PatchContext(
        backend=backend,
        phase=phase,
        backend_version=backend_version,
        primus_version=primus_version,
        model_name=model_name,
        module_name=module_name,
        platform=platform,
        extra=extra or {},
    )

    if enabled_ids is None:
        enabled_ids = _parse_enabled_patches_from_env()

    # Get patches pre-filtered by backend and phase
    # This avoids sorting and checking patches that will never be applied
    patches = PatchRegistry.iter_patches(backend=backend, phase=phase)

    # Get total count of patches for logging
    all_patches_count = len(patches)

    # Filter by enabled_ids if specified
    if enabled_ids is not None:
        patches = [p for p in patches if p.id in enabled_ids]

    log_rank_0("--------------------------------------------------------------------------------")
    log_rank_0(
        f"[Patch] Executing patches: backend={backend}, phase={phase}, "
        f"backend_version={backend_version}, primus_version={primus_version}, "
        f"model={model_name}, module={module_name}, platform={platform}, "
        f"dry_run={dry_run}, enabled_ids={enabled_ids}"
    )

    # Filter by applicability (version, condition, etc.)
    # This avoids checking applies_to on every iteration
    #
    # DELIBERATELY UNGUARDED, and relied on from both directions. A raise here
    # aborts the whole backend's sweep, so each condition decides for itself
    # whether its own failure should be fatal -- which is a judgement only the
    # condition can make, since it alone knows what a misconfiguration of its
    # feature costs.
    #
    #   FATAL: backends/automodel/attention/xattention.py:is_enabled raises on
    #   a removed config section, because the alternative is training on a
    #   different kernel than the one asked for and exiting 0. Its docstring
    #   names this contract: "the patch runner does not catch what a condition
    #   raises, so the run stops before the model is built".
    #
    #   NOT FATAL: backends/automodel/patches/mlflow_patches.py:_enabled
    #   catches its own and returns False, because tracking is observability
    #   and a bad value there must not take FP8, attention and host-sync down
    #   with it.
    #
    # Guarding here would take that choice away and impose "never fatal" on
    # every condition, silently disabling the validators.
    patches = [p for p in patches if p.applies_to(ctx)]

    # Run lower priority number first (stable: ties preserve registration order)
    patches = sorted(patches, key=lambda p: p.priority)

    log_rank_0(
        f"[Patch] Pre-filtered {len(patches)} patches (out of {all_patches_count} total) for {backend}/{phase}"
    )

    applied_count = 0
    applied_ids: List[str] = []
    failed_ids: List[str] = []

    # In a try/finally so a failure is recorded even when it propagates. Both
    # except branches below re-raise under stop_on_error, which would otherwise
    # skip the write and leave an earlier call's record reading as current --
    # losing the one outcome most worth recording, the patch that aborted the
    # sweep.
    try:
        for patch in patches:
            # log_rank_0(f"[Patch] Applying patch: {patch.id} (priority={patch.priority}) {patch}")
            log_rank_0("--------------------------------------------------------------------------------")
            # Dry-run mode
            if dry_run:
                log_rank_0(f"[Patch] (dry-run) Would apply: {patch.id} " f"(priority={patch.priority})")
                applied_count += 1
                applied_ids.append(patch.id)
                continue

            # Execute patch
            try:
                log_rank_0(f"[Patch] Applying {patch.id}: {patch.description}")
                patch.apply(ctx)
                applied_count += 1
                applied_ids.append(patch.id)
                log_rank_0(f"[Patch] ✓ Applied: {patch.id} (priority={patch.priority})")
            except ImportError as e:
                failed_ids.append(patch.id)
                error_rank_0(
                    f"[Patch] ✗ Patch '{patch.id}' failed due to missing dependency: {e}\n{traceback.format_exc()}"
                )
                if stop_on_error:
                    raise
            except Exception as e:
                failed_ids.append(patch.id)
                error_rank_0(f"[Patch] ✗ Patch '{patch.id}' failed: {e}")
                if stop_on_error:
                    raise
    finally:
        # Not under dry-run. applied_ids counts a dry run's patches as applied
        # so the log can say what WOULD happen, but recording that here would
        # report patches as installed when nothing was -- the exact confusion
        # these results exist to prevent. Skipping the write also leaves a
        # previous real run's record intact rather than clobbering it with a
        # simulation.
        if not dry_run:
            _merge_results(f"{backend}/{phase}", applied_ids, failed_ids)

    total_patches = len(patches)
    log_rank_0(
        f"[Patch] Applied {applied_count}/{total_patches} patches for {backend}/{phase}: " f"{applied_ids}"
    )
    log_rank_0("--------------------------------------------------------------------------------")

    return applied_count
