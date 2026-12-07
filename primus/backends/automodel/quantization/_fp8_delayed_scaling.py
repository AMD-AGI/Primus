###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Delayed tensorwise scaling for the traceable FP8 linear (``primus_turbo.fp8_linear_impl: traceable``).

WHAT (settings in the ``primus_turbo:`` section, all off by default; they need the traceable linear):
  fp8_linear_delayed_scaling: false      reuse each operand's scale between refreshes
  fp8_linear_amax_warmup_steps: 2        forwards that always refresh the scales
  fp8_linear_amax_refresh_interval: 16   then refresh every n-th forward (0: never)
  fp8_linear_inductor_cast: false        scaled casts as plain ops Inductor can fuse (needs delayed scaling)
  fp8_linear_shared_input_scales: false  quantize an input shared by several linears once (needs delayed
                                         scaling)
  fp8_linear_gemm_backend: hipblaslt     default FP8 GEMM backend: hipblaslt|flydsl|ck|triton
  fp8_linear_delayed_gradient_scale: false
                                         also cast the output gradient with a stored scale (read by
                                         ``fp8_linear.replace_linears``; needs delayed scaling)

  Delayed scaling keeps one fp32 scale per operand (input, weight, output gradient) in non-persistent buffers.
  A refresh forward measures the amax as the dynamic path does and stores its reciprocal; every other forward
  casts with the stored scale, which skips the amax pass. Activations and weights cast with a stored scale are
  clipped if their amax grows past it between refreshes: there is no margin and no amax history. The output
  gradient keeps a dynamic scale unless ``fp8_linear_delayed_gradient_scale`` is true. The schedule advances
  once per training forward of the transformer, so with gradient accumulation it counts micro-batches.
  Eval-mode forwards quantize dynamically and leave the schedule and the scales alone. Buffers are not
  checkpointed: a resumed run re-warms. Each rank measures its input and gradient scales on its own batch,
  with no all-reduce; the weight scales agree across ranks because every rank casts the same gathered weight.

  The Inductor cast writes a scaled cast as multiply, clamp and cast, which Inductor folds into the kernel
  that produced the activation instead of launching the extension's quantize. The bytes are identical.

  Shared input scales: linears that read the same tensor (Q/K/V, an attention and an MLP that read one input)
  already hold equal scales, since each refresh derives them from that tensor's amax. Making them alias one
  buffer lets the compiler see identical casts and keep one; only the group's first linear writes the scale.
  Groups are found in one extra no-grad, eager forward on the first training batch, so the first step takes
  longer, and a forward that draws random numbers (dropout) draws them twice in it.

  The GEMM backend is passed to Primus-Turbo as the default, so a shape that backend cannot run falls back to
  another one by itself. Auto-tune (``PRIMUS_TURBO_AUTO_TUNE``, or ``autotune`` for FP8 in
  ``PRIMUS_TURBO_GEMM_BACKEND``) and a backend pinned in ``PRIMUS_TURBO_GEMM_BACKEND`` take precedence over a
  default, so with any of them set this setting has no effect; a warning says so.

Delayed scaling assumes:
  - a swapped linear has at most one backward pending (the gradient scale is stored in the backward);
  - one swapped transformer per process, because the schedule is process-wide;
  - with shared input scales, no ``.to()`` or cast of the model after its first forward: that gives every
    linear its own copy of the shared scale, and only the owner's copy is refreshed from then on.

Traced code reads ``DELAYED_SCALE_STATE["refresh"]`` as a guarded constant, so each compiled block keeps one
graph for refresh forwards and one for scaled forwards. The step counter that flips it wraps the transformer's
forward, outside the per-block compiled regions.

Diagnostic: with ``fp8_linear_scale_log: <dir>`` every rank writes the stored scales to
``<dir>/scales_rank<r>.jsonl``, one line just before each refresh forward (see ``log_scales``). A failed write
stops the log and leaves training running.
"""
from __future__ import annotations

import collections
import contextlib
import functools
import json
import logging
import os
import weakref
from typing import NamedTuple, Optional

import torch

from primus.backends.automodel import options
from primus.backends.automodel.quantization import fp8_linear

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusTurbo-FP8]"
GEMM_BACKENDS = ("hipblaslt", "flydsl", "ck", "triton")

DELAYED_SCALE_STATE = {"step": 0, "refresh": True}
_SCHEDULE = {"warmup": 2, "interval": 16}


class Settings(NamedTuple):
    delayed_scaling: bool
    amax_warmup_steps: int
    amax_refresh_interval: int
    inductor_cast: bool
    shared_input_scales: bool
    gemm_backend: str


def read_settings(traceable: bool) -> Settings:
    """The settings, validated. Raises on a value or combination that cannot apply.

    ``traceable`` says whether ``fp8_linear_impl: traceable`` is set. A dependent option set without what it
    depends on raises rather than being ignored: a run that silently measures a different configuration is
    worse than a failed launch.
    """
    defaults = fp8_linear.DELAYED_SCALING_SETTINGS
    delayed = options.flag("primus_turbo.fp8_linear_delayed_scaling")
    warmup = options.integer(
        "primus_turbo.fp8_linear_amax_warmup_steps", defaults["fp8_linear_amax_warmup_steps"]
    )
    interval = options.integer(
        "primus_turbo.fp8_linear_amax_refresh_interval", defaults["fp8_linear_amax_refresh_interval"]
    )
    inductor_cast = options.flag("primus_turbo.fp8_linear_inductor_cast")
    shared = options.flag("primus_turbo.fp8_linear_shared_input_scales")
    scale_log = options.string("primus_turbo.fp8_linear_scale_log", "")
    backend = options.string(
        "primus_turbo.fp8_linear_gemm_backend", defaults["fp8_linear_gemm_backend"]
    ).lower()

    if backend not in GEMM_BACKENDS:
        raise ValueError(
            f"primus_turbo.fp8_linear_gemm_backend={backend!r} invalid; expected one of "
            f"{', '.join(GEMM_BACKENDS)}"
        )
    if warmup < 0 or interval < 0:
        raise ValueError(
            "primus_turbo.fp8_linear_amax_warmup_steps and fp8_linear_amax_refresh_interval must be "
            f"non-negative, got {warmup} and {interval}"
        )
    if delayed and warmup == 0 and interval == 0:
        raise ValueError(
            "primus_turbo.fp8_linear_amax_warmup_steps and fp8_linear_amax_refresh_interval are both 0, "
            "so the delayed scales would never be measured"
        )
    if not traceable:
        for key, value in (
            ("fp8_linear_delayed_scaling", delayed),
            ("fp8_linear_inductor_cast", inductor_cast),
            ("fp8_linear_shared_input_scales", shared),
            ("fp8_linear_gemm_backend", backend != "hipblaslt"),
        ):
            if value:
                raise ValueError(f"primus_turbo.{key} needs primus_turbo.fp8_linear_impl: traceable")
    if not delayed:
        for key, value in (
            ("fp8_linear_inductor_cast", inductor_cast),
            ("fp8_linear_shared_input_scales", shared),
            ("fp8_linear_scale_log", scale_log),
        ):
            if value:
                raise ValueError(f"primus_turbo.{key} needs primus_turbo.fp8_linear_delayed_scaling: true")
    return Settings(delayed, warmup, interval, inductor_cast, shared, backend)


def resolve(traceable: bool) -> Optional[Settings]:
    """Validate and bind the settings for the swap that is about to run.

    Returns ``None`` without the traceable linear.
    """
    settings = read_settings(traceable)
    # a new swap (a later job in the same process) starts its own scale log: in its own directory, under its own
    # names, even when an earlier job's log stopped after an error
    _SCALE_LOG["file"] = None
    if not traceable:
        return None
    DELAYED_SCALE_STATE.update(step=0, refresh=True)
    _SCHEDULE.update(warmup=settings.amax_warmup_steps, interval=settings.amax_refresh_interval)
    logger.info("%s traceable FP8 linear: default GEMM backend %s", _LOG_PREFIX, settings.gemm_backend)
    if settings.gemm_backend != "hipblaslt":
        _warn_if_backend_overridden(settings.gemm_backend)
    if settings.delayed_scaling:
        logger.info(
            "%s delayed tensorwise scaling: refresh the first %d forwards and every %d after",
            _LOG_PREFIX,
            settings.amax_warmup_steps,
            settings.amax_refresh_interval,
        )
    if settings.inductor_cast:
        logger.info("%s Inductor-fusible scaled casts on scaled forwards", _LOG_PREFIX)
    if settings.shared_input_scales:
        logger.info(
            "%s shared input scales: groups are found in one eager forward before the first step", _LOG_PREFIX
        )
        if not settings.inductor_cast:
            logger.warning(
                "%s primus_turbo.fp8_linear_shared_input_scales has no effect without "
                "primus_turbo.fp8_linear_inductor_cast: the extension's quantize ops are opaque to the "
                "compiler, so the shared casts are not deduplicated.",
                _LOG_PREFIX,
            )
    return settings


def gemm_backend_id(name: str) -> int:
    """Primus-Turbo's id for a GEMM backend; a clear error when the installed version lacks it."""
    try:
        from primus_turbo.pytorch.core.backend import BackendType

        return BackendType[name.upper()].value
    except (ImportError, KeyError) as exc:
        raise ValueError(
            f"primus_turbo.fp8_linear_gemm_backend={name!r} is not available in the installed primus_turbo"
        ) from exc


def _warn_if_backend_overridden(backend: str) -> None:
    from primus_turbo.pytorch.core.backend import GlobalBackendManager, PrecisionType

    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    # Global auto-tune, or auto-tune for FP8 alone (``PRIMUS_TURBO_GEMM_BACKEND=FP8:autotune``).
    if GlobalBackendManager.auto_tune_enabled() or getattr(choice, "auto_tune", False):
        logger.warning(
            "%s Primus-Turbo auto-tune is on and picks the FP8 GEMM backend per shape, so "
            "primus_turbo.fp8_linear_gemm_backend=%s only applies where auto-tune finds no backend.",
            _LOG_PREFIX,
            backend,
        )
    pinned = getattr(choice, "backend", choice)
    if pinned is not None:
        logger.warning(
            "%s PRIMUS_TURBO_GEMM_BACKEND pins the FP8 GEMMs to %s, which overrides "
            "primus_turbo.fp8_linear_gemm_backend=%s.",
            _LOG_PREFIX,
            pinned.name,
            backend,
        )


def advance_step() -> None:
    """Decide once per transformer forward whether this forward refreshes the scales."""
    step = DELAYED_SCALE_STATE["step"]
    interval = _SCHEDULE["interval"]
    DELAYED_SCALE_STATE["refresh"] = step < _SCHEDULE["warmup"] or (interval > 0 and step % interval == 0)
    DELAYED_SCALE_STATE["step"] = step + 1
    logger.debug("%s delayed-scale forward %d: refresh=%s", _LOG_PREFIX, step, DELAYED_SCALE_STATE["refresh"])


# None: not started; a path: the file this rank appends to; False: stopped after an error
_SCALE_LOG = {"file": None}


def log_scales(module) -> None:
    """Append the stored scales of ``module``'s FP8 linears (``primus_turbo.fp8_linear_scale_log: <dir>``), off by
    default.

    Called just before a refresh forward, so each line holds the scales the previous refresh stored, the ones
    every forward since then cast with: ``{"forward": n, "x": [...], "w": [...], "g": [...]}``, one entry per
    FP8 linear in module order, with the names in the file's first line. amax = dtype max / scale, so the ratio
    of a linear's consecutive entries is how far its amax moved between two refreshes. An amax that grew is a
    clipping risk, not proof of clipping: the growth may have happened only on the refresh forward (which casts
    dynamically) or during warm-up. With ``fp8_linear_delayed_gradient_scale`` false (the default) the gradient
    casts are dynamic and ``g`` is only what each refresh measured. A linear that shares another's input scale
    (``fp8_linear_shared_input_scales``) logs that scale as its ``x``. The scales are copied to the host in one
    transfer, a device sync once per refresh. The file is created on the first line, replacing one a previous
    run left in the same directory, and opened for each line only. Any error stops the log, not the run.
    """
    out = options.string("primus_turbo.fp8_linear_scale_log", "")
    step = DELAYED_SCALE_STATE["step"] - 1
    if not out or not DELAYED_SCALE_STATE["refresh"] or step < 1 or _SCALE_LOG["file"] is False:
        return
    linears = [(n, m) for n, m in module.named_modules() if hasattr(m, "_fp8_scale_g")]
    try:
        if _SCALE_LOG["file"] is None:
            from primus.backends.automodel.profiling.torch_profiler import current_rank

            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, f"scales_rank{current_rank()}.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"names": [n for n, _ in linears]}) + "\n")
            _SCALE_LOG["file"] = path
        keys = ("x", "w", "g")
        scales = [getattr(m, f"_fp8_scale_{key}").reshape(1) for key in keys for _, m in linears]
        values = torch.cat(scales).tolist() if scales else []
        row = {"forward": step}
        for i, key in enumerate(keys):
            row[key] = values[i * len(linears) : (i + 1) * len(linears)]
        with open(_SCALE_LOG["file"], "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not end a training run
        logger.warning("%s primus_turbo.fp8_linear_scale_log stopped: %s", _LOG_PREFIX, exc)
        _SCALE_LOG["file"] = False


@contextlib.contextmanager
def discover_shared_inputs(root):
    """Make FP8 linears that consume the same tensor share one input-scale buffer.

    Run one eager forward inside this context. A tensor is matched by object identity through a weakref, so a
    freed tensor whose memory is reused is never mistaken for the original. A linear called more than once per
    forward is left out, because its scale reflects whichever input it saw last.
    """
    linears = [m for m in root.modules() if hasattr(m, "_fp8_scale_x")]
    seen = []
    owner_of = {}
    calls = collections.Counter()

    def hook(module, args):
        calls[module] += 1
        x = args[0] if args else None
        if not isinstance(x, torch.Tensor):
            return
        for ref, owner in seen:
            if ref() is x:
                owner_of[module] = owner
                return
        seen.append((weakref.ref(x), module))
        owner_of[module] = module

    handles = [m.register_forward_pre_hook(hook) for m in linears]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()

    groups = collections.defaultdict(list)
    for module, owner in owner_of.items():
        groups[owner].append(module)
    shared = 0
    num_groups = 0
    for owner, members in groups.items():
        # A linear called more than once is left out, owner included: a twice-called owner can move to another
        # group, and its scale would then measure that group's input, not this one's.
        if len(members) < 2 or calls[owner] != 1 or any(calls[m] != 1 for m in members):
            continue
        num_groups += 1
        for member in members:
            if member is owner:
                continue
            member._fp8_scale_x = owner._fp8_scale_x
            member._fp8_scale_x_owner = False
            shared += 1
    logger.info(
        "%s shared input scales: %d linears in %d groups now reuse their group's quantized input "
        "(%d FP8 linears seen)",
        _LOG_PREFIX,
        shared + num_groups,
        num_groups,
        len(linears),
    )


def install_step_counter(module, *, discover_shared_input_scales: bool = False) -> None:
    """Advance the delayed-scaling schedule once per training forward of ``module``.

    With ``discover_shared_input_scales`` the first training call also runs the discovery forward. It needs
    real tensor identities, so it runs eagerly, and without grad, so it saves no activations and leaves peak
    memory unchanged. Eval-mode calls pass straight through.
    """
    if getattr(module, "_primus_fp8_step_counter", False):
        return
    original_forward = module.forward
    pending_discovery = [discover_shared_input_scales]

    @functools.wraps(original_forward)
    def forward(*args, **kwargs):
        if not module.training:
            return original_forward(*args, **kwargs)
        advance_step()
        log_scales(module)
        if pending_discovery[0]:
            pending_discovery[0] = False
            with torch.no_grad(), torch.compiler.set_stance("force_eager"), discover_shared_inputs(module):
                original_forward(*args, **kwargs)
        return original_forward(*args, **kwargs)

    module.forward = forward
    module._primus_fp8_step_counter = True
