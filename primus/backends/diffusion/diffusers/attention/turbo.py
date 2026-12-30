###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo attention: the model-build hook that selects it, and the processor of the processor base.

How Primus-Turbo attention reaches a model:

* Stock diffusers attention modules (every in-tree model) go through diffusers' attention dispatch. With
  ``backend: flash`` or ``fp8`` the build hook (:class:`AttentionBuildHook`) rebinds diffusers' FLASH/AITER backend
  functions to Primus-Turbo (:func:`diffusers_backend.install_turbo_attention`) and calls
  ``model.set_attention_backend("flash")``. The model is not edited.
* :class:`TurboProcessor` (registered as ``flash`` and ``fp8``) serves only a model that calls
  ``attention.base.get_processor(name)`` itself, by name. The option does not change what ``get_processor()``
  returns without a name.

Calls Turbo cannot serve (masks, dropout, grouped-query heads, an unsupported dtype) fall back to torch SDPA, so every
model runs on ``sdpa`` and on Turbo without edits. With ``fp8``, a call whose key length is not a multiple of 64 runs
the bf16 Turbo kernel instead (the FP8 kernel cannot take it); under Ulysses context parallelism the length that
counts is the gathered one (the local length times the Ulysses degree).

Options (``primus_diffusion_attention``): ``backend`` (``sdpa`` | ``flash`` | ``fp8``, default ``flash``),
``deterministic`` (default false). ``sdpa`` leaves the Turbo hook off and runs plain torch SDPA. With the key unset,
a Primus-Turbo that cannot be used (it does not import, finds no GPU, another attention override owns diffusers'
FLASH/AITER backends, or diffusers has no ``flash_attn`` for its FLASH name) logs a warning and runs torch SDPA; an
explicit ``flash`` / ``fp8`` raises at model build instead.

Which backend runs is answered in one place. :func:`configured_backend` is the choice the options make (the hook's own
decision) and :func:`installed_backend` is what the hook installed once it has run; setup code that needs to know
reads :func:`installed_backend`, never the option. Both take the model (or its class) the answer is for: a model that
sets ``attention_dispatch = False`` (its attention processor calls torch SDPA directly, as Mochi's does) runs ``sdpa``
whenever the key is unset, whatever the default is; an explicit ``flash`` / ``fp8`` stands and fails at setup, in the
model's own ``set_attention_backend``. A reader that runs before the hook and knows the model passes it.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.attention import base
from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

logger = logging.getLogger(__name__)

options.declare("primus_diffusion_attention", "backend", "deterministic")

BACKENDS = ("sdpa", "flash", "fp8")
#: The backend when ``primus_diffusion_attention.backend`` is not set. Torch SDPA's backward runs AOTriton kernels,
#: much slower than the aiter backward behind Turbo flash on Wan 2.1 14B self-attention.
DEFAULT_BACKEND = "flash"
_BACKEND_KEY = "primus_diffusion_attention.backend"
#: Build-hook order: attention runs first (see ``ExtensionPoints.build_model``).
ATTENTION_HOOK_ORDER = 100


#: What :meth:`AttentionBuildHook.apply` left in place; None until the hook has run (one model build per run).
_installed: Optional[str] = None


def _default_blocker(backend: str) -> Optional[str]:
    """Why the default ``backend`` (``flash`` or ``fp8``) cannot run here, or None when it can. Only the key-unset path
    asks: an explicit choice is never downgraded. Checked in the order the hook would fail."""
    try:
        db.check_turbo_attention(backend == "fp8")
    except (ImportError, RuntimeError) as exc:  # RuntimeError: Primus-Turbo imports but finds no GPU
        return f"Primus-Turbo cannot be used ({exc})"
    try:
        from diffusers.models import attention_dispatch as ad
    except ImportError as exc:
        return f"diffusers' attention dispatch cannot be imported ({exc})"
    owners = set()
    for name_str, _ in db.TARGET_BACKENDS:
        fn = ad._AttentionBackendRegistry._backends.get(getattr(ad.AttentionBackendName, name_str, None))
        owner = getattr(fn, db.MARKER, None)
        # a Turbo install of ours is not a conflict
        if owner not in (None, db.OVERRIDE_FLASH, db.OVERRIDE_FP8):
            owners.add(owner)
    if owners:
        names = ", ".join(sorted(owners))
        return f"another attention override ({names}) owns diffusers' FLASH/AITER backends"
    if not getattr(ad, "_CAN_USE_FLASH_ATTN", True):
        return "diffusers' FLASH backend needs the flash_attn package, which is missing or too old"
    return None


def configured_backend(model: Any = None) -> str:
    """The attention backend the options select, as the build hook decides it (``sdpa``, ``flash`` or ``fp8``).

    An explicit value stands; a name outside :data:`BACKENDS` is a ``ValueError`` here, so a setup reader reports the
    wrong name instead of something that follows from it. With the key unset (or empty) the answer is
    :data:`DEFAULT_BACKEND` when it can run here and ``sdpa`` when it cannot: Primus-Turbo does not import or finds no
    GPU, another override owns diffusers' FLASH/AITER backends, or diffusers has no ``flash_attn`` for its FLASH
    name (``set_attention_backend("flash")`` checks that). ``sdpa`` also when ``model`` (an instance or a class) does
    not use diffusers' attention dispatch (``attention_dispatch = False``)."""
    backend = options.string(_BACKEND_KEY, DEFAULT_BACKEND)
    if backend not in BACKENDS:
        raise ValueError(f"{_BACKEND_KEY} must be one of {BACKENDS}, got {backend!r}")
    if backend == "sdpa" or options.explicit(_BACKEND_KEY):
        return backend
    if model is not None and not getattr(model, "attention_dispatch", True):
        return "sdpa"
    return "sdpa" if _default_blocker(backend) else backend


def installed_backend(model: Any = None) -> str:
    """The attention backend this run uses. After :meth:`AttentionBuildHook.apply` ran, what it really installed:
    ``flash`` or ``fp8`` only when :func:`diffusers_backend.install_turbo_attention` succeeded, ``sdpa`` when the hook
    did not install Turbo. Before the hook ran (setup code), :func:`configured_backend` for ``model``, so both answers
    agree.
    """
    return _installed if _installed is not None else configured_backend(model)


def reset_installed() -> None:
    """Forget what the hook installed (tests: the state is per process)."""
    global _installed
    _installed = None


class TurboProcessor(base.AttentionProcessor):
    """``q, k, v`` are ``[batch, seq, heads, head_dim]``; no mask, causal flag honoured. Single device: context
    parallelism goes through the diffusers backend (``diffusers_backend``), not this processor."""

    def __init__(self, mode: str = "flash", deterministic: bool = False):
        if mode not in db.MODES:
            raise ValueError(f"unknown turbo attention mode {mode!r}")
        self.name = mode
        self.mode = mode
        self.deterministic = deterministic
        self._sdpa = base.SDPAProcessor()

    def _unsupported(self, q, k, v, attn_mask, is_causal) -> Optional[str]:
        if attn_mask is not None:
            return "an attn_mask was supplied"
        if not q.is_cuda:
            return "the tensors are not on a GPU"
        return (db._unsupported_fp8 if self.mode == "fp8" else db._unsupported_shape)(q, k, v, is_causal)

    def __call__(self, q, k, v, *, attn_mask=None, is_causal=False, scale=None):
        q, k, v = db._autocast_inputs(
            q, k, v
        )  # as the diffusers route does: fp32 QK norms hand over fp32 tensors
        reason = self._unsupported(q, k, v, attn_mask, is_causal)
        if reason is not None:
            db._warn_once(
                f"processor:{self.mode}:{reason}",
                "[PrimusTurboAttn] processor '%s' falling back to torch SDPA because %s.",
                self.mode,
                reason,
            )
            return self._sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
        kernel = (db._fp8_kernel if self.mode == "fp8" else db._flash_kernel)(self.deterministic)
        return kernel(q, k, v, softmax_scale=scale, causal=is_causal)


_FACTORIES: dict = {}


def _factory(mode: str):
    """One stable factory per mode, so re-importing ``register`` is idempotent."""
    if mode not in _FACTORIES:

        def make(mode=mode):
            return TurboProcessor(mode, options.flag("primus_diffusion_attention.deterministic"))

        _FACTORIES[mode] = make
    return _FACTORIES[mode]


def register_processors() -> None:
    for mode in db.MODES:
        base.register_processor(mode, _factory(mode))


class CompiledAttentionNoticeCallback(BaseStepCallback):
    """After the first step, says so when Turbo attention is installed and no attention call announced itself.

    A call that dynamo traces logs nothing (see ``diffusers_backend._tracing``), so a run whose attention calls all
    run inside compiled blocks never logs ``first call served`` or the reason of a fallback. The callback runs on the
    eager side and touches no state a compiled block reads, so it cannot cost a compiled entry."""

    priority = 90  # after resilience (50), before the metrics callback (100)

    def __init__(self) -> None:
        self._checked = False

    def on_step_end(self, trainer: Any, step: int, metrics: Any) -> None:
        if self._checked:
            return
        self._checked = True
        if _installed in (None, "sdpa") or db.first_call_announced():
            return
        logger.info(
            "[PrimusTurboAttn] backend '%s' is installed, and no attention call logged 'first call served' during "
            "the first step: either the attention calls run inside compiled blocks, which cannot log (their fallback "
            "messages are not logged either), or the model reaches attention by another route.",
            _installed,
        )


class AttentionBuildHook:
    """Model-build hook: selects the attention implementation from ``primus_diffusion_attention.backend``."""

    name = "attention"
    order = ATTENTION_HOOK_ORDER

    def capability_requests(self, config: Any = None) -> dict:
        """The fp8 attention backend needs the model's ``fp8`` capability. A backend name outside :data:`BACKENDS` is a
        ``ValueError`` from :func:`configured_backend`, here at setup and again in ``apply``."""
        return {"fp8": configured_backend() == "fp8"}

    def applies(self, model: Any, config: Any) -> bool:
        return True  # every build goes through apply, which records what it left in place (``sdpa`` included)

    def apply(self, model: Any, config: Any) -> Any:
        global _installed
        backend = configured_backend(model)
        if backend == "sdpa":
            _installed = "sdpa"
            wanted = options.string(_BACKEND_KEY, DEFAULT_BACKEND)
            if wanted != "sdpa":  # the key is unset and the default cannot run here
                logger.warning(
                    "%s is not set (default %r) and %s: running torch SDPA. Set backend: sdpa to silence this.",
                    _BACKEND_KEY,
                    wanted,
                    _default_blocker(wanted),
                )
            return model
        deterministic = options.flag("primus_diffusion_attention.deterministic")
        previous = (
            _installed  # what an earlier build in this process left; a failed build must leave it as it was
        )
        if not db.install_turbo_attention(backend, deterministic=deterministic, configured_backend="flash"):
            raise RuntimeError(
                f"{_BACKEND_KEY}={backend!r} could not be installed: another attention "
                "override (for example AutoModel's) owns diffusers' FLASH/AITER backends in this process."
            )
        set_backend: Optional[Any] = getattr(model, "set_attention_backend", None)
        if set_backend is not None:
            try:
                set_backend("flash")  # the diffusers name whose function install_turbo_attention rebound
            except Exception:
                # diffusers checks that flash-attn is installed here and raises when it is not, after the FLASH entry
                # was rebound: put the registry back, so a failed build does not leave Turbo attention half installed.
                # Installing replaced an earlier build's install of Turbo, so that one is put back too
                db.uninstall_turbo_attention()
                if previous in db.MODES:
                    db.install_turbo_attention(
                        previous, deterministic=deterministic, configured_backend="flash"
                    )
                raise
        _installed = backend
        for reason in db.static_fallback_reasons(model, backend == "fp8"):
            logger.info("[PrimusTurboAttn] backend '%s': %s.", backend, reason)
        return model
