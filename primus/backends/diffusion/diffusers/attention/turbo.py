###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo attention behind the processor base, and the model-build hook that selects it.

Two routes, one option:

* Models that use ``attention.base.get_processor(...)`` (the processor base) get
  :class:`TurboProcessor`, registered as ``flash`` and ``fp8``.
* Stock diffusers attention modules (the subclasses of diffusers models) go through diffusers'
  attention dispatch; :func:`diffusers_backend.install_turbo_attention` rebinds that to Primus-Turbo.

Both fall back to SDPA / the original kernel for calls Turbo cannot serve, so every model runs on the
default ``sdpa`` and on Turbo without edits.

Options (``primus_diffusion_attention``): ``backend`` (``sdpa`` | ``flash`` | ``fp8``, default ``sdpa``),
``deterministic`` (default false).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.attention import base
from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

logger = logging.getLogger(__name__)

options.declare("primus_diffusion_attention", "backend", "deterministic")
for _key in ("cp_ulysses_degree", "cp_ring_degree"):
    options.declare_removed(
        "primus_diffusion_attention",
        _key,
        "context parallelism is configured in one place: parallelism.sp_size (total degree) and "
        "parallelism.ring_degree (the ring part, default 1 = all Ulysses)",
    )

BACKENDS = ("sdpa", "flash", "fp8")
#: Build-hook order: attention runs first (see ``ExtensionPoints.build_model``).
ATTENTION_HOOK_ORDER = 100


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

    def __call__(self, q, k, v, *, attn_mask=None, is_causal=False, scale=None):
        if (
            attn_mask is not None
            or not q.is_cuda
            or db._unsupported_shape(q, k, v, is_causal, self.mode == "fp8") is not None
        ):
            return self._sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
        if self.mode == "fp8" and db._unsupported_fp8(q, k, v, is_causal) is not None:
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


class AttentionBuildHook:
    """Model-build hook: selects the attention implementation from ``primus_diffusion_attention.backend``."""

    name = "attention"
    order = ATTENTION_HOOK_ORDER

    def capability_requests(self, config: Any = None) -> dict:
        """The fp8 attention backend needs the model's ``fp8`` capability (a wrong backend name fails in ``apply``)."""
        return {"fp8": options.string("primus_diffusion_attention.backend", "sdpa") == "fp8"}

    def applies(self, model: Any, config: Any) -> bool:
        return options.string("primus_diffusion_attention.backend", "sdpa") != "sdpa"

    def apply(self, model: Any, config: Any) -> Any:
        backend = options.string("primus_diffusion_attention.backend", "sdpa")
        if backend not in BACKENDS:
            raise ValueError(f"primus_diffusion_attention.backend must be one of {BACKENDS}, got {backend!r}")
        deterministic = options.flag("primus_diffusion_attention.deterministic")
        if not db.install_turbo_attention(backend, deterministic=deterministic, configured_backend="flash"):
            raise RuntimeError(
                f"primus_diffusion_attention.backend={backend!r} could not be installed: another attention "
                "override (for example AutoModel's) owns diffusers' FLASH/AITER backends in this process."
            )
        set_backend: Optional[Any] = getattr(model, "set_attention_backend", None)
        if set_backend is not None:
            set_backend("flash")  # the diffusers name whose function install_turbo_attention rebound
        return model
