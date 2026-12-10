###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The attention processor base that model subclasses use.

Models never call a kernel directly. Their attention modules use an :class:`AttentionProcessor`,
and the Primus-Turbo kernels install themselves as a model-build hook that swaps the
processor. SDPA is the default, so every model works without Primus-Turbo.

``q``, ``k``, ``v`` are ``[batch, seq, heads, head_dim]`` (the layout flash kernels read).
Import-light: torch is imported on first call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Optional

if TYPE_CHECKING:  # pragma: no cover
    import torch


class AttentionProcessor:
    """Computes scaled dot-product attention; subclasses replace ``__call__``."""

    name = "base"

    def __call__(
        self,
        q: "torch.Tensor",
        k: "torch.Tensor",
        v: "torch.Tensor",
        *,
        attn_mask: Optional["torch.Tensor"] = None,
        is_causal: bool = False,
        scale: Optional[float] = None,
    ) -> "torch.Tensor":
        raise NotImplementedError


class SDPAProcessor(AttentionProcessor):
    """Reference implementation on ``torch.nn.functional.scaled_dot_product_attention``.

    ``q``, ``k``, ``v`` are ``[batch, seq, heads, dim]``. ``attn_mask`` is passed to SDPA unchanged, so it must already
    be broadcastable to ``[batch, heads, seq_q, seq_k]`` (a key-padding mask ``[batch, seq_k]`` needs
    ``mask[:, None, None, :]``).
    """

    name = "sdpa"

    def __call__(self, q, k, v, *, attn_mask=None, is_causal=False, scale=None):
        import torch.nn.functional as F

        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
        )
        return out.transpose(1, 2)


_PROCESSORS: Dict[str, Callable[[], AttentionProcessor]] = {"sdpa": SDPAProcessor}


def register_processor(name: str, factory: Callable[[], AttentionProcessor]) -> None:
    """Register a processor factory."""
    if name in _PROCESSORS and _PROCESSORS[name] is not factory:
        raise ValueError(f"attention processor {name!r} is already registered")
    _PROCESSORS[name] = factory


def get_processor(name: str = "sdpa") -> AttentionProcessor:
    try:
        factory = _PROCESSORS[name]
    except KeyError:
        raise ValueError(f"unknown attention processor {name!r}; registered: {sorted(_PROCESSORS)}") from None
    return factory()


def available_processors() -> list:
    return sorted(_PROCESSORS)
