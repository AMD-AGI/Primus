###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Full activation checkpointing that keeps chosen outputs (PyTorch selective checkpointing, one policy).

Every checkpointed block is still recomputed in the backward, except for the outputs this policy saves:

* ``keep_self_attention_outputs``: the output (and log-sum-exp) of each self-attention forward, so the recompute skips
  the attention forward, the largest op of a Wan block at video sequence lengths. Cross-attention (keys of another
  length, a text prompt) is cheap to recompute and not kept: query and key shapes must match.
* ``keep_ffn_up_outputs``: the output of each block's FFN up-projection (``model.ac_ffn_up_linears()``), so the
  recompute skips that GEMM.

Everything else is ``PREFER_RECOMPUTE``, so the backward sees the same tensors as under full AC (keeping an output is
not approximating it). This is what AutoModel's ``primus_wan.ac_keep_self_attention`` / ``ac_keep_ffn_up`` do.

Eager FFN-up keeping: the up-projection is a plain ``nn.Linear`` whose forward is marked (a depth counter) while it
runs, and the policy saves the ``aten.addmm`` / ``aten.mm`` it dispatches under the mark. Compiled blocks dispatch no
per-op aten calls, so under ``primus_diffusion_compile`` only the attention outputs can be kept (a Turbo
``kept_linear`` custom op would be needed for the linear; not implemented); the combination is refused at build time.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Sequence

from primus.backends.diffusion.diffusers import options

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_parallel"
KEEP_ATTENTION_KEY = f"{SECTION}.keep_self_attention_outputs"
KEEP_FFN_UP_KEY = f"{SECTION}.keep_ffn_up_outputs"

#: attention forwards whose outputs are kept, as ``torch.ops`` paths: Primus-Turbo's aiter flash attention (a custom op
#: inside its autograd function; ``attention.backend: flash``), its Triton attention forward (the op the FP8 attention
#: runs, ``attention.backend: fp8``) and PyTorch's fused SDPA forwards. Ops missing from the running build are skipped.
ATTENTION_FORWARD_OPS = (
    "primus_turbo.attention_aiter_forward_impl",
    "primus_turbo.attention_triton_forward_impl",
    "aten._scaled_dot_product_flash_attention",
    "aten._scaled_dot_product_flash_attention_for_cpu",
    "aten._scaled_dot_product_efficient_attention",
    "aten._scaled_dot_product_cudnn_attention",
    "aten._scaled_dot_product_fused_attention_overrideable",
)
#: the GEMMs ``F.linear`` dispatches (with / without bias); kept only while a marked linear runs
LINEAR_GEMM_OPS = ("aten.addmm", "aten.mm")

_state = threading.local()


def _log(message: str) -> None:
    """Rank-0 log line (never fails the run)."""
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail a training step
        _LOG.debug("rank-0 log line not written", exc_info=True)


def keep_options() -> "tuple[bool, bool]":
    """``(keep_self_attention_outputs, keep_ffn_up_outputs)``, both default off. Raises when either is set without
    ``primus_diffusion_parallel.activation_checkpointing`` (nothing would be checkpointed, so nothing kept).
    """
    attention = options.flag(KEEP_ATTENTION_KEY, False)
    ffn_up = options.flag(KEEP_FFN_UP_KEY, False)
    if (attention or ffn_up) and not options.flag(f"{SECTION}.activation_checkpointing", False):
        raise ValueError(
            f"{KEEP_ATTENTION_KEY} / {KEEP_FFN_UP_KEY} keep outputs of a checkpointed block: set "
            f"{SECTION}.activation_checkpointing: true"
        )
    if ffn_up:
        from primus.backends.diffusion.diffusers.compile.config import CompileConfig

        if CompileConfig.from_options().enable:
            raise ValueError(
                f"{KEEP_FFN_UP_KEY} is not supported with primus_diffusion_compile: a compiled block runs the GEMM as "
                "one fused graph the policy cannot see (needs a Turbo kept-linear op). Keep the attention outputs "
                f"only ({KEEP_ATTENTION_KEY}) or turn compile off."
            )
    return attention, ffn_up


def resolve_ops(paths: Sequence[str]) -> frozenset:
    """Every overload of the given ``torch.ops`` paths (``namespace.name``) the running build registers."""
    import torch

    ops = set()
    for path in paths:
        namespace, name = path.split(".", 1)
        try:
            packet = getattr(getattr(torch.ops, namespace), name)
        except (AttributeError, RuntimeError):
            continue
        ops.update(getattr(packet, overload) for overload in packet.overloads())
    return frozenset(ops)


def is_self_attention(args: Sequence[Any]) -> bool:
    """Whether an attention forward's query and key have the same shape (``[b, s, h, d]`` Turbo and ``[b, h, s, d]``
    SDPA alike); cross-attention keys come from another sequence."""
    if len(args) < 2:
        return False
    q, k = args[0], args[1]
    return hasattr(q, "shape") and hasattr(k, "shape") and tuple(q.shape) == tuple(k.shape)


def _marked(linear: Any) -> Callable:
    inner = linear.forward

    def forward(*args, **kwargs):
        _state.depth = getattr(_state, "depth", 0) + 1
        try:
            return inner(*args, **kwargs)
        finally:
            _state.depth -= 1

    return forward


def mark_linears(linears: Sequence[Any]) -> int:
    """Mark each plain ``nn.Linear`` so the policy can recognise its GEMM; returns how many were marked (a quantized
    or LoRA-wrapped linear is left as it is: its output is recomputed)."""
    import torch

    marked = 0
    for linear in linears:
        if type(linear) is torch.nn.Linear and not getattr(linear, "_primus_ac_marked", False):
            linear.forward = _marked(linear)  # an instance attribute: the bound original runs inside the mark
            linear._primus_ac_marked = True
            marked += 1
        elif getattr(linear, "_primus_ac_marked", False):
            marked += 1
    return marked


class SelectiveContext:
    """The ``context_fn`` of the checkpoint wrappers: saves the chosen outputs and recomputes the rest. Op sets are
    resolved once, at the first checkpointed region, after the attention backend has registered its ops. ``blocks``
    (the number of wrapped blocks, set by the wrapping code) lets it report, once, what the first forward kept.
    """

    def __init__(self, keep_attention: bool, keep_ffn_up: bool):
        self.keep_attention = keep_attention
        self.keep_ffn_up = keep_ffn_up
        self.blocks: "int | None" = None
        self.attention_ops: "frozenset | None" = None
        self.gemm_ops: "frozenset | None" = None
        self.kept = {"attention": 0, "ffn_up": 0}  # saved outputs of the first forward
        self.regions = 0
        self.reported = False

    def _report_first_forward(self) -> None:
        self.reported = True
        _log(
            f"selective AC: the first forward kept {self.kept['attention']} self-attention output(s) and "
            f"{self.kept['ffn_up']} FFN-up output(s) over {self.blocks} block(s) (0 for an enabled kind means the "
            "policy does not match the running ops: nothing is saved for it)"
        )

    def __call__(self):
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        if self.attention_ops is None:
            self.attention_ops = resolve_ops(ATTENTION_FORWARD_OPS) if self.keep_attention else frozenset()
            self.gemm_ops = resolve_ops(LINEAR_GEMM_OPS) if self.keep_ffn_up else frozenset()
        self.regions += 1
        if not self.reported and self.blocks is not None and self.regions > self.blocks:
            self._report_first_forward()  # a block's region opens again: the first forward is complete

        def policy(ctx, func, *args, **kwargs):
            counting = not self.reported and not ctx.is_recompute
            if func in self.attention_ops and is_self_attention(args):
                if counting:
                    self.kept["attention"] += 1
                return CheckpointPolicy.MUST_SAVE
            if func in self.gemm_ops and getattr(_state, "depth", 0) > 0:
                if counting:
                    self.kept["ffn_up"] += 1
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        return create_selective_checkpoint_contexts(policy)


def make_context_fn(keep_attention: bool, keep_ffn_up: bool) -> SelectiveContext:
    return SelectiveContext(keep_attention, keep_ffn_up)


def log_options(blocks: int, keep_attention: bool, keep_ffn_up: bool) -> None:
    """One rank-0 line at build time: how many blocks are checkpointed selectively and which outputs are kept."""
    _log(
        f"selective AC: {blocks} checkpointed block(s), keep_self_attention_outputs={keep_attention}, "
        f"keep_ffn_up_outputs={keep_ffn_up}"
    )


def prepare(model: Any, keep_attention: bool, keep_ffn_up: bool) -> SelectiveContext:
    """Mark the model's FFN-up linears (``ac_ffn_up_linears()``) when asked and return the ``context_fn``."""
    if keep_ffn_up:
        getter = getattr(model, "ac_ffn_up_linears", None)
        if getter is None:
            raise ValueError(f"{KEEP_FFN_UP_KEY}: {type(model).__name__} has no ac_ffn_up_linears()")
        linears = list(getter())
        marked = mark_linears(linears)
        _log(f"selective AC: keeping the outputs of {marked} of {len(linears)} FFN up-projections")
        if not marked:
            raise ValueError(f"{KEEP_FFN_UP_KEY}: none of the FFN up-projections is a plain nn.Linear")
    return make_context_fn(keep_attention, keep_ffn_up)
