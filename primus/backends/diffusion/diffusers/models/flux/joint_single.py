###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Flux single blocks on one joint stream (``primus_diffusion_flux.joint_single_stream``).

diffusers' single block takes the two streams ``(hidden_states, encoder_hidden_states)``, concatenates them, and hands back
two slices of its joint output; the next block concatenates them again. Each of the 38 blocks therefore ends in two
non-contiguous slices (the batch stride is ``(text + image) * D``, not ``image * D``). In the backward the two gradients the
next block returns are slices of one joint gradient, and AOTAutograd makes every tangent of a compiled block contiguous
before it runs it: two ``maybe_strided_chunk_copy`` kernels per single block, each moving a half of the joint tensor
outside every compiled graph, so Inductor cannot fold them into the
kernels that read the tangents. With the key on the model keeps the joint tensor from the first single block to the last: it
is concatenated once before the first block and sliced once after the last, the blocks take and return the joint tensor
(no concatenation, no slicing, the tangent of a block's output is the whole contiguous joint gradient), and the single
block's gated residual has no split.

How it is done without a copy of the model's forward. ``PrimusFluxTransformer`` does not override ``forward``; diffusers'
loops over ``self.single_transformer_blocks``, calls each block with keywords and unpacks ``(encoder_hidden_states,
hidden_states)``. The key binds a ``forward`` to the model *instance* that runs diffusers' own forward with that list swapped,
for the duration of the call, for a one-item stand-in whose single "block" is the joint loop above; everything else of the
forward (the embedders, the rotary table, the double blocks, ``norm_out``, ``proj_out``, the LoRA-scale wrapper) is diffusers'
code, run as it is. The swap relies on the forward's source, so it is pinned (:data:`fused_forwards.MODEL_FORWARD_DIGEST`):
another source raises at build, as the other bound forwards do.

What it needs, and what it refuses (at build; a request that cannot be honoured is never ignored): ``fused_single_mlp`` on (the
joint stream is a mode of the forward that key binds: ``encoder_hidden_states=None``), every single block bound by it, no LoRA,
no context / tensor / pipeline parallelism (trainer setup), an existing instance ``forward`` on the model, diffusers' own
gradient checkpointing (``model.gradient_checkpointing``, whose loop would checkpoint the whole stand-in as one function),
and a diffusers forward other than the pinned one. A call with ``controlnet_single_block_samples`` raises: the residual those add
belongs to the image stream, which no block sees here.

Numerics: the same arithmetic on the same values, in the same order; what changes is which tensors exist. The joint tensor is
concatenated outside the compiled blocks, so each block receives a contiguous input of one stride layout (stock blocks see a
contiguous first input and sliced later ones, which ``prepare_for_compile`` equalises with a clone). A run is therefore not
guaranteed bit-identical to the pair mode, because Inductor fuses a different graph; check the numerics before relying on it.

The build hook runs at order 216: after ``fused_single_mlp`` (215), before the LoRA slot (250), context parallelism,
activation checkpointing, compile preparation and FSDP.
"""

from __future__ import annotations

import inspect
import logging
import types
from typing import Any, Callable, Iterator

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux import fused_forwards as fwd
from primus.backends.diffusion.diffusers.models.flux import fused_single_mlp
from primus.backends.diffusion.diffusers.models.flux.fused_ops import (
    SINGLE_MLP_KEY,
    lora_active,
)

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_flux"
KEY = f"{SECTION}.joint_single_stream"
options.declare(
    SECTION, "joint_single_stream"
)  # keep one joint text + image tensor through the single blocks (false)

JOINT_SINGLE_HOOK_ORDER = 216
_MARKER = "_primus_flux_joint_single"  # on the model's bound forward
_BLOCKS = "single_transformer_blocks"


def option() -> bool:
    return options.flag(KEY, False)


def log(message: str) -> None:
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


# --- the stand-in for the single-block list ----------------------------------------------------


class JointRunner:
    """Stands in for ``single_transformer_blocks`` while one forward runs: iterating it yields one callable, diffusers'
    loop calls it as it would call a block (keywords, ``(encoder_hidden_states, hidden_states)`` back), and it runs the real
    blocks on the joint stream. Not a module: it is never registered, only set in the model's ``_modules`` for the call.
    """

    def __init__(self, blocks) -> None:
        self._blocks = blocks

    def __iter__(self) -> Iterator[Callable]:
        yield self.run

    def __len__(self) -> int:
        return 1

    def run(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb=None,
        joint_attention_kwargs=None,
    ):
        text_seq_len = encoder_hidden_states.shape[1]
        joint = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        for block in self._blocks:
            joint = block(
                hidden_states=joint,
                encoder_hidden_states=None,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        return joint[:, :text_seq_len], joint[:, text_seq_len:]


def build_forward(stock: Callable) -> Callable:
    """The model's forward with the single blocks on the joint stream: ``stock`` (diffusers') run with the block list swapped
    for a :class:`JointRunner` until it returns."""
    signature = inspect.signature(stock)

    def forward(self, *args, **kwargs):
        arguments = signature.bind(self, *args, **kwargs).arguments
        if arguments.get("controlnet_single_block_samples") is not None:
            raise ValueError(
                f"{KEY}: controlnet_single_block_samples is not supported (the residual it adds belongs to the image "
                "stream, which the joint single blocks do not see); turn the key off"
            )
        if torch.is_grad_enabled() and getattr(self, "gradient_checkpointing", False):
            raise ValueError(
                f"{KEY}: diffusers' gradient checkpointing (model.gradient_checkpointing) would checkpoint the whole "
                "joint loop as one function; use primus_diffusion_parallel.activation_checkpointing, or turn the key off"
            )
        modules = self._modules
        blocks = modules[_BLOCKS]
        modules[_BLOCKS] = JointRunner(blocks)
        try:
            return stock(self, *args, **kwargs)
        finally:
            modules[_BLOCKS] = blocks

    setattr(forward, _MARKER, True)
    return forward


# --- build-time checks and binding -------------------------------------------------------------


def _check_pinned(stock: Callable) -> None:
    raw = getattr(stock, "__wrapped__", stock)
    if fwd.digest(raw) != fwd.MODEL_FORWARD_DIGEST:
        raise ValueError(
            f"{KEY} runs diffusers' FluxTransformer2DModel.forward (0.39.0's and 0.43.0's, the versions that were read) "
            "with the single blocks swapped for the joint loop; this forward differs (another diffusers version, or "
            "another patch wrapped it)"
        )


def check_model(model: Any) -> None:
    """Raise ``ValueError`` for what the key cannot honour on ``model`` (module docstring)."""
    blocks = getattr(model, _BLOCKS, None)
    if blocks is None or len(blocks) == 0:
        raise ValueError(f"{KEY}: {type(model).__name__} has no {_BLOCKS} (a Flux option)")
    if not options.flag(SINGLE_MLP_KEY, False):
        raise ValueError(
            f"{KEY} is a mode of the single-block forward that {SINGLE_MLP_KEY} binds: also turn on {SINGLE_MLP_KEY}, or "
            f"turn {KEY} off"
        )
    for i, block in enumerate(blocks):
        inner = getattr(block, "_checkpoint_wrapped_module", block)
        if not (fused_single_mlp.is_bound(inner) and getattr(inner, fused_single_mlp.JOINT_FLAG, False)):
            raise ValueError(
                f"{KEY}: {_BLOCKS}[{i}] does not run the {SINGLE_MLP_KEY} forward (bound by hook order "
                f"{fused_single_mlp.FUSED_SINGLE_MLP_HOOK_ORDER}), which is the one that takes the joint stream"
            )
    if "forward" in vars(model):
        raise ValueError(f"{KEY}: the model already has an instance forward; replacing it would drop it")
    if getattr(model, "gradient_checkpointing", False):
        raise ValueError(
            f"{KEY}: the model has diffusers' gradient checkpointing on; see the key's documentation"
        )
    _check_pinned(type(model).forward)


def install(model: Any) -> Any:
    """Bind the joint-stream forward to ``model`` (the instance, not the class). Idempotent."""
    if getattr(getattr(model, "forward", None), _MARKER, False):
        return model
    check_model(model)
    fn = build_forward(type(model).forward)
    model.forward = types.MethodType(fn, model)
    log(
        f"joint single stream: the {len(getattr(model, _BLOCKS))} single blocks take and return one joint text + image "
        "tensor (concatenated once before the first, sliced once after the last)"
    )
    return model


def is_installed(model: Any) -> bool:
    return bool(getattr(getattr(model, "forward", None), _MARKER, False))


class JointSingleStreamBuildHook:
    name = "flux_joint_single_stream"
    order = JOINT_SINGLE_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return option()

    def apply(self, model: Any, config: Any) -> Any:
        if lora_active(config):
            raise ValueError(f"{KEY} is not supported with LoRA (primus_diffusion_lora.rank > 0)")
        return install(model)
