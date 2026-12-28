###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The LM head and the loss on the supervised positions only (``sft_supervised_rows_head``).

An SFT sample supervises few of its tokens (an image-QA answer: a handful out of one or two
thousand), yet the model's output layer projects every position onto the vocabulary and the
cross entropy runs on all of them before the loss mask drops the rest. :func:`supervised_rows_loss`
is a ``GPTModel`` output processor (``forward(..., output_processor=)``) that gathers the
supervised positions' hidden states first, runs the same output layer, logit scaling and loss on
those rows, and scatters the losses back into a ``[b, s]`` tensor that is zero elsewhere, so the
caller's masked loss reads the same values. The unsupervised positions get no gradient from the
head either way (their loss is masked), so the gradients are the same up to the rounding of the
head's GEMMs, which now sum over fewer rows.

The row index is built on the host from the batch's loss mask (:func:`supervised_row_index`): no
device sync. The row count is rounded up to a multiple of ``ROW_MULTIPLE`` with repeats of the
first row, whose loss is added with weight 0, so the head sees few distinct shapes and a
micro-batch without a supervised token still has a loss connected to the graph.
"""

import functools
from typing import Optional, Tuple

import torch

from primus.core.utils.module_utils import warning_rank_0

ROW_MULTIPLE = 16

__all__ = ["ROW_MULTIPLE", "supervised_row_index", "supervised_rows_kwargs", "supervised_rows_loss"]


def supervised_row_index(loss_mask: torch.Tensor, multiple: int = ROW_MULTIPLE) -> Tuple[torch.Tensor, ...]:
    """``(rows, positions, weights)`` of a ``[b, s]`` loss mask, on its device (call it on the
    host copy): ``rows`` index the supervised positions in the ``[s, b]`` layout of the hidden
    states (flattened), ``positions`` the same positions in the ``[b, s]`` layout of the labels
    and the loss, ``weights`` are 1 for them. The three are padded to a multiple of ``multiple``
    (at least one) with position 0 at weight 0."""
    batch, seq = loss_mask.shape
    b_idx, s_idx = (loss_mask > 0).nonzero(as_tuple=True)
    n = int(b_idx.numel())
    pad = max(-(-n // multiple) * multiple, multiple) - n
    zeros = b_idx.new_zeros(pad)
    weights = torch.cat([torch.ones(n), torch.zeros(pad)])
    return (
        torch.cat([s_idx * batch + b_idx, zeros]),
        torch.cat([b_idx * seq + s_idx, zeros]),
        weights,
    )


def supervised_rows_loss(
    *,
    hidden_states: torch.Tensor,
    output_layer,
    output_weight,
    labels: torch.Tensor,
    runtime_gather_output: Optional[bool],
    compute_language_model_loss,
    scale_logits,
    context,
    **_unused,
) -> torch.Tensor:
    """The per-token loss ``[b, s]`` of ``GPTModel._postprocess``, computed on the supervised
    rows (``context``: :func:`supervised_row_index` on the model's device) and zero elsewhere.
    Hidden states that are not the whole ``[s, b, h]`` sequence of the labels (a sequence- or
    context-parallel shard) take the model's own path: the head on every position."""
    seq, batch = hidden_states.shape[:2]
    if (batch, seq) != tuple(labels.shape) or getattr(output_layer, "sequence_parallel", False):
        logits, _ = output_layer(
            hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output
        )
        return compute_language_model_loss(labels, scale_logits(logits))
    rows, positions, weights = context
    picked = hidden_states.reshape(seq * batch, -1).index_select(0, rows).unsqueeze(1)  # [n, 1, h]
    logits, _ = output_layer(picked, weight=output_weight, runtime_gather_output=runtime_gather_output)
    row_labels = labels.reshape(-1).index_select(0, positions).unsqueeze(0)  # [1, n]
    row_loss = compute_language_model_loss(row_labels, scale_logits(logits)).reshape(-1)
    loss = torch.zeros(batch * seq, dtype=row_loss.dtype, device=row_loss.device)
    return loss.index_add(0, positions, row_loss * weights.to(row_loss.dtype)).view(batch, seq)


@functools.lru_cache(maxsize=None)
def _runs_output_processor(model_type) -> bool:
    """Whether a ``model_type`` training forward ends in ``GPTModel._postprocess`` with the
    caller's ``output_processor``: Megatron's ``GPTModel`` (Muse Spark is one; DeepSeek-V4,
    Kimi K3 and the other models with a forward of their own are not), unless Primus's chunked
    linear + cross entropy (``enable_fused_linear_ce``) stands in for the postprocess. Asked
    once per class; a no comes with a warning."""
    from megatron.core.models.gpt.gpt_model import GPTModel

    runs = issubclass(model_type, GPTModel) and not getattr(GPTModel._postprocess, "_fused_ce_hooked", False)
    if not runs:
        warning_rank_0(
            f"sft_supervised_rows_head: {model_type.__name__} does not run GPTModel's output processor "
            "(a model with its own forward, or enable_fused_linear_ce): the head runs on every position"
        )
    return runs


def supervised_rows_kwargs(args, model, loss_mask: torch.Tensor, to_device=lambda t: t) -> dict:
    """The ``GPTModel.forward`` keywords that put the head of ``model`` (unwrapped) on the
    supervised rows of the host ``[b, s]`` loss mask; ``{}`` when ``sft_supervised_rows_head`` is
    off, with MTP layers (not validated with the hook), or for a model that would not run the
    hook (:func:`_runs_output_processor`)."""
    if not getattr(args, "sft_supervised_rows_head", False) or int(getattr(args, "mtp_num_layers", 0) or 0):
        return {}
    if not _runs_output_processor(type(model)):
        return {}
    index = supervised_row_index(loss_mask)
    return {
        "output_processor": supervised_rows_loss,
        "output_processor_context": tuple(to_device(t) for t in index),
    }
