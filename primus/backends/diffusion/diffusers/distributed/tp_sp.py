###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Sequence parallelism under tensor parallelism (``parallelism.tp_sequence_parallel``): the model-boundary pieces.

The layout is torchtitan's TP + SP (``models/llama3/infra/parallelize.py``). Between the TP regions the residual stream is
a plain local ``[B, S / tp, D]`` tensor, so the norms, the modulation, the gates and the residual adds run on this rank's
tokens only. Each TP region (attention, FFN) all-gathers its input (``PrepareModuleInput``, ``Shard(1)`` to ``Replicate()``)
and its row-parallel linear reduce-scatters its output (``RowwiseParallel(output_layouts=Shard(1))``). A model plan
(``tp_sequence_plan()``) is built from those two stock styles; this module holds what torchtitan does not need because its
embedding and output layers are themselves TP-parallel:

* :class:`ScatterTokens`: a forward hook that keeps this rank's contiguous token range of a replicated token tensor
  (the patch embedding output). The backward all-gathers the gradient, so the replicated module in front of it sees the
  full gradient on every rank.
* :class:`ReplicatedCondition`: a forward hook on the condition embedder that routes the timestep projection through
  :func:`copy_to_tp`, so the gradient of the (replicated) conditioning parameters is the full sum over every rank's tokens.
* :func:`copy_to_tp`: identity in the forward, all-reduce (sum) in the backward (Megatron's
  ``copy_to_tensor_model_parallel_region``), written with DTensor ``from_local`` / ``to_local`` so it is traceable.

The gather in front of the head is the stock ``PrepareModuleInput(Shard(1) -> Replicate, use_local_output=True)``: the head
runs replicated on every rank, so its gradient is replicated and the backward is a local slice.
"""

from __future__ import annotations

from typing import Any

from torch import nn
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.parallel import ParallelStyle


def copy_to_tp(x: Any, tp_mesh: Any) -> Any:
    """``x`` unchanged in the forward; its gradient is summed over the ``tp`` group in the backward. For a tensor every
    rank uses in full but whose consumers (the blocks) each see only their own tokens: the per-rank gradient is a partial
    sum, and the producer of ``x`` needs the full one."""
    return DTensor.from_local(x, tp_mesh, [Replicate()], run_check=False).to_local(
        grad_placements=[Partial()]
    )


class ScatterTokens(ParallelStyle):
    """Forward hook of Wan's ``patch_embedding`` (a ``Conv3d`` whose output ``[B, C, F, H, W]`` the model flattens to
    ``[B, F * H * W, C]``): return this rank's contiguous slice of the ``F * H * W`` tokens as ``[B, C, S / tp]``, which
    ``flatten(2).transpose(1, 2)`` turns into the local ``[B, S / tp, C]`` residual stream. Slicing the flattened
    token dimension keeps the token order of the non-SP run for any ``F, H, W`` (the hook sits on the module, not in the
    blocks, so every block keeps one structure and compiles once). Refuses a token count that ``tp`` does not divide.
    """

    def _apply(self, module: nn.Module, device_mesh: Any) -> nn.Module:
        tp = device_mesh.size()

        def hook(mod, inputs, output):
            tokens = output.flatten(2)  # [B, C, S]
            if tokens.shape[2] % tp:
                raise ValueError(
                    f"parallelism.tp_sequence_parallel: the sequence length {tokens.shape[2]} (patched frames x height x "
                    f"width) is not divisible by tp_size {tp}; choose a resolution / frame count whose token count "
                    "tp divides, or run without tp_sequence_parallel"
                )
            replicated = DTensor.from_local(tokens, device_mesh, [Replicate()], run_check=False)
            return replicated.redistribute(placements=[Shard(2)]).to_local()

        module.register_forward_hook(hook)
        return module


class ReplicatedCondition(ParallelStyle):
    """Forward hook of Wan's ``condition_embedder`` (outputs ``temb``, ``timestep_proj``, text, image): the timestep
    projection feeds every block's modulation, and each block uses it on its own tokens, so its gradient is routed through
    :func:`copy_to_tp` (one small all-reduce per step, not one per block). Refuses per-token timestep embeddings (Wan 2.2
    TI2V: ``temb`` is ``[B, S, D]``): they would have to be sharded on the sequence like the hidden states."""

    def _apply(self, module: nn.Module, device_mesh: Any) -> nn.Module:
        def hook(mod, inputs, output):
            temb, timestep_proj, *rest = output
            if temb.ndim != 2:
                raise ValueError(
                    "parallelism.tp_sequence_parallel is refused with per-token timestep embeddings (Wan 2.2 TI2V): the "
                    "modulation would have to be sharded on the sequence too; run without tp_sequence_parallel"
                )
            return (temb, copy_to_tp(timestep_proj, device_mesh), *rest)

        module.register_forward_hook(hook)
        return module
