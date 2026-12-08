###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Ulysses context parallelism for the Ideogram-4 variable-length processor.

WHY THE PROCESSOR NEEDS ITS OWN EXCHANGE:
  diffusers performs the Ulysses all-to-all inside its attention dispatch, and the
  variable-length processor calls the flash kernel directly, so under CP it would
  attend only within each rank's shard. This module puts the exchange around the
  kernel instead: sequence shard to head shard for q, k and v, the same var-len
  call over the full sequence with the GLOBAL packing the adapter published, and
  head shard back to sequence shard for the output.

WHY ROWS ARE KEPT SEPARATE:
  The plan splits every row of the ``(B, L, H, D)`` batch along the sequence, so a
  rank holds ``x[:, r*L/n:(r+1)*L/n]`` of each row. Flattening that local shard
  gives ``[row 0 chunk r, row 1 chunk r, ...]``, which is not a contiguous slice of
  the flattened global sequence. An exchange that treats the shard as one flat
  sequence -- Primus-Turbo's ``flash_attn_varlen_usp_func`` contract -- is
  therefore exact only at batch one; beyond it the tokens arrive out of order and
  the packing describes the wrong ones, with no error. Exchanging ``(B, L/n, H, D)``
  to ``(B, L, H/n, D)`` keeps each row whole, so the packing stays valid as built.

WHY HEADS ARE PADDED:
  Ulysses gives each rank ``H/n`` heads, and Ideogram-4 has 18, so degrees 4 and 8
  need 20 and 24. Zero heads are exact: a zero query attends uniformly to zero
  values and yields zero, which is sliced off, and the padding's backward drops
  their gradients. It costs 11% and 33% more attention work at those degrees.

Every shape here is static and nothing reads a tensor value, so the path compiles
into the same one graph per layer as the processor without CP. The collectives
are torch's autograd-aware functional ones, which Dynamo traces.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def ulysses_group(parallel_config) -> Optional["torch.distributed.ProcessGroup"]:
    """The Ulysses process group of an enabled context-parallel config, or None.

    None when there is no config or its Ulysses degree is one. A ring degree above
    one raises: the var-len kernel has no ring form here, and
    ``context_parallel.py`` refuses it before a model gets this far.
    """
    cp_config = getattr(parallel_config, "context_parallel_config", None)
    if cp_config is None:
        return None
    ring = int(getattr(cp_config, "ring_degree", 1) or 1)
    if ring > 1:
        raise ValueError(
            f"the Ideogram-4 var-len processor supports Ulysses context parallelism only, "
            f"got ring_degree={ring}"
        )
    if int(getattr(cp_config, "ulysses_degree", 1) or 1) <= 1:
        return None
    return cp_config._ulysses_mesh.get_group()


def _all_to_all(x: Tensor, group) -> Tensor:
    import torch.distributed._functional_collectives as funcol

    shape = x.shape
    out = funcol.all_to_all_single_autograd(x.flatten(), None, None, group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        out = out.wait()
    return out.reshape(shape)


def seq_to_head(x: Tensor, group, degree: int) -> Tensor:
    """``(B, L/n, H, D)`` sequence shard to ``(B, L, H/n, D)`` head shard, rows kept separate."""
    batch, local, heads, dim = x.shape
    send = x.reshape(batch, local, degree, heads // degree, dim).permute(2, 0, 1, 3, 4).contiguous()
    recv = _all_to_all(send, group)
    return recv.permute(1, 0, 2, 3, 4).reshape(batch, degree * local, heads // degree, dim)


def head_to_seq(y: Tensor, group, degree: int) -> Tensor:
    """Inverse of :func:`seq_to_head`."""
    batch, length, heads, dim = y.shape
    send = y.reshape(batch, degree, length // degree, heads, dim).permute(1, 0, 2, 3, 4).contiguous()
    recv = _all_to_all(send, group)
    return recv.permute(1, 2, 0, 3, 4).reshape(batch, length // degree, degree * heads, dim)


def ulysses_varlen_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    group,
    attend: Callable[[Tensor, Tensor, Tensor], Tensor],
) -> Tensor:
    """Var-len attention over the full sequence from ``(B, L/n, H, D)`` shards.

    ``attend`` takes full-sequence ``(B, L, H/n, D)`` q, k and v and returns the
    output in the same shape; the processor passes its packed var-len call, so the
    kernel, the packing and its cloning rule stay where they are.
    """
    degree = group.size()
    heads = query.shape[2]
    padded = -(-heads // degree) * degree
    if padded != heads:
        query, key, value = (F.pad(t, (0, 0, 0, padded - heads)) for t in (query, key, value))
    out = attend(*(seq_to_head(t, group, degree) for t in (query, key, value)))
    return head_to_seq(out, group, degree)[:, :, :heads]
