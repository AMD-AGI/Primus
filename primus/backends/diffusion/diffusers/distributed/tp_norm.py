###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Across-heads RMSNorm for head-sharded tensor parallelism.

Wan normalises q and k with one ``nn.RMSNorm(heads * head_dim)`` over all heads. When attention heads are sharded over
``tp``, every rank holds ``[..., N / tp]`` channels, so the mean of squares needs a cross-rank sum. ``TpAcrossHeadsRMSNorm``
all-reduces the fp32 per-row sum of squares over the ``tp`` group with a functional collective (traceable by autograd
and ``torch.compile``) and divides by the full ``N``. The backward of that collective is the one all-reduce the
RMSNorm input gradient needs. The weight is a ``Shard(0)`` DTensor on the tp mesh, so its gradient is local.

Installed by class swap (``install_tp_rms_norm``), so module paths and ``state_dict`` keys do not change.
"""

import torch
import torch.distributed._functional_collectives as funcol
from torch import nn
from torch.distributed.tensor import Shard, distribute_tensor


class TpAcrossHeadsRMSNorm(nn.RMSNorm):
    """``nn.RMSNorm`` over ``full_dim`` channels whose input and output are the local ``[..., full_dim / tp]`` slice."""

    _tp_group = None
    _full_dim = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to_local()
        x32 = x.float()
        ss = x32.pow(2).sum(-1, keepdim=True)
        ss = funcol.all_reduce(ss, "sum", self._tp_group)
        eps = self.eps if self.eps is not None else torch.finfo(x.dtype).eps
        out = x32 * torch.rsqrt(ss / self._full_dim + eps) * w.float()
        return out.to(x.dtype)


def install_tp_rms_norm(module: nn.RMSNorm, tp_mesh) -> TpAcrossHeadsRMSNorm:
    """Swap ``module`` (a full-width ``nn.RMSNorm`` with a weight) to the TP norm over the 1-D ``tp_mesh``."""
    if not isinstance(module, nn.RMSNorm) or module.weight is None:
        raise ValueError("TP across-heads RMSNorm needs an nn.RMSNorm with an elementwise weight")
    if len(module.normalized_shape) != 1:
        raise ValueError(f"expected a 1-D normalized_shape, got {tuple(module.normalized_shape)}")
    n = module.normalized_shape[0]
    tp = tp_mesh.size()
    if n % tp != 0:
        raise ValueError(f"RMSNorm width {n} is not divisible by tp_size {tp}")
    weight = nn.Parameter(
        distribute_tensor(module.weight.data, tp_mesh, [Shard(0)]), requires_grad=module.weight.requires_grad
    )
    module.weight = weight
    module.__class__ = TpAcrossHeadsRMSNorm
    module._tp_group = tp_mesh.get_group()
    module._full_dim = n
    return module
