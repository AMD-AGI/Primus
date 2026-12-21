###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``optimizer.impl: local_shard``: AdamW whose step runs on each DTensor's local shard.

A port of ``primus/backends/diffusion/optim/flux_local_adamw.py`` (pure torch, no kernel of ours; the update is
torch's own ``adam`` functional with ``fused=True``, as native). Under FSDP2 every parameter, gradient and Adam
moment is a DTensor, so the fused step goes through DTensor dispatch (sharding propagation per tensor, CPU time the
GPU waits out). The update is elementwise per tensor on Shard placements, so running it on the local shards is the
same arithmetic. The optimizer state stays keyed by, and shaped like, the DTensor parameters, so checkpoints
(``state_dict``) are interchangeable with ``torch.optim.AdamW``.

``clip_grads_with_norm_local_`` is the matching gradient-clip multiply on local shards (the norm itself stays a
DTensor reduction). The engine does not call it yet (its clip is ``clip_grad_norm_`` in both implementations).
"""

from __future__ import annotations

import torch
from torch.optim import AdamW
from torch.optim.adam import adam

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover
    DTensor = None


def _local(ts):
    if DTensor is None:
        return ts
    return [t._local_tensor if isinstance(t, DTensor) else t for t in ts]


def clip_grads_with_norm_local_(parameters, max_norm, total_norm):
    """``torch.nn.utils.clip_grads_with_norm_(..., foreach=True)`` on the gradients' local shards.
    ``total_norm`` must be a plain (full) tensor."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    grouped = torch.utils._foreach_utils._group_tensors_by_device_and_dtype([_local(grads)])
    for (device, _), ([device_grads], _) in grouped.items():
        torch._foreach_mul_(device_grads, clip_coef_clamped.to(device))


class LocalShardAdamW(AdamW):
    """AdamW(fused=True) whose step runs the fused update on local shards."""

    def __init__(self, params, **kwargs):
        kwargs["fused"] = True
        super().__init__(params, **kwargs)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            return super().step(closure)
        self._accelerator_graph_capture_health_check()
        for group in self.param_groups:
            params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps = [], [], [], [], [], []
            beta1, beta2 = group["betas"]
            has_complex = self._init_group(
                group, params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps
            )
            adam(
                _local(params),
                _local(grads),
                _local(exp_avgs),
                _local(exp_avg_sqs),
                _local(max_exp_avg_sqs),
                state_steps,
                amsgrad=group["amsgrad"],
                has_complex=has_complex,
                beta1=beta1,
                beta2=beta2,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=group["maximize"],
                foreach=group["foreach"],
                capturable=group["capturable"],
                differentiable=group["differentiable"],
                fused=group["fused"],
                grad_scale=getattr(self, "grad_scale", None),
                found_inf=getattr(self, "found_inf", None),
                decoupled_weight_decay=group["decoupled_weight_decay"],
            )
        return None


def reassert_impl(optimizer, impl: str) -> None:
    """Re-apply the ``optimizer.impl`` settings to every param group.

    ``Optimizer.load_state_dict`` replaces each param group with the saved one, so a checkpoint written under the other
    impl leaves its ``fused`` / ``foreach`` flags on the optimizer (a ``local_shard`` checkpoint turns ``impl: torch``
    into fused AdamW; a ``torch`` checkpoint makes ``LocalShardAdamW`` take the foreach path). Call after loading.
    """
    fused = True if impl in ("local_shard", "fused") else None  # the constructor values of each impl
    for group in optimizer.param_groups:
        group["fused"] = fused
        group["foreach"] = None
