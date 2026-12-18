###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.flat_optimizer: overlap | fused``: AdamW over the ``zero1_flat`` master shards, one bucket
at a time, with each bucket's all-gather launched as soon as its master is stepped.

The stock path (``flat_optimizer: stock``) steps every bucket's master in one ``torch.optim.AdamW(fused=True)`` call and a
step post hook then casts and gathers bucket by bucket, so the first all-gather starts only after the last Adam kernel.
:class:`FlatAdamW` is a ``torch.optim.AdamW`` whose ``step()`` walks the buckets in forward-need order (``reversed``: the
last bucket holds the first forward parameters) and, per bucket:

* ``overlap``: the same fused AdamW kernel torch calls (``torch._fused_adamw_``, one bucket per call, the step counter
  handled as ``torch.optim.AdamW`` handles it) on the bucket's fp32 master and fp32 gradient shard, then
  :meth:`FlatDataParallel.post_bucket` (cast to bf16, all-gather). Elementwise, so masters, moments and ``param_buf`` are
  bit-equal to the stock path;
* ``fused``: Primus-Turbo's ``flat_adamw_`` on ``(master, exp_avg, exp_avg_sq, the bucket's bf16 gradient shard, the rank's
  chunk of param_buf)``: it reads the bf16 gradient, applies the folded clip (``grad_scale``) and ``found_inf``, and writes
  the bf16 weights in the same pass; then the all-gather alone. The fp32 gradient store is not allocated and the norm reads
  the bf16 store (``FlatDataParallel(fused_step=True)``).

``grad_scale`` and ``found_inf`` are read from the optimizer's attributes of those names, as the engine sets them around
``step()`` (``engine._step_on_device``); the parameter-group hyper-parameters and the per-master state keys (``step``,
``exp_avg``, ``exp_avg_sq``) are those of ``torch.optim.AdamW(fused=True)``, so ``state_dict`` and the checkpoint
(``FlatDataParallel.state_dict``) are interchangeable with the stock optimizer in both directions.

The kernel is Primus-Turbo's: this module only wires it (a signature probe refuses a Turbo without it).
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

import torch

from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
    KEY_OPTIMIZER,
    FlatDataParallel,
    ensure_optimizer_state,
)

#: the parameters of ``primus_turbo.pytorch.ops.flat_adamw_``, in order (what the signature probe compares)
FLAT_ADAMW_PARAMS = (
    "master_fp32",
    "exp_avg",
    "exp_avg_sq",
    "grad_bf16",
    "out_bf16",
    "step",
    "lr",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "grad_scale",
    "found_inf",
)


def turbo_flat_adamw() -> Callable[..., None]:
    """``primus_turbo.pytorch.ops.flat_adamw_``, after a signature probe. Raises ``ValueError`` when Primus-Turbo is not
    importable, has no such op, or has one with other parameters (an older or newer Turbo than this wiring).
    """
    try:
        from primus_turbo.pytorch import ops
    except ImportError as exc:
        raise ValueError(
            f"{KEY_OPTIMIZER}: fused needs Primus-Turbo's flat_adamw_ and primus_turbo.pytorch.ops did not import ({exc}); "
            "use flat_optimizer: overlap, or a Primus-Turbo that has the op"
        ) from exc
    op = getattr(ops, "flat_adamw_", None)
    if op is None:
        raise ValueError(
            f"{KEY_OPTIMIZER}: fused needs Primus-Turbo's primus_turbo.pytorch.ops.flat_adamw_, which this Primus-Turbo does "
            "not have; use flat_optimizer: overlap, or a Primus-Turbo that has the op"
        )
    try:
        names = tuple(inspect.signature(op).parameters)
    except (TypeError, ValueError) as exc:  # pragma: no cover - a builtin without a signature
        raise ValueError(f"{KEY_OPTIMIZER}: cannot read the signature of flat_adamw_ ({exc})") from exc
    if names != FLAT_ADAMW_PARAMS:
        raise ValueError(
            f"{KEY_OPTIMIZER}: flat_adamw_ has the parameters {names}, this wiring calls it with {FLAT_ADAMW_PARAMS}; "
            "update Primus-Turbo or Primus to a matching pair"
        )
    return op


class FlatAdamW(torch.optim.AdamW):
    """``torch.optim.AdamW(fused=True)`` over a ``FlatDataParallel``'s master shards, stepped bucket by bucket.

    ``params`` is ``flat.master_params()``. ``mode`` is ``overlap`` or ``fused`` (see the module docstring); ``adamw_op``
    replaces the Turbo op (tests). ``amsgrad`` and ``maximize`` are not supported (the engine never sets them).
    """

    def __init__(
        self,
        flat: FlatDataParallel,
        params: Any,
        *,
        mode: str,
        adamw_op: Optional[Callable[..., None]] = None,
        **hyper: Any,
    ):
        if mode not in ("overlap", "fused"):
            raise ValueError(f"FlatAdamW mode must be 'overlap' or 'fused', got {mode!r}")
        if (mode == "fused") != flat.fused_step:
            raise ValueError(
                f"{KEY_OPTIMIZER}: {mode} does not match the flat buckets (built with fused_step={flat.fused_step}); the "
                "key must be the same when the model is built and when the optimizer is"
            )
        if hyper.pop("amsgrad", False) or hyper.pop("maximize", False):
            raise ValueError("FlatAdamW does not support amsgrad or maximize")
        self._op = (adamw_op or turbo_flat_adamw()) if mode == "fused" else None
        super().__init__(params, fused=True, **hyper)
        self.flat = flat
        self.mode = mode

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        flat = self.flat
        grad_scale = getattr(self, "grad_scale", None)
        found_inf = getattr(self, "found_inf", None)
        if self.mode == "fused" and flat.grad_is_sum:
            # the bf16 store holds the sum over the group (no averaging reduce on this backend): the kernel's division
            # by grad_scale also takes the mean
            mean = torch.tensor(
                float(flat.dp_size), dtype=torch.float32, device=flat.buckets[0].master.device
            )
            grad_scale = mean if grad_scale is None else grad_scale * mean
        group_of = {id(p): g for g in self.param_groups for p in g["params"]}
        ensure_optimizer_state(self)
        # forward-need order: the last bucket holds the first forward parameters
        for b in reversed(flat.buckets):
            group = group_of[id(b.master)]
            lr = group["lr"]
            if isinstance(lr, torch.Tensor):
                raise ValueError("FlatAdamW takes a float lr (a tensor lr is not supported)")
            beta1, beta2 = group["betas"]
            state = self.state[b.master]
            step_t = state["step"]
            if self.mode == "overlap":
                step_t.add_(1)  # as torch's _fused_adamw: the count is incremented before the kernel reads it
                torch._fused_adamw_(
                    [b.master],
                    [b.grad32],
                    [state["exp_avg"]],
                    [state["exp_avg_sq"]],
                    [],
                    [step_t],
                    amsgrad=False,
                    lr=lr,
                    beta1=beta1,
                    beta2=beta2,
                    weight_decay=group["weight_decay"],
                    eps=group["eps"],
                    maximize=False,
                    grad_scale=grad_scale,
                    found_inf=found_inf,
                )
                if found_inf is not None:  # a dropped step leaves the count where it was
                    step_t.sub_(found_inf)
                flat.post_bucket(b)
            else:
                # the kernel writes the bucket's chunk of param_buf and reads shard_buf: both collectives that own them
                # (the reduce-scatter, the previous step's gather when no forward waited for it) must be done first
                flat.settle_bucket(b)
                step_t.add_(1)
                self._op(
                    b.master,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    b.shard_buf,
                    flat.chunk(b),
                    step_t,
                    lr,
                    beta1,
                    beta2,
                    group["eps"],
                    group["weight_decay"],
                    grad_scale,
                    found_inf,
                )
                if found_inf is not None:
                    step_t.sub_(found_inf)
                flat.post_bucket(b, copy_master=False)
        return loss
