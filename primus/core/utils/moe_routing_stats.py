###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Backend-agnostic MoE routing balance statistics.

The same class is used by the Megatron and DeepSpeed backends so that routing
balance is measured with identical code when comparing them.

Each backend calls :meth:`MoERoutingStats.record` once per MoE layer per
micro-step with the *local* (this rank's tokens) per-expert assignment counts.
Counts stay on the GPU; no host synchronisation happens in ``record``.

After each optimizer step, :meth:`step_end` sums the counts over all ranks
(async all-reduce) and the metrics of the *previous* step are computed and
logged, so the reduction never stalls the training stream.

Metrics, per (micro-step, layer), on the global token counts ``c[e]``:
  * expert_imbalance = max_e c[e] / mean_e c[e]
  * rank_imbalance   = max_r L[r] / mean_r L[r],  L[r] = sum of c[e] over the
    experts hosted by EP rank r (contiguous blocks of E/ep experts, the default
    placement of both Megatron and DeepSpeed AutoEP)
reported as the mean and max over all (micro-step, layer) pairs of the step.
rank_imbalance is what makes EP ranks wait for each other in the all-to-all.
"""

from __future__ import annotations

from typing import Callable, Dict, Hashable, Optional


class MoERoutingStats:
    def __init__(self, num_experts: int, ep_size: int, log_fn: Optional[Callable[[str], None]] = None,
                 tag: str = "moe-routing-stats"):
        if num_experts % ep_size != 0:
            raise ValueError(f"num_experts ({num_experts}) not divisible by ep_size ({ep_size})")
        self.num_experts = int(num_experts)
        self.ep_size = int(ep_size)
        self.log_fn = log_fn or print
        self.tag = tag
        self._layer_ids: Dict[Hashable, int] = {}
        self._first_layer: Optional[Hashable] = None
        self._micro = -1
        self._counts = []  # list over micro-steps of {layer_idx: tensor[E]}
        self._pending = None  # (handle, tensor, step) from the previous step
        self._step = 0
        self.history = []  # list of dicts (one per logged step)

    def record(self, layer_key: Hashable, local_counts) -> None:
        """Add one layer's local per-expert counts (1-D tensor of length num_experts)."""
        if self._first_layer is None:
            self._first_layer = layer_key
        if layer_key == self._first_layer:
            self._micro += 1
            self._counts.append({})
        if layer_key not in self._layer_ids:
            self._layer_ids[layer_key] = len(self._layer_ids)
        idx = self._layer_ids[layer_key]
        if local_counts.numel() != self.num_experts:
            raise ValueError(f"expected {self.num_experts} counts, got {local_counts.numel()}")
        c = local_counts.detach().reshape(-1).to(dtype=self._dtype())
        cur = self._counts[-1]
        cur[idx] = c if idx not in cur else cur[idx] + c

    @staticmethod
    def _dtype():
        import torch

        return torch.float64

    def step_end(self, group=None) -> Optional[dict]:
        """Call once after each optimizer step. Returns the metrics of the previous step (if any)."""
        import torch
        import torch.distributed as dist

        done = self._finish_pending()
        if self._counts:
            n_layers = len(self._layer_ids)
            dev = next(iter(self._counts[0].values())).device
            t = torch.zeros(len(self._counts), n_layers, self.num_experts, dtype=self._dtype(), device=dev)
            for m, layers in enumerate(self._counts):
                for li, c in layers.items():
                    t[m, li] = c
            handle = None
            if dist.is_available() and dist.is_initialized():
                handle = dist.all_reduce(t, op=dist.ReduceOp.SUM, group=group, async_op=True)
            self._step += 1
            self._pending = (handle, t, self._step)
        self._counts, self._micro = [], -1
        return done

    def flush(self) -> Optional[dict]:
        """Finish and log the last pending step (call at the end of training)."""
        return self._finish_pending()

    def _finish_pending(self) -> Optional[dict]:
        if self._pending is None:
            return None
        handle, t, step = self._pending
        self._pending = None
        if handle is not None:
            handle.wait()
        m = self.metrics(t)
        m["step"] = step
        self.history.append(m)
        self.log_fn(
            f"[{self.tag}] step {step:4d} | micro-steps {m['micro_steps']} layers {m['layers']} | "
            f"rank_imbalance mean {m['rank_imbalance_mean']:.3f} max {m['rank_imbalance_max']:.3f} | "
            f"expert_imbalance mean {m['expert_imbalance_mean']:.3f} max {m['expert_imbalance_max']:.3f} | "
            f"tokens/micro-step {m['tokens_per_micro']:.0f}"
        )
        return m

    def metrics(self, t) -> dict:
        """t: [micro, layer, E] global counts -> imbalance metrics (pure tensor math, testable on CPU)."""
        mean_e = t.mean(-1).clamp_min(1e-12)
        expert_imb = t.max(-1).values / mean_e
        ranks = t.view(t.shape[0], t.shape[1], self.ep_size, self.num_experts // self.ep_size).sum(-1)
        rank_imb = ranks.max(-1).values / ranks.mean(-1).clamp_min(1e-12)
        return {
            "micro_steps": int(t.shape[0]),
            "layers": int(t.shape[1]),
            "rank_imbalance_mean": float(rank_imb.mean()),
            "rank_imbalance_max": float(rank_imb.max()),
            "expert_imbalance_mean": float(expert_imb.mean()),
            "expert_imbalance_max": float(expert_imb.max()),
            # assignments per micro-step and layer, divided by top-k later by readers if needed
            "tokens_per_micro": float(t.sum(-1).mean()),
        }
