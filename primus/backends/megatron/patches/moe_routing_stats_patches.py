###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Opt-in benchmarking instrumentation for Megatron MoE runs (off by default).

PRIMUS_MOE_ROUTING_STATS=1
    Record per-layer, per-micro-step expert assignment counts at the output of
    ``PrimusTopKRouter.routing`` (the final routing map, after Turbo fused
    routing / forced balancing) and log routing balance once per optimizer step
    with the backend-agnostic ``primus.core.utils.moe_routing_stats``. The
    DeepSpeed backend uses the same class, so both are measured identically.

PRIMUS_DUMP_BATCHES_DIR=<dir> (+ PRIMUS_DUMP_BATCHES_N=<micro-batches per rank>)
    Save the exact (input_ids, labels, loss_mask) every GPTModel.forward
    receives on each rank, in order, to <dir>/rank<R>.pt after N micro-batches,
    so another backend can replay the identical token stream and loss targets.
    Intended for a separate, untimed run.
"""

import os

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0


def _stats_enabled(ctx: PatchContext) -> bool:
    return os.environ.get("PRIMUS_MOE_ROUTING_STATS", "0") == "1"


def _dump_enabled(ctx: PatchContext) -> bool:
    return bool(os.environ.get("PRIMUS_DUMP_BATCHES_DIR"))


@register_patch(
    "megatron.moe_routing_stats",
    backend="megatron",
    phase="before_train",
    condition=_stats_enabled,
    description="Log MoE routing balance per step (PRIMUS_MOE_ROUTING_STATS=1)",
)
def patch_moe_routing_stats(ctx: PatchContext) -> None:
    from megatron.training import get_args
    import megatron.training.training as mtraining

    from primus.backends.megatron.core.transformer.moe.router import PrimusTopKRouter
    from primus.core.utils.moe_routing_stats import MoERoutingStats

    if getattr(PrimusTopKRouter.routing, "_primus_routing_stats", False):
        return
    # Megatron's global args are not initialized yet in the before_train phase,
    # so the stats object is built on the first routing() call.
    holder = {"stats": None}

    def _stats():
        if holder["stats"] is None:
            args = get_args()
            holder["stats"] = MoERoutingStats(
                num_experts=args.num_experts,
                ep_size=args.expert_model_parallel_size,
                log_fn=log_rank_0,
            )
        return holder["stats"]

    orig_routing = PrimusTopKRouter.routing

    def routing(self, logits, **kwargs):
        scores, routing_map = orig_routing(self, logits, **kwargs)
        if self.training:
            _stats().record(("layer", self.layer_number), routing_map.sum(dim=0))
        return scores, routing_map

    routing._primus_routing_stats = True
    PrimusTopKRouter.routing = routing

    orig_train_step = mtraining.train_step
    seen = {"steps": 0}

    def train_step(*a, **k):
        out = orig_train_step(*a, **k)
        seen["steps"] += 1
        if seen["steps"] == 1 and (holder["stats"] is None or not holder["stats"]._counts):
            raise RuntimeError("[moe_routing_stats] no routing recorded in the first step: "
                               "PrimusTopKRouter.routing is not on this run's path")
        holder["stats"].step_end()
        if seen["steps"] == int(get_args().train_iters):
            holder["stats"].flush()  # log the final step while process groups are still alive
        return out

    mtraining.train_step = train_step
    log_rank_0("[Patch:megatron.moe_routing_stats] recording routing balance at PrimusTopKRouter.routing")


@register_patch(
    "megatron.dump_batches",
    backend="megatron",
    phase="before_train",
    condition=_dump_enabled,
    description="Dump exact model inputs per rank (PRIMUS_DUMP_BATCHES_DIR)",
)
def patch_dump_batches(ctx: PatchContext) -> None:
    import torch
    import torch.distributed as dist
    from megatron.core.models.gpt.gpt_model import GPTModel

    if getattr(GPTModel.forward, "_primus_dump_batches", False):
        return
    out_dir = os.environ["PRIMUS_DUMP_BATCHES_DIR"]
    limit = int(os.environ.get("PRIMUS_DUMP_BATCHES_N", "0"))
    if limit <= 0:
        raise ValueError("PRIMUS_DUMP_BATCHES_N must be > 0")
    buf = {"input_ids": [], "labels": [], "loss_mask": [], "done": False}
    orig_forward = GPTModel.forward

    def forward(self, input_ids, *a, **k):
        if self.training and not buf["done"]:
            labels, loss_mask = k.get("labels"), k.get("loss_mask")
            buf["input_ids"].append(input_ids.detach().to(torch.int32).clone())
            buf["labels"].append(None if labels is None else labels.detach().to(torch.int32).clone())
            buf["loss_mask"].append(None if loss_mask is None else (loss_mask.detach() != 0).clone())
            if len(buf["input_ids"]) >= limit:
                rank = dist.get_rank() if dist.is_initialized() else 0
                os.makedirs(out_dir, exist_ok=True)
                torch.save(
                    {
                        "input_ids": torch.stack(buf["input_ids"]).cpu(),
                        "labels": torch.stack(buf["labels"]).cpu() if buf["labels"][0] is not None else None,
                        "loss_mask": (
                            torch.stack(buf["loss_mask"]).cpu() if buf["loss_mask"][0] is not None else None
                        ),
                    },
                    os.path.join(out_dir, f"rank{rank}.pt"),
                )
                buf["done"] = True
                buf["input_ids"].clear()
                buf["labels"].clear()
                buf["loss_mask"].clear()
                log_rank_0(f"[Patch:megatron.dump_batches] saved {limit} micro-batches per rank to {out_dir}")
        return orig_forward(self, input_ids, *a, **k)

    forward._primus_dump_batches = True
    GPTModel.forward = forward
    log_rank_0(f"[Patch:megatron.dump_batches] dumping first {limit} training micro-batches per rank")


def _bias_dump_enabled(ctx: PatchContext) -> bool:
    return bool(os.environ.get("PRIMUS_DUMP_ROUTER_BIAS_DIR"))


@register_patch(
    "megatron.dump_router_bias",
    backend="megatron",
    phase="before_train",
    condition=_bias_dump_enabled,
    description="Save RandomSTEShared per-layer router biases after step 1 (PRIMUS_DUMP_ROUTER_BIAS_DIR)",
)
def patch_dump_router_bias(ctx: PatchContext) -> None:
    """With ``moe_router_force_biased < 0`` Megatron draws one bias vector per layer (same seed on
    every rank) and caches it in ``RandomSTEShared._cache``; save it so another backend can route
    with exactly the same skew."""
    import torch
    import torch.distributed as dist
    import megatron.training.training as mtraining
    from megatron.core.transformer.moe.moe_utils import RandomSTEShared

    out_dir = os.environ["PRIMUS_DUMP_ROUTER_BIAS_DIR"]
    orig_train_step = mtraining.train_step
    state = {"done": False}

    def train_step(*a, **k):
        out = orig_train_step(*a, **k)
        if not state["done"]:
            state["done"] = True
            cache = {int(k_): v.detach().float().cpu() for k_, v in RandomSTEShared._cache.items()}
            if not cache:
                raise RuntimeError("[dump_router_bias] RandomSTEShared cache is empty: "
                                   "run with --moe_router_force_biased < 0")
            rank = dist.get_rank() if dist.is_initialized() else 0
            os.makedirs(out_dir, exist_ok=True)
            torch.save(cache, os.path.join(out_dir, f"rank{rank}.pt"))
            log_rank_0(f"[Patch:megatron.dump_router_bias] saved {len(cache)} layer biases to {out_dir}")
        return out

    mtraining.train_step = train_step
    log_rank_0("[Patch:megatron.dump_router_bias] will save router biases after the first step")
