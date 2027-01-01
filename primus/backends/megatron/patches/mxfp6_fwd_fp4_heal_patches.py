###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Forward healing for the MXFP6 local spec: at a preset iteration the MXFP4 forwards go back to MXFP6.

``mxfp6_fwd_fp4_joint_mlp`` (``_parts``) and ``mxfp6_fwd_fp4_joint_txt_proj`` run some of the Flux joint blocks'
forward GEMMs in MXFP4 (``_mxfp6_fwd_fp4`` on those linears). After ``mxfp6_fwd_fp4_heal_iter`` completed steps they
run MXFP6: each such linear carries ``_mxfp6_fwd_fp4_healed``, which its forward reads where it chooses the format.
Nothing else changes -- no weights, optimizer state or gradient buffers -- and the backward keeps whatever precision
its keys give it (the forward packs the backward's operands in the formats it asks for either way).

The key counts what Megatron passes to ``train_step`` as ``iteration``: the steps already completed. So
``mxfp6_fwd_fp4_heal_iter: N`` first heals the step that Megatron logs as iteration N+1.

The switch lands on a ``train_step`` boundary, all at once or ``mxfp6_fwd_fp4_heal_layers_per_iter`` transformer
layers per iteration in ``mxfp6_fwd_fp4_heal_order`` (``deep_to_shallow`` or ``shallow_to_deep``). The healed set is
a pure function of the iteration, so every rank flips the same layers at the same step without communicating and a
resumed run lands in the right state. The flag is read inside the compiled blocks, so Dynamo guards it: the first
step after a switch compiles the healed variant of each block class.

The switch target is MXFP6; no other target is implemented. No shipped recipe sets these keys: the schedule is
checked only by unit tests.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.mxfp6.fwd_fp4_heal"

# The owning transformer layer index in a module's qualified name; unanchored, so it survives the DDP /
# Float16Module name prefixes.
_LAYER_RE = re.compile(r"transformer\.layers\.(\d+)\.")

HealPlan = List[Tuple[int, List[torch.nn.Module]]]


def _log(msg: str) -> None:
    log_rank_0(f"[Patch:mxfp6_fwd_fp4_heal] {msg}")


def _heal_iter(args) -> int:
    return int(getattr(args, "mxfp6_fwd_fp4_heal_iter", 0) or 0)


def _needs_fwd_fp4_heal(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return args is not None and _heal_iter(args) > 0


def build_heal_plan(models: Sequence[torch.nn.Module], order: str = "deep_to_shallow") -> HealPlan:
    """Every linear on the MXFP4 forward (``_mxfp6_fwd_fp4``), grouped by its transformer layer, in switch order."""
    if order not in ("deep_to_shallow", "shallow_to_deep"):
        raise ValueError(
            f"mxfp6_fwd_fp4_heal_order must be deep_to_shallow or shallow_to_deep, got {order!r}"
        )
    by_layer: Dict[int, List[torch.nn.Module]] = {}
    for chunk in models:
        for name, module in chunk.named_modules():
            if not getattr(module, "_mxfp6_fwd_fp4", False):
                continue
            match = _LAYER_RE.search(name)
            if match is None:
                raise RuntimeError(
                    f"mxfp6_fwd_fp4_heal: {name} runs the MXFP4 forward outside transformer.layers"
                )
            by_layer.setdefault(int(match.group(1)), []).append(module)
    indices = sorted(by_layer, reverse=order == "deep_to_shallow")
    return [(idx, by_layer[idx]) for idx in indices]


def target_layer_count(iteration: Optional[int], heal_iter: int, layers_per_iter: int, plan_len: int) -> int:
    """How many planned layers are healed at ``iteration`` (the steps already completed). Pure.

    ``layers_per_iter <= 0`` heals all at once.
    """
    if iteration is None or heal_iter <= 0 or iteration < heal_iter:
        return 0
    if layers_per_iter <= 0:
        return plan_len
    return min(plan_len, (iteration - heal_iter + 1) * layers_per_iter)


def set_heal(plan: HealPlan, count: int) -> None:
    """Heal the first ``count`` planned layers and un-heal the rest (absolute, so repeating it is a no-op)."""
    for position, (_, modules) in enumerate(plan):
        for module in modules:
            module._mxfp6_fwd_fp4_healed = position < count


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Move the MXFP6 layers' MXFP4 forwards (mxfp6_fwd_fp4_joint_*) back to MXFP6 at a preset iteration.",
    priority=46,
    condition=_needs_fwd_fp4_heal,
)
def patch_mxfp6_fwd_fp4_heal(ctx: PatchContext) -> None:
    """Wrap ``train_step`` so the switch lands on an iteration boundary."""
    import megatron.training.training as megatron_training

    from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched

    if is_patched(megatron_training, _PATCH_KEY):
        _log("Already applied; skipping re-wrap.")
        return

    args = get_args(ctx)
    heal_iter = _heal_iter(args)
    layers_per_iter = int(getattr(args, "mxfp6_fwd_fp4_heal_layers_per_iter", 0) or 0)
    order = getattr(args, "mxfp6_fwd_fp4_heal_order", "deep_to_shallow") or "deep_to_shallow"
    train_iters = int(getattr(args, "train_iters", 0) or 0)
    if train_iters and heal_iter >= train_iters:
        _log(
            f"WARNING: mxfp6_fwd_fp4_heal_iter={heal_iter} >= train_iters={train_iters}; the switch never happens."
        )

    original_train_step = megatron_training.train_step
    state: Dict[str, object] = {"plan": None, "applied": 0}

    def _patched_train_step(*fn_args, **fn_kwargs):
        if state["plan"] is None:
            model = fn_args[2] if len(fn_args) > 2 else fn_kwargs.get("model")
            if model is not None:
                models = model if isinstance(model, (list, tuple)) else [model]
                plan = build_heal_plan(models, order)
                if not plan:
                    raise RuntimeError(
                        "mxfp6_fwd_fp4_heal_iter > 0 but no linear runs the MXFP4 forward: the switch would be a "
                        "no-op. Set mxfp6_fwd_fp4_joint_mlp / mxfp6_fwd_fp4_joint_txt_proj with the MXFP6 local spec."
                    )
                state["plan"] = plan
                mode = "all at once" if layers_per_iter <= 0 else f"{layers_per_iter}/iter"
                _log(
                    f"Planned {len(plan)} layers; switch after {heal_iter} completed steps, {mode}, order={order}"
                )
        plan = state["plan"] or []
        # The iteration kwarg is authoritative; curr_iteration is the live value Megatron sets before train_step.
        iteration = fn_kwargs.get("iteration")
        if iteration is None:
            from megatron.training import get_args as megatron_get_args

            iteration = getattr(megatron_get_args(), "curr_iteration", None)
        count = target_layer_count(iteration, heal_iter, layers_per_iter, len(plan))
        if count != state["applied"]:
            set_heal(plan, count)
            state["applied"] = count
            logged_as = "?" if iteration is None else iteration + 1
            _log(
                f"after {iteration} completed steps (the step logged as {logged_as}): "
                f"{count}/{len(plan)} layers back on the MXFP6 forward"
            )
        return original_train_step(*fn_args, **fn_kwargs)

    _patched_train_step.heal_state = state  # inspection (tests)
    megatron_training.train_step = _patched_train_step
    mark_patched(megatron_training, _PATCH_KEY)
    _log(f"Wrapped train_step (heal_iter={heal_iter}, priority=46)")
