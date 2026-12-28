###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Derive the evaluation budget from a sample count instead of an iteration count.

``eval_iters`` only expresses "cover the validation set" at one particular
evaluation global batch size, so it silently becomes wrong when the batch size
changes. ``eval_budget_samples`` says what the evaluation is actually meant to measure.

This runs in the ``build_args`` phase, before ``pretrain()`` builds the
validation dataloader, so both the provider and the evaluation loop observe the
derived ``eval_iters``. Runs that leave ``eval_budget_samples`` unset are untouched.

Only the derivation happens here. The validation worker count is checked where
the Energon validation loaders are built, because it matters only to them and
needs the data-parallel layout Megatron has not computed yet in this phase.
"""

from primus.backends.megatron.training.eval_batch import get_eval_global_batch_size
from primus.backends.megatron.training.eval_budget import resolve_eval_iters
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_kv_rank_0

# Keys Megatron's parser does not define. MegatronArgBuilder drops anything
# absent from that parser, and the runtime merges the leftover Primus-only
# params into backend_args only *after* the build_args phase. So this patch
# cannot read eval_budget_samples off backend_args yet and takes it from the
# module config.
PRIMUS_ONLY_EVAL_KEYS = ("eval_budget_samples",)


def _eval_budget_samples_set(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return args is not None and getattr(args, "eval_budget_samples", None) is not None


def _hydrate_primus_only_keys(args, module_config):
    """Copy Primus-only eval keys from the module config onto args."""
    params = getattr(module_config, "params", None)
    if params is None:
        return
    for key in PRIMUS_ONLY_EVAL_KEYS:
        if not hasattr(args, key) and hasattr(params, key):
            setattr(args, key, getattr(params, key))


@register_patch(
    "megatron.args.eval_budget_samples",
    backend="megatron",
    phase="build_args",
    description="Derive eval_iters from eval_budget_samples",
    condition=_eval_budget_samples_set,
)
def patch_eval_budget_samples(ctx: PatchContext):
    args = ctx.extra.get("backend_args", None)
    if args is None:
        return

    _hydrate_primus_only_keys(args, ctx.extra.get("module_config"))

    derived = resolve_eval_iters(args)
    if derived is None:
        return
    previous = getattr(args, "eval_iters", None)
    args.eval_iters = derived
    # Name the value being replaced: eval_iters is set in trainer_base.yaml for
    # every module, so this almost always overrides something, and a silent
    # override is how the budget drifts from the intent.
    replaced = "" if previous in (None, derived) else f", was {previous}"
    log_kv_rank_0(
        "[Patch:megatron.args.eval_budget_samples] -eval_iters",
        f"{derived} (from eval_budget_samples={args.eval_budget_samples}, "
        f"eval_global_batch_size={get_eval_global_batch_size(args)}{replaced})",
    )
