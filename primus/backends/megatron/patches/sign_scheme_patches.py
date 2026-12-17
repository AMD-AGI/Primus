###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Sign-scheme step wiring for Megatron training (Primus-Turbo scheme2, NUMBUG_SCHEME=s1|s2|s3|s4).

The sign schemes draw their signs from (NUMBUG_SEED, step, GEMM call index, DP rank). Scheme 4 also reads a
device seed that ``scheme2.set_iteration(step)`` renews, and refuses to launch before the first call. This
patch makes every Megatron job with a sign scheme call, without the numerics-validation instrumentation
(NUMBUG_OUT):

  * ``scheme2.set_dp_rank(data-parallel rank)`` once, at the first train step;
  * ``scheme2.set_iteration(iteration)`` before every train step. ``iteration`` is Megatron's step counter
    (``args.curr_iteration``). A resumed run restores it from the checkpoint, so it continues the step
    numbering (and the signs) of the uninterrupted run. MLPerf warmup steps run inside this wrapper and get
    the first step's value; their results are discarded;
  * ``scheme2.set_iteration(-2_000_000 - next step)`` before every Megatron evaluation: the eval GEMMs draw
    from their own iteration space. The next train step renews the training seed.

The values are the ones numbug_patches.py uses. A run with NUMBUG_OUT (that patch then makes these calls and
this one is off) and a run without it get the same signs. No effect when no sign scheme is set.

TODO: store ``scheme2.provenance()`` in the checkpoint metadata and compare it at resume (e.g. a key in
Megatron's generate_state_dict). That needs a dist-checkpoint load test first, so for now the provenance is
only logged (rank 0, first step).
"""

import json
import os

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

EVAL_ITER_BASE = -2_000_000  # eval GEMMs: set_iteration(EVAL_ITER_BASE - next train step), as numbug


def sign_scheme() -> str:
    """The active sign scheme ("" = none), read like scheme2 reads it. An invalid value is passed on:
    importing scheme2 then raises."""
    return os.environ.get("NUMBUG_SCHEME", "s2" if os.environ.get("NUMBUG_S2", "0") == "1" else "")


def _enabled(ctx: PatchContext) -> bool:
    return bool(sign_scheme()) and not os.environ.get("NUMBUG_OUT", "")


def wrap_train_step_and_evaluate(orig_train_step, orig_evaluate, s2, get_iteration, get_dp_rank):
    """(train_step, evaluate) wrappers that call scheme2 as the module docstring describes. Separate from
    the patch so that it can be tested without Megatron."""
    st = {"first": True, "it": None, "logged": False}

    def train_step(*a, iteration=None, **kw):
        it = int(get_iteration() if iteration is None else iteration)
        if st["first"]:
            st["first"] = False
            if hasattr(s2, "set_dp_rank"):
                s2.set_dp_rank(int(get_dp_rank()))
        s2.set_iteration(it)
        st["it"] = it
        if not st["logged"]:
            st["logged"] = True
            prov = s2.provenance() if hasattr(s2, "provenance") else {"scheme": s2.SCHEME, "seed": s2.SEED}
            log_rank_0(f"[sign-scheme] step wiring on: {json.dumps(prov, sort_keys=True)}")
        return orig_train_step(*a, iteration=iteration, **kw)

    def evaluate(*a, **kw):
        nxt = (st["it"] if st["it"] is not None else -1) + 1
        s2.set_iteration(EVAL_ITER_BASE - nxt)
        return orig_evaluate(*a, **kw)

    return train_step, evaluate


@register_patch(
    "sign_scheme.step_wiring",
    backend="megatron",
    phase="before_train",
    description="Sign schemes (NUMBUG_SCHEME): scheme2.set_iteration per train step and eval, "
    "set_dp_rank once; the production path when NUMBUG_OUT is not set",
    condition=_enabled,
    priority=89,  # inside the MLPerf warmup chain (95); numbug_patches (90) takes over with NUMBUG_OUT
)
def patch_sign_scheme_steps(ctx: PatchContext):
    import megatron.training.training as mt
    from megatron.core import parallel_state

    from primus_turbo.pytorch.ops import scheme2 as s2

    mt.train_step, mt.evaluate = wrap_train_step_and_evaluate(
        mt.train_step,
        mt.evaluate,
        s2,
        get_iteration=lambda: get_args(ctx).curr_iteration,
        get_dp_rank=parallel_state.get_data_parallel_rank,
    )
    log_rank_0(f"[sign-scheme] hooked train_step / evaluate: scheme {s2.SCHEME} seed {s2.SEED}")
