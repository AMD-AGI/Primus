###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Sign-scheme step wiring for the FLUX diffusion trainer (Primus-Turbo scheme2, NUMBUG_SCHEME=s1|s2|s3|s4).

The sign schemes draw their signs from (NUMBUG_SEED, step, GEMM call index, DP rank). Scheme 4 also reads a
device seed that ``scheme2.set_iteration(step)`` renews, and refuses to launch before the first call. With a
sign scheme set and the Primus-Turbo MXFP8 Linears (FLUX_MXFP8=1) or FP8 attention (FLUX_ATTN_FP8=1) on, the
trainer (trainers/base.py) calls,
with or without the numerics-validation instrumentation (NUMBUG_OUT, numbug_flux.py):

  * ``scheme2.set_dp_rank(rank)`` once, at the start of train();
  * ``scheme2.set_iteration(WARMUP_KEY)`` at the start of the MLPerf warmup (also when the FP8 forward
    switch precompile reruns it): its GEMMs run before the first step and their results are discarded;
  * ``scheme2.set_iteration(global_step + 1)`` before the first micro-batch of every optimizer step (1-based).
    A resumed run restores global_step from the checkpoint, so it continues the step numbering (and the
    signs) of the uninterrupted run;
  * ``scheme2.set_iteration(EVAL_KEY_BASE + global_step * 2^20 + batch index)`` before every eval batch: the
    eval GEMMs draw from their own iteration space. The next train step renews the training seed.

The step and eval values are the ones numbug_flux.py uses, and these calls come first: a run with NUMBUG_OUT
(numbug_flux then repeats the same call) and a run without it get the same signs.

Checkpoints (trainers/fsdp2.py): rank 0 writes ``scheme2.provenance()`` to ``sign_scheme.json`` in every
checkpoint directory; at load it is compared with the current run and differences are logged as warnings
(fields that change every step, and the DP rank, are not compared). No effect without a sign scheme.
"""
from __future__ import annotations

import json
import os

EVAL_KEY_BASE = 1 << 40  # as numbug_flux.EVAL_KEY_BASE: eval batch keys are base + step * 2^20 + batch index
WARMUP_KEY = (1 << 41) + 2  # MLPerf warmup; numbug_flux.LAYERCHECK_KEY is (1 << 41) + 1
SIDECAR = "sign_scheme.json"
_VOLATILE = ("iteration", "call", "dseed", "dp_rank")  # not compared at checkpoint load


def sign_scheme() -> str:
    """The active sign scheme ("" = none), read like scheme2 reads it."""
    return os.environ.get("NUMBUG_SCHEME", "s2" if os.environ.get("NUMBUG_S2", "0") == "1" else "")


def enabled() -> bool:
    """A sign scheme is set and a kernel that uses it (Primus-Turbo MXFP8 Linears or FP8 attention) is on."""
    return bool(sign_scheme()) and (
        os.environ.get("FLUX_MXFP8", "0") == "1" or os.environ.get("FLUX_ATTN_FP8", "0") == "1"
    )


def _s2():
    from primus_turbo.pytorch.ops import scheme2

    return scheme2


def _provenance(s2) -> dict:
    if hasattr(s2, "provenance"):
        return s2.provenance()
    return {"scheme": getattr(s2, "SCHEME", "") or "plain", "seed": getattr(s2, "SEED", None)}


class SignSchemeSteps:
    def __init__(self, s2):
        self.s2 = s2

    def warmup(self) -> None:
        self.s2.set_iteration(WARMUP_KEY)

    def step_begin(self, step: int) -> None:
        """Before the first micro-batch of optimizer step ``step`` (1-based: global_step + 1)."""
        self.s2.set_iteration(int(step))

    def eval_batch(self, step: int, idx: int) -> None:
        self.s2.set_iteration(EVAL_KEY_BASE + int(step) * (1 << 20) + int(idx))


def build(rank: int, log=None) -> SignSchemeSteps | None:
    """The trainer's hook object, or None without a sign scheme. Sets the DP rank (FSDP2: the global rank,
    as numbug_flux)."""
    if not enabled():
        return None
    s2 = _s2()
    if hasattr(s2, "set_dp_rank"):
        s2.set_dp_rank(int(rank))
    if log is not None and rank == 0:
        log(f"[sign-scheme] step wiring on: {json.dumps(_provenance(s2), sort_keys=True)}")
    return SignSchemeSteps(s2)


def save_provenance(path: str) -> None:
    """Rank 0, while finalizing a checkpoint: write the run's provenance next to the checkpoint."""
    if not enabled():
        return
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, SIDECAR), "w", encoding="utf-8") as f:
        json.dump(_provenance(_s2()), f, sort_keys=True, indent=1)


def check_provenance(path: str, warn) -> list:
    """At checkpoint load: compare the checkpoint's provenance with this run's and ``warn(msg)`` about each
    difference. Returns the differing fields ("missing" for a checkpoint without provenance)."""
    side = os.path.join(path, SIDECAR) if os.path.isdir(path) else None
    saved = None
    if side is not None and os.path.isfile(side):
        with open(side, encoding="utf-8") as f:
            saved = json.load(f)
    if not enabled():
        if saved is not None and saved.get("scheme", "plain") != "plain":
            warn(f"[sign-scheme] checkpoint {path} was trained with sign scheme {saved.get('scheme')}; "
                 "this run has none")
            return ["scheme"]
        return []
    if saved is None:
        warn(f"[sign-scheme] checkpoint {path} has no {SIDECAR}: cannot check the sign-scheme provenance")
        return ["missing"]
    cur = _provenance(_s2())
    diff = sorted(k for k in set(saved) | set(cur) if k not in _VOLATILE and saved.get(k) != cur.get(k))
    for k in diff:
        warn(f"[sign-scheme] resume: provenance field {k!r} differs: checkpoint {saved.get(k)!r}, "
             f"run {cur.get(k)!r}; the signs do not continue those of the checkpointed run")
    return diff
