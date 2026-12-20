###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The FSDP2 gather of the A6W4 weights across the forward switch to FP8 (wiring only; the packers, the gathered weight, the amax helper and
the gather reset are Primus-Turbo's: ``primus_turbo.pytorch.ops.fp8_prequant`` and ``primus_turbo.pytorch.dist.reset_fsdp2_gather_layout``).

With ``fprop_switch_step`` and ``mxfp6_prequant_gather: true`` the weights of the A6W4 linears are gathered as A6W4 payloads (the MXFP4 forward
and dgrad planes) before the switch and, from step ``N`` on, as FP8 payloads: the E4M3 rows the FP8 forward reads, the same MXFP4 dgrad planes and
a ``scale_inv`` that is the *current* global amax of the weight (``scale = 448 / amax``), not a delayed one. This is the native 4-node / 8-node
recipe's FP8 weight all-gather.

:class:`FP8GatherSwitch` owns the converted weights of a run and what a change of payload format needs:

* the format of a weight is its module's entry in ``mx6_prequant_shard.set_fp8_gather`` (an amax view while it gathers FP8, none while it gathers
  A6W4): the shard wrapper reads it in ``fsdp_pre_all_gather``; nothing is swapped on the parameter;
* the amax of every weight is measured once per optimizer step, after the step and before the next forward (Turbo's ``fp8_weight_amax``: one fused
  norm over the fp32 master shards, one ``all_reduce(MAX)`` on the FSDP shard group: an HSDP replica holds the same shards, so the replicas get the same
  values). It is a collective on every rank at the same point, never inside the pre-all-gather hook;
* a change of format is followed by ``reset_fsdp2_gather_layout`` on those weights (FSDP2 sizes a parameter's all-gather outputs on its first gather):
  at the flip, on a resume at or after the switch step and on a rollback to a step before it. The same call runs once at train begin when nothing
  changes, as a capability check: a torch the reset refuses fails before the first step, not at step ``N``.

The module imports torch, so it is imported only when the switch and the gather are both on (``quantization/schedule.py``).
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import torch

from primus.backends.diffusion.diffusers.distributed import (
    mx6_prequant_shard as shard_mod,
)

_LOG = logging.getLogger(__name__)


def _log(msg: str, *, warning: bool = False) -> None:
    (_LOG.warning if warning else _LOG.info)(msg)
    try:
        from primus.core.utils import module_utils

        (module_utils.warning_rank_0 if warning else module_utils.log_rank_0)(f"[Primus:Diffusion] {msg}")
    except Exception:  # noqa: BLE001 - logging must never break a run
        _LOG.debug("rank-0 log line not written", exc_info=True)


def shard_group_of(weight: Any):
    """The process group the FSDP2 shards of ``weight`` (a sharded DTensor parameter) live in: the mesh dimension with the ``Shard`` placement. A
    1-D FSDP mesh has one; an HSDP mesh is ``(replicate, shard)``."""
    mesh = weight.device_mesh
    dims = [i for i, p in enumerate(weight.placements) if p.is_shard()]
    if len(dims) != 1:
        raise RuntimeError(
            f"the FP8 gather expects a weight sharded over one mesh dimension, got placements {tuple(weight.placements)}"
        )
    return mesh.get_group(dims[0])


class FP8GatherSwitch:
    """The converted A6W4 weights of one model and their gather format (see the module docstring).

    ``modules``: the ``Float6Linear`` modules whose weight is a ``MXFP6A6W4ShardWeight`` (built by :meth:`for_model`). The sharded parameters are
    taken now, at a step boundary, and kept: FSDP2 swaps ``module.weight`` for the unsharded parameter while a unit is unsharded, and the
    optimizer updates the sharded one in place.
    """

    def __init__(self, root: Any, modules: List[Any]):
        self.root = root
        self.modules = list(modules)
        self.weights = [m.weight for m in self.modules]
        for w in self.weights:
            if not shard_mod.is_a6w4_shard(getattr(w, "_local_tensor", None)):
                raise RuntimeError(
                    "the FP8 gather expects the sharded weight of an A6W4 linear (a MXFP6A6W4ShardWeight under FSDP2); "
                    f"got {type(w).__name__} with a local tensor of {type(getattr(w, '_local_tensor', None)).__name__}"
                )
        groups = {id(shard_group_of(w)) for w in self.weights}
        if len(groups) != 1:
            raise RuntimeError("the FP8 gather expects every converted weight sharded over one process group")
        self.group = shard_group_of(self.weights[0])
        self._ids = {id(m) for m in self.modules}
        self.fp8 = False  #: whether the weights gather FP8 payloads now
        self.amax: Optional[torch.Tensor] = (
            None  #: the last refreshed amax vector, one element per weight (the modules hold views of it)
        )

    @classmethod
    def for_model(cls, root: Any, candidates) -> Optional["FP8GatherSwitch"]:
        """The switch over the ``candidates`` (modules) whose sharded weight is an A6W4 pre-quantized shard; ``None`` when none is."""
        modules = [
            m
            for m in candidates
            if shard_mod.is_a6w4_shard(getattr(getattr(m, "weight", None), "_local_tensor", None))
        ]
        return cls(root, modules) if modules else None

    # ---------------------------------------------------------------------------------------- amax
    def _measure(self) -> torch.Tensor:
        """The global amax of every converted weight from its fp32 master shard (Turbo's ``fp8_weight_amax``: one fused norm, one ``all_reduce(MAX)`` on
        the shard group, so every rank calls it at the same point): one element per weight, in the order of ``modules``.
        """
        shards = [w._local_tensor._tensor for w in self.weights]
        return shard_mod.turbo_fp8_ops().fp8_weight_amax(shards, self.group)

    def _hand_out(self, amax: Optional[torch.Tensor]) -> None:
        """Give each module its element of ``amax`` (it gathers FP8 payloads scaled by it from the next all-gather), or ``None``: the A6W4 payloads."""
        for i, m in enumerate(self.modules):
            shard_mod.set_fp8_gather(m, None if amax is None else amax[i : i + 1])

    def refresh_amax(self) -> None:
        """Measure the amax again and hand it out: the call of every step that starts in FP8 (after the optimizer step, before the forward), and of an
        evaluation pass. Nothing happens while the weights gather A6W4 payloads."""
        if not self.fp8:
            return
        # ordering: this runs on the current stream, after the optimizer step; the all-gather's copy-in stream waits on the current stream at
        # FSDP2's root pre-forward, so the gather packs with this step's amax. If an optimizer event (``set_post_optim_event``) is ever
        # recorded, it must be recorded after this call.
        self.amax = self._measure()
        self._hand_out(self.amax)

    # ---------------------------------------------------------------------------------------- format
    def _select(self, module: Any, name: str) -> bool:
        return name == "weight" and id(module) in self._ids

    def _reset(self) -> None:
        reset = shard_mod.turbo_dist().reset_fsdp2_gather_layout(self.root, self._select)
        if reset != len(self.modules):
            raise RuntimeError(
                f"reset_fsdp2_gather_layout reset {reset} FSDP2 parameters for {len(self.modules)} converted weights: every weight must be "
                "FSDP2-managed for its gather format to change"
            )

    def check_reset(self) -> None:
        """Call the reset once without changing a format (train begin): a torch or an FSDP2 state it refuses raises here."""
        self._reset()

    def set_fp8(self, on: bool) -> None:
        """Gather FP8 payloads (``on``: the amax is measured first) or the A6W4 ones, and make FSDP2 build the new layout at the next all-gather.
        Call it at a step boundary (after the optimizer step, before the next forward), on every rank."""
        was, was_amax = self.fp8, self.amax
        amax = self._measure() if on else None
        self._hand_out(amax)
        self.fp8, self.amax = on, amax
        try:
            self._reset()
        except Exception:
            # the hooks go back to the format FSDP2's state still has
            self.fp8, self.amax = was, was_amax
            self._hand_out(was_amax if was else None)
            raise

    def restore(self) -> None:
        """Back to the A6W4 payloads at the end of a run, so that a forward after it (the forward override is cleared too) gathers what its
        linears expect. A failure is logged, not raised: an aborted run may have left FSDP2 in the middle of a forward.
        """
        if not self.fp8:
            return
        try:
            self.set_fp8(False)
        except Exception as exc:  # noqa: BLE001
            _log(f"the A6W4 gather format could not be restored at the end of the run: {exc}", warning=True)
