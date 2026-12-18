###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Pre-quantized MXFP6 weight all-gather (``primus_diffusion_precision.mxfp6_prequant_gather``).

Without it every rank all-gathers each bf16 weight of a wrap unit and then packs the whole ``[N, K]`` weight to MXFP6
(forward) and MXFP4 (dgrad) on the compute stream before the GEMMs. With it each rank packs only its shard on the all-gather
copy-in stream and the packs are gathered instead: about two thirds of the bytes of the bf16 weight, ``1 / world`` of the
packing, off the critical path, and no bf16 copy of the gathered weight. The gathered bytes are bit for bit the packs of the
full weight (Primus-Turbo's ``tests/pytorch/ops/test_mxfp6_prequant.py``), so the GEMMs and the numerics are those of the
default path. It is the MXFP6 counterpart of the native trainer's A6W4 gather.

The build hook (order 350: after LoRA, context parallelism and activation checkpointing, before FSDP wrapping) wraps the weight
of each eligible ``Float6Linear`` of the model's FSDP wrap units in :class:`~.mx6_prequant_shard.MXFP6ShardWeight`; FSDP2 then
shards and gathers it through that class's hooks; the converted weights of one wrap unit are registered as a group, which Turbo packs
with one call (a CUDA graph replay) per all-gather of the unit instead of one packer call per weight. It composes with both all-gather backends (RCCL kernels and the copy-engine
``rccl_sdma``: the hooks fill the all-gather's inputs and read its outputs, the collective is not theirs). Off by default: the
FSDP wrapping is then unchanged.

Refused at setup, never ignored (the quantization options' own checks are in ``quantization/precision.py``):

* no FSDP wrapping (single process, DDP / zero1 sharding): nothing is gathered;
* ``bf16_all_gather: false``: the shard is packed from its bf16 rounding, the autocast dtype, as a bf16 gather casts it;
* the A6W4 forward (``mxfp6_fprop_weight: mxfp4``): its planes are built on ``zero1_flat`` only (``flat_prequant``); under FSDP2
  the key is refused with it, and an A6W4 linear is never converted here;
* no weight eligible: the key would be a no-op.

A weight is eligible when it is the trainable weight of a ``Float6Linear`` in a wrap unit whose ``Float6QuantConfig`` has the
MXFP4 backward and the FLYDSL_HYBRID backend (the two packs the gathered weight carries), and its shape splits over the shard
group (``mxfp6_prequant_unsupported``). The others keep the bf16 gather; the summary line names how many and why. A weight
whose GEMM then plans another layout (e.g. the MXFP4 dgrad GEMM would tile the shape other than 256 x 256) raises in
``gemm_fp6`` naming the pack, there being no bf16 weight to pack from.

Import-light: no torch at module level (``options.declare`` of the quantization section runs when the package is imported).
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Optional, Tuple

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed import fsdp
from primus.backends.diffusion.diffusers.distributed.ddp import (
    FLAT_SHARDINGS,
    FSDP_SHARDINGS,
    sharding_from_options,
)
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

_LOG = logging.getLogger(__name__)

KEY = "primus_diffusion_precision.mxfp6_prequant_gather"
PREQUANT_HOOK_ORDER = 350  # after LoRA (250), CP (260), AC (300); before FSDP (400)


def enabled_from_options() -> bool:
    return options.flag(KEY, False)


def log(message: str) -> None:
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


def shard_group_size(mesh: Any) -> int:
    """The size of the dimension FSDP2 shards over: the whole 1-D FSDP mesh, the last dimension of an HSDP mesh."""
    return int(mesh.size(mesh.ndim - 1))


def float6_units(model: Any):
    """For each of the model's FSDP wrap units the ``(name, module)`` of its ``Float6Linear`` modules, each module once."""
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    seen = set()
    for unit in list(getattr(model, "fsdp_wrap_units")()):
        members = []
        for name, module in unit.named_modules():
            if type(module) is Float6Linear and id(module) not in seen:
                seen.add(id(module))
                members.append((name, module))
        yield members


def float6_unit_weights(model: Any):
    """``(name, module)`` of every ``Float6Linear`` in the model's FSDP wrap units, once each."""
    for members in float6_units(model):
        yield from members


def ineligible(module: Any, world: int, unsupported, flat: bool = False) -> Optional[str]:
    """Why ``module``'s weight keeps the bf16 gather, or ``None`` when it takes the pre-quantized one. ``unsupported``:
    Turbo's ``mxfp6_prequant_unsupported(n, k, world)``. ``flat``: the check of the ``zero1_flat`` gather
    (``flat_prequant``), which also carries A6W4 planes; the FSDP2 gather carries A6W6 planes only."""
    import torch
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import Format

    weight = module.weight
    if not weight.requires_grad:
        return "frozen weight"
    if type(weight.data) is not torch.Tensor:
        return "weight is not a plain tensor (tensor parallel / wrapped)"
    if weight.dtype not in (torch.float32, torch.bfloat16):
        return f"weight dtype {weight.dtype}"
    config = module.config
    if config is None or config.dgrad_format != Format.E2M1_X2 or config.wgrad_format != Format.E2M1_X2:
        return "backward is not MXFP4"
    if getattr(config, "fprop_weight_format", None) == Format.E2M1_X2:
        # the A6W4 forward runs FlyDSL kernels whatever the backend; its planes are built for zero1_flat only
        if not flat:
            return "A6W4 forward (the FSDP2 gather carries A6W6 planes; A6W4 planes are built on zero1_flat only)"
    elif getattr(config, "default_backend", None) != BackendType.FLYDSL_HYBRID:
        return "backend is not FLYDSL_HYBRID"
    if module.eval_bf16:
        return "eval in bf16"
    return unsupported(module.out_features, module.in_features, world)


def convert_weights(model: Any, world: int) -> Tuple[int, Counter]:
    """Wrap the eligible weights in ``MXFP6ShardWeight``; returns ``(converted, skipped by reason)``. Raises when none is."""
    import torch

    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
        MXFP6ShardWeight,
        register_unit,
        turbo_ops,
    )

    unsupported = turbo_ops().mxfp6_prequant_unsupported
    converted, skipped = 0, Counter()
    for unit, members in enumerate(float6_units(model)):
        wrapped = []
        for _name, module in members:
            reason = ineligible(module, world, unsupported)
            if reason is not None:
                skipped[reason] += 1
                continue
            weight = module.weight
            module.weight = torch.nn.Parameter(MXFP6ShardWeight(weight.detach()), requires_grad=True)
            wrapped.append(module)
        if wrapped:
            # FSDP2 asks for the payloads of a unit's weights together: one Turbo call packs them all
            register_unit(wrapped, f"unit {unit}")
        converted += len(wrapped)
    if not converted:
        raise ValueError(
            f"{KEY} is on but no linear takes it ({dict(skipped) or 'the model has no Float6Linear in its FSDP wrap units'}): "
            "it needs primus_diffusion_precision linear: mxfp6 with mxfp6_backward: mxfp4 and mxfp6_backend: "
            "flydsl_hybrid on trainable linears whose weights split into whole 32-row groups over the FSDP group"
        )
    return converted, skipped


def validate_parallel_options(pmesh: Any) -> None:
    """The settings of the parallel section this gather needs (raised at setup)."""
    from primus.backends.diffusion.diffusers.quantization.precision import (
        SECTION,
        Precision,
    )

    if sharding_from_options() not in FSDP_SHARDINGS or pmesh is None or pmesh.mesh is None:
        raise ValueError(
            f"{KEY} packs each rank's FSDP shard and gathers the packs: it needs FSDP2 sharding over a device mesh "
            "(primus_diffusion_parallel), but the model is not wrapped in FSDP (single process, or DDP / zero1; "
            "zero1_flat has its own flat-bucket gather)"
        )
    if Precision.from_options().mxfp6_fprop_weight == "mxfp4":
        raise ValueError(
            f"{KEY} with {SECTION}.mxfp6_fprop_weight: mxfp4 (the A6W4 forward) gathers A6W4 planes, which are built "
            "on sharding zero1_flat only: FSDP2 gathers A6W6 planes. Use zero1_flat or turn mxfp6_prequant_gather off"
        )
    if fsdp.bf16_gather_mode_from_options() == "off":
        raise ValueError(
            f"{KEY} needs primus_diffusion_parallel.bf16_all_gather: blocks (or true): the shard is packed from its bf16 "
            "rounding, which is what a bf16 gather sends; with the fp32 gather the packs would round the weight differently "
            "from the default path"
        )


class MXFP6PrequantGatherBuildHook:
    name = "mxfp6_prequant_gather"
    order = PREQUANT_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        # ``zero1_flat`` has no FSDP2 shard to pack: its flat-bucket gather is ``flat_prequant``'s, built with the buckets
        return enabled_from_options() and sharding_from_options() not in FLAT_SHARDINGS

    def apply(self, model: Any, config: Any) -> Any:
        pmesh = get_parallel_mesh()
        validate_parallel_options(pmesh)
        world = shard_group_size(pmesh.fsdp_mesh)
        converted, skipped = convert_weights(model, world)
        message = (
            f"mxfp6_prequant_gather: {converted} weights pre-quantize their FSDP2 all-gather over {world} ranks"
            + (f"; {sum(skipped.values())} keep the bf16 gather ({dict(skipped)})" if skipped else "")
        )
        log(message)
        return model
