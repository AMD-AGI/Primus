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
full weight (Primus-Turbo's ``tests/pytorch/ops/test_mxfp6_prequant.py``), so the GEMMs see the same bits as in the default path
and an eager run (``compile.enable: false``) is bitwise the same as without the key. Under per-block ``torch.compile`` the
compiled graph is not the same graph (the weight arrives as packed buffers, not as a bf16 weight packed inside the block), and
Inductor does not reproduce its reduction kernels across graphs or across cold compiles, so a compiled run with the key is
equal to one without it to compile noise, not bit for bit. It is the MXFP6 counterpart of the native trainer's A6W4 gather.

The build hook (order 350: after LoRA, context parallelism and activation checkpointing, before FSDP wrapping) wraps the weight
of each eligible ``Float6Linear`` of the model's FSDP wrap units in :class:`~.mx6_prequant_shard.MXFP6ShardWeight`; FSDP2 then
shards and gathers it through that class's hooks; the converted weights of one wrap unit are registered as a group, which Turbo packs
with one call (a CUDA graph replay) per all-gather of the unit instead of one packer call per weight. It composes with both all-gather backends (RCCL kernels and the copy-engine
``rccl_sdma``: the hooks fill the all-gather's inputs and read its outputs, the collective is not theirs; the FP8 payloads of the A6W4 -> FP8 switch refuse ``rccl_sdma``). Off by default: the
FSDP wrapping is then unchanged.

Refused at setup, never ignored (the quantization options' own checks are in ``quantization/precision.py``):

* no FSDP wrapping (single process, DDP / zero1 sharding): nothing is gathered;
* ``bf16_all_gather: false``: the shard is packed from its bf16 rounding, the autocast dtype, as a bf16 gather casts it;
* no weight eligible: the key would be a no-op.

A weight is eligible when it is the trainable weight of a ``Float6Linear`` in a wrap unit whose ``Float6QuantConfig`` has the
MXFP4 backward and the FLYDSL_HYBRID backend (the two packs the gathered weight carries), and its shape splits over the shard
group (``mxfp6_prequant_unsupported``). The A6W4 forward (``mxfp6_fprop_weight: mxfp4``) runs its own FlyDSL kernels whatever the
backend: its linear is eligible with the MXFP4 backward, takes the A6W4 packs (the MXFP4 forward planes and the MXFP4 dgrad
slabs, ``MXFP6A6W4ShardWeight``) and splits when its shard is a multiple of 32 rows with the one-pass copy-out (below) or on a torch without ``AllGatherInput`` (flat bf16 payloads,
``mx6_prequant_shard.a6w4_flat_payloads``), 64 otherwise (``mxfp6_a6w4_shard_unsupported``: whole MX blocks, and Turbo's K rule). The others keep the bf16 gather; the summary line names how many and why. A weight
whose GEMM then plans another layout (e.g. the MXFP4 dgrad GEMM would tile the shape other than 256 x 256) raises in
``gemm_fp6`` naming the pack, there being no bf16 weight to pack from.

With ``fprop_switch_step`` (the A6W4 -> FP8 forward switch) the same gather follows the forward: A6W4 payloads before the switch step, FP8 rows plus the
MXFP4 dgrad planes after it, scaled by the weight's current global amax (the native FP8 weight all-gather; ``mx6_prequant_switch.py`` and
``quantization/schedule.py`` flip it). A weight is converted then only when it is eligible for both gathers (``fp8_h16_shard_unsupported`` on top
of the A6W4 rule); the others keep the bf16 gather throughout, where the native recipe would keep gathering A6W4 payloads for an A6W4-only weight
and gather bf16 after the switch (the summary line names how many and why; by the Flux dimensions every A6W4 projection is eligible for both at 8 and 32 ranks). The FP8
payloads follow the torch (``mx6_prequant_shard.fp8_gather_layout``). With FSDP2's ``AllGatherInput`` records they are uint8, so the switch needs the one-pass
copy-out: a Turbo or torch that cannot install it, or a group that cannot take it, is an error here, never a fallback to the bf16 payloads. Without the
records (torch 2.14, 2.15) the three payloads are flat bf16 views that torch's own copy-out takes, and Turbo's weight regroups the column slabs where the
data gradient reads them: no one-pass copy-out is needed, only a Turbo with ``fp8_h16_col_regroup``. Needs Primus-Turbo's ``ops.fp8_prequant`` and
``dist.reset_fsdp2_gather_layout``.

The A6W4 gather's payloads are uint8 (shards of 32 rows, which is every Flux weight at 32 ranks) when ``mxfp6_prequant_gather_one_pass_copy_out``
is on, which is the default, and Primus-Turbo's one-pass all-gather output function (``install_a6w4_copy_out``) copies them out: the second build
hook of this module (order 450, :class:`MXFP6A6W4CopyOutBuildHook`) installs it after the FSDP wrapping, on the param groups that hold A6W4 weights.
Native's A6W4 gather always copies out this way. A Primus-Turbo without the function or a torch with no all-gather output function
(``a6w4_copy_out_route() == "none"``) keeps the bf16 payloads and torch's copy-out, and a warning says so; so does a function that cannot be installed on
every A6W4 group (when every weight also takes bf16 payloads, else the build is refused). A key set to true explicitly is refused in both cases, naming the
key: only the default falls back. uint8 payloads copy out slower than bf16 ones on torch's own copy-out, so the two are never mixed up: the payload format
follows the install, per weight (``mx6_prequant_shard.set_one_pass_copy_out`` marks the module of each A6W4 weight that is converted; the hook at 450
installs for the marked ones and clears the mark when it falls back). On a torch without ``AllGatherInput`` (2.14, 2.15) the one-pass copy-out is not
needed: the dgrad slabs are gathered rank-major, and Turbo's flat bf16 payloads (``A6W4ShardPacker(..., flat_payloads=True)``) take shards of 32 rows on torch's own
copy-out, so every Flux weight splits over 32 ranks there too; a Turbo that predates the keyword keeps the 64-row bf16 payloads.

Import-light: no torch at module level (``options.declare`` of the quantization section runs when the package is imported).
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Optional, Tuple

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed import fsdp
from primus.backends.diffusion.diffusers.distributed.ddp import (
    FSDP_SHARDINGS,
    sharding_from_options,
)
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh
from primus.backends.diffusion.diffusers.quantization.precision import ONE_PASS_KEY

_LOG = logging.getLogger(__name__)

KEY = "primus_diffusion_precision.mxfp6_prequant_gather"
FPROP_WEIGHT_KEY = "primus_diffusion_precision.mxfp6_fprop_weight"
PREQUANT_HOOK_ORDER = 350  # after LoRA (250), CP (260), AC (300); before FSDP (400)
COPY_OUT_HOOK_ORDER = 450  # after FSDP wrapping (400), before compile (500): FSDP2 takes an output function before its first all-gather


def enabled_from_options() -> bool:
    return options.flag(KEY, False)


def one_pass_from_options() -> bool:
    """``mxfp6_prequant_gather_one_pass_copy_out`` (default on): the A6W4 gather's uint8 payloads and one-pass copy-out."""
    return options.flag(ONE_PASS_KEY, True)


def fp8_switch_from_options() -> bool:
    """The A6W4 -> FP8 forward switch is on (``fprop_switch_step`` with the A6W4 forward): the gather follows it."""
    from primus.backends.diffusion.diffusers.quantization.precision import Precision

    return Precision.from_options().a6w4_fp8_switch


def a6w4_from_options() -> bool:
    """``mxfp6_fprop_weight: mxfp4``: the linears run the A6W4 forward (the A6W6 gather has no copy-out hook to install)."""
    return options.string(FPROP_WEIGHT_KEY, "mxfp6") == "mxfp4"


def log(message: str, *, warning: bool = False) -> None:
    (_LOG.warning if warning else _LOG.info)(message)
    try:
        from primus.core.utils import module_utils

        (module_utils.warning_rank_0 if warning else module_utils.log_rank_0)(f"[Primus:Diffusion] {message}")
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


def ineligible(module: Any, world: int, unsupported) -> Optional[str]:
    """Why ``module``'s weight keeps the bf16 gather, or ``None`` when it takes the pre-quantized one. ``unsupported``:
    the shape rule of the weight's packs, ``(n, k, world) -> reason or None`` (Turbo's ``mxfp6_prequant_unsupported`` for the A6W6
    forward, ``mxfp6_a6w4_shard_unsupported`` for the A6W4 one)."""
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
    # the A6W4 forward runs FlyDSL kernels whatever the backend
    if (
        getattr(config, "fprop_weight_format", None) != Format.E2M1_X2
        and getattr(config, "default_backend", None) != BackendType.FLYDSL_HYBRID
    ):
        return "backend is not FLYDSL_HYBRID"
    if module.eval_bf16:
        return "eval in bf16"
    return unsupported(module.out_features, module.in_features, world)


#: what a Turbo with the A6W4 FSDP2 gather has (``primus_turbo.pytorch.ops.mxfp6_prequant``)
A6W4_TURBO_NAMES = ("A6W4ShardPacker", "MXFP6A6W4PrequantizedWeight", "mxfp6_a6w4_shard_unsupported")


#: what a Turbo with the FP8 pre-quantized gather has (``primus_turbo.pytorch.ops.fp8_prequant``), and the reset of FSDP2's gather state it is used with
#: (``primus_turbo.pytorch.dist``)
FP8_TURBO_NAMES = (
    "FP8H16ShardPacker",
    "FP8H16PrequantizedWeight",
    "fp8_h16_shard_unsupported",
    "fp8_weight_amax",
)
GATHER_RESET_NAME = "reset_fsdp2_gather_layout"

#: what a torch without ``AllGatherInput`` needs on top: Turbo's regroup of the rank-major column slabs
FP8_RANK_MAJOR_NAMES = ("fp8_h16_col_regroup",)


#: what a Turbo with the one-pass copy-out of the A6W4 gather has (``primus_turbo.pytorch.ops.mxfp6_prequant``)
A6W4_COPY_OUT_NAMES = ("a6w4_copy_out_route", "install_a6w4_copy_out")


def resolve_one_pass_copy_out(ops: Any, required: bool = False) -> bool:
    """Whether the A6W4 gather takes uint8 payloads and Turbo's one-pass copy-out: the key (default on) and a Turbo and torch that can install
    it. When they cannot, a key left at its default keeps the bf16 payloads and warns once (the build hook runs once); a key set to true
    explicitly is refused, naming it: the setting cannot be honoured. ``required`` (the A6W4 -> FP8 switch with the K-major FP8 gather, whose
    FP8 payloads are uint8 only): refused in both cases.
    """
    if not one_pass_from_options():
        return False
    missing = [name for name in A6W4_COPY_OUT_NAMES if not hasattr(ops, name)]
    route = "none" if missing else ops.a6w4_copy_out_route()
    if route != "none":
        return True
    why = (
        f"primus_turbo.pytorch.ops.mxfp6_prequant lacks {', '.join(missing)}"
        if missing
        else "this torch's FSDP2 takes no all-gather output function"
    )
    if required:
        raise ValueError(
            f"{KEY} with the A6W4 -> FP8 forward switch gathers FP8 payloads after the switch, which are uint8 and need Turbo's one-pass copy-out, but {why}: "
            "there is no bf16-payload format to fall back to; turn the gather off for a switch run, or use a Primus-Turbo and torch that can install it"
        )
    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
        a6w4_flat_payloads,
    )

    flat = a6w4_flat_payloads(
        ops
    )  # a torch without the records: flat bf16 payloads, shards of 32 rows, torch's copy-out
    if options.explicit(ONE_PASS_KEY):
        raise ValueError(
            f"{ONE_PASS_KEY}: true cannot be honoured: {why}, so there is no one-pass copy-out for the A6W4 gather's uint8 payloads. Remove the "
            f"key (the gather then keeps the bf16 payloads and torch's copy-out, with shards of {32 if flat else 64} rows) or set it false"
        )
    log(
        f"{ONE_PASS_KEY} is on by default, but {why}, so the A6W4 gather keeps the bf16 payloads and torch's copy-out "
        + (
            "(flat payloads of a rank-major gather: shards of 32 rows, as with the function)"
            if flat
            else "(weights need shards of 64 rows; with the function the same config takes shards of 32)"
        ),
        warning=not flat,
    )
    return False


def require_a6w4_ops(ops: Any) -> None:
    """Raise unless Turbo has the A6W4 shard packer, weight and shape rule (a model with an A6W4 linear needs them)."""
    missing = [name for name in A6W4_TURBO_NAMES if not hasattr(ops, name)]
    if missing:
        raise ValueError(
            f"{KEY} with the A6W4 forward (mxfp6_fprop_weight: mxfp4) under FSDP2 needs a Primus-Turbo with the A6W4 shard "
            f"gather: primus_turbo.pytorch.ops.mxfp6_prequant lacks {', '.join(missing)}"
        )


def require_fp8_ops(ops: Any, reset_module: Any) -> None:
    """Raise unless Turbo has the FP8 shard packer, weight, shape rule and amax helper (``ops``: ``ops.fp8_prequant``) and the gather reset
    (``reset_module``: ``primus_turbo.pytorch.dist``): the A6W4 -> FP8 switch with the pre-quantized gather needs them all.
    """
    missing = [f"ops.fp8_prequant.{name}" for name in FP8_TURBO_NAMES if not hasattr(ops, name)]
    if not hasattr(reset_module, GATHER_RESET_NAME):
        missing.append(f"dist.{GATHER_RESET_NAME}")
    if missing:
        raise ValueError(
            f"{KEY} with the A6W4 -> FP8 forward switch (fprop_switch_step) needs a Primus-Turbo with the FP8 pre-quantized gather and the "
            f"FSDP2 gather reset: primus_turbo.pytorch lacks {', '.join(missing)}"
        )


def require_kernel_all_gather() -> None:
    """Raise when the copy-engine all-gather (``all_gather_backend: rccl_sdma``) is on next to the FP8 gather of the switch: the combination
    has not been run (the FP8 payloads would go through its symmetric-memory buffers), so it is refused, not tried.
    """
    from primus.backends.diffusion.diffusers.distributed.sdma_all_gather import (
        BACKEND_KEY,
        all_gather_backend_from_options,
    )

    if all_gather_backend_from_options() != "nccl":
        raise ValueError(
            f"{KEY} with the A6W4 -> FP8 forward switch (fprop_switch_step) gathers its FP8 payloads with the RCCL kernel all-gather: "
            f"{BACKEND_KEY}: rccl_sdma has not been run with them, so it is refused (use nccl, or leave the key unset)"
        )


def require_fp8_layout(ops: Any) -> str:
    """The layout of the FP8 gather on this torch (``k_major`` with ``AllGatherInput``, else ``rank_major``); raises when it is rank-major and Turbo
    (``ops``: ``ops.fp8_prequant``) has no regroup for it, which would train to the switch step and fail there: refused here, at the model build.
    """
    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
        fp8_gather_layout,
    )

    layout = fp8_gather_layout()
    missing = (
        [f"ops.fp8_prequant.{name}" for name in FP8_RANK_MAJOR_NAMES if not hasattr(ops, name)]
        if layout == "rank_major"
        else []
    )
    if missing:
        raise ValueError(
            f"{KEY} with the A6W4 -> FP8 forward switch (fprop_switch_step) gathers the FP8 weight rank-major on this torch (its FSDP2 has no "
            f"AllGatherInput records), which needs a Primus-Turbo with the regroup of the stacked column slabs: primus_turbo.pytorch lacks {', '.join(missing)}"
        )
    return layout


def _both_gathers(a6w4_rule, fp8_rule):
    """The shape rule of a weight that is gathered as A6W4 payloads and, after the switch, as FP8 payloads: the A6W4 reason first, else the FP8 one."""

    def rule(n: int, k: int, world: int):
        return a6w4_rule(n, k, world) or fp8_rule(n, k, world)

    return rule


def convert_weights(
    model: Any, world: int, one_pass_copy_out: bool = False, fp8_switch: bool = False
) -> Tuple[int, Counter]:
    """Wrap the eligible weights in ``MXFP6ShardWeight`` (``MXFP6A6W4ShardWeight`` for the A6W4 forward); returns ``(converted,
    skipped by reason)``. Raises when none is. ``one_pass_copy_out``: the A6W4 weights take shards of 32 rows (their payloads are
    uint8, for the one-pass copy-out), else 64; each A6W4 weight converted is marked for the uint8 payloads on its module. ``fp8_switch``
    (the A6W4 -> FP8 forward switch): an A6W4 weight is converted only when it is also eligible for the FP8 gather (Turbo's
    ``fp8_h16_shard_unsupported``), because its payloads change at the switch step.
    """
    import functools

    import torch

    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
        MXFP6A6W4ShardWeight,
        MXFP6ShardWeight,
        a6w4_flat_payloads,
        register_unit,
        set_one_pass_copy_out,
        turbo_fp8_ops,
        turbo_ops,
    )
    from primus.backends.diffusion.diffusers.quantization.turbo import is_a6w4

    ops = turbo_ops()
    converted, skipped = 0, Counter()
    for unit, members in enumerate(float6_units(model)):
        wrapped = []
        for _name, module in members:
            a6w4 = is_a6w4(module)
            if a6w4:
                require_a6w4_ops(ops)
            if not a6w4:
                unsupported = ops.mxfp6_prequant_unsupported
            elif one_pass_copy_out:
                unsupported = functools.partial(ops.mxfp6_a6w4_shard_unsupported, one_pass_copy_out=True)
            elif a6w4_flat_payloads(
                ops
            ):  # a torch without the records: flat bf16 payloads, shards of 32 rows
                unsupported = functools.partial(ops.mxfp6_a6w4_shard_unsupported, flat_payloads=True)
            else:  # a Turbo that predates the keywords has this rule only
                unsupported = ops.mxfp6_a6w4_shard_unsupported
            if a6w4 and fp8_switch:
                unsupported = _both_gathers(unsupported, turbo_fp8_ops().fp8_h16_shard_unsupported)
            reason = ineligible(module, world, unsupported)
            if reason is not None:
                skipped[reason] += 1
                continue
            weight = module.weight
            shard_cls = MXFP6A6W4ShardWeight if a6w4 else MXFP6ShardWeight
            module.weight = torch.nn.Parameter(shard_cls(weight.detach()), requires_grad=True)
            if a6w4:
                set_one_pass_copy_out(module, one_pass_copy_out)
                converted += 1  # Turbo has no unit packer for the A6W4 packs: the weight packs on its own
                continue
            wrapped.append(module)
        if wrapped:
            # FSDP2 asks for the payloads of a unit's weights together: one Turbo call packs them all
            register_unit(wrapped, f"unit {unit}")
        converted += len(wrapped)
    if not converted:
        raise ValueError(
            f"{KEY} is on but no linear takes it ({dict(skipped) or 'the model has no Float6Linear in its FSDP wrap units'}): "
            "it needs primus_diffusion_precision linear: mxfp6 with mxfp6_backward: mxfp4 and mxfp6_backend: "
            "flydsl_hybrid (or mxfp6_fprop_weight: mxfp4) on trainable linears whose weights split into whole 32-row groups "
            "(64-row shards for the A6W4 forward, 32 with the one-pass copy-out or the flat payloads of a torch without AllGatherInput; "
            "with fprop_switch_step also N and K multiples of 256) over the FSDP group"
        )
    return converted, skipped


def validate_parallel_options(pmesh: Any) -> None:
    """The settings of the parallel section this gather needs (raised at setup)."""
    if sharding_from_options() not in FSDP_SHARDINGS or pmesh is None or pmesh.mesh is None:
        raise ValueError(
            f"{KEY} packs each rank's FSDP shard and gathers the packs: it needs FSDP2 sharding over a device mesh "
            "(primus_diffusion_parallel), but the model is not wrapped in FSDP (single process, or DDP / zero1)"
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
        return enabled_from_options()

    def apply(self, model: Any, config: Any) -> Any:
        pmesh = get_parallel_mesh()
        validate_parallel_options(pmesh)
        from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
            one_pass_copy_out_of,
            turbo_dist,
            turbo_fp8_ops,
            turbo_ops,
        )
        from primus.backends.diffusion.diffusers.quantization.turbo import is_a6w4

        # the shard dimension: the whole mesh under FSDP2, its last dimension under HSDP
        world = shard_group_size(pmesh.fsdp_mesh)
        # the payload format is chosen before the weights, whose eligibility depends on it; a model without an A6W4 linear has no choice
        has_a6w4 = any(is_a6w4(module) for _, module in float6_unit_weights(model))
        # the A6W4 -> FP8 forward switch changes the payloads at the switch step: with the records the FP8 ones are uint8 only (no fallback to the
        # bf16 ones), so they need the one-pass copy-out; without them they are flat bf16 views and torch's copy-out takes them
        fp8_switch = has_a6w4 and fp8_switch_from_options()
        fp8_layout = None
        if fp8_switch:
            require_fp8_ops(turbo_fp8_ops(), turbo_dist())
            fp8_layout = require_fp8_layout(turbo_fp8_ops())
            require_kernel_all_gather()
        one_pass = has_a6w4 and resolve_one_pass_copy_out(turbo_ops(), required=fp8_layout == "k_major")
        converted, skipped = convert_weights(model, world, one_pass_copy_out=one_pass, fp8_switch=fp8_switch)
        # what the copy-out hook (450) installs for is the A6W4 weights that were converted, which convert_weights marked
        uint8 = sum(one_pass_copy_out_of(module) for _, module in float6_unit_weights(model))
        message = (
            f"mxfp6_prequant_gather: {converted} weights pre-quantize their FSDP2 all-gather over {world} ranks"
            + (f"; A6W4 payloads are uint8 for the one-pass copy-out ({uint8} weights)" if uint8 else "")
            + (
                f"; the gather carries FP8 payloads ({fp8_layout}) from the A6W4 -> FP8 switch step on"
                if fp8_switch
                else ""
            )
            + (f"; {sum(skipped.values())} keep the bf16 gather ({dict(skipped)})" if skipped else "")
        )
        log(message)
        return model


def one_pass_modules(model: Any):
    """``(name, module)`` of the modules of ``model`` whose A6W4 weight carries the uint8 payloads of the one-pass copy-out (marked at the
    conversion, so only A6W4 weights that were converted)."""
    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
        one_pass_copy_out_of,
    )

    return [(name, module) for name, module in model.named_modules() if one_pass_copy_out_of(module)]


class MXFP6A6W4CopyOutBuildHook:
    """Installs Primus-Turbo's one-pass all-gather output function on the FSDP2 param groups of the A6W4 weights, after the FSDP
    wrapping (``MXFP6PrequantGatherBuildHook`` chose the uint8 payloads that need it). Both FSDP2 and HSDP: the function takes the
    shard group's size from the gather."""

    name = "mxfp6_a6w4_copy_out"
    order = COPY_OUT_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return enabled_from_options() and a6w4_from_options() and one_pass_from_options()

    def apply(self, model: Any, config: Any) -> Any:
        from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
            a6w4_flat_payloads,
            fp8_gather_layout,
            is_a6w4_shard,
            set_one_pass_copy_out,
            turbo_ops,
        )

        marked = one_pass_modules(model)
        if not marked:
            return model  # no converted A6W4 weight takes the uint8 payloads (the key is off, or Turbo / torch cannot take it: logged at the build)
        ops = turbo_ops()
        report = ops.install_a6w4_copy_out(model, is_a6w4_shard)
        if report.groups and report.hooked == report.groups:
            log(f"mxfp6_prequant_gather: {report.summary()}")
            return model
        if fp8_switch_from_options() and fp8_gather_layout() == "k_major":
            raise ValueError(
                f"{ONE_PASS_KEY}: {report.summary()}, so Turbo's one-pass copy-out is not on every A6W4 group, and the FP8 gather of the "
                f"A6W4 -> FP8 switch copies uint8 payloads out only through it (there is no bf16-payload format to fall back to): turn the gather "
                f"off ({KEY}: false) for a switch run, or use a Primus-Turbo and torch that can install it on every group"
            )
        # a group that cannot take the function would copy uint8 payloads out slowly: go back to the bf16 payloads when every weight
        # takes them (they are built at the first all-gather, after this), else the 32-row shards cannot be served
        world = shard_group_size(get_parallel_mesh().fsdp_mesh)
        flat = (
            {"flat_payloads": True} if a6w4_flat_payloads(ops) else {}
        )  # shards of 32 rows without the records
        stuck = {
            name: reason
            for name, module in marked
            if (
                reason := ops.mxfp6_a6w4_shard_unsupported(
                    module.out_features, module.in_features, world, **flat
                )
            )
            is not None
        }
        if stuck:
            raise ValueError(
                f"{ONE_PASS_KEY}: {report.summary()}, so Turbo's one-pass copy-out is not on every A6W4 group, and {len(stuck)} A6W4 weights "
                f"need it (shards of 32 rows; the bf16 payloads take 64, e.g. {next(iter(stuck))}: {next(iter(stuck.values()))}): set "
                f"{ONE_PASS_KEY}: false, which keeps those weights on the bf16 gather"
            )
        if options.explicit(ONE_PASS_KEY):
            raise ValueError(
                f"{ONE_PASS_KEY}: true cannot be honoured: {report.summary()}, so Turbo's one-pass copy-out is not on every A6W4 group. Remove "
                f"the key (the gather then keeps the bf16 payloads and torch's copy-out, with shards of {32 if flat else 64} rows) or set it false"
            )
        for _, module in marked:
            set_one_pass_copy_out(module, False)
        copied = (
            f"the {report.hooked} hooked group(s) copy them out with Turbo's function (the same bytes), the other "
            f"{report.groups - report.hooked} with torch's"
            if report.hooked
            else "torch's copy-out stays on every group"
        )
        log(
            f"mxfp6_prequant_gather: {report.summary()}, so not every A6W4 group has the one-pass copy-out and the A6W4 gather keeps the bf16 "
            f"payloads ({copied})",
            warning=True,
        )
        return model
