###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``parallelism.tp_size``: tensor parallelism as a model-build hook, plus its composition rules.

The plan grows in place under the one ``tp_size`` key. It shards the linears a model lists in ``tp_plan()`` with
``parallelize_module`` over the ``tp`` dimension of the mesh: **Wan, Qwen-Image and Flux: the attention
heads and the FFN of every block** (Wan: Q/K/V column-parallel, the attention output row-parallel, ``attn.heads``
rewritten to ``heads / tp`` and the across-heads QK norms swapped to ``TpAcrossHeadsRMSNorm`` (``tp_head_plan()``;
legal ``tp`` divides the head count, Wan 1.3B has 12 heads: 2 or 4, not 8)). Each head is then computed on one rank, and
RoPE runs on the local head slice (its frequencies do not depend on the head). The plan is applied
strictly: a missing module name, a module that is not an ``nn.Linear`` or a dimension that does not divide by
``tp_size`` raises (AutoModel's strategy applies the plan inside a try block; a plan that does not fit its shapes
fails at the first forward, not at setup).

Order: attention 100 < quantization 200 < LoRA 250 < context parallelism 260 < **TP 270** < compile prepare 290 <
activation checkpointing 300 < FSDP 400 < compile 500. TP runs before the checkpoint wrapper and FSDP, so FSDP2 shards
parameters that are already DTensors on the ``tp`` sub-mesh of the same root mesh (the torchtitan 2-D pattern; its
gradient divide factor stays the data-parallel size because TP gradients are not partial sums over TP). Compile runs
last and compiles the blocks in place (torchtitan's order: TP, AC, compile, FSDP; ``nn.Module.compile`` reads the FSDP
hooks at call time, so the result is the same).

Composition (``validate_tp``, run at setup; every unsupported pair is an explicit refusal, tested one by one):

====================  ==========================================================================================
sharding ddp / zero1  refused: DDP does not take DTensor parameters
context parallel      allowed: the CP groups are the ``ring`` / ``ulysses`` axes of the main mesh (TP innermost,
                      CP ranks strided by ``tp``); CPU-tested; GPU: tiny-model smokes only
quantization          refused: the swapped Float8/Float4 linears hand the weight to Turbo ops that take no DTensor
LoRA                  refused: PEFT wraps ``ffn.net.0.proj``; the plan's names miss it and a plain LoRA branch added
                      to a DTensor output fails
attention             accepted with any backend except fp8: each head is computed on one rank, so a
                      non-deterministic attention backward does not make the TP gradients vary run to run.
                      ``primus_diffusion_attention.deterministic: true`` stays an optional key (debugging
                      reproducibility). An attention call the Turbo kernel cannot serve (mask, GQA, dtype) runs
                      torch SDPA, as without TP; every peer takes the same branch.
validation sampling   refused (``primus_diffusion_validation.every_n_steps > 0``): sampling through the TP-wrapped
                      model has no test
head sharding         ``heads % tp != 0`` and, with Ulysses, ``(heads / tp) % ulysses != 0`` refused; dropout p > 0
                      refused (TP peers share one RNG stream); fused QKV projections refused; a QK norm that is not a
                      plain ``nn.RMSNorm`` (a fused across-heads kernel op normalises the local slice only: silently
                      wrong) refused
compile               allowed with an explicit ``compile.enable: true`` (per-block, ``fullgraph``; the compiled blocks equal
                      eager on CPU for Wan, Qwen-Image and Flux, and the non-TP run on GPU with tiny models); refused with
                      context parallelism (``sp_size > 1``), as without TP; the policy default stays pinned off
                      (``perf.policy.COMPILE_TP_DEFAULT_ON``)
keep_ffn_up_outputs   refused: the selective-AC GEMM count sees DTensor dispatch (not validated)
model without tp      refused by the capability check (``Capabilities.tp``)
sequence parallel     opt-in (``parallelism.tp_sequence_parallel: true``, default false), Wan only; refused with
                      ``tp_size`` 1, with context parallelism and with a model that has no ``tp_sequence_plan()``;
                      validation sampling is refused with it as with any TP run;
                      composes with compile (with activation checkpointing step 1 recompiles each block class once, as
                      plain TP does), activation checkpointing, FSDP2 and the TP replica check
====================  ==========================================================================================

Sequence parallelism (opt-in, ``parallelism.tp_sequence_parallel: true``; Wan T2V and I2V): torchtitan's TP + SP layout, see
``tp_sp.py`` and ``PrimusWanTransformer.tp_sequence_plan()``. The residual stream between the blocks is sharded on the
sequence over the TP group; the attention and FFN inputs are all-gathered and the row-parallel outputs reduce-scatter, so the
norms, modulation and residual adds run on ``S / tp`` tokens and each block moves one all-gather and one reduce-scatter per
region instead of an all-reduce. Results equal the run without it (CPU-tested); it saves activation memory and elementwise
work, and no speedup is claimed. ``apply_tp(..., sequence_parallel=True)`` applies the model's plan on top of ``tp_plan()``.

Replicated parameters (embedders, ``norm1/2/3``, ``scale_shift_table``, the row-parallel biases): FSDP reduces their
gradients over ``dp_shard_cp`` only, so ``DiffusersEngine.optimizer_step`` first combines them over the TP group
(``sync_tp_replicated_grads``). Two rules: the **average** for a parameter whose peers hold the full gradient (equal in
exact arithmetic, so the average is the identity there and keeps the copies equal in floating point), and the **sum**
for a parameter whose peers each saw only their own heads and hold a *partial* gradient: the per-head QK norm weights
of Qwen-Image and Flux and the packed Flux ``proj_out`` weight (``_tp_partial_names``). Averaging a partial gradient
would silently scale it by ``1 / tp``.

Qwen-Image and Flux: the plan is diffusers 0.43.0's ``_tp_plan`` read as data (``tp_packed.read_diffusers_tp_plan``;
diffusers' ``apply_tensor_parallel`` is never called); ``attn.heads`` stays the full count (their processors derive the
head dim from it); the Flux single-block ``proj_out`` is ``TpPackedRowLinear``.

**Status:** TP 2 is supported for Wan 2.2 A14B (a loss-curve check) and verified in fp32 for Flux (step-1 gradients and the
optimizer path) and Qwen-Image (step-1 gradients with synthetic input), the last two not on training steps, in the
configurations listed under "Support levels" in
docs/04-technical-guides/diffusion-models/diffusers/tensor_parallel.md; every other use is experimental. No speedup is
claimed. That page lists what was and was not tested.

Full activation checkpointing, ``keep_self_attention_outputs``, FSDP2 (zero2 / zero3, HSDP), ``optimizer.impl``
``auto`` (DTensor -> ``local_shard``), gradient clipping, DCP checkpoints and export compose and are covered by the CPU
tests.
"""

from __future__ import annotations

from typing import Any, Mapping

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

TP_HOOK_ORDER = 270


def tp_degree(parallelism: Mapping[str, Any]) -> int:
    value = parallelism.get("tp_size", 1)
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"parallelism.tp_size must be an integer >= 1 (1 = no tensor parallelism), got {value!r}"
        )
    if value < 1:
        raise ValueError(f"parallelism.tp_size must be >= 1 (1 = no tensor parallelism), got {value!r}")
    return value


def tp_sequence_parallel(parallelism: Mapping[str, Any]) -> bool:
    """``parallelism.tp_sequence_parallel`` (default false): sequence parallelism under TP, see ``tp_sp.py``."""
    value = parallelism.get("tp_sequence_parallel", False)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(
            f"parallelism.tp_sequence_parallel must be true or false (default false), got {value!r}"
        )
    return value


def supports_sequence_parallel(model_cls: Any) -> bool:
    """Whether a model class overrides ``tp_sequence_plan()`` (the mixin's default is ``None``)."""
    from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel

    plan = getattr(model_cls, "tp_sequence_plan", None)
    return plan is not None and plan is not PrimusDiffusionModel.tp_sequence_plan


def validate_tp_sequence_parallel(tp: int, cp: int, model_cls: Any = None) -> None:
    """The refusals of ``parallelism.tp_sequence_parallel: true`` (call it only when the key is on): ``tp_size`` 1 (nothing to
    shard: refused rather than ignored, so a config that believes it is sequence-parallel never runs without it), context
    parallelism (the CP split of the sequence happens at the first block, the SP scatter at the patch embedding: not
    composed), and a model without a ``tp_sequence_plan()``. The TP refusals of :func:`validate_tp` apply as usual.
    """
    where = "parallelism.tp_sequence_parallel: true"
    if tp <= 1:
        raise ValueError(
            f"{where} needs parallelism.tp_size > 1 (got {tp}): it shards the sequence over the TP group; remove the key "
            "or raise tp_size"
        )
    if cp > 1:
        raise ValueError(
            f"{where} is refused with context parallelism (parallelism.sp_size: {cp}): the two sequence splits are not "
            "composed; use one of them"
        )
    if model_cls is not None and not supports_sequence_parallel(model_cls):
        raise ValueError(
            f"{where} is supported for Wan only (T2V and I2V; per-token TI2V timesteps are refused): "
            f"{getattr(model_cls, '__name__', model_cls)} has no tp_sequence_plan()"
        )


def validate_tp(
    tp: int,
    sharding: str,
    cp: int,
    lora: bool,
    quantized: bool,
    sampling: bool = False,
) -> None:
    """The composition table (module docstring), enforced at setup. Does nothing for ``tp == 1``."""
    if tp <= 1:
        return
    where = f"parallelism.tp_size: {tp}"
    if sharding in ("ddp", "zero1"):
        raise ValueError(
            f"{where} is refused with primus_diffusion_parallel.sharding: {sharding}: DistributedDataParallel does "
            "not take DTensor parameters (use zero2 / zero3)"
        )
    # ``cp`` (sp_size) is accepted: CP x TP composes because the CP groups come from the main mesh
    # (``attention/cp.py``), where TP is the innermost axis and the CP ranks are strided by ``tp``. The head-sharding
    # check (``(heads / tp) % ulysses == 0``) is made where the model's head plan is applied.
    if quantized:
        raise ValueError(
            f"{where} is refused with a low-precision linear or attention backend (primus_diffusion_precision / "
            "primus_diffusion_attention.backend: fp8): the quantized linears pass their weight to Turbo ops that "
            "take no DTensor"
        )
    if lora:
        raise ValueError(
            f"{where} is refused with LoRA (primus_diffusion_lora.rank > 0): PEFT wraps the FFN linears the plan "
            "names, and a plain LoRA branch added to a DTensor output fails"
        )
    if sampling:
        raise ValueError(
            f"{where} is refused with validation sampling (primus_diffusion_validation.every_n_steps > 0): sampling "
            "through the TP-wrapped model has no test; set every_n_steps: 0"
        )
    from primus.backends.diffusion.diffusers.compile.config import (
        CompileConfig,
        check_context_parallel,
    )

    # Compile composes with TP (per-block compile of the DTensor blocks; hook order TP 270 < prepare 290 < AC 300 < FSDP 400
    # < compile 500). TP x CP x compile stays refused by CP's own rule: compile with context parallelism is not validated.
    if CompileConfig.from_options().enable:
        check_context_parallel(cp)
    from primus.backends.diffusion.diffusers.distributed.selective_ac import (
        KEEP_FFN_UP_KEY,
    )

    if options.flag(KEEP_FFN_UP_KEY, False):
        raise ValueError(
            f"{where} is refused with {KEEP_FFN_UP_KEY}: the selective-AC rule routes the kept GEMMs through kept_linear and "
            "has not been validated under DTensor dispatch (keep_self_attention_outputs is allowed)"
        )


def _check_head_plan(model: Any, tp: int, ulysses: int) -> list:
    """Errors of the head-sharding rules (empty when the model has no ``tp_head_plan()``)."""
    import torch

    head_plan = model.tp_head_plan() if hasattr(model, "tp_head_plan") else None
    if head_plan is None:
        return []
    errors = []
    heads = head_plan.heads
    if heads % tp:
        errors.append(
            f"attention heads {heads} are not divisible by tp_size {tp}: head-sharded attention needs whole heads "
            f"per rank (legal tp for {heads} heads: {[d for d in range(2, heads + 1) if heads % d == 0]})"
        )
    elif ulysses > 1 and (heads // tp) % ulysses:
        errors.append(
            f"local heads {heads // tp} (= {heads} / tp_size {tp}) are not divisible by the Ulysses degree {ulysses}"
        )
    for name in head_plan.attention:
        attn = model.get_submodule(name)
        if getattr(attn, "fused_projections", False):
            errors.append(
                f"{name}: fused QKV projections are refused under head-sharded TP (unfuse_projections())"
            )
    for name in head_plan.partial_grad_norms:
        try:
            norm = model.get_submodule(name)
        except AttributeError:
            errors.append(f"{name}: no such module")
            continue
        if getattr(norm, "weight", None) is None:
            errors.append(f"{name}: a per-head QK norm without a weight has no partial gradient to sum")
    from primus.backends.diffusion.diffusers.distributed.tp_packed import check_packed

    for name, blocks in head_plan.packed_rowwise.items():
        try:
            errors += check_packed(name, model.get_submodule(name), blocks, tp)
        except AttributeError:
            errors.append(f"{name}: no such module")
    for name in head_plan.norms:
        if type(model.get_submodule(name)) is not torch.nn.RMSNorm:
            errors.append(
                f"{name}: is a {type(model.get_submodule(name)).__name__}, not a plain nn.RMSNorm (a fused "
                "across-heads QK-norm op normalises only the local head slice: silently wrong under TP)"
            )
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout) and module.p > 0:
            errors.append(
                f"{name}: dropout p={module.p} is refused under TP (TP peers would need per-rank RNG streams)"
            )
    return errors


def check_plan(model: Any, tp: int, ulysses: int = 1) -> Mapping[str, Any]:
    """The model's ``tp_plan()`` checked against its modules: every name exists, is a plain ``nn.Linear`` (not a
    subclass: the quantized Float8/Float4 linears and Turbo kept-op linears hand their weight to ops that take no
    DTensor) and its sharded dimension divides by ``tp``; plus the head-sharding rules (``_check_head_plan``).
    Returns the plan; raises ``ValueError`` otherwise. Needs no process group."""
    import torch
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    plan = model.tp_plan()
    if plan is None:
        raise ValueError(
            f"{type(model).__name__} has no tp_plan(): it cannot run with parallelism.tp_size > 1"
        )
    if not plan:
        raise ValueError(f"{type(model).__name__}.tp_plan() is empty")
    errors = []
    for name, style in plan.items():
        try:
            module = model.get_submodule(name)
        except AttributeError:
            errors.append(f"{name}: no such module")
            continue
        if type(module) is not torch.nn.Linear:
            errors.append(
                f"{name}: is a {type(module).__name__}, not a plain nn.Linear (a quantized or kept-op linear "
                "subclass takes no DTensor weight)"
            )
        elif isinstance(style, ColwiseParallel) and module.out_features % tp:
            errors.append(f"{name}: out_features {module.out_features} is not divisible by tp_size {tp}")
        elif isinstance(style, RowwiseParallel) and module.in_features % tp:
            errors.append(f"{name}: in_features {module.in_features} is not divisible by tp_size {tp}")
    errors += _check_head_plan(model, tp, ulysses)
    if errors:
        raise ValueError(
            f"tensor-parallel plan of {type(model).__name__} does not fit tp_size {tp}:\n  "
            + "\n  ".join(errors)
        )
    return plan


def _has_module(model: Any, name: str) -> bool:
    try:
        model.get_submodule(name)
        return True
    except AttributeError:
        return False


def _check_partial_grad_coverage(model: Any, styles: Any, partial_grad_params: Any) -> None:
    """Sequence parallelism: in every wrap unit (block), a parameter outside the planned modules (the TP-sharded linears and
    the all-gathered attention / FFN regions, i.e. the keys of ``styles``) runs on this rank's token shard only, so its
    gradient is a partial sum over ``tp`` and must be in ``partial_grad_params`` (summed, not averaged, by
    ``sync_tp_replicated_grads``). Raises on one that is not: a model change that adds such a parameter (an affine
    ``norm1`` / ``norm3``, a per-block modulation linear) would otherwise train with that gradient scaled by ``1 / tp``,
    silently."""
    keys = tuple(styles)
    partial = set(partial_grad_params)
    names = {id(m): n for n, m in model.named_modules()}
    uncovered = []
    for unit in model.fsdp_wrap_units():
        base = names[id(unit)]
        for pname, _ in unit.named_parameters():
            full = f"{base}.{pname}"
            if full not in partial and not any(full == k or full.startswith(k + ".") for k in keys):
                uncovered.append(full)
    if uncovered:
        raise ValueError(
            f"parallelism.tp_sequence_parallel: {type(model).__name__} has parameters in its blocks that see only this rank's "
            f"tokens and are not in its tp_sequence_plan().partial_grad_params, so their gradient would be averaged instead of "
            f"summed over the TP group (scaled by 1 / tp): {uncovered[:5]}"
        )


def apply_tp(model: Any, tp_mesh: Any, ulysses: int = 1, sequence_parallel: bool = False) -> Any:
    """Shard the planned linears over ``tp_mesh`` in place; every planned parameter must end up a DTensor. With a
    ``tp_head_plan()``: swap the QK norms to ``TpAcrossHeadsRMSNorm`` and set every attention's ``heads`` to the local
    count (the full count stays in ``attn._tp_full_heads``). ``sequence_parallel``: also apply the model's
    ``tp_sequence_plan()`` (its styles replace the ``tp_plan()`` entries of the same name; its partial-gradient
    parameters are marked for the sum rule of ``sync_tp_replicated_grads``)."""
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.parallel import parallelize_module

    from primus.backends.diffusion.diffusers.distributed.tp_norm import (
        install_tp_rms_norm,
    )
    from primus.backends.diffusion.diffusers.distributed.tp_packed import (
        install_tp_packed_row,
    )

    tp = tp_mesh.size()
    plan = check_plan(model, tp, ulysses)
    styles = dict(plan)
    sp_plan = None
    if sequence_parallel:
        sp_plan = model.tp_sequence_plan() if hasattr(model, "tp_sequence_plan") else None
        if sp_plan is None:
            raise ValueError(
                f"parallelism.tp_sequence_parallel: true is supported for Wan only (T2V and I2V; per-token TI2V timesteps "
                f"are refused): {type(model).__name__} has no tp_sequence_plan()"
            )
        absent = [n for n in sp_plan.styles if not _has_module(model, n)]
        if absent:  # parallelize_module only warns about a key it cannot resolve
            raise ValueError(
                f"the sequence-parallel plan of {type(model).__name__} names modules it does not have: {absent[:5]}"
            )
        styles.update(sp_plan.styles)
        _check_partial_grad_coverage(model, styles, sp_plan.partial_grad_params)
    parallelize_module(model, tp_mesh, styles)
    if (
        sp_plan is not None
    ):  # replicated parameters applied to this rank's tokens only: their gradients are partial sums
        for full_name in sp_plan.partial_grad_params:
            module_name, _, leaf = full_name.rpartition(".")
            module = model.get_submodule(module_name)
            module._tp_partial_grad_params = tuple(
                dict.fromkeys((*getattr(module, "_tp_partial_grad_params", ()), leaf))
            )
    head_plan = model.tp_head_plan() if hasattr(model, "tp_head_plan") else None
    if head_plan is not None:
        for name in head_plan.norms:
            install_tp_rms_norm(model.get_submodule(name), tp_mesh)
        for name in head_plan.attention:
            attn = model.get_submodule(name)
            attn._tp_full_heads = head_plan.heads
            if head_plan.rewrite_heads:  # Qwen-Image / Flux processors read the head dim, not ``attn.heads``
                attn.heads = head_plan.heads // tp
        for name in head_plan.partial_grad_norms:
            model.get_submodule(name)._tp_partial_grad_params = ("weight",)
        for name, blocks in head_plan.packed_rowwise.items():
            install_tp_packed_row(model.get_submodule(name), tp_mesh, blocks)
    missed = [
        f"{name}.{pname}"
        for name in plan
        for pname, p in model.get_submodule(name).named_parameters()
        if not isinstance(p, DTensor)
    ]
    if missed:
        raise RuntimeError(f"tensor parallelism left parameters unsharded: {missed}")
    return model


class TpBuildHook:
    name = "tensor_parallel"
    order = TP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        pmesh = get_parallel_mesh()
        return pmesh is not None and pmesh.mesh is not None and pmesh.dims.tp > 1

    def apply(self, model: Any, config: Any) -> Any:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if base is not model:
            raise ValueError("parallelism.tp_size > 1 is refused with a PEFT-wrapped model (LoRA)")
        pmesh = get_parallel_mesh()
        sp = pmesh.dims.tp_sequence_parallel
        if sp:  # the trainer refuses these at setup; a hook run without it (tests, scripts) refuses here
            validate_tp_sequence_parallel(pmesh.dims.tp, pmesh.dims.cp, type(base))
        return apply_tp(
            base, pmesh.tp_mesh, ulysses=pmesh.dims.cp // pmesh.dims.cp_ring, sequence_parallel=sp
        )


# ------------------------------------------------------------------ TP-replica consistency check
def _tp_replicated_params(model: Any, tp_dim: str = "tp") -> dict:
    """``{name: parameter}`` of the parameters every TP peer holds an identical copy of: plain tensors and DTensors
    that are not sharded over the ``tp`` mesh dimension (attention, norms, ``scale_shift_table``, the row-parallel
    bias: FSDP shards them over ``dp_shard_cp`` only, so each ``tp`` coordinate owns its own copy of the shard).
    """
    from torch.distributed.tensor import DTensor, Shard

    out = {}
    for name, p in model.named_parameters():
        name = name.replace("_checkpoint_wrapped_module.", "")
        if isinstance(p, DTensor):
            names = tuple(p.device_mesh.mesh_dim_names or ())
            if tp_dim in names and isinstance(p.placements[names.index(tp_dim)], Shard):
                continue  # sharded over tp (a _StridedShard is a Shard): genuinely different on every tp rank
        out[name] = p
    return out


def _local(t: Any) -> Any:
    return t.to_local() if hasattr(t, "to_local") else t


def _tp_replicated_locals(model: Any, tp_dim: str = "tp") -> dict:
    """``{name: local tensor}`` of ``_tp_replicated_params`` (the check reads these)."""
    return {n: _local(p.detach()) for n, p in _tp_replicated_params(model, tp_dim).items()}


def _tp_partial_names(model: Any) -> set:
    """Names of the TP-replicated parameters whose gradient is a *partial* sum over ``tp`` (``_tp_partial_grad_params`` of a
    module: per-head QK norm weights under head sharding, the packed row-parallel weight). Each peer computes the
    gradient of only its own heads, so the full gradient is the SUM over the TP group."""
    out = set()
    for mname, module in model.named_modules():
        for pname in getattr(module, "_tp_partial_grad_params", ()):
            out.add(f"{mname}.{pname}".replace("_checkpoint_wrapped_module.", "").lstrip("."))
    return out


def sync_tp_replicated_grads(model: Any, tp_group: Any, tp_dim: str = "tp", params: Any = None) -> int:
    """Combine the gradients of the TP-replicated parameters over ``tp_group`` (a collective: every rank of the
    group calls it, with the same parameters). Run it after backward and before the gradient norm and the clip.

    Two rules, per parameter. **Average** (the default): the TP peers process the same sample and hold the full
    gradient, so the values are equal in exact arithmetic and the average is the identity there; in floating point
    (flash/sdpa backward atomics, GEMM tile choice) they differ in the last bits, and FSDP reduces them over
    ``dp_shard_cp`` only, so without this the peers' Adam updates drift apart. **Sum** (``_tp_partial_names``): a
    parameter whose peers each saw only their own heads (a per-head QK norm weight, the packed ``proj_out`` weight)
    holds a *partial* gradient; the sum is the full gradient, and averaging it would silently scale it by ``1 / tp``.
    Both leave every peer with the same value and the gradient norm unchanged in accounting: it still counts each
    replicated tensor once per rank (``_group_norm_sq``). TP-sharded parameters are not touched (their gradients differ
    by construction). A DTensor gradient is combined through its local shard: the peers of a ``tp`` group hold the same
    shard index of the ``dp_shard_cp`` axis. One flat all-reduce per (dtype, rule). ``params`` is an optional precomputed
    ``_tp_replicated_params`` mapping. Returns the number of tensors combined.
    """
    import torch
    import torch.distributed as dist

    if tp_group is None:
        return 0
    reps = _tp_replicated_params(model, tp_dim) if params is None else params
    partial = _tp_partial_names(model)
    by_kind: dict = {}
    for name in sorted(reps):
        g = reps[name].grad
        if g is None:
            continue
        loc = _local(g)
        if loc.numel():
            by_kind.setdefault((loc.dtype, name in partial), []).append(loc)
    n = 0
    world = dist.get_world_size(tp_group)
    with torch.no_grad():
        for (_, is_partial), locs in by_kind.items():
            flat = torch.cat([t.reshape(-1) for t in locs])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=tp_group)
            if not is_partial:
                flat.div_(world)
            off = 0
            for t in locs:
                t.copy_(flat[off : off + t.numel()].view_as(t))
                off += t.numel()
            n += len(locs)
    return n


def tp_replica_diffs(model: Any, tp_group: Any, tp_dim: str = "tp") -> dict:
    """Per-parameter maximum absolute difference between the copies the peers of ``tp_group`` hold of every
    TP-replicated parameter (see ``_tp_replicated_locals``); 0.0 means bitwise equal. One all-reduce MAX and one MIN
    per parameter over ``tp_group`` (a collective: every rank of the group must call it). A debug/validation tool,
    not a step-path call."""
    import torch.distributed as dist

    diffs = {}
    for name, local in _tp_replicated_locals(model, tp_dim).items():
        hi = local.detach().clone()
        lo = local.detach().clone()
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=tp_group)
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=tp_group)
        diffs[name] = float((hi.float() - lo.float()).abs().max()) if hi.numel() else 0.0
    return diffs


def tp_replica_max_diff(model: Any, tp_group: Any, tp_dim: str = "tp") -> float:
    """The largest entry of :func:`tp_replica_diffs` (0.0 without TP replicas)."""
    diffs = tp_replica_diffs(model, tp_group, tp_dim)
    return max(diffs.values(), default=0.0)
