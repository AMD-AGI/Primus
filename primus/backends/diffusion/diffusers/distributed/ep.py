###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``parallelism.ep_size``: expert parallelism (EP v1) for expert-choice mixture-of-experts models, in plain torch.

Built for the diffusers Nucleus-Image MoE class (``models/nucleus_image``); another model joins by declaring
``Capabilities(ep=True)`` and ``ep_plan()`` (its MoE layers, each with ``.experts`` and ``.gate``).

**Why one equal-split all-to-all is enough.** Expert-choice routing gives every expert exactly ``B * capacity`` tokens (the
layer's ``num_tokens_per_expert`` is constant), laid out expert-major. EP therefore does not change the routing (it is
computed on each rank's own tokens with a replicated router); it only moves where the expert matmuls run. The experts'
forward is replaced, not the model's: ``PrimusEpExperts`` (a class swap in place, same parameters and names) sends the
tokens of expert ``e`` to the EP rank that owns it with ``all_to_all_single`` (no split sizes, no host sync), runs a batched
matmul over the local experts (``torch.bmm``: every local expert has the same count), and sends the results back. The
backward of an equal-split all-to-all is the same all-to-all, so the autograd function is 12 lines.

**Placement.** Contiguous: EP rank ``r`` of ``ep`` owns experts ``[r*E/ep, (r+1)*E/ep)`` (``E % ep == 0``). The packed weights
``gate_up_proj`` / ``down_proj`` become DTensors ``Shard(0)`` on the ``ep`` axis; FSDP2 shards them again over ``ep_shard``
(dimension 1, so ``ep_shard`` may exceed the experts per rank). The router, shared expert, attention and embedders stay
replicated and are sharded as dense parameters over the whole data-parallel group.

**Mesh.** EP re-uses the data-parallel ranks (AutoModel ``_create_moe_mesh``): ``ep_shard = dp / ep``; a 2-D mesh
``(ep_shard, ep)`` with ``ep`` innermost (``distributed/mesh.py``; ``ep_shard`` and ``ep`` are slices of one mesh, which
FSDP2 needs to concatenate the placements). The EP ranks of a group read **different samples** (they are data-parallel
ranks), which is what makes the dispatch uniform.

**Gradients.** An expert's weight gradient on EP rank ``g`` is the sum over the ``ep`` ranks' contributions (the backward
all-to-all returns token gradients to their source ranks), each the gradient of that rank's own per-sample mean loss. FSDP2
then reduces over ``ep_shard``. To end with the mean over all ``dp`` samples, the expert unit divides by ``dp``, not by
``ep_shard`` (``set_gradient_divide_factor(dp)``). On gloo (CPU tests) FSDP2's ``PREMUL_SUM`` reduce is not available, so
the hook switches the unit to a plain sum (``set_force_sum_reduction_for_comms``) when its group's backend is gloo and the group
has more than one rank (a size-1 group needs no switch, and torch 2.14 would divide twice with it); on RCCL
the shipped ``PREMUL_SUM`` path runs (experimental: this path has not been validated on a GPU).

**Router in fp32 (independent of ``ep_size``).** diffusers computes the router ``Linear`` in the compute dtype and only the
softmax in fp32; top-k boundaries flip on bf16 logits (and the scores handed to top-k are cast back to bf16). ``router_dtype:
float32`` (default) computes the logits in fp32 and keeps the scores in fp32 (``Fp32Linear``, the same parameter object). It
applies to **every** model that declares an ``ep_plan()``, including ``ep_size: 1`` (``Fp32RouterBuildHook``, order 274), so the
routing of an EP1 run and an EP>1 run is the same by construction; ``router_dtype: model`` keeps the stock router everywhere.
The fp32 router needs the gate weight gathered in fp32, so ``bf16_all_gather`` (``blocks`` / ``true``) is refused with it
(``validate_router``, at setup, for any ``ep_size``) and the performance policy pins it off (``Facts.moe_router``). With
``router_dtype: model`` and a ``bf16_all_gather`` policy the experts are gathered in bf16 (``param_dtype``): allowed, not
validated.

**Output dtype (Nucleus-Image, both routers).** Under GPU (CUDA or ROCm) bf16 autocast the block's pre-MLP ``LayerNorm`` runs in fp32,
so the MoE layer is called with fp32 inputs and the stock layer returns fp32, which turns the residual stream of a MoE block (and its
gradient) fp32 from the first MoE block on; the dense FFN ends in a ``Linear`` and returns bf16. ``output_dtype: stock`` (default) keeps that
behaviour. ``output_dtype: compute`` rounds the layer's output once to the autocast compute dtype before the residual add, as a dense FFN's
output is, so the stream, its gradient and a pipeline stage's activation sends stay bf16 (``models/nucleus_image/moe_dtype.py``). It changes
the numerics of a GPU bf16-autocast run at bf16 rounding level (not a bit-identical change), and it is the identity without
autocast and on CPU.

**Memory at init.** Under EP the model is built with only the local expert slice: the experts are constructed on the
meta device and replaced by real ``[E/ep, ...]`` tensors (``local_experts`` context, ``models/nucleus_image``), so a rank never
holds the full expert set; the dense parameters are built normally (and still in full on every rank before FSDP2 shards them).
The expert init draws each global expert from its own generator seeded by ``(seed, layer, weight, global expert index)``
(``init_experts_by_global_index``), so a rank's slice equals the same rows of the full-model init (EP1 uses the same function)
and the dense parameters see the same RNG stream with or without the experts. **The expert init values for a given seed come from these per-expert generators, not from the global RNG stream, so a stored
expert-init baseline made with another construction is not comparable.** A diffusers safetensors checkpoint is read with
``safe_open(...).get_slice(key)[lo:hi]`` for the expert tensors (only the local rows leave the disk); keys and the exported full
tensors are unchanged (the parameters are DTensors with the global shape; export gathers them as before). A pretrained path
that is not a local safetensors directory (hub id, ``.bin``) falls back to the full build and ``apply_ep`` slices it as before.
``apply_ep`` accepts both a full ``[E, ...]`` parameter (``distribute_tensor``) and a local ``[E/ep, ...]`` one
(``DTensor.from_local``, checked against the slice it was built for).

**Shape drift.** The first expert call of every layer agrees on the row count over the EP group (one ``all_reduce``). A later
change of the local batch shape raises on the rank that sees it, **before** its all-to-all, but its peers then wait in the
collective: ``primus_diffusion_resilience.collective_timeout_s`` is the backstop (an RCCL size mismatch would otherwise hang or
corrupt memory). Setup refuses what it can see (``drop_last: false``, a multi-shape index).

**Perf comparison.** By default EP1 runs the diffusers per-expert loop (a ``.tolist()`` host sync per MoE layer); EP>1 runs ``bmm``.
Step-time differences between an EP1 and an EP>1 run are therefore not pure all-to-all cost. **EP1 bmm (opt-in):**
``primus_diffusion_moe.expert_backend: bmm`` set explicitly at ``ep_size`` 1 swaps the experts to ``PrimusBmmExperts`` (one ``torch.bmm`` over
all experts, no host sync, no kernel in Primus; CPU equivalence with the diffusers loop is tested, GPU speed is not measured). It is not the default
because it changes the EP1 arithmetic order of the Nucleus-Image default path without GPU evidence; with it on both runs an EP1 vs EPn
comparison is like for like.

Under ``ep_size > 1`` the objective must be ``flow_matching`` (an allowlist: a future RL or sampling objective is refused until
it is validated; ``dpo`` needs several forwards before one backward).

Order: attention 100 < quantization 200 < LoRA 250 < context parallelism 260 < **EP 275** < activation
checkpointing 300 < **expert FSDP 390** < FSDP 400. ``EpBuildHook`` distributes the experts and swaps the classes; the expert
FSDP hook wraps each experts module as its own FSDP unit over ``ep_shard`` before the block units and the root are wrapped
(FSDP2 leaves already wrapped children out of the parent's group).

Refusals (``validate_ep``, at setup, one test each): a model without ``Capabilities.ep`` (the registry), context
parallelism (expert-choice only), HSDP (``dp_replicate > 1``), ``ddp`` / ``zero1`` sharding, quantization, LoRA, any objective but ``flow_matching``,
in-loop validation sampling (sampling runs the whole model on one rank, and the experts need every EP
rank), ``keep_*`` selective AC, ``optimizer.impl: fused`` (DTensor parameters),
an explicit folded clip, ``drop_last: false`` and a data index with several latent shapes (the equal-split contract: every EP
rank runs the same local batch shape; a first-call check agrees on it as the belt), ``expert_backend`` other than ``bmm`` with expert-choice routing.
Var-len packing changes the token count per step and breaks the equal split, so it must not be combined with EP.
``validate_router`` (any ``ep_size``): ``bf16_all_gather`` with the fp32 router.
At build time: ``num_experts`` not divisible by ``ep_size``, ``use_grouped_mm: true`` in the model config, a model without
an ``ep_plan()``.

**EP x CP.** The expert mesh is carved from the data-parallel **and context-parallel** ranks (layout table and gradient rules in
``distributed/mesh.py``): ``ep_size`` may exceed ``dp_shard`` when CP ranks are folded in, and EP groups may mix samples and sequence shards.
It is allowed for ``router: token_choice`` only (every token is routed on its own, so each rank routes its local sequence shard);
expert-choice x CP stays refused. ``ep_size`` must divide ``world`` (= dp x cp). The expert FSDP divide factor is
``dp_size`` in every layout (the sum over ep and ep_shard is the sum over every rank's tokens; a rank's loss already carries the
``1 / (full sequence)`` weight, see the mesh docstring).

**Token-choice routing (opt-in).** ``primus_diffusion_moe.router: token_choice`` (default ``expert_choice``) selects the generic
token-choice mode of ``ep_token_choice.py`` (router, aux loss, aux-loss-free bias, variable-split all-to-all, per-expert loop). It needs
a model that declares ``Capabilities(ep_routers=("token_choice",))`` (the registry refuses it for an expert-choice-only model, at any
``ep_size``). All refusals above apply to it unchanged. ``aux_loss_coeff`` / ``bias_update_factor`` / ``expert_backend: loop`` are
refused with ``router: expert_choice``; ``expert_backend`` defaults to ``loop`` with it and ``bmm`` is refused. Its one host sync (the
per-layer counts) is confined to that mode. At ``ep_size`` 1 ``validate_token_choice`` refuses what is not validated (non-flow_matching
objectives, selective AC) and the perf policy pins sync-free / the folded clip off (``Facts.token_choice``) and compile off, except that
compile is on by default under pipeline parallelism with ``1f1b`` or ``dualpipev`` with ``defer_wgrad`` (without activation checkpointing), and
without pipeline parallelism only at ``ep_size`` 4 with ``expert_backend: grouped_mm`` (see "Compile").
**Notes:** the local safetensors fast path bypasses diffusers' key conversions and ``_keep_in_fp32_modules`` (strict
key / shape check), and ``local_experts`` patches ``SwiGLUExperts.__init__`` class-wide (not thread-safe); the AC recompute of a token-choice
block re-issues its count all-to-all and ``.tolist()`` (correct, symmetric; replaying the split lists is a possible optimisation, needs a
GPU collective count).

**Compile.** An explicit ``primus_diffusion_compile.enable: true`` is accepted (the performance policy turns it on by default under pipeline
parallelism for token choice with ``1f1b`` or ``dualpipev`` with ``defer_wgrad``, and without pipeline parallelism for what a step-time check timed:
token choice with ``expert_backend: grouped_mm`` at ``ep_size`` 4 and expert choice with the model's own experts at ``ep_size`` 1, with no activation
checkpointing and ``fullgraph`` unset or false; other runs stay opt-in). Each MoE layer of the model's ``ep_plan()`` runs eagerly behind one deliberate graph break (``compile/hook.py``: ``run_eagerly``): its
dispatch reads the expert token counts on the host, which a graph must not see; the blocks compile with ``fullgraph: false`` and an explicit
``fullgraph: true`` is refused at setup. The all-to-alls, the hook points of the threaded DualPipeV overlap and the deferred expert weight gradient all
sit inside the eager layer.

**Grouped GEMM experts.** ``primus_diffusion_moe.expert_backend: grouped_mm`` (token-choice only, any ``ep_size`` including 1) runs the
expert GEMMs through Primus-Turbo's public ``grouped_gemm`` (``ep_token_choice.experts_grouped_mm``). ``validate_expert_backend`` refuses it at
setup when Turbo is not importable. Expert-choice keeps ``bmm`` (equal counts per expert; the option is refused with it). FP8 / MXFP8 expert
weights stay a later step. No kernel lives in Primus.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.pp_overlap import (
    COORDINATOR,
    sync_hook,
)
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

_LOG = logging.getLogger(__name__)

EP_HOOK_ORDER = 275
EP_FSDP_HOOK_ORDER = 390
SECTION = "primus_diffusion_moe"
options.declare(
    SECTION,
    "router_dtype",  # "float32" (default: router logits in fp32) | "model" (the stock behaviour: compute dtype)
    "expert_backend",  # "bmm" (default for expert-choice) | "loop" (default for token-choice) | "grouped_mm" (Turbo grouped_gemm; token-choice)
    "router",  # "expert_choice" (default: Nucleus-Image) | "token_choice" (ep_token_choice.py, opt-in)
    "aux_loss_coeff",  # token_choice: load-balancing loss coefficient (0 = off)
    "bias_update_factor",  # token_choice: aux-loss-free selection-bias step (0 = off)
    "metrics",  # token_choice: load-balance metrics "off" (default) | "brief" | "detailed" (ep_token_choice.py)
    "metrics_interval",  # token_choice: report the load-balance metrics every N steps (default 1)
    "top_k",  # token_choice, layer swap (Nucleus-Image): experts per token (default: the DeepSeek-V3 preset, 8)
    "shared_expert",  # token_choice, layer swap (Nucleus-Image): keep the shared expert (default true)
    "output_dtype",  # Nucleus-Image: "stock" (default: the MoE layer returns what the stock layer returns) | "compute" (see below)
)

ROUTER_DTYPES = ("float32", "model")
OUTPUT_DTYPES = ("stock", "compute")
EXPERT_BACKENDS = ("bmm", "loop", "grouped_mm")
ROUTERS = ("expert_choice", "token_choice")
MOE_METRICS = ("off", "brief", "detailed")


def ep_degree(parallelism: Mapping[str, Any]) -> int:
    value = parallelism.get("ep_size", 1)
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"parallelism.ep_size must be an integer >= 1 (1 = no expert parallelism), got {value!r}"
        )
    if value < 1:
        raise ValueError(f"parallelism.ep_size must be >= 1 (1 = no expert parallelism), got {value!r}")
    return value


@dataclass(frozen=True)
class EpConfig:
    router_dtype: str = "float32"
    expert_backend: str = "bmm"
    router: str = "expert_choice"
    aux_loss_coeff: float = 0.0
    bias_update_factor: float = 0.0
    metrics: str = "off"
    metrics_interval: int = 1
    top_k: Optional[int] = None  #: ``None`` = the model's token-choice preset (``to_token_choice``)
    shared_expert: bool = True
    output_dtype: str = "stock"  #: Nucleus-Image MoE layer output: ``stock`` | ``compute`` (``moe_dtype.py``)

    @classmethod
    def from_options(cls) -> "EpConfig":
        router = options.string(f"{SECTION}.router_dtype", "float32").lower()
        if router not in ROUTER_DTYPES:
            raise ValueError(f"{SECTION}.router_dtype must be one of {ROUTER_DTYPES}, got {router!r}")
        backend = options.string(f"{SECTION}.expert_backend", "bmm").lower()
        if backend not in EXPERT_BACKENDS:
            raise ValueError(f"{SECTION}.expert_backend must be one of {EXPERT_BACKENDS}, got {backend!r}")
        kind = options.string(f"{SECTION}.router", "expert_choice").lower()
        if kind not in ROUTERS:
            raise ValueError(f"{SECTION}.router must be one of {ROUTERS}, got {kind!r}")
        if kind == "token_choice":
            if not options.explicit(f"{SECTION}.expert_backend"):
                backend = "loop"  # the token-choice default: bmm is the expert-choice backend (equal counts per expert)
            elif backend == "bmm":
                raise ValueError(
                    f"{SECTION}.expert_backend: bmm is the expert-choice backend; with {SECTION}.router: token_choice use "
                    "loop (default) or grouped_mm"
                )
        aux = float(options.number(f"{SECTION}.aux_loss_coeff", 0.0) or 0.0)
        bias = float(options.number(f"{SECTION}.bias_update_factor", 0.0) or 0.0)
        if aux < 0 or bias < 0:
            raise ValueError(f"{SECTION}.aux_loss_coeff and {SECTION}.bias_update_factor must be >= 0")
        if kind == "expert_choice" and (aux > 0 or bias > 0 or backend != "bmm"):
            raise ValueError(
                f"{SECTION}.aux_loss_coeff / bias_update_factor / expert_backend: {backend} need {SECTION}.router: "
                "token_choice (expert-choice routing has no auxiliary loss, no selection bias and runs bmm)"
            )
        metrics = options.string(f"{SECTION}.metrics", "off").lower()
        if metrics not in MOE_METRICS:
            raise ValueError(f"{SECTION}.metrics must be one of {MOE_METRICS}, got {metrics!r}")
        interval = options.integer(f"{SECTION}.metrics_interval", 1)
        if interval < 1:
            raise ValueError(f"{SECTION}.metrics_interval must be >= 1, got {interval}")
        if kind == "expert_choice" and metrics != "off":
            raise ValueError(
                f"{SECTION}.metrics: {metrics} needs {SECTION}.router: token_choice (the load-balance metrics are those of "
                "the token-choice router; expert-choice loads are constant by construction)"
            )
        top_k = options.integer(f"{SECTION}.top_k", None)
        if top_k is not None and top_k < 1:
            raise ValueError(f"{SECTION}.top_k must be >= 1, got {top_k}")
        shared = options.flag(f"{SECTION}.shared_expert", True)
        if kind == "expert_choice" and (top_k is not None or options.explicit(f"{SECTION}.shared_expert")):
            raise ValueError(
                f"{SECTION}.top_k / shared_expert need {SECTION}.router: token_choice (they configure the token-choice layer "
                "swap; expert-choice routing keeps the model's own layer)"
            )
        output = options.string(f"{SECTION}.output_dtype", "stock").lower()
        if output not in OUTPUT_DTYPES:
            raise ValueError(f"{SECTION}.output_dtype must be one of {OUTPUT_DTYPES}, got {output!r}")
        return cls(router, backend, kind, aux, bias, metrics, interval, top_k, shared, output)


# --------------------------------------------------------------------------------------------- refusals


def _refuse_expert_choice_with_cp(subject: str, cp: int, router: str) -> None:
    raise ValueError(
        f"{subject} is refused with context parallelism (parallelism.sp_size {cp}) and primus_diffusion_moe.router: "
        f"{router}: expert-choice routing picks the top tokens over a sample's whole sequence; a sequence shard would "
        "change which tokens an expert takes (token_choice routes every token on its own and is allowed with CP)"
    )


def validate_ep(
    ep: int,
    sharding: str,
    dp_replicate: int,
    cp: int,
    lora: bool,
    quantized: bool,
    objective: str = "flow_matching",
    optimizer_impl: str = "",
    world_size: Optional[int] = None,
    tp: int = 1,
    pp: int = 1,
    moe: bool = False,
) -> None:
    """The refusals of the module docstring, at setup. Does nothing for ``ep == 1``, except that the expert-choice router with
    context parallelism is refused at any ``ep`` for a model with MoE layers (``moe``: the model declares
    ``Capabilities.ep``; ``ep > 1`` implies it). (The capability check is the registry's: ``Capabilities.ep``.) ``world_size`` is the **fold size**, the number of ranks the expert mesh is carved from in one pipeline
    stage and tensor-parallel coordinate: ``dp_replicate x dp_shard x cp = world / (pp x tp)`` (the whole world when
    ``pp = tp = 1``). When known and > 1 (a one-process setup is checked when the mesh is built) it checks that ``ep`` divides
    it; ``ParallelDims`` checks it again when the mesh is built. ``tp`` and ``pp`` are the tensor- and pipeline-parallel degrees.
    """
    if pp > 1 and EpConfig.from_options().router == "token_choice":
        # The token-choice x PP combination is allowed: the gate statistics are stage-local and reduced over the stage's
        # data-parallel x context-parallel group, and the aux-loss scale is the pipeline engine's per-micro-batch factor
        # (``DiffusersEngine.aux_loss_scale``). What stays refused: the per-layer metric keys are numbered inside a stage and
        # would collide across stages.
        if EpConfig.from_options().metrics == "detailed":
            raise ValueError(
                f"{SECTION}.metrics: detailed is refused with pipeline parallelism (parallelism.pp_size {pp}): the per-layer "
                "keys are numbered inside a stage and would collide across stages (use brief: the values are folded over "
                "the pipeline group)"
            )
    if lora and EpConfig.from_options().router == "token_choice":
        raise ValueError(
            f"{SECTION}.router: token_choice is refused with LoRA (primus_diffusion_lora.rank > 0): the layer swap replaces the router and "
            "the experts' class under the adapters; not validated"
        )
    if ep <= 1:
        if moe and cp > 1 and EpConfig.from_options().router != "token_choice":
            _refuse_expert_choice_with_cp("a model with MoE layers", cp, EpConfig.from_options().router)
        if EpConfig.from_options().router == "token_choice":
            validate_token_choice(objective)
        return
    where = f"parallelism.ep_size: {ep}"
    router = EpConfig.from_options().router  # a bad primus_diffusion_moe value fails here
    if cp > 1 and router != "token_choice":
        _refuse_expert_choice_with_cp(where, cp, router)
    if world_size is not None and world_size > 1 and world_size % ep:
        raise ValueError(
            f"{where} must divide the folded rank count dp_replicate x dp_shard x cp = {world_size} (the expert-parallel "
            "group is carved from the data-parallel and context-parallel ranks of each pipeline stage)"
        )
    if tp > 1:
        raise ValueError(
            f"{where} is refused with tensor parallelism (parallelism.tp_size {tp}): the experts would run on every "
            "tensor-parallel rank, and no expert-parallel model has a tensor-parallel plan (see expert_parallel.md)"
        )
    if dp_replicate > 1:
        raise ValueError(
            f"{where} is refused with HSDP (parallelism.dp_replicate {dp_replicate}): the expert mesh covers the "
            "data-parallel ranks as (ep_shard, ep) and has no replicate axis in v1"
        )
    if sharding in ("ddp", "zero1"):
        raise ValueError(
            f"{where} is refused with primus_diffusion_parallel.sharding: {sharding}: the expert weights are DTensors "
            "(use zero2 / zero3)"
        )
    if quantized:
        raise ValueError(
            f"{where} is refused with a low-precision linear or attention backend (primus_diffusion_precision / "
            "primus_diffusion_attention.backend: fp8): the 3-D expert weights are not touched by the linear swap and the "
            "combination is not validated"
        )
    if lora:
        raise ValueError(f"{where} is refused with LoRA (primus_diffusion_lora.rank > 0): not validated")
    if objective != "flow_matching":
        raise ValueError(
            f"{where} is refused with the {objective!r} objective: only flow_matching is validated with the expert "
            "all-to-all (dpo runs several forwards before one backward; others are not validated)"
        )
    if (options.integer("primus_diffusion_validation.every_n_steps", 0) or 0) > 0:
        raise ValueError(
            f"{where} is refused with in-loop validation sampling (primus_diffusion_validation.every_n_steps): "
            "sampling runs the whole model on one rank, and every expert-parallel rank must take part in the all-to-all"
        )
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    keep_attention, keep_ffn_up = selective_ac.keep_options()
    if keep_attention or keep_ffn_up:
        raise ValueError(
            f"{where} is refused with keep_self_attention_outputs / keep_ffn_up_outputs: the selective-AC rule is not "
            "validated with the expert all-to-all (plain activation checkpointing is allowed)"
        )
    if optimizer_impl == "fused":
        raise ValueError(
            f"{where} is refused with optimizer.impl: fused: the parameters are DTensors on two meshes (use auto or "
            "local_shard)"
        )
    from primus.backends.diffusion.diffusers.perf import policy as perf_policy

    if options.explicit(perf_policy.K_FOLD) and options.flag(perf_policy.K_FOLD):
        raise ValueError(
            f"{where} is refused with {perf_policy.K_FOLD}: true: the folded clip is not validated with the expert "
            "parameters on a second mesh (the clip runs explicitly with the global norm)"
        )
    from primus.backends.diffusion.diffusers.data.config import DataConfig

    if not DataConfig.from_options().drop_last:
        raise ValueError(
            f"{where} is refused with primus_diffusion_data.drop_last: false: a short last batch breaks the equal-split "
            "all-to-all (every expert-parallel rank must run the same local batch shape)"
        )


def validate_token_choice(objective: str = "flow_matching") -> None:
    """The refusals of ``primus_diffusion_moe.router: token_choice`` that do not depend on ``ep_size`` (``validate_ep`` covers the rest at
    ``ep_size > 1``; it calls nothing here). Token-choice at ``ep_size`` 1 has the same data-dependent dispatch (a ``.tolist()`` per layer
    for the ``loop`` backend), the router replay under activation checkpointing and the ``_current_graph_task_id`` recompute detection,
    none of which is validated with a multi-forward objective or selective AC (the sync-free loop is refused by the perf
    policy: ``perf.policy.Facts.token_choice``)."""
    where = f"{SECTION}.router: token_choice"
    if objective != "flow_matching":
        raise ValueError(
            f"{where} is refused with the {objective!r} objective: only flow_matching (one forward per backward) is validated"
        )
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    keep_attention, keep_ffn_up = selective_ac.keep_options()
    if keep_attention or keep_ffn_up:
        raise ValueError(
            f"{where} is refused with keep_self_attention_outputs / keep_ffn_up_outputs: the router's saved top-k and the "
            "selective-AC policy are not combined (plain activation checkpointing is allowed)"
        )


def validate_expert_backend() -> None:
    """``expert_backend: grouped_mm`` needs Primus-Turbo's ``grouped_gemm`` (any ``ep_size``); refused at setup without it."""
    if EpConfig.from_options().expert_backend == "grouped_mm":
        from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
            require_grouped_mm,
        )

        require_grouped_mm()


def validate_router(has_router: bool) -> None:
    """The fp32 router (any ``ep_size``, for a model with an ``ep_plan()``) needs the gate weight gathered in fp32: refuse
    ``bf16_all_gather`` with it. ``router_dtype`` does not apply to token-choice gates, which compute their own fp32 logits
    (``apply_fp32_router`` leaves them alone), so ``router: token_choice`` is not refused here."""
    if not has_router or EpConfig.from_options().router_dtype != "float32":
        return
    if EpConfig.from_options().router == "token_choice":
        return
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        bf16_gather_mode_from_options,
    )

    mode = bf16_gather_mode_from_options()
    if mode != "off":
        raise ValueError(
            f"{SECTION}.router_dtype: float32 is refused with primus_diffusion_parallel.bf16_all_gather ({mode}): the "
            "router weight would be gathered in bf16, so the fp32 router would use bf16-rounded weights (turn "
            f"bf16_all_gather off, or set {SECTION}.router_dtype: model)"
        )


def check_single_shape(source: Any) -> None:
    """Refuse, at setup and on every rank alike, a data source that lists more than one latent shape: every
    expert-parallel rank must run the same local batch shape (the equal-split all-to-all). The shapes are the batch plan's
    (``source.plan.shapes``, one entry per non-empty bucket) or, without a plan, the index's shape table. Sources with
    neither (synthetic, callables) are covered by the first-call check in ``PrimusEpExperts``."""
    listed = getattr(getattr(source, "plan", None), "shapes", None)
    if listed is None:
        listed = getattr(getattr(source, "index", None), "table", None)
    shapes = sorted({tuple(s) for s in listed}) if listed else []
    if len(shapes) > 1:
        raise ValueError(
            f"parallelism.ep_size > 1 needs exactly one latent shape per run (every expert-parallel rank runs the same "
            f"local batch shape), but the data source lists {len(shapes)}: {shapes[:4]}{' ...' if len(shapes) > 4 else ''}"
            "; use a dataset (or a directory subset) with a single height x width"
        )


# --------------------------------------------------------------------------------------------- dispatch


class _EqualSplitAllToAll(torch.autograd.Function):
    """``all_to_all_single`` with equal splits along dim 0. Its backward is the same all-to-all (the transpose of an
    equal-split exchange is itself)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: Any, out_shape: Any) -> torch.Tensor:
        ctx.group, ctx.in_shape = group, tuple(x.shape)
        x = x.contiguous()
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        dist.all_to_all_single(out, x, group=group)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        grad = grad.contiguous()
        out = torch.empty(ctx.in_shape, dtype=grad.dtype, device=grad.device)
        dist.all_to_all_single(out, grad, group=ctx.group)
        return out, None, None


class _OverlappedEqualSplitAllToAll(torch.autograd.Function):
    """:class:`_EqualSplitAllToAll` issued with ``async_op=True`` (the threaded DualPipeV overlap, ``pp_overlap``): the collective is
    recorded with ``COORDINATOR.submit`` and the next ``sync_hook`` of the thread waits for it, in the forward and in the backward
    alike; it is issued inside ``COORDINATOR.issue_scope`` (on an accelerator a stream of its own that waits for the point before the
    hook's barrier only, with the copy and the output buffer). Only a call that is followed by a hook may select it
    (``all_to_all(..., overlapped=True)``)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: Any, out_shape: Any) -> torch.Tensor:
        ctx.group, ctx.in_shape = group, tuple(x.shape)
        with COORDINATOR.issue_scope(x.device) as scope:  # the copy, the buffer and the issue: see pp_overlap
            x = scope.contiguous(x)
            out = scope.empty(out_shape, x)
            work = dist.all_to_all_single(out, x, group=group, async_op=True)
        COORDINATOR.submit(work, x, out)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        with COORDINATOR.issue_scope(grad.device) as scope:
            grad = scope.contiguous(grad)
            out = scope.empty(ctx.in_shape, grad)
            work = dist.all_to_all_single(out, grad, group=ctx.group, async_op=True)
        COORDINATOR.submit(work, grad, out)
        return out, None, None


def all_to_all(x: torch.Tensor, group: Any, out_shape: Any = None, overlapped: bool = False) -> torch.Tensor:
    """Equal-split all-to-all along dim 0. ``out_shape`` (same element count; default ``x.shape``) lets the caller receive
    straight into the shape it needs, so the result is the autograd function's own output and not a view of it (FSDP2 warns
    about a wrapped module that returns a view). ``overlapped=True`` (a caller whose result is next met by a ``sync_hook``) makes
    the exchange asynchronous while the threaded DualPipeV overlap is installed; otherwise, and always by default, it is the
    synchronous exchange."""
    shape = tuple(x.shape) if out_shape is None else tuple(out_shape)
    if overlapped and COORDINATOR.installed:
        return _OverlappedEqualSplitAllToAll.apply(x, group, shape)
    return _EqualSplitAllToAll.apply(x, group, shape)


class PrimusEpExperts(nn.Module):
    """``SwiGLUExperts`` with the experts spread over an expert-parallel group (a class swap in place: same parameters, same
    names, same checkpoint keys). ``forward(x, num_tokens_per_expert)`` is the call diffusers' ``NucleusMoELayer`` makes;
    ``x`` is ``[E * n, H]`` expert-major with ``n`` tokens per expert (expert-choice routing)."""

    # set by ``apply_ep``: ``_ep_group``, ``_ep_size``, ``_shape_agreed``, ``_agreed_rows``

    #: the dispatch and the combine are bracketed with ``pp_overlap.sync_hook`` (the threaded DualPipeV overlap meets here; identity
    #: otherwise); under that overlap the two all-to-alls are asynchronous and waited for by the next hook
    overlap_hooks = True

    def forward(self, x: torch.Tensor, num_tokens_per_expert: torch.Tensor) -> torch.Tensor:
        ep, experts = self._ep_size, self.num_experts
        local = experts // ep
        if x.shape[0] % experts:
            raise ValueError(
                f"expert parallelism needs expert-major input with equal tokens per expert, got {x.shape[0]} rows for "
                f"{experts} experts"
            )
        if not self._shape_agreed:
            self._agree_on_shape(x.shape[0], x.device)
        elif x.shape[0] != self._agreed_rows:
            raise ValueError(
                f"expert parallelism: the local batch shape changed after the first call ({x.shape[0]} rows, agreed "
                f"{self._agreed_rows}): every expert-parallel rank must keep one shape (the peers wait in the all-to-all "
                "until primus_diffusion_resilience.collective_timeout_s)"
            )
        n, hidden = x.shape[0] // experts, x.shape[-1]
        # chunk g of the send buffer: the experts of EP rank g (expert-major layout)
        send = sync_hook(x.reshape(ep, local, n, hidden), "A")  # overlap hook points A..D: see pp_overlap
        recv = sync_hook(
            all_to_all(send, self._ep_group, overlapped=True), "B"
        )  # [source, local experts, n, H]
        batch = recv.permute(1, 0, 2, 3).reshape(local, ep * n, hidden)
        w_up, w_down = self.gate_up_proj.to_local(), self.down_proj.to_local()
        gate_up = torch.bmm(batch, w_up)
        gate, up = gate_up.chunk(2, dim=-1)
        out = torch.bmm(F.silu(gate) * up, w_down)
        back = out.reshape(local, ep, n, hidden).permute(1, 0, 2, 3)
        # [owner, local experts, n, H] = experts in global order, received flat as [E * n, H] (not a view)
        result = sync_hook(
            all_to_all(sync_hook(back, "C"), self._ep_group, (experts * n, hidden), overlapped=True), "D"
        )
        return result.type_as(x)

    def _agree_on_shape(self, rows: int, device: Any) -> None:
        """The first call: every rank of the group must hold the same row count (the equal-split contract). A mismatch
        raises on every rank alike; a later change of shape is not caught here (setup refuses what it can see).
        """
        bounds = torch.tensor([rows, -rows], dtype=torch.int64, device=device)
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=self._ep_group)
        hi, lo = int(bounds[0]), -int(bounds[1])
        if hi != lo:
            raise ValueError(
                f"expert parallelism needs the same local batch shape on every expert-parallel rank: row counts between "
                f"{lo} and {hi} (set one latent shape per run and drop_last: true)"
            )
        self._shape_agreed = True
        self._agreed_rows = rows


class PrimusBmmExperts(nn.Module):
    """``SwiGLUExperts`` at ``ep_size`` 1 with one batched matmul over all experts (a class swap in place: same parameters, names and
    keys): expert-choice routing hands every expert the same number of rows, so ``bmm`` replaces the diffusers per-expert loop and its
    ``.tolist()`` host sync per MoE layer. Same arithmetic as ``PrimusEpExperts`` without the all-to-all; plain ``torch.bmm``, no
    kernel in Primus. Opt-in (``primus_diffusion_moe.expert_backend: bmm`` set explicitly with expert-choice routing, ``ep_size`` 1).
    """

    def forward(self, x: torch.Tensor, num_tokens_per_expert: torch.Tensor) -> torch.Tensor:
        experts = self.num_experts
        if x.shape[0] % experts:
            raise ValueError(
                f"expert_backend: bmm needs expert-major input with equal tokens per expert, got {x.shape[0]} rows for "
                f"{experts} experts"
            )
        up, down = self.gate_up_proj, self.down_proj
        up = up.to_local() if hasattr(up, "to_local") else up
        down = down.to_local() if hasattr(down, "to_local") else down
        batch = x.reshape(experts, x.shape[0] // experts, x.shape[-1])
        gate, upv = torch.bmm(batch, up).chunk(2, dim=-1)
        out = torch.bmm(F.silu(gate) * upv, down)
        return out.reshape(x.shape[0], x.shape[-1]).type_as(x)


def apply_bmm_experts(model: Any) -> Any:
    """Swap the experts of every ``ep_plan()`` layer to ``PrimusBmmExperts`` (``ep_size`` 1)."""
    for layer in moe_layers(model, 1):
        layer.experts.__class__ = PrimusBmmExperts
    return model


class Fp32Linear(nn.Linear):
    """The router ``Linear`` with the logits computed in fp32 (the same parameter object; a class swap in place)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.float(), self.weight.float())


def moe_layers(model: Any, ep: int) -> List[Any]:
    """The model's ``ep_plan()`` checked against ``ep``: every layer has packed experts, divisible by ``ep``."""
    plan = model.ep_plan()
    if not plan:
        raise ValueError(
            f"{type(model).__name__} has no ep_plan(): it cannot run with parallelism.ep_size > 1"
        )
    layers = list(plan)
    for layer in layers:
        experts = layer.experts
        count = experts.num_experts
        if count % ep:
            raise ValueError(
                f"{type(model).__name__}: num_experts {count} is not divisible by parallelism.ep_size {ep} "
                "(contiguous expert placement)"
            )
        if getattr(experts, "use_grouped_mm", False):
            raise ValueError(
                "model config use_grouped_mm: true is refused with expert parallelism: the expert forward is replaced "
                "by the batched matmul and would silently ignore it (set use_grouped_mm: false)"
            )
    return layers


def expert_seed(seed: int, layer: int, weight: str, expert: int) -> int:
    """Seed of one global expert's weight: a hash of ``(seed, layer, weight, global expert index)``, so the value does not
    depend on the EP degree or on which rank builds it."""
    digest = hashlib.blake2b(f"{int(seed)}:{layer}:{weight}:{expert}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 1  # < 2**63


def init_experts_by_global_index(
    layers: List[Any], seed: int, std: float, names: tuple = ("gate_up_proj", "down_proj")
) -> None:
    """Draw every held expert of ``layers`` (``ep_plan()`` order) from ``N(0, std)``, one generator per **global** expert.
    A layer built with the local slice (``experts._local_slice == (ep_rank, ep)``, parameters ``[E/ep, ...]``) holds the global
    experts ``[rank * E/ep, ...)``; a full layer holds all of them. Both give the same values for the same global expert.
    """
    with torch.no_grad():
        for li, layer in enumerate(layers):
            experts = layer.experts
            rank = getattr(experts, "_local_slice", (0, 1))[0]
            for name in names:
                param = getattr(experts, name)
                start = rank * param.shape[0]
                for i in range(param.shape[0]):
                    gen = torch.Generator().manual_seed(expert_seed(seed, li, name, start + i))
                    tmp = torch.empty(param.shape[1:], dtype=torch.float32)
                    tmp.normal_(0.0, std, generator=gen)
                    param[i].copy_(tmp)


def _to_mesh_device(param: Any, ep_axis: Any) -> torch.Tensor:
    """The parameter's data on the mesh's device; a ``meta`` parameter (a model built on the meta device) stays on meta."""
    data = param.detach()
    return data if data.device.type == "meta" else data.to(ep_axis.device_type)


def distribute_expert_params(experts: Any, ep_axis: Any, ep: int) -> None:
    """Replace ``gate_up_proj`` / ``down_proj`` of ``experts`` by ``Shard(0)`` DTensors on the ``ep`` axis: from a full ``[E, ...]``
    parameter (``distribute_tensor``) or from the local ``[E/ep, ...]`` slice it was built with (``DTensor.from_local``).
    """
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    for name in ("gate_up_proj", "down_proj"):
        param = getattr(experts, name)
        if param.shape[0] == experts.num_experts:
            # a full tensor, identical on every rank; the scatter takes rank 0 of the group's slices
            shard = distribute_tensor(_to_mesh_device(param, ep_axis), ep_axis, [Shard(0)])
        else:
            # built with the local slice only: wrap it, the global shape is the full expert tensor
            want = (ep_axis.get_local_rank(), ep)
            if getattr(experts, "_local_slice", None) != want or param.shape[0] * ep != experts.num_experts:
                raise ValueError(
                    f"expert parameter {name} has {param.shape[0]} of {experts.num_experts} experts and was built for "
                    f"slice {getattr(experts, '_local_slice', None)}, but this rank is {want} of the expert group"
                )
            gshape = (experts.num_experts,) + tuple(param.shape[1:])
            shard = DTensor.from_local(
                _to_mesh_device(param, ep_axis),
                ep_axis,
                [Shard(0)],
                run_check=False,
                shape=torch.Size(gshape),
                stride=torch.empty(gshape, device="meta").stride(),
            )
        experts.register_parameter(name, nn.Parameter(shard, requires_grad=param.requires_grad))


def apply_ep(model: Any, ep_mesh: Any, cfg: Optional[EpConfig] = None) -> Any:
    """Distribute the experts of every MoE layer over the ``ep`` axis (``Shard(0)`` DTensors), swap the experts' forward and,
    with ``router_dtype: float32``, the router. In place; returns the model."""
    cfg = cfg or EpConfig.from_options()
    ep_axis = ep_mesh["ep"]
    ep = ep_axis.size()
    for layer in moe_layers(model, ep):
        experts = layer.experts
        if type(experts) is PrimusEpExperts:
            raise RuntimeError("expert parallelism was already applied to this model")
        distribute_expert_params(experts, ep_axis, ep)
        experts.__class__ = PrimusEpExperts
        experts._ep_group = ep_axis.get_group()
        experts._ep_size = ep
        experts._shape_agreed = False
        experts._agreed_rows = None
    if cfg.router_dtype == "float32":
        apply_fp32_router(model)
    return model


def apply_fp32_router(model: Any) -> Any:
    """Swap the router ``Linear`` of every MoE layer of ``model.ep_plan()`` to ``Fp32Linear`` (idempotent, in place). The
    swap drops a bias, so a biased gate is refused."""
    for layer in model.ep_plan() or ():
        gate = layer.gate
        if type(gate) is Fp32Linear or not isinstance(gate, nn.Linear):
            continue  # (a TokenChoiceGate computes its own logits in fp32)
        if getattr(gate, "bias", None) is not None:
            raise ValueError(
                f"{type(model).__name__}: the MoE router has a bias, which Fp32Linear would ignore "
                f"(set {SECTION}.router_dtype: model)"
            )
        gate.__class__ = Fp32Linear
    return model


def _shard_dim1(param: Any) -> Any:
    from torch.distributed.tensor import Shard

    return Shard(1)  # dim 0 is the expert dimension, already split over ``ep``; dim 1 may exceed ep_shard


def apply_expert_fsdp(model: Any, pmesh: Any, autocast_dtype: Any = None) -> Any:
    """``fully_shard`` every ``PrimusEpExperts`` over ``ep_shard`` as its own unit, with the gradient divide factor set to
    the data-parallel size (see the module docstring)."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    from primus.backends.diffusion.diffusers.distributed.ddp import (
        sharding_from_options,
    )
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceExperts,
    )
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        bf16_gather_mode_from_options,
        reduce_dtype_from_options,
    )

    units = [
        m
        for m in model.modules()
        if isinstance(m, PrimusEpExperts) or (isinstance(m, TokenChoiceExperts) and m._ep_group is not None)
    ]
    if not units:
        plan = getattr(model, "ep_plan", None)
        staged = (
            pmesh.dims.pp > 1 or getattr(model, "pp_stages", None) is not None
        )  # a pipeline stage, or a slice's stage
        if staged and plan is not None and not plan():
            # a pipeline stage whose blocks are all dense has no MoE layer and no expert unit (a stage with MoE layers that
            # apply_ep did not reach is still an error)
            _LOG.info("expert FSDP: this pipeline stage holds no MoE layer, no expert unit to wrap")
            return model
        raise RuntimeError("expert FSDP found no expert-parallel experts: apply_ep did not run")
    mesh = pmesh.ep_shard_mesh
    group = mesh.get_group()
    # gloo has no PREMUL_SUM, which FSDP2 uses when the factor differs from the group size. A group of size 1 needs no switch:
    # FSDP2 copies and divides by the factor itself (and, with the sum mode forced, would divide a second time: torch 2.14
    # divides in ``foreach_reduce`` for a size-1 group and again after it when the sum mode is on, found while testing)
    gloo_sum = dist.get_backend(group) == "gloo" and mesh.size() > 1
    bf16 = bf16_gather_mode_from_options() in ("blocks", "all")
    policy = MixedPrecisionPolicy(
        param_dtype=autocast_dtype if bf16 else None,
        reduce_dtype=getattr(torch, reduce_dtype_from_options()),
        cast_forward_inputs=False,
    )
    zero2 = sharding_from_options() == "zero2"
    reshard = False if zero2 else options.flag("primus_diffusion_parallel.reshard_after_forward", True)
    for module in units:
        fully_shard(
            module,
            mesh=mesh,
            shard_placement_fn=_shard_dim1,
            mp_policy=policy,
            reshard_after_forward=reshard,
        )
        module.set_gradient_divide_factor(float(pmesh.dp_size))
        if gloo_sum:
            module.set_force_sum_reduction_for_comms(True)
    return model


class Fp32RouterBuildHook:
    """The fp32 router for every model with an ``ep_plan()``, whatever ``ep_size`` (the routing must not depend on the
    expert-parallel degree). Order 274: before the experts are distributed."""

    name = "moe_router_fp32"
    order = EP_HOOK_ORDER - 1

    def applies(self, model: Any, config: Any) -> bool:
        return (
            callable(getattr(model, "ep_plan", None))
            and not hasattr(model, "get_base_model")
            and bool(model.ep_plan())
            and EpConfig.from_options().router_dtype == "float32"
        )

    def apply(self, model: Any, config: Any) -> Any:
        return apply_fp32_router(model)


class BmmExpertsBuildHook:
    """``expert_backend: bmm`` set explicitly with expert-choice routing at ``ep_size`` 1: the batched-matmul experts instead of the diffusers
    per-expert loop (the EP>1 arithmetic without the all-to-all). Not applied by default: the default EP1 path stays the diffusers loop.
    Order 272: before the experts could be distributed (it does not apply at ``ep_size > 1``, where ``EpBuildHook`` swaps the class).
    """

    name = "expert_choice_bmm_ep1"
    order = EP_HOOK_ORDER - 3

    def applies(self, model: Any, config: Any) -> bool:
        pmesh = get_parallel_mesh()
        if pmesh is not None and pmesh.ep_mesh is not None:
            return False
        cfg = EpConfig.from_options()
        return (
            cfg.router == "expert_choice"
            and options.explicit(f"{SECTION}.expert_backend")
            and cfg.expert_backend == "bmm"
            and callable(getattr(model, "ep_plan", None))
            and not hasattr(model, "get_base_model")
            and bool(model.ep_plan())
        )

    def apply(self, model: Any, config: Any) -> Any:
        return apply_bmm_experts(model)


class TokenChoiceBackendHook:
    """Applies ``primus_diffusion_moe.expert_backend`` (``loop`` | ``grouped_mm``) to the ``TokenChoiceExperts`` of a model at any
    ``ep_size`` and ``aux_loss_coeff`` / ``bias_update_factor`` (when set) to their gates (the blocks are built by the model, which does not
    read the YAML). Order 273: before the experts are distributed."""

    name = "token_choice_expert_backend"
    order = EP_HOOK_ORDER - 2

    def applies(self, model: Any, config: Any) -> bool:
        return EpConfig.from_options().router == "token_choice"

    def apply(self, model: Any, config: Any) -> Any:
        from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
            set_expert_backend,
            set_gate_options,
            token_choice_moes,
        )

        layers = token_choice_moes(model)
        if not layers:
            raise ValueError(
                f"{SECTION}.router: token_choice, but {type(model).__name__} has no TokenChoiceMoE block"
            )
        swapped = callable(getattr(model, "to_token_choice", None)) and not hasattr(model, "get_base_model")
        ignored = [k for k in ("top_k", "shared_expert") if options.explicit(f"{SECTION}.{k}")]
        if ignored and not swapped:
            # top_k and shared_expert are read by the model's to_token_choice() only: the blocks a model builds itself have
            # their own settings, so the keys would be accepted and do nothing
            raise ValueError(
                f"{SECTION}.{' and '.join(ignored)} set, but {type(model).__name__} has no to_token_choice() swap "
                "(it builds its own TokenChoiceMoE blocks): the values would be ignored; remove the keys"
            )
        cfg = EpConfig.from_options()
        set_expert_backend(model, cfg.expert_backend)
        # the YAML values win over the block's own when the user set them
        return set_gate_options(
            model,
            cfg.aux_loss_coeff if options.explicit(f"{SECTION}.aux_loss_coeff") else None,
            cfg.bias_update_factor if options.explicit(f"{SECTION}.bias_update_factor") else None,
        )


class TokenChoiceSwapBuildHook:
    """``router: token_choice`` for a model whose stock layers are expert-choice (Nucleus-Image): the model's ``to_token_choice`` swaps
    every MoE layer to a ``TokenChoiceMoE`` in place (the same parameter objects, names and checkpoint keys, plus the router bias
    buffer) with its DeepSeek-V3-style preset. A model that builds ``TokenChoiceMoE`` blocks itself has no such method and needs no swap.
    Order 271: first, before the expert-choice bmm swap (272), the YAML gate / backend options (273) and the fp32 router (274).
    """

    name = "token_choice_layer_swap"
    order = EP_HOOK_ORDER - 4

    def applies(self, model: Any, config: Any) -> bool:
        return (
            EpConfig.from_options().router == "token_choice"
            and callable(getattr(model, "to_token_choice", None))
            and not hasattr(model, "get_base_model")
        )

    def apply(self, model: Any, config: Any) -> Any:
        cfg = EpConfig.from_options()
        model.to_token_choice(
            top_k=cfg.top_k,
            shared_expert=cfg.shared_expert if options.explicit(f"{SECTION}.shared_expert") else None,
        )
        return model


class EpBuildHook:
    name = "expert_parallel"
    order = EP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        pmesh = get_parallel_mesh()
        return pmesh is not None and pmesh.ep_mesh is not None

    def apply(self, model: Any, config: Any) -> Any:
        if hasattr(model, "get_base_model"):
            raise ValueError("parallelism.ep_size > 1 is refused with a PEFT-wrapped model (LoRA)")
        if EpConfig.from_options().router == "token_choice":
            from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
                apply_token_choice_ep,
            )

            pmesh = get_parallel_mesh()
            return apply_token_choice_ep(model, pmesh.ep_mesh, pmesh.cp_group)
        return apply_ep(model, get_parallel_mesh().ep_mesh)


class EpFsdpBuildHook:
    name = "expert_parallel_fsdp"
    order = EP_FSDP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        from primus.backends.diffusion.diffusers.distributed.ddp import (
            FSDP_SHARDINGS,
            sharding_from_options,
        )

        pmesh = get_parallel_mesh()
        return pmesh is not None and pmesh.ep_mesh is not None and sharding_from_options() in FSDP_SHARDINGS

    def apply(self, model: Any, config: Any) -> Any:
        return apply_expert_fsdp(model, get_parallel_mesh(), getattr(config, "autocast_dtype", None))
