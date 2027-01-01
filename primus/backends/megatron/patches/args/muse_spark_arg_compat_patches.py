###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark: fix up or reject arg combinations that Megatron / TE would mis-handle.

Each case either rewrites the args with a rank-0 warning that names the old and new
values (so an env-driven example yaml can change one knob alone), or raises. Rewritten:
p2p CP, DeepEP at expert TP x EP == 1 or spanning nodes
(without ``muse_spark_turbo_deepep_internode``), Turbo grouped GEMM with Megatron FSDP. Rejected: ``a2a+p2p`` CP and the fused Turbo router
(``turbo_sync_free_moe_stage`` > 0 / ``moe_use_fused_router_with_aux_score``), and
``muse_spark_mega_moe`` with ``overlap_moe_expert_parallel_comm`` (the overlap is turned off).

The DeepEP and Turbo grouped-GEMM checks read ``backend_args`` and
``module_config.params`` merged (``model_types.merged_args_of``: ``backend_args`` wins on a
key both carry; a Primus-only key such as a Turbo flag is read from ``params``). The
fused-router check is stricter: it rejects a conflict in ``params``, in ``backend_args`` or
in the merged view, so a fused-router key in either place stops the run. The
CP check also reads the merged view; its ``cp_comm_type`` rewrite goes to every namespace
that has the key (``MergedArgs`` writes), so ``backend_args`` and ``params`` agree.

* a sliding window that covers every sequence (``window_size`` keys, incl. the query, at
  least ``seq_length``, e.g. the released 2048 at seq 2048): ``window_size`` is set to None
  with a warning. The window masks no key, so every layer computes the same causal attention,
  and the sliding layers take the full layers' attention kernels: TE's windowed backward
  (CK-tile ``FmhaBwdDQDKDVKernel`` with a generic mask) is about 35 times slower on MI355X
  in rocm/primus:v26.11 than in v26.9 (+18 % step time on 16 nodes at seq 2048).
* context parallel with sliding-window attention: TE's p2p CP has no SWA backend.
  Megatron's default (``['p2p']``, and ``p2p`` in Primus's language_model.yaml) is
  rewritten to ``all_gather`` with a warning, per entry of the list; ``a2a+p2p`` is
  an error. ``muse_spark/muse_spark_base.yaml`` already sets ``all_gather``, so the rewrite
  only fires when a config or the CLI asks for p2p, leaves cp_comm_type unset, or uses
  the ``allgather`` spelling (respelled to ``all_gather``).
* Primus-Turbo DeepEP (``use_turbo_deepep``, opt-in in every Muse Spark example) with expert
  TP x EP == 1 (the dispatcher requires > 1) or an expert group that spans nodes (larger
  than the ranks per node, or the ranks per node not a multiple of it, see
  ``ranks_per_node``; e.g. EP 3 or 6 with 8 ranks per node;
  a Primus-Turbo build without rocSHMEM, as in the Primus image, asserts
  ``num_rdma_ranks == 1``): it is turned
  off with a warning and the alltoall dispatcher runs. ``muse_spark_turbo_deepep_internode: true``
  keeps it across nodes for a build with rocSHMEM.
* Primus-Turbo grouped GEMM with Megatron FSDP (``use_megatron_fsdp``): turned off with a
  warning (TE grouped GEMM), see ``turbo_grouped_gemm_needs_disabling``.
* fused linear cross entropy (``enable_fused_linear_ce`` / ``FUSED_LINEAR_CE=1``) is
  allowed: its chunked loss calls ``MuseSparkModel._scale_logits`` (multiplier and soft-cap)
  in forward and backward.
* the fused Turbo router: ``turbo_sync_free_moe_stage`` >= 1 turns on
  ``moe_use_fused_router_with_aux_score`` (stage 0 turns on nothing). That path
  (``PrimusTopKRouter`` -> ``fused_group_topk_routing_with_aux_score``) takes no
  ``expert_bias``, so it drops Muse Spark's ``e_score_correction_bias`` from the expert
  selection and the routing differs from HF. Both settings are rejected.
* ``muse_spark_mega_moe`` with ``overlap_moe_expert_parallel_comm``: the a2a overlap's schedule
  plan runs the MoE layer stage by stage (route / dispatch / experts / combine callables), never
  ``MoELayer.forward``, which is what the Mega MoE replaces: the run would silently use the
  token dispatcher and grouped GEMM experts instead. The overlap is turned off, so that one config
  can select either MoE path.
* on gfx950, Primus-Turbo's FlyDSL expert GEMMs (``turbo_grouped_gemm_backend`` on ``flydsl`` for
  BF16) or Turbo attention (``use_turbo_attention`` with the default or FlyDSL backend) with a
  Primus-Turbo that lacks the gfx950 Muse Spark kernels (AMD-AGI/Primus-Turbo#983, asked through
  ``primus_turbo.capabilities``, see :func:`gfx950_turbo_fallbacks`): rewritten to Turbo's default
  grouped GEMM backend and to TE's attention, with a warning.
"""

import os

from primus.backends.megatron.core.models.muse_spark.memory_check import gpus_per_node
from primus.backends.megatron.core.models.muse_spark.model_types import (
    bool_flag,
    config_flag,
    fail_fast,
    is_muse_spark_model_type,
    merged_args_of,
)
from primus.backends.megatron.core.models.muse_spark.number_utils import (
    parse_int,
    parse_positive_int,
    require_positive_int,
)
from primus.core.patches import PatchContext, register_patch
from primus.core.utils import gpu_arch, turbo_capability
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

# the patch ids (registration, fail_fast label and log prefix)
GFX950_TURBO_KERNELS_PATCH = "megatron.args.muse_spark_gfx950_turbo_kernels"
COVERING_WINDOW_PATCH = "megatron.args.muse_spark_covering_window"
CP_COMM_PATCH = "megatron.args.muse_spark_cp_comm"
DEEPEP_GROUP_SIZE_PATCH = "megatron.args.muse_spark_deepep_group_size"
MFSDP_TURBO_GROUPED_GEMM_PATCH = "megatron.args.muse_spark_mfsdp_turbo_grouped_gemm"
NO_FUSED_ROUTER_PATCH = "megatron.args.muse_spark_no_fused_router"
MEGA_MOE_NO_A2A_OVERLAP_PATCH = "megatron.args.muse_spark_mega_moe_no_a2a_overlap"

INTERNODE_ARG = "muse_spark_turbo_deepep_internode"  # config / args key (muse_spark_base.yaml: false)


def internode_deepep_opted_in(args) -> bool:
    """``args.muse_spark_turbo_deepep_internode`` is true: the Primus-Turbo build has rocSHMEM
    (internode dispatch / combine), so DeepEP may span nodes. Parsed by
    :func:`model_types.bool_flag` (an unrecognised value raises ValueError)."""
    value = getattr(
        args, "muse_spark_turbo_deepep_internode", False
    )  # INTERNODE_ARG; a literal for the config-schema scan
    return bool_flag(value, INTERNODE_ARG)


def _env_positive_int(name):
    """``$name`` as a positive int, or None when unset / blank (:func:`ranks_per_node` then
    uses its next rule). A set value is parsed by the shared ``require_positive_int`` (the
    rule the converter's memory check reads ``NNODES`` with): a bad one raises ``ValueError``
    naming the variable."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    return require_positive_int(raw, f"{name} must be a positive integer, got {raw!r}")


def ranks_per_node():
    """Ranks placed on each node: ``LOCAL_WORLD_SIZE`` when the launcher sets it (torchrun
    does: the real count, also for a multi-node job with fewer ranks per node than GPUs);
    else ``WORLD_SIZE / NNODES`` when the launcher sets both (and NNODES divides the world);
    else ``WORLD_SIZE`` when it is no more than the node's GPUs (a single-node job with fewer
    ranks than GPUs: every rank is in this node); else the node's GPU count
    (:func:`gpus_per_node`)."""
    gpus = gpus_per_node()  # read first: a malformed GPUS_PER_NODE raises in every case
    local = _env_positive_int("LOCAL_WORLD_SIZE")
    if local is not None:
        return local
    world = _env_positive_int("WORLD_SIZE")
    if world is None:
        return gpus
    nnodes = _env_positive_int("NNODES")
    if nnodes is not None and world % nnodes == 0:
        return world // nnodes
    return min(world, gpus)


def deepep_disable_reason(args, local_ranks=None):
    """Why Turbo DeepEP must be turned off for these args, or None to keep it.

    * expert TP x EP == 1: the DeepEP dispatcher raises at build (its tp_size is the
      expert TP, which Muse Spark keeps at 1);
    * expert TP x EP > ranks per node (:func:`ranks_per_node`), or ranks per node not a
      multiple of it: some expert group (consecutive ranks) spans nodes. A Primus-Turbo build
      without rocSHMEM (the Primus image's: its ``_C`` library holds the "rocSHMEM is
      disabled during compilation" assert) asserts ``num_rdma_ranks == 1`` there. Whether
      a build has internode dispatch is known only from a live ``deep_ep.Buffer``
      (``is_internode_available()``), not at args time, so a build with rocSHMEM opts in
      with ``muse_spark_turbo_deepep_internode: true`` and keeps DeepEP across nodes.
    """
    if not (config_flag(args, "use_turbo_deepep", False) and config_flag(args, "enable_primus_turbo", False)):
        return None
    etp = getattr(args, "expert_tensor_parallel_size", None)
    if etp is None:  # Megatron: expert TP defaults to TP
        etp = getattr(args, "tensor_model_parallel_size", 1)
    group = int(etp or 1) * int(getattr(args, "expert_model_parallel_size", 1) or 1)
    if group == 1:
        return "it needs expert_tensor_parallel_size x expert_model_parallel_size > 1; it is 1"
    local = ranks_per_node() if local_ranks is None else int(local_ranks)
    # expert groups are runs of consecutive ranks: one stays inside a node only when it is no
    # larger than the ranks of a node and that count is a multiple of it (EP 3 or 6 with 8
    # ranks per node: ranks 6-8 or 6-11 straddle two nodes; a single-node world of 3 or 6
    # ranks keeps them in the node)
    # (a group larger than the node also leaves a remainder: local % group == local != 0)
    spans_nodes = local % group != 0
    if spans_nodes and not internode_deepep_opted_in(args):
        return (
            f"the expert group (expert TP x EP = {group}) spans nodes ({local} ranks per node, "
            "not a multiple of the group) and "
            "a Primus-Turbo build without rocSHMEM is intranode only (it asserts num_rdma_ranks == 1); "
            f"with a rocSHMEM build set {INTERNODE_ARG}: true to keep DeepEP"
        )
    return None


@register_patch(
    DEEPEP_GROUP_SIZE_PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description=(
        "Muse Spark: Turbo DeepEP needs expert TP x EP > 1 and, unless "
        "muse_spark_turbo_deepep_internode, an expert group inside one node (<= ranks per node, "
        "see ranks_per_node(), and dividing it); else turn it off (alltoall)"
    ),
)
@fail_fast(DEEPEP_GROUP_SIZE_PATCH)
def patch_muse_spark_deepep_group_size(ctx: PatchContext):
    # The Turbo flags live in module_config.params (what the Turbo dispatcher patch reads
    # through get_args); the parallel sizes may be overridden in backend_args: read both.
    args = merged_args_of(ctx)
    reason = deepep_disable_reason(args)
    if reason is None:
        return
    args.use_turbo_deepep = False
    dispatcher = getattr(args, "moe_token_dispatcher_type", None)
    if dispatcher == "flex":  # flex needs DeepEP (or HybridEP): without it, use alltoall
        args.moe_token_dispatcher_type = "alltoall"
        args.moe_enable_deepep = False
        dispatcher = "alltoall (was flex)"
    warning_rank_0(
        f"[Patch:{DEEPEP_GROUP_SIZE_PATCH}] use_turbo_deepep: {reason}; "
        f"DeepEP is off; moe_token_dispatcher_type: {dispatcher}"
    )


def turbo_grouped_gemm_needs_disabling(args) -> bool:
    """True when Turbo grouped GEMM is requested with Megatron FSDP.

    PrimusTurboGroupedLinear merges the expert weights into one ``weights`` Parameter and
    registers the per-expert ``weight{i}`` views at the first forward, after Megatron FSDP
    has built its param -> bucket map, so FSDP's post-forward release hits an unknown param.
    """
    return (
        config_flag(args, "use_megatron_fsdp", False)
        and config_flag(args, "enable_primus_turbo", False)
        and config_flag(args, "use_turbo_grouped_gemm", False)
    )


@register_patch(
    MFSDP_TURBO_GROUPED_GEMM_PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description="Muse Spark: Megatron FSDP cannot shard Turbo grouped-GEMM experts; use TE grouped GEMM",
)
@fail_fast(MFSDP_TURBO_GROUPED_GEMM_PATCH)
def patch_muse_spark_mfsdp_turbo_grouped_gemm(ctx: PatchContext):
    args = merged_args_of(ctx)
    if not turbo_grouped_gemm_needs_disabling(args):
        return
    args.use_turbo_grouped_gemm = False
    warning_rank_0(
        f"[Patch:{MFSDP_TURBO_GROUPED_GEMM_PATCH}] use_megatron_fsdp with "
        "use_turbo_grouped_gemm: Turbo's grouped linear registers its per-expert weight views "
        "after FSDP wrapping, which Megatron FSDP cannot track; using the TE grouped GEMM"
    )


def window_covers_sequence(args) -> bool:
    """Whether ``args.window_size`` is a sliding window that masks no key of a sequence of at
    most ``args.seq_length`` tokens: a query sees ``window`` keys including itself
    (:func:`muse_spark_flops_patches.sliding_window_keys`, either convention), and position
    ``seq_length - 1`` has ``seq_length`` keys."""
    from primus.backends.megatron.patches.muse_spark_flops_patches import (
        sliding_window_keys,
    )

    keys = sliding_window_keys(args)
    raw = getattr(args, "seq_length", None)
    if keys is None or raw is None:
        return False
    return 0 < parse_int(raw, f"seq_length must be an integer, got {raw!r}") <= keys


@register_patch(
    COVERING_WINDOW_PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description="Muse Spark: no sliding window when it covers seq_length (the same attention, faster kernels)",
    priority=40,  # before the CP check, which then sees no window
)
@fail_fast(COVERING_WINDOW_PATCH)
def patch_muse_spark_covering_window(ctx: PatchContext):
    args = merged_args_of(ctx)
    if not window_covers_sequence(args):
        return
    old = args.window_size
    args.window_size = None
    warning_rank_0(
        f"[Patch:{COVERING_WINDOW_PATCH}] window_size {old!r} -> None: the sliding window covers "
        f"seq_length {args.seq_length}, so it masks no key; every layer runs causal attention (the same "
        "attention, the full layers' kernels)"
    )


def resolve_cp_comm_type(comm):
    """The cp_comm_type to use with sliding-window attention under CP (> 1).

    Each entry (a str, or the per-layer list Megatron's ``--cp-comm-type`` gives,
    default ``['p2p']``; Primus's language_model.yaml sets ``p2p``) maps as:
    ``p2p`` / None (unset) -> ``all_gather``; ``allgather`` -> ``all_gather`` (TE's
    spelling); ``all_gather`` / ``a2a`` unchanged; ``a2a+p2p`` -> ValueError (its p2p
    ring has no sliding-window backend and there is no equal replacement). A list
    stays a list.
    """

    def one(c):
        if c in (None, "p2p", "allgather"):
            return "all_gather"
        if c in ("all_gather", "a2a"):
            return c
        if c == "a2a+p2p":
            raise ValueError(
                "Muse Spark: cp_comm_type 'a2a+p2p' with sliding-window attention and context "
                "parallelism: its p2p ring has no sliding-window backend in TE; use all_gather or a2a"
            )
        raise ValueError(
            f"Muse Spark: unknown cp_comm_type entry {c!r}; accepted: p2p / allgather (both run "
            "as all_gather with sliding-window attention), all_gather, a2a"
        )

    if isinstance(comm, (list, tuple)):
        return [one(c) for c in comm]
    return one(comm)


@register_patch(
    CP_COMM_PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description="Muse Spark: sliding-window attention with CP needs TE's all_gather CP (p2p has no SWA backend)",
)
@fail_fast(CP_COMM_PATCH)
def patch_muse_spark_cp_comm(ctx: PatchContext):
    args = merged_args_of(ctx)
    raw_cp = getattr(args, "context_parallel_size", None)
    cp = parse_positive_int(raw_cp, 1, f"context_parallel_size must be a positive integer, got {raw_cp!r}")
    if getattr(args, "window_size", None) is None or cp <= 1:
        return
    comm = getattr(args, "cp_comm_type", None)
    new = resolve_cp_comm_type(comm)
    if new != (list(comm) if isinstance(comm, tuple) else comm):
        args.cp_comm_type = new
        entries = comm if isinstance(comm, (list, tuple)) else [comm]
        reasons = []
        if any(c in (None, "p2p") for c in entries):
            reasons.append(
                "TE's p2p context parallelism (the default when unset) has no sliding-window attention backend"
            )
        if "allgather" in entries:
            reasons.append("'allgather' is spelled 'all_gather' in TE")
        warning_rank_0(f"[Patch:{CP_COMM_PATCH}] cp_comm_type {comm!r} -> {new!r}: " + "; ".join(reasons))


def fused_router_conflicts(args) -> list:
    """The settings that would run the fused Turbo router (no expert bias): a
    ``turbo_sync_free_moe_stage`` >= 1 (every stage sets ``moe_use_fused_router_with_aux_score``)
    or that flag itself with Primus-Turbo on. An empty list means none."""
    found = []
    raw = getattr(args, "turbo_sync_free_moe_stage", None)
    stage = 0
    if raw is not None and not (isinstance(raw, str) and not raw.strip()):
        # parsed strictly: a malformed or negative stage must not pass as "no fused router"
        bad = f"turbo_sync_free_moe_stage must be an integer >= 0, got {raw!r}"
        stage = parse_int(raw, bad)
        if stage < 0:
            raise ValueError(bad)
    if stage > 0:
        found.append(f"turbo_sync_free_moe_stage={stage}")
    if config_flag(args, "enable_primus_turbo", False) and config_flag(
        args, "moe_use_fused_router_with_aux_score", False
    ):
        found.append("moe_use_fused_router_with_aux_score=True")
    return found


@register_patch(
    NO_FUSED_ROUTER_PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description="Muse Spark: the fused Turbo router drops e_score_correction_bias; reject sync-free MoE stages >= 1",
)
@fail_fast(NO_FUSED_ROUTER_PATCH)
def patch_muse_spark_no_fused_router(ctx: PatchContext):
    # the Turbo keys live in module_config.params (Primus-only); backend_args has the rest.
    # A rejection checks each namespace and the merged view (a conflict in any one counts).
    params = getattr(ctx.extra.get("module_config"), "params", None)
    found = []
    for args in (params, ctx.extra.get("backend_args"), merged_args_of(ctx)):
        if args is not None:
            found += [f for f in fused_router_conflicts(args) if f not in found]
    if found:
        raise ValueError(
            f"Muse Spark: {', '.join(found)} selects the fused Primus-Turbo router "
            "(fused_group_topk_routing_with_aux_score), which takes no expert bias: it drops "
            "e_score_correction_bias from the expert selection, so the routing differs from HF. "
            "Use turbo_sync_free_moe_stage: 0 and moe_use_fused_router_with_aux_score: false "
            "(set moe_permute_fusion / use_turbo_deepep / use_turbo_grouped_gemm one by one instead)."
        )


def mega_moe_a2a_overlap_conflict(args) -> bool:
    """``muse_spark_mega_moe`` and ``overlap_moe_expert_parallel_comm`` both on in ``args``."""
    return config_flag(args, "muse_spark_mega_moe", False) and config_flag(
        args, "overlap_moe_expert_parallel_comm", False
    )


@register_patch(
    MEGA_MOE_NO_A2A_OVERLAP_PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description="Muse Spark: the a2a overlap bypasses the Mega MoE; turn it off with muse_spark_mega_moe",
)
@fail_fast(MEGA_MOE_NO_A2A_OVERLAP_PATCH)
def patch_muse_spark_mega_moe_no_a2a_overlap(ctx: PatchContext):
    params = getattr(ctx.extra.get("module_config"), "params", None)
    namespaces = [
        args for args in (params, ctx.extra.get("backend_args"), merged_args_of(ctx)) if args is not None
    ]
    mega_moe = any(config_flag(args, "muse_spark_mega_moe", False) for args in namespaces)
    overlap = [args for args in namespaces if config_flag(args, "overlap_moe_expert_parallel_comm", False)]
    if mega_moe and overlap:
        for args in overlap:
            setattr(args, "overlap_moe_expert_parallel_comm", False)
        log_rank_0(
            "[Patch:muse_spark_mega_moe_no_a2a_overlap] muse_spark_mega_moe: overlap_moe_expert_parallel_comm "
            "turned off (its schedule plan runs the MoE layer's stages, not the forward the Mega MoE replaces)"
        )


# The BF16 grouped GEMM precisions of a turbo_grouped_gemm_backend value (rocm_arg_validation._bf16_grouped_gemm_backend)
_BF16_GROUPED_GEMM_KEYS = ("bf16", "fp16", "fp32", "other")


def _without_flydsl_bf16(value) -> str:
    """``turbo_grouped_gemm_backend`` without its FlyDSL BF16 entry: ``flydsl`` -> ``default``,
    ``bf16:flydsl,fp8:ck`` -> ``fp8:ck``, ``bf16:flydsl`` -> ``default``."""
    value = str(value or "default").strip()
    if ":" not in value:
        return "default"
    keep = []
    for pair in (p.strip() for p in value.split(",")):
        key, _, backend = pair.partition(":")
        if pair and not (
            key.strip().lower() in _BF16_GROUPED_GEMM_KEYS and backend.strip().lower() == "flydsl"
        ):
            keep.append(pair)
    return ",".join(keep) or "default"


def gfx950_turbo_fallbacks(args) -> list:
    """``(key, old, new, reason)`` for each Muse Spark setting that a gfx950 run with this Primus-Turbo
    cannot keep: one that lacks the gfx950 Muse Spark kernels (AMD-AGI/Primus-Turbo#983), asked
    through ``primus_turbo.capabilities`` (:func:`turbo_capability.turbo_has` for gfx950, which an older
    build answers False for every feature). Empty elsewhere and with Primus-Turbo off.

    * ``turbo_grouped_gemm_backend`` on ``flydsl`` for BF16 without ``grouped_gemm.flydsl.bf16``: an
      older build compiles its NT / NN expert kernels for almost every routed row count, i.e. at
      almost every layer of every step. Turbo's default grouped GEMM backend runs instead.
    * ``use_turbo_attention`` (``turbo_attention_backend`` default or flydsl) without
      ``attention.flydsl.mha``: TE's attention runs, as in the recipe before Turbo attention was
      measured on that build.
    """
    from primus.backends.megatron.patches.args.rocm_arg_validation import (
        _bf16_grouped_gemm_backend,
    )

    if not (config_flag(args, "enable_primus_turbo", False) and gpu_arch.is_gfx950()):
        return []
    found = []
    backend = getattr(args, "turbo_grouped_gemm_backend", "default")
    if (
        config_flag(args, "use_turbo_grouped_gemm", False)
        and _bf16_grouped_gemm_backend(backend) == "flydsl"
        and not turbo_capability.turbo_has("grouped_gemm.flydsl.bf16", "gfx950")
    ):
        found.append(
            (
                "turbo_grouped_gemm_backend",
                backend,
                _without_flydsl_bf16(backend),
                "its gfx950 FlyDSL grouped GEMM compiles the expert kernels for almost every routed row count",
            )
        )
    attention_backend = str(getattr(args, "turbo_attention_backend", None) or "default").strip().lower()
    if (
        config_flag(args, "use_turbo_attention", False)
        and attention_backend in ("default", "flydsl")
        and not turbo_capability.turbo_has("attention.flydsl.mha", "gfx950")
    ):
        found.append(("use_turbo_attention", True, False, "TE's attention runs instead"))
    return found


@register_patch(
    GFX950_TURBO_KERNELS_PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description=(
        "Muse Spark on gfx950: FlyDSL expert GEMMs and Turbo attention need a Primus-Turbo with the gfx950 "
        "Muse Spark kernels (AMD-AGI/Primus-Turbo#983); else Turbo's default grouped GEMM and TE's attention"
    ),
)
@fail_fast(GFX950_TURBO_KERNELS_PATCH)
def patch_muse_spark_gfx950_turbo_kernels(ctx: PatchContext):
    args = merged_args_of(ctx)
    for key, old, new, reason in gfx950_turbo_fallbacks(args):
        setattr(args, key, new)
        warning_rank_0(
            f"[Patch:{GFX950_TURBO_KERNELS_PATCH}] {key} {old!r} -> {new!r}: this Primus-Turbo has no gfx950 "
            f"Muse Spark kernels (AMD-AGI/Primus-Turbo#983); {reason}"
        )
