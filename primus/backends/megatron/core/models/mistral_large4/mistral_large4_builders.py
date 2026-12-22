###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``mistral_large4_text``) builder and ``model_provider``.

The family registers its own builder (``registry.py``) instead of the shared builder's hooks:
the model is a ``LanguageModule`` of its own (per-stage block with the KV-latent pipeline
carrier), and its config must be built with MLA off and its YaRN rope set afterwards
(``mistral_large4_config_from_args``)."""

import copy

from megatron.core.transformer.enums import LayerType
from megatron.core.transformer.pipeline_parallel_layer_layout import (
    PipelineParallelLayerLayout,
)
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layer_specs import (
    get_mistral_large4_decoder_block_spec,
)
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    RUN_MARK,
    holds_megatron_checkpoint,
)
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_model import (
    MistralLarge4Model,
)
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_transformer_config import (
    MistralLarge4TransformerConfig,
)
from primus.core.utils.flag_utils import config_flag

__all__ = ["build_mistral_large4_model", "mistral_large4_builder", "model_provider"]


def build_mistral_large4_model(
    config,
    *,
    vocab_size,
    max_sequence_length,
    pre_process=True,
    post_process=True,
    untie_embeddings_and_output_weights=True,
    vp_stage=None,
    pg_collection=None,
    spec=None,
):
    """The model from a config, without Megatron's global args."""
    spec = spec or get_mistral_large4_decoder_block_spec(config, vp_stage=vp_stage)
    return MistralLarge4Model(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=vocab_size,
        max_sequence_length=max_sequence_length,
        pre_process=pre_process,
        post_process=post_process,
        parallel_output=True,
        share_embeddings_and_output_weights=not untie_embeddings_and_output_weights,
        pg_collection=pg_collection,
        vp_stage=vp_stage,
    )


def mistral_large4_config_from_args(args) -> MistralLarge4TransformerConfig:
    """``core_transformer_config_from_args`` with this model's config class, passed explicitly.

    Megatron swaps any requested class for ``MLATransformerConfig`` when
    ``args.multi_latent_attention`` is set, and accepts ``rope_type`` other than ``rope`` only
    then. The call therefore gets a copy of ``args`` with ``multi_latent_attention`` off and no
    ``rope_type``; ``__post_init__`` turns MLA back on and ``rope_type`` is set to ``yarn`` below.
    Nothing global is changed.
    """
    # megatron.training imports are function-local: it pulls in optional GPU-probing packages
    # (fla, mamba_ssm) that fail on a host without a GPU, and the model-provider registration
    # (import_utils), the converter and the CPU tests import this module there
    from megatron.training.arguments import core_transformer_config_from_args

    _check_rope_type(getattr(args, "rope_type", None), allow_unset=True)
    local = copy.copy(args)
    local.multi_latent_attention = False
    local.rope_type = None
    config = core_transformer_config_from_args(local, config_class=MistralLarge4TransformerConfig)
    if not isinstance(config, MistralLarge4TransformerConfig):
        raise TypeError(
            f"core_transformer_config_from_args built {type(config).__name__}, not MistralLarge4TransformerConfig"
        )
    config.rope_type = ROPE_TYPE
    _finalize_config(config, args)
    return config


# this model's rope (YaRN + LeRoPE)
ROPE_TYPE = "yarn"


def _check_rope_type(rope_type, allow_unset: bool = False) -> None:
    if rope_type == ROPE_TYPE or (allow_unset and rope_type is None):
        return
    raise ValueError(f"Mistral Large 4 uses YaRN rope (rope_type {ROPE_TYPE}), got {rope_type!r}")


def _finalize_config(config, args) -> None:
    """The post-build setting of both config paths (rebuilt from args, or passed in): the
    training sequence length for the PP carrier check, when the config has none (None or 0, which
    its reader, the decoder block's _expected_local_seq, treats as unknown). Megatron's
    pipeline schedules size every P2P buffer from ``args.seq_length`` (decoder_seq_length is for
    encoder-decoder models); with ``variable_seq_lengths`` the block infers the length from the
    received tensor instead (``_split_input``)."""
    if not config.pp_carrier_seq_length:
        config.pp_carrier_seq_length = getattr(args, "seq_length", None)


def token_dispatcher_names(model) -> list:
    """The class names of the token dispatchers the built MoE layers use (sorted, unique)."""
    return sorted(
        {
            type(m.token_dispatcher).__name__
            for m in model.modules()
            if getattr(m, "token_dispatcher", None) is not None
        }
    )


def mistral_large4_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    from megatron.training import print_rank_0  # see mistral_large4_config_from_args

    print_rank_0("[Primus:Mistral-Large-4] building MistralLarge4Model...")
    # the checks that read args only, before the config rebuild
    if getattr(args, "use_legacy_models", False):
        raise ValueError("Mistral Large 4 requires use_legacy_models=False (Mcore only).")
    if getattr(args, "spec", None) is not None:
        # the block spec carries the per-layer NoPE / indexer / KV-sharing layout: a generic layer spec
        # would build another model
        raise ValueError(
            f"Mistral Large 4 builds its own decoder block spec; spec={args.spec!r} is not supported (unset it)"
        )
    check_position_layout(args)
    if not isinstance(config, MistralLarge4TransformerConfig):
        if config is not None:
            # Megatron's training loop passes the generic config it built from args; this model
            # needs its own class (per-layer lists, indexer), rebuilt from the same args
            print_rank_0(
                f"[Primus:Mistral-Large-4] rebuilding {type(config).__name__} as MistralLarge4TransformerConfig"
            )
        # the generic config holds nothing this model reads that args does not: Megatron builds it
        # from the same args (core_transformer_config_from_args)
        config = mistral_large4_config_from_args(args)
    else:
        # a config of this class built elsewhere: its rope must be this model's, then the same
        # post-build settings
        _check_rope_type(config.rope_type)
        _finalize_config(config, args)
    if not vp_stage:  # once per rank, not once per virtual pipeline stage
        print_rank_0(
            "[Primus:Mistral-Large-4] per-layer layout: "
            f"no_rope_layers={list(config.no_rope_layers)} indexer_types={list(config.indexer_types)} "
            f"kv_source_layers={list(config.kv_source_layers)}"
        )
    check_sparse_context_parallel(args, config)
    check_indexer_source(args, config)
    check_stage_starts(args, config)
    model = build_mistral_large4_model(
        config,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        untie_embeddings_and_output_weights=args.untie_embeddings_and_output_weights,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )
    if _experts_on_expert_groups(args):
        n = mark_experts_expert_parallel(model)
        print_rank_0(f"[Primus:Mistral-Large-4] {n} routed-expert tensors marked expert-parallel")
    dispatchers = token_dispatcher_names(model)
    if dispatchers:
        print_rank_0(f"[Primus:Mistral-Large-4] MoE token dispatcher: {', '.join(dispatchers)}")
    if config_flag(args, "freeze_routed_experts", False):
        n = freeze_routed_experts(model)
        print_rank_0(f"[Primus:Mistral-Large-4] freeze_routed_experts: {n} routed-expert tensors frozen")
    # training-time patches read this mark (get_model replaces args.model_type with an enum): set
    # only after the model is built, so a refused or failed build leaves no mark on the global args
    setattr(args, RUN_MARK, True)
    return model


# the parameter-name part of the routed experts (MoELayer.experts; the shared expert is
# .mlp.shared_experts.): freeze_routed_experts and mark_experts_expert_parallel select the same set
ROUTED_EXPERT_NAME_PART = ".mlp.experts."


def _is_routed_expert(name: str) -> bool:
    return ROUTED_EXPERT_NAME_PART in name


def freeze_routed_experts(model) -> int:
    """Freeze the routed experts (``.mlp.experts.``; the router, shared expert, attention, norms,
    embedding and head stay trainable); returns how many tensors were frozen.

    For fine-tuning on fewer GPUs than full training needs: the routed experts are most of the
    parameters, so freezing them leaves no gradient or optimizer state for them."""
    n = 0
    for name, param in model.named_parameters():
        if _is_routed_expert(name):
            param.requires_grad_(False)
            n += 1
    return n


def _runs_sparse(args, config) -> bool:
    """Whether ``args.seq_length`` can run the sparse DSA path (sequence > ``index_topk``; the
    sequence length bounds every document, packed or not)."""
    return int(getattr(args, "seq_length", 0) or 0) > int(config.index_topk)


def check_sparse_context_parallel(args, config) -> None:
    """At build time, before any checkpoint is loaded: the sparse DSA path (seq_length >
    index_topk) does not run with context parallelism; the block's first sparse forward refuses it
    too, after the whole model is built and loaded. A shorter seq_length runs dense attention with CP."""
    cp = int(getattr(args, "context_parallel_size", 1) or 1)
    if cp > 1 and _runs_sparse(args, config):
        raise NotImplementedError(
            f"Mistral Large 4 DSA sparse attention (seq_length {args.seq_length} > index_topk {config.index_topk}) "
            f"with context_parallel_size {cp} is not supported; use context_parallel_size 1 or "
            "seq_length <= index_topk"
        )


def stage_start_layers(config) -> list:
    """The first layer (0-based) of every pipeline stage and virtual stage, from the config alone
    (the same offsets and layer counts Megatron's TransformerBlock builds with); stages without
    layers are left out."""
    pp = int(getattr(config, "pipeline_model_parallel_size", 1) or 1)
    vpp = getattr(config, "virtual_pipeline_model_parallel_size", None)
    layout = getattr(config, "pipeline_model_parallel_layout", None)
    starts = []
    if layout is not None:
        if isinstance(layout, (str, list)):
            layout = PipelineParallelLayerLayout(layout, pp)

        offset = 0
        for v in range(len(layout.layout[0])):
            for p in range(pp):
                n = list(layout.layout[p][v]).count(LayerType.decoder)
                if n:
                    starts.append(offset)
                offset += n
        return starts
    if pp == 1:
        return [0] if config.num_layers else []
    vp_stages = range(int(vpp)) if vpp else [None]
    for v in vp_stages:
        for p in range(pp):
            if get_num_layers_to_build(config, vp_stage=v, pp_rank=p):
                starts.append(get_transformer_layer_offset(config, vp_stage=v, pp_rank=p))
    return starts


def check_stage_starts(args, config) -> None:
    """Before the model is built (no stage is allocated yet): a pipeline stage (or virtual
    stage) whose first layer is a ``shared`` indexer layer has no top-k to reuse, which the sparse
    path (sequence > index_topk) needs. Refuse that layout when ``seq_length`` can exceed
    ``index_topk`` (it bounds every document, packed or not), on every rank alike, instead of
    after a stage of the model is built or on the first long batch. The error lists the PP sizes
    (an even split, no VPP) whose stages all start on full-indexer layers for this config
    (``valid_even_pp_sizes``)."""
    if not _runs_sparse(args, config):
        return
    bad = [i for i in stage_start_layers(config) if config.indexer_types[i] == "shared"]
    if bad:
        raise ValueError(
            f"Mistral Large 4: pipeline stages start on layers {bad}, 'shared' indexer layers "
            f"(indexer_types), and seq_length {args.seq_length} > index_topk {config.index_topk} runs "
            "sparse attention, which needs the top-k of the layer before it: choose a pipeline split "
            "(pipeline_model_parallel_size, decoder_first/last_pipeline_num_layers, "
            "pipeline_model_parallel_layout) whose stages start on full-indexer layers (for these "
            f"{config.num_layers} layers with an even split: PP {valid_even_pp_sizes(config)})"
        )


def valid_even_pp_sizes(config) -> list:
    """The pipeline sizes that split ``config.num_layers`` evenly (no VPP) with every stage
    starting on a ``full`` indexer layer (for the release's 72 layers: 1, 2, 3, 6, 9, 18)."""
    n = int(config.num_layers)
    return [
        pp
        for pp in range(1, n + 1)
        if n % pp == 0 and all(config.indexer_types[s] != "shared" for s in range(0, n, n // pp))
    ]


def check_indexer_source(args, config) -> None:
    """Build-time half of the frozen-indexer guard (the other half,
    ``MistralLarge4Attention._check_indexer_loaded``, checks at the first sparse forward that the
    indexer weights are not their init values, which also catches a run resumed from its own
    checkpoint of a from-scratch run).

    The DSA indexer is frozen (the reference runs it under ``no_grad`` and trains no indexer
    loss), so its top-k is only meaningful with weights loaded from a checkpoint. With
    ``seq_length`` > ``index_topk`` the top-k selects the attended keys; without a checkpoint
    (``load`` / ``pretrained_checkpoint``) that selection would come from a random, never-trained
    indexer for the whole run. Refuse it. ``seq_length`` <= ``index_topk`` is dense causal
    attention (every key is selected), so from-scratch training is accepted there."""
    if not _runs_sparse(args, config):
        return
    if holds_megatron_checkpoint(getattr(args, "load", None)) or holds_megatron_checkpoint(
        getattr(args, "pretrained_checkpoint", None)
    ):
        return
    no_init = not config_flag(args, "perform_initialization", True)
    untrained_ok = config_flag(args, "allow_untrained_indexer", False)
    if no_init or untrained_ok:
        # one local import (as in mistral_large4_config_from_args) for the two logging branches
        from megatron.training import print_rank_0
    if no_init:
        # weights are filled after the build (the converter / a parity harness); the first sparse
        # forward still checks that the indexer was loaded (MistralLarge4Attention)
        print_rank_0(
            "[Primus:Mistral-Large-4] perform_initialization false: the DSA indexer must be loaded before "
            "sparse attention (checked at the first sparse forward)"
        )
        return
    if untrained_ok:
        print_rank_0(
            "[Primus:Mistral-Large-4] WARNING: allow_untrained_indexer: sparse DSA attention selects keys "
            "with a random, frozen indexer (code-path test; the selection does not train)"
        )
        return
    raise ValueError(
        f"Mistral Large 4: seq_length {args.seq_length} > index_topk {config.index_topk} runs DSA sparse "
        "attention, whose top-k comes from the frozen indexer (not trained, as in the reference). "
        "Without a checkpoint (load / pretrained_checkpoint) the indexer is random and the "
        "selection never improves. Load the converted release, or train from scratch with "
        f"seq_length <= {config.index_topk} (dense causal attention); allow_untrained_indexer: true "
        "accepts it for code-path tests."
    )


def check_position_layout(args) -> None:
    """Rope / SSMax positions are the block's own (0..s-1, or per document with packed THD
    sequences); per-document positions or masks in an unpacked batch are not supported."""
    packed = config_flag(args, "use_packed_attention", False)
    for flag in ("reset_position_ids", "reset_attention_mask"):
        if config_flag(args, flag, False) and not packed:
            raise NotImplementedError(
                f"Mistral Large 4: {flag} without packed (THD) sequences is not supported; rope / SSMax "
                "positions restart per document only with packed sequences"
            )


def _experts_on_expert_groups(args) -> bool:
    """With the plain (non-distributed) optimizer, a checkpoint holds one optimizer per
    parameter kind: dense, plus expert when the experts use the expert process groups. Megatron
    puts the experts on those groups only for EP > 1 (or ETP != TP), so an EP1 checkpoint has
    one optimizer and an EP2 run expects two, and the checkpoint does not load across EP sizes.
    Mistral Large 4 keeps its experts on the expert groups at every EP size in that case (with
    EP1 and ETP == TP the expert data-parallel group is the data-parallel group: same
    reductions)."""
    return not any(
        config_flag(args, key, False)
        for key in ("use_distributed_optimizer", "use_megatron_fsdp", "use_torch_fsdp2")
    )


def mark_experts_expert_parallel(model) -> int:
    """Mark the routed experts' parameters as expert-parallel (``allreduce = False``), as
    Megatron does for EP > 1; returns how many were marked."""
    n = 0
    for name, param in model.named_parameters():
        if _is_routed_expert(name) and getattr(param, "allreduce", True):
            param.allreduce = False
            n += 1
    return n


# The provider a family package exports (registry.py): builder.family_model_provider's signature,
# defaulting to this model's builder. builder.py is imported on the call, not at module import:
# it imports megatron.training, which pulls in optional GPU-probing packages (fla, mamba_ssm) that
# fail on a host without a GPU; the converter and CPU tests import this module.
def model_provider(
    model_builder=None,
    pre_process: bool = True,
    post_process: bool = True,
    vp_stage=None,
    config=None,
    pg_collection=None,
):
    from primus.backends.megatron.core.models.builder import family_model_provider

    return family_model_provider(mistral_large4_builder)(
        model_builder, pre_process, post_process, vp_stage, config=config, pg_collection=pg_collection
    )


model_provider.default_builder = mistral_large4_builder
