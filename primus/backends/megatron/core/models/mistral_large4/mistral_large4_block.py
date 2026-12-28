###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 decoder block.

A :class:`TransformerBlock` (layers are Megatron ``TransformerLayer`` s built from this
stage's specs, ``vp_stage`` aware) with the state Mistral Large 4 shares across layers:

* one YaRN + LeRoPE rope table (``rotary``; the checkpoint's ``lerope.alpha``) and the query
  positions SSMax needs, computed once per forward;
* the DSA top-k of each full-indexer layer, reused by the following ``shared`` layers;
* the normalized KV latent of a source layer (35 in the release), read by its consumer layers.
  Inside a stage it is passed between layers as a tensor, so gradients from the consumers reach
  the source layer. Under full recompute the checkpoint unit is a chunk (``uniform``:
  ``recompute_num_layers`` consecutive layers; ``block``: each of the stage's first
  ``recompute_num_layers`` layers alone; see ``_chunks``): a chunk takes
  the latent as an input only when one of its layers consumes it, and returns it only when one
  of its layers stores it, so it crosses chunk boundaries as a checkpointed tensor. Across pipeline stages it travels in the P2P tensor: ``[s + n, b, h]`` = hidden states,
  then each sample's latent ``[s, kv_lora_rank]`` packed densely into ``n = ceil(s * kv_lora_rank / h)``
  rows (``kv_carrier_rows``; see ``mistral_large4_pp_shape_patches``).
"""

from __future__ import annotations

import functools
import importlib.util
import logging
from contextlib import nullcontext

import torch
from megatron.core import fp8_utils, tensor_parallel
from megatron.core.enums import Fp8Recipe
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    log_single_rank,
    make_viewless_tensor,
)

from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    INDEXER_SHARED,
    kv_carrier_rows,
)
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_transformer_config import (
    kv_carrier_needed,
)
from primus.backends.megatron.core.transformer.mistral_large4.lerope_kernel import (
    fused_lerope_available,
)
from primus.backends.megatron.core.transformer.mistral_large4.rotary import (
    MistralLarge4RotaryEmbedding,
    positions_for,
)

try:  # TE's precision-aware activation checkpoint (FP8 / FP4), which Megatron's recompute uses, so
    # recomputed chunks keep the FP8 state
    from megatron.core.extensions.transformer_engine import te_checkpoint
except ImportError:  # no Transformer Engine: FP8 cannot be on either
    te_checkpoint = None

__all__ = ["MistralLarge4TransformerBlock", "check_precision", "check_recompute"]

logger = logging.getLogger(__name__)


def check_precision(config) -> None:
    """FP8 trains through Megatron's precision context (``fp8_utils.get_fp8_context``), entered per
    layer as Megatron's own layer loop does; FP4 is refused. ``fp8_experts_only`` (the
    experts-only selection) puts only the routed experts in that context: it needs FP8, a recipe
    entered per layer (not ``delayed``, whose context covers the whole block) and no
    ``fp8_param`` (which would build the dense linears in FP8)."""
    if config.fp4:
        raise NotImplementedError("Mistral Large 4: FP4 training is not supported (BF16 or FP8)")
    if not getattr(config, "fp8_experts_only", False):
        return
    if not config.fp8:
        raise ValueError("Mistral Large 4: fp8_experts_only needs fp8 (e4m3 or hybrid)")
    if config.fp8_recipe == Fp8Recipe.delayed:
        raise ValueError(
            "Mistral Large 4: fp8_experts_only needs a per-layer FP8 recipe (tensorwise, blockwise or mxfp8): "
            "delayed scaling enters one context for the whole block"
        )
    if getattr(config, "fp8_param", False):
        raise ValueError(
            "Mistral Large 4: fp8_experts_only keeps the dense linears in BF16; fp8_param is not supported"
        )


# _fp8_state's resolved (save, restore), kept once Primus-Turbo's state manager resolved (or
# Primus-Turbo is not installed); a failed import of an installed Primus-Turbo is not kept
_FP8_STATE = {}
# the failed imports of an installed Primus-Turbo's state manager after which _fp8_state keeps its
# TE-only result
_FP8_STATE_RETRIES = 3
# the Primus-Turbo import failures _fp8_state has logged in this process
_FP8_STATE_WARNED = set()


def _fp8_state():
    """``(save, restore)`` of the global FP8 state (Transformer Engine's autocast state and
    Primus-Turbo's FP8 / FP4 flags), or ``(None, None)`` without Transformer Engine. Kept once
    resolved (it depends only on the installed packages): ``_Scoped`` is built per layer per
    micro-batch. When Primus-Turbo is installed but its state manager fails to import (e.g. a
    transient error, or before a GPU is visible), the result is not kept for the first
    ``_FP8_STATE_RETRIES - 1`` failures: a later call tries again, so one failure does not
    disable tracking of Turbo's flags for the whole process, and a lasting failure is not retried
    on the hot path."""
    if "value" in _FP8_STATE:
        return _FP8_STATE["value"]
    try:
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager as te_state
    except ImportError:
        _FP8_STATE["value"] = (None, None)
        return _FP8_STATE["value"]
    get = getattr(te_state, "get_autocast_state", None) or getattr(te_state, "get_fp8_autocast_state", None)
    put = getattr(te_state, "set_autocast_state", None) or getattr(te_state, "set_fp8_autocast_state", None)
    keep = True
    try:
        from primus.backends.megatron.core.extensions.primus_turbo import (
            PrimusTurboLowPrecisionGlobalStateManager as turbo,
        )
    except Exception as exc:  # noqa: BLE001 - Primus-Turbo absent or unusable here (its import needs a GPU)
        # only TE's state is saved and restored by this result. Installed Primus-Turbo: a warning
        # (once per reason) and the result is not kept, so the import is tried again
        installed = importlib.util.find_spec("primus_turbo") is not None
        # an installed Primus-Turbo: tried again on the next calls (a transient failure, e.g. before
        # a GPU is visible), at most _FP8_STATE_RETRIES times; then this result is kept, so the
        # per-layer, per-micro-batch _Scoped construction does not repeat a failing import
        _FP8_STATE["failures"] = _FP8_STATE.get("failures", 0) + 1
        keep = not installed or _FP8_STATE["failures"] >= _FP8_STATE_RETRIES
        reason = f"{type(exc).__name__}: {exc}"
        if reason not in _FP8_STATE_WARNED:
            _FP8_STATE_WARNED.add(reason)
            log = logger.warning if installed else logger.debug
            log("[Mistral-Large-4] Primus-Turbo FP8 state not tracked: %s", reason)
        turbo = None
    names = ("PRIMUS_TURBO_FP8_ENABLED", "PRIMUS_TURBO_FP4_ENABLED", "PRIMUS_TURBO_QUANT_CONFIG")

    def save():
        return (
            get() if get is not None else None,
            {n: getattr(turbo, n) for n in names} if turbo is not None else None,
        )

    def restore(state):
        te, flags = state
        if te is not None and put is not None:
            put(te)
        for n, v in (flags or {}).items():
            setattr(turbo, n, v)

    if keep:
        _FP8_STATE["value"] = (save, restore)
    return save, restore


# clears the kept result and the failure count (tests, and a caller that changed the packages);
# named as functools.lru_cache's method, which the callers and tests use
_fp8_state.cache_clear = _FP8_STATE.clear


class _Scoped:
    """``context`` with the global FP8 state saved on entry and restored on exit: what is outside
    the context (the next layer's attention under fp8_experts_only, the final norm and head) runs in
    the precision it had before. Primus's FP8 context (``primus_turbo_fp8_autocast``) restores TE's
    state through ``FP8GlobalStateManager.FP8_ENABLED`` and its sibling class attributes; TE 2.15+
    keeps that state in ``FP8GlobalStateManager.quantization_state`` (read by ``is_fp8_enabled``),
    so on such a TE the autocast would stay on after the context. The state is saved and restored
    here with TE's own ``get_autocast_state`` / ``set_autocast_state`` (or the older
    ``get_fp8_autocast_state`` / ``set_fp8_autocast_state``)."""

    def __init__(self, context):
        self.context = context
        self.save, self.restore = _fp8_state()
        self.state = None

    def __enter__(self):
        if self.save is not None:
            self.state = self.save()
        try:
            return self.context.__enter__()
        except BaseException:
            # __exit__ does not run when __enter__ raises: restore the saved state here
            if self.restore is not None:
                self.restore(self.state)
            raise

    def __exit__(self, *exc):
        try:
            return self.context.__exit__(*exc)
        finally:
            if self.restore is not None:
                self.restore(self.state)


def _forward_in_context(forward, context, *args, **kwargs):
    """``forward(*args, **kwargs)`` inside ``context()`` (fp8_experts_only: the routed experts);
    ``context`` is ``_layer_fp8_context``, whose ``_Scoped`` restores the FP8 state after it."""
    with context():
        return forward(*args, **kwargs)


def check_recompute(config) -> None:
    """Full recompute needs recompute_method uniform or block and an integer
    ``recompute_num_layers >= 1``: a negative count gives no chunk at all for uniform (every layer
    would be skipped) and no checkpointed layer for block, and 0 fails later inside
    ``_chunks`` (uniform) or disables recompute (block). Megatron's config only refuses None."""
    if config.recompute_granularity != "full":
        return
    if config.recompute_method not in ("uniform", "block"):
        raise ValueError(
            "recompute_granularity full needs recompute_method uniform or block, got "
            f"{config.recompute_method!r}"
        )
    num = config.recompute_num_layers
    if isinstance(num, bool) or not isinstance(num, int) or num < 1:
        raise ValueError(
            f"recompute_granularity full needs an integer recompute_num_layers >= 1, got {num!r}"
        )


def check_unsupported_features(config) -> None:
    """Refuse, at build time, Megatron features this block's layer loop does not support: EP A2A
    overlap (the forward step then calls ``build_schedule_plan``, which this model has not), CUDA
    graphs and fine-grained activation offloading (their layer calls bypass the block's per-layer
    forward context: rope tables, the shared top-k, the shared KV latent)."""
    refused = []
    if getattr(config, "overlap_moe_expert_parallel_comm", False) is True:
        refused.append("overlap_moe_expert_parallel_comm")
    impl = getattr(config, "cuda_graph_impl", "none")
    if isinstance(impl, str) and impl != "none":
        refused.append(f"cuda_graph_impl {impl!r}")
    if getattr(config, "enable_cuda_graph", False) is True:
        refused.append("enable_cuda_graph")
    if getattr(config, "fine_grained_activation_offloading", False) is True:
        refused.append("fine_grained_activation_offloading")
    if refused:
        raise NotImplementedError(
            f"Mistral Large 4: {', '.join(refused)} not supported (the decoder block runs its own layer loop "
            "with a per-forward context that these features bypass); turn them off"
        )


class MistralLarge4TransformerBlock(TransformerBlock):
    """Decoder block of Mistral Large 4 (see the module docstring)."""

    def __init__(
        self,
        config,
        spec,
        post_layer_norm=True,
        pre_process=True,
        post_process=True,
        pg_collection=None,
        vp_stage=None,
    ):
        check_precision(config)
        if config.cpu_offloading:
            raise NotImplementedError("Mistral Large 4: CPU activation offloading is not supported")
        check_unsupported_features(config)
        check_recompute(config)
        super().__init__(
            config,
            spec,
            post_layer_norm=post_layer_norm,
            pre_process=pre_process,
            post_process=post_process,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
        )
        self.rotary = MistralLarge4RotaryEmbedding(config)
        self.layer_indices = [layer.layer_number - 1 for layer in self.layers]
        self.kv_carrier_needed = kv_carrier_needed(
            config.kv_source_layers,
            config.num_layers,
            config.pipeline_model_parallel_size,
            config.no_rope_layers,
        )
        self.shared_kv_layer = config.shared_kv_layer  # the one layer whose latent is reused, or None
        for layer in self.layers:  # fixed at build: checked once, not per forward
            attn = layer.self_attention
            if attn.consumes_kv and attn.kv_source_idx != self.shared_kv_layer:
                raise RuntimeError(
                    f"layer {attn.layer_idx} reuses layer {attn.kv_source_idx}, not {self.shared_kv_layer}"
                )
        self._set_source_position()
        self._check_latent_reachable()
        first = self.layer_indices[0] if self.layer_indices else None
        self._stage_starts_on_shared = first is not None and config.indexer_types[first] == INDEXER_SHARED
        if getattr(config, "fp8_experts_only", False):
            self._experts_in_fp8_context()

    # ---- FP8: Megatron's precision context, as TransformerBlock.forward enters it -----------------
    def _fp8_mode(self):
        """``(outer, per_layer)``: Megatron's split. Delayed scaling enters one context around the
        whole layer loop (``outer``); every other recipe one per layer (``per_layer``), also inside
        the recompute chunks. Both False without FP8, and ``per_layer`` False with
        ``fp8_experts_only`` (the experts enter it themselves, ``_experts_in_fp8_context``)."""
        cfg = self.config
        if not getattr(cfg, "fp8", None):
            return False, False
        delayed = cfg.fp8_recipe == Fp8Recipe.delayed
        return delayed, not delayed and not getattr(cfg, "fp8_experts_only", False)

    def _layer_fp8_context(self, layer_number: int):
        """Megatron's FP8 context of the layer with global 1-based ``layer_number``
        (``get_fp8_context`` read at call time, so Primus's FP8 patch of it applies; it is a
        no-op for a layer ``first_last_layers_bf16`` keeps in BF16)."""
        return _Scoped(fp8_utils.get_fp8_context(self.config, layer_number - 1))

    def _experts_in_fp8_context(self) -> None:
        """fp8_experts_only: each MoE layer's routed experts (``mlp.experts``) run their forward
        inside their layer's FP8 context; everything else of the layer (attention, dense and shared
        expert MLPs, router, indexer) stays BF16 / FP32. The experts' own forward enters it, so a
        recompute of the layer enters it again."""
        for layer in self.layers:
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            if experts is None or getattr(experts, "_primus_mistral_large4_fp8_scoped", False):
                # none, or already wrapped (a second call must not nest two FP8 contexts)
                continue
            context = functools.partial(self._layer_fp8_context, layer.layer_number)
            experts.forward = functools.partial(_forward_in_context, experts.forward, context)
            experts._primus_mistral_large4_fp8_scoped = True

    def _checkpoint(self, run, *args):
        """Megatron's activation checkpoint of one recompute chunk: TE's under FP8 (it restores the
        FP8 state for the recompute), ``tensor_parallel.checkpoint`` otherwise, as Megatron's
        ``checkpointed_forward`` chooses."""
        if getattr(self.config, "fp8", None):
            if te_checkpoint is None:
                raise RuntimeError("Mistral Large 4: FP8 full recompute needs Transformer Engine")
            return te_checkpoint(
                run,
                self.config.distribute_saved_activations,
                tensor_parallel.random.get_cuda_rng_tracker,
                self.pg_collection.tp,
                *args,
            )
        return tensor_parallel.checkpoint(run, self.config.distribute_saved_activations, *args)

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata=None):
        """TransformerBlock's sharded state dict, with the LeRoPE ``rotary.alpha`` marked as one
        tensor replicated over the pipeline (and virtual pipeline) stages.

        Every stage's block holds the same ``alpha`` (one checkpoint tensor for the whole model): it
        is a frozen buffer (loaded, never trained; ``MistralLarge4RotaryEmbedding``), so the stages'
        copies cannot drift apart.
        Megatron's default makes it a main replica on each stage (replica id ``(0, tp, dp)``), so a
        torch_dist save with PP > 1 fails validation ("Invalid access pattern"). Only the first
        stage's copy is the main replica; the others are replicas (first replica-id element = the
        stage index ``pp_rank + pp_size * vp_stage``)."""
        sharded = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        key = f"{prefix}rotary.alpha"
        sh = sharded.get(key)
        if sh is not None and hasattr(sh, "replica_id"):
            pp = self.pg_collection.pp
            pp_rank, pp_size = get_pg_rank(pp), get_pg_size(pp)
            stage = pp_rank + pp_size * int(self.vp_stage or 0)
            rid = tuple(sh.replica_id) if isinstance(sh.replica_id, tuple) else (sh.replica_id,)
            sh.replica_id = (stage,) + rid[1:]
        return sharded

    # ---- pipeline carrier of the shared KV latent ------------------------------
    def _set_source_position(self) -> None:
        """Where this stage's layers sit around the KV source layer, computed once at build
        (``shared_kv_layer`` and ``layer_indices`` do not change): the source ran before the stage /
        by its end; both False without sharing or layers."""
        has_source = self.shared_kv_layer is not None and bool(self.layer_indices)
        self._source_ran_before_stage = has_source and self.layer_indices[0] > self.shared_kv_layer
        self._source_ran_by_stage_end = has_source and self.layer_indices[-1] >= self.shared_kv_layer

    def _check_latent_reachable(self) -> None:
        """At build: every consumer layer of this stage (or virtual stage) can read the shared
        latent, either from the source layer earlier in this stage or from the P2P carrier when the
        source ran on an earlier stage. ``layer_indices`` are the layers this stage built, so the
        check holds for any split: an even or uneven one (``decoder_first/last_pipeline_num_layers``,
        ``pipeline_model_parallel_layout``) and interleaved (VPP) chunks, which the schedule runs
        in layer order (chunk ``(rank p, vp v)`` sends to ``(p + 1, v)``, the last rank's to
        ``(0, v + 1)``), so the latent travels in the P2P tensor of every transfer after the source."""
        src = self.shared_kv_layer
        # stage-level facts: the source is in this stage, or the carrier brings its latent here
        if (
            src is None
            or src in self.layer_indices
            or (self.kv_carrier_needed and self._source_ran_before_stage)
        ):
            return
        consumer = next(
            (i for i in self.layer_indices if i > src and self.config.kv_source_layer(i) == src), None
        )
        if consumer is not None:
            raise RuntimeError(
                f"Mistral Large 4: layer {consumer} reads layer {src}'s KV latent, which "
                "runs on another pipeline stage, but this layout does not carry the latent between "
                "stages (kv_carrier_needed is False)"
            )

    def _pack_latent(self, latent, s, b, h):
        """``[s, b, r]`` latent -> ``[n, b, h]`` rows, each sample's ``s * r`` values dense, the
        tail of the last row zero (``n = kv_carrier_rows(s, r, h)``)."""
        if latent.size(0) != s or latent.size(1) != b:
            raise RuntimeError(
                f"Mistral Large 4 PP carrier: latent {tuple(latent.shape)} does not match hidden [{s}, {b}, {h}]"
            )
        n = kv_carrier_rows(s, latent.size(-1), h)
        flat = latent.transpose(0, 1).reshape(b, -1)  # [b, s * r]
        pad = n * h - flat.size(1)
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        return flat.view(b, n, h).transpose(0, 1)

    def _unpack_latent(self, rows, s):
        """Inverse of ``_pack_latent``: ``[n, b, h]`` rows -> ``[s, b, r]`` latent."""
        r = int(self.config.kv_lora_rank)
        b = rows.size(1)
        flat = rows.transpose(0, 1).reshape(b, -1)[:, : s * r]
        return flat.view(b, s, r).transpose(0, 1)

    def _expected_local_seq(self):
        """The stage-local sequence rows of the P2P tensor: ``pp_carrier_seq_length // cp``
        (``// tp`` with sequence parallelism; the builder sets it to ``args.seq_length``), or None when the length is not fixed (``variable_seq_lengths``) or
        not known (``pp_carrier_seq_length`` unset)."""
        cfg = self.config
        seq = getattr(cfg, "pp_carrier_seq_length", None)
        if not seq or getattr(cfg, "variable_seq_lengths", False):
            return None
        return int(seq) // (self.pg_collection.cp.size() * self._sp_tp())

    def _sp_tp(self) -> int:
        """The TP size the sequence is split by: TP with sequence parallelism, else 1
        (``pg_collection`` is set by ``TransformerBlock.__init__``)."""
        return self.pg_collection.tp.size() if self.config.sequence_parallel else 1

    def _split_input(self, x):
        """(hidden, latent) from the received P2P tensor; latent None when the source layer has
        not run before this stage (the carrier's rows are then zeros). A stage that builds no
        layers forwards the received latent unchanged (zeros or the source's)."""
        if not self.kv_carrier_needed or self.pre_process:
            return x, None
        total, h = x.size(0), x.size(-1)
        r = int(self.config.kv_lora_rank)
        s = self._expected_local_seq()
        if s is None:
            # no fixed sequence length (variable_seq_lengths, or a config built without args):
            # s + ceil(s * r / h) == total: s is the largest s with that sum (unique, as rows grow with s)
            s = (total * h) // (h + r)
            while s > 0 and s + kv_carrier_rows(s, r, h) > total:
                s -= 1
        if s <= 0 or s + kv_carrier_rows(s, r, h) != total:
            raise RuntimeError(
                f"Mistral Large 4 PP carrier: received first dim {total}, expected s + ceil(s * {r} / {h}) "
                f"with stage-local s={s} (hidden rows followed by the shared KV latent): the "
                "megatron.mistral_large4.pp_tensor_shape patch did not size this P2P tensor"
            )
        if not self.layer_indices or self._source_ran_before_stage:
            return x[:s], self._unpack_latent(x[s:], s)
        return x[:s], None

    def _join_output(self, h, latent):
        """The P2P tensor to send: hidden states, then the densely packed latent; zero rows while
        the source layer has not run yet; an error if it ran and the latent is missing."""
        if not self.kv_carrier_needed or self.post_process:
            return h
        if self._source_ran_by_stage_end and latent is None:
            raise RuntimeError(
                f"Mistral Large 4 PP carrier: layer {self.shared_kv_layer}'s latent should reach later stages "
                "but this stage has none to send"
            )
        s, b, width = h.size(0), h.size(1), h.size(-1)
        if latent is None:
            rows = h.new_zeros((kv_carrier_rows(s, self.config.kv_lora_rank, width), b, width))
        else:
            rows = self._pack_latent(latent.to(h.dtype), s, b, width)
        return torch.cat((h, rows), dim=0)

    # ---- forward ---------------------------------------------------------------
    _POSITION_IDS_ERROR = (
        "Mistral Large 4 derives rope / SSMax positions itself (0..s-1 per sequence, or per "
        "document with packed THD sequences); position_ids that differ from them (reset_position_ids "
        "without packing) are not supported"
    )
    _SPARSE_MASK_ERROR = (
        "Mistral Large 4 sparse DSA attention (sequence > index_topk) takes only a causal mask; "
        "reset_attention_mask / custom masks are not supported there"
    )

    # check_position_layout guarantees that positions and masks are this block's own: it
    # refuses reset_position_ids / reset_attention_mask without packed sequences when the model
    # is built (the only Megatron settings that make them differ). The checks below are a one-time host sanity check per
    # block (first micro-batch that has the input): a Python error with the reason, and no
    # per-micro-batch device-to-host sync.
    @staticmethod
    def _assert(ok: torch.Tensor, message: str) -> None:
        """``ok`` (a bool tensor) must be True; checked on the host, a Python error otherwise."""
        if not bool(ok):
            raise NotImplementedError(message)

    @classmethod
    def _check_position_ids(cls, position_ids, pos):
        """The rope / SSMax positions are this block's own (``positions_for``: arange, its CP
        slice, or per document for THD). Refuse position ids that differ from them (e.g.
        ``reset_position_ids`` without THD packing) instead of silently using other phases.
        Every sample of the given batch is checked."""
        if position_ids is None:
            return
        ids = position_ids.reshape(-1, position_ids.size(-1))
        if ids.size(-1) != pos.numel():
            raise NotImplementedError(cls._POSITION_IDS_ERROR)
        cls._assert((ids == pos.to(device=ids.device, dtype=ids.dtype)).all(), cls._POSITION_IDS_ERROR)

    @classmethod
    def _check_sparse_mask(cls, attention_mask, s):
        """The sparse DSA path applies the causal top-k mask itself: only a plain causal
        ``attention_mask`` (Megatron's: True = masked) is accepted there (no reset_attention_mask).
        Every sample of the given batch is checked.

        No [s, s] causal tensor is built: row ``i`` is causal iff it masks exactly ``s - 1 - i``
        keys and its first masked key is ``i + 1`` (then keys ``i+1..s-1`` are masked and
        ``0..i`` are not). Both are row reductions over a zero-copy uint8 view of a bool mask, so
        the check adds O(b * s) memory, not O(s^2). A non-bool mask is accepted as Megatron's
        "nonzero = masked" and needs one bool copy of it (Megatron's masks are bool)."""
        if attention_mask is None:
            return
        if attention_mask.size(-1) != s or attention_mask.size(-2) != s:
            raise NotImplementedError(
                f"Mistral Large 4 sparse DSA attention: attention_mask of shape {tuple(attention_mask.shape)}, "
                f"sequence {s}"
            )
        m = attention_mask.bool()
        u = m.view(torch.uint8)
        rows = torch.arange(s, device=m.device)
        count_ok = (u.sum(-1, dtype=torch.int32) == (s - 1 - rows).to(torch.int32)).all()
        first = u.argmax(-1)  # first masked key (0 for a row with none)
        first_ok = (first == torch.where(rows < s - 1, rows + 1, 0)).all()
        cls._assert(count_ok & first_ok, cls._SPARSE_MASK_ERROR)

    def _context(self, hidden_states, packed_seq_params, position_ids=None, attention_mask=None):
        cfg = self.config
        s = hidden_states.size(0)
        full = s * self._sp_tp()  # this CP rank's rows, after the SP gather
        cp = self.pg_collection.cp
        cp_size = cp.size()
        pos = positions_for(full, hidden_states.device, cp if cp_size > 1 else None, packed_seq_params)
        if (
            packed_seq_params is None
            and cp_size == 1
            and position_ids is not None
            and not getattr(self, "_checked_positions", False)
        ):
            # one-time sanity check (see _assert): check_position_layout is the guarantee
            self._check_position_ids(position_ids, pos)
            self._checked_positions = True
        # YaRN x exp(alpha), computed once: the eager table and the fused LeRoPE kernel
        # (config.fused_lerope, which computes the angles itself) use the same values. The eager
        # table is built only when attention._rope reads it (not on the fused kernel's path)
        inv_freq = freqs = None
        if self.rotary.dim:
            inv_freq = self.rotary.scaled_inv_freq()
            if not (cfg.fused_lerope and fused_lerope_available(hidden_states)):
                freqs = self.rotary.freqs(pos, inv_freq)
        # THD: each document attends only to itself, so the longest document decides. Megatron's
        # PackedSeqParams carries it as a host int; a device tensor would cost one sync here
        max_seqlen_q = getattr(packed_seq_params, "max_seqlen_q", None)
        max_seqlen = int(max_seqlen_q) if max_seqlen_q is not None else 0
        if max_seqlen <= 0:
            max_seqlen = full * cp_size
        sparse = max_seqlen > int(cfg.index_topk)
        if sparse:
            if cp_size > 1:
                raise NotImplementedError(
                    "Mistral Large 4 DSA sparse attention (sequence > index_topk) with context parallelism is "
                    "not supported; use context_parallel_size 1 or seq_length <= index_topk"
                )
            # one-time sanity check on the first sparse micro-batch that carries a mask (see _assert)
            if attention_mask is not None and not getattr(self, "_checked_sparse_mask", False):
                self._check_sparse_mask(attention_mask, full)
                self._checked_sparse_mask = True
            if self._stage_starts_on_shared:
                raise RuntimeError(
                    "Mistral Large 4: a pipeline stage starting on a 'shared' indexer layer cannot "
                    "run sparse attention; start each stage on a full-indexer layer"
                )
            if not getattr(self, "_logged_sparse", False):
                self._logged_sparse = True
                log_single_rank(
                    logger,
                    logging.INFO,
                    f"[Mistral-Large-4] DSA sparse attention: sequence {max_seqlen} > index_topk {cfg.index_topk}",
                )
        # log(pos + 1) in fp32 once per forward: every layer's and indexer's SSMax reads it
        log_pos = (pos.float() + 1.0).log()
        return {
            "positions": pos,
            "log_pos": log_pos,
            "freqs": freqs,
            "inv_freq": inv_freq,
            # created here so that every layer (also through _local_ctx's copy on another device,
            # transformer/mistral_large4/attention.py) writes into the same dicts
            "topk": {},
            "keep": {},
            "sparse": sparse,
        }

    def _run_layer(self, layer, h, latent, ctx, attention_mask, packed_seq_params, padding_mask):
        attn = layer.self_attention
        attn.set_forward_context(ctx, latent if attn.consumes_kv else None)
        try:
            out, _ = layer(
                hidden_states=h,
                attention_mask=attention_mask,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
            )
            new_latent = attn.latent_out if attn.stores_kv else None
        finally:
            # also on an exception: no per-forward tensors stay attached to the module
            attn.latent_out = None
            attn.set_forward_context(None)
        return out, new_latent

    def _chunks(self):
        """``(local layer indices, recompute)`` pairs, each run as one unit: recompute chunks
        (Megatron's uniform / block methods) or single layers; ``recompute`` says whether the unit
        is checkpointed."""
        n = len(self.layers)
        cfg = self.config
        if not (cfg.recompute_granularity == "full" and self.training):
            return [([i], False) for i in range(n)]
        num = int(cfg.recompute_num_layers)
        if cfg.recompute_method == "uniform":
            return [(list(range(i, min(i + num, n))), True) for i in range(0, n, num)]
        return [([i], i < num) for i in range(n)]  # block: the first num layers of the stage

    def _plan(self):
        """``_chunks()`` with, per chunk, its layers, whether one consumes / stores the shared
        latent, and the top-k sources it reads from earlier chunks. Build-time facts only
        (layers, recompute settings), so computed once per mode (train / eval) and cached."""
        cache = self.__dict__.setdefault("_plan_cache", {})
        key = bool(self.training)
        if key not in cache:
            plan = []
            for idxs, recompute in self._chunks():
                layers = [self.layers[i] for i in idxs]
                attns = [layer.self_attention for layer in layers]
                own = {a.layer_idx for a in attns}
                plan.append(
                    (
                        layers,
                        recompute,
                        any(a.consumes_kv for a in attns),
                        any(a.stores_kv for a in attns),
                        tuple(sorted({a.index_source_idx for a in attns} - own)),
                    )
                )
            cache[key] = plan
        return cache[key]

    def forward(
        self,
        hidden_states,
        attention_mask,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        inference_context=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        padding_mask=None,
        extract_layer_indices=None,
        position_ids=None,
        *,
        inference_params=None,
        dynamic_inference_decode_only=None,
    ):
        if inference_context is not None or inference_params is not None:
            raise NotImplementedError("Mistral Large 4: KV-cache inference is not supported")
        if context is not None or context_mask is not None:
            raise NotImplementedError("Mistral Large 4 is decoder-only: no cross-attention context")
        if any(t is not None for t in (rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin)):
            raise ValueError("Mistral Large 4 computes its own YaRN + LeRoPE rope: no rotary_pos_* inputs")
        if attention_bias is not None or sequence_len_offset is not None:
            raise NotImplementedError(
                "Mistral Large 4: attention_bias / sequence_len_offset are not supported"
            )
        if extract_layer_indices:
            raise NotImplementedError("Mistral Large 4: extract_layer_indices is not supported")
        if not self.pre_process:
            hidden_states = self.input_tensor
        hidden_states, latent = self._split_input(hidden_states)
        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        ctx = self._context(hidden_states, packed_seq_params, position_ids, attention_mask)
        rng = (
            tensor_parallel.get_cuda_rng_tracker().fork() if self.config.sequence_parallel else nullcontext()
        )
        outer_fp8, per_layer_fp8 = self._fp8_mode()
        outer = _Scoped(fp8_utils.get_fp8_context(self.config)) if outer_fp8 else nullcontext()
        with rng, outer:
            for layers, recompute, consumes, stores, sources in self._plan():
                # top-k of earlier chunks that this chunk's shared layers reuse: captured now, and
                # restored when run() starts, so a full-recompute backward (chunks recomputed last
                # first, after later full layers replaced ctx's one entry) sees the same top-k
                incoming = {k: ctx["topk"][k] for k in sources if k in ctx["topk"]}

                def run(h, *lat, _layers=layers, _stores=stores, _incoming=incoming):
                    lat = lat[0] if lat else None
                    if any(ctx["topk"].get(k) is not t for k, t in _incoming.items()):
                        ctx["topk"].clear()
                        ctx["keep"].clear()
                        ctx["topk"].update(_incoming)  # the keep mask is rebuilt from it
                    for layer in _layers:
                        # per layer, as Megatron's layer loop and its recompute chunks enter it: run is
                        # also what a recompute replays, so the recomputed layer is in it too
                        fp8 = self._layer_fp8_context(layer.layer_number) if per_layer_fp8 else nullcontext()
                        with fp8:
                            h, new_lat = self._run_layer(
                                layer, h, lat, ctx, attention_mask, packed_seq_params, padding_mask
                            )
                        if new_lat is not None:  # a layer that stores its latent (_run_layer)
                            lat = new_lat
                    return (h, lat) if _stores else h

                args = (hidden_states, latent) if consumes and latent is not None else (hidden_states,)
                if recompute:
                    out = self._checkpoint(run, *args)
                else:
                    out = run(*args)
                if stores:
                    hidden_states, latent = out
                else:
                    hidden_states = out
        if self.final_layernorm is not None:
            hidden_states = self.final_layernorm(hidden_states)
        out = self._join_output(hidden_states, latent)
        if (
            out is hidden_states
            and not self.pre_process
            and len(self.layers) == 0
            and self.final_layernorm is None
        ):
            # empty pass-through stage returning the received tensor itself (no carrier rows were
            # joined, which make a new tensor): do not return the P2P buffer (the schedule reuses
            # / frees it)
            out = out.clone()
        return make_viewless_tensor(inp=out, requires_grad=True, keep_graph=True)
