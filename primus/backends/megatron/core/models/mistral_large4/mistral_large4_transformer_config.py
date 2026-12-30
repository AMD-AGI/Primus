###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``mistral_large4_text``) transformer config.

An ``MLATransformerConfig`` (MLA without Q-LoRA, YaRN rope applied interleaved) with the
per-layer patterns of the released checkpoint:

* ``no_rope_layers`` (1 = rope, 0 = NoPE; HF convention): on a NoPE layer the MLA has
  ``qk_pos_emb_head_dim = 0`` and ``qk_head_dim = qk_head_dim + qk_pos_emb_head_dim``;
* ``indexer_types`` ("full" / "shared"): a shared layer reuses the DSA top-k indices of the
  previous full layer;
* ``kv_source_layers``: a layer whose source is another layer reuses that layer's normalized
  latent KV instead of computing its own;
* SSMax (learned per-head ``s * log(pos + 1) + b`` query scale), LeRoPE (per-frequency
  ``exp(alpha)`` on the rope inverse frequencies; alpha learned in the release's pretraining, a
  frozen buffer here) and the final logit softcap.

Per-layer lists longer than ``num_layers`` are cut to their prefix, so a depth-reduced run
(``--num_layers 4``) keeps the released pattern of its first layers.
"""

from __future__ import annotations

import copy
import logging
import math
import warnings
from dataclasses import dataclass
from typing import List, Optional, Union

from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.utils import log_single_rank

from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    DEFAULT_FIRST_K_DENSE_REPLACE,
    INDEXER_FULL,
    INDEXER_SHARED,
    check_kv_sources,
    check_layer_list,
    first_k_dense_count,
    kv_carrier_needed,
    kv_sharing_active,
    moe_layer_freq_list,
    normalize_layer_list,
    whole_number,
)
from primus.core.utils.flag_utils import bool_flag, is_unset

logger = logging.getLogger(__name__)

__all__ = [
    "MistralLarge4TransformerConfig",
    "kv_carrier_needed",
    "kv_sharing_active",
    "moe_layer_freq_list",
    "normalize_layer_list",
]


@dataclass
class MistralLarge4TransformerConfig(MLATransformerConfig):
    """Config for the Mistral Large 4 text decoder."""

    # no Q-LoRA (MLATransformerConfig defaults to 512; __post_init__ refuses any other value)
    q_lora_rank: Optional[int] = None
    # 1 = the layer applies rope, 0 = NoPE (HF ``no_rope_layers``).
    no_rope_layers: Optional[Union[str, List[int]]] = None
    # "full" or "shared" per layer (HF ``indexer_types``).
    indexer_types: Optional[Union[str, List[str]]] = None
    # The layer whose latent KV a layer uses (HF ``kv_source_layers``).
    kv_source_layers: Optional[Union[str, List[int]]] = None

    # DSA lightning indexer (Mistral variant: input LayerNorm, own SSMax, no Hadamard)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_norm_eps: float = 1e-6
    # accept sparse attention (sequence > index_topk) with an indexer that was never loaded (its
    # init values): code-path tests only, the selection is then random and does not train
    allow_untrained_indexer: bool = False

    # rope through the fused LeRoPE kernel (transformer/mistral_large4/lerope_kernel.py): the angles
    # are computed in the kernel from the positions and YaRN x exp(alpha) (alpha: a frozen buffer);
    # False (or a CPU tensor): the eager path with the precomputed table. The training preset
    # (mistral_large4_base.yaml) turns it on; a config built without it (the converter, CPU tests)
    # keeps the eager reference, which needs no Triton
    fused_lerope: bool = False

    # FP8 (fp8 set) on the routed experts only: the experts-only selection. Each MoE layer's routed
    # experts run inside their layer's FP8 context; attention, the dense and shared-expert MLPs, the
    # router and the indexer stay BF16 / FP32. False: the whole layer is in the context (Megatron's
    # default), with the router, the indexer and the core attention kept out as in BF16 training
    fp8_experts_only: bool = False

    # final logits: cap * tanh(logits / cap)
    final_logit_softcapping: Optional[float] = None

    # dense MLP on the first layers
    first_k_dense_replace: int = DEFAULT_FIRST_K_DENSE_REPLACE

    # the training sequence length (args.seq_length, set by the builder): with KV sharing across
    # pipeline stages a stage checks the received P2P tensor against it (decoder block
    # _split_input). None: not known (a config built without args), the check is skipped.
    pp_carrier_seq_length: Optional[int] = None

    # the one layer whose latent other layers reuse (KV sharing), or None: derived from
    # kv_source_layers in __post_init__. A plain class attribute (no annotation), not a dataclass
    # field: Config(**asdict(cfg)) round-trips, and every new instance derives it again
    _shared_kv_layer = None
    # The NoPE layers' config (layer_config) is cached in the plain instance attributes
    # _nope_config (on the owner) and _nope_owner (on the NoPE copy). They are not dataclass
    # fields: the two point at each other, and dataclasses.asdict / astuple (which Megatron calls
    # on configs) recurse into every field.

    def __post_init__(self) -> None:
        # always MLA (the builder constructs it from args with the flag off, see builders: not a
        # user setting, so not logged)
        self.multi_latent_attention = True
        # per-layer torch_dist keys (decoder.layers.<i>.*): the layers differ in shape (NoPE kv_a /
        # kv_b, KV-sharing consumers without kv_a, shared-indexer layers without an indexer, dense
        # layer 0), so they cannot be stacked along a layer axis
        # (Megatron's default is False, so an explicit False cannot be told from the default: the
        # value is fixed for this model, and the change is logged so a resume of a stacked-layout
        # checkpoint that fails on missing keys points here)
        if not self.hetereogenous_dist_checkpoint:
            log_single_rank(
                logger,
                logging.INFO,
                "Mistral Large 4: hetereogenous_dist_checkpoint set to True (per-layer torch_dist keys: "
                "the layers differ in shape); a stacked-layout checkpoint of this model does not load",
            )
        self.hetereogenous_dist_checkpoint = True
        # a string from an env-substituted override ('no', 'off', '0') is read strictly, not by
        # truthiness: the frozen-indexer check (MistralLarge4Attention) reads this bool
        self.allow_untrained_indexer = bool_flag(
            self.allow_untrained_indexer, "allow_untrained_indexer", False
        )
        # the same for the rope kernel switch (attention._rope and the block read it as a bool)
        self.fused_lerope = bool_flag(self.fused_lerope, "fused_lerope", False)
        self.fp8_experts_only = bool_flag(self.fp8_experts_only, "fp8_experts_only", False)
        # the indexer's sizes, read as ints by the block, the attention and the builders' checks: a
        # clear config error here instead of a TypeError there (None / blank / "x" / 2.5 / bool
        # refused). The layout helpers' whole-number rule (whole_number, as for num_layers and
        # first_k_dense_replace): an env-substituted "2048" is 2048
        for name in ("index_topk", "index_n_heads", "index_head_dim"):
            raw = getattr(self, name)
            value = None if is_unset(raw) else whole_number(raw)
            if value is None or value <= 0:
                raise ValueError(f"Mistral Large 4: {name} must be a whole number > 0, not {raw!r}")
            setattr(self, name, value)
        # the indexer LayerNorms' epsilon: a finite number > 0, stored as a float
        raw = self.index_norm_eps
        try:
            eps = None if is_unset(raw) or isinstance(raw, bool) else float(raw)
        except (TypeError, ValueError):
            eps = None
        if eps is None or not (math.isfinite(eps) and eps > 0):
            raise ValueError(f"Mistral Large 4: index_norm_eps must be a finite number > 0, not {raw!r}")
        self.index_norm_eps = eps
        # the layout helpers' whole-number rule (an env-substituted "4" is 4; 4.7 is refused), written
        # back so Megatron and later readers see an int
        n = whole_number(self.num_layers)
        if n is None or n <= 0:
            raise ValueError(
                f"Mistral Large 4: num_layers must be a whole number > 0, not {self.num_layers!r}"
            )
        self.num_layers = n
        # the one parsing rule of the layout helpers (None / blank: the release's 1; integral only)
        k = first_k_dense_count(self.first_k_dense_replace)
        if not 0 <= k <= n:
            raise ValueError(f"Mistral Large 4: first_k_dense_replace {k} must be in [0, num_layers={n}]")
        self.first_k_dense_replace = k
        self.no_rope_layers = normalize_layer_list(self.no_rope_layers, n, "no_rope_layers", int, 1)
        self.indexer_types = normalize_layer_list(self.indexer_types, n, "indexer_types", str, INDEXER_FULL)
        self.kv_source_layers = normalize_layer_list(
            self.kv_source_layers, n, "kv_source_layers", int, lambda i: i
        )
        check_layer_list("no_rope_layers", self.no_rope_layers)  # 0 / 1 only (2 is not "rope")
        check_layer_list("indexer_types", self.indexer_types)  # also: layer 0 is not "shared"
        check_kv_sources(self.kv_source_layers, self.no_rope_layers)
        sources = sorted({s for i, s in enumerate(self.kv_source_layers) if s != i})
        # the one layer whose latent other layers reuse (shared_kv_layer); checked just below
        self._shared_kv_layer = sources[0] if sources else None
        if len(sources) > 1:
            # the decoder block (and its pipeline carrier) holds the latent of one source layer
            raise NotImplementedError(
                f"Mistral Large 4: KV sharing from more than one source layer ({sources}) is not supported; "
                "the decoder block carries the latent of one source layer"
            )
        cap = self.final_logit_softcapping
        if is_unset(cap) or (isinstance(cap, str) and cap.strip().lower() in ("none", "null", "~")):
            cap = None  # an unset env-substituted value, or a YAML null spelling (as the layout lists)
        if cap is None:
            # the release caps at 30 (its preset and the converter set it): a config without it trains
            # uncapped logits, a deliberate experiment, so a warning and not an error. Inside the
            # dataclass __post_init__ every construction shares one warning location, so Python's
            # default filter shows it once per process
            warnings.warn(
                "Mistral Large 4: final_logit_softcapping is unset, the logits are not softcapped "
                "(the release uses 30.0)",
                stacklevel=2,
            )
        else:
            if isinstance(cap, bool):
                raise ValueError(f"Mistral Large 4: final_logit_softcapping {cap!r} is not a number")
            try:
                value = float(cap)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Mistral Large 4: final_logit_softcapping {cap!r} is not a number") from e
            if not (math.isfinite(value) and value > 0):
                raise ValueError(
                    f"Mistral Large 4: final_logit_softcapping must be a finite number > 0 or None (unset), "
                    f"not {cap!r}"
                )
            cap = value  # stored as a float: softcap divides the logits by it
        self.final_logit_softcapping = cap
        if self.q_lora_rank is not None:
            raise ValueError("Mistral Large 4 has no Q-LoRA: q_lora_rank must be None")
        # parsed as a number: None or blank text (unset) is 0, an env-substituted "0" / "0.0" is 0,
        # a bool is refused (as for final_logit_softcapping)
        raw = self.mscale_all_dim
        if isinstance(raw, bool):
            raise ValueError(f"Mistral Large 4: mscale_all_dim {raw!r} is not a number")
        try:
            mscale_all_dim = 0.0 if is_unset(raw) else float(raw)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Mistral Large 4: mscale_all_dim {self.mscale_all_dim!r} is not a number"
            ) from e
        if mscale_all_dim:
            raise ValueError("Mistral Large 4 applies no YaRN softmax mscale: mscale_all_dim must be 0")
        self.mscale_all_dim = mscale_all_dim
        # parsed and stored as a bool (as allow_untrained_indexer / fused_lerope above): Megatron's MLA
        # reads it by truthiness, so an env-substituted "no" must become False, not stay a string
        self.apply_rope_fusion = bool_flag(self.apply_rope_fusion, "apply_rope_fusion", False)
        if self.apply_rope_fusion:
            # refused here with this model's reason (Megatron's own check would see the rope_type
            # the builder sets only after the build, and name YaRN, which this model does use)
            raise ValueError(
                "Mistral Large 4 applies its own YaRN + LeRoPE rope (interleaved, per-layer NoPE): "
                "apply_rope_fusion must be false (the preset sets it)"
            )
        if self.rope_type is None:
            # the builder calls core_transformer_config_from_args with rope_type None (Megatron
            # accepts YaRN only with its own MLA class); MLATransformerConfig.__post_init__ then sees
            # this model's rope type, not None
            self.rope_type = "yarn"
        elif self.rope_type != "yarn":
            # another rope type would make MLATransformerConfig build another rope / softmax-scale
            # branch than the YaRN + LeRoPE table the model applies
            raise ValueError(
                f"Mistral Large 4 uses YaRN + LeRoPE rope: rope_type must be 'yarn' (or unset), not {self.rope_type!r}"
            )
        super().__post_init__()

    # ---- per-layer helpers (0-based layer index) ----------------------------
    def _check_layer_idx(self, layer_idx: int) -> int:
        """A 0-based layer index in ``[0, num_layers)``; Python's negative indexing would silently
        pick a layer from the end."""
        if not 0 <= layer_idx < len(self.indexer_types):
            raise IndexError(
                f"Mistral Large 4: layer index {layer_idx} is outside [0, {len(self.indexer_types)}) "
                "(0-based; Megatron's layer_number is 1-based)"
            )
        return layer_idx

    def uses_rope(self, layer_idx: int) -> bool:
        return bool(self.no_rope_layers[self._check_layer_idx(layer_idx)])

    def index_source_layer(self, layer_idx: int) -> int:
        """The full layer whose top-k a layer uses (itself for a full layer)."""
        i = self._check_layer_idx(layer_idx)
        while self.indexer_types[i] == INDEXER_SHARED:
            i -= 1
        return i

    def kv_source_layer(self, layer_idx: int) -> int:
        """The layer whose latent layer ``layer_idx`` uses (itself unless it reuses one)."""
        return self.kv_source_layers[self._check_layer_idx(layer_idx)]

    def stores_kv(self, layer_idx: int) -> bool:
        """Whether layer ``layer_idx`` keeps its latent for later layers: it is the one KV source
        layer (``shared_kv_layer``, found and checked in ``__post_init__``)."""
        return self._check_layer_idx(layer_idx) == self._shared_kv_layer

    @property
    def shared_kv_layer(self) -> Optional[int]:
        """The one layer whose latent other layers reuse, or None (computed in ``__post_init__``)."""
        return self._shared_kv_layer

    def layer_config(self, layer_idx: int) -> "MistralLarge4TransformerConfig":
        """This config with the MLA head split of layer ``layer_idx`` (NoPE: all dims content).
        Rope layers get this config itself; every NoPE layer gets one shared NoPE copy (the NoPE
        layers share one config object as the rope layers do), re-synced with this config on each
        call. Called on that NoPE copy, the lookup goes through the config that built it, so a rope
        layer gets the model config, not the copy's zero rope dims."""
        owner = self.__dict__.get("_nope_owner")
        if owner is not None and owner is not self:
            return owner.layer_config(layer_idx)
        if self.uses_rope(layer_idx) or not self.qk_pos_emb_head_dim:
            return self
        # a copy of this config (copy.copy shares the cached object) builds its own: the cache
        # belongs to the config that built it (_nope_owner)
        cached = self.__dict__.get("_nope_config")
        if cached is None or cached.__dict__.get("_nope_owner") is not self:
            cached = copy.copy(self)
            self._nope_config = cached
        cfg = cached
        # re-synced from this config on every call: an attribute set on the model config after the
        # first call (e.g. by Megatron's training setup) reaches the NoPE layers built later too
        cfg.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in ("_nope_config", "_nope_owner")}
        )
        cfg._nope_owner = self
        cfg.qk_head_dim = self.qk_head_dim + self.qk_pos_emb_head_dim
        cfg.qk_pos_emb_head_dim = 0
        # MLA builds its own (unused here) rope table from the config; with no rope dims a plain
        # rope table of size 0 is built instead of YaRN's, which cannot be sliced per CP rank
        cfg.rope_type = "rope"
        return cfg
