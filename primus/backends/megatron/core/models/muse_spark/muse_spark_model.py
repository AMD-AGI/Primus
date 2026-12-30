###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark text model: Megatron ``GPTModel`` with an embedding norm and a soft-capped head.

* The embedding output passes through a weightless RMSNorm (eps =
  ``config.layernorm_epsilon``, i.e. Megatron's ``--norm-epsilon``), as HF
  ``MuseSparkTextNormedEmbedding`` does. Megatron's embedding applies dropout
  before it returns, so the norm runs *after* embedding dropout (HF: norm, no
  dropout). This matches HF only with ``hidden_dropout == 0`` (the presets' value);
  a non-zero ``hidden_dropout`` is rejected by ``MuseSparkTransformerConfig`` (on every
  rank, before the build) when ``embedding_norm`` is set.
* The untied output logits become
  ``final_logit_softcapping * tanh(logits * output_logit_multiplier / final_logit_softcapping)``
  (only the multiplier when ``final_logit_softcapping`` is 0 / unset).

The decoder layers come from the layer spec (see ``muse_spark_layer_specs``);
the final norm is the plain weighted RMSNorm set in the block spec.

With ``muse_spark_vision`` the first pipeline stage also holds the vision tower and its
projector (``self.vision``, ``muse_spark_vision_model.MuseSparkVisionEncoder``);
:meth:`MuseSparkModel.get_image_features` is HF ``get_image_features``'s ``pooler_output``.
:meth:`MuseSparkModel.forward_with_images` is HF ``MuseSparkModel.forward`` with images:
the placeholder ids become token 0 before the embedding lookup, and the image features
replace the image placeholders (``masked_scatter``, batch-major as HF). The training
``forward`` takes images too (``pixel_values`` / ``image_grid_thw``, the same merge on the
first stage), or their features computed beforehand (``image_features``, from
:meth:`MuseSparkModel.image_features_for_decoder`: greedy decoding runs the tower once per
image, not at every step); the tower is frozen unless ``muse_spark_vision_trainable``. A model with the tower must load its
weights: a load that leaves a ``vision.*`` parameter missing raises (a load-state-dict
post hook), so the random init is never used as if converted.
"""

import copy
import re

import torch
from megatron.core.models.common.embeddings.language_model_embedding import (
    LanguageModelEmbedding,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)

from primus.backends.megatron.core.models.muse_spark.model_types import config_flag
from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_config import (
    vision_config_from_text_config,
)
from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_model import (
    MuseSparkVisionEncoder,
)
from primus.backends.megatron.core.models.muse_spark.number_utils import (
    PLACEHOLDER_ID_FIELDS,
    check_placeholder_ids,
    parse_softcap,
)
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    check_vision_fields,
    check_vision_tp,
    cut_for_text_config,
)
from primus.backends.megatron.core.models.muse_spark.vision_grid import host_to_device
from primus.backends.megatron.core.transformer.muse_spark.norms import (
    link_next_norm,
    weightless_rms,
)
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

__all__ = ["MuseSparkModel", "MuseSparkNormedEmbedding", "softcap_logits", "softcap_value"]


def softcap_value(cap):
    """``final_logit_softcapping`` as a float, or None for no cap (None, 0 or ``"0"``).

    Yaml / CLI may give the cap as a numeric string (``"20"``): convert it before the truth
    test, so ``"0"`` disables the cap and ``"20"`` caps at 20.0 (not a TypeError in forward).
    An inf, NaN, negative or bool cap raises ValueError (``parse_softcap``).
    """
    return parse_softcap(cap) or None


def _apply_softcap(logits: torch.Tensor, multiplier: float, cap) -> torch.Tensor:
    """The soft-cap with an already parsed ``cap`` (a float > 0, or None for no cap)."""
    # HF's order (x * m, then / cap): pre-dividing m / cap rounds differently.
    # div_ / tanh_ run in place on the x * m copy to avoid extra logit-sized buffers.
    logits = logits * multiplier
    if cap is not None:
        logits = logits.div_(cap).tanh_() * cap
    return logits


def softcap_logits(logits: torch.Tensor, multiplier: float, cap) -> torch.Tensor:
    """``cap * tanh(logits * multiplier / cap)``; ``cap`` is parsed (:func:`softcap_value`)."""
    return _apply_softcap(logits, multiplier, softcap_value(cap))


class MuseSparkNormedEmbedding(LanguageModelEmbedding):
    """``LanguageModelEmbedding`` followed by a weightless RMSNorm (no new parameters).

    Applied to the built embedding by class swap, so the state-dict keys stay
    ``embedding.word_embeddings.weight``.
    """

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        return weightless_rms(out, self.muse_embed_norm_eps)


def built_module_summary(model) -> str:
    """The classes of the built Muse Spark pieces (the first local decoder layer), e.g.
    ``embedding=MuseSparkNormedEmbedding layer=MuseSparkTransformerLayer attention=...``. The trainer test
    checks this line, so a spec that falls back to Megatron's stock layers is caught."""
    parts = {"embedding": type(getattr(model, "embedding", None)).__name__}
    layers = getattr(getattr(model, "decoder", None), "layers", None) or []
    if layers:
        layer = layers[0]
        mlp = getattr(layer, "mlp", None)
        attention = getattr(layer, "self_attention", None)
        parts.update(
            layer=type(layer).__name__,
            attention=type(attention).__name__,
            residual=type(getattr(layer, "mlp_bda", None)).__name__,
            mlp=type(mlp).__name__,
            router=type(getattr(mlp, "router", None)).__name__,
            experts=type(getattr(mlp, "experts", None)).__name__,
        )
        # the sliding window of the first local layer's core attention (global layer 1 is
        # sliding in every Muse Spark pattern; on later PP stages the first local layer may
        # be a full-attention layer): TE's (left, right); TE stores (-1, 0) for a causal
        # layer without a window, None if the core attention has no window_size attribute
        core = getattr(attention, "core_attention", None)
        window = getattr(core, "window_size", None)
        parts["window"] = None if window is None else tuple(int(w) for w in window)
    return " ".join(f"{k}={v}" for k, v in parts.items())


def _build_vision(config, pg_collection, fields=None, trainable=False):
    """The vision tower + projector beside the text model (see the module docstring), frozen
    unless ``trainable`` (``muse_spark_vision_trainable``). ``fields``: its sizes (None: the
    config's, ``resolve_vision_fields``)."""
    vision = MuseSparkVisionEncoder(
        vision_config_from_text_config(config, fields), pg_collection=pg_collection
    )
    if trainable:
        n = sum(p.numel() for p in vision.parameters())
        warning_rank_0(
            f"[Primus:muse_spark] muse_spark_vision_trainable: the vision tower and projector "
            f"({vision.config.num_layers} layers, {n / 1e9:.2f}B parameters on this rank) are TRAINED on the "
            "first pipeline stage; images reach the training forward as pixel_values / image_grid_thw"
        )
        return vision
    for p in vision.parameters():
        # no gradient: the tower is frozen, and an unused trainable parameter would stall the
        # grad-reduce buckets
        p.requires_grad_(False)
    vision.eval()
    n = sum(p.numel() for p in vision.parameters())  # this rank's share (TP splits linears)
    warning_rank_0(
        f"[Primus:muse_spark] muse_spark_vision is EXPERIMENTAL: it builds the vision tower and projector "
        f"({vision.config.num_layers} layers, {n / 1e9:.2f}B parameters on this rank) FROZEN on the first "
        "pipeline stage (muse_spark_vision_trainable: false): images in the training forward pass through "
        "it, but it is not trained. "
        "Its weights must come from a checkpoint with the vision.* tensors (a conversion with the tower): "
        "a run without a checkpoint is refused before the build, and a load that leaves a vision.* "
        "parameter missing raises. get_image_features / forward_with_images run it"
    )
    return vision


# the vision weights: a ``vision.`` module path part (the model's own keys, or under a wrapper)
_VISION_KEY = re.compile(r"(^|\.)vision\.")


def _require_vision_weights(module, incompatible_keys):
    """Load-state-dict post hook of a model with the vision tower: a load that leaves a
    ``vision.*`` parameter missing raises, under any strictness (the frozen tower would keep
    its random init and look converted in every later save)."""
    missing = [k for k in incompatible_keys.missing_keys if _VISION_KEY.search(k) and "_extra_state" not in k]
    if missing:
        raise RuntimeError(
            f"Muse Spark: the loaded state dict has no weights for {len(missing)} vision tower parameters "
            f"(first: {missing[:3]}). Convert the checkpoint with the tower (muse_spark_vision: true in the "
            "fine-tune config, or convert(vision=True)), or set muse_spark_vision: false"
        )


def _without_attached_vision(model, state_dict):
    """``state_dict`` without the ``vision.*`` entries when the tower was attached for inference
    (``MuseSparkModel.add_vision_tower``); as it is otherwise."""
    if not getattr(model, "muse_spark_vision_attached", False):
        return state_dict
    # prefix-aware (a wrapped model's keys are e.g. module.vision.*)
    return type(state_dict)((k, v) for k, v in state_dict.items() if not _VISION_KEY.search(k))


class MuseSparkModel(GPTModel):
    """GPTModel with the Muse Spark embedding norm and logit soft-cap."""

    def __init__(self, config, *args, **kwargs):
        kwargs.setdefault("position_embedding_type", "rope")
        super().__init__(config, *args, **kwargs)
        if self.pre_process and config.embedding_norm:
            # hidden_dropout == 0 is checked by MuseSparkTransformerConfig.__post_init__ (every rank)
            self.embedding.__class__ = MuseSparkNormedEmbedding
            self.embedding.muse_embed_norm_eps = float(config.layernorm_epsilon)
        if config_flag(config, "muse_spark_compile_norms", False) and config_flag(
            config, "muse_spark_compile_fuse_next_norm", False
        ):
            # each layer's attention residual also computes its pre-MLP norm, and its MoE
            # residual the next local layer's input norm
            layers = getattr(getattr(self, "decoder", None), "layers", None) or []
            for layer in layers:
                link_next_norm(layer.self_attn_bda, layer.pre_mlp_layernorm)
            for layer, nxt in zip(layers, layers[1:]):
                link_next_norm(layer.mlp_bda, nxt.input_layernorm)
        self.vision = None
        self.vision_trainable = bool(
            config_flag(config, "muse_spark_vision", False)
            and config_flag(config, "muse_spark_vision_trainable", False)
        )
        if self.pre_process and config_flag(config, "muse_spark_vision", False):
            self.vision = _build_vision(config, self.pg_collection, trainable=self.vision_trainable)
            self.register_load_state_dict_post_hook(_require_vision_weights)
        self.triton_softcap = config_flag(config, "muse_spark_triton_softcap", False)
        self._muse_defer_softcap = False
        log_rank_0(f"[Primus:muse_spark] built modules: {built_module_summary(self)}")

    def add_vision_tower(self, fields: dict, state_dict, placeholder_ids=None, device=None, dtype=None):
        """Give a model built without the tower (``muse_spark_vision`` off) the frozen vision
        tower, as ``__init__`` builds it with ``muse_spark_vision``, with its weights:
        ``fields`` are its sizes (``vision_fields.vision_fields_from_hf``), cut to the config's
        ``muse_spark_vision_num_layers``; ``state_dict`` holds the tower's weights (keys
        relative to the tower, e.g. ``vision_model.patch_embed.weight``; the converter's image
        hooks map them from the HF checkpoint), required: every parameter must get a weight,
        so a random init is never attached; ``placeholder_ids`` ({config field: id}) are the
        checkpoint's placeholder ids; ``device`` / ``dtype`` place the tower before the load.
        Everything is checked, built and loaded first; the model and its config change only
        when all of it succeeded, so a failed call leaves the model as it was. The model then
        also refuses a later load without ``vision.*`` weights (the post hook ``__init__``
        registers on a model built with the tower; an attached tower is kept across loads
        instead, :meth:`load_state_dict`). Inference only: the Megatron args still say ``muse_spark_vision`` is off, so
        the tower is left out of the model's checkpoints (:meth:`sharded_state_dict`,
        :meth:`state_dict_for_save_checkpoint`), which stay text-only as a rebuild from those args
        expects; build the model with ``muse_spark_vision: true`` to train or save the tower. The
        model's config becomes a copy with the tower's settings; the shared one is unchanged.
        Returns the tower."""
        if not self.pre_process:
            raise RuntimeError("the vision tower lives on the first pipeline stage (it has the embedding)")
        if self.vision is not None:
            raise RuntimeError("this MuseSparkModel already has a vision tower")
        if state_dict is None or not hasattr(state_dict, "keys"):
            raise ValueError(
                "add_vision_tower needs the tower's weights (a state dict): a random tower is never attached"
            )
        # the attach-time state lives on a copy of the config: the original is shared with the
        # decoder layers (and any model rebuilt from it), which must stay text-only
        cfg = copy.copy(self.config)
        fields = check_vision_fields(fields)
        tp = getattr(getattr(self, "pg_collection", None), "tp", None)
        check_vision_tp(cut_for_text_config(fields, cfg), tp.size() if tp is not None else 1)
        ids = {name: getattr(cfg, name) for name in PLACEHOLDER_ID_FIELDS}
        for name in placeholder_ids or {}:
            if name not in ids:
                raise ValueError(f"unknown placeholder id field {name!r} (one of {PLACEHOLDER_ID_FIELDS})")
        ids = check_placeholder_ids({**ids, **(placeholder_ids or {})})
        vision = _build_vision(cfg, self.pg_collection, fields)
        if device is not None or dtype is not None:
            vision.to(device=device, dtype=dtype)
        missing, unexpected = vision.load_state_dict(state_dict, strict=False)
        missing = [k for k in missing if "_extra_state" not in k]
        if missing or unexpected:
            raise RuntimeError(
                f"Muse Spark: the vision weights do not fit the tower: missing {missing[:3]}, "
                f"unexpected {list(unexpected)[:3]}"
            )
        vision.eval()
        # commit: the model's own config copy records the tower, the model holds it and guards its weights
        cfg.muse_spark_vision_fields = fields
        cfg.muse_spark_vision = True
        for name, value in ids.items():
            setattr(cfg, name, value)
        self.config = cfg
        self.vision = vision
        # by an image hook, for inference: not saved (sharded_state_dict), and kept across loads
        # (load_state_dict): its checkpoints are text-only, so no load may require vision.* weights
        self.muse_spark_vision_attached = True
        return vision

    def load_state_dict(self, state_dict, strict: bool = True, *args, **kwargs):
        """``nn.Module.load_state_dict``; with a tower :meth:`add_vision_tower` attached for
        inference, the tower keeps its weights for every ``vision.*`` key the state dict lacks
        (the model's own checkpoints are text-only, :meth:`sharded_state_dict`)."""
        if getattr(self, "muse_spark_vision_attached", False) and self.vision is not None:
            merged = type(state_dict)(state_dict)
            for key, value in self.vision.state_dict(prefix="vision.").items():
                merged.setdefault(key, value)
            state_dict = merged
        return super().load_state_dict(state_dict, strict, *args, **kwargs)

    def sharded_state_dict(self, *args, **kwargs):
        """``GPTModel.sharded_state_dict``, without a tower :meth:`add_vision_tower` attached for
        inference: the model's args say ``muse_spark_vision`` is off, so its checkpoints (and
        the load template) are text-only, as a rebuild from those args expects."""
        sd = super().sharded_state_dict(*args, **kwargs)
        return _without_attached_vision(self, sd)

    def state_dict_for_save_checkpoint(self, *args, **kwargs):
        """The legacy (``ckpt_format: torch``) save's state dict, without an attached tower
        (:meth:`sharded_state_dict`)."""
        sd = super().state_dict_for_save_checkpoint(*args, **kwargs)
        return _without_attached_vision(self, sd)

    def train(self, mode: bool = True):
        """``nn.Module.train``, with a frozen vision tower kept in eval mode (a trainable one
        follows the model)."""
        super().train(mode)
        if self.vision is not None and not getattr(self, "vision_trainable", False):
            self.vision.eval()
        return self

    def get_image_features(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        """The normed features of each image / video (HF ``get_image_features(...).pooler_output``):
        a list of ``(patches / merge**2, hidden_size)`` tensors."""
        if self.vision is None:
            raise RuntimeError(
                "this MuseSparkModel has no vision tower: set muse_spark_vision (built on the first "
                "pipeline stage only)"
            )
        return self.vision.get_image_features(pixel_values, grid_thw)

    @torch.no_grad()
    def image_features_for_decoder(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        """:meth:`get_image_features` in the dtype the decoder input merges them in (the
        embedding's), for ``forward(image_features=...)``: the same decoder input as
        ``forward(pixel_values=..., image_grid_thw=...)`` with the same images, without the tower."""
        if getattr(self.config, "fp32_residual_connection", False):
            dtype = torch.float32
        else:
            dtype = self.embedding.word_embeddings.weight.dtype
        return [f.to(dtype) for f in self.get_image_features(pixel_values, grid_thw)]

    @torch.no_grad()
    def embed_with_images(self, input_ids, pixel_values=None, image_grid_thw=None):
        """The decoder input ``[s, b, h]`` of HF ``MuseSparkModel.forward`` with images, for
        inference (no gradient: it runs under ``torch.no_grad()``): the image placeholder ids
        become token 0 before the lookup, then the image features replace them in batch-major
        order (HF ``masked_scatter`` on ``[b, s, h]``). It runs in eval mode (the caller's mode
        is restored). Video and audio placeholders raise NotImplementedError (not ported)."""
        if not self.pre_process:
            raise RuntimeError("embed_with_images runs on the first pipeline stage (it has the embedding)")
        # inference: the embedding in eval mode (as forward_with_images), the caller's mode restored
        was_training = self.training
        self.eval()
        try:
            return self._embed_with_images(input_ids, pixel_values, image_grid_thw)
        finally:
            self.train(was_training)

    def _embed_with_images(self, input_ids, pixel_values, image_grid_thw):
        cfg = self.config
        if cfg.sequence_parallel or int(getattr(cfg, "context_parallel_size", 1) or 1) > 1:
            # the decoder input here is the whole sequence; SP / CP would need it sharded
            raise RuntimeError(
                "embed_with_images builds the full sequence: run it without sequence_parallel and "
                "with context_parallel_size 1"
            )
        image_id, video_id, audio_id = (
            int(cfg.muse_spark_image_token_id),
            int(cfg.muse_spark_video_token_id),
            int(cfg.muse_spark_audio_token_id),
        )
        if bool(((input_ids == video_id) | (input_ids == audio_id)).any()):
            raise NotImplementedError(
                f"Muse Spark: video ({video_id}) and audio ({audio_id}) placeholders are not ported; "
                "only image placeholders are merged"
            )
        image_mask = input_ids == image_id  # [b, s]
        embeds = self.embedding(input_ids=input_ids.masked_fill(image_mask, 0), position_ids=None)
        n = int(image_mask.sum())
        if pixel_values is None:
            if n:
                raise ValueError(f"{n} image placeholders but no pixel_values")
            return embeds
        if image_grid_thw is None:
            raise ValueError("Muse Spark images need image_grid_thw (frames, rows, columns in patches)")
        per_image = self.get_image_features(pixel_values, image_grid_thw)
        # no image in the batch (image_grid_thw of shape (0, 3)): no features
        feats = torch.cat(per_image, dim=0) if per_image else embeds.new_zeros(0, embeds.shape[-1])
        if feats.shape[0] != n:
            raise ValueError(
                f"Image features and image tokens do not match: tokens {n}, features {feats.shape[0]}"
            )
        if feats.dim() != 2 or feats.shape[-1] != embeds.shape[-1]:
            # masked_scatter reads the source flat: another width would misalign silently
            raise ValueError(
                f"image features have shape {tuple(feats.shape)}, the embeddings' width is {embeds.shape[-1]}"
            )
        merged = embeds.transpose(0, 1).masked_scatter(
            image_mask.unsqueeze(-1), feats.to(device=embeds.device, dtype=embeds.dtype)
        )
        return merged.transpose(0, 1).contiguous()

    def forward_with_images(self, input_ids, pixel_values=None, image_grid_thw=None, vocab_size=None):
        """The logits ``[b, s, vocab]`` of the text after its images (HF
        ``MuseSparkForConditionalGeneration.forward`` without an attention mask), for inference:
        unpadded sequences with positions ``0 .. s-1`` (the RoPE positions come from the
        sequence length, as in training). :meth:`embed_with_images`, then the text decoder.

        * Inference only: it runs under ``torch.no_grad()`` with the model in eval mode (MoE
          routing and the aux-loss tracker as in evaluation); the caller's mode is restored.
        * At TP > 1 the vocab-parallel logits are gathered, so every rank gets the whole
          vocabulary. The width is the model's padded vocabulary (``padded_vocab_size``);
          ``vocab_size`` (HF's ``vocab_size``) cuts the padding rows off, so the logits match
          HF's ``[b, s, vocab_size]``. (The released 202048 is a multiple of 64: no padding.)
        * One pipeline stage (the logits need the last one), no sequence or context parallelism.
        """
        if not (self.pre_process and self.post_process):
            raise RuntimeError("forward_with_images needs the whole model on one pipeline stage")
        # checked before the forward: a bad value costs no decoder pass. The head (or, with tied
        # embeddings, the embedding table) is vocab-parallel: this rank holds rows / TP of the
        # vocabulary, and the logits this method returns are the whole vocabulary (gathered
        # here with parallel_output, by the output layer without it)
        head = getattr(getattr(self, "output_layer", None), "weight", None)
        if head is None:
            # tied embeddings: the head is the (vocab-parallel) embedding table
            head = getattr(getattr(getattr(self, "embedding", None), "word_embeddings", None), "weight", None)
        tp = getattr(getattr(self, "pg_collection", None), "tp", None)
        if vocab_size is not None and head is not None:
            self._check_vocab_size(vocab_size, head.shape[0] * (tp.size() if tp is not None else 1))
        was_training = self.training
        try:
            self.eval()
            with torch.no_grad():
                s = input_ids.shape[1]
                position_ids = torch.arange(s, device=input_ids.device).unsqueeze(0).expand_as(input_ids)
                decoder_input = self.embed_with_images(input_ids, pixel_values, image_grid_thw)
                logits = self(input_ids, position_ids, None, decoder_input=decoder_input)
                if self.parallel_output and tp is not None and tp.size() > 1:
                    logits = gather_from_tensor_model_parallel_region(logits, group=tp)
        finally:
            self.train(was_training)
        if vocab_size is not None:
            self._check_vocab_size(vocab_size, logits.shape[-1])
            logits = logits[..., :vocab_size]
        return logits

    @staticmethod
    def _check_vocab_size(vocab_size, columns):
        """``vocab_size`` must be an int in ``1..columns`` (the logits' columns)."""
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or not 0 < vocab_size <= columns:
            raise ValueError(
                f"vocab_size must be an int in 1..{columns} (the logits' columns), got {vocab_size!r}"
            )

    def _softcap_into_loss(self) -> bool:
        """Whether this forward's loss is the deferred TE cross entropy, which then takes the soft-cap fused:
        the output layer's logits reach ``compute_language_model_loss`` directly (no chunked linear+CE)."""
        from megatron.core.models.common.language_module import language_module

        cfg = self.config
        return bool(
            self.triton_softcap
            and softcap_value(cfg.final_logit_softcapping) is not None
            and cfg.cross_entropy_loss_fusion
            and cfg.cross_entropy_fusion_impl == "te"
            and getattr(language_module.te_parallel_cross_entropy, "_primus_deferred_round_once", None)
            is not None
            and not getattr(GPTModel._postprocess, "_fused_ce_hooked", False)
            and getattr(cfg, "cuda_graph_impl", None) != "full_iteration"
        )

    def _training_decoder_input(
        self, input_ids, pixel_values, image_grid_thw, image_features=None, host_input_ids=None
    ):
        """The decoder input ``[s(/tp), b, h]`` of a training step with images, on the first
        pipeline stage: the embedding of ``input_ids`` (image placeholders looked up as token 0),
        with the image features in place of the placeholders (batch-major, as HF), and gradients
        through both. ``image_features``: each image's features, computed beforehand
        (:meth:`image_features_for_decoder`), instead of ``pixel_values`` / ``image_grid_thw``. Under sequence parallelism the embedding is gathered, merged and scattered
        back. Without images, a trainable tower still takes part with zero weight, so its
        gradient buckets reduce. Context parallelism is not supported with images yet.

        ``host_input_ids``: the host copy of ``input_ids`` (the data loader's batch, same shape).
        With it nothing here waits for the GPU: the placeholder checks and the placeholder count
        read the host copy (on the device each is a read-back that stops the host until every
        kernel launched so far has run), and the features are put in place by row index
        (``index_copy``), whose backward selects the rows by the same index; ``masked_scatter``'s
        backward selects them with ``nonzero`` on the device, one more wait in the middle of the
        backward. The decoder input and every gradient have the same bits either way."""
        cfg = self.config
        if int(getattr(cfg, "context_parallel_size", 1) or 1) > 1:
            raise NotImplementedError(
                "Muse Spark: images in the training forward need context_parallel_size 1"
            )
        image_id, video_id, audio_id = (
            int(cfg.muse_spark_image_token_id),
            int(cfg.muse_spark_video_token_id),
            int(cfg.muse_spark_audio_token_id),
        )
        if host_input_ids is not None and tuple(host_input_ids.shape) != tuple(input_ids.shape):
            raise ValueError(
                f"Muse Spark: host_input_ids has shape {tuple(host_input_ids.shape)}, "
                f"input_ids {tuple(input_ids.shape)}"
            )
        # where the checks read the ids: the host copy when there is one (no device read-back)
        ids = input_ids if host_input_ids is None else host_input_ids
        if bool(((ids == video_id) | (ids == audio_id)).any()):
            raise NotImplementedError(
                f"Muse Spark: video ({video_id}) and audio ({audio_id}) placeholders are not ported"
            )
        image_mask = input_ids == image_id  # [b, s]
        embeds = self.embedding(input_ids=input_ids.masked_fill(image_mask, 0), position_ids=None)
        n = int((ids == image_id).sum())
        if pixel_values is not None and n == 0:
            # the images would be dropped and the step trained on the text alone (HF raises too)
            raise ValueError(
                f"Muse Spark: pixel_values for {'some' if image_grid_thw is None else len(image_grid_thw)} "
                f"image(s) but no image placeholder (token id {image_id}) in the input: check "
                "muse_spark_image_token_id, the chat template and the truncation"
            )
        if pixel_values is None and image_features is None:
            if n:
                raise ValueError(f"{n} image placeholders but no pixel_values")
            if self.vision_trainable:
                # zero-weight pass: every trainable tower parameter gets a (zero) gradient
                zero = sum(p.sum() for p in self.vision.parameters() if p.requires_grad) * 0.0
                embeds = embeds + zero.to(embeds.dtype)
            return embeds
        if image_features is not None:
            if pixel_values is not None:
                raise ValueError("Muse Spark: pass pixel_values or image_features, not both")
            feats = torch.cat(list(image_features), dim=0)
        else:
            if image_grid_thw is None:
                raise ValueError("Muse Spark images need image_grid_thw (frames, rows, columns in patches)")
            feats = torch.cat(self.get_image_features(pixel_values, image_grid_thw), dim=0)
        if feats.shape[0] != n or feats.shape[-1] != embeds.shape[-1]:
            raise ValueError(
                f"image features {tuple(feats.shape)} do not fit {n} image tokens of width {embeds.shape[-1]}"
            )
        sp = bool(getattr(cfg, "sequence_parallel", False))
        tp_group = getattr(getattr(self, "pg_collection", None), "tp", None)
        if sp:
            # the merged sequence is the same on every TP rank, so the backward splits the
            # gradient (tensor_parallel_output_grad=False) instead of summing it across ranks
            embeds = gather_from_sequence_parallel_region(
                embeds, tensor_parallel_output_grad=False, group=tp_group
            )
        feats = feats.to(device=embeds.device, dtype=embeds.dtype)
        if host_input_ids is None:
            merged = (
                embeds.transpose(0, 1)
                .masked_scatter(image_mask.unsqueeze(-1), feats)
                .transpose(0, 1)
                .contiguous()
            )
        else:
            # the placeholders' rows in the embeddings' own [s, b] layout, in batch-major order
            # (the order of the features), from the host copy of the ids
            b_idx, s_idx = (host_input_ids == image_id).nonzero(as_tuple=True)
            rows = host_to_device(s_idx * embeds.shape[1] + b_idx, embeds.device)
            merged = embeds.reshape(-1, embeds.shape[-1]).index_copy(0, rows, feats).view(embeds.shape)
        if sp:
            merged = scatter_to_sequence_parallel_region(merged, group=tp_group)
        return merged

    # forward(host_input_ids=): the SFT forward step passes the batch's host token ids to a model
    # that says so here (sft_nonblocking_batch)
    takes_host_input_ids = True

    def forward(
        self,
        *args,
        pixel_values=None,
        image_grid_thw=None,
        image_features=None,
        host_input_ids=None,
        **kwargs,
    ):
        """``GPTModel.forward``; with ``pixel_values`` / ``image_grid_thw`` or ``image_features``
        (or a trainable tower) the first stage's decoder input is the text embedding with the
        image features merged in (:meth:`_training_decoder_input`). Later pipeline stages ignore
        them. ``host_input_ids``: the host copy of the token ids, for a merge that does not wait
        for the GPU (:meth:`_training_decoder_input`); unused where there is nothing to merge."""
        decoder_given = kwargs.get("decoder_input") is not None or (len(args) > 3 and args[3] is not None)
        if (
            self.pre_process
            and self.vision is not None
            and not decoder_given
            and (pixel_values is not None or image_features is not None or self.vision_trainable)
        ):
            input_ids = args[0] if args else kwargs.get("input_ids")
            kwargs["decoder_input"] = self._training_decoder_input(
                input_ids, pixel_values, image_grid_thw, image_features, host_input_ids
            )
        elif pixel_values is not None and self.pre_process and self.vision is None:
            raise RuntimeError(
                "pixel_values given, but this MuseSparkModel has no vision tower (muse_spark_vision)"
            )
        return super().forward(*args, **kwargs)

    def _postprocess(self, *args, **kwargs):
        # decided here rather than in forward(): the combined 1F1B schedule (the expert-parallel all-to-all overlap)
        # calls _postprocess without forward()
        labels = kwargs.get("labels", args[3] if len(args) > 3 else None)
        self._muse_defer_softcap = labels is not None and self._softcap_into_loss()
        try:
            return super()._postprocess(*args, **kwargs)
        finally:
            self._muse_defer_softcap = False

    def compute_language_model_loss(self, labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        pending = logits.__dict__.pop("_muse_pending_softcap", None)
        if pending is None:
            return super().compute_language_model_loss(labels, logits)
        from megatron.core.models.common.language_module import language_module

        from primus.backends.megatron.core.models.muse_spark.softcap_kernels import (
            softcap_cross_entropy,
            softcap_cross_entropy_matches,
        )
        from primus.backends.megatron.patches.te_patches.cross_entropy_deferred_patches import (
            eligible,
        )

        m, cap = pending
        cross_entropy = language_module.te_parallel_cross_entropy
        round_once = getattr(cross_entropy, "_primus_deferred_round_once", None)
        zero_ignored = getattr(cross_entropy, "_primus_deferred_zero_ignored", False)
        target = labels.transpose(0, 1).contiguous()
        tp_group = self.pg_collection.tp
        if (
            round_once is not None
            and eligible(logits, target, tp_group, False)
            and self._triton_softcap_ok(logits, m, cap)
            and softcap_cross_entropy_matches(
                logits, target, m, cap, round_once, cross_entropy, tp_group, zero_ignored
            )
        ):
            loss = softcap_cross_entropy(logits, target, m, cap, round_once, zero_ignored)
            return loss.transpose(0, 1).contiguous()
        return super().compute_language_model_loss(labels, self._softcap(logits, m, cap))

    def _triton_softcap_ok(self, logits, m, cap) -> bool:
        from primus.backends.megatron.core.models.muse_spark.softcap_kernels import (
            softcap_matches_eager,
        )

        return softcap_matches_eager(logits, m, cap, _apply_softcap)

    def _softcap(self, logits, m, cap):
        """The Triton soft-cap where it is bit-identical to the eager one (checked once), else the eager one."""
        if self._triton_softcap_ok(logits, m, cap):
            from primus.backends.megatron.core.models.muse_spark.softcap_kernels import (
                fused_softcap,
            )

            return fused_softcap(logits, m, cap)
        return _apply_softcap(logits, m, cap)

    def _scale_logits(self, logits: torch.Tensor) -> torch.Tensor:
        # Every loss path calls this: the plain output layer, the fused vocab-parallel cross
        # entropy, and Primus's chunked linear+CE (``enable_fused_linear_ce``), whose
        # _ChunkedLinearCE forward and backward call ``model._scale_logits`` per chunk.
        # So every path gets the capped logits; MTP is rejected by MuseSparkTransformerConfig.
        # The multiplier and the cap are parsed once per config value (the config already
        # validated the cap) and reused: this runs per chunk, forward and backward.
        logits = super()._scale_logits(logits)
        key = (self.config.output_logit_multiplier, self.config.final_logit_softcapping)
        cached = self.__dict__.get("_muse_logit_scale")
        if cached is None or cached[0] != key:
            cached = (key, float(key[0]), softcap_value(key[1]))
            self.__dict__["_muse_logit_scale"] = cached
        m, cap = cached[1], cached[2]
        if (
            cap is not None
            and self.__dict__.get("triton_softcap")
            and logits.is_cuda
            and logits.dtype == torch.bfloat16
        ):
            if self.__dict__.get("_muse_defer_softcap"):
                # once per forward: these are the output layer's logits on their way to
                # compute_language_model_loss, which applies the soft-cap inside the cross entropy
                self._muse_defer_softcap = False
                logits.__dict__["_muse_pending_softcap"] = (m, cap)
                return logits
            return self._softcap(logits, m, cap)
        return _apply_softcap(logits, m, cap)
