###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark perception encoder (vision tower) and its projector, from Megatron blocks.

:class:`MuseSparkVisionModel` is HF ``MuseSparkVisionModel`` (NaViT-style pre-LN ViT):

1. patch embedding: ``Linear(patch_temporal * in_channels * patch**2 -> hidden, no bias)`` over the
   flattened patches, plus the learned square position table resampled bilinearly to each
   grid (``grid_sample``, ``align_corners=False``, zero padding; patch (h, w) reads the
   table at (w, h), as HF);
2. ``ln_pre``; the patches are reordered into windows of ``pos_emb_size`` x ``pos_emb_size``;
3. a Megatron :class:`TransformerBlock` of :class:`TransformerLayer` s (LayerNorm,
   :class:`SelfAttention` with biased QKV / output linears and 2D axial RoPE (rotate-half,
   positions flipped to (w, h) and +1), exact GELU :class:`MLP`); the core attention
   (:class:`MuseSparkVisionCoreAttention`) is bidirectional within windows
   (``window_attention`` layers) or frames (``full_attention`` layers);
4. the window order is undone, ``ln_post``, then the 2x2 pixel shuffle
   (``hidden * merge**2`` channels).

:class:`MuseSparkVisionProjector` is HF ``vision_adapter`` (``fc1``, GELU, ``fc2``, GELU; no
biases) + ``vision_projection`` (no bias) + ``perception_emb_norm`` (weightless RMSNorm, the
text eps). :class:`MuseSparkVisionEncoder` holds both; its ``get_image_features`` is HF
``MuseSparkModel.get_image_features``'s ``pooler_output`` (one tensor per image / video).

Tensor parallelism comes from Megatron's column / row parallel linears (the tower's TP
group is the text model's); the tower has no pipeline, sequence or context parallelism of
its own (it runs on the first pipeline stage).
"""

from typing import List

import torch
import torch.nn.functional as F
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.backends import LocalSpecProvider
from megatron.core.tensor_parallel.mappings import (
    gather_from_tensor_model_parallel_region,
)
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.torch_norm import WrappedTorchNorm
from megatron.core.transformer.transformer_block import (
    TransformerBlock,
    TransformerBlockSubmodules,
)
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
)

from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_config import (
    MuseSparkVisionTransformerConfig,
)
from primus.backends.megatron.core.models.muse_spark.vision_grid import (
    check_vision_grid,
    pixel_shuffle,
    vision_cu_seqlens,
    vision_interpolation_indices_and_weights,
    vision_position_ids,
    vision_window_index,
)
from primus.backends.megatron.core.transformer.muse_spark.norms import (
    casts_to_half,
    weightless_rms,
)
from primus.backends.megatron.core.transformer.muse_spark.vision_attention import (
    MuseSparkVisionCoreAttention,
    MuseSparkVisionPackedSeqParams,
)

__all__ = [
    "MuseSparkVisionTransformerLayer",
    "MuseSparkVisionModel",
    "MuseSparkVisionProjector",
    "MuseSparkVisionEncoder",
    "get_muse_spark_vision_layer_spec",
    "get_muse_spark_vision_block_spec",
    "vision_rotary_freqs",
]


class MuseSparkVisionTransformerLayer(TransformerLayer):
    """Megatron's ``TransformerLayer`` for the vision tower (pre-LN: ``input_layernorm`` ->
    attention -> residual, ``pre_mlp_layernorm`` -> MLP -> residual); its own class so the
    built modules name the vision layer."""


def _spec_provider(backend: str):
    """The spec provider of the tower's linears and norms: Megatron's local modules or TE's."""
    if backend == "te":
        from megatron.core.extensions.transformer_engine_spec_provider import (
            TESpecProvider,
        )

        return TESpecProvider()
    return LocalSpecProvider()


def get_muse_spark_vision_layer_spec(config: MuseSparkVisionTransformerConfig) -> ModuleSpec:
    """The vision layer: LayerNorms, bidirectional SelfAttention with biased linears and the
    segment core attention, a GELU MLP with biases, plain bias-dropout-add residuals.

    The ``local`` backend uses Megatron's ``WrappedTorchNorm`` (torch LayerNorm, any device),
    not the provider's choice (apex ``FusedLayerNorm`` when apex is installed: CUDA only)."""
    provider = _spec_provider(config.vision_linear_backend)
    norm = (
        WrappedTorchNorm if config.vision_linear_backend == "local" else provider.layer_norm(rms_norm=False)
    )
    return ModuleSpec(
        module=MuseSparkVisionTransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=norm,
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.no_mask},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=provider.column_parallel_linear(),
                    core_attention=MuseSparkVisionCoreAttention,
                    linear_proj=provider.row_parallel_linear(),
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=norm,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=provider.column_parallel_linear(),
                    linear_fc2=provider.row_parallel_linear(),
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def get_muse_spark_vision_block_spec(config: MuseSparkVisionTransformerConfig) -> TransformerBlockSubmodules:
    """All ``config.num_layers`` vision layers (the tower is not pipeline-split); no final
    norm in the block (``ln_post`` runs after the window order is undone)."""
    return TransformerBlockSubmodules(
        layer_specs=[get_muse_spark_vision_layer_spec(config)] * config.num_layers, layer_norm=None
    )


def vision_rotary_freqs(position_ids: torch.Tensor, head_dim: int, theta: float) -> torch.Tensor:
    """2D axial RoPE angles ``[s, 1, 1, head_dim]`` (fp32) for ``position_ids`` ``(s, 2)``:
    ``head_dim / 4`` frequencies over ``head_dim / 2`` (HF ``compute_axial_rope_parameters``),
    the two axes' angles concatenated, then duplicated for rotate-half."""
    spatial = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, spatial, 2, dtype=torch.float, device=position_ids.device) / spatial)
    )
    freqs = (position_ids[..., None].float() * inv_freq).flatten(1)
    return torch.cat([freqs, freqs], dim=-1)[:, None, None, :]


def _init_device(config):
    """Where Megatron's own modules allocate parameters: the CPU with
    ``use_cpu_initialization``, else the current GPU."""
    return torch.device("cpu") if config.use_cpu_initialization else torch.cuda.current_device()


def _layer_norm(config, hidden_size):
    """``ln_pre`` / ``ln_post``: the same norm as the layers' (TE's ``TENorm`` with the ``te``
    backend, else torch LayerNorm on the init device), parameters ``weight`` / ``bias``."""
    if config.vision_linear_backend == "te":
        from megatron.core.extensions.transformer_engine import TENorm

        return TENorm(config=config, hidden_size=hidden_size, eps=config.layernorm_epsilon)
    return torch.nn.LayerNorm(
        hidden_size, eps=config.layernorm_epsilon, device=_init_device(config), dtype=config.params_dtype
    )


def _cpu_grid(grid_thw: torch.Tensor) -> torch.Tensor:
    """The grid as a CPU tensor (one copy): an int32 grid becomes long; any other dtype is kept
    as it is, so :func:`check_vision_grid` refuses it (a bool grid cast to long would read as
    1x1x1)."""
    grid = grid_thw.cpu()
    return grid.to(torch.long) if grid.dtype == torch.int32 else grid


class MuseSparkVisionModel(MegatronModule):
    """The vision tower (see the module docstring). ``forward(pixel_values, grid_thw)``:
    ``pixel_values`` ``(patches, patch_temporal * in_channels * patch**2)``, ``grid_thw`` ``(n, 3)``
    (frames, rows, columns in patches); returns ``(patches / merge**2, hidden * merge**2)``.

    Its layers are Megatron's ``TransformerBlock`` / ``TransformerLayer`` / ``SelfAttention`` /
    ``MLP`` (TP and recompute come from them).

    New math: the NaViT input and output stages, which Megatron's vision models
    (``CLIPViTModel``, RADIO: a class token and one fixed grid) do not have: a linear patch
    embedding of ``patch_temporal``-frame patches, a learned square
    position table bilinearly resampled to each image's grid, the window reordering of
    variable-size images and videos, 2D axial RoPE positions, and the 2x2 pixel shuffle. It
    is not a ``LanguageModule`` (no vocabulary, no loss)."""

    def __init__(self, config: MuseSparkVisionTransformerConfig, pg_collection=None):
        super().__init__(config=config)  # MegatronModule stores self.config
        in_dim = config.patch_temporal * config.in_channels * config.patch_size**2
        # allocated on Megatron's init device (CPU with use_cpu_initialization, else the GPU)
        dev = dict(device=_init_device(config), dtype=config.params_dtype)
        self.patch_embed = torch.nn.Linear(in_dim, config.hidden_size, bias=False, **dev)
        self.position_embeddings = torch.nn.Embedding(config.pos_emb_size**2, config.hidden_size, **dev)
        self.ln_pre = _layer_norm(config, config.hidden_size)
        self.decoder = TransformerBlock(
            config=config,
            spec=get_muse_spark_vision_block_spec(config),
            pre_process=True,
            post_process=False,
            post_layer_norm=False,
            pg_collection=pg_collection,
        )
        self.ln_post = _layer_norm(config, config.hidden_size)
        if config.perform_initialization:
            for w in (self.patch_embed.weight, self.position_embeddings.weight):
                config.init_method(w)

    def set_input_tensor(self, input_tensor):
        """The tower runs whole on one stage: nothing comes from a previous stage."""

    def embed(self, pixel_values: torch.Tensor, grid_cpu: torch.Tensor) -> torch.Tensor:
        """Patch embedding plus the resampled position table (HF ``MuseSparkVisionPatchEmbedder``).
        ``grid_cpu``: the ``(t, h, w)`` grid as a CPU long tensor, already checked
        (``forward`` makes and checks it)."""
        patches = int((grid_cpu[:, 0] * grid_cpu[:, 1] * grid_cpu[:, 2]).sum())
        in_dim = self.patch_embed.in_features
        if pixel_values.dim() != 2 or pixel_values.shape[0] != patches or pixel_values.shape[1] != in_dim:
            raise ValueError(
                f"pixel_values has shape {tuple(pixel_values.shape)}, expected ({patches}, {in_dim}): "
                f"sum(t*h*w) of image_grid_thw rows, patch_temporal * in_channels * patch_size**2 columns"
            )
        x = self.patch_embed(pixel_values.to(self.patch_embed.weight.dtype))
        # the table is read at (w, h): HF passes the grid as (t, w, h); the taps are built on
        # the CPU (no device sync) and moved once
        idx, weights = vision_interpolation_indices_and_weights(
            grid_cpu[:, [0, 2, 1]], self.config.pos_emb_size, checked=True
        )
        pos = (self.position_embeddings(idx.to(x.device)) * weights.to(x.device)[:, :, None]).sum(1)
        return x + pos.to(x.dtype)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        # the index tensors are built on the CPU (grid_thw may be on either device, e.g. the
        # HF processor's CPU grid with GPU pixels) and moved to the activations' device
        grid_cpu = _cpu_grid(grid_thw)
        check_vision_grid(grid_cpu, cfg.merge_size)  # once; the helpers below take checked=True
        hidden = self.ln_pre(self.embed(pixel_values, grid_cpu))
        # window side in patches = position-table side (HF MuseSparkVisionModel.__init__:
        # self.window_size = config.pos_emb_height * config.patch_size; // patch_size in HF)
        window_index_cpu, cu_window = vision_window_index(grid_cpu, int(cfg.pos_emb_size), checked=True)
        window_index = window_index_cpu.to(hidden.device)
        hidden = hidden[window_index]
        # HF: positions flipped to (w, h) and offset by 1, then put in window order
        position_ids = (vision_position_ids(grid_cpu, checked=True).flip(-1) + 1)[window_index_cpu].to(
            hidden.device
        )
        rotary = vision_rotary_freqs(position_ids, cfg.kv_channels, cfg.vision_rope_theta)
        cu_cpu = vision_cu_seqlens(grid_cpu, checked=True)
        params = MuseSparkVisionPackedSeqParams(
            qkv_format="sbhd",
            # the boundaries as ints, from the CPU tensors: no device copy or sync in any
            # layer (the core attention reads only these)
            frame_bounds=cu_cpu.tolist(),
            window_bounds=cu_window.tolist(),
        )
        hidden = self.decoder(
            hidden_states=hidden.unsqueeze(1),
            attention_mask=None,
            rotary_pos_emb=rotary,
            packed_seq_params=params,
        )
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        hidden = hidden.squeeze(1)[torch.argsort(window_index)]
        hidden = self.ln_post(hidden)
        return pixel_shuffle(hidden, grid_cpu, cfg.merge_size, checked=True)


class MuseSparkVisionProjector(MegatronModule):
    """HF ``vision_adapter`` + ``vision_projection`` + ``perception_emb_norm``:
    ``rms(proj(gelu(fc2(gelu(fc1(x))))))``, no biases, the RMSNorm weightless (text eps).
    ``adapter_fc1`` / ``projection`` are column-parallel, ``adapter_fc2`` row-parallel."""

    def __init__(self, config: MuseSparkVisionTransformerConfig, tp_group=None):
        super().__init__(config=config)  # MegatronModule stores self.config
        provider = _spec_provider(config.vision_linear_backend)
        col, row = provider.column_parallel_linear(), provider.row_parallel_linear()
        common = dict(config=config, init_method=config.init_method, bias=False)
        h = config.projector_hidden_size
        # fc1 / fc2: one column -> row pair (no gather between); the GELU after fc2 runs on
        # the reduced output, as HF
        self.adapter_fc1 = col(
            config.out_hidden_size,
            h,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="vision_fc1",
            tp_group=tp_group,
            **common,
        )
        self.adapter_fc2 = row(
            h,
            h,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="vision_fc2",
            tp_group=tp_group,
            **common,
        )
        # gathered explicitly in forward: TE's column-parallel linear refuses gather_output
        self.tp_group = tp_group
        self.projection = col(
            h,
            config.text_hidden_size,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="vision_proj",
            tp_group=tp_group,
            **common,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.adapter_fc1(x)
        x, _ = self.adapter_fc2(F.gelu(x))
        x, _ = self.projection(F.gelu(x))
        # the full text width on every TP rank (an identity at TP 1), for both backends
        x = gather_from_tensor_model_parallel_region(
            x, group=getattr(self.projection, "tp_group", None) or self.tp_group
        )
        return weightless_rms(
            x, self.config.perception_norm_eps, getattr(self.config, "perception_norm_fused", True)
        )


class MuseSparkVisionEncoder(MegatronModule):
    """The vision tower and its projector (``vision_model``, ``vision_projection``)."""

    def __init__(self, config: MuseSparkVisionTransformerConfig, pg_collection=None):
        super().__init__(config=config)
        self.keep_fp32 = bool(getattr(config, "vision_fp32", False))
        self.vision_model = MuseSparkVisionModel(config, pg_collection=pg_collection)
        self.vision_projection = MuseSparkVisionProjector(config, tp_group=getattr(pg_collection, "tp", None))

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """The normed features of every merged patch, ``(patches / merge**2, text hidden)``.

        No image (``grid_thw`` of shape ``(0, 3)``) gives ``(0, text hidden)`` without running
        the tower. Every rank of a TP group gets the same batch, so they all skip together
        (no rank waits in a row-parallel all-reduce)."""
        if grid_thw.shape[0] == 0:
            w = self.vision_model.patch_embed.weight
            return w.new_zeros((0, self.config.text_hidden_size))
        if self.keep_fp32:
            pixel_values = pixel_values.float()  # Float16Module casts the inputs to bf16
        return self.vision_projection(self.vision_model(pixel_values, grid_thw))

    def _apply(self, fn, *args, **kwargs):
        # muse_spark_vision_fp32: the tower skips half casts (Float16Module's blanket .bfloat16());
        # device moves and fp32 casts apply as usual
        if self.keep_fp32 and casts_to_half(fn):
            return self
        return super()._apply(fn, *args, **kwargs)

    def get_image_features(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> List[torch.Tensor]:
        """HF ``get_image_features(...).pooler_output``: the features split per image / video."""
        feats = self.forward(pixel_values, grid_thw)
        merge = self.config.merge_size
        # the split sizes from a CPU copy of the grid, as forward builds it (no device sync)
        sizes = (_cpu_grid(grid_thw).prod(-1) // merge**2).tolist()
        return list(torch.split(feats, sizes))
