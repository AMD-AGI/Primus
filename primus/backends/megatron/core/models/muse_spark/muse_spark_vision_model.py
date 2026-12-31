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

import collections
from types import SimpleNamespace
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
    host_to_device,
    pixel_shuffle,
    vision_cu_seqlens,
    vision_interpolation_indices_and_weights,
    vision_pixel_shuffle_index,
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
    MuseSparkVisionSelfAttention,
)
from primus.backends.megatron.core.transformer.muse_spark.vision_lean import lean_stack
from primus.backends.megatron.core.transformer.muse_spark.vision_linear import (
    MuseSparkVisionColumnParallelLinear,
    MuseSparkVisionRowParallelLinear,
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
    not the provider's choice (apex ``FusedLayerNorm`` when apex is installed: CUDA only), and
    with ``vision_bf16x3_gemm`` the linears of ``vision_linear`` (Megatron's, with an fp32
    GEMM on bf16 matrix cores where that applies). With ``vision_flydsl_attention`` and
    ``vision_fused_attention`` the attention module is :class:`MuseSparkVisionSelfAttention`
    (Megatron's, with the part between its linears as one operation where that applies)."""
    provider = _spec_provider(config.vision_linear_backend)
    local = config.vision_linear_backend == "local"
    norm = WrappedTorchNorm if local else provider.layer_norm(rms_norm=False)
    column, row = provider.column_parallel_linear(), provider.row_parallel_linear()
    if local and config.vision_bf16x3_gemm:
        column, row = MuseSparkVisionColumnParallelLinear, MuseSparkVisionRowParallelLinear
    fused = config.vision_flydsl_attention and config.vision_fused_attention
    return ModuleSpec(
        module=MuseSparkVisionTransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=norm,
            self_attention=ModuleSpec(
                module=MuseSparkVisionSelfAttention if fused else SelfAttention,
                params={"attn_mask_type": AttnMaskType.no_mask},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=column,
                    core_attention=MuseSparkVisionCoreAttention,
                    linear_proj=row,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=norm,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=column,
                    linear_fc2=row,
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


# Grids whose index tensors a tower keeps on the device (MuseSparkVisionModel.grid_plan): about
# 1.2 kB per patch at the released sizes (the RoPE angles and their cos / sin tables are most of
# it), 10 MB for a 1 MP image
GRID_PLANS = 16


class MuseSparkVisionModel(MegatronModule):
    """The vision tower (see the module docstring). ``forward(pixel_values, grid_thw)``:
    ``pixel_values`` ``(patches, patch_temporal * in_channels * patch**2)``, ``grid_thw`` ``(n, 3)``
    (frames, rows, columns in patches); returns ``(patches / merge**2, hidden * merge**2)``.

    Its layers are Megatron's ``TransformerBlock`` / ``TransformerLayer`` / ``SelfAttention`` /
    ``MLP`` (TP and recompute come from them). With ``vision_lean_layers`` the same operations
    of the built layers run as one loop where that applies (``vision_lean.lean_stack``), else
    through the block.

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
        # grid_plan's kept grids, most recently used last; not parameters, not saved
        self._grid_plans = collections.OrderedDict()

    def set_input_tensor(self, input_tensor):
        """The tower runs whole on one stage: nothing comes from a previous stage."""

    def _apply(self, fn, *args, **kwargs):
        self._grid_plans.clear()  # a move to another device: the kept index tensors are built again
        return super()._apply(fn, *args, **kwargs)

    def grid_plan(self, grid_thw: torch.Tensor, device) -> SimpleNamespace:
        """What ``forward`` derives from the grid alone, on ``device``: the checked CPU grid
        (``grid``) and its patch count (``patches``), the position table's taps and weights
        (``taps``, ``weights``), the window order and its inverse (``window_index``,
        ``window_inverse``), the RoPE angles (``rotary``), the attention's segments (``params``,
        which keeps the angles' cos / sin tables) and the pixel-shuffle index (``shuffle``).

        They are built on the CPU and moved without waiting for the GPU (``host_to_device``),
        and kept for the last ``GRID_PLANS`` grids: a fine-tune meets the same image sizes
        again and again, and building them is host time in front of the first layer (about
        4 ms per image at 1 MP) and a handful of small kernels. A kept plan holds the tensors a
        new one would, so the tower's output and gradients have the same bits. Nothing is kept
        in inference mode (its tensors cannot enter a later training graph)."""
        cfg = self.config
        grid_cpu = _cpu_grid(grid_thw)
        device = torch.device(device)
        # the dtype is part of the key: a bool or uint8 grid must reach check_vision_grid
        key = (str(grid_cpu.dtype), tuple(grid_cpu.shape), tuple(grid_cpu.reshape(-1).tolist()), str(device))
        keep = GRID_PLANS > 0 and not torch.is_inference_mode_enabled()
        plan = self._grid_plans.get(key) if keep else None
        if plan is not None:
            self._grid_plans.move_to_end(key)
            return plan
        check_vision_grid(grid_cpu, cfg.merge_size)  # once; the helpers below take checked=True
        # the table is read at (w, h): HF passes the grid as (t, w, h)
        taps, weights = vision_interpolation_indices_and_weights(
            grid_cpu[:, [0, 2, 1]], cfg.pos_emb_size, checked=True
        )
        # window side in patches = position-table side (HF MuseSparkVisionModel.__init__:
        # self.window_size = config.pos_emb_height * config.patch_size; // patch_size in HF)
        window_index, cu_window = vision_window_index(grid_cpu, int(cfg.pos_emb_size), checked=True)
        # HF: positions flipped to (w, h) and offset by 1, then put in window order
        position_ids = host_to_device(
            (vision_position_ids(grid_cpu, checked=True).flip(-1) + 1)[window_index], device
        )
        plan = SimpleNamespace(
            grid=grid_cpu,
            patches=int((grid_cpu[:, 0] * grid_cpu[:, 1] * grid_cpu[:, 2]).sum()),
            taps=host_to_device(taps, device),
            weights=host_to_device(weights, device),
            window_index=host_to_device(window_index, device),
            # a permutation: its argsort is the same on either device
            window_inverse=host_to_device(torch.argsort(window_index), device),
            rotary=vision_rotary_freqs(position_ids, cfg.kv_channels, cfg.vision_rope_theta),
            params=MuseSparkVisionPackedSeqParams(
                qkv_format="sbhd",
                # the boundaries as ints, from the CPU tensors: no device copy or sync in any
                # layer (the core attention reads only these)
                frame_bounds=vision_cu_seqlens(grid_cpu, checked=True).tolist(),
                window_bounds=cu_window.tolist(),
            ),
            shuffle=host_to_device(
                vision_pixel_shuffle_index(grid_cpu, cfg.merge_size, checked=True), device
            ),
        )
        if keep:
            self._grid_plans[key] = plan
            while len(self._grid_plans) > GRID_PLANS:
                self._grid_plans.popitem(last=False)
        return plan

    def embed(self, pixel_values: torch.Tensor, grid_cpu: torch.Tensor, plan=None) -> torch.Tensor:
        """Patch embedding plus the resampled position table (HF ``MuseSparkVisionPatchEmbedder``).
        ``grid_cpu``: the ``(t, h, w)`` grid as a CPU long tensor, already checked. ``plan``:
        the grid's :meth:`grid_plan` (``forward`` passes it), for its taps instead of new ones."""
        if plan is None:
            patches = int((grid_cpu[:, 0] * grid_cpu[:, 1] * grid_cpu[:, 2]).sum())
        else:
            patches = plan.patches
        in_dim = self.patch_embed.in_features
        if pixel_values.dim() != 2 or pixel_values.shape[0] != patches or pixel_values.shape[1] != in_dim:
            raise ValueError(
                f"pixel_values has shape {tuple(pixel_values.shape)}, expected ({patches}, {in_dim}): "
                f"sum(t*h*w) of image_grid_thw rows, patch_temporal * in_channels * patch_size**2 columns"
            )
        x = self.patch_embed(pixel_values.to(self.patch_embed.weight.dtype))
        if plan is None:
            # the table is read at (w, h): HF passes the grid as (t, w, h); the taps are built on
            # the CPU (no device sync) and moved without waiting for the GPU (host_to_device)
            idx, weights = vision_interpolation_indices_and_weights(
                grid_cpu[:, [0, 2, 1]], self.config.pos_emb_size, checked=True
            )
            idx, weights = host_to_device(idx, x.device), host_to_device(weights, x.device)
        else:
            idx, weights = plan.taps, plan.weights
        pos = (self.position_embeddings(idx) * weights[:, :, None]).sum(1)
        return x + pos.to(x.dtype)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        # the index tensors come from the grid alone (grid_thw may be on either device, e.g. the
        # HF processor's CPU grid with GPU pixels): built on the CPU, moved to the activations'
        # device with copies that are queued, not waited for, and kept per grid (grid_plan)
        plan = self.grid_plan(grid_thw, self.patch_embed.weight.device)
        hidden = self.ln_pre(self.embed(pixel_values, plan.grid, plan))
        hidden = hidden[plan.window_index]
        rotary, params = plan.rotary, plan.params
        out = lean_stack(self.decoder, hidden, rotary, params) if cfg.vision_lean_layers else None
        if out is None:
            out = self.decoder(
                hidden_states=hidden.unsqueeze(1),
                attention_mask=None,
                rotary_pos_emb=rotary,
                packed_seq_params=params,
            )
            if isinstance(out, tuple):
                out = out[0]
            out = out.squeeze(1)
        hidden = out[plan.window_inverse]
        hidden = self.ln_post(hidden)
        return pixel_shuffle(hidden, plan.grid, cfg.merge_size, checked=True, index=plan.shuffle)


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
