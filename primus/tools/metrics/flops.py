###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Model-FLOPs accounting for the AutoModel diffusion models.

**Convention: model FLOPs, recompute excluded.** NVIDIA's performance tables
label the column "Model TFLOP / sec / GPU", and their own Wan 14B perf config
sets ``recompute_granularity=full`` -- so they recompute heavily and still
publish *model* FLOPs. We match that basis. Counting recompute would be
hardware FLOPs, roughly 33% higher, and would overstate us against theirs.

``wan_flops`` is a **port**, not a derivation. The original is
``WanModelProvider._get_num_floating_point_operations_with_runtime_stats`` in
``src/megatron/bridge/diffusion/models/wan/wan_provider.py`` of NVIDIA's
Megatron-Bridge (added by PR #5249, merged 2026-08-10). The arithmetic below is
line-for-line theirs; only the config plumbing differs, because ours comes from
diffusers' ``WanTransformer3DModel`` rather than Megatron's
``TransformerConfig``.

Two traps the port has to get right, both verified by the tests:

1. ``seqlen_squared_sum`` is the sum of squares, Sigma(len_i**2), NOT the square
   of the sum. The quadratic attention term is driven by per-sequence lengths,
   so under THD packing four 9,360-token clips contribute ``4 * 9360**2``, not
   ``37440**2`` -- conflating them overcounts that term fourfold.
2. ``batch_size`` only guards the ``<= 0`` early exit; it is deliberately absent
   from the return. The batch is already aggregated inside the sums. "Per-sample
   FLOPs x global batch" describes the reported *rate*, not a multiplication
   inside this function.

NVIDIA's published Wan 2.1 14B workload is **one sample of 37,440 query tokens
and 512 context tokens** -- not four packed 9,360-token clips. PR #5249's own
description states the per-sample figure, and only that reading reproduces their
published 6,184.09 TFLOP per sample; the packed reading gives 3,620.14.
``tests/unit_tests/tools/test_metrics_flops.py`` pins both numbers so the
distinction cannot regress silently.
"""

from dataclasses import dataclass
from typing import Any, Optional

TFLOP = 1.0e12


@dataclass(frozen=True)
class WanGeometry:
    """The Wan transformer fields the FLOPs count depends on.

    Named for Megatron's ``TransformerConfig`` fields, because that is what the
    ported formula is written against. ``from_diffusers`` does the mapping from
    AutoModel's ``WanTransformer3DModel`` config, which is the real work -- the
    arithmetic itself is mechanical.
    """

    num_layers: int
    hidden_size: int
    ffn_hidden_size: int
    num_attention_heads: int
    kv_channels: int
    num_query_groups: int
    crossattn_emb_size: int
    patch_spatial: int
    patch_temporal: int
    in_channels: int
    out_channels: int
    text_dim: int
    gated_linear_unit: bool = False

    @classmethod
    def from_diffusers(cls, config: Any) -> "WanGeometry":
        """Map a diffusers ``WanTransformer3DModel`` config onto the above.

        Accepts anything with the diffusers attribute names -- the live model's
        ``.config``, or the ``transformer/config.json`` loaded as an object.

        The non-obvious mappings:

        * ``hidden_size`` is not a field; it is ``attention_head_dim x
          num_attention_heads`` (128 x 40 = 5120 for the 14B).
        * ``num_query_groups`` equals the head count. Wan has no GQA, so every
          head carries its own KV and the kv projection is full width.
        * ``crossattn_emb_size`` is the width the text context is projected *to*,
          which is the model's hidden size -- not ``text_dim``, which is the
          width it arrives at (4096 from the T5 encoder).
        * ``patch_size`` is ``[t, h, w]``; the formula wants the temporal and
          spatial factors separately, and assumes a square spatial patch.
        """
        patch_size = list(getattr(config, "patch_size", (1, 2, 2)))
        patch_temporal, patch_h, patch_w = patch_size
        if patch_h != patch_w:
            raise ValueError(f"WanGeometry assumes a square spatial patch, got {patch_h}x{patch_w}")

        heads = int(config.num_attention_heads)
        head_dim = int(config.attention_head_dim)
        hidden_size = heads * head_dim

        return cls(
            num_layers=int(config.num_layers),
            hidden_size=hidden_size,
            ffn_hidden_size=int(config.ffn_dim),
            num_attention_heads=heads,
            kv_channels=head_dim,
            num_query_groups=heads,
            crossattn_emb_size=hidden_size,
            patch_spatial=int(patch_h),
            patch_temporal=int(patch_temporal),
            in_channels=int(config.in_channels),
            out_channels=int(getattr(config, "out_channels", config.in_channels)),
            text_dim=int(config.text_dim),
            gated_linear_unit=False,
        )

    def query_tokens_per_sample(self, latent_t: int, latent_h: int, latent_w: int) -> int:
        """Latent video geometry -> the query-token count one sample executes.

        Patching divides the latent grid: the 14B reference workload's
        ``24 x 60 x 104`` latent at patch ``[1, 2, 2]`` gives
        ``24 x 30 x 52 = 37,440``.
        """
        return (
            (latent_t // self.patch_temporal)
            * (latent_h // self.patch_spatial)
            * (latent_w // self.patch_spatial)
        )


def wan_flops(
    geometry: WanGeometry,
    *,
    batch_size: int,
    seqlen_sum: Optional[int],
    seqlen_squared_sum: Optional[int],
    cross_seqlen_sum: Optional[int],
    cross_seqlen_product_sum: Optional[int],
) -> int:
    """Estimate WAN training FLOPs from the executed latent and context lengths.

    Ported from ``WanModelProvider._get_num_floating_point_operations_with_runtime_stats``.
    """
    if batch_size <= 0:
        return 0
    if any(
        value is None
        for value in (seqlen_sum, seqlen_squared_sum, cross_seqlen_sum, cross_seqlen_product_sum)
    ):
        raise ValueError("WAN FLOP accounting requires runtime self- and cross-attention sequence metadata")

    query_tokens = int(seqlen_sum)
    query_tokens_squared = int(seqlen_squared_sum)
    context_tokens = int(cross_seqlen_sum)
    query_context_tokens = int(cross_seqlen_product_sum)

    hidden_size = geometry.hidden_size
    kv_channels = geometry.kv_channels or hidden_size // geometry.num_attention_heads
    num_query_groups = (
        geometry.num_attention_heads if geometry.num_query_groups is None else geometry.num_query_groups
    )
    query_projection_size = kv_channels * geometry.num_attention_heads
    kv_projection_size = kv_channels * num_query_groups

    self_attention_flops = (
        2 * query_tokens * hidden_size * (query_projection_size + 2 * kv_projection_size)
        + 4 * query_tokens_squared * query_projection_size
        + 2 * query_tokens * query_projection_size * hidden_size
    )
    cross_attention_flops = (
        2 * query_tokens * hidden_size * query_projection_size
        + 4 * context_tokens * geometry.crossattn_emb_size * kv_projection_size
        + 4 * query_context_tokens * query_projection_size
        + 2 * query_tokens * query_projection_size * hidden_size
    )
    mlp_projection_factor = 6 if geometry.gated_linear_unit else 4
    mlp_flops = mlp_projection_factor * query_tokens * hidden_size * geometry.ffn_hidden_size
    transformer_flops = geometry.num_layers * (self_attention_flops + cross_attention_flops + mlp_flops)

    patch_volume = geometry.patch_temporal * geometry.patch_spatial**2
    patch_embedding_flops = 2 * query_tokens * geometry.in_channels * patch_volume * hidden_size
    text_embedding_flops = (
        2
        * context_tokens
        * (geometry.text_dim * geometry.crossattn_emb_size + geometry.crossattn_emb_size**2)
    )
    output_head_flops = 2 * query_tokens * hidden_size * geometry.out_channels * patch_volume

    # Backward costs approximately twice the forward matrix-multiplication work.
    # Each matmul term above already carries its own factor of 2, so this 3x is
    # the familiar 6x (1 forward + 2 backward). There is no recompute term
    # anywhere -- which is what makes this model FLOPs, independently of what
    # the published column header says.
    return 3 * (transformer_flops + patch_embedding_flops + text_embedding_flops + output_head_flops)


@dataclass(frozen=True)
class FluxGeometry:
    """The Flux transformer fields upstream's ``flux_flops()`` depends on.

    Unlike Wan, the formula here is not ported: ``flux_flops`` already exists in
    ``nemo_automodel/components/utils/flops_utils.py``. It has simply never had
    a caller, and nothing in that tree builds the config object it expects --
    ``vec_in_dim`` appears nowhere else -- so this maps a diffusers
    ``FluxTransformer2DModel`` config onto its field names.

    Its field names come from an older NeMo Flux config, and two of them are not
    what they sound like:

    * ``model_channels`` is the **text sequence length**, not a channel count.
    * ``inp_s`` is the **image sequence length** after 2x2 patching, not an
      input size.

    Both readings are confirmed by measurement, not by reading the names: see
    the accuracy note on :func:`flux_tflops_per_sample`.
    """

    hidden_size: int
    num_double_layers: int
    num_single_layers: int
    in_channels: int
    pooled_projection_dim: int

    @classmethod
    def from_diffusers(cls, config: Any) -> "FluxGeometry":
        return cls(
            hidden_size=int(config.num_attention_heads) * int(config.attention_head_dim),
            num_double_layers=int(config.num_layers),
            num_single_layers=int(config.num_single_layers),
            in_channels=int(config.in_channels),
            pooled_projection_dim=int(config.pooled_projection_dim),
        )

    @staticmethod
    def image_tokens_per_sample(latent_h: int, latent_w: int) -> int:
        """Latent grid -> image tokens. Flux packs 2x2, so a 128x128 latent is 4096 tokens."""
        return (latent_h // 2) * (latent_w // 2)


def flux_tflops_per_sample(geometry: FluxGeometry, *, image_tokens: int, text_tokens: int) -> Optional[float]:
    """TFLOP for one Flux sample, as model FLOPs, via upstream's ``flux_flops``.

    Returns None when nemo_automodel is not importable, so this module stays
    usable from a bare Primus install (MAD's extractor imports it from one).

    **Accuracy, measured rather than assumed.** Checked against a real
    ``FluxTransformer2DModel`` under ``torch.utils.flop_counter.FlopCounterMode``
    at the production shape (hidden 3072, 19 double + 38 single blocks, 4096
    image tokens, 512 text tokens). FlopCounterMode scores only ``aten.addmm``
    there -- diffusers' attention is opaque to it, exactly as this repo's own
    diffusion FLOPs utility documents -- so attention was added analytically as
    ``3 x (2.S^2.hs + 2.S^2.hs)`` per block. Against that reference:

    * single blocks agree to **0.01%**;
    * double blocks are **6.7% low** -- their two streams each carry their own
      qkv/proj/MLP, and the joint term does not quite cover both;
    * the whole model is **2.2% low** (218.21 vs 223.15 TFLOP per sample).

    A 2.2% undercount errs toward understating our own throughput, which is the
    safe direction for a published comparison, so upstream's function is used
    as-is rather than corrected here.

    The convention is model FLOPs: the ``6 * gbs`` base factor is 1 forward +
    2 backward, with no recompute term, matching the Wan basis above.
    """
    try:
        from nemo_automodel.components.utils.flops_utils import flux_flops
    except Exception:
        return None

    class _UpstreamConfig:
        pass

    config = _UpstreamConfig()
    config.hs = geometry.hidden_size
    config.layers = (geometry.num_double_layers, geometry.num_single_layers)
    config.inp_s = image_tokens
    config.model_channels = text_tokens
    config.in_channels = geometry.in_channels
    config.vec_in_dim = geometry.pooled_projection_dim
    # Per-sample, so gbs=1. Note flux_flops is not exactly linear in gbs: one
    # term carries a `/ config.gbs`, which at gbs=1 adds a second copy of the
    # image-embedding projection. That term is ~0.02% of the total.
    config.gbs = 1
    return flux_flops(config) / TFLOP


def wan_tflops_per_sample(geometry: WanGeometry, *, query_tokens: int, context_tokens: int) -> float:
    """TFLOP for one sample carrying a single unpacked sequence.

    This is the per-sample case: one sequence per sample, so the sum of squares
    is just ``query_tokens ** 2``. Callers packing several clips into one
    sequence must use :func:`wan_flops` directly and pass a true sum of squares
    -- see trap 1 in the module docstring.
    """
    flops = wan_flops(
        geometry,
        batch_size=1,
        seqlen_sum=query_tokens,
        seqlen_squared_sum=query_tokens**2,
        cross_seqlen_sum=context_tokens,
        cross_seqlen_product_sum=query_tokens * context_tokens,
    )
    return flops / TFLOP
