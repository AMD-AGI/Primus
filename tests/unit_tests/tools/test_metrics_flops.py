###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Tests for the ported Wan model-FLOPs formula.

The headline assertion is the published reference point: the Wan 2.1 14B
reference workload is 6,184.09 TFLOP for one sample. Everything else here
exists to stop the two documented porting traps from regressing silently.

These are per-sample MODEL FLOP counts -- a property of the architecture and
the input shape, derivable by anyone from this formula and a public diffusers
config. They say nothing about achieved throughput on any hardware.
"""

import pytest

from primus.tools.metrics.flops import (
    TFLOP,
    FluxGeometry,
    WanGeometry,
    flux_tflops_per_sample,
    wan_flops,
    wan_tflops_per_sample,
)

# Wan 2.1 T2V 14B, from the diffusers transformer/config.json. Mirrored as a
# literal rather than loaded from a checkout so the test needs no model on disk.
WAN_14B_CONFIG = {
    "num_layers": 40,
    "num_attention_heads": 40,
    "attention_head_dim": 128,
    "ffn_dim": 13824,
    "in_channels": 16,
    "out_channels": 16,
    "patch_size": [1, 2, 2],
    "text_dim": 4096,
}

# The upstream reference workload: ONE sample of 37,440 query tokens and 512
# context tokens. Not four packed 9,360-token clips -- see
# test_packed_reading_differs.
#
# Settled against the upstream source, not inferred. WanMockDataModuleConfig in
# src/megatron/bridge/diffusion/data/wan/wan_mock_datamodule.py defaults to
# F_latents=24, H_latents=104, W_latents=60, patch_temporal=1, patch_spatial=2,
# context_seq_len=512 and -- decisively -- number_packed_samples=1. mock_batch
# patchifies one latent, giving (24//1) * (104//2) * (60//2) = 37,440 for a
# single sample. The matching test_wan_step.py parametrises ([37440], [37440]),
# a one-element list of sequence lengths.
#
# The upstream perf-test README's "seq_len = F * H * W * number_packed_samples"
# is loose shorthand: it omits the patch divisions and makes packing look baked
# into the published figure. Taking it literally is how the 4 x 9,360 reading
# arose.
REFERENCE_QUERY_TOKENS = 37440
REFERENCE_CONTEXT_TOKENS = 512
REFERENCE_TFLOP_PER_SAMPLE = 6184.09


class _Config:
    """Stand-in for a diffusers config object (attribute access, not a dict)."""

    def __init__(self, values):
        self.__dict__.update(values)


@pytest.fixture
def geometry():
    return WanGeometry.from_diffusers(_Config(WAN_14B_CONFIG))


def test_maps_the_diffusers_config_onto_megatron_field_names(geometry):
    # hidden_size is not a diffusers field: it is heads x head_dim.
    assert geometry.hidden_size == 5120
    assert geometry.ffn_hidden_size == 13824
    assert geometry.kv_channels == 128
    # Wan has no GQA, so every head carries its own KV.
    assert geometry.num_query_groups == geometry.num_attention_heads == 40
    # The text context is projected to the model's width, not kept at text_dim.
    assert geometry.crossattn_emb_size == 5120
    assert geometry.text_dim == 4096
    assert (geometry.patch_temporal, geometry.patch_spatial) == (1, 2)
    # Wan's FFN is plain GELU; a gated unit would raise the MLP term by half.
    assert geometry.gated_linear_unit is False


def test_reproduces_the_published_per_sample_count(geometry):
    """The verification target the port exists to hit."""
    tflop = wan_tflops_per_sample(
        geometry,
        query_tokens=REFERENCE_QUERY_TOKENS,
        context_tokens=REFERENCE_CONTEXT_TOKENS,
    )
    assert tflop == pytest.approx(REFERENCE_TFLOP_PER_SAMPLE, abs=0.01)


def test_latent_geometry_resolves_to_the_reference_token_count(geometry):
    # 24 x 60 x 104 latent at patch [1, 2, 2] -> 24 x 30 x 52.
    assert geometry.query_tokens_per_sample(24, 60, 104) == REFERENCE_QUERY_TOKENS
    # The 21-frame shape the 1.3B bring-up config still uses, one quarter of it.
    assert geometry.query_tokens_per_sample(6, 60, 104) == 9360


def test_packed_reading_differs_and_is_not_the_published_number(geometry):
    """Trap 1: seqlen_squared_sum is the sum of squares, not the square of the sum.

    Four packed 9,360-token clips are NOT the same workload as one 37,440-token
    sample, and conflating them overcounts the quadratic attention term
    fourfold. Pinned here so the distinction cannot be lost in a refactor.
    """
    packed = (
        wan_flops(
            geometry,
            batch_size=4,
            seqlen_sum=4 * 9360,
            seqlen_squared_sum=4 * 9360**2,
            cross_seqlen_sum=4 * 512,
            cross_seqlen_product_sum=4 * 9360 * 512,
        )
        / TFLOP
    )
    assert packed == pytest.approx(3620.14, abs=0.01)
    assert packed != pytest.approx(REFERENCE_TFLOP_PER_SAMPLE, abs=1.0)

    conflated = (
        wan_flops(
            geometry,
            batch_size=4,
            seqlen_sum=4 * 9360,
            seqlen_squared_sum=(4 * 9360) ** 2,
            cross_seqlen_sum=4 * 512,
            cross_seqlen_product_sum=4 * 9360 * 512,
        )
        / TFLOP
    )
    # The conflation is not a rounding difference: it is a different number.
    assert conflated > packed * 1.5


def test_batch_size_does_not_scale_the_result(geometry):
    """Trap 2: batch_size only guards the <= 0 early exit.

    The batch is already aggregated inside the sums, so passing a larger
    batch_size with identical sums must not change the answer.
    """
    kwargs = dict(
        seqlen_sum=REFERENCE_QUERY_TOKENS,
        seqlen_squared_sum=REFERENCE_QUERY_TOKENS**2,
        cross_seqlen_sum=REFERENCE_CONTEXT_TOKENS,
        cross_seqlen_product_sum=REFERENCE_QUERY_TOKENS * REFERENCE_CONTEXT_TOKENS,
    )
    assert wan_flops(geometry, batch_size=1, **kwargs) == wan_flops(geometry, batch_size=64, **kwargs)


def test_non_positive_batch_is_zero_not_an_error(geometry):
    assert (
        wan_flops(
            geometry,
            batch_size=0,
            seqlen_sum=None,
            seqlen_squared_sum=None,
            cross_seqlen_sum=None,
            cross_seqlen_product_sum=None,
        )
        == 0
    )


def test_missing_runtime_metadata_raises_rather_than_guessing(geometry):
    with pytest.raises(ValueError, match="runtime self- and cross-attention"):
        wan_flops(
            geometry,
            batch_size=1,
            seqlen_sum=REFERENCE_QUERY_TOKENS,
            seqlen_squared_sum=None,
            cross_seqlen_sum=REFERENCE_CONTEXT_TOKENS,
            cross_seqlen_product_sum=1,
        )


def test_counts_model_flops_not_hardware_flops():
    """The convention, checked against an independent count: 3x one forward pass.

    A tiny geometry's forward matmul FLOPs are summed by hand below (2 x m x n x k per
    GEMM, 4 x S^2 x h for self-attention scores and values). Model FLOPs are exactly
    3x that (1 forward + 2 backward); a recompute term or a different backward factor
    in wan_flops would break the equality.
    """
    g = WanGeometry(
        num_layers=2,
        hidden_size=8,
        ffn_hidden_size=16,
        num_attention_heads=2,
        kv_channels=4,
        num_query_groups=2,
        crossattn_emb_size=8,
        patch_spatial=2,
        patch_temporal=1,
        in_channels=4,
        out_channels=4,
        text_dim=6,
    )
    s, c, h, f, pv = 10, 3, 8, 16, 4  # query tokens, context tokens, hidden, ffn, patch volume
    per_layer = (
        2 * s * h * (3 * h)  # self-attention QKV projection
        + 4 * s * s * h  # self-attention scores and weighted values
        + 2 * s * h * h  # self-attention output projection
        + 2 * s * h * h  # cross-attention Q projection
        + 2 * c * h * (2 * h)  # cross-attention K and V projections of the context
        + 4 * s * c * h  # cross-attention scores and weighted values
        + 2 * s * h * h  # cross-attention output projection
        + 2 * s * h * f * 2  # MLP up and down projections
    )
    forward = (
        2 * per_layer
        + 2 * s * 4 * pv * h  # patch embedding
        + 2 * c * (6 * h + h * h)  # text embedding (two-layer projection)
        + 2 * s * h * 4 * pv  # output head
    )
    total = wan_flops(
        g,
        batch_size=1,
        seqlen_sum=s,
        seqlen_squared_sum=s * s,
        cross_seqlen_sum=c,
        cross_seqlen_product_sum=s * c,
    )
    assert total == 3 * forward


FLUX_SCHNELL_CONFIG = {
    "num_layers": 19,
    "num_single_layers": 38,
    "num_attention_heads": 24,
    "attention_head_dim": 128,
    "in_channels": 64,
    "pooled_projection_dim": 768,
}

# Measured against a real FluxTransformer2DModel under FlopCounterMode at the
# production shape, with attention added analytically because the counter scores
# only aten.addmm there. See flux_tflops_per_sample's docstring.
FLUX_MEASURED_TFLOP_PER_SAMPLE = 223.15


def test_maps_the_flux_config_onto_the_upstream_field_names():
    geometry = FluxGeometry.from_diffusers(_Config(FLUX_SCHNELL_CONFIG))
    assert geometry.hidden_size == 3072
    assert (geometry.num_double_layers, geometry.num_single_layers) == (19, 38)
    assert geometry.pooled_projection_dim == 768
    # Flux packs 2x2, so a 128x128 VAE latent is a 64x64 grid.
    assert geometry.image_tokens_per_sample(128, 128) == 4096


def test_flux_count_is_within_a_few_percent_of_the_measured_reference():
    """Upstream's flux_flops is used as-is; this pins how far off it is.

    It is low, not high, which understates our own throughput rather than
    flattering it. If this drifts, the number stops being publishable.
    """
    # Skip only when nemo_automodel itself is absent: if it is present but flux_flops
    # has moved or been renamed, the test must fail rather than skip.
    pytest.importorskip("nemo_automodel")
    geometry = FluxGeometry.from_diffusers(_Config(FLUX_SCHNELL_CONFIG))
    tflop = flux_tflops_per_sample(geometry, image_tokens=4096, text_tokens=512)
    assert tflop is not None, "nemo_automodel is importable but flux_flops is not"

    assert tflop == pytest.approx(218.21, abs=0.01)
    ratio = tflop / FLUX_MEASURED_TFLOP_PER_SAMPLE
    assert 0.95 < ratio < 1.0, f"flux_flops is {ratio:.3f} of the measured count"


def test_token_helpers_reject_a_latent_the_patch_does_not_divide(geometry):
    with pytest.raises(ValueError, match="not a positive multiple"):
        geometry.query_tokens_per_sample(8, 61, 104)
    with pytest.raises(ValueError, match="positive even"):
        FluxGeometry.image_tokens_per_sample(127, 128)


def test_non_square_spatial_patch_is_rejected():
    with pytest.raises(ValueError, match="square spatial patch"):
        WanGeometry.from_diffusers(_Config({**WAN_14B_CONFIG, "patch_size": [1, 2, 4]}))
