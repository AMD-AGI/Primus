###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The in-tree Wan online encoder route on a GPU with real weights (one batch).

The unit tests run the route on tiny random pipelines on the CPU in float32. This module runs it where it is meant to
run: UMT5-XXL in bfloat16 and the Wan VAE in float16 on CUDA, a CUDA generator for the posterior sample
(``online.sample: true``; the default takes the posterior mean).

* Text: the route's embeddings against the same encoder in float32 (the AutoModel processor's ``encode_text`` calls,
  without the half-precision cast): relative error below the limit of ``check_wan_text``, rows past each prompt exactly
  zero, the mask equal to the tokenizer's attention mask.
* VAE: the route's posterior sample (``sample: true``) against the posterior mean AutoModel caches
  (``encode_video(deterministic=True)``) on the same VAE: the same shape, finite, within the posterior spread of the
  mean, repeatable from one seed, and not equal to the mean (the route samples). The route with the default
  configuration (``sample: false``) returns that posterior mean exactly. The comparison against an AutoModel
  preprocessing cache entry of the same clip is not part of this test: it needs that tool's output directory.

Skipped without a GPU or when the stock Wan2.1-T2V-1.3B-Diffusers directory is not mounted.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see the diffusers tests' conftest.py)

from primus.backends.diffusion.diffusers.data.encoders import (  # noqa: E402
    OnlineEncoderConfig,
    WanText,
    WanVae,
    prompt_clean,
)

pytestmark = pytest.mark.gpu

#: Mount points tried for the stock Wan 2.1 1.3B diffusers directory (a data volume of the CI / GPU node).
WAN_STOCK_DIRS = (
    Path("/data/models/Wan2.1-T2V-1.3B-Diffusers"),
    Path("/data/Wan2.1-T2V-1.3B-Diffusers"),
)
PROMPTS = [
    "A red fox runs through fresh snow at dawn.",
    "  Two   cyclists &amp; a dog on a coastal road \n",
    "Rain.",
]


def check_wan_text(pipe: str, device: str, rel: float = 0.05) -> None:
    """Route embeddings (``text_dtype`` default) against the float32 encoder on the same device."""
    from transformers import UMT5EncoderModel

    route = WanText(OnlineEncoderConfig(route="wan", model=pipe), device)
    embeds, mask = route.encode(PROMPTS)
    tok = route.tok(
        [prompt_clean(p) for p in PROMPTS], padding="max_length", max_length=route.max_len, truncation=True,
        return_attention_mask=True, return_tensors="pt",
    )  # fmt: skip
    assert torch.equal(mask.cpu(), tok.attention_mask.bool()), "the mask is the tokenizer attention mask"
    assert embeds.shape == (len(PROMPTS), route.max_len, embeds.shape[-1]) and torch.isfinite(embeds).all()
    assert embeds[~mask].abs().sum() == 0, "rows past the prompt are zero"

    ref_enc = UMT5EncoderModel.from_pretrained(pipe, subfolder="text_encoder", torch_dtype=torch.float32)
    ref_enc = ref_enc.eval().requires_grad_(False).to(device)
    with torch.no_grad():
        ids, am = tok.input_ids.to(device), tok.attention_mask.to(device)
        ref = ref_enc(input_ids=ids, attention_mask=am).last_hidden_state * am.unsqueeze(-1)
    err = (embeds.float() - ref).norm() / ref.norm()
    assert err < rel, f"route vs float32 encoder: relative error {err:.4f} (limit {rel})"


def check_wan_vae(pipe: str, device: str) -> None:
    """Route sample and default route against the posterior mean AutoModel caches, on the same VAE."""
    route = WanVae(OnlineEncoderConfig(route="wan", model=pipe, sample=True), device)
    gen = torch.Generator().manual_seed(0)
    pixels = torch.rand(1, 3, 9, 64, 64, generator=gen).mul(2).sub(1)  # [-1, 1], 4k + 1 frames
    a = route.encode(pixels, generator=torch.Generator(device).manual_seed(1))
    b = route.encode(pixels, generator=torch.Generator(device).manual_seed(1))
    assert torch.equal(a, b), "one seed, one sample"

    with torch.no_grad():
        dist = route.vae.encode(pixels.to(device=route.vae.device, dtype=route.vae.dtype)).latent_dist
    mean, std = dist.mean.float(), dist.std.float()
    assert a.dtype == torch.float32 and a.shape == mean.shape and torch.isfinite(a).all()
    assert not torch.equal(a, mean), "the route samples the posterior; AutoModel caches its mean"
    spread = (a - mean).abs() - 6.0 * std
    assert (
        spread <= 2e-3 * (1.0 + mean.abs())
    ).all(), "the sample is within 6 sigma of the mean (fp16 rounding)"

    # The default route (sample false) encodes the posterior mean, as encode_video(deterministic=True) does.
    default = WanVae(OnlineEncoderConfig(route="wan", model=pipe), device)
    c = default.encode(pixels, generator=torch.Generator(device).manual_seed(1))
    assert c.dtype == torch.float32 and torch.equal(c, mean), "the default route encodes the posterior mean"
    assert torch.equal(c, default.encode(pixels)), "the mean needs no generator"


@pytest.fixture(scope="module")
def stock() -> str:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    found = next((d for d in WAN_STOCK_DIRS if (d / "model_index.json").exists()), None)
    if found is None:
        pytest.skip(
            f"stock Wan2.1-T2V-1.3B-Diffusers is not mounted (tried {[str(d) for d in WAN_STOCK_DIRS]})"
        )
    return str(found)


def test_wan_text_route_on_cuda_matches_the_float32_encoder(stock):
    check_wan_text(stock, "cuda")


def test_wan_vae_route_on_cuda_samples_around_the_cached_mean(stock):
    check_wan_vae(stock, "cuda")
