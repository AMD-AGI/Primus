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
  (``encode_video(deterministic=True)``) on the same VAE: the same shape, finite, repeatable from one seed, and a
  draw of the posterior (``z = (sample - mean) / std`` has the statistics of N(0, 1), a second seed gives a second
  sample). The route with the default configuration (``sample: false``) returns that posterior mean. "Repeatable" and
  "returns" hold up to the VAE's GPU rounding: the noise draw from one seed is exactly the same, but two float16
  convolution calls on the same pixels may differ by a few ulp, so encodes are compared with a tolerance derived from
  the VAE dtype, not bitwise. The Wan posterior std (about 1e-4) is below that rounding, so no float16 sample can be
  compared with a separate float16 encode of the mean: the draw is checked on a float16 route with the posterior held
  fixed, and end to end on a float32 route (``vae_dtype: float32``), where the rounding is far below the std. The
  comparison against an AutoModel preprocessing cache entry of the same clip is not part of this test: it needs that
  tool's output directory.

Skipped without a GPU or when the stock Wan2.1-T2V-1.3B-Diffusers directory is not mounted.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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


def check_posterior_draw(draw, other, mean, std, what: str, note: str = "") -> None:
    """``draw`` (seed 1) and ``other`` (seed 2) are samples of the posterior ``(mean, std)``.

    A posterior draw has z = (draw - mean) / std ~ N(0, 1): mean |z| = sqrt(2 / pi) = 0.80 (+-0.01 over this many
    latents) and no |z| near 6.5. Rounding r in ``mean`` raises mean |z| only by about sqrt(1 + (r / std)^2); a route
    that returned the mean would give r / std, far below 0.6. Another seed moves each latent by about
    std * |N(0, 2)|, 1.13 std on average. None of this depends on the size of the posterior std.
    """
    mean, std = mean.float(), std.float()
    z = (draw - mean) / std
    zbar, zmax = z.abs().mean().item(), z.abs().max().item()
    moved = ((draw - other).abs().mean() / std.mean()).item()
    seen = (
        f"{what}: mean |z| {zbar:.3f}, max |z| {zmax:.2f}, mean |draw - other seed| {moved:.3f} std, posterior std "
        f"min / median / max {std.min().item():.3g} / {std.median().item():.3g} / {std.max().item():.3g}{note}"
    )
    assert 0.6 < zbar < 1.0, f"the route samples the posterior (AutoModel caches its mean): {seen}"
    assert zmax < 6.5, f"the sample is within 6 sigma of the mean: {seen}"
    assert moved > 0.5, f"another seed gives another sample: {seen}"


def check_wan_vae(pipe: str, device: str) -> None:
    """Route sample and default route against the posterior mean AutoModel caches, on the same VAE."""
    route = WanVae(OnlineEncoderConfig(route="wan", model=pipe, sample=True), device)
    # Separate encodes of the same pixels on a GPU are not bitwise equal: convolution accumulation order is not
    # repeatable between calls, so the float16 results differ by about one ulp (seen: -0.76465 vs -0.76514). The noise
    # draw from one seed is exact; only the encode's rounding moves. Compare separate encodes with 4 * eps of the VAE
    # dtype (4 to 8 ulp), both relative to the value and absolute at unit scale.
    eps = torch.finfo(route.vae.dtype).eps
    rtol = atol = 4 * eps

    def close(x: torch.Tensor, y: torch.Tensor, what: str) -> None:
        torch.testing.assert_close(x, y, rtol=rtol, atol=atol, msg=lambda m: f"{what} (eps {eps:.3g}): {m}")

    def seeded(seed: int) -> torch.Generator:
        return torch.Generator(device).manual_seed(seed)

    gen = torch.Generator().manual_seed(0)
    pixels = torch.rand(1, 3, 9, 64, 64, generator=gen).mul(2).sub(1)  # [-1, 1], 4k + 1 frames
    a = route.encode(pixels, generator=seeded(1))
    b = route.encode(pixels, generator=seeded(1))
    close(a, b, "one seed, one sample")

    with torch.no_grad():
        dist = route.vae.encode(pixels.to(device=route.vae.device, dtype=route.vae.dtype)).latent_dist
    mean = dist.mean.float()
    assert a.dtype == torch.float32 and a.shape == mean.shape and torch.isfinite(a).all()

    # The default route (sample false) encodes the posterior mean, as encode_video(deterministic=True) does.
    default = WanVae(OnlineEncoderConfig(route="wan", model=pipe), device)
    c = default.encode(pixels, generator=seeded(1))
    assert c.dtype == torch.float32
    close(c, mean, "the default route encodes the posterior mean")
    close(c, default.encode(pixels), "the mean needs no generator")

    # Is the sample a draw of the posterior? The Wan posterior std (about 1e-4) is below the float16 spacing of the
    # latents (about 1e-3), so a sample formed in float16 would be the mean, and a separate float16 encode of the mean
    # differs from this one by more than the std: neither can be compared against a separate float16 encode.
    # (1) The float16 route with the posterior held fixed: the draw is the only thing that varies.
    fixed = SimpleNamespace(latent_dist=dist)
    with mock.patch.object(route.vae, "encode", return_value=fixed):
        draws = [route.encode(pixels, generator=seeded(seed)) for seed in (1, 2)]
    check_posterior_draw(
        *draws, mean, torch.exp(0.5 * dist.logvar.float()), "float16 VAE, posterior held fixed"
    )
    # (2) End to end on a float32 route: separate encodes agree to about 1e-6, below the smallest std.
    route32 = WanVae(OnlineEncoderConfig(route="wan", model=pipe, sample=True, vae_dtype="float32"), device)
    assert route32.vae.dtype == torch.float32
    with torch.no_grad():
        dist32 = route32.vae.encode(pixels.to(device=route32.vae.device, dtype=torch.float32)).latent_dist
    a32, b32, other32 = (route32.encode(pixels, generator=seeded(seed)) for seed in (1, 1, 2))
    check_posterior_draw(
        a32, other32, dist32.mean, torch.exp(0.5 * dist32.logvar), "float32 VAE",
        f", largest |a - b| between the same-seed encodes {(a32 - b32).abs().max().item():.3g}",
    )  # fmt: skip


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
