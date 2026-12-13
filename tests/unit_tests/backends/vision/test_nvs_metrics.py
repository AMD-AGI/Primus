###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest

torch = pytest.importorskip("torch")

from primus.backends.vision.models.nvs_metrics import (  # noqa: E402
    novel_view_metrics,
    psnr,
    ssim,
)


def _images(n=2, h=32, w=40, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, h, w, generator=gen)


def test_identical_images_have_perfect_scores():
    gt = _images()
    assert torch.all(psnr(gt, gt) >= 99.0)
    assert torch.allclose(ssim(gt, gt), torch.ones(2), atol=1e-6)


def test_constant_offset_gives_known_psnr():
    gt = torch.full((1, 3, 16, 16), 0.5)
    pred = torch.full((1, 3, 16, 16), 0.6)
    # MSE = 0.01 -> PSNR = 20 dB.
    assert float(psnr(pred, gt)) == pytest.approx(20.0, abs=1e-4)


def test_ssim_drops_for_noise_and_is_bounded():
    gt = _images(seed=1)
    noisy = (gt + 0.2 * torch.randn(gt.shape, generator=torch.Generator().manual_seed(2))).clamp(0, 1)
    value = ssim(noisy, gt)
    assert torch.all(value < 0.95) and torch.all(value > -1.0) and torch.all(value <= 1.0)


def test_psnr_ignores_invalid_pixels():
    gt = torch.full((1, 3, 16, 16), 0.5)
    pred = gt.clone()
    pred[..., :8] = 0.0  # wrong, but masked out
    valid = torch.zeros(1, 1, 16, 16)
    valid[..., 8:] = 1.0
    assert float(psnr(pred, gt, valid)) >= 99.0


def test_ssim_scores_only_windows_with_valid_pixels():
    gt = _images(n=1, h=24, w=32, seed=3)
    noisy = (gt + 0.1 * torch.randn(gt.shape, generator=torch.Generator().manual_seed(4))).clamp(0, 1)
    pred = noisy.clone()
    pred[..., :12] = 0.9  # wrong, and invalid
    valid = torch.zeros(1, 1, 24, 32)
    valid[..., 12:] = 1.0
    # Same as SSIM on the valid part alone: the invalid columns neither add nor remove score.
    expected = ssim(noisy[..., 12:], gt[..., 12:])
    assert torch.allclose(ssim(pred, gt, valid), expected, atol=1e-5)
    assert torch.isnan(ssim(pred, gt, torch.zeros(1, 1, 24, 32))).all()


def test_view_without_valid_pixels_is_left_out():
    gt = torch.full((2, 3, 16, 16), 0.5)
    pred = gt + 0.1  # MSE = 0.01 -> 20 dB on every pixel
    valid = torch.ones(2, 1, 16, 16)
    valid[1] = 0.0
    per_view = psnr(pred, gt, valid)
    assert float(per_view[0]) == pytest.approx(20.0, abs=1e-4) and torch.isnan(per_view[1])
    out = novel_view_metrics(pred, gt, valid, None)
    assert out["nvs_psnr"] == pytest.approx(20.0, abs=1e-4)
    # No valid pixel in any view: no score at all rather than a perfect one.
    assert novel_view_metrics(pred, gt, torch.zeros(2, 1, 16, 16), None) == {}


def test_worldmirror_scores_only_the_target_views():
    from types import SimpleNamespace

    from primus.backends.vision.models.worldmirror import WorldMirrorForTraining

    B, V, H, W = 2, 3, 16, 16
    gt = torch.full((B, V, H, W, 3), 0.5)
    rendered = torch.rand(B, V, H, W, 3, generator=torch.Generator().manual_seed(5))
    rendered[0, 1] = gt[0, 1] + 0.1  # the only target view: 20 dB
    is_target = torch.zeros(B, V, dtype=torch.bool)
    is_target[0, 1] = True
    predictions = {"rendered_colors": rendered, "gt_colors": gt, "valid_masks": torch.ones(B, V, H, W)}
    fake = SimpleNamespace(criterion=SimpleNamespace(losses=[]))
    out = WorldMirrorForTraining._novel_view_metrics(fake, {"is_target": is_target}, predictions)
    assert set(out) == {"nvs_psnr", "nvs_ssim"}
    assert out["nvs_psnr"] == pytest.approx(20.0, abs=1e-4)
    # No target view, or no target flags at all: nothing to report.
    none = WorldMirrorForTraining._novel_view_metrics
    assert none(fake, {"is_target": torch.zeros(B, V, dtype=torch.bool)}, predictions) == {}
    assert none(fake, {}, predictions) == {}


def test_novel_view_metrics_without_lpips_and_empty_input():
    gt = _images()
    out = novel_view_metrics(gt, gt, None, None)
    assert set(out) == {"nvs_psnr", "nvs_ssim"}
    assert novel_view_metrics(gt[:0], gt[:0], None, None) == {}


def test_novel_view_metrics_uses_lpips_when_given():
    gt = _images()

    class FakeLPIPS:
        def __call__(self, a, b, normalize=False):
            return ((a - b) ** 2).mean(dim=(1, 2, 3))

    out = novel_view_metrics(gt, gt, None, FakeLPIPS())
    assert out["nvs_lpips"] == pytest.approx(0.0)
