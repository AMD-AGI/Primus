###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Novel-view synthesis metrics (PSNR, SSIM, LPIPS) on the target views of a batch.

Images are float tensors in [0, 1], layout ``[N, 3, H, W]``. ``valid`` is ``[N, 1, H, W]`` (1 where the ground
truth is defined). PSNR is computed over valid pixels only. SSIM uses an 11x11 Gaussian window (sigma 1.5,
the standard setting) and is averaged over the windows that hold only valid pixels. LPIPS is the VGG perceptual
distance that the render loss already uses, computed on the full images. A view with no valid pixel (or no fully
valid SSIM window) scores NaN and is left out of the batch mean.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _valid_or_full(valid, like: torch.Tensor) -> torch.Tensor:
    if valid is None:
        return torch.ones_like(like[:, :1])
    return valid.to(dtype=like.dtype, device=like.device).reshape(like.shape[0], 1, *like.shape[-2:])


def psnr(pred: torch.Tensor, gt: torch.Tensor, valid=None) -> torch.Tensor:
    """Per-image PSNR in dB over valid pixels, NaN for an image with no valid pixel. Returns ``[N]``."""
    mask = _valid_or_full(valid, gt)
    sq = ((pred - gt) ** 2) * mask
    count = mask.sum(dim=(1, 2, 3)) * pred.shape[1]
    mse = sq.sum(dim=(1, 2, 3)) / count.clamp_min(1.0)
    value = -10.0 * torch.log10(mse.clamp_min(1e-10))
    return torch.where(count > 0, value, torch.full_like(value, float("nan")))


def _gaussian_window(size: int, sigma: float, channels: int, like: torch.Tensor) -> torch.Tensor:
    coords = torch.arange(size, dtype=like.dtype, device=like.device) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :])[None, None]
    return window.expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, gt: torch.Tensor, valid=None) -> torch.Tensor:
    """Per-image mean SSIM with an 11x11 Gaussian window, over fully valid windows. Returns ``[N]``."""
    mask = _valid_or_full(valid, gt)
    x, y = pred, gt
    size = min(11, pred.shape[-1], pred.shape[-2])
    if size % 2 == 0:
        size -= 1
    window = _gaussian_window(size, 1.5, pred.shape[1], pred)
    conv = lambda t: F.conv2d(t, window, groups=pred.shape[1])  # noqa: E731
    mu_x, mu_y = conv(x), conv(y)
    sigma_xx = conv(x * x) - mu_x * mu_x
    sigma_yy = conv(y * y) - mu_y * mu_y
    sigma_xy = conv(x * y) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_xx + sigma_yy + c2)
    ssim_map = (num / den).mean(dim=1, keepdim=True)
    box = torch.ones(1, 1, size, size, dtype=mask.dtype, device=mask.device)
    full = (F.conv2d((mask > 0.5).to(mask.dtype), box) >= size * size - 0.5).to(ssim_map.dtype)
    count = full.sum(dim=(1, 2, 3))
    value = (ssim_map * full).sum(dim=(1, 2, 3)) / count.clamp_min(1.0)
    return torch.where(count > 0, value, torch.full_like(value, float("nan")))


def lpips_per_image(lpips_module, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-image LPIPS (VGG). ``lpips_module`` is the ``LPIPS`` instance of the render loss. Returns ``[N]``."""
    value = lpips_module(pred, gt, normalize=True)
    return value.reshape(value.shape[0], -1).mean(dim=1)


def novel_view_metrics(pred: torch.Tensor, gt: torch.Tensor, valid, lpips_module) -> dict[str, float]:
    """Mean PSNR, SSIM and LPIPS over the N target views. Empty input gives an empty dict."""
    if pred.shape[0] == 0:
        return {}
    pred = pred.float().clamp(0.0, 1.0)
    gt = gt.float().clamp(0.0, 1.0)
    out = {
        "nvs_psnr": float(torch.nanmean(psnr(pred, gt, valid)).item()),
        "nvs_ssim": float(torch.nanmean(ssim(pred, gt, valid)).item()),
    }
    if lpips_module is not None:
        out["nvs_lpips"] = float(lpips_per_image(lpips_module, pred, gt).mean().item())
    return {k: v for k, v in out.items() if math.isfinite(v)}
