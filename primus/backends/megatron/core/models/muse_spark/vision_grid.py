###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark vision grid helpers (pure torch, no weights): the data-dependent index tensors
of the NaViT-style vision tower, computed from ``grid_thw`` (per image / video: temporal,
height and width in patches).

They follow HF ``transformers.vision_utils`` as ``MuseSparkVisionModel`` calls them
(``spatial_merge_size`` 1; the 2x2 merge is the final ``pixel_shuffle``):

* :func:`vision_cu_seqlens`: one attention segment per frame (``full_attention`` layers);
* :func:`vision_window_index`: the token order of 32x32-patch windows and their segments
  (``window_attention`` layers); a grid that is not a multiple of the window keeps partial
  windows;
* :func:`vision_position_ids`: raster (h, w) patch positions, repeated per frame;
* :func:`vision_interpolation_indices_and_weights`: the bilinear taps that resample the
  learned square position table to a grid (``grid_sample``, ``align_corners=False``, zero
  padding);
* :func:`vision_pixel_shuffle_index`: the gather that groups each 2x2 block of patches.

An empty ``grid_thw`` (shape ``(0, 3)``: no image) gives empty index tensors.

:func:`host_to_device` moves such a tensor to the activations' device without waiting for the GPU.
"""

import torch
import torch.nn.functional as F

__all__ = [
    "vision_cu_seqlens",
    "vision_window_index",
    "vision_position_ids",
    "vision_interpolation_indices_and_weights",
    "vision_pixel_shuffle_index",
    "pixel_shuffle",
    "check_vision_grid",
    "host_to_device",
]


def host_to_device(tensor: torch.Tensor, device) -> torch.Tensor:
    """``tensor`` (built on the host) on ``device``. To a GPU the copy is queued behind the kernels
    already launched instead of waited for: ``.to()`` from pageable memory returns only when the
    stream has drained -- every kernel the host has launched so far, e.g. the previous step's
    optimizer, or the tower's layers before the pixel shuffle -- and the host launches nothing
    meanwhile. The tensor is pinned and copied with ``non_blocking=True``; PyTorch's pinned
    allocator keeps the block until the copy has run. Same values either way."""
    device = torch.device(device)
    if device.type != "cuda" or tensor.device.type != "cpu" or tensor.numel() == 0:
        return tensor.to(device)
    return tensor.pin_memory().to(device, non_blocking=True)


def _cat_long(parts, device):
    """``torch.cat(parts)``, or an empty long tensor when there is no part (no image)."""
    return torch.cat(parts, dim=0).to(device) if parts else torch.zeros((0,), dtype=torch.long, device=device)


def check_vision_grid(grid_thw: torch.Tensor, merge: int = 1) -> list:
    """``grid_thw`` as a list of ``(t, h, w)`` ints, checked: an integer tensor of shape
    ``(n, 3)``, every t, h, w at least 1, and h, w multiples of ``merge``. Raises ValueError
    naming the bad row. The helpers below call it unless the caller passes ``checked=True``
    (``MuseSparkVisionModel.forward`` checks its grid once)."""
    if not isinstance(grid_thw, torch.Tensor) or grid_thw.dtype not in (torch.int32, torch.int64):
        # bool and uint8 are refused too: a bool grid would read as 1x1x1
        raise ValueError(
            f"image_grid_thw must be an int32 or int64 tensor, got {getattr(grid_thw, 'dtype', type(grid_thw).__name__)}"
        )
    if grid_thw.dim() != 2 or grid_thw.shape[1] != 3:
        raise ValueError(f"image_grid_thw must have shape (n, 3), got {tuple(grid_thw.shape)}")
    rows = [(int(t), int(h), int(w)) for t, h, w in grid_thw.tolist()]
    for i, (t, h, w) in enumerate(rows):
        if t < 1 or h < 1 or w < 1:
            raise ValueError(f"image_grid_thw row {i} is {[t, h, w]}: t, h and w must be >= 1")
        if h % merge or w % merge:
            raise ValueError(
                f"image_grid_thw row {i} is {[t, h, w]}: h and w must each be a multiple of merge_size={merge}"
            )
    return rows


def _rows(grid_thw, merge=1, checked=False):
    """``(t, h, w)`` rows of a grid: checked (:func:`check_vision_grid`) unless ``checked``."""
    if checked:
        return [(int(t), int(h), int(w)) for t, h, w in grid_thw.tolist()]
    return check_vision_grid(grid_thw, merge)


def vision_cu_seqlens(grid_thw: torch.Tensor, checked: bool = False) -> torch.Tensor:
    """int32 ``[0, h*w, 2*h*w, ...]``: one segment per frame of every image / video."""
    if not checked:
        check_vision_grid(grid_thw)
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)


def vision_window_index(grid_thw: torch.Tensor, window_patches: int, checked: bool = False):
    """``(window_index, cu_window_seqlens)``: the token order that puts the patches of each
    ``window_patches x window_patches`` window together (frame by frame), and the int32
    window boundaries in that order (empty windows removed)."""
    if isinstance(window_patches, bool) or not isinstance(window_patches, int) or window_patches < 1:
        raise ValueError(f"window_patches must be a positive integer, got {window_patches!r}")
    window_index, cu = [], [0]
    offset = 0
    for t, h, w in _rows(grid_thw, checked=checked):
        index = torch.arange(t * h * w).reshape(t, h, w)
        # HF pads a whole extra window when the grid is a multiple of the window; the
        # extra windows are empty and dropped below (unique_consecutive)
        pad_h = window_patches - h % window_patches
        pad_w = window_patches - w % window_patches
        nh, nw = (h + pad_h) // window_patches, (w + pad_w) // window_patches
        padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        padded = padded.reshape(t, nh, window_patches, nw, window_patches)
        padded = padded.permute(0, 1, 3, 2, 4).reshape(t, nh * nw, window_patches, window_patches)
        seqlens = (padded != -100).sum([2, 3]).reshape(-1)
        padded = padded.reshape(-1)
        window_index.append(padded[padded != -100] + offset)
        cu.extend((seqlens.cumsum(0) + cu[-1]).tolist())
        offset += t * h * w
    cu = torch.unique_consecutive(torch.tensor(cu, device=grid_thw.device, dtype=torch.int32))
    return _cat_long(window_index, grid_thw.device), cu


def vision_position_ids(grid_thw: torch.Tensor, checked: bool = False) -> torch.Tensor:
    """``(total_patches, 2)`` long: the (row, column) of each patch in raster order, per frame."""
    out = []
    for t, h, w in _rows(grid_thw, checked=checked):
        hpos, wpos = torch.meshgrid(
            torch.arange(h, device=grid_thw.device), torch.arange(w, device=grid_thw.device), indexing="ij"
        )
        out.append(torch.stack([hpos.flatten(), wpos.flatten()], dim=-1).repeat(t, 1))
    if not out:
        return torch.zeros((0, 2), dtype=torch.long, device=grid_thw.device)
    return torch.cat(out, dim=0)


def _axis_taps(index, size, side):
    """Bilinear taps (``align_corners=False``) into a ``side``-long table for positions
    ``index`` on an axis of length ``size``; out-of-range taps get weight 0 (zero padding)."""
    src = (index.to(torch.float32) + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw = floor.long()[:, None] + offsets
    taps = raw.clamp(0, side - 1)
    weights = (1 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0)
    weights = weights * ((raw >= 0) & (raw <= side - 1))
    return taps, weights


def vision_interpolation_indices_and_weights(grid_thw: torch.Tensor, side: int, checked: bool = False):
    """``(indices, weights)``, each ``(total_patches, 4)``: the bilinear taps of each patch
    into the flattened ``side x side`` position table, for the grid ``grid_thw`` given as
    (t, rows, columns) in raster patch order."""
    if not checked:
        check_vision_grid(grid_thw)
    if grid_thw.shape[0] == 0:
        empty = torch.zeros((0, 4), device=grid_thw.device)
        return empty.long(), empty
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum()), device=grid_thw.device) - starts) % (heights * widths)
    row, col = within // widths, within % widths
    h_taps, h_w = _axis_taps(row, heights, side)
    w_taps, w_w = _axis_taps(col, widths, side)
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4)
    return indices, weights


def vision_pixel_shuffle_index(grid_thw: torch.Tensor, merge: int, checked: bool = False) -> torch.Tensor:
    """The gather that puts the ``merge x merge`` patches of each block (per frame) next to
    each other, blocks in raster order."""
    out, offset = [], 0
    for t, h, w in _rows(grid_thw, merge, checked):
        perm = torch.arange(h * w, device=grid_thw.device)
        perm = perm.view(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).reshape(-1)
        if t > 1:
            frames = (torch.arange(t, device=grid_thw.device) * h * w).view(t, 1)
            perm = (perm.unsqueeze(0) + frames).reshape(-1)
        out.append(perm + offset)
        offset += t * h * w
    return _cat_long(out, grid_thw.device)


def pixel_shuffle(
    hidden_states: torch.Tensor, grid_thw: torch.Tensor, merge: int, checked: bool = False, index=None
) -> torch.Tensor:
    """``(patches, d)`` -> ``(patches / merge**2, d * merge**2)``, HF's channel order (the
    merge**2 patches of a block interleaved per channel). ``index``: the grid's
    :func:`vision_pixel_shuffle_index` on the hidden states' device, from a caller that keeps it."""
    dim = hidden_states.shape[-1]
    patches = sum(t * h * w for t, h, w in _rows(grid_thw, merge, checked))
    if hidden_states.shape[0] != patches:
        raise ValueError(
            f"pixel_shuffle: {hidden_states.shape[0]} rows, but image_grid_thw describes {patches} patches"
        )
    if index is None:
        index = host_to_device(
            vision_pixel_shuffle_index(grid_thw, merge, checked=True), hidden_states.device
        )
    hidden_states = hidden_states[index]
    f = merge * merge
    return hidden_states.view(-1, f, dim).permute(0, 2, 1).reshape(-1, dim * f)
