###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A tiny saved Wan and a tiny encoded dataset for the lockstep trajectory tests (CPU unit and GPU integration)."""

import glob
import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    write_dataset,
)

#: 2 layers, heads 2x16, 16 latent channels, small text_dim.
TINY_WAN = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=16,
    in_channels=16,
    out_channels=16,
    text_dim=24,
    freq_dim=16,
    ffn_dim=48,
    num_layers=2,
)
TEXT_LEN = 16
N_SAMPLES = 8


def make_tiny_run(root, seed=0):
    """``(weights_dir, data_dir)``: a random-init tiny Wan saved in diffusers format (fp32) and a latents dataset of
    8 samples (latents ``[1, 16, 3, 8, 8]`` bf16, text ``[1, 16, 24]`` bf16, random, zero-padded rows)."""
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    torch.manual_seed(seed)
    weights = os.path.join(str(root), "weights")
    PrimusWanTransformer(**TINY_WAN).save_pretrained(weights)
    data = write_dataset(
        os.path.join(str(root), "data"), [(64, 64, 9)] * N_SAMPLES, text_dim=TINY_WAN["text_dim"],
        text_len=TEXT_LEN, latent_ch=16,
    )  # fmt: skip
    g = torch.Generator().manual_seed(seed + 1)
    for f in sorted(glob.glob(os.path.join(data, "**", "*.meta"), recursive=True)):
        d = torch.load(f)
        d["video_latents"] = torch.randn(d["video_latents"].shape, generator=g).to(torch.bfloat16)
        rows = (d["text_embeddings"].abs().sum(-1) > 0).float().unsqueeze(-1)  # keep the zero padding rows
        d["text_embeddings"] = (torch.randn(d["text_embeddings"].shape, generator=g) * rows).to(
            torch.bfloat16
        )
        torch.save(d, f)
    return weights, data
