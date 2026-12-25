#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""A synthetic preference task for the ``dpo`` objective, and the three DPO + LoRA recipes that train on it.

The task has a known answer: the **chosen** sample is a real encoded latent, the **rejected** sample is the same latent
with its 4x4 spatial patches shuffled (one random permutation of the patch grid per sample, the same for every channel
and frame). A model that has learned what natural latents look like prefers the unshuffled one. It is a mechanics proof
(does the loss, the pair source, the LoRA reference and the optimizer move a model towards the preferred sample?), not a
claim about alignment quality.

``build``      read an encoded latent cache (the ``.meta`` dataset of ``data/latents.py``), split its samples into
               train and held-out, and write ``train/{chosen,rejected}`` and ``heldout/{chosen,rejected}`` caches that
               carry the same file names in the same order (what ``data.source: preference_pairs`` checks). The
               default is 256 train and 64 held-out pairs; the held-out chosen latents are never in the train split.
``synthetic``  write a small random smooth-field cache (for CPU dry runs; not a real latent distribution).
``configs``    write one experiment recipe per beta (500, 2000, 5000 by default; 200 steps, LoRA rank 16, the adapter-off
               reference), for 2 GPUs under FSDP2.

    dpo_pairs.py build --source <encoded cache> --out <dir> [--train 256 --heldout 64 --patch 4 --seed 0]
    dpo_pairs.py configs --pairs <dir> --model <wan diffusers dir> --out <dir> [--betas 500 2000 5000]
    dpo_pairs.py synthetic --out <dir> --n 40

``dpo_heldout.py`` scores a trained adapter on the held-out pairs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402

DEFAULT_BETAS = (500.0, 2000.0, 5000.0)
SHARD_SIZE = 4096


# ----------------------------------------------------------------------------- the corruption
def patch_permutation(n: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """A random permutation of ``n`` patches that is never the identity (a shuffled sample must differ)."""
    if n < 2:
        raise ValueError("a patch shuffle needs at least 2 patches")
    for _ in range(100):
        perm = torch.randperm(n, generator=generator)
        if not torch.equal(perm, torch.arange(n)):
            return perm
    raise RuntimeError("could not draw a non-identity permutation")  # unreachable for n >= 2


def patch_shuffle(
    latents: torch.Tensor, patch: int = 4, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Shuffle the ``patch x patch`` spatial blocks of the last two dims of ``latents`` (``[..., H, W]``).

    One permutation of the block grid for the whole tensor: every channel and frame moves the same way, so the values
    of a block stay together and only the layout changes. ``H`` and ``W`` must be multiples of ``patch``."""
    h, w = latents.shape[-2:]
    if patch < 1 or h % patch or w % patch:
        raise ValueError(f"latent height/width {h}x{w} is not a multiple of the patch size {patch}")
    lead = latents.shape[:-2]
    gh, gw = h // patch, w // patch
    x = latents.reshape(*lead, gh, patch, gw, patch).movedim(-3, -2)  # [..., gh, gw, p, p]
    x = x.reshape(*lead, gh * gw, patch, patch)
    perm = patch_permutation(gh * gw, generator)
    x = x[..., perm, :, :]
    x = x.reshape(*lead, gh, gw, patch, patch).movedim(-2, -3)  # [..., gh, p, gw, p]
    return x.reshape(*lead, h, w).contiguous()


# ----------------------------------------------------------------------------- cache io
def _shape_dir(h: int, w: int) -> str:
    return f"{w}x{h}"


class CacheWriter:
    """Writes a ``.meta`` latent cache (the format ``LatentIndex`` reads): per-sample files under ``<W>x<H>/`` and
    sharded metadata. Files are listed in the order they are added."""

    def __init__(self, root: str):
        self.root = root
        self.items: List[Dict[str, Any]] = []
        os.makedirs(root, exist_ok=True)

    def add(self, name: str, sample: Dict[str, Any], height: int, width: int, frames: int) -> None:
        d = os.path.join(self.root, _shape_dir(height, width))
        os.makedirs(d, exist_ok=True)
        torch.save(sample, os.path.join(d, name))
        self.items.append(
            {
                "cache_file": f"{_shape_dir(height, width)}/{name}",
                "bucket_resolution": [width, height],
                "num_frames": frames,
            }
        )

    def close(self) -> str:
        shards = []
        for i in range(0, len(self.items), SHARD_SIZE):
            fname = f"metadata_shard_{len(shards):04d}.json"
            with open(os.path.join(self.root, fname), "w") as f:
                json.dump(self.items[i : i + SHARD_SIZE], f)
            shards.append(fname)
        with open(os.path.join(self.root, "metadata.json"), "w") as f:
            json.dump({"shards": shards, "total_items": len(self.items)}, f)
        return self.root


def write_synthetic_cache(
    root: str,
    n: int,
    *,
    latent_shape: Sequence[int] = (4, 2, 16, 16),
    text_dim: int = 24,
    text_len: int = 6,
    seed: int = 0,
) -> str:
    """``n`` random latents ``[1, C, T, H, W]``: a smooth spatial layout shared by all samples plus a smooth
    per-sample field and a little noise, with random text embeddings. For dry runs and tests; not a real latent
    distribution."""
    c, t, h, w = latent_shape
    g = torch.Generator().manual_seed(seed)

    def smooth(coarse_hw: int, scale: float) -> torch.Tensor:
        coarse = torch.randn(1, c * t, coarse_hw, coarse_hw, generator=g)
        up = torch.nn.functional.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)
        return scale * up.reshape(1, c, t, h, w)

    # one fixed spatial layout shared by every sample (like the sky above the ground in photographs), so that the
    # position of a block carries information and a block shuffle leaves the data distribution
    template = smooth(max(h // 4, 2), 1.0)
    writer = CacheWriter(root)
    for i in range(n):
        lat = template + smooth(max(h // 8, 2), 0.3) + 0.05 * torch.randn(1, c, t, h, w, generator=g)
        writer.add(
            f"s{i:05d}.meta",
            {
                "video_latents": lat.half(),
                "text_embeddings": torch.randn(1, text_len, text_dim, generator=g).half(),
                "prompt": f"prompt {i}",
                "video_path": f"video_{i}.mp4",
            },
            height=h * 8,
            width=w * 8,
            frames=(t - 1) * 4 + 1,
        )
    return writer.close()


def build_pairs(
    source: str,
    out: str,
    *,
    n_train: int = 256,
    n_heldout: int = 64,
    patch: int = 4,
    seed: int = 0,
    shuffles_per_sample: int = 1,
) -> Dict[str, Any]:
    """Split the samples of an encoded cache and write the chosen / rejected caches (see the module docstring).

    With ``shuffles_per_sample`` k > 1 every source sample gives k pairs (k different shuffles of one chosen latent);
    the split is by source sample, so no held-out chosen latent is in the train split. Returns the manifest.
    """
    from primus.backends.diffusion.diffusers.data.latents import (
        LatentIndex,
        load_sample,
    )

    if shuffles_per_sample < 1:
        raise ValueError("shuffles_per_sample must be >= 1")
    index = LatentIndex(source)
    need_train = math.ceil(n_train / shuffles_per_sample)
    need_held = math.ceil(n_heldout / shuffles_per_sample)
    if len(index) < need_train + need_held:
        raise ValueError(
            f"the source has {len(index)} samples; {need_train} train + {need_held} held-out source samples are needed "
            f"for {n_train}/{n_heldout} pairs at {shuffles_per_sample} shuffle(s) per sample"
        )
    order = torch.randperm(len(index), generator=torch.Generator().manual_seed(seed)).tolist()
    split_ids = {"heldout": order[:need_held], "train": order[need_held : need_held + need_train]}
    split_n = {"train": n_train, "heldout": n_heldout}
    gen = torch.Generator().manual_seed(seed + 1)
    manifest: Dict[str, Any] = {
        "source": source, "seed": seed, "patch": patch, "shuffles_per_sample": shuffles_per_sample, "splits": {},
    }  # fmt: skip
    for split in ("train", "heldout"):
        w_c = CacheWriter(os.path.join(out, split, "chosen"))
        w_r = CacheWriter(os.path.join(out, split, "rejected"))
        names, n = [], 0
        for i in split_ids[split]:
            sample = load_sample(index.path(i))
            height, width, frames = index.shape(i)
            lat = sample["video_latents"]
            for k in range(shuffles_per_sample):
                if n >= split_n[split]:
                    break
                name = index.names[i].decode()
                if shuffles_per_sample > 1:
                    name = f"{os.path.splitext(name)[0]}_v{k}.meta"
                base = {key: val for key, val in sample.items() if key != "video_latents"}
                w_c.add(name, {**base, "video_latents": lat}, height, width, frames)
                w_r.add(
                    name, {**base, "video_latents": patch_shuffle(lat, patch, gen)}, height, width, frames
                )
                names.append(name)
                n += 1
        w_c.close(), w_r.close()
        manifest["splits"][split] = {"pairs": n, "source_samples": len(split_ids[split]), "names": names}
    with open(os.path.join(out, "pairs_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


# ----------------------------------------------------------------------------- recipes
RECIPE = """\
# Mechanics proof, synthetic preference task: Diffusion-DPO + LoRA on Wan 2.1 T2V 1.3B (diffusers path), beta {beta:g}.
# chosen = encoded latents, rejected = the same latents with 4x4 spatial patches shuffled. Reference: the same model
# with the adapter off. 2 GPUs under FSDP2. The learning rate is not tuned.
work_group: local
user_name: local
exp_name: wan2.1_t2v_1.3b_dpo_synthetic_beta{beta:g}
workspace: {workspace}

platform:
  config: platform_local.yaml

modules:
  post_trainer:
    framework: diffusion
    config: post_trainer.yaml

    model: wan2.1_t2v_1.3b_diffusers.yaml
    overrides:
      model:
        config:
          load_from_pretrained_path: {model}
      training:
        steps: {steps}
        gradient_accumulation_steps: 1
        output_dir: {output_dir}
        save_steps: 0
        seed: 10007

      data:
        source: preference_pairs
        path: {chosen}
        rejected_path: {rejected}

      optimizer:
        lr: {lr:g}
        weight_decay: 0.0

      lr_scheduler:
        type: constant

      primus_diffusion_data:
        batch_size: {batch_size}
        shuffle: true
        seed: 10007

      primus_diffusion_objective:
        name: dpo
        timestep_scheme: {scheme}
        shift: {shift:g}

      primus_diffusion_attention:
        backend: {attention}

      primus_diffusion_lora:
        rank: 16

      primus_diffusion_dpo:
        beta: {beta:g}
        reference: lora_off
"""


def write_recipes(
    out_dir: str,
    pairs_dir: str,
    model: str,
    *,
    betas: Sequence[float] = DEFAULT_BETAS,
    steps: int = 200,
    lr: float = 5e-5,
    batch_size: int = 2,
    scheme: str = "logit_normal",
    shift: float = 3.0,
    attention: str = "sdpa",
    run_root: Optional[str] = None,
) -> List[str]:
    """One recipe per beta, returned as file paths. ``run_root`` holds each run's output (default ``<out_dir>/runs``)."""
    os.makedirs(out_dir, exist_ok=True)
    run_root = os.path.abspath(run_root or os.path.join(out_dir, "runs"))
    paths = []
    for beta in betas:
        tag = f"beta{beta:g}"
        text = RECIPE.format(
            beta=beta,
            workspace=os.path.join(run_root, "workspace"),
            model=os.path.abspath(model),
            steps=steps,
            output_dir=os.path.join(run_root, tag),
            chosen=os.path.abspath(os.path.join(pairs_dir, "train", "chosen")),
            rejected=os.path.abspath(os.path.join(pairs_dir, "train", "rejected")),
            lr=lr,
            batch_size=batch_size,
            scheme=scheme,
            shift=shift,
            attention=attention,
        )
        path = os.path.join(out_dir, f"wan2.1_t2v_1.3b_dpo_synthetic_{tag}.yaml")
        with open(path, "w") as f:
            f.write(text)
        paths.append(path)
    return paths


# ----------------------------------------------------------------------------- cli
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the train / held-out chosen and rejected caches")
    b.add_argument("--source", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--train", type=int, default=256)
    b.add_argument("--heldout", type=int, default=64)
    b.add_argument("--patch", type=int, default=4)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--shuffles-per-sample", type=int, default=1)
    s = sub.add_parser("synthetic", help="write a random smooth-field cache (dry runs)")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("configs", help="write the DPO recipes, one per beta")
    c.add_argument("--pairs", required=True, help="the --out of build")
    c.add_argument("--model", required=True, help="Wan 2.1 T2V 1.3B diffusers directory")
    c.add_argument("--out", required=True)
    c.add_argument("--betas", type=float, nargs="+", default=list(DEFAULT_BETAS))
    c.add_argument("--steps", type=int, default=200)
    c.add_argument("--lr", type=float, default=5e-5)
    c.add_argument("--batch-size", type=int, default=2)
    c.add_argument("--attention", default="sdpa", choices=("sdpa", "flash"))
    c.add_argument("--run-root", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        m = build_pairs(args.source, args.out, n_train=args.train, n_heldout=args.heldout, patch=args.patch,
                        seed=args.seed, shuffles_per_sample=args.shuffles_per_sample)  # fmt: skip
        print(json.dumps({k: v["pairs"] for k, v in m["splits"].items()}))
    elif args.cmd == "synthetic":
        print(write_synthetic_cache(args.out, args.n, seed=args.seed))
    else:
        for p in write_recipes(args.out, args.pairs, args.model, betas=args.betas, steps=args.steps, lr=args.lr,
                               batch_size=args.batch_size, attention=args.attention, run_root=args.run_root):  # fmt: skip
            print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
