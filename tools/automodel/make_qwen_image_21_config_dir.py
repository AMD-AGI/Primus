#!/usr/bin/env python
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Write a weightless Qwen-Image-2.1 transformer config directory, for pretraining from scratch.

WHY THIS EXISTS. The AutoModel diffusion recipe's pretrain path reads the
transformer's config from a local directory and builds a randomly initialized
model from it. It needs ``<dir>/transformer/config.json`` and NO weights.

Given the repo id instead, Primus fetches only the repository's JSON config files
from the Hub (``automodel.models.config_only_download``). This tool needs no Hub
access at all, so a run works offline and reads nothing from the repository,
whose files are under the Qwen Research License rather than the code's: the
released transformer's values are held below as constants, the model is built
from them on the meta device (structure and registered config, no parameter
storage), and only the config is written. Its overrides also write the smaller
models used for smoke runs.

The values are the released ``transformer/config.json`` of the Qwen/Qwen-Image-2.1
repository on the Hugging Face Hub. A model built from them has 7,115,124,736
parameters in 297 tensors, the size and tensor count of the released transformer
weights' shard index. The values also equal the ``QwenImage21Transformer2DModel``
constructor defaults in diffusers 0.42.1 and 0.43.0. They are constants rather
than read from the class so that a change to those defaults in a later diffusers
cannot silently change the model this tool describes.

USAGE:
    python tools/automodel/make_qwen_image_21_config_dir.py --out <dir>

Then point ``model.pretrained_model_name_or_path`` at that directory. The Primus
Qwen-Image-2.1 presets under ``primus/configs/`` expect exactly this layout.

The written config is reloaded, compared with the resolved values and the model
rebuilt from it on the meta device before this exits (with no overrides, the
rebuilt model must also have the released parameter count), so a malformed
directory fails here rather than several minutes into a distributed job. A
directory that already holds weight files, such as a downloaded snapshot, is
refused, since the result would not be weightless.

An override of ``context_in_dim`` or ``in_channels`` changes what the model
reads, so the synthetic loader needs the matching ``data.dataloader.text_dim``
or ``data.dataloader.in_channels``; otherwise the run fails at its first forward.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

# The released transformer config; see the module docstring.
QWEN_IMAGE_21_CONFIG = {
    "patch_size": 1,
    "in_channels": 64,
    "out_channels": 64,
    "num_layers": 32,
    "attention_head_dim": 128,
    "num_attention_heads": 32,
    "context_in_dim": 4096,
    "mlp_ratio": 3,
    "axes_dims_rope": [16, 56, 56],
    "eps": 1e-06,
    "causal_condition": True,
}
RELEASED_NUM_PARAMS = 7_115_124_736

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        default="./qwen_image_21_config",
        help=(
            "Directory to write. A 'transformer/config.json' is created inside it. "
            "Relative by default, so running this with no arguments writes into the "
            "working directory."
        ),
    )
    parser.add_argument(
        "--overrides",
        default=None,
        help=(
            "Optional JSON object of config values to override, for building a "
            "smaller model than the released one. Useful for a single-GPU smoke test, "
            "e.g. '{\"num_layers\": 4}'. Overriding context_in_dim or in_channels also "
            "needs the synthetic loader's text_dim or in_channels set to match."
        ),
    )
    return parser.parse_args(argv)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _has_released_type(released, value) -> bool:
    if isinstance(released, bool):
        return isinstance(value, bool)
    if isinstance(released, int):
        return _is_int(value)
    if isinstance(released, float):
        return _is_int(value) or isinstance(value, float)
    if isinstance(released, list):
        return isinstance(value, list) and len(value) == len(released) and all(_is_int(v) for v in value)
    return True


def resolve_config(overrides=None) -> dict:
    """The released config with ``overrides`` applied.

    Raises:
        ValueError: an override names a key the released config does not have,
            or has a different type from the released value (``axes_dims_rope``
            keeps its three axes: frame, height, width); a size is below 1;
            ``eps`` is not a finite number above 0; ``causal_condition`` is turned off or ``patch_size`` is not 1; or the
            result has an odd ``axes_dims_rope`` entry, entries that do not sum to
            ``attention_head_dim``, or ``out_channels`` different from
            ``in_channels``. RoPE rotates channel pairs, so each axis needs an
            even width. Without
            ``causal_condition`` the text is modulated from the sample's timestep,
            which is a different model from the released one; the
            ``qwen_image_21`` adapter does not patchify, so it feeds every latent
            pixel as a token and needs ``patch_size`` 1; the flow-matching target
            has the latent's channels; and a head size that RoPE does not cover
            builds but fails at the model's first forward.
    """
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(QWEN_IMAGE_21_CONFIG))
    if unknown:
        raise ValueError(f"unknown Qwen-Image-2.1 config key(s): {', '.join(unknown)}")
    for key, value in overrides.items():
        released = QWEN_IMAGE_21_CONFIG[key]
        if not _has_released_type(released, value):
            raise ValueError(f"{key}={value!r} does not have the type of the released value {released!r}")
    if overrides.get("causal_condition") is False:
        raise ValueError(
            "causal_condition=false modulates the text from the sample's timestep instead of t = 0, "
            "which is a different model from the released one"
        )
    if overrides.get("patch_size", 1) != 1:
        raise ValueError("patch_size must be 1: the qwen_image_21 adapter feeds unpatched latents")
    config = dict(QWEN_IMAGE_21_CONFIG)
    config.update(overrides)
    for key, value in config.items():
        if _is_int(QWEN_IMAGE_21_CONFIG[key]) and value < 1:
            raise ValueError(f"{key}={value} must be at least 1")
    if not (math.isfinite(config["eps"]) and config["eps"] > 0):
        raise ValueError(f"eps={config['eps']} must be finite and greater than 0: it is the RMSNorm epsilon")
    axes = config["axes_dims_rope"]
    if any(axis < 2 or axis % 2 for axis in axes):
        raise ValueError(f"axes_dims_rope={axes} must be even and at least 2: RoPE rotates channel pairs")
    axes_sum = sum(axes)
    if axes_sum != config["attention_head_dim"]:
        raise ValueError(
            f"axes_dims_rope={axes} sum to {axes_sum}, "
            f"not attention_head_dim={config['attention_head_dim']}; RoPE rotates the whole head, "
            "so override both together"
        )
    if config["out_channels"] != config["in_channels"]:
        raise ValueError(
            f"out_channels={config['out_channels']} differs from in_channels={config['in_channels']}; "
            "the model predicts a velocity in latent space, so override both together"
        )
    return config


def _weight_files(out) -> list:
    """Weight files anywhere under ``out``, e.g. when it is a downloaded snapshot."""
    found = []
    for root, _, files in os.walk(out):
        found += sorted(os.path.join(root, name) for name in files if name.endswith(WEIGHT_SUFFIXES))
    return found


def build_model(config):
    """Construct the transformer on the meta device, allocating no parameter storage."""
    import torch
    from diffusers import QwenImage21Transformer2DModel

    with torch.device("meta"):
        return QwenImage21Transformer2DModel(**config)


def main(argv=None) -> int:
    args = parse_args(argv)

    overrides = None
    if args.overrides:
        try:
            overrides = json.loads(args.overrides)
        except json.JSONDecodeError as exc:
            print(f"--overrides is not valid JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(overrides, dict):
            print("--overrides must be a JSON object", file=sys.stderr)
            return 2
    try:
        config = resolve_config(overrides)
    except ValueError as exc:
        print(f"[make_qwen_image_21_config_dir] {exc}", file=sys.stderr)
        return 2
    weights = _weight_files(args.out)
    if weights:
        print(
            f"[make_qwen_image_21_config_dir] {args.out} already holds weights ({weights[0]}), so it "
            "would not be weightless; give an empty or new directory",
            file=sys.stderr,
        )
        return 2

    try:
        from diffusers import QwenImage21Transformer2DModel
    except ImportError as exc:
        print(
            f"[make_qwen_image_21_config_dir] this diffusers has no Qwen-Image-2.1 ({exc}). The "
            "pinned AutoModel brings in one that does; install it first by running the prepare hook "
            "from the Primus root:\n"
            "    PYTHONPATH=. python3 runner/helpers/hooks/train/pretrain/automodel/prepare.py \\\n"
            "        --primus_path . --data_path ./data \\\n"
            "        --config examples/automodel/configs/MI355X/diffusion/qwen_image_21-synthetic.yaml",
            file=sys.stderr,
        )
        return 1

    model = build_model(config)
    subfolder = os.path.join(args.out, "transformer")
    os.makedirs(subfolder, exist_ok=True)
    model.save_config(subfolder)
    print(f"[make_qwen_image_21_config_dir] wrote {os.path.join(subfolder, 'config.json')}")

    # Reloaded and rebuilt from the file, as the recipe will, so a malformed
    # directory fails here instead of partway into a distributed run.
    import torch

    reloaded = QwenImage21Transformer2DModel.load_config(args.out, subfolder="transformer")
    mismatched = sorted(key for key, value in config.items() if reloaded.get(key) != value)
    if mismatched:
        print(
            "[make_qwen_image_21_config_dir] the written config does not reload as resolved: "
            + ", ".join(f"{key}={reloaded.get(key)!r}, expected {config[key]!r}" for key in mismatched),
            file=sys.stderr,
        )
        return 1
    with torch.device("meta"):
        rebuilt = QwenImage21Transformer2DModel.from_config(reloaded)
    num_params = sum(p.numel() for p in rebuilt.parameters())
    if config == QWEN_IMAGE_21_CONFIG and num_params != RELEASED_NUM_PARAMS:
        print(
            f"[make_qwen_image_21_config_dir] the rebuilt model has {num_params:,} parameters, not the "
            f"released transformer's {RELEASED_NUM_PARAMS:,}",
            file=sys.stderr,
        )
        return 1
    print(
        "[make_qwen_image_21_config_dir] reload OK: "
        f"num_layers={reloaded.get('num_layers')} "
        f"num_attention_heads={reloaded.get('num_attention_heads')} "
        f"attention_head_dim={reloaded.get('attention_head_dim')} "
        f"context_in_dim={reloaded.get('context_in_dim')} "
        f"params={num_params / 1e9:.3f}B"
    )
    print(
        f"[make_qwen_image_21_config_dir] point model.pretrained_model_name_or_path at "
        f"{os.path.abspath(args.out)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
