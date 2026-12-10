#!/usr/bin/env python
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Write a weightless FLUX.3 Image Klein base config directory, for pretraining from scratch.

WHY THIS EXISTS. The AutoModel diffusion recipe's pretrain path reads the
transformer's config from a local directory and builds a randomly initialized
model from it. It needs ``<dir>/transformer/config.json`` and NO weights.

Both FLUX.3 Image Klein repos on the Hugging Face Hub are gated, the config files
included, and the recipe resolves a repo id with a full snapshot download. So
nothing here downloads or authenticates: the released base transformer's values
are held below as constants, the model is built from them on the meta device
(structure and registered config, no parameter storage), and only the config is
written.

The values are the base transformer config Black Forest Labs publishes in its
public FLUX.3 Image Klein Space (``configs/base/transformer/config.json`` in
huggingface.co/spaces/black-forest-labs/flux-3-image-klein), which leaves
``flow_map`` at its default of false. A model built from them has 5,538,458,368
parameters, the count the Hub reports for the released base weights; the model
card's 5.6B label refers to this transformer. The values also equal the
``Flux3Transformer2DModel`` constructor defaults in diffusers 0.42.1 and 0.43.0.
They are constants rather than read from the class so that a change to those
defaults in a later diffusers cannot silently change the model this tool
describes.

USAGE:
    python tools/automodel/make_flux3_config_dir.py --out <dir>

Then point ``model.pretrained_model_name_or_path`` at that directory. The Primus
FLUX.3 presets under ``primus/configs/`` expect exactly this layout.

The written config is reloaded and the model rebuilt from it on the meta device
before this exits, so a malformed directory fails here rather than several
minutes into a distributed job.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Black Forest Labs' published base transformer config; see the module docstring.
FLUX3_KLEIN_BASE_CONFIG = {
    "in_channels": 128,
    "cond_in_channels": 128,
    "num_layers": 5,
    "num_single_layers": 28,
    "attention_head_dim": 128,
    "num_attention_heads": 24,
    "joint_attention_dim": 20480,
    "timestep_channels": 256,
    "mlp_ratio": 3.0,
    "axes_dims_rope": [32, 32, 32, 32],
    "rope_theta": 10000,
    "eps": 1e-06,
    "flow_map": False,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        default="./flux3_klein_base_config",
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
            'e.g. \'{"num_layers": 1, "num_single_layers": 4}\'.'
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
        return isinstance(value, list) and len(value) > 0 and all(_is_int(v) for v in value)
    return True


def resolve_config(overrides=None) -> dict:
    """The released base config with ``overrides`` applied.

    Raises:
        ValueError: an override names a key the released config does not have,
            has a different type from the released value, or turns on
            ``flow_map``; or the result has ``axes_dims_rope`` that do not sum to
            ``attention_head_dim``, which the model builds but fails on at its
            first forward. The flow-map variant is the step-distilled checkpoint;
            it needs a ``target_timestep`` that the ``flux3`` adapter never passes,
            so a model built with it would fail at its first forward too.
    """
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(FLUX3_KLEIN_BASE_CONFIG))
    if unknown:
        raise ValueError(f"unknown FLUX.3 config key(s): {', '.join(unknown)}")
    for key, value in overrides.items():
        released = FLUX3_KLEIN_BASE_CONFIG[key]
        if not _has_released_type(released, value):
            raise ValueError(f"{key}={value!r} does not have the type of the released value {released!r}")
    if overrides.get("flow_map"):
        raise ValueError(
            "flow_map=true describes the step-distilled checkpoint, which the flux3 adapter "
            "cannot train (it never passes target_timestep)"
        )
    config = dict(FLUX3_KLEIN_BASE_CONFIG)
    config.update(overrides)
    if sum(config["axes_dims_rope"]) != config["attention_head_dim"]:
        raise ValueError(
            f"axes_dims_rope={config['axes_dims_rope']} sum to {sum(config['axes_dims_rope'])}, "
            f"not attention_head_dim={config['attention_head_dim']}; RoPE rotates the whole head, "
            "so override both together"
        )
    return config


def build_model(config):
    """Construct the transformer on the meta device, allocating no parameter storage."""
    import torch
    from diffusers import Flux3Transformer2DModel

    with torch.device("meta"):
        return Flux3Transformer2DModel(**config)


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
        print(f"[make_flux3_config_dir] {exc}", file=sys.stderr)
        return 2

    try:
        from diffusers import Flux3Transformer2DModel
    except ImportError as exc:
        print(
            f"[make_flux3_config_dir] this diffusers has no FLUX.3 ({exc}). The pinned "
            "AutoModel brings in one that does; install it first by running the prepare hook "
            "from the Primus root:\n"
            "    PYTHONPATH=. python3 runner/helpers/hooks/train/pretrain/automodel/prepare.py \\\n"
            "        --primus_path . --data_path ./data \\\n"
            "        --config examples/automodel/configs/MI355X/diffusion/flux_3_klein_base-synthetic.yaml",
            file=sys.stderr,
        )
        return 1

    model = build_model(config)
    subfolder = os.path.join(args.out, "transformer")
    os.makedirs(subfolder, exist_ok=True)
    model.save_config(subfolder)
    print(f"[make_flux3_config_dir] wrote {os.path.join(subfolder, 'config.json')}")

    # Reloaded and rebuilt from the file, as the recipe will, so a malformed
    # directory fails here instead of partway into a distributed run.
    import torch

    reloaded = Flux3Transformer2DModel.load_config(args.out, subfolder="transformer")
    with torch.device("meta"):
        rebuilt = Flux3Transformer2DModel.from_config(reloaded)
    num_params = sum(p.numel() for p in rebuilt.parameters())
    print(
        "[make_flux3_config_dir] reload OK: "
        f"num_layers={reloaded.get('num_layers')} "
        f"num_single_layers={reloaded.get('num_single_layers')} "
        f"num_attention_heads={reloaded.get('num_attention_heads')} "
        f"attention_head_dim={reloaded.get('attention_head_dim')} "
        f"joint_attention_dim={reloaded.get('joint_attention_dim')} "
        f"params={num_params / 1e9:.3f}B"
    )
    print(
        f"[make_flux3_config_dir] point model.pretrained_model_name_or_path at "
        f"{os.path.abspath(args.out)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
