###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``python -m primus.backends.diffusion.diffusers.generate --config gen.yaml [--set key=value ...]``

Prompt -> image / video from a Primus export (or ``final/``) directory, optionally with a LoRA-only checkpoint. The
YAML holds the ``primus_diffusion_generate`` section (and optionally ``primus_diffusion_sampler``); ``--set`` overrides
a key of the generate section (the value is read as YAML: ``--set seed=3 --set prompt="a red fox"``). No environment
variables are read. Step checkpoints (DCP) are not read: use the diffusers-format ``final/`` directory or the export.
Standard output holds the saved paths, one per line; log lines go to standard error.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from typing import List, Optional

import yaml

from primus.backends.diffusion.diffusers import components, options
from primus.backends.diffusion.diffusers.generate.config import SECTION, GenerateConfig


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="primus-diffusers-generate", description=__doc__.split("\n\n")[1])
    p.add_argument("--config", required=True, help="YAML with a primus_diffusion_generate section")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a generate key")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> GenerateConfig:
    with open(args.config) as f:
        params = yaml.safe_load(f) or {}
    section = dict(params.get(SECTION) or {})
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        section[key.strip()] = yaml.safe_load(value)
    params[SECTION] = section
    components.load_all()
    options.load(params)
    options.validate()
    return GenerateConfig.from_options()


def main(argv: Optional[List[str]] = None) -> int:
    from primus.backends.diffusion.diffusers.generate.core import (
        generate,
        load_model,
        load_pipeline,
        write_outputs,
    )

    cfg = build_config(parse_args(argv))
    # The Primus logger is not set up here and then writes to standard output, where the paths go.
    with contextlib.redirect_stdout(sys.stderr):
        model, pipe = load_model(cfg), load_pipeline(cfg)
        paths = write_outputs(generate(model, pipe, cfg), cfg)
    print("\n".join(paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
