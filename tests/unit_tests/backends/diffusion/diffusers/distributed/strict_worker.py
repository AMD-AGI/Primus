###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_strict_cpu.py`` (gloo, CPU): a multi-rank run whose distributed component is unavailable or
whose FSDP hook is missing must fail fast on every rank instead of training unsynchronised replicas."""

import os
import sys

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

_REGISTER = "primus.backends.diffusion.diffusers.distributed.register"


def run(rank, world, port, mode):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run(mode)
    finally:
        dist.destroy_process_group()


def _build():
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    options.load(
        {
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    pmesh = build_mesh(resolve_dims(dist.get_world_size()), "cpu")
    set_parallel_mesh(pmesh)
    torch.manual_seed(0)
    engine = DiffusersEngine(
        tm.TinyWan(**dict(tm.WAN_CONFIG, num_attention_heads=2)), EngineConfig(device="cpu")
    )
    engine.initialize()
    return engine, pmesh


def _run(mode):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points
    from primus.backends.diffusion.diffusers.trainer.trainer import assert_sharded

    if mode == "no_distributed":
        sys.modules[_REGISTER] = None  # the package cannot be imported
        try:
            components.load_all()
        except ImportError as exc:
            assert "distributed" in str(exc), exc
            return
        raise AssertionError("load_all did not raise with the distributed package unavailable")

    components.load_all()
    if mode == "wrapped":
        engine, pmesh = _build()
        assert_sharded(engine, pmesh)  # passes
        return
    # the FSDP hook is missing (what a skipped distributed package used to leave behind)
    extension_points.model_build_hooks[:] = [
        h for h in extension_points.model_build_hooks if h.name != "fsdp"
    ]
    if mode == "no_hook":
        engine, pmesh = _build()
        try:
            assert_sharded(engine, pmesh)
        except RuntimeError as exc:
            assert "FSDPModule" in str(exc), exc
            return
        raise AssertionError("assert_sharded accepted an unwrapped multi-rank model")
    raise ValueError(mode)
