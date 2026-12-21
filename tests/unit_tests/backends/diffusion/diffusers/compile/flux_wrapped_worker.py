###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Shared by ``test_flux_compile_wrapped.py``: the real model-build hooks (compile_prepare 290, activation
checkpointing 300, FSDP 400, compile 500) on a tiny Flux, with a counting backend instead of inductor."""

import os

import torch
import torch.distributed as dist

from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: F401
    PrimusFluxTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 3}


def step(model, batch_size, train):
    latents, t, cond = tm.flux_batch(batch_size)
    latents.requires_grad_(train)
    if train:
        model.train()
        out = model.predict(latents, t, cond)
        out.square().sum().backward()
    else:
        model.eval()
        with torch.no_grad():
            model.predict(latents, t, cond)


def build_and_count(activation_checkpointing, fsdp, skip_prepare=False):
    """Build through ``extension_points.build_model`` and return the cumulative graph counts after train / eval 2 /
    eval tail 1. ``skip_prepare`` drops the pre-wrap hook (mutation check)."""
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.protocols import extension_points

    torch._dynamo.reset()
    options.reset_for_tests()
    components.load_all()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return gm.forward

    cfg = CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False)
    original = CompileConfig.from_options
    CompileConfig.from_options = classmethod(lambda cls: cfg)
    saved = list(extension_points.model_build_hooks)
    try:
        options.load(
            {
                "primus_diffusion_compile": {"enable": True},
                "primus_diffusion_parallel": {"activation_checkpointing": activation_checkpointing},
            }
        )
        if fsdp:
            from primus.backends.diffusion.diffusers.distributed.mesh import (
                build_mesh,
                resolve_dims,
            )

            set_parallel_mesh(build_mesh(resolve_dims(dist.get_world_size()), "cpu"))
        if skip_prepare:
            extension_points.model_build_hooks[:] = [h for h in saved if h.name != "compile_prepare"]
        torch.manual_seed(0)
        model = PrimusFluxTransformer(**CFG)
        keys = list(model.state_dict())
        model = extension_points.build_model(model, None)
        assert list(model.state_dict()) == keys or fsdp  # FSDP2 keeps names; DTensor values differ
        counts = []
        for bs, train in ((2, True), (2, False), (1, False)):
            step(model, bs, train)
            counts.append(len(graphs))
        return counts
    finally:
        CompileConfig.from_options = original
        extension_points.model_build_hooks[:] = saved
        set_parallel_mesh(None)
        options.reset_for_tests()


def run(rank, world, port, activation_checkpointing, skip_prepare, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        try:
            counts = build_and_count(activation_checkpointing, True, skip_prepare)
        except Exception as exc:  # noqa: BLE001 (reported to the parent as text)
            counts = f"{type(exc).__name__}: {exc}"
        with open(os.path.join(result_dir, f"{rank}.txt"), "w") as f:
            f.write(repr(counts))
    finally:
        dist.destroy_process_group()


def run_prepare_after_fsdp(rank, world, port, result_dir):
    """``prepare_for_compile`` on already FSDP-wrapped blocks raises and leaves their class alone."""
    from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        model = PrimusFluxTransformer(**CFG)
        apply_fsdp(model, build_mesh(resolve_dims(world), "cpu"))
        before = [type(b) for b in model.single_transformer_blocks]
        try:
            model.prepare_for_compile()
            outcome = "did not raise"
        except RuntimeError as exc:
            assert "compile_prepare" in str(exc), exc
            outcome = "raised"
        assert [type(b) for b in model.single_transformer_blocks] == before
        with open(os.path.join(result_dir, f"{rank}.txt"), "w") as f:
            f.write(outcome)
    finally:
        dist.destroy_process_group()
