###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of the topology-change resume tests: FSDP2 save on N ranks, resume on M ranks (gloo/CPU, ``mp.spawn``).

``save`` trains and checkpoints, and writes the full (unsharded) parameters to ``ref.pt``; ``load`` resumes at the saved
step and compares the full parameters with ``ref.pt``; ``continue`` resumes and trains further.
"""

import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
    build_loop,
    make_batch,
    sharded_ext,
)

SAVE_STEPS = 3


def _full_optimizer_state(engine):
    """Full (unsharded) CPU optimizer state (Adam moments, step count, param groups). A collective under FSDP:
    every rank calls it."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
    )

    return get_optimizer_state_dict(
        engine.module,
        engine.optimizer,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=engine._peft),
    )


def _assert_state_equal(got, want, path="optim"):
    """Bit-exact recursive comparison of nested dict/list/tensor/scalar state."""
    if isinstance(want, torch.Tensor):
        assert isinstance(got, torch.Tensor), path
        torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=0, msg=path)
    elif isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), (path, sorted(map(str, set(got) ^ set(want))))
        for k in want:
            _assert_state_equal(got[k], want[k], f"{path}.{k}")
    elif isinstance(want, (list, tuple)):
        assert len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_state_equal(g, w, f"{path}[{i}]")
    else:
        assert got == want, (path, got, want)


def _assert_optimizer_trained(osd, steps):
    """The optimizer state is not fresh: step count equals ``steps`` and some Adam moment is non-zero."""
    st = osd["state"]
    assert st, "optimizer state is empty"
    assert all(float(s["step"]) == steps for s in st.values()), {k: float(s["step"]) for k, s in st.items()}
    assert any(s["exp_avg"].abs().sum() > 0 for s in st.values()), "Adam first moments are all zero"
    assert any(s["exp_avg_sq"].abs().sum() > 0 for s in st.values()), "Adam second moments are all zero"


def run(rank, world, port, out, mode, steps=SAVE_STEPS):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run(rank, world, out, mode, steps)
    finally:
        dist.destroy_process_group()


def _run(rank, world, out, mode, steps):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    components.load_all()
    options.load({"primus_diffusion_attention": {"backend": "sdpa"}})
    set_parallel_mesh(build_mesh(resolve_dims(world), "cpu"))
    try:
        torch.manual_seed(0)
        ext = sharded_ext()
        engine = DiffusersEngine(tm.tiny_wan(0), EngineConfig(lr=3e-3, device="cpu"), extension_points=ext)
        engine.initialize()
        assert (
            world == 1 or engine._is_fsdp()
        ), "the engine must shard the model for this test to mean anything"
        loop = build_loop(
            steps,
            out=out,
            save_steps=SAVE_STEPS,
            ext=ext,
            engine=engine,
            make=lambda i: make_batch(i * world + rank),
        )
        ref = os.path.join(out, "ref.pt")
        if mode == "save":
            loop.run(resume=False)
            assert loop.step == steps == SAVE_STEPS
            full = engine._gather_full_state()
            osd = _full_optimizer_state(engine)  # a collective
            if rank == 0:
                torch.save({k: v.clone() for k, v in full.items()}, ref)
                _assert_optimizer_trained(osd, steps)
                torch.save(osd, ref + ".optim")
        else:
            loop.run(resume=True)
            full = engine._gather_full_state()
            osd = _full_optimizer_state(engine)  # a collective
            if mode == "load":
                assert loop.step == SAVE_STEPS, loop.step  # resumed at the saved step, no training step ran
                if rank == 0:
                    want = torch.load(ref)
                    assert set(want) == set(full)
                    for k in want:
                        torch.testing.assert_close(full[k], want[k], rtol=0, atol=0, msg=k)
                    # Adam moments, step count and param groups survive the resharding bit-exactly
                    _assert_state_equal(osd, torch.load(ref + ".optim"))
            elif mode == "continue":
                assert loop.step == steps, loop.step
                if rank == 0:
                    assert all(torch.isfinite(v).all() for v in full.values())
                    # the optimizer continued from the saved state: step count advanced by exactly the new steps,
                    # moments are finite and differ from the saved ones
                    want_o = torch.load(ref + ".optim")
                    assert set(osd["state"]) == set(want_o["state"])
                    for k, s in osd["state"].items():
                        assert float(s["step"]) == steps, (k, float(s["step"]))
                        assert float(want_o["state"][k]["step"]) == SAVE_STEPS
                        assert torch.isfinite(s["exp_avg"]).all() and torch.isfinite(s["exp_avg_sq"]).all()
                    assert any(
                        not torch.equal(s["exp_avg"], want_o["state"][k]["exp_avg"])
                        for k, s in osd["state"].items()
                    ), "Adam moments did not change after resumed training"
                    want = torch.load(ref)
                    assert any(
                        not torch.equal(full[k], want[k]) for k in want
                    ), "training after resume changed nothing"
            else:
                raise ValueError(mode)
        dist.barrier()
    finally:
        set_parallel_mesh(None)
