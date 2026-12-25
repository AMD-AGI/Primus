###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Gloo / CPU / fp32 runs of the meta-device build through the real build hooks (``PipelineEngine.initialize``): the model is
built on ``meta`` (the experts as the rank's local slice), the hooks run on it (expert-parallel placement, the pipeline
trim, expert FSDP, FSDP2) and the last hook allocates and fills the sharded stage. Every parameter of every rank (gathered with
``full_tensor`` over its mesh) must equal the full model's seeded init bitwise, and the first training step must equal the step of
the same stage built the other way (the meta model materialised in full first, then the hooks)."""

import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker as ew
from tests.unit_tests.backends.diffusion.diffusers.distributed import ppep_worker as pe

SEED = 0
CASES = {
    "nucleus_pp2_ep2": dict(world=4, pp=2, ep=2, M=2, model="nucleus"),
    "nucleus_pp2_ep2_shard2": dict(world=8, pp=2, ep=2, M=2, model="nucleus"),
    "nucleus_pp4_ep2": dict(world=8, pp=4, ep=2, M=4, model="nucleus"),
    "wan_pp2_fsdp2": dict(world=4, pp=2, ep=1, M=2, model="wan"),
    "wan_pp4_fsdp2": dict(world=8, pp=4, ep=1, M=2, model="wan"),
    # dp 3: dim-0 shards of 32 rows are 11 / 11 / 10 (uneven, none empty); activation checkpointing renames every block's parameters
    "wan_pp2_fsdp3_ac": dict(world=6, pp=2, ep=1, M=2, model="wan", ac=True),
    "nucleus_pp2_ep2_ac": dict(world=4, pp=2, ep=2, M=2, model="nucleus", ac=True),
    # token-choice router (the swap hook at 271 runs on the meta model): the swapped layers keep the global-layer stamp and the init
    "nucleus_tc_pp2_ep2": dict(world=4, pp=2, ep=2, M=2, model="nucleus", tc=True),
}
WAN_ARCH_LAYERS = 8


def _cls_config(spec):
    if spec["model"] == "nucleus":
        from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
            PrimusNucleusMoEImageTransformer,
        )

        return PrimusNucleusMoEImageTransformer, {"arch": dict(ew.ARCH), "seed": SEED}
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    return PrimusWanTransformer, {"arch": dict(tm.WAN_CONFIG, num_layers=WAN_ARCH_LAYERS), "seed": SEED}


def run(rank, world, init_file, case, device="cpu"):
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        try:
            _case(rank, world, CASES[case])
        except BaseException:
            import traceback

            print(
                f"[meta_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)  # fail fast: peers must not wait in a collective
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _load_tc_options(spec):
    """``ppep_worker._load_options`` with the token-choice router (the options the trainer resolves for ``router: token_choice``)."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_moe": {"router": "token_choice", "router_dtype": "float32", "top_k": 2},
            "primus_diffusion_pp": {"schedule": spec.get("schedule", "1f1b"), "stage_metadata": "static"},
        }
    )
    policy.apply(
        policy.resolve(
            policy.Facts(
                fsdp=True,
                pp=spec["pp"],
                ep=spec["ep"],
                has_wrap_units=True,
                moe_router=True,
                token_choice=True,
            ),
            {},
        )
    )


def _swap_to_token_choice(model):
    """What the build hook at 271 does to a model: the stock MoE layers become token-choice layers, in place."""
    model.to_token_choice(top_k=2, shared_expert=True)
    return model


def _loader(spec, pm, materialize_first):
    cls, config = _cls_config(spec)
    kwargs = {"meta": True}
    if pm.ep_mesh is not None:
        axis = pm.ep_mesh["ep"]
        kwargs["ep_slice"] = (axis.get_local_rank(), axis.size())

    def load():
        from primus.backends.diffusion.diffusers.models import meta_build as mb

        model = cls.load(dict(config), torch.float32, **kwargs)
        return mb.materialize(model, "cpu") if materialize_first else model

    return load


def _case(rank, world, spec):
    from primus.backends.diffusion.diffusers.models import meta_build as mb

    pp, ep, M = spec["pp"], spec["ep"], spec["M"]
    pm = pe._mesh_for(world, pp, ep)
    cls, config = _cls_config(spec)
    from primus.backends.diffusion.diffusers.models import meta_build as mb0

    tc = bool(spec.get("tc"))
    if tc:
        _load_tc_options(spec)
        pe._load_options = _load_tc_options  # the engine below resolves the same options
    meta_full = cls.load(dict(config), torch.float32, meta=True)
    if tc:
        meta_full = _swap_to_token_choice(meta_full)
    full = mb0.materialize(meta_full, "cpu")  # the one-stage layout
    ref = {k: v.detach().clone() for k, v in full.state_dict().items()}
    del full
    full_numel = sum(v.numel() for v in ref.values())
    spec = dict(spec, schedule="1f1b")

    entries = []
    real_materialize = mb.materialize

    def spying(model, device="cpu"):
        metas = all(p.device.type == "meta" for p in model.parameters())
        entries.append((metas, sum(p.numel() for p in model.parameters())))
        return real_materialize(model, device)

    mb.materialize = spying
    saved_module = ew._module
    try:
        ew._module = _loader(spec, pm, materialize_first=False)
        eng = pe._engine(pm, spec)
    finally:
        mb.materialize = real_materialize
    # the hooks ran on a meta model that was already trimmed to the stage: everything allocated afterwards is the stage's own
    assert len(entries) == 1 and entries[0][0], entries
    stage_numel = entries[0][1]
    assert stage_numel < full_numel, (stage_numel, full_numel)
    assert not any(p.device.type == "meta" for p in eng.module.parameters())
    assert all(b.device.type != "meta" for b in eng.module.buffers())

    own = ew._own_params(eng)
    for name, value in own.items():
        assert name in ref, name
        assert torch.equal(value, ref[name]), ("init differs from the full model's", rank, name)
    owned = [None] * world
    dist.all_gather_object(owned, sorted(own))
    assert {n for o in owned for n in o} >= {
        n
        for n in ref
        if "freqs" not in n and not n.endswith("e_score_correction_bias")  # (buffers: not in ``own``)
    }

    if tc:
        _check_against_the_non_meta_build(eng, own, spec, cls, config)
        return
    if (
        spec["model"] != "nucleus"
    ):  # the step harness feeds Nucleus batches; Wan stages are covered by the weights
        return
    recs, gen = pe._train_pp(eng, pm, M, steps=1)
    try:  # the same stage built the old way: the meta model allocated in full on the rank, then the hooks
        ew._module = _loader(spec, pm, materialize_first=True)
        eng2 = pe._engine(pm, spec)
    finally:
        ew._module = saved_module
    recs2, _ = pe._train_pp(eng2, pm, M, steps=1)
    assert recs[0]["loss"] == recs2[0]["loss"], (recs[0]["loss"], recs2[0]["loss"])
    assert recs[0]["norm"] == recs2[0]["norm"], (recs[0]["norm"], recs2[0]["norm"])
    for name, g in recs[0]["grads"].items():
        assert torch.equal(g, recs2[0]["grads"][name]), name


def _check_against_the_non_meta_build(eng, own, spec, cls, config):
    """The experts and the router weights of the stage equal the ones of the ordinary (not meta) build with the same seed: the
    non-meta load draws them with ``init_experts`` / ``init_router``; the meta build with its own rules. The other modules are drawn
    per module on the meta path (a documented difference), so they are compared with the one-stage meta layout above, not here.
    """
    from primus.backends.diffusion.diffusers.models.nucleus_image.token_choice import (
        TokenChoiceGate,
    )

    plain = _swap_to_token_choice(cls.load(dict(config), torch.float32))
    assert any(isinstance(m, TokenChoiceGate) for m in plain.modules())
    want = {n: p.detach() for n, p in plain.named_parameters()}
    compared = {"experts": 0, "router": 0}
    for name, value in own.items():
        kind = "experts" if ".experts." in name else "router" if ".gate.weight" in name else None
        if kind is None:
            continue
        assert name in want, name
        assert torch.equal(value, want[name]), ("differs from the non-meta build", name)
        compared[kind] += 1
    assert compared["experts"] > 0 and compared["router"] > 0, compared


# ------------------------------------------------------------------------------------------------ driver


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, timeout_s=600):
    import torch.multiprocessing as mp

    world = CASES[case]["world"]
    ctx = mp.spawn(run, args=(world, _rendezvous_file(), case), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"meta build case {case!r} did not finish in {timeout_s} s")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


_ = tempfile  # (kept for symmetry with the other workers)
