###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_cp_tp.py``: gloo (CPU, fp32) runs of context parallelism composed with tensor parallelism on the
tiny Qwen-Image. This file holds no tests; the parent spawns :func:`run` as ``run(rank, world, port, case, kw)``.

Cases (``kw`` = ``dict(dp, cp, ring, tp[, rep, model])``, ``rep`` = ``dp_replicate`` (HSDP; ``dp`` is the whole data-parallel size), ``world = dp * cp * tp``):

* ``mesh``: the main mesh is ``(dp_replicate, dp_shard, ring, ulysses, tp)``; TP groups are consecutive ranks, a CP group
  is strided by ``tp``, the ring and Ulysses groups diffusers reads are the ``ring`` / ``ulysses`` axes of that same mesh,
  and the second flatten of ``(ring, ulysses)`` (diffusers' own name) agrees with the ``cp`` flatten.
* ``equiv``: 3 optimizer steps of the engine (CP hook 260, TP 270, FSDP2 400 over ``dp_shard_cp``) against the
  single-process run on the concatenated data-parallel batches: the loss of every step, every gradient of step 0
  (``full_tensor()``), the final weights, and that CP attention really ran. FSDP units use
  ``set_force_sum_reduction_for_comms(True)`` (gloo has no PREMUL_SUM; test-only).
* ``refuse_nomesh`` / ``refuse_mismatch``: ``enable_context_parallel`` raises a readable error when the world is larger than the
  CP group and no main mesh is set, and when the requested ulysses x ring degrees differ from the mesh's CP layout.
* ``hash``: the trainer loop's noise state, the sampled batch and the loss are bitwise equal inside a (CP x TP) peer
  group and differ across data-parallel ranks.
"""

import hashlib
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import _loss
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

LR = 1e-3
# head-sharded Wan TP: 8 heads / tp 2 / ulysses 2 = 2 local heads per CP rank
WAN_8_HEADS = dict(tm.WAN_CONFIG, num_attention_heads=8)
QWEN_8_HEADS = dict(tm.QWEN_CONFIG, num_attention_heads=8)  # Qwen-Image is head-sharded as well
STEPS = 3
RTOL = 1e-5
MODEL = (
    "qwen"  #: set by ``run`` from ``kw["model"]``: "qwen", "wan" or "wan_pt" (Wan with per-token timesteps)
)


def sample(index):
    if MODEL != "qwen":
        return _wan_sample(index)
    return _qwen_sample(index)


def _wan_sample(index):
    """A tiny-Wan batch: latents ``[1, 4, 2, 4, 4]`` patchify to 2 x 2 x 2 = 8 tokens (divisible by 2 and 4); 5 text
    tokens (Wan's plan does not split them). ``wan_pt`` gives a different timestep per token (``[1, 8]``, the TI2V
    layout, which the plan's root hook splits along the sequence)."""
    g = torch.Generator().manual_seed(1000 + index)
    latents = torch.randn(1, 4, 2, 4, 4, generator=g)
    return {
        "noisy_latents": latents,
        "timesteps": torch.rand(1, 8, generator=g) if MODEL == "wan_pt" else torch.rand(1, generator=g),
        "conditioning": {"encoder_hidden_states": torch.randn(1, 5, tm.WAN_CONFIG["text_dim"], generator=g)},
        "target": torch.randn(latents.shape, generator=g),
    }


def _qwen_sample(index):
    """A Qwen-Image batch for CP: 16 image tokens and 8 text tokens (both divide by 2 and 4), no prompt mask."""
    g = torch.Generator().manual_seed(1000 + index)
    latents = torch.randn(1, 16, 16, generator=g)
    cond = {
        "encoder_hidden_states": torch.randn(1, 8, tm.QWEN_CONFIG["joint_attention_dim"], generator=g),
        "encoder_hidden_states_mask": None,
        "img_shapes": [(1, 4, 4)],
    }
    return {
        "noisy_latents": latents,
        "timesteps": torch.rand(1, generator=g),
        "conditioning": cond,
        "target": torch.randn(latents.shape, generator=g),
    }


def run(rank, world, port, case, kw):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    torch.accelerator.device_count = (
        lambda: 1
    )  # diffusers 0.43 divides by it for its device; CPU ranks share device 0
    global MODEL
    MODEL = kw.get("model", "qwen")
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=120))
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        dims = resolve_dims(
            world, dp_replicate=kw.get("rep", 1), cp=kw["cp"], cp_ring=kw.get("ring", 1), tp=kw["tp"]
        )
        assert dims.dp_size == kw["dp"]
        pm = build_mesh(dims, "cpu")
        try:
            {
                "mesh": _mesh,
                "equiv": _equivalence,
                "hash": _hash,
                "refuse_nomesh": _refuse_without_mesh,
                "refuse_mismatch": _refuse_degree_mismatch,
            }[case](rank, world, pm)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _engine(pm, parallel_on=True):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    # the reference has no device mesh, so no hook wraps; the engine still wants a layout when it runs on several ranks
    set_parallel_mesh(pm if parallel_on else ParallelMesh(ParallelDims(), None))
    torch.manual_seed(0)
    engine = DiffusersEngine(
        tm.TinyQwenImage(**QWEN_8_HEADS) if MODEL == "qwen" else tm.TinyWan(**WAN_8_HEADS),
        EngineConfig(lr=LR, max_grad_norm=0.05, device="cpu"),
    )
    engine.initialize()
    if parallel_on and pm.mesh is not None:
        from torch.distributed.fsdp import FSDPModule

        for module in engine.module.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(True)
    return engine


def _ranks(group):
    return dist.get_process_group_ranks(group)


def _mesh(rank, world, pm):
    from primus.backends.diffusion.diffusers.attention import cp as cpmod

    d = pm.dims
    ring, uly, tp = d.cp_ring, d.cp // d.cp_ring, d.tp
    assert pm.mesh.mesh_dim_names == ("dp_replicate", "dp_shard", "ring", "ulysses", "tp")
    replicate, shard, cp_rank, tp_rank = d.coords(rank)
    ri, ui = divmod(cp_rank, uly)
    dp_index = rank // (d.cp * tp)

    def at(dp=dp_index, r=ri, u=ui, t=tp_rank):
        return ((dp * ring + r) * uly + u) * tp + t

    assert at() == rank
    expect_tp = [at(t=t) for t in range(tp)]
    expect_cp = [at(r=r, u=u) for r in range(ring) for u in range(uly)]  # strided by tp
    expect_uly = [at(u=u) for u in range(uly)]
    expect_ring = [at(r=r) for r in range(ring)]
    assert _ranks(pm.tp_group) == expect_tp
    assert _ranks(pm.cp_group) == expect_cp
    assert _ranks(pm.mesh["dp_shard_cp"].get_group()) == sorted(
        at(dp=dp_index - shard + s, r=r, u=u)
        for s in range(d.dp_shard)
        for r in range(ring)
        for u in range(uly)
    )
    assert _ranks(pm.dp_group) == sorted(
        {at(dp=x, r=ri, u=ui) for x in range(d.dp_size)}
    )  # same cp and tp coordinates
    assert d.dp_rank(rank) == dp_index == pm.dp_rank
    # diffusers reads these groups off the mesh it is given
    model = tm.TinyQwenImage(**dict(tm.QWEN_CONFIG, num_attention_heads=max(2, uly)))
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    set_parallel_mesh(pm)
    cpmod.enable_context_parallel(model, uly, ring)
    cfg = model._parallel_config.context_parallel_config
    assert cfg._mesh is pm.mesh  # the main mesh itself: no second CP mesh
    assert _ranks(cfg._ulysses_mesh.get_group()) == expect_uly
    assert _ranks(cfg._ring_mesh.get_group()) == expect_ring
    assert _ranks(cfg._flattened_mesh.get_group()) == expect_cp  # diffusers' own flatten of (ring, ulysses)
    assert cpmod.active_cp_degree(model) == d.cp and cpmod.active_ring_degree(model) == ring


def _equivalence(rank, world, pm):
    from diffusers.models import attention_dispatch as ad
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    from tests.unit_tests.backends.diffusion.diffusers.distributed.tp_worker import (
        _full,
        _name,
        _params,
    )

    dp = pm.dp_size
    assert pm.fsdp_mesh.ndim == (2 if pm.dims.dp_replicate > 1 else 1)  # HSDP exactly when dp_replicate > 1
    ref = _engine(pm, parallel_on=False)
    assert not ref._is_fsdp()
    ref_losses, ref_grads = [], None
    for step in range(STEPS):
        ref.optimizer_zero_grad()
        mean = 0.0
        for d in range(dp):  # the reference sees every data-parallel rank's sample
            out = ref.forward_backward_batch(_batch(step * dp + d), _loss, loss_scale=1.0 / dp)
            mean += out["loss"] / dp
        if step == 0:
            ref_grads = {
                n: p.grad.detach().clone() for n, p in ref.module.named_parameters() if p.grad is not None
            }
        ref.optimizer_step()
        ref_losses.append(mean)
    ref_params = _params(ref)

    calls = []
    orig = ad._templated_context_parallel_attention

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    ad._templated_context_parallel_attention = counting
    try:
        engine = _engine(pm)
        assert isinstance(engine._base_model(), FSDPModule)
        sharded = [
            n
            for n, p in engine.module.named_parameters()
            if isinstance(p, DTensor) and "tp" in (p.device_mesh.mesh_dim_names or ())
        ]
        assert (pm.dims.tp == 1) == (not sharded), sharded
        from primus.backends.diffusion.diffusers.distributed.tp import _tp_partial_names

        partial = _tp_partial_names(engine.module) if pm.dims.tp > 1 else set()
        losses = []
        for step in range(STEPS):
            engine.optimizer_zero_grad()
            out = engine.forward_backward_batch(_batch(step * dp + pm.dp_rank), _loss)
            if step == 0:
                for n, p in ((_name(n), p) for n, p in engine.module.named_parameters()):
                    if n not in ref_grads:
                        assert p.grad is None or float(_full(p.grad).abs().max()) == 0.0, n
                        continue
                    g = _full(p.grad)
                    if (
                        n in partial
                    ):  # a per-head norm weight: the TP peers hold partial sums until the step's sync
                        dist.all_reduce(g, group=pm.tp_group)
                    err = float((g - ref_grads[n]).abs().max())
                    assert err <= RTOL * float(ref_grads[n].abs().max()) + 1e-12, (n, err)
            engine.optimizer_step()
            losses.append(out["loss"])
    finally:
        ad._templated_context_parallel_attention = orig
    if pm.dims.cp > 1:
        assert calls, "context-parallel attention never ran"
    else:
        assert not calls
    for step, (a, b) in enumerate(zip(losses, ref_losses)):
        assert abs(a - b) <= RTOL * abs(b), (step, a, b)
    got = _params(engine)
    bad = [
        (n, float((got[n] - ref_params[n]).abs().max()))
        for n in got
        if not torch.allclose(got[n], ref_params[n], rtol=1e-4, atol=1e-5)
    ]
    assert not bad, bad[:3]


def _batch(index):
    return sample(index)


def _digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().to(torch.float64).contiguous().numpy().tobytes())
    return int.from_bytes(h.digest()[:6], "big")


def _hash(rank, world, pm):
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_loop,
    )

    engine = _engine(pm)
    dp = pm.dp_size

    def make(i):
        b = sample(i * dp + pm.dp_rank)
        return {"latents": b["noisy_latents"], "conditioning": b["conditioning"]}

    loop = build_loop(3, engine=engine, seed=7 + pm.dp_rank, make=make)
    loop.run(resume=False)
    state = loop.generator.get_state()
    data = _digest(*(make(i)["latents"] for i in range(3)))
    losses = torch.tensor([float(v["loss"]) for v in loop.history], dtype=torch.float64)
    mine = torch.cat([state.to(torch.float64), torch.tensor([float(data)], dtype=torch.float64), losses])
    everyone = [torch.zeros_like(mine) for _ in range(world)]
    dist.all_gather(everyone, mine)
    peers = pm.dims.cp * pm.dims.tp
    for r in range(world):
        same_dp = r // peers == rank // peers
        head = state.numel() + 1  # generator state and the data digest
        assert torch.equal(everyone[r][:head], mine[:head]) == same_dp, (rank, r)
        if same_dp:
            assert torch.equal(everyone[r], mine), (rank, r)  # the CP and TP peers log the same losses


def _refuse_without_mesh(rank, world, pm):
    import pytest

    from primus.backends.diffusion.diffusers.attention import cp as cpmod
    from primus.backends.diffusion.diffusers.distributed.state import (
        get_parallel_mesh,
        set_parallel_mesh,
    )

    set_parallel_mesh(None)
    assert get_parallel_mesh() is None
    model = tm.TinyQwenImage(**dict(tm.QWEN_CONFIG, num_attention_heads=2))
    assert world > 2
    with pytest.raises(ValueError, match="differs from the context-parallel size 2"):
        cpmod.enable_context_parallel(model, 2, 1)
    assert getattr(model, "_parallel_config", None) is None  # nothing was half-installed


def _refuse_degree_mismatch(rank, world, pm):
    import pytest

    from primus.backends.diffusion.diffusers.attention import cp as cpmod
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    set_parallel_mesh(pm)  # the mesh's CP layout is ulysses 2 x ring 1
    model = tm.TinyQwenImage(**dict(tm.QWEN_CONFIG, num_attention_heads=2))
    with pytest.raises(ValueError, match="differ from the parallel layout"):
        cpmod.enable_context_parallel(model, 1, 2)  # ulysses 1 x ring 2: the same product, other layout
    assert getattr(model, "_parallel_config", None) is None
