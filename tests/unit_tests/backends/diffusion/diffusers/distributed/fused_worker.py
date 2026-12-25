###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""2-process gloo (CPU) runs of ``primus_diffusion_parallel.flat_fused_wgrad`` on a tiny 256-aligned Flux with the MXFP6
recipe and a fake Primus-Turbo that has the ``main_grad`` ops (``fixtures/fake_wgrad_turbo.py``).

Cases (``run(case=...)``); rank 0 prints ``RES`` lines with the measured numbers:

* ``grads``: three steps with the key off and with it on: ``grad_buf``, ``shard_buf`` (the reduce-scatter output), the fp32
  masters and the resident weights after every step are bit-equal. Every ``Float6Linear`` and ``MainGradLinear`` weight is
  fused, every other parameter is not; the backward of the fused run makes exactly one copy into ``grad_buf`` less per fused
  weight (a dispatch-mode spy counts the copies and adds into the buffer outside the op, and the clones of a buffer view),
  no clone of ``grad_buf`` at all; the fused weights hold no gradient after the backward; the ops stored once per fused weight
  per step.
* ``mutation``: one fake op skips its store: ``validate_overwritten`` raises before the reduce-scatter of its bucket.
* ``accumulation``: ``no_sync`` is refused with the key on.
* ``compile``: per-block compile (fullgraph) with the key on and off: no graph break, the same number of unique compiled
  graphs, no recompile after the first step, and the same gradients as the key off (bit for bit for the dynamo-only
  backend, a rounding bound for inductor). The ops store in place there, which the ownership log proves (a clone of the
  buffer would be a store at another address).
* ``aot_caught``: under ``aot_eager`` (AOTAutograd without Inductor's reinplace pass) the mutating op runs on a clone of
  the buffer view, and the validation raises.
"""

import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from primus.backends.diffusion.diffusers.quantization.wgrad_args import FUSED_WGRAD_FLAG
from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import _loss
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_wgrad_turbo as fake,
)

LR = 1e-3
STEPS = 3
#: 256-aligned tiny Flux: width 2 x 128 = 256, MLP 1024, 2 double blocks and 2 single blocks
CFG = dict(
    in_channels=64,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=128,
    num_attention_heads=2,
    joint_attention_dim=256,
    pooled_projection_dim=256,
    axes_dims_rope=(16, 56, 56),
    guidance_embeds=False,
)
BUCKET_MB = 0.05  # one wrap unit per bucket
SECTIONS = {
    "primus_diffusion_precision": {
        "linear": "mxfp6",
        "mxfp6_backward": "mxfp4",
        "mxfp6_backend": "flydsl_hybrid",
    },
    "primus_diffusion_flux": {"fused_mlp": True, "fused_single_mlp": True},
}


def run(rank, world, port, case, result_dir, arg=None):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    import pytest

    patch = pytest.MonkeyPatch()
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
        fake.install(patch)
        pm = build_mesh(resolve_dims(world), "cpu")
        try:
            {
                "grads": _grads,
                "mutation": _mutation,
                "accumulation": _accumulation,
                "compile": _compile,
                "aot_caught": _aot_caught,
            }[case](rank, world, pm, result_dir, arg)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        patch.undo()
        dist.destroy_process_group()


def say(rank, *parts):
    if rank == 0:
        print("RES", *parts, flush=True)


def _sample(index):
    g = torch.Generator().manual_seed(1000 + index)
    latents = torch.randn(1, 16, 64, generator=g)
    return {
        "noisy_latents": latents,
        "timesteps": torch.rand(1, generator=g),
        "conditioning": {
            "encoder_hidden_states": torch.randn(1, 6, 256, generator=g),
            "pooled_projections": torch.randn(1, 256, generator=g),
        },
        "target": torch.randn(latents.shape, generator=g),
    }


def _engine(pm, fused, compile_backend=None, parallel_extra=None):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    parallel = {"sharding": "zero1_flat", "flat_bucket_size_mb": BUCKET_MB, **(parallel_extra or {})}
    if fused:
        parallel["flat_fused_wgrad"] = True
    sections = {
        "primus_diffusion_parallel": parallel,
        "primus_diffusion_attention": {"backend": "sdpa"},
        **{k: dict(v) for k, v in SECTIONS.items()},
    }
    sections["primus_diffusion_compile"] = (
        {"enable": True, "backend": compile_backend, "fullgraph": True}
        if compile_backend
        else {"enable": False}
    )
    options.load(sections)
    set_parallel_mesh(pm)
    torch.manual_seed(0)
    model = PrimusFluxTransformer(**CFG)
    cfg = EngineConfig(
        lr=LR,
        weight_decay=0.1,
        max_grad_norm=None,
        device="cpu",
        optimizer_impl="auto",
        fold_grad_clip=True,
        autocast_dtype=torch.bfloat16,
    )
    engine = DiffusersEngine(model, cfg)
    engine.initialize()
    return engine


def _sites(engine):
    """The weights the key must fuse: every ``Float6Linear`` and ``MainGradLinear`` weight of the model."""
    from primus.backends.diffusion.diffusers.quantization.turbo import (
        Float6Linear,
        MainGradLinear,
    )

    base = engine._base_model()
    return {id(m.weight): n for n, m in base.named_modules() if isinstance(m, (Float6Linear, MainGradLinear))}


class _Spy(TorchDispatchMode):
    """Counts, during a forward and backward, the copies and adds into the gradient buffers that do not come from the fake op,
    and the clones of a view of them."""

    def __init__(self, flat):
        super().__init__()
        self.spans = [
            (b.grad_buf.data_ptr(), b.grad_buf.data_ptr() + b.grad_buf.numel() * 2) for b in flat.buckets
        ]
        self.writes = 0
        self.clones = 0

    def _inside(self, t):
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            return False
        p = t.data_ptr()
        return any(lo <= p < hi for lo, hi in self.spans)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func.overloadpacket)
        if args:
            if name in ("aten.copy_", "aten.add_") and self._inside(args[0]) and not fake.IN_OP[0]:
                self.writes += 1
            elif name in ("aten.clone", "aten._to_copy", "aten.contiguous") and self._inside(args[0]):
                self.clones += 1
        return func(*args, **(kwargs or {}))


def _steps(eng, rank, world, steps=STEPS, spy=False):
    """``steps`` training steps; the snapshots after each (the buckets after the backward, the masters and weights after the
    step) and, with ``spy``, the per-step ``(writes, clones)`` of the gradient buffers."""
    flat = eng._flat()
    snaps, spied = [], []
    for step in range(steps):
        eng.optimizer_zero_grad()
        stores = list(fake.STORES)
        spy_ctx = _Spy(flat) if spy else None
        with spy_ctx if spy else _nullcontext():
            eng.forward_backward_batch(_sample(step * world + rank), _loss)
        flat.finish_grad_sync()
        assert all(info.param.grad is None for info in flat.params), "a gradient was left on a parameter"
        if spy:
            spied.append((spy_ctx.writes, spy_ctx.clones))
        snap = {
            "grad_buf": [b.grad_buf.clone() for b in flat.buckets],
            "shard_buf": [b.shard_buf.clone() for b in flat.buckets],
            "stores": fake.STORES[0] - stores[0],
            "adds": fake.STORES[1] - stores[1],
        }
        eng.optimizer_step()
        eng.lr_scheduler_step()
        flat.wait_param_sync()
        snap["master"] = flat._master_store.clone()
        snap["params"] = {i.name: i.param.data.clone() for i in flat.params}
        snaps.append(snap)
    return snaps, spied


@contextmanager
def _nullcontext():
    yield


def pytest_patch():
    import pytest

    return pytest.MonkeyPatch()


def _assert_same(a, b, what, strict=True):
    for step, (x, y) in enumerate(zip(a, b)):
        for key in ("grad_buf", "shard_buf"):
            for k, (p, q) in enumerate(zip(x[key], y[key])):
                assert torch.equal(p, q), (what, step, key, k)
        assert torch.equal(x["master"], y["master"]), (what, step, "master")
        for n in x["params"]:
            assert torch.equal(x["params"][n], y["params"][n]), (what, step, "param", n)


# --------------------------------------------------------------------------------------------------- grads
def _grads(rank, world, pm, result_dir, arg):
    # arg "small": both runs with flat_small_grad_bytes at 1 MiB (the recipe's setting): every gradient of the tiny model is small, so the unfused ones are batched with
    # _foreach_copy_ (not counted by the spy) and the check is that no fused view is ever in a held list
    small = arg == "small"
    extra = {"flat_small_grad_bytes": 1 << 20} if small else None
    ref_eng = _engine(pm, fused=False, parallel_extra=extra)
    ref_flat = ref_eng._flat()
    assert not ref_flat.fused_wgrad and not any(i.fused for i in ref_flat.params)
    assert small == all(i.small for i in ref_flat.params if i.numel * 2 < (1 << 20))
    ref, ref_spy = _steps(ref_eng, rank, world, spy=True)
    n_params = len(ref_flat.params)
    del ref_eng, ref_flat
    dist.barrier()

    fake.reset()
    eng = _engine(pm, fused=True, parallel_extra=extra)
    flat = eng._flat()
    held = []
    if small:
        from primus.backends.diffusion.diffusers.distributed import flat_buckets as fb

        real_flush = fb.FlatDataParallel._flush_held

        def spy_flush(bucket):
            held.extend(v.data_ptr() for v in list(bucket.copy_dst) + list(bucket.add_dst))
            return real_flush(bucket)

        patch = pytest_patch()
        patch.setattr(fb.FlatDataParallel, "_flush_held", staticmethod(spy_flush))
    sites = _sites(eng)
    fused = {i.name for i in flat.params if i.fused}
    assert flat.fused_wgrad and len(sites) > 20, len(sites)
    assert {i.name for i in flat.params if id(i.param) in sites} == fused
    assert 0 < len(fused) < n_params
    for info in flat.params:
        if info.fused:
            assert info.param.main_grad is info.view and info.param.grad_added_to_main_grad is True
        else:
            assert not hasattr(info.param, "main_grad")
    kinds = {
        type(m).__name__ for _n, m in eng._base_model().named_modules() if getattr(m, FUSED_WGRAD_FLAG, False)
    }
    assert kinds == {"Float6Linear", "MainGradLinear"}, kinds
    got, got_spy = _steps(eng, rank, world, spy=True)
    if small:
        patch.undo()
        views = {i.view.data_ptr() for i in flat.params if i.fused}
        assert held and not (set(held) & views), "a fused view was held for the batched copy-in"
        assert all(i.small for i in flat.params if i.fused), "the tiny fused weights should be small here"

    _assert_same(ref, got, "key on vs off")
    for step, ((w_ref, c_ref), (w_got, c_got)) in enumerate(zip(ref_spy, got_spy)):
        # one copy into the buffer less per fused weight, no clone of a buffer view at all
        if not small:
            assert w_ref - w_got == len(fused), (step, w_ref, w_got, len(fused))
        assert c_ref == 0 and c_got == 0, (step, c_ref, c_got)
    for snap in got:
        assert snap["stores"] == len(fused) and snap["adds"] == 0, (snap["stores"], len(fused))
    say(
        rank,
        f"fused grads{' (flat_small_grad_bytes 1 MiB)' if small else ''} world={world}: {len(fused)} of {n_params} parameters fused;",
        f"grad_buf, shard_buf, masters, weights bit-equal over {STEPS} steps; copies into grad_buf per backward",
        f"{ref_spy[0][0]} -> {got_spy[0][0]}; clones of a buffer view {got_spy[0][1]}; stores per step {got[0]['stores']}",
    )
    dist.barrier()


# ------------------------------------------------------------------------------------------------ mutation
def _mutation(rank, world, pm, result_dir, arg):
    eng = _engine(pm, fused=True)
    flat = eng._flat()
    # a healthy step first: the validation passes
    eng.optimizer_zero_grad()
    eng.forward_backward_batch(_sample(rank), _loss)
    flat.finish_grad_sync()
    eng.optimizer_step()
    flat.wait_param_sync()

    victim = next(
        i for i in flat.params if i.fused and i.name.startswith("transformer_blocks.1.") and "ff." in i.name
    )
    fake.SKIP_PTRS.add(victim.view.data_ptr())
    eng.optimizer_zero_grad()
    rs = flat.stats["rs"]
    try:
        eng.forward_backward_batch(_sample(2 + rank), _loss)
    except RuntimeError as exc:
        assert "no overwrite arrived" in str(exc), exc
        raised = True
    else:
        raised = False
    assert raised, "a skipped store did not raise"
    # the victim's bucket was not reduced: the exception came before its reduce-scatter
    assert flat.stats["rs"] - rs < len(flat.buckets), (flat.stats["rs"] - rs, len(flat.buckets))
    assert all(
        b.rs_work is None for b in flat.buckets[victim.bucket :]
    ), "the reduce-scatter of the stale bucket (or a later one) was launched"
    say(
        rank,
        f"mutation: the skipped store of {victim.name} raised before the reduce-scatter of bucket {victim.bucket}",
    )
    flat.zero_grad()
    dist.barrier()


# ---------------------------------------------------------------------------------------------- accumulation
def _accumulation(rank, world, pm, result_dir, arg):
    eng = _engine(pm, fused=True)
    try:
        with eng.no_sync():
            pass
    except RuntimeError as exc:
        assert "no_sync" in str(exc)
    else:
        raise AssertionError("no_sync was accepted with flat_fused_wgrad")
    say(rank, "accumulation: no_sync is refused with the key on")


# ------------------------------------------------------------------------------------------------- compile
def _compile(rank, world, pm, result_dir, backend):
    import torch._dynamo
    from torch._dynamo.utils import counters

    outcome = {}
    for fused in (False, True):
        torch._dynamo.reset()
        counters.clear()
        fake.reset()
        eng = _engine(pm, fused=fused, compile_backend=backend)
        flat = eng._flat()
        assert all("forward" in vars(u) for u in eng._base_model().fsdp_wrap_units())
        graphs = []
        snaps = []
        for step in range(STEPS):
            one, _ = _steps_one(eng, rank, world, step)
            snaps.append(one)
            graphs.append(counters["stats"]["unique_graphs"])
        breaks = dict(counters["graph_break"])
        assert not breaks, (fused, breaks)
        assert graphs[0] > 0 and graphs[1] == graphs[0] and graphs[2] == graphs[0], (fused, graphs)
        n_fused = sum(1 for i in flat.params if i.fused)
        assert (n_fused > 0) == fused
        outcome[fused] = (snaps, graphs, n_fused, list(fake.STORES))
        del eng, flat
        dist.barrier()
    (off, g_off, _n0, _s0), (on, g_on, n_fused, stores_on) = outcome[False], outcome[True]
    assert g_off == g_on, ("the set of compiled graphs changed", g_off, g_on)
    assert stores_on[0] == n_fused * STEPS and stores_on[1] == 0, (stores_on, n_fused, STEPS)
    worst = 0.0
    for step, (x, y) in enumerate(zip(off, on)):
        for k, (p, q) in enumerate(zip(x["grad_buf"], y["grad_buf"])):
            if backend in ("eager", "aot_eager"):
                assert torch.equal(p, q), (backend, step, "grad_buf", k)
            else:
                err = (p.float() - q.float()).abs().max().item() / max(p.float().abs().max().item(), 1e-12)
                worst = max(worst, err)
                assert err <= 5e-2, (backend, step, k, err)
    say(
        rank,
        f"fused compile world={world} backend={backend}: unique graphs {g_off} (key off) == {g_on} (key on), 0 graph breaks,",
        f"no recompile after step 1; {n_fused} fused weights stored {stores_on[0]} times in {STEPS} steps;",
        "grad_buf "
        + ("bit-equal to the key off" if backend != "inductor" else f"within {worst:.2e} of the key off"),
    )


def _aot_caught(rank, world, pm, result_dir, backend):
    """AOTAutograd functionalizes a custom op that mutates ``main_grad``: without Inductor's reinplace pass (``aot_eager``) the op
    runs on a clone of the buffer view and a copy-back, so the store the ownership log sees is at another address. The key is only for
    Inductor (the default compile backend); under a backend that does not reinplace the validation raises instead of reducing
    stale gradients."""
    import torch._dynamo

    torch._dynamo.reset()
    fake.reset()
    eng = _engine(pm, fused=True, compile_backend=backend)
    try:
        _steps_one(eng, rank, world, 0)
    except RuntimeError as exc:
        assert "no overwrite arrived" in str(exc), exc
        raised = True
    else:
        raised = False
    assert raised, f"{backend}: the functionalized store was not caught by the validation"
    eng._flat().zero_grad()
    say(
        rank,
        f"compile backend {backend}: the functionalized store (a clone of main_grad) was caught by the validation before the reduce-scatter",
    )
    dist.barrier()


def _steps_one(eng, rank, world, step):
    flat = eng._flat()
    eng.optimizer_zero_grad()
    eng.forward_backward_batch(_sample(step * world + rank), _loss)
    flat.finish_grad_sync()
    snap = {"grad_buf": [b.grad_buf.clone() for b in flat.buckets]}
    eng.optimizer_step()
    eng.lr_scheduler_step()
    flat.wait_param_sync()
    return snap, None
