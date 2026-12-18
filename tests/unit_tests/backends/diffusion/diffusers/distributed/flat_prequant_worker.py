###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""2-process gloo (CPU) runs of the flat pre-quantized weight gather (``flat_prequant``) on a toy model with ``Float6Linear``
weights, the fake plane ops of ``fixtures/fake_flat_planes.py`` standing in for Primus-Turbo's. Cases (``run(case=...)``);
rank 0 prints ``RES`` lines:

* ``bitwise``: three training steps with the key on against three steps of the bf16-gather path (key off) whose forward applies
  the same fake pack to its bf16 weight: losses and masters are bit-equal (the gradient norm up to its summation order); after every step the planes of every
  weight are bit-equal to the fake pack of the full weight (the gathered masters rounded to bf16), all five planes, the
  weights that a shard boundary cuts included; no weight bucket has a resident bf16 copy; one plane gather per plane per
  bucket per step; the packs each rank made are its own 256-row ranges (together they tile every weight).
* ``waits``: after an optimizer step the gathers are in flight and no weight is read; the forward pre-hook of the owner module
  waits for them and runs the weights' ``refill_ranges`` (the first step and every later one); with the hooks removed
  (``close``) ``wait_param_sync`` does both; a step dropped between backward and optimizer leaves the planes unchanged.
* ``sdma``: the same three steps with ``all_gather_backend: rccl_sdma`` on the wrap units (a fake symmetric-memory pool): the
  planes of the selected weight buckets come from the pool and are rendezvoused once at build (``flat.symm_buffers``), their
  plane gathers go out on the twin group, and the run is bit-equal to the key-off in-place-free path.
* ``export``: ``prepare_export`` (a collective) makes ``state_dict`` return the bf16 rounding of the masters for the weights
  that have no resident copy; the next optimizer step drops it.
* ``a6w4``: the ``bitwise`` run for the A6W4 forward (kind ``A6W4``, format ``a6w4h16``, four planes; the weights are 1024 wide, Turbo's
  A6W4 K rule; the config is not FLYDSL_HYBRID): the same bit-equality to the key-off run and to the pack of the full weight, and on
  every step each pre-quantized weight's gradient arrived in its bucket (``has_grad``, finite, not all zero) and the weight moved.
"""

import os
import sys
import types
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_flat_planes as fake,
)

STEPS = 3
WORLD = 2
BIG, SMALL, WIDTH = 2048, 256, 256  # weight rows; every K is 256
WIDTH_A6W4 = 1024  # Turbo's A6W4 rule: K is a multiple of 1024


def _install_fake_turbo():
    """The enums the eligibility rule reads from Turbo, and the fake plane ops behind ``flat_prequant``."""
    import enum

    class Format(enum.Enum):
        E2M3 = "e2m3"
        E2M1_X2 = "e2m1_x2"

    class BackendType(enum.Enum):
        FLYDSL = 1
        AITER = 2
        FLYDSL_HYBRID = 3

    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.core"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        sys.modules[name] = pkg
    backend = types.ModuleType("primus_turbo.pytorch.core.backend")
    backend.BackendType = BackendType
    lp = types.ModuleType("primus_turbo.pytorch.core.low_precision")
    lp.Format = Format
    sys.modules["primus_turbo.pytorch.core.backend"] = backend
    sys.modules["primus_turbo.pytorch.core.low_precision"] = lp
    return Format, BackendType


def _toy_forward(self, x):
    """``Float6Linear.forward`` on CPU: the fake pack's value of the weight (a pre-quantized weight already is that)."""
    w = self.weight
    if not isinstance(w, fake.FakePlaneWeight):
        w = fake.fake_quant_ste(w, a6w4=getattr(self.config, "fprop_weight_format", None) is not None)
    return F.linear(x, w, self.bias)


class _Block(nn.Module):
    def __init__(self, float6, width=WIDTH):
        super().__init__()
        self.width = width
        self.big = float6(width, BIG)
        self.small = float6(width, width)  # [width, width]: 256 rows for the 256-wide toy
        self.mod = nn.Linear(
            width, width
        )  # a bf16 parameter next to the weights: the group's rest sub-bucket

    def forward(self, x):
        y = torch.relu(self.big(x)).view(x.shape[0], BIG // self.width, self.width).mean(1)
        return x + self.mod(self.small(y))


class _Toy(nn.Module):
    def __init__(self, float6, blocks=3, width=WIDTH):
        super().__init__()
        self.width = width
        self.embed = nn.Linear(width, width)  # outside the wrap units
        self.blocks = nn.ModuleList(_Block(float6, width) for _ in range(blocks))
        self.head = nn.Linear(width, 8)

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def _model(float6_cls, config, seed=0, blocks=3, width=WIDTH):
    def float6(n_in, n_out):
        lin = float6_cls(n_in, n_out, bias=False)
        lin.config = config
        return lin

    torch.manual_seed(seed)
    return _Toy(float6, blocks, width)


def _data(rank, step, width=WIDTH):
    g = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randn(8, width, generator=g).to(torch.bfloat16)


def _setup(world, rank, max_runs=None, a6w4=False):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.distributed import (
        flat_prequant,
        flat_prequant_plan,
    )
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    components.load_all()
    Format, BackendType = _install_fake_turbo()
    Float6Linear.forward = _toy_forward
    if max_runs is not None:
        flat_prequant_plan.MAX_RUNS = max_runs
    config = SimpleNamespace(
        dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, default_backend=BackendType.FLYDSL_HYBRID
    )
    if (
        a6w4
    ):  # the A6W4 forward: ``Float6QuantConfig.fprop_weight_format = E2M1_X2``, FlyDSL kernels whatever the backend
        config = SimpleNamespace(
            dgrad_format=Format.E2M1_X2,
            wgrad_format=Format.E2M1_X2,
            fprop_weight_format=Format.E2M1_X2,
            default_backend=BackendType.FLYDSL,
        )
    pmesh = SimpleNamespace(dp_group=dist.group.WORLD, dp_rank=rank, dp_size=world)
    return Float6Linear, config, pmesh, flat_prequant


def _build(float6_cls, config, pmesh, flat_prequant, prequant, blocks=3, ops=None, sdma=False, a6w4=False):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
        apply_flat,
        flat_of,
    )

    precision = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}
    if a6w4:
        precision.update(mxfp6_backend="flydsl", mxfp6_fprop_weight="mxfp4")
    if prequant:
        precision["mxfp6_prequant_gather"] = True
    parallel = {"sharding": "zero1_flat"}
    if sdma:
        parallel.update(all_gather_backend="rccl_sdma", sdma_modules=["blocks"])
    options.load({"primus_diffusion_parallel": parallel, "primus_diffusion_precision": precision})
    flat_prequant._OPS = ops
    model = _model(float6_cls, config, blocks=blocks, width=WIDTH_A6W4 if a6w4 else WIDTH)
    # the smallest cap: every wrap unit is a group of its own before the search merges them
    apply_flat(model, pmesh, bucket_mb=0.0001)
    flat = flat_of(model)
    # the engine's order: the finished model is moved with ``model.to(device)`` (a swap of every tensor-subclass parameter's content,
    # and of the gradient hook it carried), then the manager registers its hooks again
    model.to("cpu")
    flat.rearm_grad_hooks()
    return model, flat


def _optimizer(flat):
    opt = torch.optim.AdamW(
        flat.master_params(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False
    )
    flat.attach_optimizer(opt)
    return opt


def _check_gradients_arrived(flat):
    """After the backward every pre-quantized weight's gradient is in its view of the bucket's bf16 gradient buffer: it arrived
    (``has_grad``), is finite and is not all zero. Returns how many weights were checked."""
    n = 0
    for b in flat.buckets:
        if b.pq is None:
            continue
        for info in b.infos:
            g = info.view.float()
            assert info.has_grad, info.name
            assert bool(torch.isfinite(g).all()), info.name
            assert float(g.abs().sum()) > 0.0, info.name
            n += 1
    assert n, "no pre-quantized weight bucket"
    return n


def _step(model, flat, opt, rank, step, check_grads=False):
    flat.zero_grad()
    loss = model(_data(rank, step, model.width)).float().pow(2).mean()
    loss.backward()
    if check_grads:
        _check_gradients_arrived(flat)
    flat.finish_grad_sync()
    gn = float(flat.global_grad_norm())
    opt.step()  # the post-step hook: pack the owned rows, gather the planes
    return float(loss), gn


def _close(gn, ref):
    """The global grad norm sums the squares of one fp32 shard store, and the key-on layout (weight and rest sub-buckets) orders
    that store differently: equal up to the summation order (the masters, which the optimizer makes from the shard gradients
    elementwise, are bit-equal)."""
    return abs(gn - ref) <= 1e-4 * abs(ref)


def say(rank, *parts):
    if rank == 0:
        print("RES", *parts, flush=True)


def run(rank, world, port, case, result_dir, arg=None):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        {"bitwise": _bitwise, "waits": _waits, "export": _export, "sdma": _sdma, "a6w4": _a6w4}[case](
            rank, world, arg
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _weight_planes(model):
    """``{param name: the weight's plane views}`` of every pre-quantized weight of ``model``."""
    return {n: p._planes for n, p in model.named_parameters() if isinstance(p, fake.FakePlaneWeight)}


def _check_planes_are_the_full_weights_pack(flat, model):
    masters = flat.full_masters()
    planes = _weight_planes(model)
    assert planes and set(planes) <= set(masters)
    for name, views in planes.items():
        want = fake.pack_planes_of(views, masters[name].to(torch.bfloat16))
        assert set(views) == set(want), (name, sorted(views))
        for plane, got in views.items():
            assert torch.equal(got, want[plane]), (name, plane)
    return len(planes)


def _a6w4(rank, world, arg):
    _bitwise(rank, world, arg, a6w4=True)


def _bitwise(rank, world, arg, a6w4=False):
    max_runs = arg
    fmt, kind = ("a6w4h16", "A6W4") if a6w4 else ("a6w6", "W6")
    density = fake.DENSITY_A6W4 if a6w4 else fake.DENSITY
    width = WIDTH_A6W4 if a6w4 else WIDTH
    float6, config, pmesh, fpq = _setup(world, rank, max_runs, a6w4=a6w4)
    ref_model, ref_flat = _build(float6, config, pmesh, fpq, prequant=False, a6w4=a6w4)
    assert all(b.pq is None for b in ref_flat.buckets)
    ref_opt = _optimizer(ref_flat)
    ref = []
    for step in range(STEPS):
        loss, gn = _step(ref_model, ref_flat, ref_opt, rank, step)
        ref_flat.wait_param_sync()
        ref.append((loss, gn, ref_flat.full_masters()))
    ref_buckets = len(ref_flat.buckets)
    del ref_model, ref_flat, ref_opt

    ops = fake.fake_ops()
    model, flat = _build(float6, config, pmesh, fpq, prequant=True, ops=ops, a6w4=a6w4)
    weight_buckets = [b for b in flat.buckets if b.pq is not None]
    assert weight_buckets and all(b.param_buf is None and b.kind == kind for b in weight_buckets)
    assert all(b.param_buf is not None for b in flat.buckets if b.pq is None)
    assert len(flat.buckets) > ref_buckets  # the rest sub-buckets
    assert flat.layout_signature()["prequant"] == [b.kind for b in flat.buckets]
    n_planes = len(density)
    # no resident bf16 copy: the planes are 1.3125 bytes per element (A6W6; A6W4: 1.0625) where bf16 is 2
    plane_bytes = sum(b.pq.nbytes() for b in weight_buckets)
    bf16_bytes = sum(b.padded * 2 for b in weight_buckets)
    assert abs(plane_bytes / bf16_bytes - sum(1 / d for d in density.values()) / 2) < 1e-9, (
        plane_bytes,
        bf16_bytes,
    )
    assert all(w.plane_format == fmt for b in weight_buckets for w in b.pq.weights)
    assert all(set(b.pq.planes) == set(density) for b in weight_buckets)
    # the planes at build (the build's own gather): the fake pack of the rounded initial weights
    assert _check_planes_are_the_full_weights_pack(flat, model) == 6
    opt = _optimizer(flat)
    gathers_before = flat._prequant.stats["plane_gathers"]
    initial = {n: t.clone() for n, t in flat.full_masters().items()}
    checked = 0
    for step in range(STEPS):
        loss, gn = _step(model, flat, opt, rank, step, check_grads=True)
        checked += 1
        r_loss, r_gn, r_masters = ref[step]
        assert loss == r_loss and _close(gn, r_gn), (step, loss, r_loss, gn, r_gn)
        flat.wait_param_sync()
        got = flat.full_masters()  # the layouts differ, the values do not
        assert set(got) == set(r_masters)
        for name, t in got.items():
            assert torch.equal(t, r_masters[name]), (step, name)
        if step == 0:  # the gradients arrived and the optimizer used them: every pre-quantized weight moved
            for _b in weight_buckets:
                for info in _b.infos:
                    assert not torch.equal(got[info.name], initial[info.name]), info.name
        assert _check_planes_are_the_full_weights_pack(flat, model) == 6, step
    gathered = flat._prequant.stats["plane_gathers"] - gathers_before
    assert gathered == STEPS * len(weight_buckets) * n_planes
    # every rank packed its own 256-row pieces; together the ranks' pieces tile every weight once per pass (build + steps)
    assert all(f == fmt and rows % 256 == 0 and k == width for f, (rows, k) in ops.packs)
    # one packer per shape, reused by every weight bucket, and for bf16 ranges (the owner rounds the fp32 master rows itself)
    shapes = [(r, k) for r, k, *_ in ops.packers]
    assert len(shapes) == len(set(shapes)) and set(shapes) == {(r, k) for _f, (r, k) in ops.packs}
    assert all(dtype == torch.bfloat16 for _r, _k, _f, dtype, _d in ops.packers)
    total = torch.tensor([sum(rows for _fmt, (rows, _k) in ops.packs)], dtype=torch.int64)
    dist.all_reduce(total)
    assert int(total) == (STEPS + 1) * 3 * (BIG + width), int(total)
    # the weights' refill_ranges ran once per gather of their bucket: the build and each step
    assert ops.weights and all(w.calls == STEPS + 1 for w in ops.weights), [w.calls for w in ops.weights]
    # the cuts handed to from_planes are the shard boundaries inside each weight, all on 256-row edges
    cuts = [w.cuts for w in ops.weights]
    assert all(c[0] == 0 and all(x % 256 == 0 for x in c) for c in cuts), cuts
    n_cut = sum(len(c) > 2 for c in cuts)  # weights that a shard boundary cuts: re-laid by refill_ranges
    # independently of the planner's helper: the rows where a shard boundary falls inside the weight
    for b in weight_buckets:
        for (name, offset, numel, n, k), w in zip(b.pq.items, b.pq.weights):
            want = sorted(
                {0, n}
                | {
                    (j * b.shard - offset) // k
                    for j in range(1, world)
                    if offset < j * b.shard < offset + numel
                }
            )
            assert w.cuts == want, (name, w.cuts, want)
    say(
        rank,
        f"{'a6w4' if a6w4 else 'bitwise'} world={world} max_runs={max_runs} buckets={len(flat.buckets)} (bf16 path {ref_buckets}) "
        f"weight_buckets={len(weight_buckets)} steps={STEPS}",
        "losses/masters bit-equal to the bf16-gather path (grad norms to 1e-4); every plane of every weight bit-equal to the "
        "pack of the full weight",
        f"plane_bytes/bf16_bytes={plane_bytes / bf16_bytes:.4f} plane_gathers={gathered} weights_cut_by_a_boundary={n_cut}",
        f"gradients checked on {checked} steps: arrived, finite, not zero" if a6w4 else "",
    )


def _waits(rank, world, arg):
    float6, config, pmesh, fpq = _setup(world, rank)
    ops = fake.fake_ops()
    model, flat = _build(float6, config, pmesh, fpq, prequant=True, ops=ops)
    opt = _optimizer(flat)
    wbs = [b for b in flat.buckets if b.pq is not None]
    # the build gathered and waited: step 1 reads complete planes
    assert all(b.ag_work is None and not b.pq_pending for b in flat.buckets)
    calls0 = {id(w): w.calls for w in ops.weights}
    assert all(c == 1 for c in calls0.values())
    # step 1: forward (pre-hooks wait), backward, optimizer step
    flat.zero_grad()
    loss = model(_data(rank, 0)).float().pow(2).mean()
    loss.backward()
    flat.finish_grad_sync()
    opt.step()
    assert all(b.pq_pending for b in wbs) and all(b.ag_work is not None for b in flat.buckets)
    flat.zero_grad()
    # the forward of step 2: the pre-hook of each unit waits for its buckets and runs their weights' refill_ranges
    flat.stats["waits"] = 0
    model(_data(rank, 1))
    assert all(b.ag_work is None and not b.pq_pending for b in flat.buckets if b is not None)
    assert flat.stats["waits"] >= len(wbs)
    assert all(w.calls == 2 for w in ops.weights), [w.calls for w in ops.weights]
    _check_planes_are_the_full_weights_pack(flat, model)
    # the no-hook path: hooks removed, an optimizer step, then the explicit wait
    flat.zero_grad()
    loss = model(_data(rank, 1)).float().pow(2).mean()
    loss.backward()
    flat.finish_grad_sync()
    opt.step()
    flat.close()
    assert all(b.pq_pending for b in wbs)
    flat.wait_param_sync()
    assert all(b.ag_work is None and not b.pq_pending for b in flat.buckets)
    assert all(w.calls == 3 for w in ops.weights), [w.calls for w in ops.weights]
    _check_planes_are_the_full_weights_pack(flat, model)
    # a step dropped between the backward and the optimizer (rs in flight, masters unchanged): the planes are rewritten with the
    # same bytes
    before = {n: {k: v.clone() for k, v in p.items()} for n, p in _weight_planes(model).items()}
    flat.sync_params_from_masters()
    after = _weight_planes(model)
    for n, planes in before.items():
        for k, v in planes.items():
            assert torch.equal(after[n][k], v), (n, k)
    assert all(w.calls == 4 for w in ops.weights)
    say(
        rank,
        f"waits world={world}: pre-hooks and wait_param_sync wait and run refill_ranges; build, step, no-hook paths",
    )


def _export(rank, world, arg):
    float6, config, pmesh, fpq = _setup(world, rank)
    ops = fake.fake_ops()
    model, flat = _build(float6, config, pmesh, fpq, prequant=True, ops=ops)
    opt = _optimizer(flat)
    _step(model, flat, opt, rank, 0)
    flat.wait_param_sync()
    names = [i.name for b in flat.buckets if b.pq is not None for i in b.infos]
    plain = model.state_dict()
    assert all(
        isinstance(plain[n], fake.FakePlaneWeight) for n in names
    )  # no export copy yet: the weights themselves
    flat.prepare_export()  # a collective
    masters = flat.full_masters()
    state = model.state_dict()
    for n in names:
        assert type(state[n]) is torch.Tensor and state[n].dtype == torch.bfloat16, n
        assert torch.equal(state[n], masters[n].to(torch.bfloat16)), n
    assert flat._prequant.stats["exports"] == 1
    for n, p in model.named_parameters():  # the bf16 parameters are the same as before
        if n not in names:
            assert torch.equal(state[n], p.detach())
    _step(model, flat, opt, rank, 1)  # an optimizer step drops the copy
    assert all(isinstance(model.state_dict()[n], fake.FakePlaneWeight) for n in names)
    say(
        rank,
        f"export world={world}: state_dict returns the bf16 rounding of the masters after prepare_export; dropped by the step",
    )


def _sdma(rank, world, arg):
    from tests.unit_tests.backends.diffusion.diffusers.distributed.fake_symm_mem import (
        FakeSymm,
    )

    float6, config, pmesh, fpq = _setup(world, rank)
    ref_model, ref_flat = _build(float6, config, pmesh, fpq, prequant=False)
    ref_opt = _optimizer(ref_flat)
    ref = []
    for step in range(STEPS):
        loss, gn = _step(ref_model, ref_flat, ref_opt, rank, step)
        ref_flat.wait_param_sync()
        ref.append((loss, gn, ref_flat.full_masters()))
    del ref_model, ref_flat, ref_opt

    fake_symm = FakeSymm()
    with fake_symm.install():
        ops = fake.fake_ops()
        model, flat = _build(float6, config, pmesh, fpq, prequant=True, ops=ops, sdma=True)
        twin = fake_symm.twin(pmesh.dp_group)
        weight_buckets = [b for b in flat.buckets if b.pq is not None]
        chosen = {b.index for b in flat.buckets if flat._ag_group[b.index] is twin}
        # the buckets of the wrap units ("blocks") take the copy-engine gather: the planes of the weight buckets and the bf16
        # buffer of their rest sub-buckets; the embed and head buckets stay on the data-parallel group
        under = {b.index for b in flat.buckets if all(i.name.startswith("blocks.") for i in b.infos)}
        assert chosen == under and under and all(b.index in chosen for b in weight_buckets)
        pool = {t.data_ptr() for b in weight_buckets for t in b.pq.planes.values()}
        assert pool <= fake_symm.pooled
        want = [t.data_ptr() for i in sorted(chosen) for t in flat.symm_buffers(i)]
        assert [r[0] for r in fake_symm.rendezvoused] == want, "one rendezvous per pooled buffer, at build"
        # and the list is the planes of the weight buckets plus the bf16 buffers of the others, not just self-consistent
        expect = {t.data_ptr() for b in weight_buckets for t in b.pq.planes.values()} | {
            b.param_buf.data_ptr() for b in flat.buckets if b.index in chosen and b.pq is None
        }
        assert set(want) == expect and len(want) == len(expect) and pool <= expect
        assert all(r[2] == twin.group_name for r in fake_symm.rendezvoused)
        n_rendezvous = len(fake_symm.rendezvoused)
        opt = _optimizer(flat)
        for step in range(STEPS):
            loss, gn = _step(model, flat, opt, rank, step)
            r_loss, r_gn, r_masters = ref[step]
            assert loss == r_loss and _close(gn, r_gn), (step, loss, r_loss, gn, r_gn)
            flat.wait_param_sync()
            for name, t in flat.full_masters().items():
                assert torch.equal(t, r_masters[name]), (step, name)
            assert _check_planes_are_the_full_weights_pack(flat, model) == 6, step
        assert len(fake_symm.rendezvoused) == n_rendezvous  # none after the build
    say(
        rank,
        f"sdma world={world} weight_buckets={len(weight_buckets)} pooled_buffers={n_rendezvous}",
        "planes from the symmetric pool, rendezvoused once, gathered on the twin group; bit-equal to the key-off run",
    )
