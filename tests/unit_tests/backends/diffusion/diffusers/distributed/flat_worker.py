###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""2- and 4-process gloo (CPU) runs of ``primus_diffusion_parallel.sharding: zero1_flat`` on a tiny Flux.

Cases (``run(case=...)``); rank 0 prints ``RES`` lines with the measured numbers:

* ``masters``: fp32 masters after 3 steps equal a single-process ``AdamW`` stepped on the same (reduced) gradients, with
  and without the clip, folded and explicit; the reported gradient norm equals the single-process norm; the resident bf16
  weights are the rounded masters and identical on every rank; one reduce-scatter and one all-gather per bucket per step.
* ``grads``: the reduced gradients equal the ``zero3`` (FSDP2, bf16 gather) engine's within bf16 reduce-order noise
  (max abs / rel reported) for an fp32 and a bf16 FSDP2 reduce dtype.
* ``accumulation``: two micro-batches under ``no_sync`` reduce-scatter once per bucket and match the single larger batch.
* ``resume``: a checkpoint after 3 steps (DCP, every rank writes its shard) restores exactly: steps 4-5 of a fresh engine
  are bit-equal to the uninterrupted run; also through the async path; a layout mismatch is refused.
* ``compile``: per-block compile (fullgraph) under the hooks: no graph break, no recompile after the first step, the
  all-gather waits still fire; with the compiled blocks every forward still reads the rounded masters (the wait ran
  first), every reduce-scatter input is the final bucket, the masters equal an AdamW step of the engine's own gradients
  (bit for bit); losses and step-1 gradients against the uncompiled run: equal for the ``eager`` backend, within a
  rounding bound for ``aot_eager`` and ``inductor``.
* ``initsync``: ranks that start from different initial weights get identical resident bf16 weights at build (one
  all-gather of the rounded masters), equal to the gathered masters' rounding.
* ``smallgrad``: ``primus_diffusion_parallel.flat_small_grad_bytes`` (the gradients under the threshold are held and copied
  into their bucket views in one batch per bucket): ``grad_buf``, ``shard_buf`` (the reduce-scatter output), the fp32 masters
  and the resident weights after 3 steps are bit-equal with the key at 0, for 1 MiB (every parameter of the tiny model is
  small) and for a threshold in the middle (a mix); plain steps, then a step of two micro-batches (``no_sync``) and a step
  in which some parameters get no gradient.
* ``export``: ``save_pretrained`` (``final/``) and ``get_per_tensor_param`` (the export) read the weights without a
  forward, so they wait for the last step's all-gathers first and write / yield the bf16 resident weights.
"""

import os
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

LR = 1e-3
STEPS = 3
FLUX = dict(tm.FLUX_CONFIG, num_layers=2, num_single_layers=3)
BUCKET_MB = 0.05  # 52 KB of bf16: one wrap unit per bucket on the tiny model (a handful of buckets)


def run(rank, world, port, case, result_dir, arg=None):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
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
        pm = build_mesh(resolve_dims(world), "cpu")
        try:
            {
                "masters": _masters,
                "grads": _grads,
                "accumulation": _accumulation,
                "resume": _resume,
                "overwrite": _overwrite,
                "stager": _stager,
                "compile": _compile,
                "export": _export,
                "initsync": _initsync,
                "smallgrad": _smallgrad,
            }[case](rank, world, pm, result_dir, arg)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def say(rank, *parts):
    if rank == 0:
        print("RES", *parts, flush=True)


def _engine(
    pm,
    sharding="zero1_flat",
    parallel_extra=None,
    impl="auto",
    fold=True,
    max_norm=None,
    extra_sections=None,
    init_seed=0,
):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    parallel = {"sharding": sharding, **(parallel_extra or {})}
    if sharding == "zero1_flat":
        parallel.setdefault("flat_bucket_size_mb", BUCKET_MB)
    options.load(
        {
            "primus_diffusion_parallel": parallel,
            "primus_diffusion_attention": {"backend": "sdpa"},
            **(extra_sections or {}),
        }
    )
    set_parallel_mesh(pm)
    torch.manual_seed(init_seed)
    model = PrimusFluxTransformer(**FLUX)
    cfg = EngineConfig(
        lr=LR,
        weight_decay=0.1,
        max_grad_norm=max_norm,
        device="cpu",
        optimizer_impl=impl,
        fold_grad_clip=fold,
        autocast_dtype=torch.bfloat16,
    )
    engine = DiffusersEngine(model, cfg)
    engine.initialize()
    return engine


def _init_state(seed=0):
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    torch.manual_seed(seed)
    return PrimusFluxTransformer(**FLUX).state_dict()


def _same_on_all_ranks(t):
    other = t.detach().float().clone()
    dist.broadcast(other, src=0)
    return torch.equal(other, t.detach().float())


def _train_step(engine, rank, world, step):
    engine.optimizer_zero_grad()
    out = engine.forward_backward_batch(_sample(step * world + rank, model="flux"), _loss)
    gn = engine.optimizer_step()
    engine.lr_scheduler_step()
    return out["loss"], gn


# ------------------------------------------------------------------------------------------------- masters
def _masters(rank, world, pm, result_dir, arg):
    for fold, max_norm in ((True, None), (False, None), (True, 1e-3), (False, 1e-3)):
        eng = _engine(pm, fold=fold, max_norm=max_norm)
        flat = eng._flat()
        assert flat is not None and eng._is_flat() and not eng._is_fsdp() and not eng._is_ddp()
        assert eng.optimizer_impl == "fused", eng.optimizer_impl
        nb = len(flat.buckets)
        assert nb >= 4, nb
        assert eng.fold_grad_clip is fold, (fold, eng.fold_grad_clip)

        # at build: masters are the fp32 initial values, the resident weights are their bf16 rounding
        init = _init_state()
        masters = flat.full_masters()
        for n, t in masters.items():
            assert torch.equal(t, init[n]), n
        for info in flat.params:
            assert info.param.dtype == torch.bfloat16, info.name
            assert torch.equal(info.param.data, init[info.name].to(torch.bfloat16)), info.name

        names = [i.name for i in flat.params]
        ref = {n: masters[n].clone() for n in names}
        ropt = torch.optim.AdamW(
            [ref[n] for n in names], lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1, fused=True
        )
        worst_abs = worst_rel = worst_gn = 0.0
        for step in range(STEPS):
            eng.optimizer_zero_grad()
            eng.forward_backward_batch(_sample(step * world + rank, model="flux"), _loss)
            grads = flat.full_grads()  # fp32, data-parallel mean of the bf16 gradients
            gn_ref = float(torch.nn.utils.get_total_norm([grads[n] for n in names], 2.0, False, None))
            for n in names:
                ref[n].grad = grads[n].clone()
            if max_norm is not None:
                coef = torch.tensor(min(1.0, max_norm / (gn_ref + 1e-6)), dtype=torch.float32)
                torch._foreach_mul_([ref[n].grad for n in names], coef)
            ropt.step()
            gn = eng.optimizer_step()
            eng.lr_scheduler_step()
            flat.wait_param_sync()
            got = flat.full_masters()
            for n in names:
                d = (got[n] - ref[n]).abs().max().item()
                worst_abs = max(worst_abs, d)
                worst_rel = max(worst_rel, d / max(ref[n].abs().max().item(), 1e-30))
            worst_gn = max(worst_gn, abs(gn - gn_ref) / gn_ref)
            for info in flat.params:  # the resident bf16 weights are the rounded masters, on every rank
                assert torch.equal(info.param.data, got[info.name].to(torch.bfloat16)), (step, info.name)
                assert _same_on_all_ranks(info.param.data), (step, info.name)
        say(
            rank,
            f"masters world={world} fold={fold} max_norm={max_norm} buckets={nb}",
            f"max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} grad_norm_rel_err={worst_gn:.3e}",
            f"rs={flat.stats['rs']} ag={flat.stats['ag']}",
        )
        assert worst_gn <= 1e-5, worst_gn  # the clip value equals the single-process norm
        if max_norm is None:
            assert worst_abs == 0.0, worst_abs  # bit-equal: same gradients, same kernel
        else:
            # the fused kernel divides by the scale, the reference multiplies
            assert worst_rel <= 1e-5, worst_rel
        assert flat.stats["rs"] == STEPS * nb and flat.stats["ag"] == STEPS * nb, flat.stats
        dist.barrier()


# --------------------------------------------------------------------------------------------------- grads
def _assert_reduction_exact(flat, got, world, rank):
    """The reduced gradient is the mean of the ranks' bf16 gradient buffers (still intact after the reduce-scatter),
    up to the bf16 sum's rounding: at most ``world - 1`` roundings of unit roundoff 2**-8 on partial sums that are
    bounded by the sum of the magnitudes, so ``|got - mean| <= (world - 1) * 2**-8 * mean(|g_r|)`` elementwise.
    """
    worst = 0.0
    for b in flat.buckets:
        parts = [torch.empty_like(b.grad_buf) for _ in range(world)]
        dist.all_gather(parts, b.grad_buf.contiguous(), group=flat.dp_group)
        stack = torch.stack([x.float() for x in parts])
        mean, mag = stack.mean(0), stack.abs().mean(0)
        for info in b.infos:
            sl = slice(info.offset, info.offset + info.numel)
            err = (got[info.name].reshape(-1) - mean[sl]).abs()
            allowed = (world - 1) * 2.0**-8 * mag[sl] + 1e-30
            assert bool((err <= allowed).all()), (info.name, (err / allowed).max().item())
            worst = max(worst, (err / allowed).max().item())
    say(
        rank,
        f"reduction_exact world={world} buckets={len(flat.buckets)}",
        f"worst_err_over_bound={worst:.3f}",
    )


def _grads(rank, world, pm, result_dir, arg):
    for reduce_dtype in ("float32", "bfloat16"):
        z3 = _engine(
            pm,
            sharding="zero3",
            parallel_extra={"bf16_all_gather": True, "reduce_dtype": reduce_dtype},
            impl="torch",
            fold=False,
        )
        assert z3._is_fsdp()
        z3.optimizer_zero_grad()
        z3.forward_backward_batch(_sample(rank, model="flux"), _loss)
        ref = {n: p.grad.full_tensor().float().clone() for n, p in z3.module.named_parameters()}
        del z3

        eng = _engine(pm)
        flat = eng._flat()
        eng.optimizer_zero_grad()
        eng.forward_backward_batch(_sample(rank, model="flux"), _loss)
        got = flat.full_grads()
        assert set(got) == set(ref), sorted(set(got) ^ set(ref))[:3]
        if reduce_dtype == "float32":
            _assert_reduction_exact(flat, got, world, rank)
        worst_abs = worst_rel = 0.0
        for n in got:
            d = (got[n] - ref[n]).abs().max().item()
            worst_abs = max(worst_abs, d)
            worst_rel = max(worst_rel, d / max(ref[n].abs().max().item(), 1e-30))
        say(
            rank,
            f"grads world={world} zero3_reduce_dtype={reduce_dtype} params={len(got)}",
            f"max_abs={worst_abs:.3e} max_rel_to_param_max={worst_rel:.3e}",
        )
        # two bf16 reductions of ``world`` terms in different orders: each rounds at most ``world - 1`` times
        # (unit roundoff 2**-8), so they differ by at most twice that, relative to the largest partial sum
        bound = 2 * (world - 1) * 2.0**-8
        assert worst_rel <= bound, (reduce_dtype, worst_rel, bound)
        dist.barrier()


# ------------------------------------------------------------------------------------------- accumulation
def _cat(samples):
    first = samples[0]
    if torch.is_tensor(first):
        return torch.cat(samples, dim=0)
    if isinstance(first, dict):
        return {k: _cat([s[k] for s in samples]) for k in first}
    return first


def _accumulation(rank, world, pm, result_dir, arg):
    micro = 2
    eng = _engine(pm)
    flat = eng._flat()
    nb = len(flat.buckets)
    eng.optimizer_zero_grad()
    before = flat.stats["rs"]
    samples = [_sample(m * world + rank, model="flux") for m in range(micro)]
    for m, s in enumerate(samples):
        ctx = eng.no_sync() if m < micro - 1 else None
        if ctx is None:
            eng.forward_backward_batch(s, _loss, loss_scale=1.0 / micro)
        else:
            with ctx:
                eng.forward_backward_batch(s, _loss, loss_scale=1.0 / micro)
        if m < micro - 1:
            assert flat.stats["rs"] == before, "no reduce-scatter inside no_sync"
    acc = flat.full_grads()
    # once per bucket, not per micro-batch
    assert flat.stats["rs"] - before == nb, (flat.stats["rs"] - before, nb)

    big = _engine(pm)
    bflat = big._flat()
    big.optimizer_zero_grad()
    big.forward_backward_batch(_cat(samples), _loss)
    ref = bflat.full_grads()
    worst = 0.0
    for n in acc:
        worst = max(worst, (acc[n] - ref[n]).abs().max().item() / max(ref[n].abs().max().item(), 1e-30))
    say(rank, f"accumulation world={world} micro={micro} buckets={nb} max_rel_to_param_max={worst:.3e}")
    assert worst <= 2e-2, worst  # accumulation in bf16 buckets vs one batch: a few bf16 ulps
    dist.barrier()


# ---------------------------------------------------------------------------------------------------- resume
def _snapshot(engine):
    flat = engine._flat()
    flat.wait_param_sync()
    return flat.full_masters(), {i.name: i.param.data.clone() for i in flat.params}


def _resume(rank, world, pm, result_dir, arg):
    path = os.path.join(result_dir, "ckpt")
    straight = _engine(pm)
    straight_losses = [_train_step(straight, rank, world, s)[0] for s in range(5)]
    sflat = straight._flat()
    # the forward after each step waited for its all-gathers (overlap); the last step's gathers are still pending
    assert sflat.stats["waits"] == 4 * len(sflat.buckets), sflat.stats
    assert any(b.ag_work is not None for b in sflat.buckets)
    s_masters, s_params = _snapshot(straight)

    first = _engine(pm)
    for s in range(3):
        _train_step(first, rank, world, s)
    first.save_checkpoint(path, global_step=3)
    assert os.path.exists(os.path.join(path, "COMPLETE"))
    f_masters, f_params = _snapshot(first)

    for label, async_save in (("sync", False), ("async", True)):
        ckpt = os.path.join(result_dir, f"ckpt_{label}")
        first.save_checkpoint(ckpt, global_step=3, async_save=async_save)
        if async_save:
            first.wait_for_checkpoint()
        second = _engine(pm)
        flat2 = second._flat()
        # a different starting point: the load must restore everything, not rely on the same init
        with torch.no_grad():
            flat2._master_store.add_(1.0)
            for info in flat2.params:
                info.param.add_(1.0)
        meta = second.load_checkpoint(ckpt)
        assert meta["global_step"] == 3 and meta["flat_layout"] == flat2.layout_signature()
        l_masters, l_params = _snapshot(second)
        for n in f_masters:
            assert torch.equal(l_masters[n], f_masters[n]), (label, "master", n)
            assert torch.equal(l_params[n], f_params[n]), (label, "param", n)
        losses = [_train_step(second, rank, world, s)[0] for s in range(3, 5)]
        assert losses == straight_losses[3:], (label, losses, straight_losses[3:])
        r_masters, r_params = _snapshot(second)
        for n in s_masters:
            assert torch.equal(r_masters[n], s_masters[n]), (label, "master after resume", n)
            assert torch.equal(r_params[n], s_params[n]), (label, "param after resume", n)
        say(
            rank, f"resume world={world} {label}: restored bit-equal, steps 4-5 bit-equal to the straight run"
        )
        dist.barrier()

    # a different bucket layout is refused before anything is loaded
    other = _engine(pm, parallel_extra={"flat_bucket_size_mb": 1.0})
    try:
        other.load_checkpoint(path)
        raise AssertionError("a different bucket layout must be refused")
    except ValueError as exc:
        assert "different zero1_flat layout" in str(exc), exc
    dist.barrier()


# ------------------------------------------------------------------------------------------------- overwrite
def _overwrite(rank, world, pm, result_dir, arg):
    """Every DCP save of a zero1_flat checkpoint hands ``overwrite`` to the writer, whatever torch's default is: the
    synchronous and the async save, into a fresh directory and into one that holds a checkpoint."""
    from torch.distributed.checkpoint import FileSystemWriter

    seen, init = [], FileSystemWriter.__init__

    def record(self, *args, **kwargs):
        seen.append(kwargs.get("overwrite"))
        return init(self, *args, **kwargs)

    FileSystemWriter.__init__ = record
    try:
        engine = _engine(pm)
        _train_step(engine, rank, world, 0)
        path = os.path.join(result_dir, "ckpt")
        for async_save in (False, True, False):  # the last two write into a directory that holds a checkpoint
            engine.save_checkpoint(path, global_step=1, async_save=async_save)
            if async_save:
                engine.wait_for_checkpoint()
    finally:
        FileSystemWriter.__init__ = init
    assert len(seen) >= 3 and all(flag is True for flag in seen), seen
    say(rank, f"overwrite world={world}: {len(seen)} writers, all with overwrite=True")
    dist.barrier()


# --------------------------------------------------------------------------------------------------- stager
def _stager(rank, world, pm, result_dir, arg):
    """The async save of a zero1_flat checkpoint stages with the stager torch builds for a call without a writer (a
    blocking copy to CPU memory, no pinned or shared memory) and not through the writer, which is a
    ``BlockingAsyncStager`` that ``dcp.async_save`` would use if none was passed. The stager that was passed is closed
    when the write ends. ``dcp.async_save`` does not call the writer's own ``stage`` then, so the engine sets the
    writer's copy-ahead to 0 (the write thread then builds no ``_OverlappingCpuLoader``)."""
    from torch.distributed.checkpoint import FileSystemWriter
    from torch.distributed.checkpoint.staging import (
        BlockingAsyncStager,
        DefaultStager,
        StagingOptions,
    )

    built, staged_by_writer, closed, writers = [], [], [], []
    init, stage, close = DefaultStager.__init__, BlockingAsyncStager.stage, DefaultStager.close
    writer_init = FileSystemWriter.__init__

    def record_writer(self, *args, **kwargs):
        writers.append(self)
        return writer_init(self, *args, **kwargs)

    def record_init(self, config=StagingOptions(), *args, **kwargs):
        built.append(config)
        return init(self, config, *args, **kwargs)

    def record_stage(self, state_dict, *args, **kwargs):
        staged_by_writer.append(type(self).__name__)
        return stage(self, state_dict, *args, **kwargs)

    def record_close(self):
        closed.append(True)
        return close(self)

    DefaultStager.__init__, BlockingAsyncStager.stage, DefaultStager.close = (
        record_init,
        record_stage,
        record_close,
    )
    FileSystemWriter.__init__ = record_writer
    try:
        engine = _engine(pm)
        _train_step(engine, rank, world, 0)
        engine.save_checkpoint(os.path.join(result_dir, "ckpt"), global_step=1, async_save=True)
        engine.wait_for_checkpoint()
        # the close is a done callback of the save's future, which ``Future`` runs after it has woken the waiters
        deadline = time.monotonic() + 10
        while not closed and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        DefaultStager.__init__, BlockingAsyncStager.stage, DefaultStager.close = init, stage, close
        FileSystemWriter.__init__ = writer_init
    assert built == [StagingOptions(False, False, False, False)], built
    assert staged_by_writer == [] and closed == [True], (staged_by_writer, closed)
    copy_ahead = [w.per_thread_copy_ahead for w in writers]
    assert copy_ahead == [0], copy_ahead  # one writer, and no copy-ahead loader
    say(rank, f"stager world={world}: one DefaultStager, closed after the write, the writer staged nothing")
    dist.barrier()


# --------------------------------------------------------------------------------------------------- compile
def _checked_steps(engine, rank, world, after_step=None):
    """``STEPS`` training steps of a zero1_flat engine with the checks that hold bit for bit however the blocks are
    compiled (none compares against another run):

    * every wrap unit sees at forward entry the bf16 rounding of the masters the previous step left (the first step: of the
      initial weights), so the all-gather wait ran before the (compiled) forward read the weights;
    * every reduce-scatter input equals the final bucket, so no gradient was copied in after the launch;
    * the masters after each step equal a single-process ``AdamW`` stepped on this engine's own reduced gradients.

    Returns the per-step loss and reduced fp32 gradients."""
    flat = engine._flat()
    base = engine._base_model()
    prefix = {id(m): n for n, m in base.named_modules()}
    seen = {}

    def hook_for(name):
        def hook(module, _args):
            seen.update({f"{name}.{pn}": p.detach().clone() for pn, p in module.named_parameters()})

        return hook

    n_unit_params = 0
    for unit in base.fsdp_wrap_units():
        unit.register_forward_pre_hook(
            hook_for(prefix[id(unit)])
        )  # after the weight wait, which was prepended
        n_unit_params += sum(1 for _ in unit.parameters())
    expect = {n: t.to(torch.bfloat16) for n, t in _init_state().items()}
    names = [i.name for i in flat.params]
    ref = {n: t.clone() for n, t in flat.full_masters().items()}
    ropt = torch.optim.AdamW(
        [ref[n] for n in names], lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1, fused=True
    )
    losses, grads = [], []
    launch = dist.reduce_scatter_tensor
    for step in range(STEPS):
        engine.optimizer_zero_grad()
        seen.clear()
        inputs = []

        def spy(out, inp, *args, **kwargs):
            inputs.append((inp.data_ptr(), inp.clone()))
            return launch(out, inp, *args, **kwargs)

        dist.reduce_scatter_tensor = spy
        try:
            out = engine.forward_backward_batch(_sample(step * world + rank, model="flux"), _loss)
            reduced = flat.full_grads()
        finally:
            dist.reduce_scatter_tensor = launch
        assert len(seen) == n_unit_params, (step, len(seen), n_unit_params)
        for n, t in seen.items():
            assert torch.equal(
                t, expect[n]
            ), f"step {step + 1}: a forward read {n} before its all-gather landed"
        assert len(inputs) == len(flat.buckets), (step, len(inputs))
        for ptr, snap in inputs:
            bucket = next(b for b in flat.buckets if b.grad_buf.data_ptr() == ptr)
            assert torch.equal(
                snap, bucket.grad_buf
            ), f"step {step + 1}: bucket {bucket.index} launched early"
        for n in names:
            ref[n].grad = reduced[n].clone()
        ropt.step()
        engine.optimizer_step()
        engine.lr_scheduler_step()
        masters = flat.full_masters()
        for n in names:
            assert torch.equal(
                masters[n], ref[n]
            ), f"step {step + 1}: master {n} is not the AdamW step of its gradient"
        expect = {n: masters[n].to(torch.bfloat16) for n in names}
        losses.append(float(out["loss"]))
        grads.append(reduced)
        if after_step is not None:
            after_step()
    return losses, grads


def _rel_norm(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _compile(rank, world, pm, result_dir, backend):
    import torch._dynamo
    from torch._dynamo.utils import counters

    # the same run without compile: the reference for the losses and the step-1 gradients
    eager = _engine(pm, extra_sections={"primus_diffusion_compile": {"enable": False}})
    eager_losses, eager_grads = _checked_steps(eager, rank, world)
    del eager
    dist.barrier()

    torch._dynamo.reset()
    counters.clear()
    eng = _engine(
        pm,
        extra_sections={"primus_diffusion_compile": {"enable": True, "backend": backend, "fullgraph": True}},
    )
    flat = eng._flat()
    units = eng._base_model().fsdp_wrap_units()
    # forward compiled (an instance attribute), _call_impl untouched
    assert all("forward" in vars(u) for u in units)
    graphs = []
    losses, grads = _checked_steps(
        eng, rank, world, after_step=lambda: graphs.append(counters["stats"]["unique_graphs"])
    )
    breaks = dict(counters["graph_break"])
    with torch.no_grad():  # eval: a new grad mode, one more graph per block class is expected
        eng.infer_batch(_sample(0, model="flux"), _loss)
    after_eval = counters["stats"]["unique_graphs"]
    say(
        rank,
        f"compile world={world} backend={backend} unique_graphs_after_steps={graphs} after_eval={after_eval}",
        f"graph_breaks={breaks} waits={flat.stats['waits']}",
    )
    assert not breaks, breaks
    # no recompile after step 1
    assert graphs[0] > 0 and graphs[1] == graphs[0] and graphs[2] == graphs[0], graphs
    # the eval forward is a second graph per block class (a new grad mode), nothing more
    assert after_eval == 2 * graphs[0], (graphs, after_eval)
    worst = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(losses, eager_losses))
    grad_err = max(_rel_norm(grads[0][n], eager_grads[0][n]) for n in grads[0])
    say(
        rank,
        f"compile world={world} backend={backend} losses={losses} eager={eager_losses} max_rel_diff={worst:.3e}",
        f"step-1 gradients vs eager: worst per-parameter relative norm {grad_err:.3e}",
    )
    if (
        backend == "eager"
    ):  # dynamo without AOTAutograd: the same ATen calls as the uncompiled run, bit for bit
        assert losses == eager_losses, (losses, eager_losses)
        for g, ge in zip(grads, eager_grads):
            assert all(torch.equal(g[n], ge[n]) for n in g)
    elif backend == "aot_eager":
        # Not bit for bit: AOTAutograd's backward differs from autograd's engine at the rounding level, and the flat
        # buckets are not the cause (a single process without them or any communication differs from eager the same
        # way, and the dynamo-only backend above is exact). Only the parameters that feed the conditioning embedding,
        # which every block reads, differ in the first step (by about one bf16 ulp: the bf16 gradient sums of that tensor
        # are most likely added in another order); after the first Adam step the weights, and so the loss, differ by
        # about 1e-4. The checks of ``_checked_steps`` are exact; this is a sanity bound.
        assert worst <= 1e-3, (losses, eager_losses)
        assert grad_err <= 2e-2, grad_err
    else:  # inductor fuses and reorders: rounding-level differences
        assert worst <= 2e-2, (losses, eager_losses)
    assert flat.stats["waits"] == (STEPS - 1) * len(flat.buckets) + len(flat.buckets), flat.stats


# ---------------------------------------------------------------------------------------------------- export
def _export(rank, world, pm, result_dir, arg):
    from safetensors.torch import load_file

    eng = _engine(pm)
    flat = eng._flat()
    for step in range(2):
        _train_step(eng, rank, world, step)
    assert any(b.ag_work is not None for b in flat.buckets)  # no forward since the step: nothing waited them
    masters = flat.full_masters()
    path = os.path.join(result_dir, "final")
    eng.save_pretrained(path)
    assert all(b.ag_work is None for b in flat.buckets), "save_pretrained did not wait for the gathers"
    if rank == 0:
        saved = load_file(os.path.join(path, "diffusion_pytorch_model.safetensors"))
        common = [n for n in masters if n in saved]
        assert len(common) >= len(masters) // 2, (len(common), len(masters))
        for n in common:
            assert saved[n].dtype == torch.bfloat16, (n, saved[n].dtype)  # bf16 weights, not the fp32 masters
            assert torch.equal(saved[n], masters[n].to(torch.bfloat16)), n
        say(
            rank,
            f"export world={world} final/: {len(common)} of {len(masters)} tensors bf16 = rounded masters",
        )
    dist.barrier()

    _train_step(eng, rank, world, 2)
    assert any(b.ag_work is not None for b in flat.buckets)
    masters = flat.full_masters()
    tensors, _cfg = eng.get_per_tensor_param()
    got = dict(tensors)
    assert all(b.ag_work is None for b in flat.buckets), "the export did not wait for the gathers"
    common = [n for n in masters if n in got]
    assert len(common) >= len(masters) // 2, (len(common), len(masters))
    for n in common:
        assert got[n].dtype == torch.bfloat16, (n, got[n].dtype)
        assert torch.equal(got[n], masters[n].to(torch.bfloat16)), n
    say(
        rank,
        f"export world={world} get_per_tensor_param: {len(common)} of {len(masters)} tensors bf16 = rounded masters",
    )
    dist.barrier()


# -------------------------------------------------------------------------------------------------- initsync
def _initsync(rank, world, pm, result_dir, arg):
    own = _init_state(rank)  # what this rank's model is initialised with
    name = next(iter(own))
    differs = not _same_on_all_ranks(own[name])  # a collective: every rank calls it
    if rank != 0:
        assert differs, "the ranks must start from different weights for this case to mean anything"
    eng = _engine(pm, init_seed=rank)
    flat = eng._flat()
    assert flat.stats == {"rs": 0, "ag": 0, "waits": 0}, flat.stats  # the build gather is not a step's
    assert all(b.ag_work is None for b in flat.buckets)
    masters = flat.full_masters()  # rank r's shard of every bucket comes from rank r's own initial weights
    for info in flat.params:
        assert torch.equal(info.param.data, masters[info.name].to(torch.bfloat16)), info.name
        assert _same_on_all_ranks(info.param.data), info.name
    loss, gn = _train_step(eng, rank, world, 0)
    assert torch.isfinite(torch.as_tensor(float(loss))) and gn == gn
    say(
        rank, f"initsync world={world}: different initial weights, identical resident weights after the build"
    )
    dist.barrier()


# ------------------------------------------------------------------------------------------------- smallgrad
_FOREACH = {"copy": 0, "add": 0}  #: calls of the batched copy / add (the spies of ``_smallgrad``)


def _smallgrad_run(pm, rank, world, small_bytes, scenario):
    """Three steps of a zero1_flat engine with ``flat_small_grad_bytes = small_bytes``; the snapshots of each step: the
    bucket gradient buffers and the reduce-scatter outputs after the backward, the fp32 masters and the resident bf16
    weights after the step. ``scenario``: ``plain`` (three single-batch steps) or ``mixed`` (a plain step, a step of two
    micro-batches under ``no_sync``, a step in which some parameters get no gradient). Also checks how many batched calls
    each backward made."""
    eng = _engine(pm, parallel_extra={"flat_small_grad_bytes": small_bytes} if small_bytes else None)
    flat = eng._flat()
    n_small = sum(1 for info in flat.params if info.small)
    held_buckets = sum(1 for b in flat.buckets if any(i.small for i in b.infos))
    frozen = [info for k, info in enumerate(flat.params) if k % 7 == 3]  # in several buckets
    assert len({info.bucket for info in frozen}) >= 3
    kinds = ["plain"] * 3 if scenario == "plain" else ["plain", "ga", "unused"]
    snaps = []
    for step, kind in enumerate(kinds):
        eng.optimizer_zero_grad()
        copies0, adds0 = _FOREACH["copy"], _FOREACH["add"]
        if kind == "ga":
            samples = [_sample((step * 2 + m) * world + rank, model="flux") for m in range(2)]
            with eng.no_sync():
                eng.forward_backward_batch(samples[0], _loss, loss_scale=0.5)
            assert all(info.param.grad is None for info in flat.params)
            assert (_FOREACH["copy"], _FOREACH["add"]) == (
                copies0,
                adds0,
            ), "a no_sync micro-batch keeps the immediate copy"
            eng.forward_backward_batch(samples[1], _loss, loss_scale=0.5)
            # every parameter accumulated: one batched add per bucket that holds a small gradient, no batched copy
            assert _FOREACH["copy"] == copies0
            assert _FOREACH["add"] - adds0 == held_buckets, (_FOREACH["add"] - adds0, held_buckets)
        elif kind == "unused":
            for info in frozen:
                info.param.requires_grad_(
                    False
                )  # no hook fires for it: its view must be zeroed at the finish
            try:
                eng.forward_backward_batch(_sample(step * world + rank, model="flux"), _loss)
            finally:
                for info in frozen:
                    info.param.requires_grad_(True)
        else:
            eng.forward_backward_batch(_sample(step * world + rank, model="flux"), _loss)
            assert _FOREACH["add"] == adds0
            assert _FOREACH["copy"] - copies0 == held_buckets, (_FOREACH["copy"] - copies0, held_buckets)
        flat.finish_grad_sync()
        assert all(info.param.grad is None for info in flat.params)
        assert all(not (b.copy_src or b.add_src) for b in flat.buckets), "a held gradient was left behind"
        grad_bufs = [b.grad_buf.clone() for b in flat.buckets]
        shard_bufs = [b.shard_buf.clone() for b in flat.buckets]
        eng.optimizer_step()
        eng.lr_scheduler_step()
        flat.wait_param_sync()
        snaps.append(
            {
                "grad_buf": grad_bufs,
                "shard_buf": shard_bufs,
                "master": flat._master_store.clone(),
                "params": {i.name: i.param.data.clone() for i in flat.params},
            }
        )
    return snaps, n_small, [info.numel * 2 for info in flat.params]


def _smallgrad(rank, world, pm, result_dir, arg):
    real_copy, real_add = torch._foreach_copy_, torch._foreach_add_

    def spy_copy(dst, src, *a, **kw):
        _FOREACH["copy"] += 1
        return real_copy(dst, src, *a, **kw)

    def spy_add(dst, src, *a, **kw):
        _FOREACH["add"] += 1
        return real_add(dst, src, *a, **kw)

    torch._foreach_copy_, torch._foreach_add_ = spy_copy, spy_add
    try:
        for scenario in ("plain", "mixed"):
            # key at 0: nothing is held, so the backward of every step makes no batched call (checked inside the run)
            ref, n_small0, nbytes = _smallgrad_run(pm, rank, world, 0, scenario)
            assert n_small0 == 0
            median = sorted(nbytes)[len(nbytes) // 2]
            for label, threshold in (("1MiB", 1 << 20), ("median", median + 1)):
                got, n_small, _b = _smallgrad_run(pm, rank, world, threshold, scenario)
                if label == "1MiB":
                    assert n_small == len(nbytes), (n_small, len(nbytes))
                else:
                    assert 0 < n_small < len(nbytes), (n_small, len(nbytes))
                for step, (r, g) in enumerate(zip(ref, got)):
                    for k, (a, b) in enumerate(zip(r["grad_buf"], g["grad_buf"])):
                        assert torch.equal(a, b), (scenario, label, step, "grad_buf", k)
                    for k, (a, b) in enumerate(zip(r["shard_buf"], g["shard_buf"])):
                        assert torch.equal(a, b), (scenario, label, step, "shard_buf", k)
                    assert torch.equal(r["master"], g["master"]), (scenario, label, step, "master")
                    for n in r["params"]:
                        assert torch.equal(r["params"][n], g["params"][n]), (
                            scenario,
                            label,
                            step,
                            "param",
                            n,
                        )
                say(
                    rank,
                    f"smallgrad world={world} scenario={scenario} threshold={label} small={n_small}/{len(nbytes)}",
                    f"batched copies={_FOREACH['copy']} adds={_FOREACH['add']} so far:",
                    "grad_buf, shard_buf, masters and weights bit-equal to the key at 0 after 3 steps",
                )
                dist.barrier()
    finally:
        torch._foreach_copy_, torch._foreach_add_ = real_copy, real_add
