###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""2-process gloo (CPU) runs of ``primus_diffusion_parallel.flat_optimizer: overlap | fused`` through the engine on a tiny
Flux (``FlatAdamW``, ``distributed/flat_optim.py``). ``fused`` runs with a stand-in for Primus-Turbo's ``flat_adamw_`` (the
GPU kernel is gated bitwise against exactly this reference in Turbo's own tests): ``reference_flat_adamw_`` below calls
``torch._fused_adamw_`` on the upcast gradient and rounds the master into ``out``. Cases (``run(case=...)``); rank 0
prints ``RES`` lines:

* ``compare``: three steps of each mode against three steps of ``stock`` (the fused AdamW over all buckets, then the post
  hook), from the same initial weights on the same data, with the gradient clip folded (active), with the clip explicit
  (``overlap`` only: ``fused`` has no fp32 gradient to scale), without a clip, and with ``found_inf`` set on step 2 (a
  dropped step: a NaN norm in the sync-free update): the losses, the gradient norms, every bucket's master, both moments,
  the Adam step and ``param_buf`` are bit-equal after every step. Also with the fake symmetric pool (the copy-engine layout:
  in-place gather, the wrap units' buckets on the twin group). The order of the work is checked on the way: per step the
  buckets go last to first, each bucket's all-gather is launched before the next bucket's Adam kernel, once per bucket,
  and ``fused`` copies nothing into ``param_buf`` itself (the kernel writes it) and allocates no fp32 gradient store.
* ``double_step``: two optimizer steps with no forward between them (the previous gather is still in flight when the
  second step writes the buffer): bit-equal to stock, and the fused kernel never starts before the gather and the
  reduce-scatter of its bucket are waited.
* ``roundtrip``: a checkpoint of every mode loads into every other mode (``stock``, ``overlap``, ``fused``), and one more step
  is bit-equal to the writer's own next step; the torch ``optimizer.state_dict()`` has the keys of the stock one and loads
  both ways.
* ``refusals``: ``impl: torch``, ``fused`` without a folded clip, and a ``fused`` / ``overlap`` engine built on buckets of
  the other kind are refused at ``initialize``.
"""

import contextlib
import os

import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from tests.unit_tests.backends.diffusion.diffusers.distributed import flat_worker
from tests.unit_tests.backends.diffusion.diffusers.distributed.fake_symm_mem import (
    FakeSymm,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.flat_worker import (
    _loss,
    _sample,
)

STEPS = 3
DROP_STEP = 1  #: the step whose norm is NaN (``found_inf``)
CLIP = 1e-3  #: far below the tiny model's gradient norm: the clip is active on every step
SDMA = {
    "all_gather_backend": "rccl_sdma",
    "sdma_modules": ["single_transformer_blocks", "transformer_blocks"],
}
LAYOUT = {
    "flat_bucket_size_mb": 0.0001
}  # one run per bucket: no bucket mixes a selected unit with the others


def reference_flat_adamw_(
    master_fp32,
    exp_avg,
    exp_avg_sq,
    grad_bf16,
    out_bf16,
    step,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    grad_scale=None,
    found_inf=None,
):
    """The contract of ``primus_turbo.pytorch.ops.flat_adamw_`` in torch: ``torch._fused_adamw_`` on the upcast gradient
    (the step is the already incremented count and is not modified), then the bf16 rounding of the master into ``out``;
    ``found_inf == 1`` changes nothing."""
    if found_inf is not None and float(found_inf) == 1.0:
        return
    torch._fused_adamw_(
        [master_fp32],
        [grad_bf16.float()],
        [exp_avg],
        [exp_avg_sq],
        [],
        [step],
        amsgrad=False,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        maximize=False,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )
    out_bf16.copy_(master_fp32)


@contextlib.contextmanager
def standin(op=reference_flat_adamw_):
    """``flat_optim.turbo_flat_adamw`` returns ``op`` (a Turbo without the GPU) while the engine is built."""
    from primus.backends.diffusion.diffusers.distributed import flat_optim

    real = flat_optim.turbo_flat_adamw
    flat_optim.turbo_flat_adamw = lambda: op
    try:
        yield
    finally:
        flat_optim.turbo_flat_adamw = real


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
                "compare": _compare,
                "double_step": _double_step,
                "full_grads": _full_grads,
                "roundtrip": _roundtrip,
                "refusals": _refusals,
            }[case](rank, world, pm, result_dir, arg)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def say(rank, *parts):
    flat_worker.say(rank, *parts)


def _engine(pm, mode, *, fold=True, max_norm=None, sdma=False, impl="auto"):
    extra = {"flat_optimizer": mode, **LAYOUT, **(SDMA if sdma else {})}
    with standin():
        return flat_worker._engine(pm, parallel_extra=extra, impl=impl, fold=fold, max_norm=max_norm)


def _step(eng, rank, world, step, nan=False):
    """One training step with the sync-free update (``found_inf`` goes to the optimizer); ``nan``: the gradient norm of this
    step is NaN on every rank, so the update is dropped. Returns the loss and the gradient norm tensors."""
    eng.optimizer_zero_grad()
    out = eng.forward_backward_batch(_sample(step * world + rank, model="flux"), _loss)
    flat = eng._flat()
    if nan:
        flat.global_grad_norm = lambda: torch.full((), float("nan"))
    eng.config.sync_free = True
    try:
        gn = eng.optimizer_step()
    finally:
        eng.config.sync_free = False
        if nan:
            del flat.global_grad_norm
    eng.lr_scheduler_step()
    flat.wait_param_sync()
    return out["loss"], gn


def _bits(t):
    """The tensor as integers, so that NaNs compare equal and -0.0 differs from 0.0."""
    t = t.detach().cpu().contiguous()
    return t.view({8: torch.int64, 4: torch.int32, 2: torch.int16}[t.element_size()]).clone()


def _snap(eng):
    flat, opt = eng._flat(), eng.optimizer
    return [
        {
            "master": b.master.clone(),
            "exp_avg": opt.state[b.master]["exp_avg"].clone(),
            "exp_avg_sq": opt.state[b.master]["exp_avg_sq"].clone(),
            "step": opt.state[b.master]["step"].clone(),
            "param_buf": b.param_buf.clone(),
        }
        for b in flat.buckets
    ]


def _assert_same(label, a, b):
    assert len(a) == len(b), label
    for i, (x, y) in enumerate(zip(a, b)):
        for k in x:
            assert torch.equal(_bits(x[k]), _bits(y[k])), (label, "bucket", i, k)


class _Copies(TorchFunctionMode):
    """Counts ``Tensor.copy_`` calls whose destination is a rank chunk of a ``param_buf``."""

    def __init__(self, chunk_ptrs):
        super().__init__()
        self.chunk_ptrs = set(chunk_ptrs)
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.copy_ and args and args[0].data_ptr() in self.chunk_ptrs:
            self.count += 1
        return func(*args, **(kwargs or {}))


def _run_arm(pm, rank, world, mode, *, fold, max_norm, drop, sdma):
    """STEPS steps of one optimizer mode. Returns, per step, ``(loss, grad norm, state, events, chunk copies)`` and the counters.

    ``events`` are ``("adam", bucket)`` (the Adam kernel of that bucket: ``torch._fused_adamw_`` for overlap, the stand-in
    for fused) and ``("ag", bucket)`` (the all-gather launch) in the order the optimizer step produced them; ``chunk
    copies`` counts the ``copy_`` calls into a rank chunk of a ``param_buf``."""
    fake = FakeSymm() if sdma else None
    ctx = fake.install() if sdma else contextlib.nullcontext()
    states = []
    with ctx:
        eng = _engine(pm, mode, fold=fold, max_norm=max_norm, sdma=sdma)
        flat = eng._flat()
        assert flat.fused_step == (mode == "fused") and flat._inplace == (sdma or mode == "fused"), mode
        assert (flat._grad32_store is None) == (mode == "fused"), mode
        assert (type(eng.optimizer).__name__ == "FlatAdamW") == (mode != "stock"), type(eng.optimizer)
        assert eng.optimizer_impl == "fused"
        n = len(flat.buckets)
        events = []
        by_master = {b.master.data_ptr(): b.index for b in flat.buckets}
        by_param = {b.param_buf.data_ptr(): b.index for b in flat.buckets}
        real_ag, real_adam = dist.all_gather_into_tensor, torch._fused_adamw_

        def ag(out, inp, group=None, async_op=False, **k):
            events.append(("ag", by_param[out.data_ptr()]))
            return real_ag(out, inp, group=group, async_op=async_op, **k)

        def adam(params, *a, **k):
            events.extend(("adam", by_master[p.data_ptr()]) for p in params)
            return real_adam(params, *a, **k)

        if mode == "fused":
            inner = eng.optimizer._op

            def op_spy(master, *a, **k):
                events.append(("adam", by_master[master.data_ptr()]))
                return inner(master, *a, **k)

            eng.optimizer._op = op_spy
        copies = _Copies(b.param_buf.data_ptr() + flat.dp_rank * b.shard * 2 for b in flat.buckets)
        dist.all_gather_into_tensor = ag
        if mode == "overlap":
            torch._fused_adamw_ = adam
        try:
            for s in range(STEPS):
                events.clear()
                copies.count = 0
                with copies:
                    loss, gn = _step(eng, rank, world, s, nan=(drop and s == DROP_STEP))
                states.append(
                    (torch.as_tensor(loss).clone(), gn.clone(), _snap(eng), list(events), copies.count)
                )
        finally:
            dist.all_gather_into_tensor = real_ag
            torch._fused_adamw_ = real_adam
        info = {"n": n, "ag": flat.stats["ag"], "rs": flat.stats["rs"]}
        if mode == "fused":
            assert all(b.grad32 is None and b.master.grad is None for b in flat.buckets)
        del eng
    return states, info


def _compare(rank, world, pm, result_dir, arg):
    cases = [
        # (label, fold, max_norm, drop, sdma, modes)
        ("clip_folded", True, CLIP, False, False, ("overlap", "fused")),
        ("clip_folded_drop", True, CLIP, True, False, ("overlap", "fused")),
        ("no_clip_drop", True, None, True, False, ("overlap", "fused")),
        ("clip_explicit", False, CLIP, False, False, ("overlap",)),
        ("clip_folded_drop_sdma", True, CLIP, True, True, ("overlap", "fused")),
    ]
    for label, fold, max_norm, drop, sdma, modes in cases:
        ref, ref_info = _run_arm(pm, rank, world, "stock", fold=fold, max_norm=max_norm, drop=drop, sdma=sdma)
        n = ref_info["n"]
        assert n >= 4, n
        for mode in modes:
            got, info = _run_arm(pm, rank, world, mode, fold=fold, max_norm=max_norm, drop=drop, sdma=sdma)
            assert info["n"] == n and info["ag"] == STEPS * n and info["rs"] == STEPS * n, (info, n)
            for s, ((l0, g0, st0, _e0, _c0), (l1, g1, st1, ev1, c1)) in enumerate(zip(ref, got)):
                assert torch.equal(_bits(l0), _bits(l1)), (label, mode, s, "loss")
                assert torch.equal(_bits(g0), _bits(g1)), (label, mode, s, "grad norm", float(g0), float(g1))
                _assert_same((label, mode, s), st0, st1)
                # the work goes last bucket first, each bucket's gather before the next bucket's Adam kernel
                want = [(kind, b) for b in range(n - 1, -1, -1) for kind in ("adam", "ag")]
                assert ev1 == want, (label, mode, s, ev1[:6], want[:6])
                # the kernel writes param_buf: nothing else does (a dropped step writes nothing)
                if mode == "fused":
                    dropped = drop and s == DROP_STEP
                    assert c1 == (0 if dropped else n), (label, mode, s, c1)
            say(
                rank,
                f"compare world={world} {label} {mode}: {STEPS} steps bit-equal to stock "
                f"(loss, grad norm, masters, moments, Adam step, param_buf); {n} buckets, gather before the next kernel",
            )
        dist.barrier()


def _double_step(rank, world, pm, result_dir, arg):
    """Two optimizer steps on one backward, no forward in between: step 2 starts while step 1's gathers are in flight."""
    results = {}
    for mode in ("stock", "overlap", "fused"):
        # no clip: torch's kernel writes the scaled gradient back, Turbo's does not, so a second step on the same gradient
        # differs with a clip (in a training step the gradient is rewritten before every step: not an issue there)
        eng = _engine(pm, mode, fold=True, max_norm=None)
        flat = eng._flat()
        if mode == "fused":
            seen = []
            op = eng.optimizer._op

            def checked(master, exp_avg, exp_avg_sq, grad, out, *a, _flat=flat, _op=op, **k):
                b = next(x for x in _flat.buckets if x.master.data_ptr() == master.data_ptr())
                seen.append((b.ag_work is None, b.rs_work is None))
                return _op(master, exp_avg, exp_avg_sq, grad, out, *a, **k)

            eng.optimizer._op = checked
        eng.optimizer_zero_grad()
        eng.forward_backward_batch(_sample(rank, model="flux"), _loss)
        eng.config.sync_free = True
        for _ in range(2):
            eng.optimizer_step()
            assert any(b.ag_work is not None for b in flat.buckets), "the gathers must still be in flight"
        eng.config.sync_free = False
        flat.wait_param_sync()
        results[mode] = _snap(eng)
        if mode == "fused":
            assert len(seen) == 2 * len(flat.buckets) and all(a and r for a, r in seen), seen
        del eng
    _assert_same("overlap double step", results["stock"], results["overlap"])
    _assert_same("fused double step", results["stock"], results["fused"])
    say(
        rank,
        f"double_step world={world}: bit-equal to stock; fused waited every gather and reduce-scatter first",
    )


def _full_grads(rank, world, pm, result_dir, arg):
    """``full_grads()`` (tests and debugging) of the fused mode upcasts the bf16 store; the stock mode reads its fp32 store.
    Both are the data-parallel mean (gloo sums, so both divide by the group size): bit-equal."""
    grads = {}
    for mode in ("stock", "fused"):
        eng = _engine(pm, mode, fold=True, max_norm=None)
        eng.optimizer_zero_grad()
        eng.forward_backward_batch(_sample(rank, model="flux"), _loss)
        grads[mode] = eng._flat().full_grads()
        del eng
    assert grads["stock"].keys() == grads["fused"].keys() and grads["stock"]
    assert any(float(g.abs().max()) > 0 for g in grads["stock"].values())
    for name, g in grads["stock"].items():
        assert torch.equal(_bits(g), _bits(grads["fused"][name])), name
    say(
        rank,
        f"full_grads world={world}: the fused mode's upcast bf16 store equals the stock fp32 store, {len(grads['stock'])} parameters",
    )


def _train(eng, rank, world, steps):
    for s in steps:
        flat_worker._train_step(eng, rank, world, s)
    eng._flat().wait_param_sync()


def _roundtrip(rank, world, pm, result_dir, arg):
    modes = ("stock", "overlap", "fused")
    # fused has no fp32 gradient to scale: its runs fold the clip; the others do too, so one recipe serves all
    kw = dict(fold=True, max_norm=CLIP)
    for src in modes:
        writer = _engine(pm, src, **kw)
        _train(writer, rank, world, range(2))
        path = os.path.join(result_dir, f"ckpt_{src}")
        writer.save_checkpoint(path, global_step=2)
        writer_sd = writer.optimizer.state_dict()
        _train(writer, rank, world, [2])
        want = _snap(writer)
        for dst in modes:
            reader = _engine(pm, dst, **kw)
            with torch.no_grad():  # a different starting point: the load must restore everything
                reader._flat()._master_store.add_(1.0)
            meta = reader.load_checkpoint(path)
            assert meta["global_step"] == 2
            # the optimizer's own state_dict: the keys of the stock one, and it loads into the other kind
            reader_sd = reader.optimizer.state_dict()
            assert sorted(reader_sd) == sorted(writer_sd) == ["param_groups", "state"], (src, dst)
            assert [sorted(g) for g in reader_sd["param_groups"]] == [
                sorted(g) for g in writer_sd["param_groups"]
            ]
            assert {k: sorted(v) for k, v in reader_sd["state"].items()} == {
                k: sorted(v) for k, v in writer_sd["state"].items()
            }, (src, dst)
            _train(reader, rank, world, [2])
            _assert_same(f"roundtrip {src} -> {dst}", want, _snap(reader))
            say(
                rank,
                f"roundtrip world={world} {src} -> {dst}: loaded, one more step bit-equal to the writer's",
            )
            del reader
        # torch-level interchange: the writer's state_dict loads into a fresh optimizer of every kind
        for dst in modes:
            other = _engine(pm, dst, **kw)
            ensure = other.optimizer
            ensure.load_state_dict(writer_sd)
            for b_w, b_o in zip(writer._flat().buckets, other._flat().buckets):
                for k in ("exp_avg", "exp_avg_sq", "step"):
                    assert torch.equal(
                        _bits(writer.optimizer.state[b_w.master][k]), _bits(ensure.state[b_o.master][k])
                    ), (src, dst, k)
            del other
        del writer
        dist.barrier()


def _refusals(rank, world, pm, result_dir, arg):
    def refuses(match, **kw):
        try:
            _engine(pm, **kw)
        except ValueError as exc:
            assert match in str(exc), (match, str(exc))
            return
        raise AssertionError(f"not refused: {kw}")

    refuses("optimizer.impl must resolve to fused", mode="overlap", impl="torch")
    refuses("optimizer.impl must resolve to fused", mode="fused", impl="torch")
    refuses("the gradient clip has to be folded", mode="fused", fold=False, max_norm=CLIP)
    # no clip: nothing to fold, accepted
    _engine(pm, "fused", fold=False, max_norm=None)
    # a Turbo without the op: refused at the engine build, not at the first step
    from primus.backends.diffusion.diffusers.distributed import flat_optim

    real = flat_optim.turbo_flat_adamw

    def lacking():
        raise ValueError("fused needs Primus-Turbo's flat_adamw_")

    flat_optim.turbo_flat_adamw = lacking
    try:
        try:
            flat_worker._engine(pm, parallel_extra={"flat_optimizer": "fused", **LAYOUT})
        except ValueError as exc:
            assert "flat_adamw_" in str(exc)
        else:
            raise AssertionError("a Turbo without flat_adamw_ must be refused")
    finally:
        flat_optim.turbo_flat_adamw = real
    say(rank, f"refusals world={world}: impl torch, fused without a folded clip, a Turbo without the op")
