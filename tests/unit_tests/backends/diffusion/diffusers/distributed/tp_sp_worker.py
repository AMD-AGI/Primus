###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_tp_sp_cpu.py``: opt-in sequence parallelism under TP (``parallelism.tp_sequence_parallel``) against the
same TP run without it, on gloo CPU in fp32, through the real engine and model-build hooks (TP 270, compile prepare 290,
activation checkpointing 300, FSDP2 400, compile 500).

Engines on the tiny Wan (4 heads, 8 tokens per sample), same seed and samples, ``STEPS`` optimizer steps each:

* ``base``: TP without sequence parallelism, eager.
* ``sp``: TP with sequence parallelism, eager. Must equal ``base``: the loss and the gradient norm of every step, every
  gradient of step 0 (the gradients that are partial sums over ``tp`` are summed over the TP group first, as the replicated
  gradient sync does) and the weights after the last step, all within ``RTOL`` of the tensor's own scale (the existing TP CPU
  band). Also: every block of the SP run holds ``S / tp`` tokens and every block of the base run all ``S`` (so the test cannot
  pass with the option silently off), and the TP replica check reads 0.0 after every step.
* ``compiled`` (when a backend is given): TP with sequence parallelism, ``primus_diffusion_compile`` (``fullgraph: true``,
  so a graph break raises). Must equal ``sp``; dynamo compiles one graph (the one block class) after the first step and
  no graph break or recompile follows.

``bwd_thread`` runs ``Tensor.backward`` (with activation checkpointing the recompute of every block) on a fresh thread, as the
autograd device thread does on a GPU (``tp_compile_worker._backward_on_a_worker_thread``). The accepted recompile of
``tp_compile_worker`` applies unchanged: with activation checkpointing and the backward on another thread, step 1 compiles the
block class once more (``RECOMPILES_ON_AC_THREAD``, inductor: a torch guard on a thread-local config), flat from step 2 on;
every other case compiles the block class once and never again.
"""

import contextlib
import dataclasses
import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import tp_worker as tw
from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.tp_compile_worker import (
    RECOMPILES_ON_AC_THREAD,
    _backward_on_a_worker_thread,
)

RTOL = tw.RTOL
#: the weights after the optimizer steps of a compiled run against an eager one (see ``tp_compile_worker.WEIGHT_RTOL``: AdamW turns a
#: reduction-order difference on a near-zero gradient entry into an update-sized one); every eager comparison and every other check stays at ``RTOL``
WEIGHT_RTOL = 1e-4
STEPS = 3
TOKENS = 8  # patched frames x height x width of the tiny Wan sample ([4, 2, 4, 4] latents, patch (1, 2, 2))
DIM = 4 * 16  # the hidden width of the tiny Wan with 4 heads


def run(rank, world, port, backend, ac, tp_degree, bwd_thread=False):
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
        pm = build_mesh(resolve_dims(world, tp=tp_degree), "cpu")
        try:
            _sp_equals_base(pm, backend, ac, bwd_thread)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _train(pm, sp, ac, compile_cfg, bwd_thread=False):
    """Losses, gradient norms, step-0 gradients, final weights, the block input shapes and dynamo's counters of one engine."""
    from torch._dynamo.utils import counters

    from primus.backends.diffusion.diffusers.distributed.tp import (
        _tp_partial_names,
        tp_replica_max_diff,
    )

    torch._dynamo.reset()
    counters.clear()
    pm_run = dataclasses.replace(pm, dims=dataclasses.replace(pm.dims, tp_sequence_parallel=sp))
    engine = tw._engine(pm_run, ac=ac, compile_cfg=compile_cfg)
    units = [getattr(b, "_checkpoint_wrapped_module", b) for b in engine._base_model().fsdp_wrap_units()]
    shapes = []
    if compile_cfg is None:  # a Python hook inside a compiled block would only be a side effect of tracing
        for unit in units:
            unit.register_forward_pre_hook(lambda m, a: shapes.append(tuple(a[0].shape)))
    partial = _tp_partial_names(engine.module)
    assert (
        bool(partial) == sp
    ), partial  # the sequence-parallel plan marks the partial-gradient parameters, and only it
    res = dict(losses=[], norms=[], grads=None, graphs=[], shapes=shapes, replica=[], partial=partial)
    for step in range(STEPS):
        engine.optimizer_zero_grad()
        with _backward_on_a_worker_thread() if bwd_thread else contextlib.nullcontext():
            out = engine.forward_backward_batch(_sample(step * pm.dp_size + pm.dp_rank), _loss)
        if step == 0:
            grads = {}
            for n, p in engine.module.named_parameters():
                if p.grad is None:
                    continue
                g = tw._full(p.grad)
                if (
                    tw._name(n) in partial
                ):  # a partial sum over the TP group before the sync: the peers' sum is the gradient
                    dist.all_reduce(g, group=pm.tp_group)
                grads[tw._name(n)] = g
            res["grads"] = grads
        res["norms"].append(engine.optimizer_step())
        res["losses"].append(out["loss"])
        res["graphs"].append(counters["stats"]["unique_graphs"])
        res["replica"].append(tp_replica_max_diff(engine.module, pm.tp_group))
    res["params"] = tw._params(engine)
    res["breaks"] = dict(counters["graph_break"])
    return res


def _assert_equal(a, b, what, weight_rtol=RTOL):
    for step, (x, y) in enumerate(zip(a["losses"], b["losses"])):
        assert abs(x - y) <= RTOL * abs(y), (what, "loss", step, x, y)
    for step, (x, y) in enumerate(zip(a["norms"], b["norms"])):
        assert abs(x - y) <= RTOL * abs(y), (what, "gradient norm", step, x, y)
    assert set(a["grads"]) == set(b["grads"]), (what, set(a["grads"]) ^ set(b["grads"]))
    for n, ref in b["grads"].items():
        err = float((a["grads"][n] - ref).abs().max())
        assert err <= RTOL * float(ref.abs().max()) + 1e-12, (what, "grad", n, err)
    for n, ref in b["params"].items():
        err = float((a["params"][n] - ref).abs().max())
        assert err <= weight_rtol * float(ref.abs().max()) + 1e-12, (what, "weight", n, err)


def _sp_equals_base(pm, backend, ac, bwd_thread):
    tp = pm.dims.tp
    assert tp > 1 and TOKENS % tp == 0
    base = _train(pm, False, ac, None, bwd_thread)
    sp = _train(pm, True, ac, None, bwd_thread)
    assert base["graphs"] == sp["graphs"] == [0] * STEPS, (
        base["graphs"],
        sp["graphs"],
    )  # eager: dynamo never ran

    blocks = len(
        base["shapes"]
    )  # one entry per block call; with AC the backward recomputes each block (same shape)
    assert blocks >= 2 and set(base["shapes"]) == {(1, TOKENS, DIM)}, base["shapes"]
    assert set(sp["shapes"]) == {(1, TOKENS // tp, DIM)} and len(sp["shapes"]) == blocks, sp["shapes"]
    _assert_equal(sp, base, "sequence parallel vs the same TP run without it")
    assert sp["replica"] == [0.0] * STEPS, ("tp replica check", sp["replica"])

    if backend is None:
        return
    comp = _train(pm, True, ac, {"enable": True, "backend": backend, "fullgraph": True}, bwd_thread)
    assert not comp["breaks"], comp["breaks"]  # fullgraph would have raised; no break is counted either
    # one graph (the one block class) after the first step; the accepted recompile of the module docstring adds at most one,
    # in step 1 (``tp_compile_worker`` rule: only with activation checkpointing and the backward on another thread); flat after
    budget = RECOMPILES_ON_AC_THREAD if (ac and bwd_thread) else 0
    assert 1 <= comp["graphs"][0] <= 1 + budget, ("graphs per step", budget, comp["graphs"])
    assert comp["graphs"] == [comp["graphs"][0]] * STEPS, ("graphs per step", budget, comp["graphs"])
    _assert_equal(comp, sp, f"sequence parallel, compiled ({backend}) vs eager", WEIGHT_RTOL)
    _assert_equal(comp, base, f"sequence parallel, compiled ({backend}) vs TP without it", WEIGHT_RTOL)
    assert comp["replica"] == [0.0] * STEPS, ("tp replica check", comp["replica"])
