###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_tp_compile_cpu.py``: per-block ``torch.compile`` under TP against eager TP, on gloo CPU in fp32.

Two engines are built through the real model-build hooks (TP 270, compile prepare 290, activation checkpointing 300,
FSDP2 400, compile 500) on the same tiny model with the same seed: one eager, one with ``primus_diffusion_compile``
(``fullgraph: true``, so a graph break raises). Both run ``STEPS`` optimizer steps on the same samples. The compiled
run must match the eager run: the loss and the gradient norm of every step, every gradient of step 0 (gathered) and the
weights after the last step, all within ``RTOL`` of the tensor's own scale (the existing TP CPU band, ``tp_worker.RTOL``); the weights after the
steps within ``WEIGHT_RTOL``, see there.

Recompiles are counted with dynamo's own counters (``torch._dynamo.utils.counters``; no environment variable): the
number of graphs after the first step is the number of compiled block classes (Wan and Qwen-Image 1, Flux 2: double and
single block) and does not grow over the next steps (same shapes, same grad mode).

``bwd_thread`` runs ``Tensor.backward`` on a fresh thread. On a GPU the autograd engine runs the backward (and with
activation checkpointing the recompute of every block) on a device thread whose ``contextvars`` context is empty; on CPU
it runs on the calling thread, so without this the thread-dependent state of torch's config is not exercised.

Accepted recompile (torch 2.16.0a0+rocm10.3, inductor): with activation checkpointing under TP and the backward on another
thread, step 1 compiles each block class once more (``RECOMPILES_ON_AC_THREAD``). Inductor's pattern matcher
(``_inductor/pattern_matcher.py:3199`` and ``:3246``) patches ``torch.compiler.config.compile_on_one_rank`` and leaves the
override set to a ``bool`` on the calling thread; a compiled TP block reads that config (a functional collective on a
ProcessGroup, in ``_functional_collectives._group_or_group_name``), so dynamo guards on the type of the ContextVar's value. The
checkpoint recompute runs on the autograd thread, where the override is unset, so the guard fails and the block recompiles
once. Every other case (no TP, no checkpointing, backward on the calling thread) must not recompile, and the graph count is
flat from step 2 on in every case.
"""

import contextlib
import os
import threading

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import tp_worker as tw
from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

RTOL = tw.RTOL
#: the weights after the optimizer steps. AdamW divides each update by sqrt(v), so a reduction-order difference of 1e-7 in a gradient entry
#: that is near zero becomes an update-sized difference (1.3e-6 on a bias after 3 steps, against a 1e-6 band): the weights are compared
#: at 1e-4 of the tensor's scale, the step-0 gradients, the losses and the gradient norms stay at ``RTOL``
WEIGHT_RTOL = 1e-4
STEPS = 3
#: compiled block classes per model: one block class in Wan and Qwen-Image, double and single blocks in Flux
BLOCK_CLASSES = {"wan": 1, "qwen": 1, "flux": 2}
#: recompiles per compiled block class accepted in step 1 with activation checkpointing at tp > 1 when the backward runs on
#: another thread (see the module docstring); every other case accepts none
RECOMPILES_ON_AC_THREAD = 1


@contextlib.contextmanager
def _backward_on_a_worker_thread():
    """``Tensor.backward`` runs on a fresh thread (an empty ``contextvars`` context), as the autograd device thread does."""
    orig = torch.Tensor.backward

    def backward(self, *args, **kwargs):
        err = []

        def target():
            try:
                orig(self, *args, **kwargs)
            except BaseException as e:  # re-raised on the calling thread
                err.append(e)

        t = threading.Thread(target=target)
        t.start()
        t.join()
        if err:
            raise err[0]

    torch.Tensor.backward = backward
    try:
        yield
    finally:
        torch.Tensor.backward = orig


def run(rank, world, port, model, backend, ac, tp_degree, bwd_thread=False):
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
            _compile_equals_eager(pm, model, backend, ac, tp_degree, bwd_thread)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _train(pm, model, ac, compile_cfg, bwd_thread=False):
    """The losses, gradient norms, step-0 gradients, final weights and graph counts of a TP engine."""
    from torch._dynamo.utils import counters

    from primus.backends.diffusion.diffusers.distributed.tp_packed import (
        TpPackedRowLinear,
    )

    torch._dynamo.reset()
    counters.clear()
    engine = tw._engine(pm, model=model, ac=ac, compile_cfg=compile_cfg)
    units = [getattr(b, "_checkpoint_wrapped_module", b) for b in engine._base_model().fsdp_wrap_units()]
    # the compile hook (order 500) replaced each block's call with the compiled one; eager keeps the plain call
    assert all(getattr(u, "_compiled_call_impl", None) is not None for u in units) == bool(compile_cfg)
    res = dict(
        losses=[],
        norms=[],
        grads=None,
        graphs=[],
        packed=sum(isinstance(m, TpPackedRowLinear) for m in engine.module.modules()),
    )
    for step in range(STEPS):
        engine.optimizer_zero_grad()
        with _backward_on_a_worker_thread() if bwd_thread else contextlib.nullcontext():
            out = engine.forward_backward_batch(_sample(step * pm.dp_size + pm.dp_rank, model=model), _loss)
        if step == 0:
            res["grads"] = {
                tw._name(n): tw._full(p.grad)
                for n, p in engine.module.named_parameters()
                if p.grad is not None
            }
        res["norms"].append(engine.optimizer_step())
        res["losses"].append(out["loss"])
        res["graphs"].append(counters["stats"]["unique_graphs"])
    res["params"] = tw._params(engine)
    res["breaks"] = dict(counters["graph_break"])
    return res


def _compile_equals_eager(pm, model, backend, ac, tp_degree, bwd_thread):
    assert pm.dims.tp == tp_degree
    eager = _train(pm, model, ac, None, bwd_thread)
    comp = _train(pm, model, ac, {"enable": True, "backend": backend, "fullgraph": True}, bwd_thread)

    assert eager["graphs"] == [0] * STEPS, eager["graphs"]  # eager: dynamo never ran
    assert not comp["breaks"], comp["breaks"]  # fullgraph would have raised; no break is counted either
    # one graph per compiled block class after the first step (the accepted recompile of the module docstring adds at most
    # one per class, in step 1) and no recompile over the next steps
    classes = BLOCK_CLASSES[model]
    budget = RECOMPILES_ON_AC_THREAD if (ac and bwd_thread and tp_degree > 1) else 0
    assert classes <= comp["graphs"][0] <= classes * (1 + budget), ("graphs per step", budget, comp["graphs"])
    assert comp["graphs"] == [comp["graphs"][0]] * STEPS, ("graphs per step", budget, comp["graphs"])
    # the Flux case runs the packed row-parallel proj_out (a functional all-reduce) inside the compiled graph
    want_packed = tm.FLUX_CONFIG["num_single_layers"] if model == "flux" else 0
    assert comp["packed"] == eager["packed"] == want_packed, (comp["packed"], eager["packed"], want_packed)

    for step, (a, b) in enumerate(zip(comp["losses"], eager["losses"])):
        assert abs(a - b) <= RTOL * abs(b), ("loss", backend, step, a, b)
    for step, (a, b) in enumerate(zip(comp["norms"], eager["norms"])):
        assert abs(a - b) <= RTOL * abs(b), ("gradient norm", backend, step, a, b)
    # a parameter with no gradient on one side (Qwen: the last block's text stream; eager leaves ``None``, the compiled
    # backward may return zeros) must have an all-zero gradient on the other
    for n in set(comp["grads"]) | set(eager["grads"]):
        g, ref = comp["grads"].get(n), eager["grads"].get(n)
        if g is None or ref is None:
            assert float((g if ref is None else ref).abs().max()) == 0.0, (
                "grad on one side only",
                backend,
                n,
            )
            continue
        err = float((g - ref).abs().max())
        assert err <= RTOL * float(ref.abs().max()) + 1e-12, ("grad", backend, n, err)
    for n, w in comp["params"].items():
        ref = eager["params"][n]
        err = float((w - ref).abs().max())
        assert err <= WEIGHT_RTOL * float(ref.abs().max()) + 1e-12, ("weight", backend, n, err)
