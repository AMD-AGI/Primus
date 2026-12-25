###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Deferred weight gradients of the grouped GEMM experts (``primus_diffusion_pp.defer_wgrad``, ``wgrad_store``), single process (gloo
world of one, a one-rank expert-parallel mesh, so the expert weights are ``Shard(0)`` DTensor parameters), with the stand-in of
Primus-Turbo's ``grouped_gemm(..., wgrad_sink=...)`` that carries Turbo's exact leaf check (``fake_turbo_wgrad``):

* the blocker is real: the weight the backend passes (the cast of the local shard) is not a leaf, and the stand-in refuses it with a sink;
* with the leaf alias, after the input backward the DTensor parameter has no gradient and the store holds one task per grouped GEMM; after
  the executor the parameter's gradient is a DTensor with the parameter's placements, **bitwise equal** to the immediate path's, the
  post-accumulate hook fired once, and the alias has no gradient (under bf16 autocast, so the edge goes through the cast);
* the store: pushes from another thread, ``assert_empty`` (the guard before a backward), ``assert_all_run`` (the guard at ``REDUCE_GRAD``
  and at the schedule's end: ``pushed == ran + discarded``, a task taken for a ``W`` action that never ran is caught), ``discard`` (the
  taken tasks too), a failing run, the stage's two guards, no task for a call that needs no weight gradient, and the store holding the
  gradient edge and not the weight tensor (Turbo's real task keeps its alias, which shares the storage of the cast copy of an fp32 gather,
  so that copy is held until the task is dropped after the W step; the stand-in task has no ``params`` and does not model that).

The real Turbo grouped GEMM and the accumulation of a bf16 gradient into the parameters of FSDP2 and of a multi-rank expert mesh need a
GPU (the 2-GPU deferred-vs-immediate gate); the distributed CPU runs are ``test_pp_dualpipev_cpu.py`` (case ``nuc_tc_pp2_defer``).
"""

import gc
import threading
import weakref

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402
from torch.distributed.device_mesh import init_device_mesh  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    wgrad_store as ws,
)
from primus.backends.diffusion.diffusers.distributed.ep import (  # noqa: E402
    distribute_expert_params,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fake_turbo_wgrad as fake,
)

E, H, INTER, TOKENS, TOP_K = 4, 8, 6, 10, 2


@pytest.fixture
def world_one(monkeypatch):
    """A gloo world of one and a one-rank ``ep`` axis; the Turbo stand-in is installed."""
    fake.install(monkeypatch)
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,), mesh_dim_names=("ep",))["ep"]
    finally:
        dist.destroy_process_group()


def _experts(axis, seed=0):
    torch.manual_seed(seed)
    experts = tc.TokenChoiceExperts(E, H, INTER, backend="grouped_mm")
    distribute_expert_params(experts, axis, 1)
    return experts


def _batch(seed=1):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(TOKENS, H, generator=gen)
    weights = torch.rand(TOKENS, TOP_K, generator=gen)
    indices = torch.stack([torch.randperm(E, generator=gen)[:TOP_K] for _ in range(TOKENS)])
    return x, weights, indices


def _run(experts, x, weights, indices):
    """One forward under bf16 autocast and a backward of the sum of the output (the input has requires_grad)."""
    x = x.clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = experts(x, weights, indices)
    out.float().square().sum().backward()
    return out, x


def _hooks(experts):
    calls = {"gate_up_proj": 0, "down_proj": 0}
    for name in calls:

        def hook(param, name=name):
            calls[name] += 1

        getattr(experts, name).register_post_accumulate_grad_hook(hook)
    return calls


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


# ---------------------------------------------------------------- the blocker, and the alias that lifts it


def test_the_weight_the_backend_passes_is_not_a_leaf_and_the_stand_in_refuses_it(world_one):
    experts = _experts(world_one)
    w = experts._local_weights()[0].to(torch.bfloat16)
    assert not w.is_leaf and w.requires_grad
    a = torch.randn(6, H, dtype=torch.bfloat16)
    lens = torch.tensor([2, 1, 3, 0])
    offs = torch.cat([lens.new_zeros(1), lens.cumsum(0)])
    with pytest.raises(ValueError, match="leaf"):
        fake.grouped_gemm(a, w, lens, offs, wgrad_sink=ws.DeferredWgradStore("t").target(w))
    alias = w.detach().requires_grad_(True)  # what the wrapper hands Turbo
    store = ws.DeferredWgradStore("t")
    fake.grouped_gemm(a, alias, lens, offs, wgrad_sink=store.target(w)).sum().backward()
    assert store.pushed == 1 and alias.grad is None


def test_without_a_store_the_wrapper_is_the_immediate_call(world_one):
    experts = _experts(world_one)
    out, x = _run(experts, *_batch())
    assert experts.gate_up_proj.grad is not None and experts.down_proj.grad is not None and x.grad is not None


@pytest.mark.parametrize("threaded_push", [False, True])
def test_the_deferred_gradient_is_bitwise_the_immediate_one_and_arrives_only_at_the_executor(
    world_one, threaded_push
):
    reference = _experts(world_one)
    ref_hooks = _hooks(reference)
    ref_out, ref_x = _run(reference, *_batch())
    assert ref_hooks == {"gate_up_proj": 1, "down_proj": 1}

    experts = _experts(world_one)
    store = ws.attach_wgrad_store(experts, "stage 0")
    assert experts.wgrad_store is store
    hooks = _hooks(experts)
    if threaded_push:  # the backward (hence the pushes) on another thread: the lock
        box = {}

        def run():
            box["out"], box["x"] = _run(experts, *_batch())

        thread = threading.Thread(target=run)
        thread.start()
        thread.join(30)
        out, x = box["out"], box["x"]
    else:
        out, x = _run(experts, *_batch())
    # after the input backward: no gradient on the DTensor parameters, one task per grouped GEMM, the input gradient and the output as before
    assert experts.gate_up_proj.grad is None and experts.down_proj.grad is None
    assert hooks == {"gate_up_proj": 0, "down_proj": 0}
    assert store.pushed == 2 and store.ran == 0
    assert torch.equal(out, ref_out) and torch.equal(x.grad, ref_x.grad)
    with pytest.raises(RuntimeError, match="2 task"):
        store.assert_empty("REDUCE_GRAD")
    entries = store.take()
    aliases = [task.params[0] for task, _ in entries]
    store.assert_empty("REDUCE_GRAD")
    with pytest.raises(RuntimeError, match=r"2 taken but not run \(pushed 2, run 0, discarded 0\)"):
        store.assert_all_run("REDUCE_GRAD")
    store.run(entries)
    store.assert_all_run("REDUCE_GRAD")
    for name in ("gate_up_proj", "down_proj"):
        grad, want = getattr(experts, name).grad, getattr(reference, name).grad
        assert type(grad) is type(want) and grad.placements == want.placements and grad.shape == want.shape
        assert torch.equal(grad.to_local(), want.to_local()), name
        # the cast back to the parameter's dtype ran (ToCopy), as in the immediate path
        assert grad.to_local().dtype == torch.float32
    fired_once = {"gate_up_proj": 1, "down_proj": 1}
    assert hooks == fired_once, "the parameter's post-accumulate hook fires once, from the executor"
    assert all(alias.grad is None for alias in aliases) and all(task.released for task, _ in entries)
    assert store.ran == 2 and store.discarded == 0


def test_a_second_micro_batch_accumulates_like_the_immediate_path(world_one):
    reference, experts = _experts(world_one), _experts(world_one)
    store = ws.attach_wgrad_store(experts, "stage 0")
    for seed in (1, 2):
        _run(reference, *_batch(seed))
        _run(experts, *_batch(seed))
        store.run(store.take())
    for name in ("gate_up_proj", "down_proj"):
        assert torch.equal(getattr(experts, name).grad.to_local(), getattr(reference, name).grad.to_local())
    assert store.pushed == store.ran == 4


def test_no_weight_gradient_is_asked_for_no_task_is_made(world_one):
    experts = _experts(world_one)
    store = ws.attach_wgrad_store(experts, "stage 0")
    x, weights, indices = _batch()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        experts(x, weights, indices)
    assert store.pushed == 0
    for param in experts.parameters():
        param.requires_grad_(False)
    x = x.clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = experts(x, weights, indices)
    out.float().sum().backward()
    assert store.pushed == 0 and x.grad is not None


# ---------------------------------------------------------------- the store's guards


class _Task:
    def __init__(self, label="t"):
        self.label, self.released, self.params = label, False, ()

    def compute(self):
        return (torch.zeros(1),)

    def release(self):
        self.released = True


def _edge(w=None):
    """The gradient edge of a weight (a new leaf unless one is given)."""
    w = torch.zeros(1, requires_grad=True) if w is None else w
    return torch.autograd.graph.get_gradient_edge(w)


def test_the_store_must_be_empty_where_a_lost_weight_gradient_would_go_unnoticed():
    store = ws.DeferredWgradStore("stage 3")
    store.assert_empty("REDUCE_GRAD")
    store.assert_all_run("REDUCE_GRAD")
    store.push(_Task("gemm a"), _edge())
    with pytest.raises(RuntimeError, match=r"stage 3.*1 task\(s\) not taken at REDUCE_GRAD.*gemm a"):
        store.assert_empty("REDUCE_GRAD")
    with pytest.raises(
        RuntimeError, match=r"stage 3.*at REDUCE_GRAD 1 task\(s\) not taken and 0 taken but not run"
    ):
        store.assert_all_run("REDUCE_GRAD")
    store.discard()
    store.assert_empty("the end of the schedule")
    store.assert_all_run("the end of the schedule")


def test_a_task_taken_for_a_w_action_that_never_runs_is_caught_by_the_count():
    """The store is empty (the stage took the tasks) but ``pushed != ran + discarded``: the weight gradient would be lost."""
    store = ws.DeferredWgradStore("stage 2")
    store.push(_Task(), _edge())
    store.push(_Task(), _edge())
    taken = store.take()
    store.assert_empty(
        "the next backward"
    )  # nothing left to take: the stage's check before a backward passes
    with pytest.raises(
        RuntimeError, match=r"0 task\(s\) not taken and 2 taken but not run \(pushed 2, run 0, discarded 0\)"
    ):
        store.assert_all_run("the end of the schedule")
    store.run(taken)
    store.assert_all_run("the end of the schedule")
    assert store.pushed == 2 and store.ran == 2 and store.discarded == 0
    assert store.checks == {"the next backward": 1, "the end of the schedule": 1}


def test_discard_releases_what_is_pending_the_taken_tasks_included():
    store = ws.DeferredWgradStore("s")
    taken_tasks, pending_tasks = [_Task(), _Task()], [_Task()]
    for task in taken_tasks:
        store.push(task, _edge())
    store.take()  # a W action that will not run (the step failed)
    for task in pending_tasks:
        store.push(task, _edge())
    store.discard()
    assert all(task.released for task in taken_tasks + pending_tasks) and not store.take()
    assert store.discarded == 3 and store.ran == 0
    store.assert_all_run("after the failure")


def test_a_task_that_fails_releases_the_whole_batch_and_feeds_nothing():
    class Boom(_Task):
        def compute(self):
            raise RuntimeError("boom")

    store = ws.DeferredWgradStore("s")
    w = torch.zeros(1, requires_grad=True)
    tasks = [Boom(), _Task()]
    for task in tasks:
        store.push(task, _edge(w))
    with pytest.raises(RuntimeError, match="boom"):
        store.run(store.take())
    assert all(task.released for task in tasks) and w.grad is None
    assert store.ran == 0 and store.discarded == 2, "a failed run counts its tasks as discarded"
    store.assert_all_run(
        "after the failure"
    )  # nothing is left waiting; the failure itself is what fails the step


def test_each_task_is_fed_and_released_before_the_next_one_computes():
    """The ``W`` step holds one task's operands and one gradient at a time: a task is computed, fed to its weight and released, then the
    next one computes (the immediate path consumes each layer's weight gradient before the earlier layer's backward).
    """
    log = []

    class Logged(_Task):
        def __init__(self, name):
            super().__init__(name)
            self.name = name

        def compute(self):
            log.append(("compute", self.name, [w.grad is not None for w in weights]))
            return (torch.ones(1),)

        def release(self):
            log.append(("release", self.name))
            super().release()

    weights = [torch.zeros(1, requires_grad=True) for _ in range(3)]
    store = ws.DeferredWgradStore("s")
    tasks = [Logged(f"t{i}") for i in range(3)]
    for task, w in zip(tasks, weights):
        store.push(task, _edge(w))
    store.run(store.take())
    assert [e[:2] for e in log] == [
        ("compute", "t0"),
        ("release", "t0"),
        ("compute", "t1"),
        ("release", "t1"),
        ("compute", "t2"),
        ("release", "t2"),
    ]
    # when a task computes, the weights of the tasks before it already have their gradient and the ones after it do not
    assert [e[2] for e in log if e[0] == "compute"] == [
        [False] * 3,
        [True, False, False],
        [True, True, False],
    ]
    assert all(torch.equal(w.grad, torch.ones(1)) for w in weights)
    assert store.ran == 3 and store.discarded == 0


def test_a_task_that_fails_late_keeps_the_gradients_fed_before_it_and_releases_the_rest():
    class Boom(_Task):
        def compute(self):
            raise RuntimeError("boom")

    store = ws.DeferredWgradStore("s")
    first, second = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    tasks = [_Task(), Boom(), _Task()]
    for task, w in zip(tasks, (first, second, second)):
        store.push(task, _edge(w))
    with pytest.raises(RuntimeError, match="boom"):
        store.run(store.take())
    assert all(task.released for task in tasks)
    assert (
        first.grad is not None and second.grad is None
    )  # the fed gradient stays, nothing after the failure is computed
    assert store.ran == 1 and store.discarded == 2
    store.assert_all_run("after the failure")


def test_a_weight_that_needs_no_gradient_has_its_task_released_and_not_computed():
    class _NoCompute(_Task):
        def compute(self):
            raise AssertionError("compute() of a task for a weight that needs no gradient")

    store = ws.DeferredWgradStore("s")
    frozen = torch.zeros(1)
    target = store.target(frozen)
    task = _NoCompute()
    target.push(task)
    store.run(store.take())
    assert task.released and store.pushed == 1 and store.ran == 1
    store.assert_all_run("REDUCE_GRAD")


def test_the_store_holds_the_gradient_edge_and_not_the_cast_copy_of_the_weight():
    """The store (its target) keeps the gradient edge of the weight, not the weight tensor: the bf16 cast of a leaf is freed once the caller
    drops it, and the edge still leads the gradient to the leaf through the cast. (Turbo's real task keeps its alias; this stand-in task
    has no ``params``, so what this test shows is what the store itself holds.)"""
    leaf = torch.zeros(3, requires_grad=True)
    cast = leaf.to(torch.bfloat16)
    ref = weakref.ref(cast)
    store = ws.DeferredWgradStore("s")
    target = store.target(cast)
    del cast
    gc.collect()
    assert ref() is None, "the store (its target) keeps the cast copy alive"
    task = _Task()
    task.compute = lambda: (torch.ones(3, dtype=torch.bfloat16),)
    target.push(task)
    store.run(store.take())
    assert (
        leaf.grad is not None and leaf.grad.dtype == torch.float32 and torch.equal(leaf.grad, torch.ones(3))
    )


def test_build_dw_takes_the_tasks_at_once_and_runs_them_later(world_one):
    experts = _experts(world_one)
    store = ws.attach_wgrad_store(experts, "stage 0")
    _run(experts, *_batch())
    runner = store.build_dw()  # torch calls it right after the backward
    store.assert_empty("the next backward")  # taken: the next micro-batch's backward finds an empty store
    with pytest.raises(RuntimeError, match="2 taken but not run"):
        store.assert_all_run("REDUCE_GRAD")  # but they have not run: the gradient reduction must not start
    assert experts.gate_up_proj.grad is None
    runner()
    assert experts.gate_up_proj.grad is not None and store.ran == 2
    store.assert_all_run("REDUCE_GRAD")


def test_the_stage_checks_the_store_before_a_backward_and_at_reduce_grad(monkeypatch):
    from torch.distributed.pipelining import PipelineStage

    stage_cls = ws.wgrad_stage_class()
    assert ws.wgrad_stage_class() is stage_cls
    stage = stage_cls.__new__(stage_cls)  # no pipeline: the guards only
    stage.wgrad_store = ws.DeferredWgradStore("stage 1")
    stage.submod = torch.nn.Linear(1, 1)
    stage.perform_reduce_grad(1)
    stage.wgrad_store.push(_Task(), _edge())
    with pytest.raises(RuntimeError, match="REDUCE_GRAD"):
        stage.perform_reduce_grad(1)
    with pytest.raises(RuntimeError, match="REDUCE_GRAD"):  # the FSDP stage's REDUCE_GRAD action
        stage.start_gradient_reduction()
    with pytest.raises(RuntimeError, match="start of the backward of micro-batch 3"):
        stage.backward_one_chunk(3)
    # one check per action: ``perform_reduce_grad`` that reaches ``start_gradient_reduction`` (older torch) counts once
    reduced = []
    monkeypatch.setattr(
        PipelineStage, "start_gradient_reduction", lambda self: reduced.append(1), raising=False
    )
    monkeypatch.setattr(
        PipelineStage,
        "perform_reduce_grad",
        lambda self, scale: self.start_gradient_reduction(),
        raising=False,
    )
    stage.wgrad_store.take()  # taken for a W action that has not run: the reduction must not start either
    with pytest.raises(RuntimeError, match="1 taken but not run"):
        stage.perform_reduce_grad(1)
    with pytest.raises(RuntimeError, match="1 taken but not run"):
        stage.start_gradient_reduction()
    stage.wgrad_store.discard()
    before = stage.wgrad_store.checks.get("REDUCE_GRAD", 0)
    stage.perform_reduce_grad(1)
    stage.start_gradient_reduction()
    assert reduced == [1, 1] and stage.wgrad_store.checks["REDUCE_GRAD"] == before + 2


def test_the_store_is_set_on_the_grouped_experts_only(world_one):
    grouped, loop = _experts(world_one), tc.TokenChoiceExperts(E, H, INTER, backend="loop")
    holder = torch.nn.ModuleList([grouped, loop])
    store = ws.attach_wgrad_store(holder, "stage 0")
    assert grouped.wgrad_store is store and loop.wgrad_store is None


def test_a_module_converted_in_place_has_no_store_until_one_is_attached():
    """The nucleus conversion turns an experts module into ``TokenChoiceExperts`` by assigning ``__class__``, without ``__init__``: the
    attribute the forward reads must not depend on the constructor."""
    converted = torch.nn.Module()
    converted.__class__ = tc.TokenChoiceExperts
    assert converted.wgrad_store is None
    converted.backend = "grouped_mm"
    store = ws.attach_wgrad_store(torch.nn.ModuleList([converted]), "stage 0")
    assert converted.wgrad_store is store
