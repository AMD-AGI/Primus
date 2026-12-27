###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The asynchronous expert-parallel all-to-alls of the threaded DualPipeV overlap (``pp_overlap``, ``ep``, ``ep_token_choice``), single
process, with a stand-in for ``dist.all_to_all_single`` (a world of one: the output is the input) so that the order of the calls is
observable:

* with the coordinator off (not installed, or a call that no hook follows) the all-to-alls are the plain synchronous calls, with
  exactly the arguments the loop and slice backends use and no ``async_op``;
* with the coordinator installed the dispatch and the combine, in the forward and in the backward, are issued with ``async_op=True`` and
  the thread waits for each one right after the **next** hook point, never before it and never later;
* a tensor that is read before its wait is read as poison (the deferred completion of ``dpv_worker._DeferredWork``);
* the worker's send-payload check (``dpv_worker._Instrument``) is skipped on a torch without ``_PendingSendTracker`` and fails, not skips, on a torch 2.15 or later that has lost it;
* a step that ends with a collective in flight fails; a collective is waited for by the thread that issued it;
* the count read waits for the count exchange alone (the order of the stream calls of the accelerator branch, with a stand-in module);
* every overlapped collective is issued on a stream of its own that waits for the event recorded before the hook's barrier and for
  nothing else, with its copy and its output buffer made there (the order of the calls, with the same stand-in module);
* the stale in-flight state a failed step leaves on a thread that outlives it is dropped at the next step, and the sync-free token count
  equals ``torch.bincount``.

What only a GPU can show (that the collective runs on the process group's stream, that the waits are stream waits, that the compute and
the collective really overlap, the issue and side streams, and the allocator's behaviour) is in the pipeline-parallel guide.
"""

import contextlib
import threading

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    pp_overlap as po,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    dpv_worker,
)

GROUP = object()  # the stand-in's group argument: only the stand-in sees it


class _Work:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def wait(self, *args, **kwargs):
        self.events.append(("wait", self.name))
        return True


class _Exchange:
    """A world-of-one ``all_to_all_single``: records the call (positional arguments' shapes and the keywords) and copies the input into
    the output. ``lazy`` completes an asynchronous call only at its ``wait()`` (poison before)."""

    def __init__(self, lazy=False):
        self.events, self.calls, self.lazy = [], [], lazy

    def __call__(self, output, input, *args, **kwargs):
        self.calls.append((tuple(input.shape), tuple(output.shape), args, dict(kwargs)))
        self.events.append(("issue", tuple(input.shape)))
        async_op = kwargs.get("async_op", False)
        if not async_op:
            output.copy_(input.reshape(output.shape))
            return None
        if self.lazy:
            stage = torch.empty_like(output)
            stage.copy_(input.reshape(output.shape))
            return _Deferred(self.events, output, stage)
        output.copy_(input.reshape(output.shape))
        return _Work(self.events, tuple(input.shape))


class _Deferred(dpv_worker._DeferredWork):
    def __init__(self, events, output, stage):
        super().__init__(output, stage)
        self.events = events

    def wait(self, *args, **kwargs):
        self.events.append(("wait", tuple(self.stage.shape)))
        return super().wait()


@contextlib.contextmanager
def _traced_hooks(events):
    """The coordinator's two hook methods record ``("hook", name)`` when they return (the barrier has been passed)."""
    coord = po.COORDINATOR
    forward, backward = coord.forward_hook, coord.backward_hook

    def fwd(hook):
        forward(hook)
        events.append(("hook", hook))

    def bwd(hook):
        backward(hook)
        events.append(("hook", hook + "'"))

    coord.forward_hook, coord.backward_hook = fwd, bwd
    try:
        yield
    finally:
        coord.__dict__.pop("forward_hook", None)
        coord.__dict__.pop("backward_hook", None)


@pytest.fixture
def exchange(monkeypatch):
    stand_in = _Exchange()
    monkeypatch.setattr(dist, "all_to_all_single", stand_in)
    yield stand_in
    assert not po.COORDINATOR.installed and po.COORDINATOR._in_flight == 0


# ---------------------------------------------------------------- the default path is the synchronous one


def test_with_the_coordinator_off_the_calls_are_the_synchronous_calls(exchange):
    x = torch.arange(8.0).reshape(4, 2).requires_grad_()
    out = ep.all_to_all(x, GROUP, (4, 2), overlapped=True)
    out.sum().backward()
    splits = tc.split_all_to_all(x.detach(), GROUP, [4], [4], overlapped=True)
    counts = torch.tensor([1, 2, 3, 4])
    host = tc.exchange_counts(counts, GROUP, 2, overlapped=True)
    assert torch.equal(out, x) and torch.equal(splits, x)
    assert host[0] == [3, 7] and host[2] == [[1, 2], [3, 4]]
    forward, backward, split, count = exchange.calls
    assert forward[3] == {"group": GROUP} and backward[3] == {"group": GROUP}
    assert split[3] == {"output_split_sizes": [4], "input_split_sizes": [4], "group": GROUP}
    assert count[3] == {"group": GROUP}
    assert not po.COORDINATOR.pending() and po.COORDINATOR._in_flight == 0


def test_a_call_that_no_hook_follows_stays_synchronous_inside_a_threaded_step(exchange):
    """Only a call site that says ``overlapped=True`` (a hook follows) may be asynchronous: the default of the two functions is the
    synchronous exchange even while the coordinator is installed."""
    with po.COORDINATOR.install():
        out = ep.all_to_all(torch.ones(4, 2), GROUP, (4, 2))
        splits = tc.split_all_to_all(torch.ones(4, 2), GROUP, [4], [4])
        tc.exchange_counts(torch.tensor([1, 2, 3, 4]), GROUP, 2)
        assert not po.COORDINATOR.pending()
    assert all("async_op" not in call[3] for call in exchange.calls) and len(exchange.calls) == 3
    assert torch.equal(out, torch.ones(4, 2)) and torch.equal(splits, torch.ones(4, 2))


# ---------------------------------------------------------------- the coordinator: asynchronous, waited at the next hook


@pytest.mark.parametrize("flavour", ["equal", "split"])
def test_each_wait_comes_right_after_the_next_hook_in_the_forward_and_in_the_backward(exchange, flavour):
    """``A  [issue]  B  wait`` forward and ``B' [issue]  A' wait`` backward: one hook between a collective and its wait."""
    events = exchange.events
    x = torch.arange(8.0).reshape(4, 2).requires_grad_()

    def exchange_call(t):
        if flavour == "equal":
            return ep.all_to_all(t, GROUP, overlapped=True)
        return tc.split_all_to_all(t, GROUP, [4], [4], overlapped=True)

    with _traced_hooks(events), po.COORDINATOR.install():
        a = po.sync_hook(x, "A")
        b = exchange_call(a)
        c = po.sync_hook(b, "B")
        assert [e[0] for e in events] == ["hook", "issue", "hook", "wait"]
        events.append(("--", "backward"))
        c.sum().backward()
    assert events[4:] == [
        ("--", "backward"),
        ("hook", "B'"),
        ("issue", (4, 2)),
        ("hook", "A'"),
        ("wait", (4, 2)),
    ]
    assert [call[3]["async_op"] for call in exchange.calls] == [True, True]
    assert torch.equal(c, x) and torch.equal(x.grad, torch.ones(4, 2))


def test_a_tensor_read_before_its_wait_is_poison_and_after_it_is_the_result(monkeypatch):
    """The deferred completion that the CPU worker's ``thrz`` variant uses: the result is not in the buffer until the wait."""
    lazy = _Exchange(lazy=True)
    monkeypatch.setattr(dist, "all_to_all_single", lazy)
    x = torch.arange(8.0).reshape(4, 2)
    with po.COORDINATOR.install():
        early = ep.all_to_all(po.sync_hook(x, "A"), GROUP, overlapped=True)
        assert torch.isnan(early).all(), "the result must not be readable before the wait"
        late = po.sync_hook(early, "B")  # the hook's wait completes the exchange
        assert torch.equal(late, x) and not torch.isnan(early).any()
    ints = torch.tensor([[1, 2], [3, 4]])
    with po.COORDINATOR.install():
        got = tc.split_all_to_all(ints, GROUP, [2], [2], overlapped=True)
        assert (got == -7).all()
        po.COORDINATOR.wait_pending()
        assert torch.equal(got, ints)


def test_the_counts_exchange_returns_what_the_synchronous_one_does(monkeypatch):
    counts = torch.tensor([3, 0, 5, 2])
    monkeypatch.setattr(dist, "all_to_all_single", _Exchange())
    sync = tc.exchange_counts(counts, GROUP, 2)
    for lazy in (False, True):
        monkeypatch.setattr(dist, "all_to_all_single", _Exchange(lazy=lazy))
        with po.COORDINATOR.install():
            overlapped = tc.exchange_counts(counts, GROUP, 2, overlapped=True)
            assert (
                not po.COORDINATOR.pending()
            ), "the count read waits for its own exchange: nothing is left to a hook"
        assert overlapped[:3] == sync[:3] and torch.equal(overlapped[3], sync[3])


def test_a_step_that_ends_with_a_collective_in_flight_fails_and_leaves_no_state(exchange):
    with pytest.raises(RuntimeError, match="not waited for"):
        with po.COORDINATOR.install():
            ep.all_to_all(torch.ones(4, 2), GROUP, (4, 2), overlapped=True)
    assert not po.COORDINATOR.installed and not po.COORDINATOR.pending() and po.COORDINATOR._in_flight == 0
    with po.COORDINATOR.install():  # and the next step is clean
        pass


def test_a_failing_step_drops_what_is_in_flight(exchange):
    with pytest.raises(ZeroDivisionError):
        with po.COORDINATOR.install():
            ep.all_to_all(torch.ones(4, 2), GROUP, (4, 2), overlapped=True)
            1 / 0
    assert not po.COORDINATOR.installed and not po.COORDINATOR.pending() and po.COORDINATOR._in_flight == 0


def test_a_collective_is_waited_for_by_the_thread_that_issued_it():
    events = []
    issued, go = threading.Event(), threading.Event()

    def issuer():
        po.COORDINATOR.submit(_Work(events, "issuer"), torch.ones(1))
        issued.set()
        go.wait(10)
        po.COORDINATOR.wait_pending()

    thread = threading.Thread(target=issuer)
    thread.start()
    assert issued.wait(10)
    po.COORDINATOR.wait_pending()  # another thread's hook point: nothing of its own to wait for
    assert events == []
    go.set()
    thread.join(10)
    assert events == [("wait", "issuer")] and po.COORDINATOR._in_flight == 0


# ---------------------------------------------------------------- the count read waits for its own exchange


class _Stream:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def wait_event(self, event):
        self.events.append(("wait_event", self.name))


class _Event:
    def __init__(self, events):
        self.events = events

    def record(self, stream):
        self.events.append(("record_ready", stream.name))


class _Accelerator:
    """A stand-in for ``torch.cuda``: records the order of the stream calls (``events``) and the streams made (``made``)."""

    def __init__(self, events):
        self.events, self.made = events, []
        self.compute = _Stream(events, "compute")
        self.current = self.compute

    def Stream(self, device=None, priority=0):
        self.made.append((device, priority))
        return _Stream(self.events, f"s{len(self.made)}")

    def Event(self):
        return _Event(self.events)

    def current_stream(self, device=None):
        return self.current

    @contextlib.contextmanager
    def stream(self, s):
        self.events.append(("enter", s.name))
        saved, self.current = self.current, s
        yield
        self.current = saved
        self.events.append(("leave", s.name))


class _OpLog(TorchDispatchMode):
    """Records the copy (``clone``, what ``.contiguous()`` of a non-contiguous tensor runs) and the allocation (``empty``) ops that run
    while a stream other than the compute stream is current: the ones the issue stream must own."""

    def __init__(self, stand_in):
        super().__init__()
        self.stand_in = stand_in

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        if name in ("clone", "empty") and self.stand_in.current is not self.stand_in.compute:
            self.stand_in.events.append(("copy" if name == "clone" else "alloc",))
        return func(*args, **(kwargs or {}))


@pytest.fixture
def accelerator(monkeypatch):
    """The module-level seams point to a stand-in accelerator (the tensors stay on the CPU)."""
    events = []
    stand_in = _Accelerator(events)
    monkeypatch.setattr(po, "_accelerator", lambda device: stand_in)
    monkeypatch.setattr(po, "_on_accelerator", lambda device: True)
    monkeypatch.setattr(po, "_record_stream", lambda t, stream: events.append(("record_stream", stream.name)))
    monkeypatch.setattr(po, "_OWN_STREAMS", {})
    return stand_in


def test_the_count_read_on_the_cpu_waits_then_reads():
    events = []

    def make():
        events.append(("make",))
        return torch.tensor([4, 5])

    assert po.read_after(_Work(events, "counts"), torch.device("cpu"), make) == [4, 5]
    assert events == [("wait", "counts"), ("make",)]


def test_the_count_read_on_an_accelerator_waits_for_its_own_exchange_on_a_side_stream(accelerator):
    """The call order only (the stand-in has no streams): the wait and the read are inside the side stream, the host reads there, and the
    thread's own stream waits for the exchange afterwards; one side stream per device is made once, a high-priority one (not a stream of
    torch's default-priority pool, which the process groups' streams come from)."""
    events = accelerator.events
    device = torch.device("cuda", 0)

    def make():
        events.append(("make",))
        return torch.tensor([7])

    for _ in (1, 2):
        events.clear()
        assert po.read_after(_Work(events, "counts"), device, make) == [7]
        assert events == [
            ("enter", "s1"),
            ("wait", "counts"),
            ("make",),
            ("leave", "s1"),
            ("wait", "counts"),
        ]
    assert accelerator.made == [(device, -1)], "one side stream per device, of high priority"


# ---------------------------------------------------------------- the issue stream: the order of the calls


def _issue_block(shape):
    """The calls of one overlapped collective's issue, in order: its own stream is entered, waits for the ready event, the copy (of a
    tensor that is not contiguous: the source's use is recorded on the issue stream first, the copy's on the compute stream, which
    reads it back through the wait), the output buffer (recorded on the compute stream) and the collective, then the stream is left.
    """
    return [
        ("enter", "s1"),
        ("wait_event", "s1"),
        ("record_stream", "s1"),
        ("copy",),
        ("record_stream", "compute"),
        ("alloc",),
        ("record_stream", "compute"),
        ("issue", shape),
        ("leave", "s1"),
    ]


@pytest.mark.parametrize("flavour", ["equal", "split"])
def test_an_overlapped_collective_is_issued_on_its_own_stream_after_the_ready_event_of_the_hook(
    accelerator, monkeypatch, flavour
):
    """``ready  A  [own stream: wait_event, copy, buffer, issue]  ready  B  wait`` in the forward and the same in the backward: the event
    is recorded on the compute stream before the barrier, never after it, and the collective, with its copy and its buffer, runs on the
    stream that waits for that event alone."""
    events = accelerator.events
    stand_in = _Exchange()
    stand_in.events = events
    monkeypatch.setattr(dist, "all_to_all_single", stand_in)
    base = torch.arange(8.0).reshape(2, 4).requires_grad_()
    x = base.t()  # not contiguous: the copy is a real op

    def exchange_call(t):
        if flavour == "equal":
            return ep.all_to_all(t, GROUP, overlapped=True)
        return tc.split_all_to_all(t, GROUP, [4], [4], overlapped=True)

    with _traced_hooks(events), po.COORDINATOR.install(), _OpLog(accelerator):
        a = po.sync_hook(x, "A")
        b = exchange_call(a)
        c = po.sync_hook(b, "B")
        events.append(("--", "backward"))
        c.sum().backward()
    assert events == (
        [("record_ready", "compute"), ("hook", "A")]
        + _issue_block((4, 2))
        + [("record_ready", "compute"), ("hook", "B"), ("wait", (4, 2)), ("--", "backward")]
        + [("record_ready", "compute"), ("hook", "B'")]
        + _issue_block((4, 2))
        + [("record_ready", "compute"), ("hook", "A'"), ("wait", (4, 2))]
    ), events
    priorities = [priority for _, priority in accelerator.made]
    assert priorities == [-1], "one issue stream, made once, of high priority"
    assert torch.equal(c, x) and torch.equal(base.grad, torch.ones(2, 4))


def test_a_contiguous_input_is_passed_to_the_collective_as_it_is(accelerator, monkeypatch):
    """No copy and no stream record for the input (c10d keeps it until the wait); the output buffer is recorded on the compute stream."""
    events = accelerator.events
    stand_in = _Exchange()
    stand_in.events = events
    monkeypatch.setattr(dist, "all_to_all_single", stand_in)
    x = torch.arange(8.0).reshape(2, 4)
    with _traced_hooks(events), po.COORDINATOR.install(), _OpLog(accelerator):
        a = po.sync_hook(x, "A")
        events.append(("--", "issue"))
        b = ep.all_to_all(a, GROUP, overlapped=True)
        po.sync_hook(b, "B")
    start = events.index(("--", "issue"))
    issued = events[start : events.index(("hook", "B"))]
    assert ("copy",) not in issued and ("record_stream", "s1") not in issued, issued
    assert issued[1:] == [
        ("enter", "s1"),
        ("wait_event", "s1"),
        ("alloc",),
        ("record_stream", "compute"),
        ("issue", (2, 4)),
        ("leave", "s1"),
        ("record_ready", "compute"),
    ], issued


def test_the_counts_exchange_is_issued_on_the_issue_stream_and_read_on_the_side_stream(
    accelerator, monkeypatch
):
    events = accelerator.events
    stand_in = _Exchange()
    stand_in.events = events
    monkeypatch.setattr(dist, "all_to_all_single", stand_in)
    counts = torch.tensor([3, 0, 5, 2])
    with _traced_hooks(events), po.COORDINATOR.install(), _OpLog(accelerator):
        po.sync_hook(counts.float(), "A")
        events.append(("--", "counts"))
        send, recv, matrix, local = tc.exchange_counts(counts, GROUP, 2, overlapped=True)
    assert events == [
        ("record_ready", "compute"),
        ("hook", "A"),
        ("--", "counts"),
        ("enter", "s1"),
        ("wait_event", "s1"),
        ("alloc",),
        ("record_stream", "compute"),
        ("issue", (4,)),
        ("leave", "s1"),
        ("enter", "s2"),  # the host read: a second stream, the side stream
        ("wait", (4,)),
        ("leave", "s2"),
        ("wait", (4,)),
    ], events
    assert [priority for _, priority in accelerator.made] == [-1, -1]
    assert send == [3, 7] and matrix == [[3, 0], [5, 2]] and torch.equal(local, torch.tensor([8, 2]))


def test_a_thread_that_has_passed_no_hook_point_records_its_ready_event_at_the_issue(
    accelerator, monkeypatch
):
    """The fallback (correct, and as serial as the compute stream): no hook point has recorded an event on this thread yet."""
    events = accelerator.events
    stand_in = _Exchange()
    stand_in.events = events
    monkeypatch.setattr(dist, "all_to_all_single", stand_in)
    seen = {}

    with po.COORDINATOR.install():
        seen["ready_before"] = po.COORDINATOR._state().ready
        ep.all_to_all(torch.ones(4, 2), GROUP, (4, 2), overlapped=True)
        po.COORDINATOR.wait_pending()
    assert seen["ready_before"] is None
    assert events[:3] == [("record_ready", "compute"), ("enter", "s1"), ("wait_event", "s1")]


def test_the_ready_event_is_each_threads_own(accelerator):
    events = accelerator.events
    done = threading.Event()
    other = {}

    def passer():
        po.COORDINATOR.mark_ready(torch.device("cpu"))
        other["ready"] = po.COORDINATOR._state().ready
        done.set()

    thread = threading.Thread(target=passer)
    thread.start()
    assert done.wait(10)
    thread.join(10)
    assert other["ready"] is not None and po.COORDINATOR._state().ready is None
    assert events == [("record_ready", "compute")]
    po.COORDINATOR._drop_state()


# ---------------------------------------------------------------- stale state, sync-free counts, no test seam in the coordinator


def test_the_in_flight_state_a_failed_step_left_on_a_surviving_thread_is_dropped_at_the_next_step():
    """An autograd device thread outlives the step; an entry a failed step left on it must not be waited for by the next one (and must
    not hide a collective that is genuinely not waited for)."""
    events = []
    issued, release, finished = threading.Event(), threading.Event(), threading.Event()

    def survivor():
        po.COORDINATOR.submit(_Work(events, "stale"), torch.ones(1))
        issued.set()
        release.wait(10)
        po.COORDINATOR.wait_pending()  # the next step's hook point on this thread
        finished.set()

    thread = threading.Thread(target=survivor)
    thread.start()
    assert issued.wait(10) and po.COORDINATOR._in_flight == 1
    with po.COORDINATOR.install():  # the step starts: the stale entry is dropped, not waited for
        assert po.COORDINATOR._in_flight == 0
        release.set()
        assert finished.wait(10)
        assert events == [], "the stale collective was not waited for by the new step"
        assert po.COORDINATOR._in_flight == 0, "and the count did not go below zero"
        po.COORDINATOR.submit(_Work(events, "genuine"), torch.ones(1))
        po.COORDINATOR.wait_pending()  # a genuine one is counted and waited for
        assert events == [("wait", "genuine")] and po.COORDINATOR._in_flight == 0
    thread.join(10)
    with po.COORDINATOR.install():
        pass
    assert all(t.is_alive() for t, _ in po.COORDINATOR._states)


def test_the_coordinator_has_no_test_only_delay_seam():
    assert not hasattr(po.COORDINATOR, "perturb") and not hasattr(po.COORDINATOR, "_note")


@pytest.mark.parametrize("minlength", [4, 8])
def test_the_sync_free_expert_count_equals_bincount_and_does_not_call_it(monkeypatch, minlength):
    index = torch.tensor([3, 1, 3, 0, 3, 1, 1, 3, 0, 3])
    expected = torch.bincount(index, minlength=minlength)
    # not installed: bincount itself
    assert torch.equal(tc._token_counts(index, minlength=minlength), expected)
    calls = []
    real = torch.bincount
    monkeypatch.setattr(torch, "bincount", lambda *a, **k: calls.append(1) or real(*a, **k))
    with po.COORDINATOR.install():
        got = tc._token_counts(index, minlength=minlength)
        also = tc._token_counts(index.to(torch.int32), minlength=minlength)
    assert not calls, "bincount (a host read of the maximum) is not called under the coordinator"
    assert got.dtype == expected.dtype and torch.equal(got, expected) and torch.equal(also, expected)
    assert got.shape == (minlength,)


@pytest.mark.parametrize(
    "version, expect_failure",
    [("2.14.1", False), ("2.15.0", True), ("2.15.0a0+rocm10.3.0rc0", True), ("2.16.0", True)],
)
def test_the_payload_check_is_skipped_on_a_torch_without_the_send_tracker_and_fails_on_one_that_has_it(
    monkeypatch, version, expect_failure
):
    """torch 2.15 introduced ``_PendingSendTracker``: a worker that skipped its payload check there because it could not
    find the tracker would pass for nothing."""
    import torch.distributed.pipelining.schedules as sched

    monkeypatch.delattr(sched, "_PendingSendTracker", raising=False)
    monkeypatch.setattr(torch, "__version__", version)
    if expect_failure:
        profiler_name = sched._get_profiler_function_name
        with pytest.raises(RuntimeError, match="_PendingSendTracker"):
            dpv_worker._Instrument().__enter__()
        assert sched._get_profiler_function_name is profiler_name  # nothing was patched before the refusal
    else:
        with dpv_worker._Instrument() as instrument:
            assert instrument.payload_writes == []  # entered: the check is not part of this torch's run
