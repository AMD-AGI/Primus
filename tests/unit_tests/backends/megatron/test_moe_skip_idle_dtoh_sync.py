###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""megatron.moe_alltoall_skip_idle_dtoh_sync on CPU: MoEAlltoAllTokenDispatcher's D2H event wait is skipped only
for a dispatch whose D2H point copied nothing to the host, on top of Megatron's own
``_maybe_dtoh_and_synchronize`` and of the one Primus installs for PrimusTurbo grouped GEMM (tokens_per_expert kept
on the device). Device tensors are stand-ins (``is_cuda``); streams and events are recorders."""

import contextlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from primus.core.config.yaml_loader import parse_yaml
from primus.core.patches import run_patches
from primus.core.patches.patch_registry import PatchRegistry

td = pytest.importorskip("megatron.core.transformer.moe.token_dispatcher")

_ROOT = Path(__file__).resolve().parents[4]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


skip = _load(
    "skip_idle_dtoh_under_test",
    "primus/backends/megatron/patches/moe_patches/moe_skip_idle_dtoh_sync_patches.py",
)
CLS = td.MoEAlltoAllTokenDispatcher
UPSTREAM = CLS._maybe_dtoh_and_synchronize  # Megatron's (no Primus patch has run in this process)
POINTS = ("before_permutation_1", "before_ep_alltoall", "before_permutation_2", "before_finish")


class Dev:
    """A device tensor stand-in."""

    is_cuda = True

    def __init__(self, tag):
        self.tag = tag


class Host:
    """A host copy (CPU tensor) of a device tensor."""

    is_cuda = False

    def __init__(self, src):
        self.src = src


def fake_move(tensor, as_numpy=False, record_stream=False):
    return Host(tensor) if getattr(tensor, "is_cuda", False) is True else tensor


class Event:
    def __init__(self):
        self.waits = 0

    def synchronize(self):
        self.waits += 1


class Stream:
    def __init__(self):
        self.event = Event()

    def wait_stream(self, other):
        pass

    def record_event(self):
        return self.event


@pytest.fixture(autouse=True)
def cpu_cuda(monkeypatch):
    main = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(td, "maybe_move_tensor_to_cpu", fake_move)
    # every test starts from Megatron's method; the Primus patches below replace it on the class
    monkeypatch.setattr(CLS, "_maybe_dtoh_and_synchronize", UPSTREAM)


@pytest.fixture
def primus_dtoh(monkeypatch):
    """The method megatron.moe_alltoall_dtoh_turbo_grouped_gemm installs (the run uses moe_patches' copy)."""
    mod = _load(
        "dtoh_turbo_under_test", "primus/backends/megatron/patches/moe_patches/moe_alltoall_dtoh_patches.py"
    )
    mod.patch_moe_alltoall_dtoh(SimpleNamespace())
    method = CLS._maybe_dtoh_and_synchronize
    assert method is not UPSTREAM
    return method


def dispatcher(*, ep_tp=False, permute_fusion=True, dropping=False, drop_and_pad=False, local_experts=32):
    d = object.__new__(CLS)
    d.drop_and_pad = drop_and_pad
    d.cuda_dtoh_point = "before_permutation_1"
    d.cuda_dtoh_stream = Stream()
    d.num_local_experts = local_experts
    d.config = SimpleNamespace(moe_permute_fusion=permute_fusion)
    d.input_splits = Dev("input_splits") if ep_tp else None
    d.output_splits = Dev("output_splits") if ep_tp else None
    d.output_splits_tp = Dev("output_splits_tp") if ep_tp else None
    d.num_out_tokens = Dev("num_out_tokens") if dropping else 8192 * 8
    d.num_global_tokens_per_local_expert = Dev("ngtple")
    d.routing_map = Dev("routing_map")  # device state the D2H point never copies
    # Megatron's preprocess: the earliest point that needs host values
    if dropping:
        d.cuda_sync_point = "before_permutation_1"
    elif ep_tp:
        d.cuda_sync_point = "before_ep_alltoall"
    elif local_experts > 1 and not permute_fusion:
        d.cuda_sync_point = "before_permutation_2"
    else:
        d.cuda_sync_point = "before_finish"
    return d


def run_dispatch(d, method):
    """The four calls of one dispatch (dispatch_preprocess, token_dispatch, dispatch_postprocess x2)."""
    tpe = Dev("tokens_per_expert")
    for p in POINTS:
        tpe = method(d, p, tpe)
    return tpe, d.cuda_dtoh_stream.event.waits


def _desc(x):
    if isinstance(x, Dev):
        return ("dev", x.tag)
    if isinstance(x, Host):
        return ("host", _desc(x.src))
    return x


STATE = (
    "input_splits",
    "output_splits",
    "output_splits_tp",
    "num_out_tokens",
    "num_global_tokens_per_local_expert",
)


def state(d):
    return {a: _desc(getattr(d, a)) for a in STATE}


def _ctx(**args):
    return SimpleNamespace(extra={"module_config": SimpleNamespace(params=SimpleNamespace(**args))})


def test_yaml_flag_default_off():
    assert skip._enabled(_ctx()) is False
    assert skip._enabled(_ctx(moe_skip_idle_dtoh_sync=False)) is False
    assert skip._enabled(_ctx(moe_skip_idle_dtoh_sync=True)) is True


def test_ep1_turbo_grouped_gemm_skips_the_wait(primus_dtoh):
    """EP = TP = 1, dropless, fused permute, tokens_per_expert on the device: no copies, no wait."""
    base, wrapped = dispatcher(), dispatcher()
    tpe0, waits0 = run_dispatch(base, primus_dtoh)
    tpe1, waits1 = run_dispatch(wrapped, skip.wrap_maybe_dtoh_and_synchronize(primus_dtoh))
    assert waits0 == 1 and waits1 == 0
    assert isinstance(tpe1, Dev) and tpe1.tag == tpe0.tag == "tokens_per_expert"
    assert state(base) == state(wrapped)


def test_megatron_copy_of_tokens_per_expert_keeps_the_wait():
    """Without the Primus D2H patch tokens_per_expert goes to the host: the wait must stay."""
    tpe, waits = run_dispatch(dispatcher(), skip.wrap_maybe_dtoh_and_synchronize(UPSTREAM))
    assert waits == 1 and isinstance(tpe, Host)


@pytest.mark.parametrize(
    "kw,point",
    [
        (dict(ep_tp=True), "before_ep_alltoall"),  # input / output splits to the host
        (dict(permute_fusion=False), "before_permutation_2"),  # unfused sort_chunks needs the host counts
        (dict(dropping=True), "before_permutation_1"),  # token dropping: num_out_tokens to the host
    ],
)
def test_host_copies_keep_the_wait(primus_dtoh, kw, point):
    base, wrapped = dispatcher(**kw), dispatcher(**kw)
    assert base.cuda_sync_point == point
    tpe0, waits0 = run_dispatch(base, primus_dtoh)
    tpe1, waits1 = run_dispatch(wrapped, skip.wrap_maybe_dtoh_and_synchronize(primus_dtoh))
    assert waits0 == waits1 == 1
    assert _desc(tpe0) == _desc(tpe1)
    assert state(base) == state(wrapped)
    assert any(isinstance(v, tuple) and v[0] == "host" for v in state(wrapped).values())


@pytest.mark.parametrize("kw", [dict(ep_tp=True), dict(permute_fusion=False), dict(dropping=True)])
@pytest.mark.parametrize("impl", ["megatron", "primus"])
def test_every_copy_of_both_d2h_methods_is_seen(request, impl, kw):
    """The detection reads what the D2H point leaves on the dispatcher: a method that copies in another way
    (in place, into a container) fails here."""
    method = UPSTREAM if impl == "megatron" else request.getfixturevalue("primus_dtoh")
    d = dispatcher(**kw)
    before = skip.snapshot(d)
    method(d, d.cuda_dtoh_point, None)  # no tokens_per_expert: the attributes alone show the copy
    assert skip.copied_to_host(before, vars(d))


def _copying(copy):
    """A D2H point that copies in another way than today's Megatron, then records the event."""

    def method(self, point, tokens_per_expert=None):
        if point == self.cuda_dtoh_point:
            copy(self)
            self.d2h_event = self.cuda_dtoh_stream.record_event()
        if point == self.cuda_sync_point:
            self.d2h_event.synchronize()
        return tokens_per_expert

    return method


@pytest.mark.parametrize(
    "copy",
    [
        lambda d: setattr(d, "routing_map", Host(d.routing_map)),
        lambda d: setattr(d, "expert_offsets_cpu", np.zeros(4, dtype=np.int64)),
        lambda d: setattr(d, "splits_host", [torch.zeros(4)]),
        lambda d: d.host_buf.copy_(torch.ones(4)),
        lambda d: d.host_buf.__setitem__(0, 42),
    ],
    ids=[
        "host-copy-of-a-device-attribute",
        "new-numpy-array",
        "new-list",
        "copy-into-a-buffer",
        "one-element",
    ],
)
def test_any_trace_of_a_copy_keeps_the_wait(copy):
    """Detection is over every dispatcher attribute, not a list of today's names, and sees a write into a
    preallocated host tensor."""
    d = dispatcher()
    d.host_buf = torch.zeros(4)
    _, waits = run_dispatch(d, skip.wrap_maybe_dtoh_and_synchronize(_copying(copy)))
    assert waits == 1


def test_copied_to_host_rules():
    d = SimpleNamespace(a=Dev("x"), n=3, host=torch.zeros(2), d2h_event=object())
    before = skip.snapshot(d)
    d.d2h_event = object()
    assert not skip.copied_to_host(before, vars(d))  # only the recorded event changed
    for change in (dict(a=Dev("y")), dict(a=7), dict(n=4), dict(m=None)):  # rebound or new: anything counts
        assert skip.copied_to_host(before, {**vars(d), **change})
    d.host[0] = 42
    assert skip.copied_to_host(before, vars(d))  # a tensor written in place


def test_drop_and_pad_passes_through(primus_dtoh):
    d = dispatcher(drop_and_pad=True)
    _, waits = run_dispatch(d, skip.wrap_maybe_dtoh_and_synchronize(primus_dtoh))
    assert waits == 0 and not hasattr(d, "_primus_dtoh_host_copies")


def test_flag_is_per_dispatch(primus_dtoh):
    """A dispatch that copies waits even if the previous one did not, and the other way round."""
    method = skip.wrap_maybe_dtoh_and_synchronize(primus_dtoh)
    d = dispatcher()
    assert run_dispatch(d, method)[1] == 0
    d.num_global_tokens_per_local_expert = Dev("ngtple")
    d.config.moe_permute_fusion = False  # this dispatch copies the per-expert counts
    assert run_dispatch(d, method)[1] == 1
    d.config.moe_permute_fusion = True
    d.cuda_dtoh_stream = Stream()
    assert run_dispatch(d, method)[1] == 0


def test_copies_keep_the_wait_until_a_sync_point_has_waited(primus_dtoh):
    """Two dispatches interleaved on one dispatcher: the copies of the first D2H point are not forgotten when
    the second one copies nothing."""
    method = skip.wrap_maybe_dtoh_and_synchronize(primus_dtoh)
    d, tpe = dispatcher(), Dev("tokens_per_expert")
    d.config.moe_permute_fusion = False  # this D2H point copies the per-expert counts
    method(d, d.cuda_dtoh_point, tpe)
    d.config.moe_permute_fusion = True  # ... and this one nothing
    method(d, d.cuda_dtoh_point, tpe)
    method(d, d.cuda_sync_point, tpe)
    assert d.cuda_dtoh_stream.event.waits == 1


def test_sync_point_without_a_dtoh_record_waits(primus_dtoh):
    """No verdict (a sync point reached without the D2H point before it, also right after a skipped wait):
    Megatron's behaviour."""
    method = skip.wrap_maybe_dtoh_and_synchronize(primus_dtoh)
    d = dispatcher()
    d.d2h_event = d.cuda_dtoh_stream.record_event()
    method(d, "before_finish", Dev("t"))
    assert d.cuda_dtoh_stream.event.waits == 1
    assert run_dispatch(d, method)[1] == 1  # an idle dispatch: its wait is skipped ...
    method(d, "before_finish", Dev("t"))  # ... and its verdict is used up
    assert d.cuda_dtoh_stream.event.waits == 2


def test_patch_wraps_the_installed_method_once(primus_dtoh):
    skip.patch_moe_skip_idle_dtoh_sync(SimpleNamespace())
    m = CLS._maybe_dtoh_and_synchronize
    assert m._primus_skip_idle_dtoh_sync and m.__wrapped__ is primus_dtoh
    assert skip.wrap_maybe_dtoh_and_synchronize(m) is m
    d = dispatcher()
    _, waits = run_dispatch(d, CLS._maybe_dtoh_and_synchronize)
    assert waits == 0 and m.skipped == 1


def test_inert_with_the_shipped_defaults(monkeypatch):
    """The pretrain module's shipped defaults: the flag is off, the condition is false without importing
    Primus-Turbo, and run_patches leaves the dispatcher's method alone."""
    importlib.import_module("primus.backends.megatron.patches")  # registers every Megatron patch
    params = SimpleNamespace(**parse_yaml(str(_ROOT / "primus/configs/modules/megatron/pre_trainer.yaml")))
    assert params.moe_skip_idle_dtoh_sync is False
    monkeypatch.setitem(sys.modules, "primus_turbo", None)  # any import of it raises
    extra = {"module_config": SimpleNamespace(params=params)}
    assert PatchRegistry.get(skip._PATCH_KEY).condition(SimpleNamespace(extra=extra)) is False
    before = CLS._maybe_dtoh_and_synchronize
    applied = run_patches(
        backend="megatron",
        phase="before_train",
        extra=extra,
        enabled_ids=[skip._PATCH_KEY],
        stop_on_error=True,
    )
    assert applied == 0 and CLS._maybe_dtoh_and_synchronize is before
