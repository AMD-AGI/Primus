###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The step's first pass of the grouped hook accumulate replaces ``main_grad`` (grad_accum_first_write)."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from primus.backends.megatron.core.fusions import bitwise_check  # noqa: E402
from primus.backends.megatron.core.fusions import grad_first_write as gfw  # noqa: E402
from primus.backends.megatron.core.fusions import (  # noqa: E402
    grouped_grad_accum as gga,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")

N = 5000


class _Ownership:
    """What grad_first_write uses of primus_turbo's grad_ownership, for one running step."""

    def __init__(self):
        self.written = {}

    def first_write_due(self, main):
        return gfw._key(main) not in self.written

    def record_overwrite(self, main, first_write=False):
        self.written[gfw._key(main)] = first_write


@pytest.fixture
def ownership(monkeypatch):
    own = _Ownership()
    monkeypatch.setattr(gfw, "_ownership", own)
    monkeypatch.setattr(gfw, "_left", set())
    monkeypatch.setattr(gfw, "_added", set())
    monkeypatch.setattr(gga, "FIRST_WRITE_MIN", 1024)
    monkeypatch.setattr(bitwise_check, "_results", {})
    return own


def _bits(t):
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _grads(k, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    grads = [torch.randn(N, device="cuda", generator=gen).bfloat16() for _ in range(k)]
    grads[0][::7] = -0.0
    return grads


def _stale(main_dtype):
    return torch.full((N,), float("nan"), device="cuda", dtype=main_dtype)  # an uncleared, poisoned slice


def _add_loop(main_dtype, grads):
    want = torch.zeros(N, device="cuda", dtype=main_dtype)
    for g in grads:
        want.add_(g)
    return want


@pytest.mark.parametrize("main_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [1, 2, 8])
def test_first_pass_kernel_is_bitwise_the_add_loop_on_a_cleared_buffer(require_bitwise, k, main_dtype):
    bitwise_check._results.pop(("grouped_grad_accum_first_write", (k, str(main_dtype))), None)
    require_bitwise(gga._checked(k, main_dtype, "cuda", first=True), f"first write k={k} {main_dtype}")


@pytest.mark.parametrize("main_dtype", [torch.float32, torch.bfloat16])
def test_first_pass_replaces_and_later_passes_add(require_bitwise, ownership, main_dtype):
    grads = _grads(3)
    main = _stale(main_dtype)
    gga.accumulate_(main, grads[:2])
    assert ownership.written == {gfw._key(main): True}  # a first-write producer: left uncleared next step
    gga.accumulate_(main, grads[2:])
    require_bitwise(torch.equal(_bits(main), _bits(_add_loop(main_dtype, grads))), "first write, then add")


def test_a_pass_that_is_not_due_adds(monkeypatch, ownership):
    grads = _grads(2)
    small = torch.ones(512, device="cuda")  # below FIRST_WRITE_MIN
    gga.accumulate_(small, [g[:512] for g in grads])
    added = torch.ones(N, device="cuda")
    gfw.note_added(added)  # another writer's addition is already in
    gga.accumulate_(added, grads)
    off = torch.ones(N, device="cuda")
    monkeypatch.setattr(gfw, "_ownership", None)  # grad_accum_first_write off
    gga.accumulate_(off, grads)
    want = torch.ones(N, device="cuda").add_(grads[0]).add_(grads[1])
    assert torch.equal(small, want[:512]) and torch.equal(added, want) and torch.equal(off, want)
    assert ownership.written == {}


def test_a_failed_check_clears_a_left_slice_and_adds(monkeypatch, ownership):
    monkeypatch.setattr(bitwise_check, "same_bits", lambda a, b: False)  # no kernel passes its check
    grads = _grads(2)
    main = _stale(torch.float32)
    gfw.note_left([gfw._key(main)])
    gga.accumulate_(main, grads)
    assert torch.equal(_bits(main), _bits(_add_loop(torch.float32, grads)))
    assert ownership.written == {gfw._key(main): False}  # the framework clears it again from the next step on


def test_a_first_pass_that_only_adds_ends_the_first_write(ownership):
    main = torch.zeros(N)  # a cleared slice that no kernel takes (it is on the CPU): its first pass adds
    gga.accumulate_(main, [torch.ones(N).bfloat16()] * 2)
    assert torch.equal(main, torch.full((N,), 2.0)) and ownership.written == {}
    assert not gfw.due(main)  # a later pass of the step adds to this sum instead of replacing it


def test_clear_if_left_only_touches_a_left_slice_nothing_replaced(ownership):
    left, cleared, replaced = (_stale(torch.float32) for _ in range(3))
    gfw.note_left([gfw._key(left), gfw._key(replaced)])
    ownership.record_overwrite(replaced, first_write=True)
    for t in (left, cleared, replaced):
        gfw.clear_if_left(t)
    assert not left.any() and cleared.isnan().all() and replaced.isnan().all()
    gfw.start_step()
    assert not gfw._left and not gfw._added


def test_hook_reports_additions_it_does_not_make(ownership):
    from primus.backends.megatron.patches.grouped_grad_accum_patches import _other_write

    def param(grad_added, **more):
        p = SimpleNamespace(main_grad=_stale(torch.float32), grad_added_to_main_grad=grad_added, **more)
        gfw.note_left([gfw._key(p.main_grad)])
        return p

    megatron, fused, none, shared = param(False), param(True), param(False), param(True, zero_out_wgrad=True)
    grad = torch.zeros(N, device="cuda")
    _other_write(megatron, grad)  # Megatron's add_ follows: the left slice is cleared first
    _other_write(fused, grad)  # a fused writer's addition is in: nothing to clear here
    _other_write(shared, grad)  # ... also where Megatron adds too: the ownership check fails the step
    _other_write(none, None)  # no gradient in this micro-batch
    assert not megatron.main_grad.any() and none.main_grad.isnan().all()
    assert fused.main_grad.isnan().all() and shared.main_grad.isnan().all()
    assert ownership.written == {gfw._key(megatron.main_grad): False}  # the one clear, a plain overwrite
    assert not gfw.due(megatron.main_grad) and not gfw.due(fused.main_grad) and gfw.due(none.main_grad)
