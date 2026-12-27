###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A stand-in for Primus-Turbo's ``grouped_gemm(..., wgrad_sink=...)`` on the CPU (Turbo does not import on a host without a GPU).

It carries the contract of ``primus_turbo/pytorch/core/deferred_wgrad.py`` as the Primus-Turbo pull request "feat(grouped_gemm): defer the
weight gradient of the grouped ops to a sink with wgrad_sink" has it (branch ``feat/grouped_gemm/deferred-wgrad-sink``, built on the dense
op's pull request, branch ``feat/gemm/deferred-wgrad-sink``), condensed: the sink call is refused unless the weight is a plain leaf
(``check_wgrad_sink_call``, the exact leaf check: a view, a cast or a ``to_local`` of a parameter raises ``ValueError``), the Function is
applied to ``b.detach().requires_grad_(True)`` (``prepare_wgrad_sink``), the backward computes the input gradient only, pushes a task and
returns ``None`` for the weight. The ``WgradTask`` contract: ``params`` (the parameters the task produces gradients for), ``label``,
``nbytes``, ``compute()`` (returns a tuple with one gradient per entry of ``params``; runs the weight-gradient call once, the version
counters of its operands checked, a second call raises) and ``release()`` (drops the operands; allowed after ``compute()`` or instead of it).
The math is the reference of ``ep_token_choice_worker.fake_turbo_grouped_gemm`` (slices by ``group_offs``), forward and both gradients, in
the operand dtype.

``install(monkeypatch)`` puts the stand-in where ``ep_token_choice.turbo_grouped_gemm`` imports Turbo from, so the real wrapper (with its
dtype handling and, with a store, its leaf alias) is the code under test.
"""

import sys
import threading
import types

import torch


class FakeWgradTask:
    """``WgradTask`` of the contract: ``params``, ``compute()`` (once; operands' versions unchanged), ``release()``, ``label``, ``nbytes``."""

    def __init__(self, params, fn, operands, label=""):
        self.params, self.label = tuple(params), label
        self._fn, self._operands = fn, tuple(operands)
        self._versions = tuple(t._version for t in self._operands)
        self.nbytes = sum(t.untyped_storage().nbytes() for t in self._operands)
        self._lock, self._computed = threading.Lock(), False

    @property
    def released(self):
        return self._operands is None

    def compute(self):
        with self._lock:
            operands, fn = self._operands, self._fn
            if self._computed and operands is not None:
                raise RuntimeError(f"deferred wgrad task {self.label!r}: compute() was already called")
            self._computed = True
        if operands is None or fn is None:
            raise RuntimeError(f"deferred wgrad task {self.label!r} was released before compute()")
        for i, (t, v) in enumerate(zip(operands, self._versions)):
            if t._version != v:
                raise RuntimeError(
                    f"deferred wgrad task {self.label!r}: operand {i} was modified in place after the backward"
                )
        out = fn(*operands)
        return (out,) if isinstance(out, torch.Tensor) else tuple(out)

    def release(self):
        with self._lock:
            self._operands = None
            self._fn = None


def check_wgrad_sink_call(wgrad_sink, b, *, op):
    """Turbo's ``check_wgrad_sink_call`` for a sink given with no fused accumulation and a plain weight (the same refusals, same order)."""
    if not hasattr(wgrad_sink, "push"):
        raise ValueError(f"{op}: wgrad_sink must have a push(task) method, got {type(wgrad_sink).__name__}")
    if torch.is_grad_enabled() and getattr(b, "requires_grad", False):
        if type(b) not in (torch.Tensor, torch.nn.Parameter):
            raise ValueError(
                f"{op}: wgrad_sink needs the weight to be a plain tensor or Parameter, got {type(b).__name__}"
            )
        if not b.is_leaf:
            raise ValueError(
                f"{op}: wgrad_sink needs the weight to be a leaf tensor (a Parameter): a view, cast or "
                "to_local() of one has no accumulator the deferred gradient could be fed to"
            )


def _per_group(offs):
    offs = offs.tolist()
    return [(offs[g], offs[g + 1]) for g in range(len(offs) - 1)]


def _wgrad(a, grad, offs):
    """dW of every group, ``[G, K, N]`` (an empty group: zeros)."""
    return torch.stack([a[lo:hi].t() @ grad[lo:hi] for lo, hi in _per_group(offs)])


class _GroupedGemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, group_lens, group_offs, defer):
        assert group_lens.dtype == torch.int64 and group_offs.dtype == torch.int64
        assert group_offs.numel() == group_lens.numel() + 1 and b.shape[0] == group_lens.numel()
        assert int(group_offs[0]) == 0 and int(group_offs[-1]) == a.shape[0] == int(group_lens.sum())
        ctx.defer = defer
        ctx.save_for_backward(a, b, group_offs)
        return torch.cat([a[lo:hi] @ b[g] for g, (lo, hi) in enumerate(_per_group(group_offs))], dim=0)

    @staticmethod
    def backward(ctx, grad):
        a, b, offs = ctx.saved_tensors
        grad = grad.contiguous()
        dx = torch.cat([grad[lo:hi] @ b[g].t() for g, (lo, hi) in enumerate(_per_group(offs))], dim=0)
        if ctx.defer is None:
            return dx, _wgrad(a, grad, offs), None, None, None
        # the weight gradient is the task's: the operands the immediate path's call would receive
        ctx.defer.push(_wgrad, (a, grad, offs), f"grouped_gemm {tuple(a.shape)} x {tuple(b.shape)}")
        return dx, None, None, None, None


class _Defer:
    """Turbo's ``WgradDefer``: the sink and the parameters whose gradient the task produces."""

    def __init__(self, sink, param):
        self.sink, self.params = sink, (param,)

    def push(self, fn, operands, label):
        self.sink.push(FakeWgradTask(self.params, fn, operands, label))


def grouped_gemm(a, b, group_lens, group_offs, trans_b=False, *, wgrad_sink=None):
    """``primus_turbo.pytorch.ops.grouped_gemm`` of the contract above."""
    assert not trans_b
    if wgrad_sink is None:
        return _GroupedGemm.apply(a, b, group_lens, group_offs, None)
    check_wgrad_sink_call(wgrad_sink, b, op="grouped_gemm")
    if not (torch.is_grad_enabled() and b.requires_grad):
        return _GroupedGemm.apply(a, b, group_lens, group_offs, None)  # no weight gradient: no task
    return _GroupedGemm.apply(
        a, b.detach().requires_grad_(True), group_lens, group_offs, _Defer(wgrad_sink, b)
    )


def _modules():
    ops = types.ModuleType("primus_turbo.pytorch.ops")
    ops.grouped_gemm = grouped_gemm
    pytorch = types.ModuleType("primus_turbo.pytorch")
    pytorch.ops = ops
    root = types.ModuleType("primus_turbo")
    root.pytorch = pytorch
    return {"primus_turbo": root, "primus_turbo.pytorch": pytorch, "primus_turbo.pytorch.ops": ops}


def install(monkeypatch):
    """``from primus_turbo.pytorch.ops import grouped_gemm`` finds the stand-in (for the duration of the test)."""
    for name, module in _modules().items():
        monkeypatch.setitem(sys.modules, name, module)


def install_permanently():
    """The same for a process of its own (the CPU worker)."""
    sys.modules.update(_modules())
