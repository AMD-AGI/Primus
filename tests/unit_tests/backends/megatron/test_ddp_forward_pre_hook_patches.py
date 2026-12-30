###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The lean DDP param-gather pre-hooks make Megatron's ``finish_param_sync`` calls, on the modules that own
bucketed parameters only."""

import sys
import types

import pytest
import torch

import primus.backends.megatron.patches.ddp_forward_pre_hook_patches as lean


class _Group:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def finish_param_sync(self, skip_next_bucket_dispatch=False):
        self.log.append((self.name, skip_next_bucket_dispatch))


class _DDP:
    """Megatron's hook registration and hook (megatron-core 0.19), on a model of the test's."""

    def __init__(self, module, param_to_bucket_group, align=False):
        self.module, self.param_to_bucket_group = module, param_to_bucket_group
        self.use_forward_hook = True
        self.remove_forward_pre_hook_handles = {}
        self.ddp_config = types.SimpleNamespace(align_param_gather=align)
        self.overlap_param_gather_with_optimizer_step = False
        self.synced = 0

    def start_param_sync(self, force_sync=False):
        self.synced += 1

    def enable_forward_pre_hook(self):
        for module in self.module.modules():
            self.remove_forward_pre_hook_handles[module] = module.register_forward_pre_hook(
                self._make_forward_pre_hook()
            )

    def disable_forward_pre_hook(self, param_sync=True):
        for module in self.module.modules():
            self.remove_forward_pre_hook_handles.pop(module).remove()
        if param_sync:
            self.start_param_sync(force_sync=True)

    def _make_forward_pre_hook(self):
        def hook(module, *unused):
            for param in module.parameters(recurse=False):
                if param not in self.param_to_bucket_group:
                    continue
                skip = self.ddp_config.align_param_gather or self.overlap_param_gather_with_optimizer_step
                self.param_to_bucket_group[param].finish_param_sync(skip_next_bucket_dispatch=skip)

        hook.tag = "megatron"
        return hook


class _Leaf(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        for i in range(n):
            self.register_parameter(f"p{i}", torch.nn.Parameter(torch.zeros(2)))
        self.view = torch.nn.Parameter(torch.zeros(2), requires_grad=False)  # not bucketed

    def forward(self, x):
        return x


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.empty = _Leaf(3), _Leaf(1), torch.nn.Identity()

    def forward(self, x):
        return self.empty(self.b(self.a(x)))


def _build(log, align=False):
    model = _Model()
    a, b = [model.a.p0, model.a.p1, model.a.p2], [model.b.p0]
    ga, gb = _Group(log, "A"), _Group(log, "B")
    # a's params in groups A, B, A: Megatron calls A, B, A; the second A finds its all-gather done
    mapping = {a[0]: ga, a[1]: gb, a[2]: ga, b[0]: gb}
    return model, _DDP(model, mapping, align)


def _fake_megatron(monkeypatch):
    names = (
        "megatron",
        "megatron.core",
        "megatron.core.distributed",
        "megatron.core.transformer",
    )
    for name in names:
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, name, pkg)
    ddp_mod = types.ModuleType("megatron.core.distributed.distributed_data_parallel")
    ddp_cls = type("DistributedDataParallel", (_DDP,), {})
    ddp_mod.DistributedDataParallel = ddp_cls
    graphs = types.ModuleType("megatron.core.transformer.cuda_graphs")
    graphs.is_graph_capturing = lambda: False
    monkeypatch.setitem(sys.modules, ddp_mod.__name__, ddp_mod)
    monkeypatch.setitem(sys.modules, graphs.__name__, graphs)
    monkeypatch.setattr(lean, "log_rank_0", lambda *a, **k: None)
    return ddp_cls


@pytest.fixture
def patched(monkeypatch):
    ddp_cls = _fake_megatron(monkeypatch)
    # the stand-in DDP mirrors Megatron's hooks; its source is not Megatron's file
    monkeypatch.setattr(lean, "_hooks_fingerprint", lambda cls: next(iter(lean._MIRRORED_FINGERPRINTS)))
    lean.patch_ddp_lean_forward_pre_hooks(None)
    return ddp_cls


def _lean(ddp_cls, plain):
    ddp = ddp_cls.__new__(ddp_cls)
    ddp.__dict__.update(plain.__dict__)
    return ddp


def test_same_calls_on_bucketed_modules_only(patched):
    log_ref, log_lean = [], []
    model, ref = _build(log_ref)
    _DDP.enable_forward_pre_hook(ref)
    model(torch.zeros(1))
    model, plain = _build(log_lean)
    ddp = _lean(patched, plain)
    ddp.enable_forward_pre_hook()
    model(torch.zeros(1))
    model(torch.zeros(1))
    assert list(ddp.remove_forward_pre_hook_handles) == [model.a, model.b]
    # Megatron: A, B, A on a, B on b; the lean hook drops the repeated A, twice over
    assert log_ref == [("A", False), ("B", False), ("A", False), ("B", False)]
    assert log_lean == [("A", False), ("B", False), ("B", False)] * 2


def test_tags_skip_flag_and_disable(patched):
    log = []
    _, plain = _build(log, align=True)
    ddp = _lean(patched, plain)
    assert ddp._make_forward_pre_hook().tag == "megatron"
    ddp.enable_forward_pre_hook()
    ddp.module(torch.zeros(1))
    assert all(skip for _, skip in log)
    hooked = list(ddp.remove_forward_pre_hook_handles)
    ddp.disable_forward_pre_hook()
    assert not ddp.remove_forward_pre_hook_handles and ddp.synced == 1
    assert all(not m._forward_pre_hooks for m in hooked)


def test_changed_megatron_hooks_stay(monkeypatch):
    ddp_cls = _fake_megatron(monkeypatch)
    monkeypatch.setattr(lean, "_hooks_fingerprint", lambda cls: "changed")
    lean.patch_ddp_lean_forward_pre_hooks(None)
    assert ddp_cls._make_forward_pre_hook is _DDP._make_forward_pre_hook
    assert ddp_cls.enable_forward_pre_hook is _DDP.enable_forward_pre_hook
    assert not getattr(ddp_cls, "_primus_lean_forward_pre_hooks", False)


def test_pinned_megatron_hooks_are_the_mirrored_ones():
    ddp_mod = pytest.importorskip("megatron.core.distributed.distributed_data_parallel")
    assert lean._hooks_fingerprint(ddp_mod.DistributedDataParallel) in lean._MIRRORED_FINGERPRINTS
