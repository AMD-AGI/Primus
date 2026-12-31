# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches.parallelism import ep_overlap_reorder_patches
from primus.backends.megatron.patches.parallelism.ep_overlap_reorder_patches import (
    post_process_after_dispatch_event,
    run_post_process_after_dispatch,
)


class _Node:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def forward(self, x):
        self.log.append(f"{self.name}.forward")
        return x + [self.name]

    def backward(self, g):
        self.log.append(f"{self.name}.backward")
        return g + [self.name]

    def backward_dw(self):
        self.log.append(f"{self.name}.backward_dw")


def _layer(log, prefix, early_release):
    layer = SimpleNamespace(config=SimpleNamespace(ep_overlap_early_attn_memory_release=early_release))
    for stage in ("pre_dispatch_computation", "moe_dispatch", "mlp", "moe_combine", "mtp_post_process"):
        setattr(layer, stage, _Node(log, f"{prefix}.{stage}"))
    layer.get_low_precision_context = nullcontext
    return layer


@pytest.mark.parametrize("early_release", [False, True])
def test_post_process_runs_after_the_forward_dispatch(early_release):
    log = []
    f_layer, b_layer = _layer(log, "f", early_release), _layer(log, "b", early_release)

    def post_process(g):
        log.append("post_process.backward")
        return g + ["post"]

    f_out, b_out = run_post_process_after_dispatch(f_layer, b_layer, post_process, [], [], False)

    pre_bwd = ["b.pre_dispatch_computation.backward"]
    expected = (
        ["f.pre_dispatch_computation.forward", "f.moe_dispatch.forward", "post_process.backward"]
        + ["b.mtp_post_process.backward", "b.moe_combine.backward", "b.mlp.backward", "b.mlp.backward_dw"]
        + ["b.moe_dispatch.backward"]
        + (pre_bwd if early_release else [])
        + ["f.mlp.forward", "f.moe_combine.forward"]
        + ([] if early_release else pre_bwd)
        + ["f.mtp_post_process.forward", "b.pre_dispatch_computation.backward_dw"]
    )
    assert log == expected
    # the backward sees the post-processed grad, every forward stage the previous one's output
    assert b_out[0] == "post"
    assert f_out == [
        "f.pre_dispatch_computation",
        "f.moe_dispatch",
        "f.mlp",
        "f.moe_combine",
        "f.mtp_post_process",
    ]


def test_last_layer_in_backward_keeps_its_wgrad():
    log = []
    f_layer, b_layer = _layer(log, "f", False), _layer(log, "b", False)
    run_post_process_after_dispatch(f_layer, b_layer, lambda g: g, [], [], True)
    assert "b.pre_dispatch_computation.backward_dw" not in log


class _Event:
    def __init__(self, log):
        self.log = log

    def record(self, stream):
        self.log.append(("record", stream))


class _Stream:
    def __init__(self, log):
        self.log = log

    def wait_event(self, event):
        self.log.append(("wait", event))


def test_output_layer_dgrad_waits_for_the_dispatch(monkeypatch):
    log = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream(log))
    layer = torch.nn.Linear(8, 16)
    layer.register_forward_hook(ep_overlap_reorder_patches._hook_logits)
    x = torch.randn(4, 8, requires_grad=True)
    loss = layer(x).square().sum()
    event = _Event(log)

    def post_process(grad):
        log.append("post_process.backward")
        loss.backward(grad)
        log.append("post_process.done")
        return x.grad

    backward = post_process_after_dispatch_event(post_process, "comm", event)
    dx = backward(torch.ones(()))
    assert log == [("record", "comm"), "post_process.backward", ("wait", event), "post_process.done"]

    # the wait changes no value
    ref = torch.nn.Linear(8, 16)
    ref.load_state_dict(layer.state_dict())
    x_ref = x.detach().clone().requires_grad_()
    ref(x_ref).square().sum().backward()
    assert torch.equal(dx, x_ref.grad)
    assert torch.equal(layer.weight.grad, ref.weight.grad)


def test_output_layer_backward_outside_the_post_process_does_not_wait(monkeypatch):
    log = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream(log))
    layer = torch.nn.Linear(8, 16)
    layer.register_forward_hook(ep_overlap_reorder_patches._hook_logits)
    post_process_after_dispatch_event(lambda g: g, "comm", _Event(log))(None)
    log.clear()
    layer(torch.randn(4, 8)).sum().backward()
    assert log == []
