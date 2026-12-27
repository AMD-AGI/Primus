###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Evaluation makes one host read (the per-batch data-parallel mean and the flux timestep check are gone)."""

import types

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.engine.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.mlperf import evaluation  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.sync_free import SyncCensus  # noqa: E402


class Source:
    def rewind(self):
        pass

    def close(self):
        pass

    def __iter__(self):
        for i in range(4):
            yield {"mean": torch.full((3, 1, 1, 1), float(i))}


class Engine:
    config = types.SimpleNamespace(device="cpu")
    model = object()

    def get_data_parallel_group(self):
        return None

    def infer_batch(self, batch, loss_fn, reduce_loss=True):
        assert reduce_loss is False  # the evaluator reduces its own sums once
        loss_fn(types.SimpleNamespace(model=self.model), batch)


class Objective:
    def compute_loss(self, model, batch, generator=None):
        return types.SimpleNamespace(loss=batch["mean"].mean(), metrics={})


def test_an_evaluation_reads_the_host_once():
    with SyncCensus(count_cpu=True) as census:
        loss = evaluation.evaluate(Engine(), Objective(), Source(), expected_samples=12)
    assert loss == pytest.approx(1.5)
    assert dict(census.violations) == {"tolist": 1}, census.summary()  # the packed [loss sum, count] read


def test_after_batch_runs_once_per_batch_after_its_forward_and_adds_no_host_read():
    order = []

    class Recording(Objective):
        def compute_loss(self, model, batch, generator=None):
            order.append("forward")
            return super().compute_loss(model, batch, generator)

    with SyncCensus(count_cpu=True) as census:
        loss = evaluation.evaluate(
            Engine(), Recording(), Source(), expected_samples=12, after_batch=lambda: order.append("hook")
        )
    assert loss == pytest.approx(1.5) and order == ["forward", "hook"] * 4
    assert dict(census.violations) == {"tolist": 1}, census.summary()  # the hook is the callback's own work


def test_the_engines_unreduced_eval_loss_is_a_device_tensor_and_reads_nothing():
    eng = DiffusersEngine(
        torch.nn.Linear(4, 4), EngineConfig(optimizer_impl="fused"), extension_points=ExtensionPoints()
    )
    eng.initialize()
    batch = {"x": torch.randn(2, 4)}
    fn = lambda outputs, b: (outputs.model(b["x"]).pow(2).mean(), {})  # noqa: E731
    with SyncCensus(count_cpu=True) as census:
        out = eng.infer_batch(batch, fn, reduce_loss=False)
    assert torch.is_tensor(out["loss"]) and census.total() == 0, census.summary()
    assert eng.infer_batch(batch, fn)["loss"] == pytest.approx(
        float(out["loss"])
    )  # the default still returns a float
