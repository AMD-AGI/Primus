###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker for test_two_rank.py: the sync-free loop over two gloo ranks (CPU). Each rank trains its own replica of a tiny
model on different data (no gradient sync: the test is about the metrics path, not FSDP)."""

import os

import torch
import torch.distributed as dist

from primus.backends.diffusion.diffusers.distributed.mesh import (
    build_mesh,
    resolve_dims,
)
from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
from primus.backends.diffusion.diffusers.engine.engine import (
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.protocols import (
    BaseStepCallback,
    ExtensionPoints,
    LossOutput,
)
from primus.backends.diffusion.diffusers.sync_free.device_metrics import metric
from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (
    LagEvents,
)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.training = True

    def forward(self, x):
        return self.lin(x)


class Obj:
    def compute_loss(self, model, batch, generator=None):
        loss = model(batch["x"]).pow(2).mean()
        return LossOutput(loss=loss, metrics={"aux": metric(loss * 2)})


class RecordingObj(Obj):
    """Records this rank's own loss of every step (the sync loop logs the data-parallel mean, not the local loss)."""

    def __init__(self):
        self.local = []

    def compute_loss(self, model, batch, generator=None):
        out = super().compute_loss(model, batch, generator)
        self.local.append(float(out.loss.detach()))
        return out


def build(sync_free, rank, steps, fail_at=None, interval=1, skip_nonfinite=True, obj=None):
    ext = ExtensionPoints()
    torch.manual_seed(0)  # same init on both ranks
    eng = DiffusersEngine(
        Net(),
        EngineConfig(
            lr=1e-2, optimizer_impl="fused", sync_free=sync_free, skip_nonfinite_grad=skip_nonfinite
        ),
        extension_points=ext,
    )
    eng.initialize()

    def make(i):
        if fail_at is not None and i == fail_at:
            raise RuntimeError(f"rank {rank} data failure")
        g = torch.Generator().manual_seed(1000 * rank + i)
        return {"x": torch.randn(3, 4, generator=g) * (rank + 1)}

    loop = TrainerLoop(
        eng,
        obj or Obj(),
        CallableSource(make),
        steps=steps,
        extension_points=ext,
        sync_free=sync_free,
        metrics_interval=interval,
        lagged_event=LagEvents() if sync_free else None,
    )
    return loop, ext


def run(rank, world, port, out, case):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    from datetime import timedelta

    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=30))
    # the engine refuses several ranks without a parallel mesh (the trainer sets one)
    set_parallel_mesh(build_mesh(resolve_dims(world), "cpu"))
    try:
        if case == "mean":
            recorder = RecordingObj()
            ref, _ = build(False, rank, 6, obj=recorder)
            local = ref.run(resume=False)
            sf, _ = build(True, rank, 6, interval=2)
            hist = sf.run(resume=False)
            mine = recorder.local  # this rank's own losses
            both, local_gn = [None] * world, [None] * world
            dist.all_gather_object(both, mine)
            dist.all_gather_object(local_gn, local)
            res = {
                "sf": [m["loss"] for m in hist],
                "aux": [m["aux"] for m in hist],
                "want": [sum(col) / world for col in zip(*both)],
                "sync_loop": [m["loss"] for m in local],  # the sync loop's logged data-parallel mean (fp32)
                "grad_norm_is_rank0s": [m["grad_norm"] for m in hist]
                == [m["grad_norm"] for m in local_gn[0]],
                "launched": sf.lagged.launched,
            }
        elif case == "memory":
            from primus.backends.diffusion.diffusers.sync_free import (
                LaggedMetrics,
                Record,
            )

            lag = LaggedMetrics(rank=rank, world=world)
            lag.add_extra_keys("mem")
            lag.record(
                Record(
                    1,
                    {},
                    torch.tensor(float(rank), dtype=torch.float64),
                    torch.tensor(1.0),
                    torch.tensor(True),
                )
            )
            lag.contribute({"mem": 10.0 + 5 * rank})
            lag.commit()
            (r,) = lag.flush()
            res = {"loss": r.loss, "mem": r.metrics["mem"]}
        elif case == "raise":
            calls = []
            real = dist.all_reduce
            dist.all_reduce = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
            state = {}

            class Abort(BaseStepCallback):
                def on_train_abort(self, trainer):
                    state["calls_at_abort"] = len(calls)

            sf, ext = build(True, rank, 8, fail_at=4)  # every rank fails rank-locally at step 5
            ext.add_step_callback(Abort())
            try:
                sf.run(resume=False)
                res = {"raised": False}
            except RuntimeError as exc:
                dist.all_reduce = real
                res = {
                    "raised": True,
                    "msg": str(exc),
                    "collectives_after_abort": len(calls) - state["calls_at_abort"],
                    "history": sf.history_steps,
                    "pending": sf.lagged.pending_steps,
                }
        elif case == "census":
            # every rank writes its own record through the trainer's writer; no collective is needed for it
            import types

            from primus.backends.diffusion.diffusers.sync_free import SyncCensus
            from primus.backends.diffusion.diffusers.trainer.trainer import (
                DiffusersTrainer,
            )

            sf, _ = build(True, rank, 6, interval=2)
            sf.output_dir = os.path.join(out, "census")
            sf.save_steps, sf.final_save = 3, False
            sf.engine.save_checkpoint = lambda *a, **k: None  # the saves are not the point here
            with SyncCensus(count_cpu=True) as census:
                sf.census = census
                try:
                    sf.run(resume=False)
                finally:
                    DiffusersTrainer._write_census(types.SimpleNamespace(loop=sf), census)
            res = {
                "steady": census.steady_state(
                    skip=2, exclude_tags=("flush", "save", "eval", "rollback", "train_end")
                )
            }
        torch.save(res, os.path.join(out, f"{case}_{rank}.pt"))
    finally:
        set_parallel_mesh(None)
        dist.destroy_process_group()
