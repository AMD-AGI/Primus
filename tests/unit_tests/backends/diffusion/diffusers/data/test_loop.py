###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The latents source through the real trainer loop (tiny Wan, CPU): checkpoint resume and loss-spike rollback."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.data.config import DataConfig  # noqa: E402
from primus.backends.diffusion.diffusers.data.latents import LatentsSource  # noqa: E402
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.resilience.spike import (  # noqa: E402
    LossSpikeGuard,
)
from primus.backends.diffusion.diffusers.trainer import TrainerLoop  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    ids,
    take,
    write_dataset,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
)

SHAPES = (
    [(32, 32, 5)] * 12 + [(32, 16, 5)] * 8 + [(32, 32, 9)] * 8
)  # latents [4, 2|3, 4, 4|2] fit the tiny Wan


class _Adapter:
    bad = ()

    def adapt(self, raw):
        lat = raw["latents"].float()
        if any(p in self.bad for p in raw["prompts"]):
            lat = lat * 1e3  # a deterministic bad batch
        return lat, {"encoder_hidden_states": raw["text_embeds"].float()}


class _Model:
    def __init__(self, adapter):
        self.adapter = adapter

    def conditioning_adapter(self):
        return self.adapter


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return write_dataset(
        tmp_path_factory.mktemp("loopdata"), SHAPES, text_dim=tm.WAN_CONFIG["text_dim"], text_len=5
    )


def source(ds, adapter=None, dp_rank=0, dp_size=1):
    cfg = DataConfig(batch_size=2, seed=4, prefetch=2, read_threads=2)
    return LatentsSource(ds, cfg, dp_rank, dp_size, adapter=adapter or _Adapter())


def make_loop(ds, steps, out, ext=None, adapter=None, save_steps=4):
    ext = ext or ExtensionPoints()
    return TrainerLoop(
        build_engine(ext), FlowMatchingObjective(), source(ds, adapter), steps=steps, save_steps=save_steps,
        output_dir=str(out), seed=7, extension_points=ext,
    )  # fmt: skip


def test_resume_gives_the_uninterrupted_loss_trajectory(ds, tmp_path):
    full = make_loop(ds, 10, tmp_path / "a").run(resume=False)
    make_loop(ds, 4, tmp_path / "b").run(resume=False)  # saves at step 4 and stops
    resumed = make_loop(ds, 10, tmp_path / "b")
    resumed.run(resume=True)
    assert resumed.step == 10
    assert [m["loss"] for m in resumed.history] == [m["loss"] for m in full[4:]]


def test_rollback_skips_the_data_window_exactly(ds, tmp_path):
    full = ids(take(source(ds), 14))
    bad_prompts = {f"prompt {i}" for i in full[6]}  # the batch of the 7th step is always bad
    adapter = _Adapter()
    adapter.bad = bad_prompts
    seen = []

    class Record(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            seen.append([int(p.split()[-1]) for p in trainer.step_batches[0]["prompts"]])

    ext = ExtensionPoints()
    ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
    ext.add_step_callback(Record())
    loop = make_loop(ds, 10, tmp_path, ext=ext, adapter=adapter)
    loop.run(resume=False)
    assert loop.rollbacks == 1 and loop.step == 10
    # steps 1-6 trained on batches 0-5, the spike at step 7 rolled back to step 4, whose window (batches 4, 5, 6)
    # is dropped: steps 5-10 train on batches 7-12 of the uninterrupted stream
    assert seen == full[:6] + full[7:13]


def one_epoch_loop(ds, steps, out, ext=None, adapter=None, grad_accum=1, save_steps=4):
    ext = ext or ExtensionPoints()
    cfg = DataConfig(batch_size=2, seed=4, prefetch=2, read_threads=2, epochs=1)
    return TrainerLoop(
        build_engine(ext), FlowMatchingObjective(), LatentsSource(ds, cfg, adapter=adapter or _Adapter()),
        steps=steps, grad_accum=grad_accum, save_steps=save_steps, output_dir=str(out), seed=7, extension_points=ext,
    )  # fmt: skip


@pytest.mark.parametrize("grad_accum,expect_steps", [(1, 14), (3, 4)])
def test_exhausted_data_ends_the_run_cleanly(ds, tmp_path, grad_accum, expect_steps, caplog):
    loop = one_epoch_loop(ds, 50, tmp_path, grad_accum=grad_accum)  # 14 batches in the one epoch
    with caplog.at_level("WARNING"):
        hist = loop.run(resume=False)  # no bare StopIteration
    assert loop.step == len(hist) == expect_steps and "data exhausted" in caplog.text
    assert (tmp_path / f"step_{expect_steps}" / "COMPLETE").exists() and (tmp_path / "final").is_dir()


def test_rollback_that_reaches_the_end_of_the_data_ends_cleanly(ds, tmp_path):
    full = ids(take(source(ds), 14))
    adapter = _Adapter()
    adapter.bad = {f"prompt {i}" for i in full[13]}  # the very last batch is bad
    ext = ExtensionPoints()
    ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
    loop = one_epoch_loop(ds, 30, tmp_path, ext=ext, adapter=adapter)
    loop.run(resume=False)
    # step 14 spiked, rolled back to step_12, its window (batches 12, 13) was skipped: the data is over
    assert loop.rollbacks == 1 and loop.step == 12


def test_skip_is_used_by_rollback_and_is_equivalent_to_reading(ds):
    a, b = source(ds), source(ds)
    ckpt = a.state_dict()
    it = iter(a)
    take(it, 5)
    a.load_state_dict(ckpt)
    it = iter(a)
    take(it, 5)  # the fallback: read the window
    b.load_state_dict(ckpt)
    assert b.skip(5) == 5
    assert (
        ids(take(it, 3)) == ids(take(iter(b), 3)) and a.state_dict()["position"] == b.state_dict()["position"]
    )
