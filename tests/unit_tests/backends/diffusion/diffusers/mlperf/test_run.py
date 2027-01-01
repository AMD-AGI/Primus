###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The MLPerf run end to end on CPU: tiny Flux, real ``flux_precomputed`` train and validation sources on arrow fixtures,
the real engine and loop. mllog event-sequence golden test (fake logger), warm-up reset (bitwise), stop at target, eval
rewind / count check / not a state provider, and one pass through the real ``mlperf_logging`` writer."""

import json
import os
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.mlperf import evaluation  # noqa: E402
from primus.backends.diffusion.diffusers.mlperf import logging as ml  # noqa: E402
from primus.backends.diffusion.diffusers.mlperf.callback import (  # noqa: E402
    MLPerfCallback,
    MLPerfStopGuard,
)
from primus.backends.diffusion.diffusers.mlperf.config import (  # noqa: E402
    SECTION,
    MlperfConfig,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.models.flux.objective import (  # noqa: E402
    FluxMLPerfObjective,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import TrainerLoop  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_data as fdt,
)

N = fdt.N  # 64 samples in both fixtures
HERE = os.path.dirname(__file__)
MBS, EVAL_BS = 4, 6  # 64 % 6 = 4: the last validation batch is short


@pytest.fixture(scope="module")
def train_ds(tmp_path_factory):
    return fdt.write_arrow(tmp_path_factory.mktemp("mp_train"))


@pytest.fixture(scope="module")
def val_ds(tmp_path_factory):
    return fdt.write_arrow(tmp_path_factory.mktemp("mp_val"), timestep=True)


class FakeLogger:
    """Records every event; stands in for the mllog logger."""

    def __init__(self):
        self.events = []

    def _rec(self, kind, key, value=None, metadata=None):
        self.events.append({"kind": kind, "key": key, "value": value, "metadata": metadata})

    def start(self, key, value=None, metadata=None):
        self._rec("start", key, value, metadata)

    def end(self, key, value=None, metadata=None):
        self._rec("end", key, value, metadata)

    def event(self, key, value=None, metadata=None):
        self._rec("event", key, value, metadata)


class Constants:
    """The mllog constants the callback reads (string values are the real ones; a test compares them)."""

    CACHE_CLEAR = "cache_clear"
    SUBMISSION_BENCHMARK = "submission_benchmark"
    SUBMISSION_DIVISION = "submission_division"
    SUBMISSION_ORG = "submission_org"
    SUBMISSION_PLATFORM = "submission_platform"
    SUBMISSION_POC_NAME = "submission_poc_name"
    SUBMISSION_POC_EMAIL = "submission_poc_email"
    SUBMISSION_STATUS = "submission_status"
    TRAIN_SAMPLES = "train_samples"
    EVAL_SAMPLES = "eval_samples"
    SEED = "seed"
    GLOBAL_BATCH_SIZE = "global_batch_size"
    GRADIENT_ACCUMULATION_STEPS = "gradient_accumulation_steps"
    OPT_NAME = "opt_name"
    ADAMW = "adamw"
    OPT_LR_WARMUP_STEPS = "opt_learning_rate_warmup_steps"
    OPT_ADAMW_BETA_1 = "opt_adamw_beta_1"
    OPT_ADAMW_BETA_2 = "opt_adamw_beta_2"
    OPT_ADAMW_EPSILON = "opt_adamw_epsilon"
    OPT_ADAMW_WEIGHT_DECAY = "opt_adamw_weight_decay"
    OPT_BASE_LR = "opt_base_learning_rate"
    OPT_GRADIENT_CLIP_NORM = "opt_gradient_clip_norm"
    INIT_START = "init_start"
    INIT_STOP = "init_stop"
    RUN_START = "run_start"
    BLOCK_START = "block_start"
    BLOCK_STOP = "block_stop"
    EVAL_START = "eval_start"
    EVAL_ACCURACY = "eval_accuracy"
    EVAL_STOP = "eval_stop"
    RUN_STOP = "run_stop"
    SAMPLES_COUNT = "samples_count"
    STATUS = "status"
    SUCCESS = "success"
    ABORTED = "aborted"


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 10.0
        return self.t


MLPERF = {
    "enable": True,
    "clear_caches": False,
    "config_filename": "config_test.sh",
    "submission_org": "AMD",
    "submission_platform": "test-platform",
    "submission_division": "open",  # the tiny evaluation interval is not the closed-division one
    "warmup_text_len": fdt.L,
    "warmup_latent_size": fdt.H,
    "train_samples": N,
    "eval_total_samples": N,
    "eval_interval_samples": 2 * MBS,  # every 2 steps
    "warmup_train_steps": 1,
    "warmup_val_steps": 1,
    "target_eval_loss": 0.586,
}


def build(
    train_ds, val_ds, *, steps=20, ga=1, mlperf=None, factory=None, seed=7, lr=1e-3,
    schedule=("linear_warmup", 3),
):  # fmt: skip
    options.load({SECTION: {**MLPERF, **(mlperf or {})}})
    torch.manual_seed(0)
    model = PrimusFluxTransformer(**{**tm.FLUX_CONFIG})
    ext = ExtensionPoints()
    cfg = EngineConfig(lr=lr, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8, max_grad_norm=1.0,
                       lr_scheduler=schedule[0], warmup_steps=schedule[1], autocast_dtype=torch.bfloat16)  # fmt: skip
    engine = DiffusersEngine(model, cfg, extension_points=ext)
    engine.initialize()
    adapter = model.conditioning_adapter()
    flux = dict(mlperf_counts=True, train_samples=N, eval_samples=N)
    train = fdt.make(train_ds, adapter=adapter, batch_size=MBS, dropout_seed=seed, **flux)
    val = fdt.make(val_ds, adapter=adapter, split="val", batch_size=EVAL_BS, **flux)
    logger = FakeLogger()
    cb = MLPerfCallback(
        logger_factory=factory or (lambda cfg, trainer: ml.MLLog(logger, Constants)),
        eval_source_factory=lambda trainer: val,
        clock=Clock(),
    )
    ext.add_step_callback(cb)
    ext.add_step_guard(MLPerfStopGuard(cb))
    loop = TrainerLoop(
        engine, FluxMLPerfObjective(), train, steps=steps, grad_accum=ga, seed=seed, extension_points=ext
    )
    return loop, cb, logger, train, val


def fake_losses(monkeypatch, losses):
    """Replace the validation pass by a fixed loss sequence (the golden event order does not depend on the value)."""
    it = iter(losses)
    monkeypatch.setattr(evaluation, "evaluate", lambda *a, **k: next(it))


# ------------------------------------------------------------------------------------------ golden events
def test_mllog_event_sequence_matches_the_golden_file(train_ds, val_ds, monkeypatch, fresh_options):
    loop, cb, logger, *_ = build(train_ds, val_ds)
    fake_losses(monkeypatch, [9.0, 0.5])  # no success at step 2, success at step 4
    loop.run(resume=False)
    with open(os.path.join(HERE, "golden_mllog_events.json")) as f:
        golden = json.load(f)
    assert logger.events == golden, json.dumps(logger.events, indent=1)
    assert loop.step == 4 and loop.stopped and cb.run_success
    assert cb.stop_requested and [round(l, 3) for _, l in cb.eval_losses] == [9.0, 0.5]


def test_events_are_only_logged_by_rank_zero_and_the_log_is_a_valid_mllog_file(
    train_ds, val_ds, tmp_path, fresh_options
):
    """One pass through the real ``mlperf_logging`` writer: every line is ``:::MLLOG`` + JSON, with the golden keys."""
    pytest.importorskip("mlperf_logging")
    path = tmp_path / "mlperf.log"
    loop, cb, logger, *_ = build(
        train_ds, val_ds, mlperf={"target_eval_loss": 1e9, "output_file": str(path)},
        factory=lambda cfg, trainer: ml.open_logger(cfg.output_file),
    )  # fmt: skip
    loop.run(resume=False)
    lines = [ln for ln in path.read_text().splitlines() if ln.startswith(":::MLLOG")]
    events = [json.loads(ln.split(" ", 1)[1]) for ln in lines]
    keys = [(e["event_type"], e["key"]) for e in events]
    assert keys[-1] == ("INTERVAL_END", "run_stop") and events[-1]["metadata"]["status"] == "success"
    assert ("INTERVAL_START", "init_start") in keys and ("POINT_IN_TIME", "eval_accuracy") in keys
    acc = [e for e in events if e["key"] == "eval_accuracy"][0]
    assert acc["metadata"]["samples_count"] == 2 * MBS and isinstance(acc["value"], float)
    assert next(e for e in events if e["key"] == "submission_org")["value"] == "AMD"
    assert (
        next(e for e in events if e["key"] == "lowest_numerical_precision_in_linear")["value"] == "bfloat16"
    )


def test_run_stop_is_aborted_when_the_target_is_never_reached(train_ds, val_ds, monkeypatch, fresh_options):
    loop, cb, logger, *_ = build(train_ds, val_ds, steps=5)
    fake_losses(monkeypatch, [9.0, 8.0])
    loop.run(resume=False)
    assert loop.step == 5 and not loop.stopped and not cb.run_success
    tail = [(e["kind"], e["key"], e["value"], e["metadata"]) for e in logger.events[-3:]]
    assert tail[-2:] == [
        ("end", "block_stop", "training_step", {"samples_count": 5 * MBS}),
        ("end", "run_stop", None, {"samples_count": 5 * MBS, "status": "aborted"}),
    ]  # the block of steps 5.. is closed first; step 5 did not hit an evaluation
    assert not any(e["key"] == "time_to_train_minutes" for e in logger.events)


def test_stop_ends_the_loop_after_the_evaluation_that_reached_the_target(
    train_ds, val_ds, monkeypatch, fresh_options
):
    loop, cb, logger, *_ = build(train_ds, val_ds)
    fake_losses(monkeypatch, [0.1])  # success at the first evaluation (step 2)
    loop.run(resume=False)
    assert loop.step == 2 and loop.stopped and len(loop.history) == 2
    assert loop.history[-1]["eval_loss"] == 0.1  # the metrics carry the evaluation loss
    assert [e["key"] for e in logger.events if e["kind"] == "end"][-1] == "run_stop"


def test_every_evaluation_runs_inside_the_eval_scope_of_the_step_callbacks(
    train_ds, val_ds, monkeypatch, fresh_options
):
    """A callback that keeps state an evaluation must not change (the A6W4 -> FP8 switch's delayed scales) joins each evaluation pass through
    its optional ``eval_scope``: entered before ``evaluate``, left after it, once per evaluation."""
    import contextlib

    from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

    loop, cb, logger, *_ = build(train_ds, val_ds, steps=4)
    events = []

    class Scoped(BaseStepCallback):
        @contextlib.contextmanager
        def eval_scope(self, trainer):
            assert trainer is loop
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

    loop.ext.add_step_callback(Scoped())
    monkeypatch.setattr(evaluation, "evaluate", lambda *a, **k: (events.append("evaluate"), 9.0)[1])
    loop.run(resume=False)
    assert loop.step == 4 and events == ["enter", "evaluate", "exit"] * 2  # the evaluations of steps 2 and 4


def test_every_evaluation_batch_fires_on_eval_batch_end_inside_the_scope(train_ds, val_ds, fresh_options):
    """A callback whose state advances per evaluation batch (the A6W4 -> FP8 switch's delayed scales: native steps them after each batch)
    gets ``on_eval_batch_end`` after every validation batch, between its ``eval_scope`` enter and exit; a callback without it is skipped.
    """
    import contextlib

    from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

    loop, cb, logger, *_ = build(train_ds, val_ds, steps=2)
    events = []

    class PerBatch(BaseStepCallback):
        @contextlib.contextmanager
        def eval_scope(self, trainer):
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        def on_eval_batch_end(self, trainer):
            assert trainer is loop
            events.append("batch")

    loop.ext.add_step_callback(PerBatch())
    loop.ext.add_step_callback(BaseStepCallback())  # no per-batch hook
    loop.run(resume=False)
    batches = -(-N // EVAL_BS)  # 64 samples in batches of 6: the last one is short
    assert loop.step == 2 and events == ["enter"] + ["batch"] * batches + ["exit"]  # the evaluation of step 2


# ------------------------------------------------------------------------------------------ warm-up
def _snapshot(loop):
    eng = loop.engine
    return {
        "params": {n: p.detach().clone() for n, p in eng.module.named_parameters()},
        "optim": json.dumps(
            {k: [list(map(str, v["params"])) if "params" in v else v for v in vs] if k == "param_groups" else vs
             for k, vs in eng.optimizer.state_dict().items()},
            default=str, sort_keys=True,
        ),  # fmt: skip
        "optim_state": {
            k: {n: t.clone() for n, t in v.items()} for k, v in eng.optimizer.state_dict()["state"].items()
        },
        "sched": json.dumps(eng.lr_scheduler.state_dict(), default=str, sort_keys=True),
        "global_step": eng.global_step,
        "loop_gen": loop.generator.get_state().clone(),
        "torch_rng": torch.random.get_rng_state().clone(),
        "py_rng": random.getstate(),
        "data": json.dumps(loop.data.state_dict(), sort_keys=True),
        "grads": [p.grad is None for p in eng.module.parameters()],
    }


def test_warmup_leaves_every_state_bitwise_unchanged(train_ds, val_ds, fresh_options):
    loop, cb, logger, train, val = build(
        train_ds, val_ds, mlperf={"warmup_train_steps": 2, "warmup_val_steps": 2}
    )
    calls = {"fwd_bwd": 0, "infer": 0}
    eng = loop.engine
    fb, inf = eng.forward_backward_batch, eng.infer_batch
    eng.forward_backward_batch = lambda *a, **k: (
        calls.__setitem__("fwd_bwd", calls["fwd_bwd"] + 1),
        fb(*a, **k),
    )[1]
    eng.infer_batch = lambda *a, **k: (calls.__setitem__("infer", calls["infer"] + 1), inf(*a, **k))[1]
    before = _snapshot(loop)
    cb.on_train_begin(loop)
    after = _snapshot(loop)
    assert calls == {"fwd_bwd": 2, "infer": 3}  # 2 train steps; 2 validation steps + 1 short-tail shape
    for name, t in before["params"].items():
        assert torch.equal(t, after["params"][name]), name
    assert before["optim"] == after["optim"] and before["sched"] == after["sched"]
    assert (
        before["optim_state"] == {} == after["optim_state"]
        and before["global_step"] == after["global_step"] == 0
    )
    assert torch.equal(before["loop_gen"], after["loop_gen"]) and torch.equal(
        before["torch_rng"], after["torch_rng"]
    )
    assert before["py_rng"] == after["py_rng"] and before["data"] == after["data"]
    assert all(after["grads"])  # gradients dropped
    # the train batches were not consumed, the validation source is at its start again
    assert (
        train.state_dict()["position"] == 0
        and val.state_dict()["position"] == 0
        and val.state_dict()["epoch"] == 0
    )


def _precompile_callback(events, active):
    """A step callback with a ``precompile_scope`` that records when the warm-up passes run in it, and the per-step hook it gets in them."""
    import contextlib

    from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

    class Scoped(BaseStepCallback):
        @contextlib.contextmanager
        def precompile_scope(self, trainer):
            events.append("enter")
            try:
                yield active
            finally:
                events.append("exit")

        def on_warmup_step_end(self, trainer):
            events.append("step")

    return Scoped()


@pytest.mark.parametrize("active", [True, False])
def test_warmup_runs_its_passes_again_inside_the_precompile_scope_when_it_is_active(
    train_ds, val_ds, fresh_options, active
):
    """The A6W4 -> FP8 switch's forward compiles in the warm-up, not at the switch step: the passes run a second time inside the scope that puts
    the model in that forward (entered once, left after the second pass), and only when a callback yields that it did; the state stays bitwise
    what it was."""
    loop, cb, logger, train, val = build(
        train_ds, val_ds, mlperf={"warmup_train_steps": 2, "warmup_val_steps": 2}
    )
    events, eng = [], loop.engine
    loop.ext.add_step_callback(_precompile_callback(events, active))
    fb, inf = eng.forward_backward_batch, eng.infer_batch
    eng.forward_backward_batch = lambda *a, **k: (events.append("train"), fb(*a, **k))[1]
    eng.infer_batch = lambda *a, **k: (events.append("infer"), inf(*a, **k))[1]
    before = _snapshot(loop)
    cb.on_train_begin(loop)
    after = _snapshot(loop)
    one_pass = ["train"] * 2 + ["infer"] * 3
    in_scope = ["train", "step", "train", "step"] + [
        "infer"
    ] * 3  # the hook follows each training step of the second pass only
    assert events == one_pass + ["enter"] + (in_scope if active else []) + ["exit"]
    for name, t in before["params"].items():
        assert torch.equal(t, after["params"][name]), name
    assert before["optim"] == after["optim"] and before["global_step"] == after["global_step"] == 0
    assert before["py_rng"] == after["py_rng"] and all(after["grads"])


@pytest.mark.parametrize("train_steps, second_pass", [(0, 0), (1, 2), (2, 2), (3, 3)])
def test_the_second_warmup_pass_trains_at_least_twice_when_it_trains_at_all(
    train_ds, val_ds, fresh_options, train_steps, second_pass
):
    """With delayed FP8 scales a compiled block has two FP8 training graphs (the first forward after a reset and every later one, after the first
    recipe step: the operands' readiness is a guard): the pass inside the precompile scope trains at least twice, with the per-step hook after each,
    so one warm-up training step does not leave a graph to be compiled in the timed run; a warm-up that trains nothing trains nothing there either.
    """
    loop, cb, logger, train, val = build(
        train_ds, val_ds, mlperf={"warmup_train_steps": train_steps, "warmup_val_steps": 2}
    )
    events, eng = [], loop.engine
    loop.ext.add_step_callback(_precompile_callback(events, True))
    fb, inf = eng.forward_backward_batch, eng.infer_batch
    eng.forward_backward_batch = lambda *a, **k: (events.append("train"), fb(*a, **k))[1]
    eng.infer_batch = lambda *a, **k: (events.append("infer"), inf(*a, **k))[1]
    cb.on_train_begin(loop)
    first = ["train"] * train_steps + ["infer"] * 3
    assert events == first + ["enter"] + ["train", "step"] * second_pass + ["infer"] * 3 + ["exit"]


def test_warmup_with_a_real_optimizer_step_would_have_changed_the_weights(train_ds, val_ds, fresh_options):
    """Control for the test above: the same warm-up forward/backward followed by an update does move the weights."""
    loop, cb, logger, train, val = build(train_ds, val_ds)
    eng = loop.engine
    before = {n: p.detach().clone() for n, p in eng.module.named_parameters()}
    with eng.train_mode():
        eng.optimizer_zero_grad()
        eng.forward_backward_batch(
            evaluation.synthetic_batch(eng.module, MBS, text_len=fdt.L, latent_size=fdt.H),
            lambda o, b: (
                FluxMLPerfObjective()
                .compute_loss(o.model, b, generator=torch.Generator().manual_seed(0))
                .loss,
                {},
            ),
        )
        eng.optimizer_step()
    assert any(not torch.equal(p, before[n]) for n, p in eng.module.named_parameters())


# ------------------------------------------------------------------------------------------ evaluation
def test_evaluation_rewinds_the_source_and_repeats_exactly(train_ds, val_ds, fresh_options):
    loop, cb, logger, train, val = build(train_ds, val_ds)
    eng, obj = loop.engine, loop.objective

    def run(seed):
        return evaluation.evaluate(
            eng, obj, val, expected_samples=N, generator=evaluation.eval_generator(seed, 0, 0)
        )

    a = run(5)
    assert (val.state_dict()["epoch"], val.state_dict()["position"]) == (1, 0)  # one pass consumed
    assert list(iter(val)) == []  # a single pass: empty without a rewind
    b = run(5)  # the rewind in evaluate()
    c = run(6)
    assert a == b and a != c and 0 < a < 1e3
    # the loss is the mean over all samples: compare with a direct per-sample computation
    val.rewind()
    total, count = 0.0, 0
    gen = evaluation.eval_generator(5, 0, 0)
    with torch.no_grad(), eng._autocast(), eng.eval_mode():
        for batch in val:
            n = batch["mean"].shape[0]
            total += float(obj.compute_loss(eng.module, batch, generator=gen).loss) * n
            count += n
    assert count == N and abs(total / count - a) < 1e-6 * abs(a)


def test_evaluation_count_mismatch_raises(train_ds, val_ds, fresh_options):
    loop, cb, logger, train, val = build(train_ds, val_ds)
    with pytest.raises(RuntimeError, match=r"consumed 64 samples; expected 63"):
        evaluation.evaluate(loop.engine, loop.objective, val, expected_samples=N - 1)


def test_evaluation_restores_the_module_mode_and_leaves_training_rng_alone(train_ds, val_ds, fresh_options):
    loop, cb, logger, train, val = build(train_ds, val_ds)
    loop.engine.module.train()
    torch.manual_seed(123)
    ref = torch.random.get_rng_state().clone()
    state = loop.generator.get_state().clone()
    evaluation.evaluate(
        loop.engine, loop.objective, val, expected_samples=N, generator=evaluation.eval_generator(1, 0, 0)
    )
    assert loop.engine.module.training
    assert torch.equal(torch.random.get_rng_state(), ref) and torch.equal(loop.generator.get_state(), state)


def test_eval_noise_differs_per_evaluation_and_per_rank():
    seeds = {
        (s, r, i): evaluation.eval_generator(s, r, i).initial_seed()
        for s in (0, 1)
        for r in (0, 1)
        for i in (0, 1)
    }
    assert len(set(seeds.values())) == 8
    assert (
        evaluation.eval_generator(3, 1, 2).initial_seed() == evaluation.eval_generator(3, 1, 2).initial_seed()
    )


def test_the_eval_source_is_not_a_checkpoint_state_provider(
    train_ds, val_ds, tmp_path, monkeypatch, fresh_options
):
    loop, cb, logger, train, val = build(train_ds, val_ds, steps=3)
    fake_losses(monkeypatch, [9.0])
    loop.run(resume=False)
    state = loop.ext.collect_state()
    assert set(state) == {"rng", "data"}  # the training source and the generator only
    assert state["data"]["position"] == 3  # the validation position never reaches the checkpoint
    assert val not in [getattr(p, "source", None) for p in loop.ext.state_providers.values()]


# ------------------------------------------------------------------------------------------ wiring checks
def test_wiring_errors_name_the_missing_piece(train_ds, val_ds, fresh_options):
    loop, cb, *_ = build(train_ds, val_ds)
    loop.objective = object()
    with pytest.raises(ValueError, match="objective name: flux_mlperf|name: flux_mlperf"):
        cb.on_train_begin(loop)
    loop, cb, *_ = build(train_ds, val_ds, mlperf={"train_samples": N + 1})
    with pytest.raises(ValueError, match=r"must have 65 samples, found 64"):
        cb.on_train_begin(loop)
    loop, cb, *_ = build(train_ds, val_ds)
    options.load({SECTION: {**MLPERF, "enable": False}})
    with pytest.raises(ValueError, match="enable is not true"):
        cb.on_train_begin(loop)


def test_disabled_callback_is_a_no_op(train_ds, val_ds, fresh_options):
    loop, cb, logger, *_ = build(train_ds, val_ds, steps=3)
    options.reset_for_tests()  # no mlperf section: the registered callback does nothing
    loop.run(resume=False)
    assert loop.step == 3 and not cb.active and logger.events == []


# ------------------------------------------------------------------------------------------ warmup does no dataset access
def test_warmup_reads_no_sample_of_either_dataset(train_ds, val_ds, monkeypatch, fresh_options):
    from primus.backends.diffusion.diffusers.models.flux import data as fd

    loop, cb, logger, train, val = build(
        train_ds, val_ds, mlperf={"warmup_train_steps": 2, "warmup_val_steps": 2}
    )
    reads = []

    def boom(self, *a, **k):
        reads.append(a)
        raise AssertionError("the warm-up read a dataset row")

    for name in ("rows", "read_row", "read"):
        monkeypatch.setattr(fd.FluxArrowReader, name, boom)
    cb.on_train_begin(loop)  # header, warm-up (train + validation + tail shapes), barrier, RUN_START
    assert reads == [] and cb.active
    assert train._stream is None and val._stream is None  # no iterator, hence no prefetch thread, was started


def test_synthetic_batches_have_the_source_layout():
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    m = PrimusFluxTransformer(**tm.FLUX_CONFIG)
    b = evaluation.synthetic_batch(m, 5, text_len=6, latent_size=8)
    assert b["mean"].shape == b["logvar"].shape == (5, 4, 8, 8) and b["mean"].dtype == torch.bfloat16
    assert b["conditioning"]["encoder_hidden_states"].shape == (5, 6, 32)
    assert b["conditioning"]["pooled_projections"].shape == (5, 16) and b["latents"].shape == (5, 16, 16)
    assert b["timestep"].tolist() == [0, 1, 2, 3, 4] and b["requires_posterior_sampling"]
    again = evaluation.synthetic_batch(m, 5, text_len=6, latent_size=8)
    assert torch.equal(b["mean"], again["mean"])  # deterministic


# ------------------------------------------------------------------------------------------ MLPerf mode: refused options, cadence, seed and dtype checks
def test_a_resumed_run_is_refused(train_ds, val_ds, fresh_options):
    loop, cb, *_ = build(train_ds, val_ds)
    loop.step = 3  # what loop.resume() leaves after restoring a checkpoint
    with pytest.raises(ValueError, match="does not resume"):
        cb.on_train_begin(loop)


@pytest.mark.parametrize("action", ["rollback", "skip"])
def test_spike_guard_is_refused_in_mlperf_mode(train_ds, val_ds, fresh_options, action):
    loop, cb, *_ = build(train_ds, val_ds)
    ok = _setup_trainer()
    options.load(
        {SECTION: MLPERF, "primus_diffusion_resilience": {"spike_factor": 3.0, "spike_action": action}}
    )
    with pytest.raises(ValueError, match="does not allow the loss-spike guard"):
        cb.on_setup(ok)
    options.load({SECTION: MLPERF, "primus_diffusion_resilience": {"spike_action": action}})
    cb.on_setup(ok)  # spike_factor unset: no guard, nothing to refuse


def test_closed_division_refuses_what_the_checker_rejects(train_ds, val_ds, fresh_options):
    loop, cb, *_ = build(train_ds, val_ds, mlperf={"submission_division": "closed"})
    with pytest.raises(
        ValueError, match=r"closed division.*eval_interval_samples 8 gives an evaluation every 2 steps"
    ):
        cb.on_train_begin(loop)  # gbs 4: the rule wants ceil(262144 / 4) = 65536 steps
    loop, cb, *_ = build(
        train_ds, val_ds, mlperf={"submission_division": "closed", "eval_interval_samples": 262_144}
    )
    loop.engine.optimizer.param_groups[0]["betas"] = (0.9, 0.999)
    with pytest.raises(ValueError, match=r"betas \(0.9, 0.999\) != \(0.9, 0.95\)"):
        cb.on_train_begin(loop)
    loop, cb, *_ = build(
        train_ds, val_ds, mlperf={"submission_division": "closed", "eval_interval_samples": 262_144}
    )
    cb.on_train_begin(loop)  # betas, eps, weight decay, clip and the cadence all match
    assert cb.eval_freq_steps == 65536


def test_evaluation_frequency_is_the_checker_cadence(train_ds, val_ds, fresh_options):
    """gbs 12 does not divide 262144: the logged value is ceil(262144 / 12) * 12, not the configured interval."""
    loop, cb, logger, *_ = build(train_ds, val_ds, ga=3, mlperf={"eval_interval_samples": 262_144})
    cb.on_train_begin(loop)
    freq = next(e for e in logger.events if e["key"] == "evaluation_frequency")
    assert freq["value"] == 21846 * 12 == 262_152 and cb.eval_freq_steps == 21846


def test_the_logged_seed_is_the_training_seed(train_ds, val_ds, fresh_options):
    loop, cb, logger, *_ = build(train_ds, val_ds, seed=41)
    loop._seed = 999  # the loop's own (per-rank) seed is not what is logged
    cb.on_train_begin(loop)
    assert next(e for e in logger.events if e["key"] == "seed")["value"] == 41


@pytest.mark.parametrize("tp,refused", [(1, False), (2, True)])
def test_tensor_parallelism_is_refused_in_mlperf_mode(
    train_ds, val_ds, fresh_options, monkeypatch, tp, refused
):
    from primus.backends.diffusion.diffusers.distributed import state
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )

    loop, cb, *_ = build(train_ds, val_ds)
    monkeypatch.setattr(state, "_current", ParallelMesh(ParallelDims(dp_shard=1, tp=tp), mesh=None))
    if refused:
        with pytest.raises(ValueError, match=r"does not support tensor parallelism .*tp_size 2"):
            cb.on_train_begin(loop)
    else:
        cb.on_train_begin(loop)
        assert cb.disclosure is not None


@pytest.mark.parametrize("pp,refused", [(1, False), (2, True)])
def test_pipeline_parallelism_is_refused_in_mlperf_mode(
    train_ds, val_ds, fresh_options, monkeypatch, pp, refused
):
    from primus.backends.diffusion.diffusers.distributed import state
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )

    loop, cb, *_ = build(train_ds, val_ds)
    monkeypatch.setattr(state, "_current", ParallelMesh(ParallelDims(dp_shard=1, pp=pp), mesh=None))
    if refused:
        with pytest.raises(ValueError, match=r"does not support pipeline parallelism .*pp_size 2"):
            cb.on_train_begin(loop)
    else:
        cb.on_train_begin(loop)
        assert cb.disclosure is not None


@pytest.mark.parametrize("ep,refused", [(1, False), (2, True)])
def test_expert_parallelism_is_refused_in_mlperf_mode(
    train_ds, val_ds, fresh_options, monkeypatch, ep, refused
):
    from primus.backends.diffusion.diffusers.distributed import state
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )

    loop, cb, *_ = build(train_ds, val_ds)
    monkeypatch.setattr(state, "_current", ParallelMesh(ParallelDims(dp_shard=ep, ep=ep), mesh=None))
    if refused:
        with pytest.raises(ValueError, match=r"does not support expert parallelism .*ep_size 2"):
            cb.on_train_begin(loop)
    else:
        cb.on_train_begin(loop)
        assert cb.disclosure is not None


def test_a_non_bfloat16_compute_dtype_is_refused(train_ds, val_ds, fresh_options):
    loop, cb, *_ = build(train_ds, val_ds)
    loop.engine.config.autocast_dtype = torch.float32
    with pytest.raises(ValueError, match="samples the latents and t in bfloat16"):
        cb.on_train_begin(loop)


def test_a_non_bfloat16_objective_dtype_is_refused(train_ds, val_ds, fresh_options):
    loop, cb, *_ = build(train_ds, val_ds)
    loop.objective = FluxMLPerfObjective(torch.float32)
    with pytest.raises(ValueError, match="sigma / t .* bfloat16.*no sigma_dtype option"):
        cb.on_train_begin(loop)


def test_mlperf_mode_turns_the_non_finite_step_skip_off(train_ds, val_ds, fresh_options):
    loop, cb, *_ = build(train_ds, val_ds)
    assert loop.engine.config.skip_nonfinite_grad is True
    cb.on_train_begin(loop)
    assert loop.engine.config.skip_nonfinite_grad is False
    for p in loop.engine.module.parameters():
        p.grad = torch.full_like(p, float("nan"))
    with pytest.raises(FloatingPointError, match="does not skip such steps"):
        loop.engine.optimizer_step()
    cb.on_train_end(loop)  # the engine's setting is restored when the run ends
    assert loop.engine.config.skip_nonfinite_grad is True


def test_the_skip_flag_is_untouched_when_a_check_raises(train_ds, val_ds, fresh_options):
    loop, cb, *_ = build(train_ds, val_ds, mlperf={"submission_division": "closed"})
    with pytest.raises(ValueError, match="closed division"):
        cb.on_train_begin(loop)
    assert loop.engine.config.skip_nonfinite_grad is True


def test_on_setup_validates_early(train_ds, val_ds, fresh_options):
    """``on_setup`` (called by ``DiffusersTrainer.setup``) refuses what ``on_train_begin`` would refuse later."""
    import types

    loop, cb, *_ = build(train_ds, val_ds)
    ok = _setup_trainer()
    cb.on_setup(ok)  # a valid section and objective
    with pytest.raises(ValueError, match="needs primus_diffusion_objective.name: flux_mlperf"):
        cb.on_setup(types.SimpleNamespace(objective_name="flow_matching"))
    options.load({SECTION: {**MLPERF, "clear_caches": None}})
    with pytest.raises(ValueError, match="clear_caches is required"):
        cb.on_setup(ok)
    options.load({SECTION: {**MLPERF, "config_filename": ""}})
    with pytest.raises(ValueError, match="config_filename is required"):
        cb.on_setup(ok)
    options.load({SECTION: MLPERF, "primus_diffusion_objective": {"shift": 3.0}})
    with pytest.raises(ValueError, match="primus_diffusion_objective.shift"):
        cb.on_setup(ok)
    # a bf16 reduce is disclosed under FSDP2 but the disclosure says fp32 for the replicated shardings: refused before the model is built
    options.load(
        {SECTION: MLPERF, "primus_diffusion_parallel": {"sharding": "zero1", "reduce_dtype": "bfloat16"}}
    )
    with pytest.raises(
        ValueError, match="primus_diffusion_parallel.reduce_dtype=bfloat16 with sharding: zero1"
    ):
        cb.on_setup(ok)
    options.load({SECTION: MLPERF, "primus_diffusion_parallel": {"reduce_dtype": "bfloat16"}})
    cb.on_setup(ok)  # FSDP2's reduce-scatter in bfloat16 is accounted for in the disclosure
    options.load({SECTION: {"enable": False}})
    cb.on_setup(types.SimpleNamespace(objective_name="flow_matching"))  # off: inert


def test_on_setup_refuses_a_slice_run_as_it_refuses_a_real_pipeline(fresh_options):
    """A slice run (``primus_diffusion_pp.virtual``) plays one rank of a pipeline with ``parallelism.pp_size: 1``: the mesh check
    does not see the pipeline, so setup reads the emulated degree."""
    slice_run = {"pp": 2, "V": 1, "rank": 0, "microbatches": 2, "schedule": "1f1b", "neighbours": "synthetic"}
    cb = MLPerfCallback()
    options.load({SECTION: MLPERF, "primus_diffusion_pp": {"virtual": slice_run}})
    with pytest.raises(
        ValueError,
        match=r"does not support pipeline parallelism \(a slice run of a pipeline of 2: primus_diffusion_pp\.virtual\)",
    ):
        cb.on_setup(_setup_trainer())
    options.load({SECTION: MLPERF})
    cb.on_setup(_setup_trainer())  # the same run without the slice passes
    options.load({SECTION: {"enable": False}, "primus_diffusion_pp": {"virtual": slice_run}})
    cb.on_setup(_setup_trainer())  # MLPerf mode off: nothing is refused here


def test_mllog_file_and_line_name_the_callback(train_ds, val_ds, tmp_path, fresh_options):
    pytest.importorskip("mlperf_logging")
    path = tmp_path / "m.log"
    loop, cb, *_ = build(
        train_ds,
        val_ds,
        mlperf={"output_file": str(path)},
        factory=lambda cfg, tr: ml.open_logger(cfg.output_file),
    )
    cb.on_train_begin(loop)
    events = [
        json.loads(ln.split(" ", 1)[1]) for ln in path.read_text().splitlines() if ln.startswith(":::MLLOG")
    ]
    assert events and all(e["metadata"]["file"].endswith("callback.py") for e in events)


# ------------------------------------------------------------------------------------------ refusals at setup, before the model is built
def _setup_trainer(
    optimizer=None, checkpoint=None, output_dir="/nonexistent/out", model_config=None, seed=None
):
    """What ``on_setup`` reads of the trainer: the objective name and the YAML sections (``model_config``: the
    ``model.config`` mapping the argument builder hands over; ``seed``: ``training.seed``)."""
    import types

    sections = {
        "training": {
            **({"output_dir": output_dir} if output_dir else {}),
            **({} if seed is None else {"seed": seed}),
        },
        "optimizer": optimizer or {},
        "checkpoint": checkpoint or {},
    }
    model = {"name": "flux", "impl": "diffusers", "config": model_config or {}}
    return types.SimpleNamespace(
        objective_name="flux_mlperf",
        backend_args=types.SimpleNamespace(sections=sections, model=model),
    )


REFERENCE_OPTIMIZER = {"betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1, "max_grad_norm": 1.0}
CLOSED = {**MLPERF, "submission_division": "closed", "output_file": "/nonexistent/dir/mlperf.log"}


@pytest.mark.parametrize(
    "bad, key",
    [
        ({"betas": [0.9, 0.999]}, r"optimizer\.betas \(0.9, 0.999\) != \(0.9, 0.95\)"),
        ({"eps": 1e-6}, r"optimizer\.eps 1e-06 != 1e-08"),
        ({"weight_decay": 0.01}, r"optimizer\.weight_decay 0.01 != 0.1"),
        ({"max_grad_norm": 2.0}, r"optimizer\.max_grad_norm 2.0 != 1.0"),
        ({"max_grad_norm": None}, r"optimizer\.max_grad_norm None != 1.0"),
    ],
)
def test_on_setup_refuses_a_closed_division_optimizer_and_names_the_key(fresh_options, bad, key):
    options.load({SECTION: CLOSED})
    cb = MLPerfCallback()
    cb.on_setup(_setup_trainer(optimizer=REFERENCE_OPTIMIZER))  # the reference values pass
    with pytest.raises(ValueError, match=rf"closed division.*{key}"):
        cb.on_setup(_setup_trainer(optimizer={**REFERENCE_OPTIMIZER, **bad}))
    options.load({SECTION: {**CLOSED, "submission_division": "open"}})
    cb.on_setup(_setup_trainer(optimizer={**REFERENCE_OPTIMIZER, **bad}))  # the open division may differ


REFERENCE_START = {"variant": "schnell", "init": "torchtitan", "load_from_pretrained_path": None}


@pytest.mark.parametrize(
    "bad, seed, key",
    [
        (
            {"load_from_pretrained_path": "/ckpt/flux"},
            7,
            r"model\.config\.load_from_pretrained_path '/ckpt/flux'",
        ),
        ({"init": "default"}, 7, r"model\.config\.init 'default' != 'torchtitan'"),
        ({"variant": "dev"}, 7, r"model\.config\.variant 'dev' != 'schnell'"),
        ({"variant": None}, 7, r"model\.config\.variant None != 'schnell'"),
        ({"arch": {"num_layers": 2}}, 7, r"model\.config\.arch \['num_layers'\] is set: .*leave arch unset"),
        (  # values equal to the schnell shape's: still refused, and the message says why
            {"arch": {"guidance_embeds": False}},
            7,
            r"model\.config\.arch \['guidance_embeds'\] is set: .*leave arch unset",
        ),
        ({"seed": 8}, 7, r"model\.config\.seed 8 != training\.seed 7"),
        ({"seed": 3}, None, r"model\.config\.seed 3 != training\.seed 0"),
    ],
)
def test_closed_division_refuses_a_start_the_reference_does_not_use(fresh_options, bad, seed, key):
    options.load({SECTION: CLOSED})
    cb = MLPerfCallback()
    cb.on_setup(_setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config=REFERENCE_START, seed=seed))
    cb.on_setup(  # the seed the argument builder fills in from training.seed is the same one
        _setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config={**REFERENCE_START, "seed": 7}, seed=7)
    )
    with pytest.raises(ValueError, match=rf"closed division: the run does not start as the reference.*{key}"):
        cb.on_setup(
            _setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config={**REFERENCE_START, **bad}, seed=seed)
        )
    options.load({SECTION: {**CLOSED, "submission_division": "open"}})
    cb.on_setup(  # the open division may start anywhere
        _setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config={**REFERENCE_START, **bad}, seed=seed)
    )


@pytest.mark.parametrize(
    "config", [{}, {"variant": "schnell"}, {"variant": "schnell", "arch": {}}, {"arch": None}]
)
def test_closed_division_accepts_the_reference_variant_with_no_arch_override(fresh_options, config):
    """The default variant is schnell and an empty ``arch`` changes nothing: neither is a difference to name."""
    options.load({SECTION: CLOSED})
    MLPerfCallback().on_setup(
        _setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config={"init": "torchtitan", **config})
    )


def test_closed_division_refuses_lora(fresh_options):
    options.load({SECTION: CLOSED, "primus_diffusion_lora": {"rank": 8}})
    with pytest.raises(
        ValueError, match=r"closed division: the run does not start.*primus_diffusion_lora\.rank 8"
    ):
        MLPerfCallback().on_setup(_setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config=REFERENCE_START))
    options.load({SECTION: CLOSED, "primus_diffusion_lora": {"rank": 0}})
    MLPerfCallback().on_setup(_setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config=REFERENCE_START))
    options.load({SECTION: {**CLOSED, "submission_division": "open"}, "primus_diffusion_lora": {"rank": 8}})
    MLPerfCallback().on_setup(_setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config=REFERENCE_START))


def test_closed_division_names_every_start_difference_at_once(fresh_options):
    options.load({SECTION: CLOSED, "primus_diffusion_lora": {"rank": 4}})
    config = {
        "load_from_pretrained_path": "/ckpt/flux",
        "init": "default",
        "seed": 9,
        "variant": "dev",
        "arch": {"num_layers": 2},
    }
    with pytest.raises(ValueError) as err:
        MLPerfCallback().on_setup(_setup_trainer(optimizer=REFERENCE_OPTIMIZER, model_config=config, seed=1))
    for key in (
        "load_from_pretrained_path",
        "model.config.init",
        "model.config.variant",
        "model.config.arch",
        "primus_diffusion_lora.rank",
        "model.config.seed",
    ):
        assert key in str(err.value)


def test_on_setup_refuses_a_resume_when_the_output_dir_holds_a_checkpoint(tmp_path, fresh_options):
    options.load({SECTION: {**MLPERF, "output_file": str(tmp_path / "mlperf.log")}})
    cb = MLPerfCallback()
    out = tmp_path / "out"
    cb.on_setup(_setup_trainer(output_dir=str(out)))  # no directory yet: nothing to resume
    (out / "step_3").mkdir(parents=True)
    cb.on_setup(_setup_trainer(output_dir=str(out)))  # a step directory without COMPLETE is not loaded either
    (out / "step_3" / "COMPLETE").write_text("{}")
    with pytest.raises(ValueError, match=r"does not resume.*checkpoint\.resume.*step_3"):
        cb.on_setup(_setup_trainer(output_dir=str(out)))  # checkpoint.resume defaults to true
    cb.on_setup(_setup_trainer(output_dir=str(out), checkpoint={"resume": False}))


def test_on_setup_counts_a_complete_re_save_that_a_crash_left_alone_as_a_checkpoint(tmp_path, fresh_options):
    """A kill between the two renames of a re-save leaves ``step_N.resave`` and no ``step_N``; the loop settles it into
    place and restores it, so the refusal counts it before anything is built, and changes nothing in the directory.
    """
    options.load({SECTION: {**MLPERF, "output_file": str(tmp_path / "mlperf.log")}})
    cb = MLPerfCallback()
    out = tmp_path / "out"
    (out / "step_3.resave").mkdir(parents=True)
    cb.on_setup(_setup_trainer(output_dir=str(out)))  # a write that did not finish: nothing to resume
    (out / "step_3.resave" / "COMPLETE").write_text("{}")
    with pytest.raises(ValueError, match=r"does not resume.*checkpoint\.resume.*step_3\.resave"):
        cb.on_setup(_setup_trainer(output_dir=str(out)))
    assert os.listdir(out) == ["step_3.resave"]
    cb.on_setup(_setup_trainer(output_dir=str(out), checkpoint={"resume": False}))


def test_on_setup_needs_a_log_path_and_the_mllog_package(tmp_path, fresh_options, monkeypatch):
    options.load({SECTION: MLPERF})  # no output_file
    cb = MLPerfCallback()
    with pytest.raises(ValueError, match=r"primus_diffusion_mlperf\.output_file"):
        cb.on_setup(_setup_trainer(output_dir=None))  # and no training.output_dir for the default path
    cb.on_setup(_setup_trainer(output_dir=str(tmp_path)))  # <output_dir>/mlperf_compliance.log
    pytest.importorskip("mlperf_logging")

    def missing():
        raise ImportError("mlperf_logging is not installed")

    monkeypatch.setattr(ml, "import_mllog", missing)
    with pytest.raises(ImportError, match="mlperf_logging"):
        cb.on_setup(_setup_trainer(output_dir=str(tmp_path)))  # the default logger imports it: fail at setup
    MLPerfCallback(logger_factory=lambda cfg, trainer: None).on_setup(
        _setup_trainer(output_dir=str(tmp_path))
    )


def test_a_log_that_already_holds_a_run_is_refused_at_setup_and_where_it_is_opened(tmp_path, fresh_options):
    """mllog appends: a relaunch from step 0 (no checkpoint to refuse) would write a second header and RUN_START."""
    log = tmp_path / "mlperf.log"
    options.load({SECTION: {**MLPERF, "output_file": str(log)}})
    cb = MLPerfCallback()
    cb.on_setup(_setup_trainer())  # no file yet
    log.write_text("")
    cb.on_setup(_setup_trainer())  # an empty file holds nothing
    log.write_text(':::MLLOG {"key": "run_start"}\n')
    with pytest.raises(ValueError, match=r"already holds a log.*primus_diffusion_mlperf\.output_file"):
        cb.on_setup(_setup_trainer())
    # the default path under training.output_dir
    options.load({SECTION: MLPERF})
    default = tmp_path / "out" / "mlperf_compliance.log"
    default.parent.mkdir()
    default.write_text("x\n")
    with pytest.raises(ValueError, match=r"already holds a log"):
        cb.on_setup(_setup_trainer(output_dir=str(tmp_path / "out")))
    # where the log is opened (a loop that did not go through setup), before mllog is configured
    pytest.importorskip("mlperf_logging")
    import types

    cfg = MlperfConfig.from_options()
    with pytest.raises(ValueError, match=r"already holds a log"):
        MLPerfCallback._open_logger(cfg, types.SimpleNamespace(output_dir=str(tmp_path / "out")))


def test_log_exists_append_lets_a_run_append_to_a_log_that_already_holds_one(tmp_path, fresh_options):
    pytest.importorskip("mlperf_logging")
    import types

    log = tmp_path / "mlperf.log"
    log.write_text(':::MLLOG {"key": "run_start"}\n')
    options.load({SECTION: {**MLPERF, "output_file": str(log)}})  # the default is refuse
    with pytest.raises(ValueError, match=r"already holds a log.*log_exists: append"):
        MLPerfCallback().on_setup(_setup_trainer())
    options.load({SECTION: {**MLPERF, "output_file": str(log), "log_exists": "refuse"}})
    with pytest.raises(ValueError, match=r"already holds a log"):
        MLPerfCallback().on_setup(_setup_trainer())
    options.load({SECTION: {**MLPERF, "output_file": str(log), "log_exists": "append"}})
    MLPerfCallback().on_setup(_setup_trainer())  # accepted at setup ...
    mllog_logger = _mllog_logger()
    before = list(mllog_logger.handlers)
    try:
        MLPerfCallback._open_logger(MlperfConfig.from_options(), types.SimpleNamespace(output_dir=None))
        assert (
            len([h for h in mllog_logger.handlers if h not in before]) == 1
        )  # ... and where it is opened: mllog is configured
    finally:
        _drop_mllog_handlers(keep=before)


def test_opening_the_logger_twice_in_one_process_writes_each_line_once(tmp_path):
    """``mllog.config(filename=...)`` adds a file handler on every call: the second open in a process must not leave the
    first one behind, or every line is written twice (and to the first run's file as well)."""
    pytest.importorskip("mlperf_logging")
    log, other = tmp_path / "mlperf.log", tmp_path / "other.log"
    mllog_logger = _mllog_logger()
    before = list(mllog_logger.handlers)
    try:
        ml.open_logger(str(log))
        second = ml.open_logger(str(log))
        second.event("cache_clear", True)
        assert len(log.read_text().splitlines()) == 1
        assert len([h for h in mllog_logger.handlers if h not in before]) == 1
        ml.open_logger(str(other)).event(
            "cache_clear", True
        )  # another file: the first no longer receives events
        assert len(log.read_text().splitlines()) == 1 and len(other.read_text().splitlines()) == 1
    finally:
        _drop_mllog_handlers(keep=before)


def test_every_rank_refuses_a_log_that_already_holds_a_run_at_setup(tmp_path, fresh_options, monkeypatch):
    """Setup runs before the process group exists: a refusal on rank 0 alone would stop only the ranks on its node, and
    the other nodes would fail at their first collective with an error that names no cause."""
    pytest.importorskip("mlperf_logging")
    log = tmp_path / "mlperf.log"
    log.write_text(':::MLLOG {"key": "run_start"}\n')
    options.load({SECTION: {**MLPERF, "output_file": str(log)}})
    with pytest.raises(ValueError, match=r"already holds a log"):
        MLPerfCallback().on_setup(_setup_trainer())
    # with a process group the rank does not matter either
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    for rank in (0, 3):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda *a, _r=rank, **k: _r)
        with pytest.raises(ValueError, match=r"already holds a log"):
            MLPerfCallback().on_setup(_setup_trainer())
    # log_exists: append skips the check on every rank
    options.load({SECTION: {**MLPERF, "output_file": str(log), "log_exists": "append"}})
    MLPerfCallback().on_setup(_setup_trainer())


def _mllog_logger():
    from mlperf_logging import mllog

    return mllog.get_mllogger().logger


def _drop_mllog_handlers(keep=()):
    """``mllog.config(filename=...)`` adds a file handler to the shared logger on every call. The launcher starts a
    process per trial; a test that runs two trials in one process has to drop the first trial's handler, or the second
    trial's events would be written twice."""
    lg = _mllog_logger()
    for h in list(lg.handlers):
        if h not in keep:
            lg.removeHandler(h)
            h.close()


def _launcher_trial(train_ds, val_ds, path, log_exists):
    """One trial as ``run_with_docker_slurm.sh`` runs it: the log's size before it (0 when there is no file), the real
    callback's setup and run on the shared file, then the trial's part cut out with ``tail -c +$((offset + 1))``.
    """
    offset = path.stat().st_size if path.exists() else 0
    mlperf = {"output_file": str(path), "log_exists": log_exists, "target_eval_loss": 1e9}
    loop, cb, *_ = build(train_ds, val_ds, mlperf=mlperf, factory=MLPerfCallback._open_logger)
    try:
        cb.on_setup(_setup_trainer())
        loop.run(resume=False)
    finally:
        _drop_mllog_handlers()
    return path.read_bytes()[offset:]


def _log_keys(raw):
    lines = [ln for ln in raw.decode().splitlines() if ln.startswith(":::MLLOG")]
    return [json.loads(ln.split(" ", 1)[1])["key"] for ln in lines]


def test_two_trials_on_one_log_file_each_slice_holds_one_header_and_one_run_start(
    train_ds, val_ds, tmp_path, fresh_options
):
    """The launcher runs NEXP trials into one MLLOG_OUTPUT_FILE and slices each trial out by byte offset: with
    ``log_exists: append`` every trial gets through setup, and each slice is a log the checker can read."""
    pytest.importorskip("mlperf_logging")
    path = tmp_path / "mlperf_logging.out"
    slices = [_launcher_trial(train_ds, val_ds, path, "append") for _ in range(2)]
    for raw in slices:
        keys = _log_keys(raw)
        assert keys.count("submission_benchmark") == 1 and keys.count("run_start") == 1, keys
        assert keys[0] == "cache_clear" and keys[-1] == "run_stop"
    assert slices[0] + slices[1] == path.read_bytes()
    assert (
        _log_keys(path.read_bytes()).count("run_start") == 2
    )  # the whole file is two runs: why the launcher slices


def test_with_the_default_the_second_trial_on_one_log_file_is_refused(
    train_ds, val_ds, tmp_path, fresh_options
):
    pytest.importorskip("mlperf_logging")
    path = tmp_path / "mlperf_logging.out"
    first = _launcher_trial(train_ds, val_ds, path, "refuse")
    assert _log_keys(first).count("run_start") == 1
    with pytest.raises(ValueError, match=r"already holds a log"):
        _launcher_trial(train_ds, val_ds, path, "refuse")
    assert _log_keys(path.read_bytes()).count("run_start") == 1  # the refused trial wrote nothing


def _watch_barriers(monkeypatch, order, late_rank_check=None):
    """Record the barriers of ``on_train_begin``. At the first one run ``late_rank_check``, the setup check of a rank
    that is slower than rank 0: it has not reached the barrier yet, so it runs before what follows the barrier.
    """
    from primus.backends.diffusion.diffusers.mlperf import callback as callback_module

    def barrier():
        order.append("barrier")
        if late_rank_check is not None and order.count("barrier") == 1:
            late_rank_check()
            order.append("late rank passed")

    monkeypatch.setattr(callback_module, "_barrier", barrier)


def test_a_slow_rank_checks_the_log_before_rank_0_opens_it(
    train_ds, val_ds, tmp_path, fresh_options, monkeypatch
):
    """Rank 0 opens the log only after a barrier that every rank reaches after its setup check, so a rank that is slower
    than rank 0 cannot refuse the header rank 0 has just written."""
    pytest.importorskip("mlperf_logging")
    path = tmp_path / "mlperf.log"
    order = []
    _watch_barriers(monkeypatch, order, lambda: MLPerfCallback().on_setup(_setup_trainer()))

    def factory(cfg, trainer):
        order.append("open")
        return ml.open_logger(cfg.output_file)

    loop, cb, *_ = build(
        train_ds, val_ds, mlperf={"target_eval_loss": 1e9, "output_file": str(path)}, factory=factory
    )
    try:
        cb.on_setup(_setup_trainer())
        loop.run(resume=False)
    finally:
        _drop_mllog_handlers()
    # the second barrier ends the warm-up
    assert order == ["barrier", "late rank passed", "open", "barrier"], order
    # a check after rank 0's header would refuse
    with pytest.raises(ValueError, match=r"already holds a log"):
        MLPerfCallback().on_setup(_setup_trainer())


def test_log_exists_append_opens_the_log_without_the_barrier_before_it(
    train_ds, val_ds, tmp_path, fresh_options, monkeypatch
):
    pytest.importorskip("mlperf_logging")
    path = tmp_path / "mlperf.log"
    path.write_text(':::MLLOG {"key": "run_start"}\n')
    order = []
    _watch_barriers(monkeypatch, order)

    def factory(cfg, trainer):
        order.append("open")
        return ml.open_logger(cfg.output_file)

    loop, cb, *_ = build(
        train_ds,
        val_ds,
        mlperf={"target_eval_loss": 1e9, "output_file": str(path), "log_exists": "append"},
        factory=factory,
    )
    try:
        loop.run(resume=False)
    finally:
        _drop_mllog_handlers()
    assert order == ["open", "barrier"], order  # only the barrier that ends the warm-up


@pytest.mark.parametrize(
    "schedule, assigned_later, declared",
    [(("linear_warmup", 3), None, 3), (("constant", 0), 3, 0), (("constant", 0), None, 0)],
)
def test_the_header_declares_the_warmup_the_schedule_applies(
    train_ds, val_ds, fresh_options, schedule, assigned_later, declared
):
    loop, cb, logger, *_ = build(train_ds, val_ds, schedule=schedule)
    if assigned_later is not None:
        # ``EngineConfig`` refuses warmup_steps > 0 with a schedule that has no warm-up, so only a field assigned after the
        # build can hold that pair; the scheduler was built without a warm-up, and the header has to say so as well
        loop.engine.config.warmup_steps = assigned_later
    cb.on_train_begin(loop)
    lrs = [loop.engine.lr_scheduler_step() for _ in range(4)]
    event = next(e for e in logger.events if e["key"] == "opt_learning_rate_warmup_steps")
    assert event["value"] == declared
    assert (lrs[0] < lrs[-1]) == (declared > 0)  # a declared warm-up ramps the rate up; none: it is constant
