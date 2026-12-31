###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan 2.2 A14B through ``DiffusersTrainer`` on CPU: the expert window reaches the sampler, loss is finite, a run saves
and resumes its own expert and refuses the other one, and 2 ranks agree on the expert (gloo)."""

import json
import math
import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan.a14b import (  # noqa: E402
    HIGH_NOISE,
    LOW_NOISE,
    PrimusWan22A14BTransformer,
)
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    DiffusersTrainer,
    data_source,
    register_data_source,
)
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    write_dataset,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.trainer import (  # noqa: E402
    wan22_fsdp_worker,
    wan22_zero1_resume_worker,
)

B = 0.875


def _model_dir(tmp_path):
    torch.manual_seed(0)
    PrimusWan22A14BTransformer(**tm.WAN_CONFIG).save_pretrained(tmp_path / "model")  # a bare expert directory


def _args(tmp_path, stage, steps=3, out="out", **extra):
    _model_dir(tmp_path)
    params = {
        "model": {
            "name": "wan2_2_a14b",
            "impl": "diffusers",
            "config": {
                "load_from_pretrained_path": str(tmp_path / "model"),
                "stage": stage,
                "boundary_ratio": B,
            },
        },
        "training": {"steps": steps, "output_dir": str(tmp_path / out), "save_steps": 3},
        "data": {"source": "tiny"},
        "optimizer": {"lr": 1e-3},
        "primus_diffusion_objective": {"timestep_scheme": "shifted", "shift": 3.0},
    }
    mode = extra.pop("sigma_window_mode", None)
    if mode is not None:
        params["model"]["config"]["sigma_window_mode"] = mode
    params.update(extra)
    b = DiffusersArgBuilder()
    b.update(params)
    return b.finalize()


@pytest.fixture
def tiny_source():
    def factory(model, config):
        def make(i):
            x0, _, cond = tm.wan_batch(seed=i % 2)
            return {"latents": x0, "conditioning": cond}

        return CallableSource(make)

    from primus.backends.diffusion.diffusers import components

    components.load_all()
    saved = dict(data_source._SOURCES)
    register_data_source("tiny", factory)
    yield
    data_source._SOURCES.clear()
    data_source._SOURCES.update(saved)


def _trainer(args):
    t = DiffusersTrainer.__new__(DiffusersTrainer)  # skip the Primus runtime constructor
    t.backend_args, t.loop, t.engine = args, None, None
    return t


def _spy(trainer):
    """Record every timestep the model runs on (the contract's sigma in [0, 1])."""
    base = trainer.engine._base_model()
    seen = []
    real = base.predict

    def predict(latents, timestep, conditioning, guidance=None):
        seen.append(timestep.detach().float().cpu())
        return real(latents, timestep, conditioning, guidance)

    base.predict = predict
    return seen


@pytest.mark.parametrize("stage,window", [(HIGH_NOISE, (B, 1.0)), (LOW_NOISE, (0.0, B))])
def test_trains_only_inside_the_expert_window_with_finite_loss(
    tmp_path, fresh_options, tiny_source, stage, window
):
    t = _trainer(_args(tmp_path, stage))
    t.setup()
    t.init()
    s = t.profile.sampler
    assert (s.sigma_min, s.sigma_max, s.truncate) == (window[0], window[1], True)
    seen = _spy(t)
    t.train()
    sigma = torch.cat(seen)
    assert sigma.numel() == 3 * 2 and sigma.min() >= window[0] and sigma.max() <= window[1]
    assert t.loop.step == 3 and all(math.isfinite(m["loss"]) for m in t.loop.history)
    assert (tmp_path / "out" / "step_3" / "COMPLETE").exists()
    final = t.engine._base_model()
    assert isinstance(final, PrimusWan22A14BTransformer) and final.stage == stage


def test_init_gives_each_data_parallel_rank_its_own_forward_stream_after_the_build(
    tmp_path, fresh_options, tiny_source, monkeypatch
):
    """The weights and adapters are built from one seed on every rank; the stream the steps draw from (LoRA dropout) is
    seeded afterwards, once per data-parallel rank."""
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine

    events = []
    real_seed, real_init = torch.manual_seed, DiffusersEngine.initialize
    monkeypatch.setattr(torch, "manual_seed", lambda n: events.append(("seed", int(n))) or real_seed(n))
    monkeypatch.setattr(
        DiffusersEngine, "initialize", lambda self: events.append(("initialize",)) or real_init(self)
    )
    t = _trainer(
        _args(tmp_path, HIGH_NOISE, training={"steps": 3, "seed": 5, "output_dir": str(tmp_path / "o")})
    )
    t.setup()
    t.init()
    after_build = events[events.index(("initialize",)) + 1 :]
    assert after_build == [("seed", 5 + 1_000_003 + t.pmesh.dp_rank)]
    assert t.pmesh.dp_rank == 0


def test_the_forward_stream_seed_follows_the_data_parallel_rank():
    import types

    seeds = []
    fake = types.SimpleNamespace(pmesh=types.SimpleNamespace(dp_rank=3))
    real = torch.manual_seed
    try:
        torch.manual_seed = lambda n: seeds.append(int(n))
        DiffusersTrainer._seed_forward_randomness(fake, 5)
    finally:
        torch.manual_seed = real
    assert seeds == [5 + 1_000_003 + 3]


def test_wan_reference_profile_is_refused(tmp_path, fresh_options, tiny_source):
    args = _args(tmp_path, HIGH_NOISE, primus_diffusion_objective={"profile": "wan_reference"})
    with pytest.raises(ValueError, match="Wan 2.1 T2V"):
        _trainer(args).setup()


def test_missing_stage_fails_at_init(tmp_path, fresh_options, tiny_source):
    args = _args(tmp_path, HIGH_NOISE)
    del args.model["config"]["stage"]
    t = _trainer(args)
    t.setup()
    with pytest.raises(ValueError, match="stage is required"):
        t.init()


def test_the_model_build_draws_from_generators_seeded_with_training_seed(
    tmp_path, fresh_options, tiny_source, monkeypatch
):
    """``load`` of a model whose init draws from the global generators must see them seeded with ``training.seed``: a
    fresh process starts with random generators (per process, and per rank), so a run twice, or one rank against
    another, would otherwise build different weights from one config."""
    draws = []
    real_load = PrimusWan22A14BTransformer.load.__func__

    def load(cls, config, torch_dtype=None):
        draws.append(torch.rand(4))  # the first draw of an init from the global generator
        return real_load(cls, config, torch_dtype=torch_dtype)

    monkeypatch.setattr(PrimusWan22A14BTransformer, "load", classmethod(load))
    args = _args(
        tmp_path,
        HIGH_NOISE,
        training={"steps": 1, "output_dir": str(tmp_path / "out"), "save_steps": 0, "seed": 7},
    )
    for start in (111, 222):  # two processes: the generators start somewhere else each time
        torch.manual_seed(start)
        t = _trainer(args)
        t.setup()
        t.init()
        t.cleanup()
    torch.manual_seed(7)
    expected = torch.rand(4)
    assert len(draws) == 2
    assert torch.equal(draws[0], expected) and torch.equal(draws[1], expected)


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"optimizer": {"lr": 1e-3, "max_grad_norm": 0}}, r"max_grad_norm must be > 0"),
        ({"optimizer": {"lr": 1e-3, "max_grad_norm": -1.0}}, r"max_grad_norm must be > 0"),
        ({"lr_scheduler": {"type": "constant", "warmup_steps": 5}}, r"warmup_steps is 5"),
        ({"lr_scheduler": {"type": "cosine"}}, r"lr_scheduler.type must be one of"),
    ],
)
def test_a_bad_engine_option_is_refused_before_the_model_weights_load(
    tmp_path, fresh_options, tiny_source, monkeypatch, extra, match
):
    """The engine options are checked when the engine config is built. That used to happen in ``init()`` after the model
    build, so a 14B run loaded its weights before it told the user that ``max_grad_norm: 0`` is refused."""
    loads = []
    real_load = PrimusWan22A14BTransformer.load.__func__

    def load(cls, config, torch_dtype=None):
        loads.append(config)
        return real_load(cls, config, torch_dtype=torch_dtype)

    monkeypatch.setattr(PrimusWan22A14BTransformer, "load", classmethod(load))
    t = _trainer(_args(tmp_path, HIGH_NOISE, **extra))
    with pytest.raises(ValueError, match=match):
        t.setup()
        t.init()
    assert loads == [], "the model was loaded before the option was refused"


def test_resume_continues_the_same_expert_and_refuses_the_other(tmp_path, fresh_options, tiny_source):
    first = _trainer(_args(tmp_path, HIGH_NOISE, steps=3))
    first.setup()
    first.init()
    first.train()
    state = torch.load(tmp_path / "out" / "step_3" / "trainer_state.pt", weights_only=False)
    assert state["model_runtime"] == {"wan22_stage": HIGH_NOISE, "wan22_boundary_ratio": B}

    again = _trainer(_args(tmp_path, HIGH_NOISE, steps=5))  # same output_dir: resumes at step 3
    again.setup()
    again.init()
    again.train()
    assert again.loop.step == 5 and len(again.loop.history) == 2
    assert all(math.isfinite(m["loss"]) for m in again.loop.history)

    other = _trainer(_args(tmp_path, LOW_NOISE, steps=5))
    other.setup()
    other.init()
    with pytest.raises(ValueError, match="high_noise expert .* this run is low_noise"):
        other.train()


@pytest.mark.parametrize("mode,truncate", [("truncate", True), ("clamp", False)])
def test_sigma_window_mode_reaches_the_sampler_and_draws_stay_in_the_window(
    tmp_path, fresh_options, tiny_source, mode, truncate
):
    t = _trainer(_args(tmp_path, HIGH_NOISE, sigma_window_mode=mode))
    t.setup()
    t.init()
    s = t.profile.sampler
    assert (s.sigma_min, s.sigma_max, s.truncate) == (B, 1.0, truncate)
    seen = _spy(t)
    t.train()
    sigma = torch.cat(seen)
    assert sigma.min() >= B and sigma.max() <= 1.0
    assert all(math.isfinite(m["loss"]) for m in t.loop.history)


def _with_explicit_bounds(lo, hi):
    """A trainer whose profile sampler carries explicit bounds (programmatic profiles; YAML has no such option)."""
    import dataclasses

    from primus.backends.diffusion.diffusers.objectives.profiles import resolve_profile

    t = _trainer(None)
    profile = resolve_profile("generic", scheme="shifted", shift=3.0)
    t.profile = dataclasses.replace(
        profile, sampler=dataclasses.replace(profile.sampler, sigma_min=lo, sigma_max=hi)
    )
    return t


def test_explicit_sampler_bounds_are_intersected_with_the_window():
    t = _with_explicit_bounds(0.5, 0.95)
    t._apply_sigma_window(PrimusWan22A14BTransformer(**tm.WAN_CONFIG).configure_stage(HIGH_NOISE, B))
    s = t.profile.sampler
    assert (s.sigma_min, s.sigma_max, s.truncate) == (B, 0.95, True)


def test_explicit_sampler_bounds_that_miss_the_window_are_refused():
    t = _with_explicit_bounds(0.0, 0.5)
    with pytest.raises(ValueError, match="does not overlap"):
        t._apply_sigma_window(PrimusWan22A14BTransformer(**tm.WAN_CONFIG).configure_stage(HIGH_NOISE, B))


def test_final_checkpoints_of_both_experts_assemble_and_load_in_stock_diffusers(
    tmp_path, fresh_options, tiny_source
):
    from diffusers import WanTransformer3DModel

    from primus.backends.diffusion.diffusers.models.wan.a14b import assemble_pipeline

    for stage, name in ((HIGH_NOISE, "run_high"), (LOW_NOISE, "run_low")):
        t = _trainer(_args(tmp_path, stage, steps=2, out=name))
        t.setup()
        t.init()
        t.train()
        assert (tmp_path / name / "final" / "primus_wan.json").exists()
    out = assemble_pipeline(
        str(tmp_path / "pipe"),
        high_noise=str(tmp_path / "run_high" / "final"),
        low_noise=str(tmp_path / "run_low" / "final"),
    )
    index = json.loads((tmp_path / "pipe" / "model_index.json").read_text())
    assert index["boundary_ratio"] == B
    for sub in ("transformer", "transformer_2"):
        stock = WanTransformer3DModel.from_pretrained(out, subfolder=sub)
        assert set(stock.state_dict()) == set(PrimusWan22A14BTransformer(**tm.WAN_CONFIG).state_dict())
    h = WanTransformer3DModel.from_pretrained(out, subfolder="transformer").state_dict()
    lo = WanTransformer3DModel.from_pretrained(out, subfolder="transformer_2").state_dict()
    assert any(not torch.equal(h[k], lo[k]) for k in h)  # trained apart from the same init


def test_two_ranks_agree_on_the_expert_and_stay_in_the_window(tmp_path):
    if torch.cuda.is_available() and torch.cuda.device_count() < 2:
        pytest.skip("one GPU visible: the 2-rank case needs two")
    _model_dir(tmp_path)
    write_dataset(tmp_path / "data", [(64, 64, 5)] * 8, text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "result.json"
    mp.spawn(wan22_fsdp_worker.run, args=(2, port, str(tmp_path), str(out)), nprocs=2, join=True)
    res = json.loads(out.read_text())
    r0, r1 = res["ranks"]
    assert res["world"] == 2
    assert r0["stage"] == r1["stage"] == LOW_NOISE and r0["window"] == r1["window"] == [0.0, B]
    assert r0["sampler"] == r1["sampler"] == [0.0, B, True]
    for r in (r0, r1):
        assert r["n"] > 0 and r["min"] >= 0.0 and r["max"] <= B
        assert all(math.isfinite(x) for x in r["loss"])


def test_zero1_resume_continues_the_same_expert_bit_exact_and_refuses_the_other(tmp_path):
    _model_dir(tmp_path)
    write_dataset(tmp_path / "data", [(64, 64, 5)] * 8, text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "result.json"
    mp.spawn(wan22_zero1_resume_worker.run, args=(2, port, str(tmp_path), str(out)), nprocs=2, join=True)
    res = json.loads(out.read_text())
    assert res["world"] == 2
    for r in res["ranks"]:
        assert r["step"] == 5 and len(r["resumed"]) == 2 and len(r["straight"]) == 5
        assert r["resumed"] == r["straight"][3:], (r["resumed"], r["straight"])
        assert "low_noise expert" in r["other_error"] and "this run is high_noise" in r["other_error"], r[
            "other_error"
        ]
