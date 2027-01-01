###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The perf policy through the trainer on the tiny Wan (CPU): ``conservative`` (and an absent key) reproduces the old
defaults bit for bit, ``performance`` resolves and records its table, explicit options win, the record reaches
``run_summary.json`` and the checkpoint, and the table is logged once."""

import json

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    trainer as trainer_mod,
)
from tests.unit_tests.backends.diffusion.diffusers.trainer.test_trainer import (  # noqa: E402,F401
    _args,
    _trainer,
    tiny_source,
)


def run(tmp_path, fresh_options, tiny_source, steps=6, save_steps=0, **extra):
    extra.setdefault(
        "training", {"steps": steps, "output_dir": str(tmp_path / "out"), "save_steps": save_steps}
    )
    extra.setdefault("primus_diffusion_metrics", {"memory": False})
    t = _trainer(_args(tmp_path, **extra))
    t.setup()
    t.init()
    t.train()
    return t


def history(t):
    return [(m["loss"], m["grad_norm"]) for m in t.loop.history]


def state(t):
    return {k: v.clone() for k, v in t.engine.module.state_dict().items()}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_conservative_and_an_absent_key_are_bitwise_the_old_defaults(tmp_path, fresh_options, tiny_source):
    absent = run(tmp_path / "a", fresh_options, tiny_source)
    loaded_absent = options.loaded_sections()
    cons = run(tmp_path / "b", fresh_options, tiny_source, primus_diffusion_perf={"policy": "conservative"})
    loaded_cons = options.loaded_sections()
    # the effective table is the old behaviour ...
    assert absent.perf.record()["values"] == cons.perf.record()["values"] == pp.LEGACY | {pp.K_IMPL: "torch"}
    assert absent.perf.policy_source == "default" and cons.perf.policy_source == "explicit"
    assert absent.engine.optimizer_impl == "torch" and not absent.engine.fold_grad_clip
    assert (
        type(absent.engine.optimizer) is torch.optim.AdamW
        and absent.engine.optimizer.param_groups[0]["fused"] is None
    )
    # ... no option was injected (the sections differ only by the perf section the second run declared) ...
    assert {k: v for k, v in loaded_cons.items() if k != "primus_diffusion_perf"} == loaded_absent
    # ... and the training itself is bit for bit the same
    assert history(absent) == history(cons) and same(state(absent), state(cons))


def test_performance_resolves_its_table_and_trains(tmp_path, fresh_options, tiny_source):
    t = run(tmp_path, fresh_options, tiny_source, primus_diffusion_perf={"policy": "performance"})
    rec = t.engine.perf_record
    assert rec["policy"] == "performance"
    assert (
        rec["values"][pp.K_IMPL] == "fused" and "auto -> fused" in rec["notes"][pp.K_IMPL]
    )  # CPU: plain tensors
    assert rec["values"][pp.K_FOLD] is True and t.engine.fold_grad_clip
    assert rec["values"][pp.K_BF16] == "blocks" and rec["values"][pp.K_SYNC] is True
    assert rec["values"][pp.K_COMPILE] is False  # single process: the compile default is pinned off
    assert set(rec["pinned"]) == {pp.K_COMPILE}
    assert len(t.loop.history) == 6 and all(m["loss"] == m["loss"] for m in t.loop.history)


@pytest.mark.parametrize("max_norm,exact", [(1e9, True), (1e-3, False)], ids=["not-clipping", "clipping"])
def test_folded_clip_through_the_trainer(tmp_path, fresh_options, tiny_source, max_norm, exact):
    """performance with the fold against the same run with the fold overridden off: bitwise when not clipping, 1e-6
    relative on the 6-step loss history when clipping."""
    optimizer = {"lr": 1e-3, "max_grad_norm": max_norm}
    fold = run(
        tmp_path / "f",
        fresh_options,
        tiny_source,
        optimizer=optimizer,
        primus_diffusion_perf={"policy": "performance"},
    )
    plain = run(
        tmp_path / "p",
        fresh_options,
        tiny_source,
        optimizer=optimizer,
        primus_diffusion_perf={"policy": "performance", "fold_grad_clip": False},
    )
    assert fold.engine.fold_grad_clip and not plain.engine.fold_grad_clip
    assert plain.perf.items[pp.K_FOLD].source == "explicit"
    if exact:
        assert history(fold) == history(plain) and same(state(fold), state(plain))
    else:
        assert any(g > max_norm for _, g in history(plain))  # it clipped
        for (a, _), (b, _) in zip(history(fold), history(plain)):
            assert abs(a - b) <= 1e-6 * abs(a)


def test_an_explicit_optimizer_impl_wins_and_pins_the_fold(tmp_path, fresh_options, tiny_source):
    t = run(
        tmp_path,
        fresh_options,
        tiny_source,
        optimizer={"lr": 1e-3, "impl": "torch"},
        primus_diffusion_perf={"policy": "performance"},
    )
    rec = t.engine.perf_record
    assert rec["values"][pp.K_IMPL] == "torch" and rec["sources"][pp.K_IMPL] == "explicit"
    assert pp.K_FOLD in rec["pinned"] and not t.engine.fold_grad_clip
    assert (
        type(t.engine.optimizer) is torch.optim.AdamW and t.engine.optimizer.param_groups[0]["fused"] is None
    )


def test_run_summary_and_checkpoint_carry_the_resolved_policy(tmp_path, fresh_options, tiny_source):
    t = run(
        tmp_path,
        fresh_options,
        tiny_source,
        steps=3,
        save_steps=3,
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_metrics={"memory": False, "throughput": True},
    )
    summary = json.loads((tmp_path / "out" / "run_summary.json").read_text())
    assert summary["perf_policy"] == json.loads(json.dumps(t.engine.perf_record))
    assert summary["perf_policy"]["policy"] == "performance"
    assert summary["options"]["primus_diffusion_perf"] == {"policy": "performance"}  # what the user wrote
    meta = torch.load(tmp_path / "out" / "step_3" / "trainer_state.pt", weights_only=False)
    assert meta["perf_policy"] == t.engine.perf_record


def test_the_resolved_table_is_logged_once(tmp_path, fresh_options, tiny_source, monkeypatch):
    lines = []
    monkeypatch.setattr(trainer_mod, "log_rank_0", lines.append)
    run(tmp_path, fresh_options, tiny_source, primus_diffusion_perf={"policy": "performance"})
    headers = [x for x in lines if x.startswith("[diffusers] perf policy:")]
    assert headers == ["[diffusers] perf policy: performance (explicit)"]
    knobs = [x for x in lines if pp.K_BF16 in x and "blocks" in x]
    assert len(knobs) == 1


def test_a_bad_policy_fails_at_setup(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path, primus_diffusion_perf={"policy": "turbo"}))
    with pytest.raises(ValueError, match="policy must be one of"):
        t.setup()


def test_explicit_sync_free_with_the_foreach_optimizer_fails_at_setup(tmp_path, fresh_options, tiny_source):
    t = _trainer(
        _args(
            tmp_path,
            optimizer={"lr": 1e-3, "impl": "torch"},
            primus_diffusion_perf={"policy": "conservative", "sync_free": True},
        )
    )
    with pytest.raises(ValueError, match="found_inf"):
        t.setup()


def test_explicit_sync_free_with_a_skip_spike_guard_fails_at_setup(tmp_path, fresh_options, tiny_source):
    t = _trainer(
        _args(
            tmp_path,
            optimizer={"lr": 1e-3, "impl": "fused"},
            primus_diffusion_perf={"sync_free": True},
            primus_diffusion_resilience={"spike_factor": 3.0, "spike_action": "skip"},
        )
    )
    with pytest.raises(ValueError, match="spike_action"):
        t.setup()


def test_sync_free_through_the_trainer_is_the_sync_loop_bitwise(tmp_path, fresh_options, tiny_source):
    ref = run(tmp_path / "r", fresh_options, tiny_source, optimizer={"lr": 1e-3, "impl": "fused"})
    sf = run(
        tmp_path / "s",
        fresh_options,
        tiny_source,
        optimizer={"lr": 1e-3, "impl": "fused"},
        primus_diffusion_perf={"sync_free": True},
        primus_diffusion_metrics={"memory": False, "log_interval": 4},
    )
    assert sf.loop.sync_free and sf.engine.config.sync_free and not ref.loop.sync_free
    assert sf.perf.record()["values"][pp.K_SYNC] is True and sf.perf.items[pp.K_SYNC].source == "explicit"
    assert history(ref) == history(sf) and same(state(ref), state(sf))
    summary = json.loads((tmp_path / "s" / "out" / "run_summary.json").read_text())
    assert [row["step"] for row in summary["steps"]] == list(range(1, 7))
    assert all(
        "loss" in row and "grad_norm" in row for row in summary["steps"]
    )  # rows arrive through on_metrics
    assert summary["perf_policy"]["values"][pp.K_SYNC] is True


def test_the_policy_default_follows_the_constant_and_pins_on_a_failed_condition(
    tmp_path, fresh_options, tiny_source, monkeypatch
):
    monkeypatch.setattr(pp, "SYNC_FREE_DEFAULT_ON", True)
    on = run(tmp_path / "a", fresh_options, tiny_source, primus_diffusion_perf={"policy": "performance"})
    assert on.loop.sync_free and on.perf.items[pp.K_SYNC].source == "policy"
    pinned = run(
        tmp_path / "b",
        fresh_options,
        tiny_source,
        optimizer={"lr": 1e-3, "impl": "torch"},
        primus_diffusion_perf={"policy": "performance"},
    )
    assert not pinned.loop.sync_free and pp.K_SYNC in pinned.engine.perf_record["pinned"]
    off = run(tmp_path / "c", fresh_options, tiny_source, primus_diffusion_perf={"policy": "conservative"})
    assert not off.loop.sync_free


def test_the_census_option_counts_the_syncs_of_the_run(tmp_path, fresh_options, tiny_source, monkeypatch):
    lines = []
    monkeypatch.setattr(trainer_mod, "log_rank_0", lines.append)
    run(
        tmp_path,
        fresh_options,
        tiny_source,
        optimizer={"lr": 1e-3, "impl": "fused"},
        primus_diffusion_perf={"sync_free": True, "sync_census": "count"},
    )
    census = [x for x in lines if "sync census" in x]
    assert len(census) == 1 and "steady-state violations (after step 1):" in census[0]


def test_fold_true_with_the_foreach_default_fails_at_setup(tmp_path, fresh_options, tiny_source):
    t = _trainer(_args(tmp_path, primus_diffusion_perf={"policy": "conservative", "fold_grad_clip": True}))
    with pytest.raises(ValueError, match="grad_scale"):
        t.setup()


def test_explicit_compile_with_cp_is_still_refused_under_performance(tmp_path, fresh_options, tiny_source):
    t = _trainer(
        _args(
            tmp_path,
            parallelism={"sp_size": 2},
            primus_diffusion_perf={"policy": "performance"},
            primus_diffusion_compile={"enable": True},
        )
    )
    with pytest.raises(ValueError, match="context parallelism"):
        t.setup()


def test_resume_under_another_policy_warns_and_run_summary_records_the_diff(
    tmp_path, fresh_options, tiny_source, caplog
):
    run(
        tmp_path,
        fresh_options,
        tiny_source,
        steps=2,
        save_steps=2,
        primus_diffusion_perf={"policy": "performance"},
    )
    fresh_options.reset_for_tests()
    with caplog.at_level("WARNING"):
        t = run(
            tmp_path,
            fresh_options,
            tiny_source,
            steps=4,
            save_steps=2,
            primus_diffusion_perf={"policy": "conservative"},
        )
    assert t.loop.step == 4  # resumed, not refused
    assert "different perf policy" in caplog.text
    summary = json.loads((tmp_path / "out" / "run_summary.json").read_text())
    changed = summary["perf_policy"]["resumed_diff"]["changed"]
    assert changed["policy"] == ["performance", "conservative"]
    assert changed[pp.K_BF16] == ["blocks", "off"]


def test_keep_ffn_up_with_the_performance_preset_pins_compile_off_without_refusal(
    tmp_path, fresh_options, tiny_source
):
    t = run(
        tmp_path,
        fresh_options,
        tiny_source,
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_parallel={"activation_checkpointing": True, "keep_ffn_up_outputs": True},
    )
    assert t.engine.perf_record["values"][pp.K_COMPILE] is False
    assert pp.K_COMPILE in t.engine.perf_record["pinned"]
    assert len(t.loop.history) == 6


def test_the_trainer_hands_the_precision_modes_to_the_policy(
    tmp_path, fresh_options, tiny_source, monkeypatch
):
    """``Facts`` carries the linear modes (``linear`` and the ``groups`` modes) and the fp8 attention flag, which the
    compile default reads: mxfp6 alone is evidence, anything else keeps the pin."""
    from primus.backends.diffusion.diffusers import components, models

    seen = []
    real = pp.resolve
    monkeypatch.setattr(
        trainer_mod.perf_policy,
        "resolve",
        lambda facts, sections: seen.append(facts) or real(facts, sections),
    )
    for precision, attention, modes, fp8_attention, evidence in (
        ({}, {}, (), False, False),
        ({"linear": "mxfp6"}, {}, ("mxfp6",), False, True),
        ({"linear": "mxfp6", "groups": {"x": "mxfp4"}}, {}, ("mxfp6", "mxfp4"), False, False),
        ({"linear": "mxfp6"}, {"backend": "fp8"}, ("mxfp6",), True, False),
    ):
        extra = {"primus_diffusion_perf": {"policy": "performance"}}
        if precision:
            extra["primus_diffusion_precision"] = precision
        if attention:
            extra["primus_diffusion_attention"] = attention
        args = _args(tmp_path, **extra)
        models.load_all()
        components.load_all()
        _trainer(args)._resolve_perf_policy(args)
        facts = seen[-1]
        assert (facts.quant_modes, facts.fp8_attention) == (modes, fp8_attention)
        assert facts.quantized == bool(modes or fp8_attention)
        assert facts.compile_evidence is evidence
