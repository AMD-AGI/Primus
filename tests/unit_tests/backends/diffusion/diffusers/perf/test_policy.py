###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_perf``: the resolved-policy table, explicit-wins, pinning and refusal paths (CPU, no model)."""

import json

import pytest

from primus.backends.diffusion.diffusers import components, options
from primus.backends.diffusion.diffusers.perf import policy as pp

FSDP = pp.Facts(fsdp=True)
SINGLE = pp.Facts(fsdp=False)


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()  # every component declares its keys
    yield


def load(**sections):
    options.load(sections)
    options.validate()
    pp.validate()


def table(res):
    return {k: i.value for k, i in res.items.items()}


# ------------------------------------------------------------------ conservative = today
def test_conservative_is_the_legacy_table_and_equals_an_absent_key():
    load()
    absent = pp.resolve(FSDP, {})
    load(primus_diffusion_perf={"policy": "conservative"})
    cons = pp.resolve(FSDP, {})
    assert absent.policy == cons.policy == "conservative"
    assert absent.policy_source == "default" and cons.policy_source == "explicit"
    assert table(absent) == table(cons) == pp.LEGACY
    assert {i.source for k, i in cons.items.items() if k != pp.K_SYNC} == {"default"}
    assert absent.record()["values"] == cons.record()["values"]


def test_conservative_injects_nothing():
    load(
        primus_diffusion_perf={"policy": "conservative"},
        primus_diffusion_parallel={"activation_checkpointing": True},
    )
    before = options.loaded_sections()
    pp.apply(pp.resolve(FSDP, {}))
    assert options.loaded_sections() == before


def test_conservative_with_explicit_values_reports_them_as_explicit():
    load(
        primus_diffusion_perf={"policy": "conservative"}, primus_diffusion_parallel={"bf16_all_gather": True}
    )
    res = pp.resolve(FSDP, {"optimizer": {"impl": "local_shard"}})
    assert res.value(pp.K_BF16) == "all" and res.items[pp.K_BF16].source == "explicit"
    assert res.value(pp.K_IMPL) == "local_shard"
    assert res.value(pp.K_FOLD) is False  # conservative never folds unless asked


# ------------------------------------------------------------------ performance table
def test_performance_resolves_every_default():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(FSDP, {})
    assert table(res) == {
        pp.K_BF16: "blocks",
        pp.K_ROOT: False,
        pp.K_UNITS: [-1],
        pp.K_IMPL: "auto",
        pp.K_FOLD: True,
        pp.K_COMPILE: True,
        pp.K_SYNC: False,  # the default does not combine sync-free with compile (see below)
    }
    assert res.items[pp.K_SYNC].source == "pinned"
    assert set(res.pinned()) == {pp.K_SYNC}


def test_compile_default_is_on_under_performance():
    assert pp.COMPILE_DEFAULT_ON is True  # the default assumes the blocks compile without graph breaks
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(FSDP, {}).items[pp.K_COMPILE]
    assert item.value is True and item.source == "policy"


def test_compile_default_can_be_switched_back_off_by_the_constant(monkeypatch):
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", False)
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(FSDP, {}).items[pp.K_COMPILE]
    assert item.value is False and "COMPILE_DEFAULT_ON" in item.note


def test_compile_default_is_pinned_off_when_keep_ffn_up_is_set():
    load(
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_parallel={"activation_checkpointing": True, "keep_ffn_up_outputs": True},
    )
    res = pp.resolve(FSDP, {})
    assert res.value(pp.K_COMPILE) is False and pp.K_COMPILE in res.pinned()
    assert "keep_ffn_up_outputs" in res.items[pp.K_COMPILE].note
    pp.apply(res)
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    assert selective_ac.keep_options() == (False, True)  # no refusal: compile is off


def test_compile_default_is_pinned_off_when_quantized_but_explicit_true_is_honoured():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(pp.Facts(fsdp=True, quantized=True), {})
    item = res.items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned" and "quantized" in item.note
    assert "compile" in item.note
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": True})
    item = pp.resolve(pp.Facts(fsdp=True, quantized=True), {}).items[pp.K_COMPILE]
    assert item.value is True and item.source == "explicit"
    load(primus_diffusion_perf={"policy": "performance"})
    assert pp.resolve(pp.Facts(fsdp=True), {}).items[pp.K_COMPILE].value is True  # bf16 unchanged


def test_explicit_compile_with_keep_ffn_up_is_still_refused():
    load(
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_compile={"enable": True},
        primus_diffusion_parallel={"activation_checkpointing": True, "keep_ffn_up_outputs": True},
    )
    pp.apply(pp.resolve(FSDP, {}))
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    with pytest.raises(ValueError, match="compile"):
        selective_ac.keep_options()


def test_compile_default_stays_on_with_keep_attention_only():
    load(
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_parallel={"activation_checkpointing": True, "keep_self_attention_outputs": True},
    )
    assert pp.resolve(FSDP, {}).value(pp.K_COMPILE) is True


def test_the_default_pins_sync_free_off_while_compile_is_on():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(FSDP, {})
    assert res.value(pp.K_COMPILE) is True and res.value(pp.K_SYNC) is False
    assert pp.K_SYNC in res.pinned() and "compile" in res.items[pp.K_SYNC].note
    pp.apply(res)
    assert (
        options.flag(pp.K_COMPILE) is True
    )  # compile is injected; sync-free is read from the resolved record


def test_sync_free_default_is_on_when_compile_is_off():
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": False})
    res = pp.resolve(FSDP, {})
    assert res.value(pp.K_COMPILE) is False and res.items[pp.K_COMPILE].source == "explicit"
    assert res.value(pp.K_SYNC) is True and res.items[pp.K_SYNC].source == "policy"
    assert res.pinned() == {}


def test_explicit_sync_free_wins_next_to_compile():
    load(primus_diffusion_perf={"policy": "performance", "sync_free": True})
    res = pp.resolve(FSDP, {})
    assert res.value(pp.K_COMPILE) is True and res.items[pp.K_COMPILE].source == "policy"
    assert res.value(pp.K_SYNC) is True and res.items[pp.K_SYNC].source == "explicit"
    assert res.pinned() == {}


def test_non_fsdp_run_pins_the_compile_default_off():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(SINGLE, {})
    assert res.value(pp.K_COMPILE) is False and pp.K_COMPILE in res.pinned()
    assert "single process" in res.items[pp.K_COMPILE].note
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": True})
    assert pp.resolve(SINGLE, {}).value(pp.K_COMPILE) is True  # an explicit enable still wins


def test_apply_injects_the_defaults_and_marks_them_not_explicit(monkeypatch):
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", True)
    load(primus_diffusion_perf={"policy": "performance"})
    pp.apply(pp.resolve(FSDP, {}))
    assert options.get(pp.K_BF16) == "blocks" and options.get(pp.K_UNITS) == [-1]
    assert options.get(pp.K_ROOT) is False and options.get(pp.K_COMPILE) is True
    for key in (pp.K_BF16, pp.K_ROOT, pp.K_UNITS, pp.K_COMPILE):
        assert not options.explicit(key)
    # a second resolution over the same options sees only what the user set: the same table again
    assert table(pp.resolve(FSDP, {})) == table(pp.resolve(FSDP, {}))
    assert pp.resolve(FSDP, {}).items[pp.K_BF16].source == "policy"
    options.validate()  # the injected keys are declared ones


def test_injection_does_not_write_into_the_callers_mapping():
    section = {"policy": "performance"}
    params = {
        "primus_diffusion_perf": section,
        "primus_diffusion_parallel": {"activation_checkpointing": True},
    }
    options.load(params)
    pp.apply(pp.resolve(FSDP, {}))
    assert params["primus_diffusion_parallel"] == {"activation_checkpointing": True}


def test_no_fsdp_marks_the_fsdp_knobs_inert():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(SINGLE, {})
    for key in (pp.K_BF16, pp.K_ROOT, pp.K_UNITS):
        assert res.items[key].source == "policy" and "inert" in res.items[key].note


def test_no_fsdp_marks_an_explicit_fsdp_knob_inert_and_keeps_its_source():
    """An explicit ``bf16_all_gather: blocks`` at one rank is inert too (nothing is gathered): the note says so, the
    source stays explicit (the MLPerf comm disclosure reads the note)."""
    load(
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_parallel={"bf16_all_gather": "blocks"},
    )
    res = pp.resolve(SINGLE, {})
    item = res.items[pp.K_BF16]
    assert item.value == "blocks" and item.source == "explicit"
    assert "inert" in res.record()["notes"][pp.K_BF16]
    assert res.record()["sources"][pp.K_BF16] == "explicit"
    # with FSDP the same explicit value carries no inert note
    assert pp.K_BF16 not in pp.resolve(FSDP, {}).record()["notes"]


# ------------------------------------------------------------------ explicit always wins
@pytest.mark.parametrize(
    "section,key,value,path,expected",
    [
        ("primus_diffusion_parallel", "bf16_all_gather", False, pp.K_BF16, "off"),
        ("primus_diffusion_parallel", "bf16_all_gather", True, pp.K_BF16, "all"),
        ("primus_diffusion_parallel", "reshard_root_after_forward", True, pp.K_ROOT, True),
        ("primus_diffusion_parallel", "no_reshard_units", [0, 1], pp.K_UNITS, [0, 1]),
        ("primus_diffusion_parallel", "no_reshard_units", [], pp.K_UNITS, []),
        ("primus_diffusion_perf", "fold_grad_clip", False, pp.K_FOLD, False),
        ("primus_diffusion_compile", "enable", False, pp.K_COMPILE, False),
        ("primus_diffusion_compile", "enable", True, pp.K_COMPILE, True),
    ],
)
def test_explicit_option_wins_over_the_performance_default(monkeypatch, section, key, value, path, expected):
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", True)
    cfg = {"primus_diffusion_perf": {"policy": "performance"}}
    cfg.setdefault(section, {}).update({key: value})
    load(**cfg)
    res = pp.resolve(FSDP, {})
    assert res.value(path) == expected and res.items[path].source == "explicit"
    pp.apply(res)
    assert options.get(path) == value or options.get(path) == expected  # not overwritten by the policy


def test_explicit_optimizer_impl_wins_and_decides_the_fold():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(FSDP, {"optimizer": {"impl": "torch"}})
    assert res.value(pp.K_IMPL) == "torch" and res.items[pp.K_IMPL].source == "explicit"
    assert res.items[pp.K_FOLD].source == "pinned" and "foreach" in res.items[pp.K_FOLD].note
    assert res.value(pp.K_FOLD) is False
    res = pp.resolve(FSDP, {"optimizer": {"impl": "fused"}})
    assert res.value(pp.K_IMPL) == "fused" and res.value(pp.K_FOLD) is True


# ------------------------------------------------------------------ refusal and pinning paths
def test_validate_refuses_bad_values():
    components.load_all()
    options.load({"primus_diffusion_perf": {"policy": "fast"}})
    with pytest.raises(ValueError, match="policy must be one of"):
        pp.validate()
    options.load({"primus_diffusion_perf": {"policy": "performance", "fold_grad_clip": "maybe"}})
    with pytest.raises(ValueError, match="fold_grad_clip"):
        pp.validate()
    options.load({"primus_diffusion_perf": {"polcy": "performance"}})
    with pytest.raises(ValueError, match="polcy"):  # an undeclared key fails the generic check
        options.validate()


def test_sync_free_default_is_on_under_performance_without_compile():
    assert pp.SYNC_FREE_DEFAULT_ON is True  # the default assumes no failed condition and no per-block compile
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": False})
    item = pp.resolve(FSDP, {}).items[pp.K_SYNC]
    assert item.value is True and item.source == "policy"


def test_sync_free_default_switches_off_with_one_constant(monkeypatch):
    monkeypatch.setattr(pp, "SYNC_FREE_DEFAULT_ON", False)
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(FSDP, {}).items[pp.K_SYNC]
    assert item.value is False and item.source == "policy" and "SYNC_FREE_DEFAULT_ON" in item.note
    load(primus_diffusion_perf={"policy": "conservative"})  # conservative never turns it on
    assert pp.resolve(FSDP, {}).value(pp.K_SYNC) is False


def test_sync_free_default_is_pinned_off_when_its_condition_fails(monkeypatch):
    monkeypatch.setattr(pp, "SYNC_FREE_DEFAULT_ON", True)
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(FSDP, {"optimizer": {"impl": "torch"}})
    assert (
        res.value(pp.K_SYNC) is False
        and pp.K_SYNC in res.pinned()
        and "found_inf" in res.items[pp.K_SYNC].note
    )
    res = pp.resolve(pp.Facts(fsdp=True, spike_skip=True), {})
    assert (
        res.value(pp.K_SYNC) is False
        and pp.K_SYNC in res.pinned()
        and "spike_action" in res.items[pp.K_SYNC].note
    )


@pytest.mark.parametrize("policy", ["performance", "conservative"])
def test_explicit_sync_free_wins_and_a_failed_condition_is_an_error(policy):
    load(primus_diffusion_perf={"policy": policy, "sync_free": True})
    if policy == "conservative":  # its impl is torch: name an impl, as for the fold
        with pytest.raises(ValueError, match="found_inf"):
            pp.resolve(FSDP, {})
    fused = {"optimizer": {"impl": "fused"}}
    res = pp.resolve(FSDP, fused)
    assert res.value(pp.K_SYNC) is True and res.items[pp.K_SYNC].source == "explicit"
    with pytest.raises(ValueError, match="found_inf"):
        pp.resolve(FSDP, {"optimizer": {"impl": "torch"}})
    with pytest.raises(ValueError, match="spike_action"):
        pp.resolve(pp.Facts(fsdp=True, spike_skip=True), fused)
    load(primus_diffusion_perf={"policy": policy, "sync_free": False})
    assert pp.resolve(FSDP, {}).items[pp.K_SYNC].source == "explicit"
    assert pp.resolve(FSDP, {}).value(pp.K_SYNC) is False


def test_sync_census_modes_are_validated():
    load(primus_diffusion_perf={"sync_census": "warn"})
    assert pp.census_mode() == "warn"
    with pytest.raises(ValueError, match="sync_census"):
        load(primus_diffusion_perf={"sync_census": "loud"})
    with pytest.raises(ValueError, match="sync_free"):
        load(primus_diffusion_perf={"sync_free": "maybe"})


def test_fold_true_with_the_foreach_optimizer_is_refused():
    load(primus_diffusion_perf={"policy": "conservative", "fold_grad_clip": True})
    with pytest.raises(ValueError, match="grad_scale"):
        pp.resolve(FSDP, {})  # impl is torch by default
    assert pp.resolve(FSDP, {"optimizer": {"impl": "local_shard"}}).value(pp.K_FOLD) is True


def test_quantized_run_pins_the_bf16_gather(monkeypatch):
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(pp.Facts(fsdp=True, quantized=True), {})
    item = res.items[pp.K_BF16]
    assert item.value == "off" and item.source == "pinned" and "quantized" in item.note
    assert pp.K_BF16 in res.pinned()
    pp.apply(res)
    assert options.get(pp.K_BF16) is None  # nothing injected for a pinned knob


def test_cp_pins_compile_off_when_the_default_is_on(monkeypatch):
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", True)
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(pp.Facts(fsdp=True, cp=2), {}).items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned" and "sp_size 2" in item.note


def test_model_without_wrap_units_pins_compile_off(monkeypatch):
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", True)
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(pp.Facts(fsdp=True, has_wrap_units=False), {}).items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned"


def test_explicit_compile_with_cp_is_still_refused():
    from primus.backends.diffusion.diffusers.compile.config import (
        check_context_parallel,
    )

    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": True})
    assert pp.resolve(pp.Facts(fsdp=True, cp=2), {}).value(pp.K_COMPILE) is True  # explicit wins here ...
    with pytest.raises(
        ValueError, match="context parallelism"
    ):  # ... and the setup check refuses it as today
        check_context_parallel(2)


def test_set_runtime_records_the_engine_decision():
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": False})
    res = pp.resolve(FSDP, {})
    res.set_runtime(pp.K_IMPL, "auto -> local_shard: FSDP2", value="local_shard")
    res.set_runtime(pp.K_FOLD, "no fused kernel", value=False, pin=True)
    rec = res.record()
    assert rec["values"][pp.K_IMPL] == "local_shard" and rec["sources"][pp.K_IMPL] == "policy"
    assert rec["pinned"] == {pp.K_FOLD: "no fused kernel"}


def test_record_is_json_ready_and_logged_lines_name_every_knob():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(FSDP, {})
    rec = json.loads(json.dumps(res.record()))
    assert rec["policy"] == "performance" and set(rec["values"]) == set(pp.LEGACY)
    text = "\n".join(res.log_lines())
    assert all(k in text for k in pp.LEGACY)


def test_model_without_wrap_units_pins_the_last_unit_default_and_injects_nothing():
    load(primus_diffusion_perf={"policy": "performance"})
    res = pp.resolve(pp.Facts(fsdp=True, has_wrap_units=False), {})
    item = res.items[pp.K_UNITS]
    assert item.value == [] and item.source == "pinned" and "no fsdp_wrap_units" in item.note
    assert pp.K_UNITS in res.record()["pinned"]
    pp.apply(res)
    assert options.get(pp.K_UNITS) is None
