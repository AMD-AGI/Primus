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


MXFP6 = pp.Facts(fsdp=True, quantized=True, quant_modes=("mxfp6",))


def test_compile_default_is_on_for_an_mxfp6_linear():
    """A Flux run with the MXFP6 linear (every block compiled, no recompile, no graph break) is the compile evidence for mxfp6."""
    assert pp.COMPILE_EVIDENCE_MODES == {"mxfp6"}
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(MXFP6, {}).items[pp.K_COMPILE]
    assert item.value is True and item.source == "policy" and not item.note
    pp.apply(pp.resolve(MXFP6, {}))
    assert options.get(pp.K_COMPILE) is True and not options.explicit(pp.K_COMPILE)  # injected, not explicit
    # the explicit key keeps working and keeps its source
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": True})
    assert pp.resolve(MXFP6, {}).items[pp.K_COMPILE].source == "explicit"
    # an explicit false is honoured too
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": False})
    assert pp.resolve(MXFP6, {}).items[pp.K_COMPILE].value is False


def test_conservative_stays_off_for_an_mxfp6_linear():
    load(primus_diffusion_perf={"policy": "conservative"})
    assert pp.resolve(MXFP6, {}).items[pp.K_COMPILE].value is False
    load()
    assert pp.resolve(MXFP6, {}).items[pp.K_COMPILE].value is False


@pytest.mark.parametrize(
    "modes",
    [("fp8",), ("mxfp8",), ("mxfp4",), ("mxfp6", "mxfp4"), ("mxfp6", "fp8"), ("mxfp6", "mxfp8"), ("mxfp66",)],
    ids=lambda m: "+".join(m),
)
def test_compile_default_stays_pinned_off_for_the_other_quantized_modes(modes):
    """No compile run exists on this backend for fp8 / mxfp8 / mxfp4 (nor for mxfp6 mixed with one of them through
    ``groups``, nor for an unknown mode): the pin stays, with the modes in the reason."""
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(pp.Facts(fsdp=True, quantized=True, quant_modes=modes), {}).items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned" and "quantized" in item.note
    assert str(list(modes)) in item.note and "mxfp6" in item.note
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": True})
    assert pp.resolve(pp.Facts(fsdp=True, quantized=True, quant_modes=modes), {}).value(pp.K_COMPILE) is True


def test_compile_default_stays_pinned_off_for_fp8_attention_with_mxfp6():
    load(primus_diffusion_perf={"policy": "performance"})
    facts = pp.Facts(fsdp=True, quantized=True, quant_modes=("mxfp6",), fp8_attention=True)
    item = pp.resolve(facts, {}).items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned" and "fp8 attention" in item.note
    # fp8 attention alone (no linear mode) is pinned as before
    item = pp.resolve(pp.Facts(fsdp=True, quantized=True, fp8_attention=True), {}).items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned"


def test_the_other_compile_pins_still_apply_to_an_mxfp6_linear():
    load(primus_diffusion_perf={"policy": "performance"})
    for facts, why in (
        (pp.Facts(fsdp=True, quantized=True, quant_modes=("mxfp6",), cp=2), "sp_size 2"),
        (pp.Facts(fsdp=True, quantized=True, quant_modes=("mxfp6",), sharding="ddp"), "ddp"),
        (
            pp.Facts(fsdp=True, quantized=True, quant_modes=("mxfp6",), has_wrap_units=False),
            "fsdp_wrap_units",
        ),
        (pp.Facts(fsdp=False, quantized=True, quant_modes=("mxfp6",)), "single process"),
    ):
        item = pp.resolve(facts, {}).items[pp.K_COMPILE]
        assert item.value is False and item.source == "pinned" and why in item.note


def test_the_bf16_gather_pin_is_unchanged_for_an_mxfp6_linear():
    """Only the compile pin moved: a quantized linear still pins the bf16 gather (a run sets it explicitly)."""
    load(primus_diffusion_perf={"policy": "performance"})
    item = pp.resolve(MXFP6, {}).items[pp.K_BF16]
    assert item.value == "off" and item.source == "pinned" and "quantized" in item.note


@pytest.mark.parametrize(
    "precision,want",
    [
        ({}, ()),
        ({"linear": "bf16"}, ()),
        ({"linear": "MXFP6"}, ("mxfp6",)),
        ({"linear": "mxfp6", "groups": {"qkv": "mxfp6", "text": "bf16"}}, ("mxfp6",)),
        ({"linear": "mxfp6", "groups": {"qkv": "mxfp4", "text": "bf16"}}, ("mxfp6", "mxfp4")),
        ({"linear": "fp8", "groups": {"a": "mxfp6"}}, ("fp8", "mxfp6")),
    ],
)
def test_quant_modes_are_read_from_linear_and_groups(precision, want):
    load(primus_diffusion_precision=precision) if precision else load()
    assert pp.quant_modes_from_options() == want


def test_an_fp8_forward_switch_adds_fp8_and_pins_the_compile_default_off():
    """``fprop_switch_step`` moves a forward to FP8 mid-run, a path with no compile run: ``fp8`` joins the modes (as in the
    capability request), so the ``performance`` default pins compile off; an explicit ``enable: true`` is still honoured.
    """
    switch = {"linear": "mxfp6", "fprop_switch_step": 100, "mxfp6_fprop_weight": "mxfp4"}
    load(primus_diffusion_precision=switch, primus_diffusion_perf={"policy": "performance"})
    assert pp.quant_modes_from_options() == ("mxfp6", "fp8")
    facts = pp.Facts(fsdp=True, quantized=True, quant_modes=pp.quant_modes_from_options())
    item = pp.resolve(facts, {}).items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned" and "quantized" in item.note
    load(
        primus_diffusion_precision=switch,
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_compile={"enable": True},
    )
    assert pp.resolve(facts, {}).value(pp.K_COMPILE) is True
    # off, or switching to bf16, adds nothing
    load(primus_diffusion_precision={"linear": "mxfp6", "fprop_switch_step": 0})
    assert pp.quant_modes_from_options() == ("mxfp6",)
    load(primus_diffusion_precision={"linear": "mxfp6", "fprop_switch_step": 5, "fprop_after_switch": "bf16"})
    assert pp.quant_modes_from_options() == ("mxfp6",)


def test_compile_default_is_still_pinned_off_when_quantized_and_the_modes_are_unknown():
    """A caller that sets ``quantized`` without the modes (the pre-existing signature) keeps the old pin."""
    load(primus_diffusion_perf={"policy": "performance"})
    assert not pp.Facts(fsdp=True, quantized=True).compile_evidence
    assert pp.Facts(fsdp=True, quantized=True, quant_modes=("mxfp6",)).compile_evidence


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
