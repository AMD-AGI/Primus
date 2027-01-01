###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The FSDP side of the perf policy: bf16 gather for the block units with an fp32 root, root and last unit not
resharded, driven through the options the policy injects (CPU, recording ``fully_shard``)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402

PMESH = SimpleNamespace(fsdp_mesh="m", mesh="m", dims=SimpleNamespace(cp=1))


class _Toy(torch.nn.Module):
    def __init__(self, n=4, units=True):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(n))
        self._units = units

    def fsdp_wrap_units(self):
        return list(self.blocks) if self._units else []

    def activation_checkpoint_units(self):
        return list(self.blocks)


@pytest.fixture
def calls(monkeypatch):
    import torch.distributed.fsdp as tfsdp

    log = []
    monkeypatch.setattr(
        tfsdp,
        "fully_shard",
        lambda module, mesh, mp_policy, reshard_after_forward: log.append(
            (module, mp_policy, reshard_after_forward)
        ),
    )
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: PMESH)
    return log


def run_policy(model, policy, monkeypatch, sections=None, facts=None):
    """Resolve the policy over ``sections`` and run the FSDP build hook the trainer runs."""
    components.load_all()
    options.load({"primus_diffusion_perf": {"policy": policy}, **(sections or {})})
    options.validate()
    pp.apply(pp.resolve(facts or pp.Facts(fsdp=True), {}))
    hook = fsdp.FsdpBuildHook()
    assert hook.applies(model, None)
    return hook.apply(model, SimpleNamespace(autocast_dtype=torch.bfloat16))


def by_module(calls):
    return {id(c[0]): c for c in calls}


def test_performance_gathers_blocks_in_bf16_and_keeps_the_root_fp32(calls, fresh_options, monkeypatch):
    model = _Toy()
    run_policy(model, "performance", monkeypatch)
    got = by_module(calls)
    assert [got[id(b)][1].param_dtype for b in model.blocks] == [torch.bfloat16] * 4
    assert got[id(model)][1].param_dtype is None  # the root (embedders, final norm) stays an fp32 gather
    assert all(c[1].reduce_dtype == torch.float32 and c[1].cast_forward_inputs is False for c in calls)


def test_performance_does_not_reshard_the_root_and_the_last_unit(calls, fresh_options, monkeypatch):
    model = _Toy()
    run_policy(model, "performance", monkeypatch)
    got = by_module(calls)
    assert [got[id(b)][2] for b in model.blocks] == [True, True, True, False]
    assert got[id(model)][2] is False


def test_conservative_is_the_old_call_exactly(calls, fresh_options, monkeypatch):
    model = _Toy()
    run_policy(model, "conservative", monkeypatch)
    assert [c[2] for c in calls] == [True] * 5
    assert all(c[1].param_dtype is None and c[1].reduce_dtype == torch.float32 for c in calls)


def test_explicit_options_win_per_knob(calls, fresh_options, monkeypatch):
    model = _Toy()
    run_policy(
        model,
        "performance",
        monkeypatch,
        {
            "primus_diffusion_parallel": {
                "bf16_all_gather": False,
                "reshard_root_after_forward": True,
                "no_reshard_units": [0],
            }
        },
    )
    got = by_module(calls)
    assert all(c[1].param_dtype is None for c in calls)
    assert [got[id(b)][2] for b in model.blocks] == [False, True, True, True] and got[id(model)][2] is True


def test_explicit_true_gathers_the_root_in_bf16_too(calls, fresh_options, monkeypatch):
    model = _Toy()
    run_policy(model, "conservative", monkeypatch, {"primus_diffusion_parallel": {"bf16_all_gather": True}})
    assert all(c[1].param_dtype == torch.bfloat16 for c in calls)


def test_blocks_through_apply_fsdp_directly(calls):
    model = _Toy()
    fsdp.apply_fsdp(model, PMESH, autocast_dtype=torch.bfloat16, bf16_all_gather="blocks")
    got = by_module(calls)
    assert got[id(model.blocks[0])][1].param_dtype == torch.bfloat16 and got[id(model)][1].param_dtype is None


def test_blocks_without_autocast_dtype_changes_nothing(calls):
    fsdp.apply_fsdp(_Toy(), PMESH, autocast_dtype=None, bf16_all_gather="blocks")
    assert all(c[1].param_dtype is None for c in calls)


def test_negative_unit_index_counts_from_the_end_and_is_range_checked(calls):
    model = _Toy()
    fsdp.apply_fsdp(model, PMESH, no_reshard_units=frozenset({-1, -4}))
    got = by_module(calls)
    assert [got[id(b)][2] for b in model.blocks] == [False, True, True, False]
    with pytest.raises(ValueError, match="out of range"):
        fsdp.apply_fsdp(_Toy(), PMESH, no_reshard_units=frozenset({-5}))


def test_policy_default_last_unit_is_dropped_for_a_model_without_units(
    calls, fresh_options, monkeypatch, caplog
):
    model = _Toy(units=False)
    run_policy(model, "performance", monkeypatch)
    assert [c[2] for c in calls] == [False]  # only the root, which the policy does not reshard
    assert any("no fsdp_wrap_units" in r.getMessage() for r in caplog.records)


def test_explicit_last_unit_of_a_model_without_units_still_raises(calls, fresh_options, monkeypatch):
    with pytest.raises(ValueError, match="out of range"):
        run_policy(
            _Toy(units=False),
            "performance",
            monkeypatch,
            {"primus_diffusion_parallel": {"no_reshard_units": [-1]}},
        )


def test_bf16_gather_values_are_validated():
    assert [fsdp.bf16_gather_mode(v) for v in (None, False, True, "blocks", "false", "true")] == [
        "off",
        "off",
        "all",
        "blocks",
        "off",
        "all",
    ]
    with pytest.raises(ValueError, match="bf16_all_gather"):
        fsdp.bf16_gather_mode("half")


def test_the_policys_injected_keys_do_not_warn_without_fsdp(fresh_options, monkeypatch, caplog):
    import logging

    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: None)
    components.load_all()
    options.load({"primus_diffusion_perf": {"policy": "performance"}})
    pp.apply(pp.resolve(pp.Facts(fsdp=False), {}))
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not fsdp.FsdpBuildHook().applies(_Toy(), None)
    assert not caplog.records  # a policy default is not a user option that gets ignored


@pytest.mark.parametrize("policy,root_reshards", [("conservative", True), ("performance", False)])
def test_blank_reshard_root_after_forward_is_unset_not_false(
    calls, fresh_options, monkeypatch, policy, root_reshards
):
    """``reshard_root_after_forward: ""`` follows reshard_after_forward (conservative) or the policy default."""
    model = _Toy()
    run_policy(model, policy, monkeypatch, {"primus_diffusion_parallel": {"reshard_root_after_forward": ""}})
    assert by_module(calls)[id(model)][2] is root_reshards
    res = pp.resolve(pp.Facts(fsdp=True), {})
    assert res.items[pp.K_ROOT].source != "explicit"


def test_wrap_units_that_are_not_modules_are_refused():
    class Names(torch.nn.Module):
        def fsdp_wrap_units(self):
            return ["blocks.0", "blocks.1"]

    with pytest.raises(TypeError, match="must return nn.Module objects"):
        fsdp._units(Names(), "fsdp_wrap_units")
