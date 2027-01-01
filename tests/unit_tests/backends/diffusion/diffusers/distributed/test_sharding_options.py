###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.sharding``: which hook each value selects, the refusals  and the perf
policy's compile pin under DDP (CPU, fake mesh)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import ddp, fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402

PMESH = SimpleNamespace(fsdp_mesh="m", mesh="m", dims=SimpleNamespace(cp=1, dp_replicate=1))


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


def _load(**parallel):
    options.load({"primus_diffusion_parallel": parallel} if parallel else {})
    options.validate()


@pytest.mark.parametrize("value", [None, "", "  ", "zero3", "ZERO3"])
def test_zero3_is_the_default(value):
    _load(**({} if value is None else {"sharding": value}))
    assert ddp.sharding_from_options() == "zero3"


@pytest.mark.parametrize("value", ["zero2", "zero1", "ddp"])
def test_each_value_resolves(value):
    _load(sharding=value)
    assert ddp.sharding_from_options() == value


def test_unknown_value_is_refused():
    _load(sharding="zero4")
    with pytest.raises(ValueError, match="sharding must be one of"):
        ddp.sharding_from_options()


@pytest.mark.parametrize(
    "sharding,fsdp_applies,ddp_applies",
    [("zero3", True, False), ("zero2", True, False), ("zero1", False, True), ("ddp", False, True)],
)
def test_the_fsdp_and_ddp_hooks_are_mutually_exclusive(monkeypatch, sharding, fsdp_applies, ddp_applies):
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: PMESH)
    monkeypatch.setattr(ddp, "get_parallel_mesh", lambda: PMESH)
    _load(sharding=sharding)
    assert fsdp.FsdpBuildHook().applies(None, None) is fsdp_applies
    assert ddp.DdpBuildHook().applies(None, None) is ddp_applies
    assert fsdp.FsdpBuildHook.order == ddp.DdpBuildHook.order == 400


def test_a_single_process_applies_neither_hook():
    _load(sharding="ddp")  # no mesh: nothing to wrap
    assert fsdp.FsdpBuildHook().applies(None, None) is False
    assert ddp.DdpBuildHook().applies(None, None) is False


def test_the_default_run_registers_both_hooks_once():
    from primus.backends.diffusion.diffusers.protocols import extension_points

    names = [h.name for h in extension_points.model_build_hooks]
    assert names.count("fsdp") == 1 and names.count("ddp") == 1


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))

    def fsdp_wrap_units(self):
        return list(self.blocks)


def test_zero2_reshards_nothing_after_forward(monkeypatch):
    import torch.distributed.fsdp as tfsdp

    calls = []
    monkeypatch.setattr(
        tfsdp,
        "fully_shard",
        lambda m, mesh, mp_policy, reshard_after_forward: calls.append(reshard_after_forward),
    )
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: PMESH)
    _load(sharding="zero2")
    model = _Toy()
    hook = fsdp.FsdpBuildHook()
    assert hook.applies(model, None)
    hook.apply(model, SimpleNamespace(autocast_dtype=None))
    assert calls == [False, False, False]  # two units and the root


def test_zero3_still_reshards_after_forward(monkeypatch):
    import torch.distributed.fsdp as tfsdp

    calls = []
    monkeypatch.setattr(
        tfsdp,
        "fully_shard",
        lambda m, mesh, mp_policy, reshard_after_forward: calls.append(reshard_after_forward),
    )
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: PMESH)
    _load(sharding="zero3")
    model = _Toy()
    fsdp.FsdpBuildHook().apply(model, SimpleNamespace(autocast_dtype=None))
    assert calls == [True, True, True]


# ------------------------------------------------------------------ refusals
def _validate(sharding, world=2, dp_replicate=1, cp=1, async_checkpoint=False):
    ddp.validate_sharding(sharding, world, dp_replicate, cp, async_checkpoint)


@pytest.mark.parametrize("key", ["reshard_after_forward", "reshard_root_after_forward"])
def test_zero2_refuses_an_explicit_contradicting_reshard(key):
    _load(sharding="zero2", **{key: True})
    with pytest.raises(ValueError, match="zero2 means no reshard"):
        _validate("zero2")


def test_zero2_accepts_an_explicit_false_reshard():
    _load(sharding="zero2", reshard_after_forward=False)
    _validate("zero2")


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_ddp_and_zero1_refuse_hsdp(sharding):
    _load(sharding=sharding)
    with pytest.raises(ValueError, match="dp_replicate > 1"):
        _validate(sharding, world=4, dp_replicate=2)


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_ddp_and_zero1_refuse_context_parallelism(sharding):
    _load(sharding=sharding)
    with pytest.raises(ValueError, match="sp_size > 1"):
        _validate(sharding, cp=2)


@pytest.mark.parametrize("sharding", ["zero2", "zero3"])
def test_the_fsdp_values_keep_hsdp_and_cp(sharding):
    _load(sharding=sharding)
    _validate(sharding, world=8, dp_replicate=2, cp=2, async_checkpoint=True)


def test_zero1_refuses_an_async_checkpoint_and_ddp_allows_it():
    _load(sharding="zero1")
    with pytest.raises(ValueError, match="async_checkpoint"):
        _validate("zero1", async_checkpoint=True)
    _load(sharding="ddp")
    _validate("ddp", async_checkpoint=True)


def test_explicit_compile_is_refused_with_ddp_on_several_ranks():
    options.load(
        {"primus_diffusion_parallel": {"sharding": "ddp"}, "primus_diffusion_compile": {"enable": True}}
    )
    options.validate()
    with pytest.raises(ValueError, match="compile"):
        _validate("ddp")
    _validate("ddp", world=1)  # one rank: no DDP wrap, nothing to refuse


def test_the_trainer_wires_the_refusals(monkeypatch):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(sharding="ddp")
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    monkeypatch.setattr(trainer, "_world_size", lambda: 4)
    args = SimpleNamespace(sections={"parallelism": {"dp_replicate": 2}})
    with pytest.raises(ValueError, match="dp_replicate > 1"):
        trainer._validate_sharding(args)


# ------------------------------------------------------------------ perf policy
def _compile(facts, **sections):
    options.load(sections)
    options.validate()
    return pp.resolve(facts, {}).items[pp.K_COMPILE]


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_policy_pins_compile_off_for_ddp_with_a_reason(sharding):
    item = _compile(pp.Facts(fsdp=False, sharding=sharding), primus_diffusion_perf={"policy": "performance"})
    assert item.value is False and item.source == "pinned"
    assert sharding in item.note and "DDP" in item.note


def test_policy_keeps_the_fsdp_compile_default_and_marks_the_fsdp_knobs_inert_under_ddp():
    perf = {"primus_diffusion_perf": {"policy": "performance"}}
    assert _compile(pp.Facts(fsdp=True), **perf).value is True  # zero3 baseline unchanged
    options.load(perf)
    res = pp.resolve(pp.Facts(fsdp=False, sharding="ddp"), {})
    assert "DDP" in res.items[pp.K_BF16].note
    assert "DDP" not in pp.resolve(pp.Facts(fsdp=False), {}).items[pp.K_BF16].note


def test_facts_default_sharding_is_zero3():
    assert pp.Facts(fsdp=True).sharding == "zero3"


def test_assert_sharded_accepts_a_ddp_wrapped_model_and_still_refuses_a_bare_one():
    from primus.backends.diffusion.diffusers.trainer.trainer import assert_sharded

    dims = SimpleNamespace(world_size=2, dp_replicate=1, dp_shard=2, cp=1)
    pmesh = SimpleNamespace(mesh=object(), dims=dims)
    bare = SimpleNamespace(_is_fsdp=lambda: False, _is_ddp=lambda: False)
    with pytest.raises(RuntimeError, match="DDP-wrapped"):
        assert_sharded(bare, pmesh)
    assert_sharded(SimpleNamespace(_is_fsdp=lambda: False, _is_ddp=lambda: True), pmesh)


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_policy_pins_sync_free_off_for_ddp_when_the_default_is_on(monkeypatch, sharding):
    monkeypatch.setattr(pp, "SYNC_FREE_DEFAULT_ON", True)
    options.load({"primus_diffusion_perf": {"policy": "performance"}})
    options.validate()
    item = pp.resolve(pp.Facts(fsdp=False, sharding=sharding), {}).items[pp.K_SYNC]
    assert item.value is False and item.source == "pinned" and sharding in item.note
    # FSDP is unaffected: with compile off (the default pins sync-free off next to compile) it stays on
    no_compile = {
        "primus_diffusion_perf": {"policy": "performance"},
        "primus_diffusion_compile": {"enable": False},
    }
    options.load(no_compile)
    options.validate()
    ok = pp.resolve(pp.Facts(fsdp=True), {}).items[pp.K_SYNC]
    assert ok.value is True


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_explicit_sync_free_is_refused_with_ddp(sharding):
    options.load({"primus_diffusion_perf": {"policy": "performance", "sync_free": True}})
    options.validate()
    with pytest.raises(ValueError, match="sync_free: true is not safe"):
        pp.resolve(pp.Facts(fsdp=False, sharding=sharding), {})


def test_dpo_objective_is_refused_with_ddp_on_several_ranks(monkeypatch):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(sharding="ddp")
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer.objective_name = "dpo"
    args = SimpleNamespace(sections={"parallelism": {}})
    monkeypatch.setattr(trainer, "_world_size", lambda: 2)
    with pytest.raises(ValueError, match="objective dpo"):
        trainer._validate_sharding(args)
    monkeypatch.setattr(trainer, "_world_size", lambda: 1)  # one rank: no DDP wrap
    trainer._validate_sharding(args)


def test_an_rl_sampler_is_refused_by_a_ddp_engine(monkeypatch):
    # the tiny model below is a diffusers one; the module also holds tests that need none
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    monkeypatch.setattr(DiffusersEngine, "_is_ddp", lambda self: True)
    monkeypatch.setattr(DiffusersEngine, "_sharding", lambda self: "ddp")
    eng = DiffusersEngine(tm.tiny_wan(0), EngineConfig(), sampler=object())
    with pytest.raises(ValueError, match="RL sampler"):
        eng.initialize()


def test_replica_memory_warning_uses_the_device_total(caplog):
    model = torch.nn.Linear(100, 100)  # 10100 fp32 params = 40400 bytes
    assert ddp.warn_replica_memory(model, "ddp", total_memory_fn=lambda: 60_000, rank=0)
    assert "replicates the model" in caplog.text
    assert ddp.warn_replica_memory(model, "ddp", total_memory_fn=lambda: 1_000_000, rank=0) is None
    assert ddp.warn_replica_memory(model, "ddp", total_memory_fn=lambda: None, rank=0) is None  # CPU: skipped
    assert ddp.warn_replica_memory(
        model, "ddp", total_memory_fn=lambda: 60_000, rank=1
    )  # message, but silent
    assert caplog.text.count("replicates the model") == 1  # rank 1 logged nothing more
