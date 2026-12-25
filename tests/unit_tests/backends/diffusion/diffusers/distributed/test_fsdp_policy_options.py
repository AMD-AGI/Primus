###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""New optional FSDP policy options: defaults keep the previous call, set values reach ``fully_shard`` (CPU, fake wrap)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402


class _Toy(torch.nn.Module):
    """``cache_units``: ``fsdp_wrap_units()`` returns the original blocks even after checkpointing replaced them by
    wrappers (a model that keeps its unit list); otherwise it reads the (now wrapped) ``blocks``."""

    def __init__(self, cache_units=False):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(3))
        self._cached = list(self.blocks) if cache_units else None

    def fsdp_wrap_units(self):
        return list(self._cached) if self._cached is not None else list(self.blocks)

    def activation_checkpoint_units(self):
        return list(self.blocks)


@pytest.fixture
def calls(monkeypatch):
    import torch.distributed.fsdp as tfsdp

    log = []

    def fake(module, mesh, mp_policy, reshard_after_forward):
        log.append((module, mp_policy, reshard_after_forward))

    monkeypatch.setattr(tfsdp, "fully_shard", fake)
    return log


PMESH = SimpleNamespace(fsdp_mesh="m", mesh="m", dims=SimpleNamespace(cp=1))


@pytest.fixture
def hook_apply(monkeypatch, calls, fresh_options):
    """Run the FSDP build hook the trainer uses (options -> ``apply_fsdp``), with a fake mesh and a recording
    ``fully_shard``."""
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: PMESH)
    from primus.backends.diffusion.diffusers import components

    components.load_all()

    def run(model, **parallel):
        fresh_options.load({"primus_diffusion_parallel": parallel} if parallel else {})
        fresh_options.validate()
        hook = fsdp.FsdpBuildHook()
        assert hook.applies(model, None)
        return hook.apply(model, SimpleNamespace(autocast_dtype=None))

    return run


def test_defaults_are_unchanged_through_the_build_hook(calls, hook_apply):
    model = _Toy()
    hook_apply(model)
    assert [c[2] for c in calls] == [True, True, True, True]  # three units, then the root
    assert all(c[1].reduce_dtype == torch.float32 and c[1].param_dtype is None for c in calls)
    assert all(c[1].cast_forward_inputs is False for c in calls)


def test_apply_fsdp_defaults_called_directly(calls):
    """``apply_fsdp``'s own defaults (callers other than the hook) are the previous behaviour too."""
    model = _Toy()
    fsdp.apply_fsdp(model, PMESH)
    assert [c[2] for c in calls] == [True] * 4
    assert all(c[1].reduce_dtype == torch.float32 and c[1].param_dtype is None for c in calls)


def test_policy_options_reach_fully_shard_through_the_hook(calls, hook_apply):
    model = _Toy()
    hook_apply(model, reduce_dtype="bfloat16", reshard_root_after_forward=False, no_reshard_units=[2])
    by_module = {id(c[0]): c for c in calls}
    assert [by_module[id(b)][2] for b in model.blocks] == [True, True, False]
    assert by_module[id(model)][2] is False
    assert all(c[1].reduce_dtype == torch.bfloat16 for c in calls)


def test_root_follows_the_global_flag_when_not_set(calls, hook_apply):
    model = _Toy()
    hook_apply(model, reshard_after_forward=False)
    assert [c[2] for c in calls] == [False] * 4
    calls.clear()
    model = _Toy()
    hook_apply(model, reshard_after_forward=True, reshard_root_after_forward=False)
    assert [c[2] for c in calls] == [True, True, True, False]


def test_root_true_is_not_forced_false_by_the_hook(calls, hook_apply):
    """The root flag is only passed when the option is set: unset keeps the global value (default True)."""
    model = _Toy()
    hook_apply(model, no_reshard_units=[0])
    by_module = {id(c[0]): c for c in calls}
    assert by_module[id(model)][2] is True and by_module[id(model.blocks[0])][2] is False


@pytest.mark.parametrize("cache_units", [False, True], ids=["units-read-live", "units-cached"])
def test_no_reshard_units_follow_the_activation_checkpoint_wrapper(calls, hook_apply, cache_units):
    """With checkpointing the wrap unit is the wrapper; the kept-unsharded index must land on it, not on the block
    (``units-cached``: the model still hands out the original blocks, so the wrapper must be found from them).
    """
    model = fsdp.apply_activation_checkpointing(_Toy(cache_units))
    wrappers = list(model.blocks)
    assert all(hasattr(w, "_checkpoint_wrapped_module") for w in wrappers)
    hook_apply(model, no_reshard_units=[2])
    by_module = {id(c[0]): c for c in calls}
    assert [by_module[id(w)][2] for w in wrappers] == [True, True, False]
    assert len(calls) == 4  # three wrappers and the root, no inner block wrapped on its own


def test_out_of_range_unit_raises(calls, hook_apply):
    with pytest.raises(ValueError, match="out of range"):
        hook_apply(_Toy(), no_reshard_units=[3])


def test_option_parsing(fresh_options):
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    assert (
        fsdp.reduce_dtype_from_options() == "float32" and fsdp.no_reshard_units_from_options() == frozenset()
    )
    fresh_options.load(
        {"primus_diffusion_parallel": {"reduce_dtype": "bfloat16", "no_reshard_units": [0, "2"]}}
    )
    fresh_options.validate()
    assert fsdp.reduce_dtype_from_options() == "bfloat16"
    assert fsdp.no_reshard_units_from_options() == frozenset({0, 2})
    fresh_options.load({"primus_diffusion_parallel": {"reduce_dtype": "float16"}})
    with pytest.raises(ValueError, match="reduce_dtype"):
        fsdp.reduce_dtype_from_options()
    fresh_options.load({"primus_diffusion_parallel": {"no_reshard_units": "a"}})
    with pytest.raises(ValueError, match="no_reshard_units"):
        fsdp.no_reshard_units_from_options()


def test_options_without_fsdp_warn_instead_of_silently_doing_nothing(fresh_options, caplog, monkeypatch):
    import logging

    from primus.backends.diffusion.diffusers import components

    components.load_all()
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: None)
    hook = fsdp.FsdpBuildHook()
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not hook.applies(_Toy(), None)
        assert not caplog.records  # nothing set, nothing to say
        fresh_options.load(
            {"primus_diffusion_parallel": {"reduce_dtype": "bfloat16", "no_reshard_units": [0]}}
        )
        assert not hook.applies(_Toy(), None)
    assert any("reduce_dtype, no_reshard_units ignored" in r.getMessage() for r in caplog.records)
