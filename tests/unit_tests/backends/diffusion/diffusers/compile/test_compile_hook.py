###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-block compile hook (CPU, a counting backend instead of inductor)."""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.distributed.fsdp import (  # noqa: E402
    FSDP_HOOK_ORDER,
)


class _Toy(torch.nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.pre = torch.nn.Linear(4, 4)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(n))

    def forward(self, x):
        x = self.pre(x)
        for b in self.blocks:
            x = torch.relu(b(x))
        return x

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def activation_checkpoint_units(self):
        return list(self.blocks)


def test_default_is_off_and_hook_is_after_fsdp(fresh_options):
    assert components.load_all()
    assert CompileConfig.from_options() == CompileConfig()
    assert not chook.CompileBuildHook().applies(_Toy(), None)
    assert chook.COMPILE_HOOK_ORDER > FSDP_HOOK_ORDER


def test_options_are_declared_and_validated(fresh_options):
    components.load_all()
    fresh_options.load(
        {"primus_diffusion_compile": {"enable": True, "mode": "max-autotune", "dynamic": "false"}}
    )
    fresh_options.validate()
    cfg = CompileConfig.from_options()
    assert cfg.enable and cfg.mode == "max-autotune" and cfg.compile_kwargs()["dynamic"] is False
    fresh_options.load({"primus_diffusion_compile": {"enabel": True}})
    with pytest.raises(ValueError, match="enabel"):
        fresh_options.validate()
    for bad in ({"strategy": "full_dit"}, {"mode": "fastest"}):
        fresh_options.load({"primus_diffusion_compile": bad})
        with pytest.raises(ValueError):
            CompileConfig.from_options()


def test_apply_compiles_each_unit_not_the_rest(fresh_options):
    components.load_all()
    calls = []

    def backend(gm, example_inputs):
        calls.append(1)
        return gm.forward

    model = _Toy()
    ref = model(torch.ones(2, 4))
    # a callable backend goes through ``compile_kwargs`` into ``nn.Module.compile``
    assert chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=False)) is model
    assert all(getattr(b, "_compiled_call_impl", None) is not None for b in model.blocks)
    assert getattr(model.pre, "_compiled_call_impl", None) is None
    torch.testing.assert_close(model(torch.ones(2, 4)), ref)
    assert len(calls) >= 1  # the counting backend ran (identical blocks may share a cached graph)


def test_recompile_budget_is_warned_once(fresh_options, caplog, monkeypatch):
    import logging

    monkeypatch.setattr(chook, "_warned", False)
    cfg = CompileConfig(enable=True, backend="eager", fullgraph=False)
    with caplog.at_level(logging.WARNING, logger=chook.__name__):
        chook.apply_compile(_Toy(), cfg)
        chook.apply_compile(_Toy(), cfg)
    msgs = [r.getMessage() for r in caplog.records if "recompile limit" in r.getMessage()]
    assert len(msgs) == 1 and "fullgraph=True" in msgs[0]


def test_apply_compile_through_the_hook(fresh_options):
    components.load_all()
    fresh_options.load({"primus_diffusion_compile": {"enable": True, "backend": "eager", "fullgraph": False}})
    h = chook.CompileBuildHook()
    model = _Toy()
    assert h.applies(model, None)
    assert h.apply(model, None) is model
    assert all(b._compiled_call_impl is not None for b in model.blocks)


def test_checkpoint_wrapped_units_are_compiled_inside_the_wrapper(fresh_options):
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        apply_activation_checkpointing,
    )

    model = apply_activation_checkpointing(_Toy())
    units = chook.compile_units(model)
    assert [type(u) for u in units] == [torch.nn.Linear] * 3
    chook.apply_compile(model, CompileConfig(enable=True, backend="eager", fullgraph=False))
    assert all(u._compiled_call_impl is not None for u in units)
    assert model(torch.ones(2, 4, requires_grad=True)).shape == (2, 4)


def test_model_without_units_raises():
    class _None(torch.nn.Module):
        def fsdp_wrap_units(self):
            return []

    with pytest.raises(ValueError, match="no fsdp_wrap_units"):
        chook.apply_compile(_None(), CompileConfig(enable=True, backend="eager"))


def test_compile_is_refused_with_context_parallelism(fresh_options):
    from primus.backends.diffusion.diffusers.compile.config import (
        check_context_parallel,
    )

    check_context_parallel(1)  # no CP: fine
    with pytest.raises(ValueError, match=r"not supported with context parallelism.*not validated yet"):
        check_context_parallel(2)


def test_hook_refuses_compile_under_a_cp_mesh(fresh_options):
    import types

    from primus.backends.diffusion.diffusers.distributed import state

    components.load_all()
    fresh_options.load({"primus_diffusion_compile": {"enable": True, "backend": "eager", "fullgraph": False}})
    prev = state.get_parallel_mesh()
    state.set_parallel_mesh(types.SimpleNamespace(dims=types.SimpleNamespace(cp=2)))
    try:
        with pytest.raises(ValueError, match="context parallelism"):
            chook.CompileBuildHook().apply(_Toy(), None)
    finally:
        state.set_parallel_mesh(prev)


def test_fullgraph_limit_hit_raises(monkeypatch):
    """Documented in the hook docstring and README: with ``fullgraph=True`` there is no eager fallback at the limit."""
    import torch._dynamo
    import torch._dynamo.config as dc

    torch._dynamo.reset()
    monkeypatch.setattr(dc, "recompile_limit", 1)
    monkeypatch.setattr(dc, "fail_on_recompile_limit_hit", False)
    model = _Toy()
    chook.apply_compile(model, CompileConfig(enable=True, backend="eager", fullgraph=True, dynamic=False))
    model(torch.ones(2, 4))
    with pytest.raises(Exception, match="fullgraph=True"):
        model(torch.ones(3, 4))
    torch._dynamo.reset()
