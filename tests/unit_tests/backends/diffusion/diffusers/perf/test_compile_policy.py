###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The compile side of the perf policy: a recompile-limit hit raises instead of falling back to eager (CPU, eager
backend), the policy-enabled compile skips a model without units, an explicit enable keeps today's behaviour."""

import pytest

torch = pytest.importorskip("torch")
import torch._dynamo  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
    check_context_parallel,
)
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402


class _Toy(torch.nn.Module):
    def __init__(self, units=True):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        self._units = units

    def forward(self, x):
        return self.blocks[0](x)

    def fsdp_wrap_units(self):
        return list(self.blocks) if self._units else []


@pytest.fixture
def dynamo(monkeypatch):
    """Isolate the process-wide dynamo flags this feature touches."""
    import torch._dynamo.config as dc

    monkeypatch.setattr(dc, "recompile_limit", 1)
    monkeypatch.setattr(dc, "fail_on_recompile_limit_hit", False)
    torch._dynamo.reset()
    yield dc
    torch._dynamo.reset()


def test_the_limit_hit_follows_fullgraph_and_the_hook_sets_no_dynamo_flag(dynamo):
    """With ``fullgraph=False`` dynamo falls back to eager silently at the limit; with ``fullgraph=True`` it raises.
    The hook does not touch ``fail_on_recompile_limit_hit`` in either case."""
    cfg = dict(enable=True, backend="eager")
    silent = _Toy()
    chook.apply_compile(silent, CompileConfig(**cfg, fullgraph=False))
    assert dynamo.fail_on_recompile_limit_hit is False
    silent(torch.ones(2, 4))
    silent(torch.ones(3, 4))  # a second shape: over the limit of 1, silently eager

    torch._dynamo.reset()
    strict = _Toy()
    chook.apply_compile(strict, CompileConfig(**cfg, fullgraph=True))
    assert dynamo.fail_on_recompile_limit_hit is False
    strict(torch.ones(2, 4))
    with pytest.raises(Exception, match="fullgraph=True"):
        strict(torch.ones(5, 4))


def test_the_removed_option_is_refused(fresh_options):
    components.load_all()
    fresh_options.load({"primus_diffusion_compile": {"fail_on_recompile_limit": True}})
    with pytest.raises(ValueError, match="fail_on_recompile_limit"):
        fresh_options.validate()


def test_the_policy_enables_compile_when_the_gate_is_open(fresh_options, monkeypatch, dynamo):
    components.load_all()
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", True)
    options.load(
        {
            "primus_diffusion_perf": {"policy": "performance"},
            "primus_diffusion_compile": {"backend": "eager", "fullgraph": False},
        }
    )
    pp.apply(pp.resolve(pp.Facts(fsdp=True), {}))
    cfg = CompileConfig.from_options()
    assert cfg.enable and cfg.mode is None  # mode default
    assert chook.CompileBuildHook().applies(_Toy(), None)


def test_conservative_compile_is_off(fresh_options, monkeypatch, dynamo):
    components.load_all()
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", True)
    options.load({"primus_diffusion_perf": {"policy": "conservative"}})
    pp.apply(pp.resolve(pp.Facts(fsdp=False), {}))
    assert not CompileConfig.from_options().enable


def test_a_policy_enabled_compile_skips_a_model_without_units_but_an_explicit_one_raises(
    fresh_options, monkeypatch, caplog
):
    components.load_all()
    monkeypatch.setattr(pp, "COMPILE_DEFAULT_ON", True)
    options.load({"primus_diffusion_perf": {"policy": "performance"}})
    pp.apply(pp.resolve(pp.Facts(fsdp=False), {}))
    model = _Toy(units=False)
    assert chook.CompileBuildHook().apply(model, None) is model
    assert any("compile left off" in r.getMessage() for r in caplog.records)
    options.load({"primus_diffusion_compile": {"enable": True, "backend": "eager"}})
    with pytest.raises(ValueError, match="no fsdp_wrap_units"):
        chook.CompileBuildHook().apply(_Toy(units=False), None)


def test_compile_with_context_parallelism_is_still_refused_when_explicit():
    with pytest.raises(ValueError, match="context parallelism"):
        check_context_parallel(2)
