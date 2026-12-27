###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_compile.options``: a mapping of Inductor config entries passed as ``torch.compile(options=...)``
(CPU). Default (key absent or empty): the ``torch.compile`` call is exactly what it was before the key existed."""

import types

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
    parse_compile_options,
)

SECTION = "primus_diffusion_compile"
#: what ``compile_kwargs()`` returned before the key existed
LEGACY_KWARGS = {"backend": "inductor", "fullgraph": True, "dynamic": False, "mode": None}


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x

    def fsdp_wrap_units(self):
        return list(self.blocks)


@pytest.fixture
def recorded(monkeypatch):
    """Every ``torch.compile`` call ``nn.Module.compile`` makes, recorded; the module is returned as is (no graph)."""
    calls = []

    def fake_compile(fn, *args, **kwargs):
        calls.append((args, kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    return calls


# ---------------------------------------------------------------------------------------------- default unchanged
def test_default_compile_kwargs_are_exactly_the_old_ones(fresh_options):
    components.load_all()
    assert CompileConfig().compile_kwargs() == LEGACY_KWARGS
    assert "options" not in CompileConfig().compile_kwargs()
    assert CompileConfig.from_options() == CompileConfig() and CompileConfig.from_options().options == ()
    # the explicit enable alone changes nothing else
    fresh_options.load({SECTION: {"enable": True}})
    assert CompileConfig.from_options().compile_kwargs() == LEGACY_KWARGS


@pytest.mark.parametrize("empty", [{}, None], ids=["empty-mapping", "null"])
def test_empty_options_leave_the_call_unchanged(fresh_options, recorded, empty):
    components.load_all()
    fresh_options.load({SECTION: {"enable": True, "options": empty}})
    fresh_options.validate()
    cfg = CompileConfig.from_options()
    assert cfg.options == () and cfg.compile_kwargs() == LEGACY_KWARGS
    chook.apply_compile(_Toy(), cfg)
    assert recorded and all(args == () and kw == LEGACY_KWARGS for args, kw in recorded)


# ------------------------------------------------------------------------------------------------ the key is used
def test_options_reach_torch_compile_for_every_unit(fresh_options, recorded):
    components.load_all()
    fresh_options.load({SECTION: {"enable": True, "options": {"combo_kernels": True}}})
    fresh_options.validate()  # the key is declared: a misspelled one fails, this one does not
    cfg = CompileConfig.from_options()
    assert cfg.options == (("combo_kernels", True),)
    assert cfg.compile_kwargs() == {**LEGACY_KWARGS, "options": {"combo_kernels": True}}
    model = _Toy()
    assert chook.apply_compile(model, cfg) is model
    assert len(recorded) == 2 and all(
        kw == {**LEGACY_KWARGS, "options": {"combo_kernels": True}} for _, kw in recorded
    )


def test_options_survive_a_namespace_section_and_keep_their_order(fresh_options):
    """The Primus YAML loader hands a section over as a ``SimpleNamespace``; the mapping inside must read the same."""
    components.load_all()
    ns = types.SimpleNamespace(
        enable=True, options=types.SimpleNamespace(combo_kernels=True, coordinate_descent_tuning=False)
    )
    fresh_options.load({SECTION: ns})
    fresh_options.validate()
    assert CompileConfig.from_options().options == (
        ("combo_kernels", True),
        ("coordinate_descent_tuning", False),
    )


def test_a_section_without_the_key_does_not_declare_it_unknown(fresh_options):
    components.load_all()
    fresh_options.load({SECTION: {"enable": True, "optionz": {"combo_kernels": True}}})
    with pytest.raises(ValueError, match="optionz"):
        fresh_options.validate()


def test_mode_default_is_no_mode_and_combines_with_options():
    cfg = CompileConfig(enable=True, mode="default", options=(("combo_kernels", True),)).validate()
    assert cfg.compile_kwargs()["mode"] is None and cfg.compile_kwargs()["options"] == {"combo_kernels": True}


# --------------------------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    "raw,match",
    [
        (["combo_kernels"], "must be a mapping"),
        ("combo_kernels=true", "must be a mapping"),
        (True, "must be a mapping"),
        ({1: True}, "keys must be non-empty strings"),
        ({"": True}, "keys must be non-empty strings"),
        ({"  ": True}, "keys must be non-empty strings"),
        ({"combo_kernels": None}, "must be a bool, int, float or string"),
        ({"combo_kernels": [True]}, "must be a bool, int, float or string"),
        ({"combo_kernels": {"on": True}}, "must be a bool, int, float or string"),
    ],
)
def test_options_must_be_a_mapping_of_str_to_scalar(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_compile_options(raw)


def test_a_malformed_options_value_fails_from_options(fresh_options):
    components.load_all()
    fresh_options.load({SECTION: {"options": ["combo_kernels"]}})
    with pytest.raises(ValueError, match=r"primus_diffusion_compile.options must be a mapping"):
        CompileConfig.from_options()


@pytest.mark.parametrize("mode", ["max-autotune", "max-autotune-no-cudagraphs", "reduce-overhead"])
def test_options_with_a_mode_are_refused(mode):
    """torch.compile accepts a mode or options, not both: refused here with the reason instead of at the first compile."""
    with pytest.raises(ValueError, match="mode or options, not both"):
        CompileConfig(mode=mode, options=(("combo_kernels", True),)).validate()


def test_options_with_another_backend_are_refused():
    with pytest.raises(ValueError, match="Inductor config entries"):
        CompileConfig(backend="eager", options=(("combo_kernels", True),)).validate()


# ------------------------------------------------------- the installed torch agrees with the Primus-side rules
def _inductor_has(name):
    try:
        import torch._inductor.config as ic
    except Exception:  # noqa: BLE001
        return False
    return hasattr(ic, name)


@pytest.mark.skipif(
    not _inductor_has("combo_kernels"), reason="this torch has no inductor combo_kernels option"
)
def test_the_installed_inductor_accepts_combo_kernels_and_refuses_what_primus_refuses():
    """``torch.compile`` builds its Inductor wrapper (which checks the option names and types) at the call, before any
    graph is traced: no C++ compiler or GPU is needed. Not run: the first forward."""

    def fn(x):
        return x + 1

    torch.compile(fn, backend="inductor", options={"combo_kernels": True})
    with pytest.raises(RuntimeError, match="Unexpected optimization option"):
        torch.compile(fn, backend="inductor", options={"combo_kernals": True})
    with pytest.raises(RuntimeError, match="Unexpected type of attr"):
        torch.compile(fn, backend="inductor", options={"combo_kernels": "true"})
    with pytest.raises(RuntimeError, match="Either mode or options"):
        torch.compile(fn, backend="inductor", mode="max-autotune", options={"combo_kernels": True})
