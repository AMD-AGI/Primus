###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

from primus.backends.diffusion.diffusers import options


def test_load_get_and_defaults(clean_options):
    options.load(
        {"model": {}, "primus_diffusion_precision": {"linear": "mxfp4", "n": "3", "x": 1.5, "on": "True"}}
    )
    assert options.get("primus_diffusion_precision.linear") == "mxfp4"
    assert options.string("primus_diffusion_precision.linear", "bf16") == "mxfp4"
    assert options.integer("primus_diffusion_precision.n", None) == 3
    assert options.number("primus_diffusion_precision.x", 0.0) == 1.5
    assert options.flag("primus_diffusion_precision.on") is True
    assert options.flag("primus_diffusion_precision.missing", True) is True
    assert options.integer("primus_diffusion_attention.missing", 7) == 7
    assert options.get("model") is None  # only primus_diffusion_* sections are kept


def test_malformed_values_raise(clean_options):
    options.load({"primus_diffusion_a": {"f": "maybe", "i": "x", "n": True}})
    with pytest.raises(ValueError, match="true or false"):
        options.flag("primus_diffusion_a.f")
    with pytest.raises(ValueError, match="integer"):
        options.integer("primus_diffusion_a.i", 0)
    with pytest.raises(ValueError, match="number"):
        options.number("primus_diffusion_a.n", 0.0)


def test_load_namespace_and_bad_section(clean_options):
    from types import SimpleNamespace

    options.load(SimpleNamespace(primus_diffusion_a=SimpleNamespace(k=1)))
    assert options.integer("primus_diffusion_a.k", 0) == 1
    with pytest.raises(ValueError, match="must be a mapping"):
        options.load({"primus_diffusion_a": 5})
    assert options.integer("primus_diffusion_a.k", 0) == 1  # earlier settings kept


def test_undeclared_fails(clean_options):
    options.declare("primus_diffusion_precision", "linear")
    options.load(
        {"primus_diffusion_precision": {"linear": "fp8", "lienar": "fp8"}, "primus_diffusion_typo": {"a": 1}}
    )
    assert options.undeclared() == ["primus_diffusion_precision.lienar", "primus_diffusion_typo"]
    with pytest.raises(ValueError, match="lienar"):
        options.validate()


def test_validate_ok_when_all_declared(clean_options):
    options.declare("primus_diffusion_precision", "linear")
    options.load({"primus_diffusion_precision": {"linear": "fp8"}})
    options.validate()


def test_declare_rejects_foreign_section(clean_options):
    with pytest.raises(ValueError):
        options.declare("primus_turbo", "x")


def test_declarations_survive_reset(clean_options):
    state = options.snapshot_declarations()
    options.declare("primus_diffusion_zz", "k")
    options.reset_for_tests()  # clears values, keeps declarations made by imports
    options.load({"primus_diffusion_zz": {"k": 1}})
    options.validate()
    options.restore_declarations(state)
