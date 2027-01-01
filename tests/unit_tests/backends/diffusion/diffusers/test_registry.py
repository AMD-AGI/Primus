###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

from primus.backends.diffusion.diffusers import interface, registry
from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.registry import RegistryError, register_model


class Base:  # stands in for a diffusers class
    pass


class Derived(Base):
    pass


class Unrelated:
    pass


def _model(base, caps=Capabilities(), version=interface.INTERFACE_VERSION):
    class M(PrimusDiffusionModel, base):
        INTERFACE_VERSION = version
        capabilities = caps

    return M


def test_lookup_prefers_most_derived(isolated_registry):
    PB = register_model(Base, name="b")(_model(Base))
    PD = register_model(Derived, name="d")(_model(Derived))
    assert isolated_registry.lookup(Derived()).primus_cls is PD
    assert isolated_registry.lookup(Base()).primus_cls is PB

    # a subclass of the derived class resolves to the derived registration, not the base one
    class Sub(Derived):
        pass

    assert isolated_registry.lookup(Sub).primus_cls is PD
    assert isolated_registry.lookup(PD).primus_cls is PD  # the Primus class itself is found via its MRO


def test_lookup_unregistered_raises(isolated_registry):
    with pytest.raises(RegistryError, match="no Primus model registered"):
        isolated_registry.lookup(Unrelated())


def test_get_by_name(isolated_registry):
    PB = register_model(Base, name="by-name")(_model(Base))
    assert isolated_registry.get_by_name("by-name").primus_cls is PB
    with pytest.raises(RegistryError, match="unknown diffusers-path model"):
        isolated_registry.get_by_name("nope")


def test_registration_checks(isolated_registry):
    with pytest.raises(RegistryError, match="must subclass PrimusDiffusionModel"):
        register_model(Base, name="x")(Base)
    with pytest.raises(RegistryError, match="must subclass Base"):
        register_model(Base, name="x")(_model(Unrelated))
    with pytest.raises(RegistryError, match="interface version"):
        register_model(Base, name="x")(_model(Base, version=99))
    register_model(Base, name="x")(_model(Base))
    with pytest.raises(RegistryError, match="already registered"):
        register_model(Base, name="x")(_model(Base))
    with pytest.raises(RegistryError, match="already registered as"):
        register_model(Base, name="y")(registry.lookup(Base).primus_cls)


def test_capability_validation(isolated_registry):
    register_model(Base, name="caps")(_model(Base, Capabilities(cp=True, lora=True)))
    v = isolated_registry.validate_requests
    v(Base(), {"cp": 4, "lora": True})
    v(Base(), {"cp": 1, "tp": 1, "fp8": False, "mx": None})  # not requested -> fine
    with pytest.raises(RegistryError, match="fp8"):
        v(Base(), {"fp8": True})
    with pytest.raises(RegistryError, match="tp"):
        v(Base(), {"tp": 2})
    with pytest.raises(RegistryError, match="unknown capability"):
        v(Base(), {"warp": True})


def test_mx_formats_is_an_allow_list_and_none_means_every_format():
    every = interface.MX_FORMATS
    assert interface.declared_mx_formats(Capabilities()) == ()
    assert (
        interface.declared_mx_formats(Capabilities(mx=True)) == every
    )  # declared before the allow-list: unchanged
    assert interface.declared_mx_formats(Capabilities(mx=True, mx_formats=("mxfp8",))) == ("mxfp8",)
    assert interface.declared_mx_formats(Capabilities(mx=True, mx_formats=("mxfp4", "mxfp8"))) == (
        "mxfp8",
        "mxfp4",
    )
    eight_only = Capabilities(mx=True, mx_formats=("mxfp8",))
    assert [interface.has_capability(eight_only, k) for k in ("mx", "mxfp8", "mxfp6", "mxfp4")] == [
        True,
        True,
        False,
        False,
    ]
    assert [interface.has_capability(Capabilities(mx=True), k) for k in every] == [True] * len(every)
    assert not any(interface.has_capability(Capabilities(), k) for k in ("mx", *every))
    assert interface.has_capability(Capabilities(fp8=True), "fp8")


def test_mx_formats_must_name_known_formats_and_need_mx():
    with pytest.raises(ValueError, match="needs mx=True"):
        Capabilities(mx_formats=("mxfp8",))
    with pytest.raises(ValueError, match="names must come from"):
        Capabilities(mx=True, mx_formats=("mxfp8", "fp8"))
    with pytest.raises(ValueError, match="at least one"):
        Capabilities(mx=True, mx_formats=())


def test_a_model_that_declares_mxfp8_only_is_refused_for_the_other_mx_formats(isolated_registry):
    register_model(Base, name="mx8")(_model(Base, Capabilities(mx=True, mx_formats=("mxfp8",))))
    v = isolated_registry.validate_requests
    v(Base(), {"mx": True, "mxfp8": True, "mxfp4": False, "mxfp6": None})  # what an MXFP8 recipe requests
    with pytest.raises(RegistryError, match=r"for: mxfp4 \(mx_formats: mxfp8\)(?!,)"):
        v(Base(), {"mx": True, "mxfp8": True, "mxfp4": True})
    with pytest.raises(
        RegistryError, match=r"for: mxfp6 \(mx_formats: mxfp8\), mxfp4 \(mx_formats: mxfp8\)(?!,)"
    ):
        v(Base(), {"mx": True, "mxfp6": "true", "mxfp4": True})
    with pytest.raises(ValueError, match="true or false"):
        v(Base(), {"mxfp4": "maybe"})


def test_a_model_that_declares_mx_alone_keeps_every_mx_format_and_one_without_mx_is_told_only_mx(
    isolated_registry,
):
    register_model(Base, name="mx-all")(_model(Base, Capabilities(mx=True)))
    register_model(Derived, name="mx-none")(_model(Derived, Capabilities(fp8=True)))
    v = isolated_registry.validate_requests
    v(Base(), {"mx": True, "mxfp8": True, "mxfp6": True, "mxfp4": True})
    with pytest.raises(RegistryError, match=r"for: mx(?!fp|,)"):  # not "mx, mxfp4": the formats add nothing
        v(Derived(), {"mx": True, "mxfp4": True})


def test_hook_defaults():
    m = _model(Base)()
    with pytest.raises(NotImplementedError):
        m.predict(None, None, {})
    with pytest.raises(NotImplementedError):
        m.fsdp_wrap_units()
    assert m.cp_plan() is None and m.tp_plan() is None and m.export_map() is None
    assert m.quant_filters().matches("anything")


def test_activation_checkpoint_defaults_to_wrap_units():
    class M(PrimusDiffusionModel, Base):
        def fsdp_wrap_units(self):
            return ["u1", "u2"]

    assert M().activation_checkpoint_units() == ["u1", "u2"]


def test_quant_filters():
    f = QuantFilters(include=("blocks.*",), exclude=("*.norm*", "*.to_out*"))
    assert f.matches("blocks.0.attn.to_q")
    assert not f.matches("blocks.0.norm_q")
    assert not f.matches("blocks.0.attn.to_out.0")
    assert not f.matches("proj_out")


def test_several_primus_classes_per_diffusers_class(isolated_registry):
    A = register_model(Base, name="a")(_model(Base))
    B = register_model(Base, name="b")(_model(Base))
    assert isolated_registry.lookup(A).primus_cls is A and isolated_registry.lookup(B()).primus_cls is B
    with pytest.raises(RegistryError, match="several Primus classes"):
        isolated_registry.lookup(Base)  # the stock class is ambiguous
    assert isolated_registry.get_by_name("b").primus_cls is B


def test_user_subclass_capabilities_and_version(isolated_registry):
    P = register_model(Base, name="p")(_model(Base, Capabilities(cp=False)))

    class User(P):
        capabilities = Capabilities(cp=True)

    isolated_registry.validate_requests(User(), {"cp": 4})  # its own declaration wins
    with pytest.raises(RegistryError, match="cp"):
        isolated_registry.validate_requests(P(), {"cp": 4})

    class Stale(P):
        INTERFACE_VERSION = 2

    with pytest.raises(RegistryError, match="interface version"):
        isolated_registry.validate_requests(Stale(), {})


def test_capability_requests_read_string_booleans_and_empty_values(isolated_registry):
    register_model(Base, name="caps-str")(_model(Base, Capabilities()))
    v = isolated_registry.validate_requests
    v(Base(), {"fp8": "false", "mx": "0", "lora": "off", "cp": "", "tp": None, "ep": " "})  # none requested
    with pytest.raises(RegistryError, match="fp8"):
        v(Base(), {"fp8": "true"})
    with pytest.raises(RegistryError, match="cp"):
        v(Base(), {"cp": "4"})
    with pytest.raises(ValueError, match="true or false"):
        v(Base(), {"fp8": "maybe"})


def test_pp_and_varlen_requests_are_checked_against_capabilities(isolated_registry):
    register_model(Base, name="caps-pp")(_model(Base, Capabilities(pp=True)))
    v = isolated_registry.validate_requests
    v(Base(), {"pp": 4, "varlen": False})
    with pytest.raises(RegistryError, match="varlen"):
        v(Base(), {"varlen": "true"})

    class Other(Base):
        pass

    register_model(Other, name="caps-varlen")(_model(Other, Capabilities(varlen=True)))
    v(Other(), {"varlen": True})
    with pytest.raises(RegistryError, match="pp"):
        v(Other(), {"pp": 2})
    v(Other(), {"pp": "off"})
