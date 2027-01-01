###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registry of model classes, keyed by the diffusers class each one extends.

Lookup is by ``isinstance``/subclass and prefers the most derived registered class, so
a Primus subclass of ``WanTransformer3DModel`` is found for a model built from either the
stock class or a user subclass of the Primus one. Models are also registered under a short
name that configs use (``model.name`` in the diffusers path).

Entry-point discovery for out-of-tree models comes in a later change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Type

from primus.backends.diffusion.diffusers.interface import (
    DEGREE_REQUESTS,
    FLAG_REQUESTS,
    INTERFACE_VERSION,
    MX_FORMATS,
    Capabilities,
    PrimusDiffusionModel,
    as_degree,
    as_flag,
    declared_mx_formats,
    has_capability,
)


@dataclass(frozen=True)
class Registration:
    name: str
    diffusers_cls: type
    primus_cls: Type[PrimusDiffusionModel]


_BY_NAME: Dict[str, Registration] = {}
_BY_PRIMUS: Dict[type, Registration] = {}


class RegistryError(ValueError):
    pass


def register_model(diffusers_cls: type, *, name: str) -> Callable[[type], type]:
    """Class decorator registering a Primus model for ``diffusers_cls`` under ``name``.

    Several Primus classes may extend the same diffusers class (Flux and Flux Kontext,
    Qwen-Image and Qwen-Image-Edit); each has its own ``name``.
    """

    def decorator(primus_cls: type) -> type:
        if not (isinstance(primus_cls, type) and issubclass(primus_cls, PrimusDiffusionModel)):
            raise RegistryError(f"{primus_cls!r} must subclass PrimusDiffusionModel")
        if not issubclass(primus_cls, diffusers_cls):
            raise RegistryError(f"{primus_cls.__name__} must subclass {diffusers_cls.__name__}")
        _check_version(primus_cls)
        if name in _BY_NAME and _BY_NAME[name].primus_cls is not primus_cls:
            raise RegistryError(f"model name {name!r} is already registered to {_BY_NAME[name].primus_cls!r}")
        if primus_cls in _BY_PRIMUS and _BY_PRIMUS[primus_cls].name != name:
            raise RegistryError(
                f"{primus_cls.__name__} is already registered as {_BY_PRIMUS[primus_cls].name!r}"
            )
        reg = Registration(name=name, diffusers_cls=diffusers_cls, primus_cls=primus_cls)
        _BY_NAME[name] = reg
        _BY_PRIMUS[primus_cls] = reg
        return primus_cls

    return decorator


def _check_version(primus_cls: type) -> None:
    if primus_cls.INTERFACE_VERSION != INTERFACE_VERSION:
        raise RegistryError(
            f"{primus_cls.__name__} implements interface version {primus_cls.INTERFACE_VERSION}, "
            f"this Primus provides {INTERFACE_VERSION}"
        )


def get_by_name(name: str) -> Registration:
    try:
        return _BY_NAME[name]
    except KeyError:
        from primus.backends.diffusion.diffusers import models

        failed = f"; models that failed to import: {models.FAILED}" if models.FAILED else ""
        raise RegistryError(
            f"unknown diffusers-path model {name!r}; registered: {sorted(_BY_NAME)}{failed}"
        ) from None


def lookup(model_or_cls: Any) -> Registration:
    """Registration for an instance or class.

    A class that is (or extends) a registered Primus class resolves to the most derived registered
    Primus class in its MRO. A stock diffusers class resolves to the single Primus class registered for
    it, and raises when several are (ambiguous: name the Primus class or use ``get_by_name``).
    """
    cls = model_or_cls if isinstance(model_or_cls, type) else type(model_or_cls)
    for base in cls.__mro__:  # most derived first
        if base in _BY_PRIMUS:
            return _BY_PRIMUS[base]
    for base in cls.__mro__:
        regs = [r for r in _BY_PRIMUS.values() if r.diffusers_cls is base]
        if len(regs) == 1:
            return regs[0]
        if len(regs) > 1:
            raise RegistryError(
                f"{base.__name__} has several Primus classes ({sorted(r.name for r in regs)}); "
                "use get_by_name or pass the Primus class"
            )
    raise RegistryError(f"no Primus model registered for {cls.__name__}; registered: {sorted(_BY_NAME)}")


def capabilities_of(model_or_cls: Any) -> Capabilities:
    """Capabilities of the class actually used: a user subclass's own declaration wins."""
    cls = model_or_cls if isinstance(model_or_cls, type) else type(model_or_cls)
    if issubclass(cls, PrimusDiffusionModel):
        _check_version(cls)
        return cls.capabilities
    return lookup(cls).primus_cls.capabilities


def registered_names() -> List[str]:
    return sorted(_BY_NAME)


def _degree(value: Any) -> bool:
    """A parallel degree request: ``> 1``; empty or ``None`` is not requested."""
    return as_degree(value) > 1


#: Config key -> test "is it requested". Keys are ``Capabilities`` fields.
_CAPABILITY_REQUESTS = {**{k: _degree for k in DEGREE_REQUESTS}, **{k: as_flag for k in FLAG_REQUESTS}}


def validate_requests(model_or_cls: Any, requests: Mapping[str, Any]) -> None:
    """Fail early when a config asks for something the model does not declare.

    ``requests`` holds the config values keyed by capability name: parallel degrees for
    ``cp``/``tp``/``ep``/``pp`` (``> 1`` means requested) and booleans for ``fp8``/``mx``/``lora``/``varlen`` and for
    the MX formats ``mxfp8``/``mxfp6``/``mxfp4`` (requested when a GEMM of the run uses the format; the model must
    name it in ``Capabilities.mx_formats`` or leave that ``None``). Missing or ``None`` entries count as not
    requested; unknown keys raise.
    """
    caps: Capabilities = capabilities_of(model_or_cls)
    label = (model_or_cls if isinstance(model_or_cls, type) else type(model_or_cls)).__name__
    unknown = sorted(set(requests) - set(_CAPABILITY_REQUESTS))
    if unknown:
        raise RegistryError(f"unknown capability request(s) {unknown}; known: {sorted(_CAPABILITY_REQUESTS)}")
    missing = [
        key
        for key, value in requests.items()
        if value is not None and _CAPABILITY_REQUESTS[key](value) and not has_capability(caps, key)
    ]
    if "mx" in missing:  # no MX format at all: the format keys add nothing
        missing = [key for key in missing if key not in MX_FORMATS]
    elif declared_mx_formats(caps):  # some formats are declared: say which
        formats = ", ".join(declared_mx_formats(caps))
        missing = [f"{key} (mx_formats: {formats})" if key in MX_FORMATS else key for key in missing]
    if missing:
        raise RegistryError(f"{label} does not declare support for: " f"{', '.join(missing)}")


def _clear_for_tests() -> None:  # pragma: no cover - used by fixtures
    _BY_NAME.clear()
    _BY_PRIMUS.clear()


def snapshot() -> tuple:
    """Copy of the registry state, for tests that register temporary models."""
    return dict(_BY_NAME), dict(_BY_PRIMUS)


def restore(state: tuple) -> None:
    by_name, by_class = state
    _BY_NAME.clear()
    _BY_NAME.update(by_name)
    _BY_PRIMUS.clear()
    _BY_PRIMUS.update(by_class)
