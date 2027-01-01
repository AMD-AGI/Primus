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

Out-of-tree models are discovered through the ``primus.diffusion.models`` entry-point group (see
:func:`load_plugins`), the same pattern as AutoModel's ``nemo_automodel.architectures``: a package declares

    [project.entry-points."primus.diffusion.models"]
    my_model = "my_package.primus_model"

and Primus imports that module (or calls that no-argument function) after the in-tree models, so its
``@register_model`` runs. A plugin must declare ``capabilities`` and ``INTERFACE_VERSION`` in its own class body, and the version must match.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Tuple, Type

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


_LOG = logging.getLogger(__name__)

#: Entry-point group listing out-of-tree model modules.
ENTRY_POINT_GROUP = "primus.diffusion.models"

_BY_NAME: Dict[str, Registration] = {}
_BY_PRIMUS: Dict[type, Registration] = {}
#: ``{"<entry point name>=<value>": registered model names}`` of the plugins loaded so far.
_PLUGINS: Dict[str, Tuple[str, ...]] = {}
#: ``{"<entry point name>=<value>": error}`` of the plugins skipped by the last non-strict :func:`load_plugins`.
#: Keyed by name and value, so two distributions that use the same entry-point name do not overwrite each other.
FAILED_PLUGINS: Dict[str, str] = {}
#: ``{"<entry point name>=<value>": exception}`` of every plugin that failed in this process. A failed import
#: leaves its module in ``sys.modules``, so loading it again would report "registered no model" instead of the
#: original error; a repeated :func:`load_plugins` replays the recorded error without loading it again.
_FAILURES: Dict[str, Exception] = {}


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
        if not isinstance(primus_cls.capabilities, Capabilities):
            raise RegistryError(
                f"{primus_cls.__name__}.capabilities must be a Capabilities, got {primus_cls.capabilities!r}"
            )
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
        if FAILED_PLUGINS:
            failed += f"; plugins that failed to load: {FAILED_PLUGINS}"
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


def declared_capabilities(caps: Capabilities) -> List[str]:
    """Names of the capabilities ``caps`` sets (every ``Capabilities`` field, so new fields show up here).

    ``ep_routers`` has a non-empty default, so it counts only for a model that declares ``ep``
    (the support matrix does the same). ``mx_formats`` is not a capability of its own: it narrows ``mx``, so the
    list shows ``mx (mxfp8 only)`` instead of ``mx`` and ``mx_formats``.
    """
    formats = getattr(caps, "mx_formats", None)
    names = [
        f.name
        for f in dataclasses.fields(caps)
        if getattr(caps, f.name) and f.name != "mx_formats" and (f.name != "ep_routers" or caps.ep)
    ]
    return [f"mx ({'/'.join(formats)} only)" if name == "mx" and formats else name for name in names]


def _require_declared(primus_cls: type) -> None:
    """A plugin must set ``capabilities`` and ``INTERFACE_VERSION`` in its own class body. Inheriting them is
    refused: the all-False base default would silently refuse every feature, a subclass of an in-tree model would
    silently claim that model's capabilities (``cp``, ``tp``, ``fp8``, ...) without having declared them, and an
    inherited ``INTERFACE_VERSION`` is the installed one, so the version check would compare it with itself.
    """
    if "capabilities" not in vars(primus_cls):
        raise RegistryError(
            f"{primus_cls.__name__} does not declare capabilities in its own class body; set "
            "`capabilities = Capabilities(...)` on the class (use Capabilities() for none)"
        )
    if "INTERFACE_VERSION" not in vars(primus_cls):
        raise RegistryError(
            f"{primus_cls.__name__} does not declare INTERFACE_VERSION in its own class body; set "
            f"`INTERFACE_VERSION = {INTERFACE_VERSION}` (the interface version it was written for)"
        )


def _reserved_names() -> set:
    """In-tree model names a plugin may not take: the static :data:`models.IN_TREE_NAMES` (independent of whether
    the in-tree package imported), the in-tree package names, the packages that failed to import and every name
    registered by an in-tree class."""
    import pkgutil

    from primus.backends.diffusion.diffusers import models

    names = set(models.IN_TREE_NAMES)
    names.update(
        i.name for i in pkgutil.iter_modules(models.__path__) if i.ispkg and not i.name.startswith("_")
    )
    names.update(models.FAILED)
    names.update(n for n, r in _BY_NAME.items() if r.primus_cls.__module__.startswith(models.__name__ + "."))
    return names


def _entry_points():
    return importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)


def load_plugins(strict: bool = False) -> List[str]:
    """Load the out-of-tree models listed in the :data:`ENTRY_POINT_GROUP` group; return the entry-point names loaded.

    Each entry point names a module (imported) or a no-argument function (called); either must register at
    least one model with :func:`register_model`, and every model it registers must declare its capabilities.
    A plugin that fails (import error, version mismatch, name clash, reserved in-tree name, nothing registered)
    leaves no model registrations behind and is skipped with a warning, recorded in :data:`FAILED_PLUGINS` so that asking for
    its model names the error; ``strict=True`` (tests, CI) raises instead. Already loaded plugins are not
    loaded twice, and a plugin that failed is not loaded again: a repeated call replays its original error.
    """
    FAILED_PLUGINS.clear()
    loaded: List[str] = []
    for ep in sorted(_entry_points(), key=lambda e: e.name):
        key = f"{ep.name}={ep.value}"
        if key in _PLUGINS:
            loaded.append(ep.name)
            continue
        if key in _FAILURES:
            exc = _FAILURES[key]
            if strict:
                raise exc
            FAILED_PLUGINS[key] = f"{type(exc).__name__}: {exc}"
            continue
        before = dict(_BY_PRIMUS)
        before_names = dict(_BY_NAME)
        reserved = _reserved_names()
        try:
            target = ep.load()
            if isinstance(target, type):
                raise RegistryError(
                    f"entry point {ep.name!r} names a class; name the module that registers it, or a function"
                )
            if callable(target):
                target()
            added = [reg for cls, reg in _BY_PRIMUS.items() if cls not in before]
            if not added:
                raise RegistryError(f"entry point {ep.name!r} registered no model")
            for reg in added:
                _require_declared(reg.primus_cls)
                if reg.name in reserved:
                    raise RegistryError(
                        f"plugin model name {reg.name!r} is reserved for the in-tree model of that name; pick another"
                    )
        except Exception as exc:
            _FAILURES[key] = exc
            _BY_PRIMUS.clear()
            _BY_PRIMUS.update(before)
            _BY_NAME.clear()
            _BY_NAME.update(before_names)
            if strict:
                raise
            FAILED_PLUGINS[key] = f"{type(exc).__name__}: {exc}"
            _LOG.warning(
                "diffusers-path model plugin %r not loaded: %s: %s", ep.name, type(exc).__name__, exc
            )
            continue
        _PLUGINS[key] = tuple(sorted(reg.name for reg in added))
        loaded.append(ep.name)
    return loaded


def _degree(value: Any) -> bool:
    """A parallel degree request: ``> 1``; empty or ``None`` is not requested."""
    return as_degree(value) > 1


#: Config key -> test "is it requested". Keys are ``Capabilities`` fields (``ep_router`` is checked against
#: ``Capabilities.ep_routers`` in ``validate_requests``, at any ``ep_size``).
_CAPABILITY_REQUESTS = {
    **{k: _degree for k in DEGREE_REQUESTS},
    **{k: as_flag for k in FLAG_REQUESTS},
    "ep_router": lambda v: False,
}


def validate_requests(model_or_cls: Any, requests: Mapping[str, Any]) -> None:
    """Fail early when a config asks for something the model does not declare.

    ``requests`` holds the config values keyed by capability name: parallel degrees for
    ``cp``/``tp``/``ep``/``pp`` (``> 1`` means requested) and booleans for ``fp8``/``mx``/``lora``/``varlen`` and for
    the MX formats in ``MX_FORMATS`` (requested when a GEMM of the run uses the format; the model must name it in
    ``Capabilities.mx_formats`` or leave that ``None``). Missing or ``None`` entries count as not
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
    router = requests.get("ep_router")
    if router is not None and router not in caps.ep_routers:
        missing.append(f"primus_diffusion_moe.router: {router} (supports {list(caps.ep_routers)})")
    if "mx" in missing:  # no MX format at all: the format keys add nothing
        missing = [key for key in missing if key not in MX_FORMATS]
    elif declared_mx_formats(caps):  # some formats are declared: say which
        formats = ", ".join(declared_mx_formats(caps))
        missing = [f"{key} (mx_formats: {formats})" if key in MX_FORMATS else key for key in missing]
    if missing:
        declared = ", ".join(declared_capabilities(caps)) or "none"
        raise RegistryError(
            f"{label} does not declare support for: {', '.join(missing)} (declares: {declared})"
        )


def _clear_for_tests() -> None:  # pragma: no cover - used by fixtures
    _BY_NAME.clear()
    _BY_PRIMUS.clear()
    _PLUGINS.clear()
    FAILED_PLUGINS.clear()
    _FAILURES.clear()


def snapshot() -> tuple:
    """Copy of the registry state, for tests that register temporary models."""
    return dict(_BY_NAME), dict(_BY_PRIMUS), dict(_PLUGINS)


def restore(state: tuple) -> None:
    by_name, by_class, plugins = state
    _PLUGINS.clear()
    _PLUGINS.update(plugins)
    _FAILURES.clear()
    _BY_NAME.clear()
    _BY_NAME.update(by_name)
    _BY_PRIMUS.clear()
    _BY_PRIMUS.update(by_class)
