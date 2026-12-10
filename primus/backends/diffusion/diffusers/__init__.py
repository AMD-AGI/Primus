###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Diffusers-based diffusion path, selected with ``model.impl: diffusers``.

This package sits next to the native backend and shares none of its trainer code.
The native path (including the MLPerf Flux recipe and its Python environment) is
unchanged and remains the default (``model.impl: native`` or no ``impl`` key).

This module is import-light on purpose: the adapter and the prepare hook import it
before diffusers is installed, so it must not import diffusers, transformers or torch.
"""

from __future__ import annotations

from typing import Any, Mapping

IMPL_NATIVE = "native"
IMPL_DIFFUSERS = "diffusers"
VALID_IMPLS = (IMPL_NATIVE, IMPL_DIFFUSERS)


class DiffusersPathNotAvailable(NotImplementedError):
    """Raised by placeholders until the component is implemented."""


def _model_section(params: Any) -> Mapping[str, Any]:
    if isinstance(params, Mapping):
        model = params.get("model")
    else:
        model = getattr(params, "model", None)
    if model is None:
        return {}
    if isinstance(model, Mapping):
        return model
    if hasattr(model, "__dict__"):
        return vars(model)
    return {}


def get_impl(params: Any) -> str:
    """Return the validated ``model.impl`` of a params dict or namespace (default ``native``).

    ``model`` names the preset file, so ``impl`` has no default in the preset YAMLs;
    the default lives here.
    """
    impl = _model_section(params).get("impl", IMPL_NATIVE)
    impl = IMPL_NATIVE if impl is None else str(impl).strip().lower()
    if not impl:  # an unset ``${VAR:}`` in the YAML
        impl = IMPL_NATIVE
    if impl not in VALID_IMPLS:
        raise ValueError(f"Unsupported model.impl {impl!r}; expected one of {VALID_IMPLS}")
    return impl


def uses_diffusers_impl(params: Any) -> bool:
    return get_impl(params) == IMPL_DIFFUSERS
