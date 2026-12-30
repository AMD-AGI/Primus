###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Flax CLIP/T5 models for transformers 5.

transformers 5.0 deleted every Flax class. MaxDiffusion is a Flax codebase and
still imports ``FlaxCLIPTextModel``, ``FlaxCLIPTextModelWithProjection``,
``FlaxCLIPVisionModel``, ``FlaxT5EncoderModel`` and ``FlaxPreTrainedModel``
(from ``transformers`` and from ``transformers.models.*.modeling_flax_*``).
Pinning transformers 4.x to keep them leaves the image on a version with
unfixed CVEs, so this package carries those modules, vendored from
transformers 4.57.3 (see VENDORED.md), and ``install()`` makes them visible
under their old ``transformers`` names:

* ``transformers.FlaxCLIPTextModel`` etc. resolve lazily (nothing Flax/JAX is
  imported until a Flax name is actually accessed);
* ``transformers.modeling_flax_utils``, ``transformers.modeling_flax_outputs``,
  ``transformers.modeling_flax_pytorch_utils``,
  ``transformers.models.clip.modeling_flax_clip`` and
  ``transformers.models.t5.modeling_flax_t5`` import as aliases of the
  vendored modules;
* MaxDiffusion's Hub downloads keep working on the huggingface_hub that
  transformers 5 requires (see ``_hf_hub.py``).

Validated against transformers 5.25.0; when bumping it, run
``tests/unit_tests/backends/maxdiffusion/test_transformers_flax_compat.py``.
``install()`` is a no-op on transformers < 5, which still ships these classes.

This directory is meant to be importable as the top-level package
``transformers_flax_compat`` (its parent ``_shims`` directory goes on
``sys.path``), so a process gets exactly one copy whether it was activated
by the Primus MaxDiffusion backend or by a ``.pth`` file in the image.
Keep it free of ``primus`` imports.
"""

import importlib
import importlib.abc
import importlib.util
import sys
from importlib.metadata import PackageNotFoundError, version

__all__ = ["install", "is_installed", "needed"]

_PKG = __name__

_CLIP = _PKG + ".models.clip.modeling_flax_clip"
_T5 = _PKG + ".models.t5.modeling_flax_t5"
_UTILS = _PKG + ".modeling_flax_utils"

# Names transformers 4.x exported at top level -> vendored module providing them.
_TOP_LEVEL = {
    "FlaxPreTrainedModel": _UTILS,
    "FlaxCLIPModel": _CLIP,
    "FlaxCLIPPreTrainedModel": _CLIP,
    "FlaxCLIPTextModel": _CLIP,
    "FlaxCLIPTextPreTrainedModel": _CLIP,
    "FlaxCLIPTextModelWithProjection": _CLIP,
    "FlaxCLIPVisionModel": _CLIP,
    "FlaxCLIPVisionPreTrainedModel": _CLIP,
    "FlaxT5EncoderModel": _T5,
    "FlaxT5ForConditionalGeneration": _T5,
    "FlaxT5Model": _T5,
    "FlaxT5PreTrainedModel": _T5,
}

# Old transformers submodule paths -> vendored module.
_ALIASES = {
    "transformers.modeling_flax_utils": _UTILS,
    "transformers.modeling_flax_outputs": _PKG + ".modeling_flax_outputs",
    "transformers.modeling_flax_pytorch_utils": _PKG + ".modeling_flax_pytorch_utils",
    "transformers.models.clip.modeling_flax_clip": _CLIP,
    "transformers.models.t5.modeling_flax_t5": _T5,
}

_PATCHED_FLAG = "_transformers_flax_compat_patched"
_FINDER_FLAG = "_transformers_flax_compat_finder"

# Missing these means "no Flax models here", not a broken shim.
_OPTIONAL_DEPS = ("jax", "jaxlib", "flax")


def needed() -> bool:
    """True when the installed transformers has no Flax models (>= 5)."""
    try:
        major = int(version("transformers").split(".", 1)[0])
    except (PackageNotFoundError, ValueError):
        return False
    return major >= 5


def _patch_transformers_module(module) -> None:
    """Make the Flax names resolvable as attributes of the ``transformers`` module."""
    if getattr(module, _PATCHED_FLAG, False):
        return

    base = type(module)

    class _FlaxCompatModule(base):
        def __getattr__(self, name):
            target = _TOP_LEVEL.get(name)
            if target is not None:
                try:
                    value = getattr(importlib.import_module(target), name)
                except ModuleNotFoundError as exc:
                    if (exc.name or "").split(".")[0] not in _OPTIONAL_DEPS:
                        raise
                    # Keep hasattr()/getattr(default) probing usable in processes without JAX.
                    raise AttributeError(f"{self.__name__}.{name} needs JAX and Flax: {exc}") from exc
                setattr(self, name, value)
                return value
            parent = getattr(base, "__getattr__", None)
            if parent is None:
                raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
            return parent(self, name)

    _FlaxCompatModule.__name__ = base.__name__
    _FlaxCompatModule.__qualname__ = base.__qualname__
    module.__class__ = _FlaxCompatModule
    setattr(module, _PATCHED_FLAG, True)


class _AliasLoader(importlib.abc.Loader):
    """Loads ``transformers.<old path>`` as the already-vendored module."""

    def __init__(self, target: str):
        self._target = target
        self._real_spec = None

    def create_module(self, spec):
        module = importlib.import_module(self._target)
        self._real_spec = module.__spec__
        return module

    def exec_module(self, module):
        # importlib stamped the alias spec on the shared module; put its own back.
        module.__spec__ = self._real_spec


class _PatchAfterExecLoader(importlib.abc.Loader):
    """Wraps a module's own loader to patch the module once it has executed."""

    def __init__(self, inner, patch):
        self._inner = inner
        self._patch = patch

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        # transformers replaces itself in sys.modules with a _LazyModule while executing.
        self._patch(sys.modules.get(module.__name__, module))


def _patch_maxdiffusion_module(module) -> None:
    from ._hf_hub import patch_module

    patch_module(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        alias = _ALIASES.get(fullname)
        if alias is not None:
            return importlib.util.spec_from_loader(fullname, _AliasLoader(alias))
        if fullname == "transformers":
            patch = _patch_transformers_module
        elif fullname.startswith("maxdiffusion."):
            patch = _patch_maxdiffusion_module
        else:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _PatchAfterExecLoader(spec.loader, patch)
                return spec
        return None


setattr(_Finder, _FINDER_FLAG, True)


def is_installed() -> bool:
    """True when a copy of this shim is active (image builds assert on it)."""
    return any(getattr(finder, _FINDER_FLAG, False) for finder in sys.meta_path)


def install() -> bool:
    """Expose the vendored Flax models under their transformers 4.x names.

    Idempotent and cheap: does not import transformers or JAX. Returns True
    when the shim is active, False when transformers < 5 makes it unnecessary.
    """
    # Looks at sys.meta_path, not a module global: a second copy of this package (or a
    # reload) must not add a second finder, or the two would delegate to each other forever.
    if is_installed():
        return True
    if not needed():
        return False
    sys.meta_path.insert(0, _Finder())
    if "transformers" in sys.modules:
        _patch_transformers_module(sys.modules["transformers"])
    return True
