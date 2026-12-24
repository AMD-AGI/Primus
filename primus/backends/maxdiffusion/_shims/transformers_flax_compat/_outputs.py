###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``ModelOutput`` base for the vendored Flax output dataclasses.

``ModelOutput.__post_init__`` asks ``is_tensor()`` whether the first field is
a tensor; if not, it treats it as a ``(key, value)`` iterator and rewrites the
field. transformers 4.x's ``is_tensor`` recognized ``jax.Array`` and JAX
tracers, 5.x's does not, so every Flax output (a frozen ``flax.struct``
dataclass) fails with ``FrozenInstanceError: cannot assign to field
'last_hidden_state'``. This subclass restores the 4.x tensor branch for JAX
values and defers to transformers' implementation for everything else.
"""

from dataclasses import fields

from transformers.utils import ModelOutput as _TransformersModelOutput

_JAX_TYPES = None


def _jax_types():
    global _JAX_TYPES
    if _JAX_TYPES is None:
        try:
            import jax

            try:
                from jax.core import Tracer
            except ImportError:  # moved/removed from the public jax.core namespace
                from jax._src.core import Tracer
            _JAX_TYPES = (jax.Array, Tracer)
        except ImportError:
            _JAX_TYPES = ()
    return _JAX_TYPES


class ModelOutput(_TransformersModelOutput):
    def __post_init__(self) -> None:
        class_fields = fields(self)
        if not class_fields or not isinstance(getattr(self, class_fields[0].name), _jax_types()):
            super().__post_init__()
            return
        # transformers 4.57.3 ModelOutput.__post_init__, `is_tensor(first_field)` branch.
        if not all(field.default is None for field in class_fields[1:]):
            raise ValueError(f"{self.__class__.__name__} should not have more than one required field.")
        for field in class_fields:
            v = self.__dict__.get(field.name)
            if v is not None:
                self[field.name] = v
