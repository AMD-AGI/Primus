###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Read Primus-Turbo backend-manager results across Turbo versions.

AMD-AGI/Primus-Turbo#447 ("support auto tune on different ops") changed
``GlobalBackendManager.get_gemm_backend()`` (and the grouped-GEMM and
sparse-attention getters) from returning a ``BackendType`` to returning a
``BackendChoice(backend, auto_tune)``. A ``BackendChoice`` never compares
equal to a ``BackendType``, so code written against the older return type
silently reads "no backend pinned". Kept free of Turbo imports so it can be
unit-tested without a GPU (importing ``primus_turbo`` initialises CUDA).
"""


def pinned_backend(choice):
    """The ``BackendType`` a ``get_*_backend()`` result pins, or ``None``.

    Accepts ``None`` (nothing configured), a bare ``BackendType`` (Primus-Turbo
    before AMD-AGI/Primus-Turbo#447) or a ``BackendChoice`` (#447 and later, whose ``backend`` is
    ``None`` for a per-op auto-tune request such as ``FP4:AUTOTUNE``).
    """
    if choice is None:
        return None
    return getattr(choice, "backend", choice)
