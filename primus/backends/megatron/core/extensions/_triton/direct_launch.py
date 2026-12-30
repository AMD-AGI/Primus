###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch a Triton kernel through its compiled launcher, without Triton's per-call specialization.

``kernel[grid](*args, **meta)`` spends most of its host time binding the arguments and building the JIT cache key,
about twice what the compiled kernel's own launcher takes. For the small row kernels of a training step, issued by
the hundred per step, that host time is what keeps the GPU waiting. :func:`direct_launch` wraps a ``@triton.jit``
kernel: the first call of a specialization goes through Triton (which compiles), later ones call the compiled
kernel's launcher with the same arguments.

The cache key refines Triton's specialization: per tensor its dtype, 16-byte alignment and whether its storage is
within 2 GB (AMD buffer ops), per int whether it is 1, a multiple of 16 and its width, floats and bools by type,
``meta`` (constexprs and launch options) by value, and the current device. Calls it cannot key (a constexpr passed
by position, other argument types, a callable grid), and calls of a specialization first seen while a Triton launch
hook was set, take Triton's path.
"""

import inspect

import torch
import triton
from triton import knobs
from triton.runtime import driver

_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_TRITON_PATH = False  # cache entry: this specialization keeps Triton's path


def _arg_key(a):
    if isinstance(a, torch.Tensor):
        return (a.dtype, a.data_ptr() % 16 == 0, a.untyped_storage().size() <= _INT32_MAX)
    # bool before int: a bool is an int
    if isinstance(a, bool):
        return bool
    if isinstance(a, int):
        width = 32 if _INT32_MIN <= a <= _INT32_MAX else 64 if _INT64_MIN <= a <= _INT64_MAX else 65
        return (a == 1, a % 16 == 0, width)
    if isinstance(a, float):
        return float
    raise TypeError


def _hooked() -> bool:
    for hook in (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook):
        # None when unset, or a HookChain whose `calls` is empty
        if hook is not None and getattr(hook, "calls", True):
            return True
    return False


class _DirectLaunch:
    __slots__ = ("fn", "_n_runtime", "_cache", "_device", "_stream")

    def __init__(self, fn):
        self.fn = fn
        # the leading parameters that are not constexprs: only those may come by position, and the rest must all be
        # constexprs (-1: every call takes Triton's path)
        n = next((i for i, p in enumerate(fn.params) if p.is_constexpr), len(fn.params))
        self._n_runtime = n if all(p.is_constexpr for p in fn.params[n:]) else -1
        self._cache = {}
        # bound on the first launch: importing a kernel module must not need a GPU driver
        self._device = self._stream = None

    def __getattr__(self, name):
        return getattr(self.fn, name)

    def __getitem__(self, grid):
        return lambda *args, **meta: self._run(grid, args, meta)

    def _run(self, grid, args, meta):
        if len(args) > self._n_runtime or callable(grid):
            return self.fn[grid](*args, **meta)
        if self._device is None:
            self._device, self._stream = driver.active.get_current_device, driver.active.get_current_stream
        device = self._device()
        try:
            key = (device, *map(_arg_key, args), *meta.items())
            entry = self._cache.get(key)
        except TypeError:
            return self.fn[grid](*args, **meta)
        if not entry:
            kernel = self.fn[grid](*args, **meta)
            if entry is None:
                self._cache[key] = self._entry(kernel, len(args), meta)
            return kernel
        kernel, tail = entry
        n = len(grid)
        kernel.run(
            grid[0],
            grid[1] if n > 1 else 1,
            grid[2] if n > 2 else 1,
            self._stream(device),
            kernel.function,
            kernel.packed_metadata,
            None,
            None,
            None,
            *args,
            *tail,
        )
        return kernel

    def _entry(self, kernel, n_args, meta):
        """``(kernel, the values of the parameters after the positional ones)``, or ``_TRITON_PATH``."""
        if kernel is None or _hooked():
            return _TRITON_PATH
        tail = []
        for param in self.fn.params[n_args:]:
            if not param.is_constexpr:
                # a runtime argument passed by keyword: keyed by value, so every call of this kernel takes Triton's path
                self._n_runtime = -1
                return _TRITON_PATH
            if param.name in meta:
                tail.append(meta[param.name])
            elif param.default is not inspect.Parameter.empty:
                tail.append(param.default)
            else:
                return _TRITON_PATH
        return kernel, tuple(tail)


def direct_launch(fn):
    """``fn`` (a ``@triton.jit`` kernel) launched as described in this module; ``fn[grid](...)`` keeps its meaning.
    Under Triton's interpreter (``TRITON_INTERPRET=1``) the kernel is no ``JITFunction`` and is returned as it is.
    """
    if not isinstance(fn, triton.runtime.JITFunction):
        return fn
    return _DirectLaunch(fn)
