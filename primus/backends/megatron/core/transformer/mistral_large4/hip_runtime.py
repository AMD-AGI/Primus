###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The HIP runtime torch is bound to, for the Mistral Large 4 kernels that load code objects and launch them through
HIP's module interface with ``ctypes`` (``dsa_indexer_kernel``, ``dsa_sparse_attention_kernel``).

A process can map more than one copy of the HIP runtime library. torch's ROCm wheels preload their runtime
(``libamdhip64.so.7``); hip-python, which Primus' TP-overlap path imports, later opens the bare name
``libamdhip64.so``, which the loader finds through ``LD_LIBRARY_PATH``. When that is another file than torch's (same
bytes, another inode, e.g. a ``devel`` copy listed first in the path), it is mapped as a second runtime, with its own
devices, modules and streams. A code object loaded in that copy is unknown to torch's (``hipModuleGetFunction``
returns ``hipErrorNotFound``), and a launch there would get torch's stream handle and device pointers, which that
copy does not know. The copy mapped later can sit at a lower address, so taking the first ``libamdhip64`` line of
``/proc/self/maps`` picks it.

``torch_hip_runtime(who)`` therefore looks the runtime's functions up through the handle of torch's own HIP binding
library (``libc10_hip.so``, else ``libtorch_hip.so``), opened by its mapped path: a lookup in a library's handle
searches that library's dependencies, which are the runtime torch was bound to when it was loaded, whatever is mapped
later. ``dladdr`` then checks that the function found lives in a ``libamdhip64`` file. When no torch binding is
mapped, the runtime is taken only if exactly one copy is mapped. The choice is made once per process.
"""

import ctypes
import os

__all__ = ["torch_hip_runtime", "mapped"]

RUNTIME = "libamdhip64.so"
# torch's own HIP binding libraries (ROCm builds): each is linked against the runtime torch uses
BINDINGS = ("libc10_hip.so", "libtorch_hip.so")

_RESOLVED = []  # (the library path to open, the runtime file), once per process


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def mapped(prefix):
    """The files mapped into this process whose name starts with ``prefix``, in map order, each once."""
    paths = []
    with open("/proc/self/maps") as fh:
        for line in fh:
            parts = line.split(None, 5)
            if len(parts) == 6:
                path = parts[5].strip()
                if os.path.basename(path).startswith(prefix) and path not in paths:
                    paths.append(path)
    return paths


def _file_of(function):
    """The file a resolved function lives in (``dladdr``), or ``None``."""
    try:
        dladdr = ctypes.CDLL(None).dladdr
    except AttributeError:
        dladdr = ctypes.CDLL("libdl.so.2").dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if dladdr(ctypes.cast(function, ctypes.c_void_p), ctypes.byref(info)) == 0 or not info.dli_fname:
        return None
    return os.fsdecode(info.dli_fname)


def _resolve(who):
    if _RESOLVED:
        return _RESOLVED[0]
    library = None
    for binding in BINDINGS:
        for path in mapped(binding):
            # already mapped: the same handle, nothing new is loaded
            if hasattr(ctypes.CDLL(path), "hipModuleLoadData"):
                library = path
                break
        if library is not None:
            break
    runtimes = mapped(RUNTIME)
    if library is None:
        # no torch HIP binding mapped: only an unambiguous runtime is taken
        if len(runtimes) != 1:
            raise RuntimeError(
                "%s: torch's HIP binding is not mapped and %d HIP runtime copies are: %s"
                % (who, len(runtimes), runtimes)
            )
        library = runtimes[0]
    where = _file_of(ctypes.CDLL(library).hipModuleLoadData)
    if where is None or not os.path.basename(where).startswith(RUNTIME):
        raise RuntimeError(
            "%s: hipModuleLoadData resolved outside the HIP runtime (%r); mapped runtime copies: %s"
            % (who, where, runtimes)
        )
    _RESOLVED.append((library, where))
    return _RESOLVED[0]


def torch_hip_runtime(who):
    """A ``ctypes.CDLL`` whose ``hip*`` functions are those of the HIP runtime torch is bound to, NOT the first
    ``libamdhip64`` mapped (module docstring); ``.runtime_file`` names that runtime's file. Each call returns a new
    ``CDLL`` object on the same handle, so each caller sets its own function prototypes. ``who`` prefixes the errors
    (``RuntimeError``: no unambiguous runtime, or the functions found are not the runtime's)."""
    library, runtime_file = _resolve(who)
    hip = ctypes.CDLL(library)
    hip.runtime_file = runtime_file
    return hip
