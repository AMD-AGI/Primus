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
later. ``dladdr`` then checks that the function found lives in a ``libamdhip64`` file, and the binding's own imports
check the choice: the dynamic linker bound the binding's ``hip*`` imports when it loaded the binding, and the addresses
it wrote into the binding's GOT name the runtime file torch calls. The function found must live in that file (the same
file, by device and inode), else the lookup is refused. (A runtime handle or a pointer cannot tell two copies apart:
the copies are the same code over one HSA runtime, so each accepts the other's streams and knows the other's memory.)
When no torch binding is mapped, the runtime is taken only if exactly one copy is mapped. The choice is made once per
process.
"""

import ctypes
import os
import struct

__all__ = ["torch_hip_runtime", "bound_runtimes", "mapped"]

RUNTIME = "libamdhip64.so"
# torch's own HIP binding libraries (ROCm builds): each is linked against the runtime torch uses
BINDINGS = ("libc10_hip.so", "libtorch_hip.so")

_RESOLVED = []  # (the library path to open, the runtime file), once per process

# ELF64 on x86-64: the relocation types that write a symbol's address into the GOT (R_X86_64_64, GLOB_DAT, JUMP_SLOT)
_EM_X86_64 = 62
_SHT_RELA, _SHT_DYNSYM = 4, 11
_GOT_RELOCATIONS = (1, 6, 7)
_RTLD_DI_LINKMAP = 2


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


class _LinkMap(ctypes.Structure):
    pass


_LinkMap._fields_ = [
    ("l_addr", ctypes.c_size_t),
    ("l_name", ctypes.c_char_p),
    ("l_ld", ctypes.c_void_p),
    ("l_next", ctypes.POINTER(_LinkMap)),
    ("l_prev", ctypes.POINTER(_LinkMap)),
]


def _load_bias(library):
    """The load bias (``l_addr``) of the mapped ``library``, from its link map (``dlinfo``)."""
    try:
        dlinfo = ctypes.CDLL(None).dlinfo
    except AttributeError:
        dlinfo = ctypes.CDLL("libdl.so.2").dlinfo
    dlinfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    dlinfo.restype = ctypes.c_int
    lm = ctypes.POINTER(_LinkMap)()
    if dlinfo(ctypes.CDLL(library)._handle, _RTLD_DI_LINKMAP, ctypes.byref(lm)) != 0 or not lm:
        return None
    return lm.contents.l_addr


def _got_imports(path, prefix):
    """``[(symbol, GOT offset)]``: the binding's imports whose name starts with ``prefix``, as its ELF relocation
    tables list them (x86-64 only; empty otherwise)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    if struct.unpack_from("<H", data, 18)[0] != _EM_X86_64:
        return []
    shoff, shentsize, shnum = struct.unpack_from("<Q", data, 40)[0], *struct.unpack_from("<HH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    found = []
    for _, kind, _, _, offset, size, link, _, _, entsize in sections:
        if kind != _SHT_RELA or not entsize or sections[link][1] != _SHT_DYNSYM:
            continue
        symtab, strtab = sections[link], sections[sections[link][6]]
        for r in range(offset, offset + size, entsize):
            r_offset, r_info = struct.unpack_from("<QQ", data, r)
            if r_info & 0xFFFFFFFF not in _GOT_RELOCATIONS or not r_info >> 32:
                continue
            name_at = struct.unpack_from("<I", data, symtab[4] + (r_info >> 32) * symtab[9])[0]
            start = strtab[4] + name_at
            name = data[start : data.index(b"\0", start)].decode("ascii", "replace")
            if name.startswith(prefix):
                found.append((name, r_offset))
    return found


def bound_runtimes(binding):
    """The files that the mapped ``binding``'s resolved ``hip*`` imports point into: the runtime the dynamic linker
    bound it to. Empty when none can be read (no such imports, another architecture, or none resolved yet)."""
    bias = _load_bias(binding)
    if bias is None:
        return []
    files = []
    for _, offset in _got_imports(binding, "hip"):
        target = ctypes.c_void_p.from_address(bias + offset).value
        where = _file_of(target) if target else None
        if where and os.path.basename(where).startswith(RUNTIME) and where not in files:
            files.append(where)
    return files


def _same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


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
    if library not in runtimes:
        # the binding's own imports name the runtime it was bound to: the lookup must have found that file
        bound = bound_runtimes(library)
        if bound and not any(_same_file(where, b) for b in bound):
            raise RuntimeError(
                "%s: hipModuleLoadData resolved in %r, but torch's HIP binding %r is bound to %s; mapped runtime "
                "copies: %s" % (who, where, library, bound, runtimes)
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
