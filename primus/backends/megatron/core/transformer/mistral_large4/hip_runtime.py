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

``torch_hip_runtime(who)`` therefore takes the runtime torch's own HIP binding library (``libc10_hip.so``, else
``libtorch_hip.so``) calls: the dynamic linker wrote the addresses of the binding's ``hip*`` imports into the
binding's GOT when it bound them, and the file those addresses lie in (``dladdr``) is the runtime torch calls
(``bound_runtimes``). Python loads torch's extensions with ``RTLD_NOW``, so the binding's imports are bound when torch
is imported; a binding loaded lazily has an import bound at its first call. One runtime file found that way is taken. When none can be read (no binding
mapped, no import bound yet, a binding the parser cannot read, another architecture), the runtime is taken only if
exactly one copy is mapped; with several, or with imports bound to several objects, it refuses
(``RuntimeChoiceError``), never guessing. Mapped libraries are opened again only with ``RTLD_NOLOAD``, so a file
replaced on disk since it was loaded is never mapped as another copy. A runtime handle or a pointer cannot tell two copies apart: the copies are the same code over one
HSA runtime, so each accepts the other's streams and knows the other's memory. The choice is made once per process.
"""

import ctypes
import mmap
import os
import struct

__all__ = ["torch_hip_runtime", "bound_runtimes", "mapped", "RuntimeChoiceError"]

RUNTIME = "libamdhip64.so"
# torch's own HIP binding libraries (ROCm builds): each is linked against the runtime torch uses
BINDINGS = ("libc10_hip.so", "libtorch_hip.so")

_RESOLVED = []  # (the library path to open, the runtime file), once per process


class RuntimeChoiceError(RuntimeError):
    """No unambiguous HIP runtime: torch_hip_runtime refuses rather than guess (module docstring)."""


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
    """The files mapped into this process whose name starts with ``prefix``, in map order, once per mapped object (the
    path with the device and inode its mapping names). A file replaced on disk after it was loaded and a copy loaded
    since from the same path are two objects: the path is listed twice, so two copies are never taken for one.
    """
    paths, objects = [], []
    with open("/proc/self/maps") as fh:
        for line in fh:
            parts = line.split(None, 5)
            if len(parts) == 6:
                path = parts[5].strip()
                if path.endswith(
                    " (deleted)"
                ):  # replaced on disk after it was loaded: it cannot be opened by name
                    path = path[: -len(" (deleted)")]
                key = (path, parts[3], parts[4])
                if os.path.basename(path).startswith(prefix) and key not in objects:
                    objects.append(key)
                    paths.append(path)
    return paths


def _object_of(function):
    """``(file, base)`` of the mapped object a resolved function lives in (``dladdr``), or ``(None, None)``."""
    try:
        dladdr = ctypes.CDLL(None).dladdr
    except AttributeError:
        dladdr = ctypes.CDLL("libdl.so.2").dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if dladdr(ctypes.cast(function, ctypes.c_void_p), ctypes.byref(info)) == 0 or not info.dli_fname:
        return None, None
    return os.fsdecode(info.dli_fname), info.dli_fbase


def _file_of(function):
    """The file a resolved function lives in (``dladdr``), or ``None``."""
    return _object_of(function)[0]


def _open(path):
    """The already-mapped library at ``path``, never a new mapping (``RTLD_NOLOAD``: a file replaced on disk since it
    was loaded is not loaded again; the loaded one, found by its name, is returned). ``RuntimeChoiceError`` when it is
    not mapped."""
    try:
        return ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    except OSError as e:
        raise RuntimeChoiceError("%s is not mapped in this process (%s)" % (path, e)) from None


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
    try:
        handle = _open(library)._handle
    except RuntimeChoiceError:
        return None
    if dlinfo(handle, _RTLD_DI_LINKMAP, ctypes.byref(lm)) != 0 or not lm:
        return None
    return lm.contents.l_addr


def _elf(path, prefix):
    """``([(symbol, GOT offset)], [(start, end)])``: the file's imports whose name starts with ``prefix``, as its ELF
    relocation tables list them, and its writable ``PT_LOAD`` segments (where its GOT lives). x86-64 only. The file is
    mapped read-only, not read into memory: only the headers and the dynamic tables are touched. ``([], [])`` for
    another architecture, or a file it cannot read or parse (truncated, no section headers, an index out of range):
    never raises."""
    try:
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _parse_got_imports(data, prefix), _parse_writable(data)
    except (OSError, struct.error, IndexError, ValueError, OverflowError, UnicodeError):
        return [], []


def _got_imports(path, prefix):
    """The first part of ``_elf``: ``[(symbol, GOT offset)]``."""
    return _elf(path, prefix)[0]


def _parse_got_imports(data, prefix):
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
            end = data.find(b"\0", start)
            if end < 0:
                raise ValueError("an unterminated symbol name")
            name = data[start:end].decode("ascii", "replace")
            if name.startswith(prefix):
                found.append((name, r_offset))
    return found


def _parse_writable(data):
    phoff = struct.unpack_from("<Q", data, 32)[0]
    phentsize, phnum = struct.unpack_from("<HH", data, 54)
    out = []
    for i in range(phnum):
        p_type, p_flags, _, p_vaddr, _, _, p_memsz, _ = struct.unpack_from(
            "<IIQQQQQQ", data, phoff + i * phentsize
        )
        if p_type == 1 and p_flags & 2:  # PT_LOAD, PF_W
            out.append((p_vaddr, p_vaddr + p_memsz))
    return out


def _is_mapped_file(path):
    """Whether the file at ``path`` is the one mapped in this process under that name: it has a ``/proc/self/maps``
    entry and the entry is not marked `` (deleted)``. A file replaced on disk since it was loaded (a rename over it,
    as installers do) leaves the mapped one unlinked, marked so; its tables on disk would describe another build.
    (Device and inode numbers are not compared: on overlay filesystems ``/proc/self/maps`` shows the underlying
    layer's, which ``stat`` does not.)"""
    found = False
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                parts = line.split(None, 5)
                if len(parts) == 6:
                    name = parts[5].strip()
                    if name == path + " (deleted)":
                        return False
                    found = found or name == path
    except OSError:
        return False
    return found


def bound_objects(binding):
    """``[(file, base)]``: the mapped runtime objects that the mapped ``binding``'s bound ``hip*`` imports point into,
    one per load base: the runtime the dynamic linker bound it to. Empty when none can be read (no such imports,
    another architecture, a file it cannot parse, a file replaced on disk since it was loaded, or none bound yet: an
    unbound lazy import still points into the binding's own PLT). Only GOT slots inside the binding's writable segments
    are read."""
    if not _is_mapped_file(binding):
        return []
    bias = _load_bias(binding)
    if bias is None:
        return []
    imports, writable = _elf(binding, "hip")
    found = []
    for _, offset in imports:
        if not any(lo <= offset and offset + 8 <= hi for lo, hi in writable):
            continue
        target = ctypes.c_void_p.from_address(bias + offset).value
        where, base = _object_of(target) if target else (None, None)
        if where and os.path.basename(where).startswith(RUNTIME) and base not in [b for _, b in found]:
            found.append((where, base))
    return found


def bound_runtimes(binding):
    """The runtime files of ``bound_objects(binding)``."""
    return [f for f, _ in bound_objects(binding)]


def _resolve(who):
    if _RESOLVED:
        return _RESOLVED[0]
    runtimes = mapped(RUNTIME)
    bindings = [path for name in BINDINGS for path in mapped(name)]
    bound = []
    for binding in bindings:  # every binding: two that name different runtime objects are refused
        for f, base in bound_objects(binding):
            if base not in [b for _, b in bound]:
                bound.append((f, base))
    if len(bound) > 1:
        raise RuntimeChoiceError(
            "%s: torch's HIP bindings %s are bound to %d runtime objects %s: cannot tell which one torch calls"
            % (who, bindings, len(bound), [f for f, _ in bound])
        )
    if bound:
        runtime, base = bound[0]  # the object torch's binding calls
    elif len(runtimes) == 1:
        runtime, base = runtimes[0], None  # one copy mapped: no other to confuse it with
    else:
        raise RuntimeChoiceError(
            "%s: %d HIP runtime copies are mapped (%s) and torch's HIP binding names none of them (%s): cannot tell "
            "which one torch calls"
            % (who, len(runtimes), runtimes, "no import bound yet" if bindings else "not mapped")
        )
    where, at = _object_of(_open(runtime).hipModuleLoadData)
    # the handle opened by name must be the object the GOT names (the same load base), never another mapping
    if where is None or not os.path.basename(where).startswith(RUNTIME) or (base is not None and at != base):
        raise RuntimeChoiceError(
            "%s: %r opened by its name is not the runtime object torch's binding calls (hipModuleLoadData in %r at "
            "%s, the binding's at %s); mapped runtime copies: %s" % (who, runtime, where, at, base, runtimes)
        )
    _RESOLVED.append((runtime, runtime))
    return _RESOLVED[0]


def torch_hip_runtime(who):
    """A ``ctypes.CDLL`` whose ``hip*`` functions are those of the HIP runtime torch is bound to, NOT the first
    ``libamdhip64`` mapped (module docstring); ``.runtime_file`` names that runtime's file. Each call returns a new
    ``CDLL`` object on the same handle, so each caller sets its own function prototypes. ``who`` prefixes the errors
    (``RuntimeChoiceError``: no unambiguous runtime, or the functions found are not the runtime's)."""
    library, runtime_file = _resolve(who)
    hip = _open(library)
    hip.runtime_file = runtime_file
    return hip
