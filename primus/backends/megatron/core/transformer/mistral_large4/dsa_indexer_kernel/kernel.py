###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The DSA indexer kernels' wrapper: ``build(s, b, device) -> f``; ``f(q, k, w) -> idx`` (int32 ``[1, s, 2048]``).

* The two code objects (``k1v0.co``, the scores; ``k1c2_select.co``, the top-k) are loaded once per device through the
  HIP runtime torch is bound to (``hip_runtime``: not merely the first one mapped), before any memory is allocated
  for them.
* One fp32 workspace per device, ``[1, S, S]`` for the longest length ``S`` built in the process, held in ``_HELD``
  and by nothing else. A longer build frees the held one before allocating; an out-of-memory error there is raised (the
  naive path needs more memory, so there is nothing to fall back to). Both kernels address the first
  ``4 * s * s`` bytes at pitch ``s``, so a shorter length runs on a longer buffer; each launch reads the buffer's
  address at its own call.
* ``f``: checks the inputs' metadata, allocates the output, launches the score kernel into the workspace and the select
  kernel from it into the output, on the current stream, with nothing allocated between the two launches. A row with
  fewer than 2048 causal keys holds all of them, and its other slots hold -1, as ``fused_qk_topk_naive``'s
  do.

A call on another stream than the workspace's last use (at first, the stream it was allocated on) waits for that
stream first and records itself on the buffer, so the calls stay ordered and the allocator keeps the buffer while
any stream that used it may still run on it. Not checked here (the caller's conditions): one thread (a second
thread's score launch between a first call's two launches would give the first call the second's result), no
CUDA-graph capture.
"""
import ctypes
import os

import torch

from primus.backends.megatron.core.transformer.mistral_large4.hip_runtime import (
    RuntimeChoiceError,
    torch_hip_runtime,
)

TOPK = 2048
HEADS, HEAD_DIM = 32, 128
MIN_SEQ, MAX_SEQ, SEQ_STEP = 256, 8192, 256
SCORE_KEYS, SCORE_QUERIES, SCORE_THREADS = (
    256,
    64,
    256,
)  # the score kernel: keys and queries per workgroup, threads
SELECT_THREADS = 64  # the select kernel: one wave per row
ALIGN = 16  # the score kernel reads q, k and w with 16-byte loads (buffer_load_dwordx4)

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCORE_OBJECT, _SCORE_KERNEL = "k1v0.co", b"k1v0_score"
_SELECT_OBJECT, _SELECT_KERNEL = "k1c2_select.co", b"k1c2_select"


class KernelError(RuntimeError):
    """The kernels' own failure: no unambiguous runtime, the runtime refused a code object or a launch, or there is no
    workspace to launch on. The caller turns the kernels off for the device; any other error is not the kernels' and
    propagates. A refusal by the runtime is cleared from its per-thread last error first, so torch's next launch check
    does not report it against an unrelated operation."""


_HELD = {}  # device index -> the workspace, fp32 [1, S, S]: the only lasting reference to it
_LAST_STREAM = {}  # device index -> the stream of the workspace's last use
_LOADED = {}  # device index -> (score function, select function, what keeps the modules alive)
_HIP = []  # the runtime library, opened once, its prototypes set once


def _runtime_library():
    """The HIP runtime torch is bound to (``hip_runtime.torch_hip_runtime``), opened once, its prototypes set once.
    Not the first ``libamdhip64`` in ``/proc/self/maps``: a second copy of the runtime (hip-python's, on the TP-overlap
    path) can be mapped and listed first, and a code object loaded there is unknown to torch's runtime."""
    if _HIP:
        return _HIP[0]
    try:
        hip = torch_hip_runtime("dsa_indexer_kernel")
    except RuntimeChoiceError as e:
        raise KernelError(str(e)) from None
    hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    hip.hipModuleLoadData.restype = ctypes.c_int
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleGetFunction.restype = ctypes.c_int
    hip.hipModuleLaunchKernel.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.c_uint] * 7
        + [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
    )
    hip.hipModuleLaunchKernel.restype = ctypes.c_int
    hip.hipGetLastError.argtypes = []
    hip.hipGetLastError.restype = ctypes.c_int
    _HIP.append(hip)
    return hip


def _load(hip, name, kernel):
    """One code object, loaded through the module interface; returns what must stay alive."""
    with open(os.path.join(_HERE, name), "rb") as fh:
        image = fh.read()
    image_buf = ctypes.create_string_buffer(image, len(image))
    module = ctypes.c_void_p()
    function = ctypes.c_void_p()
    rc = hip.hipModuleLoadData(ctypes.byref(module), image_buf)
    if rc != 0:
        _refused(hip, rc, "hipModuleLoadData returned %d for %s" % (rc, name))
    rc = hip.hipModuleGetFunction(ctypes.byref(function), module, kernel)
    if rc != 0:
        _refused(hip, rc, "hipModuleGetFunction returned %d for %s" % (rc, name))
    return image_buf, module, function


# HIP's error codes (hip_runtime_api.h) for a fault that leaves the context unusable, not a refusal of this call:
# hipErrorECCNotCorrectable 214, hipErrorIllegalAddress 700, hipErrorLaunchTimeOut 702, hipErrorContextIsDestroyed 709,
# hipErrorAssert 710, hipErrorLaunchFailure 719, hipErrorUnknown 999. Other codes refuse the call (701
# hipErrorLaunchOutOfResources, 704/705 peer access, 708, 712/713 host memory registration, ...).
STICKY = frozenset([214, 700, 702, 709, 710, 719, 999])
OUT_OF_MEMORY = 2  # hipErrorOutOfMemory


def _refused(hip, rc, what):
    """Raise KernelError for a call the runtime refused, after clearing the runtime's per-thread last error. A sticky
    fault (``STICKY``: the context is unusable, often from an earlier kernel) is raised as RuntimeError and not
    cleared: it is not the kernels' to hide. Out of memory (``OUT_OF_MEMORY``) is cleared and raised as
    ``torch.cuda.OutOfMemoryError``, never a fallback: the naive path needs more memory."""
    if rc == OUT_OF_MEMORY:
        hip.hipGetLastError()
        raise torch.cuda.OutOfMemoryError("dsa_indexer_kernel: %s: out of memory (HIP error %d)" % (what, rc))
    if rc in STICKY:
        raise RuntimeError(
            "dsa_indexer_kernel: %s: a device fault (HIP error %d): the context is unusable" % (what, rc)
        )
    hip.hipGetLastError()
    raise KernelError("dsa_indexer_kernel: " + what)


def _modules(index, dev):
    if index not in _LOADED:
        hip = _runtime_library()
        with torch.cuda.device(dev):
            score_keep = _load(hip, _SCORE_OBJECT, _SCORE_KERNEL)
            select_keep = _load(hip, _SELECT_OBJECT, _SELECT_KERNEL)
        _LOADED[index] = (score_keep[2], select_keep[2], (score_keep, select_keep))
    return _LOADED[index]


def _empty(shape, dev):
    return torch.empty(shape, dtype=torch.float32, device=dev)


def _grow(index, s, dev):
    """The device's one workspace, 4 * S * S bytes for the longest length S built so far. A longer length frees the
    held one, then allocates its own (the dict's entry is the only reference). An out-of-memory error there is
    raised as any allocation's: the naive path would need more (a per-call fp32 [b, s, s] score matrix and the
    additive mask), so there is nothing to fall back to. A buffer's last use starts as the stream it was allocated
    on, so its first call on another stream waits for that stream and records itself on the buffer (``_order``);
    the buffer it replaces was recorded on every stream that used it."""
    held = _HELD.get(index)
    if held is not None and held.numel() >= s * s:
        return
    del held
    _HELD.pop(index, None)
    _LAST_STREAM.pop(index, None)
    _HELD[index] = _empty((1, s, s), dev)
    _LAST_STREAM[index] = torch.cuda.current_stream(dev)  # the allocation stream: the buffer's first use


def release(index):
    """Drop the device's workspace (after a failure: the caller no longer launches on it)."""
    _HELD.pop(index, None)
    _LAST_STREAM.pop(index, None)


def _order(index, stream):
    """The workspace's use on `stream` after its last use on another stream (and the allocator told of the new one)."""
    last = _LAST_STREAM.get(index)
    if last is not None and last != stream:
        stream.wait_stream(last)
        _HELD[index].record_stream(stream)
    _LAST_STREAM[index] = stream


def build(s, b, device):
    if b != 1:
        raise ValueError("dsa_indexer_kernel: b must be 1, got %r" % (b,))
    if not isinstance(s, int) or s < MIN_SEQ or s > MAX_SEQ or s % SEQ_STEP != 0:
        raise ValueError(
            "dsa_indexer_kernel: s must be a multiple of %d from %d to %d, got %r"
            % (SEQ_STEP, MIN_SEQ, MAX_SEQ, s)
        )
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("dsa_indexer_kernel: the device must be a GPU device, got %r" % (device,))
    index = torch.cuda.current_device() if dev.index is None else dev.index
    dev = torch.device("cuda", index)

    # the code objects first: a failed load leaves no workspace behind
    score_fn, select_fn, _ = _modules(index, dev)
    _grow(index, s, dev)

    launch = _runtime_library().hipModuleLaunchKernel
    score_grid_x = s // SCORE_KEYS
    score_grid_y = s // SCORE_QUERIES
    q_shape, k_shape, w_shape = (s, 1, HEADS, HEAD_DIM), (s, 1, HEAD_DIM), (s, 1, HEADS)

    def guard(q, k, w):
        # metadata only; it refuses and repairs nothing
        if (
            tuple(q.shape) != q_shape
            or q.dtype != torch.bfloat16
            or q.device != dev
            or not q.is_contiguous()
            or tuple(k.shape) != k_shape
            or k.dtype != torch.bfloat16
            or k.device != dev
            or not k.is_contiguous()
            or tuple(w.shape) != w_shape
            or w.dtype != torch.float32
            or w.device != dev
            or not w.is_contiguous()
            or any(t.data_ptr() % ALIGN for t in (q, k, w))
        ):
            raise ValueError(
                "dsa_indexer_kernel: q, k, w must be contiguous [s,1,32,128] bf16, [s,1,128] bf16, [s,1,32] f32 "
                "on the device, at %d-byte aligned addresses" % ALIGN
            )

    def launch_score(q, k, w):
        # the last argument (full_write) 0: workgroups wholly past the causal diagonal end without writing, as the
        # select reads only each row's causal keys
        stream = torch.cuda.current_stream(dev).cuda_stream
        a_q = ctypes.c_void_p(q.data_ptr())
        a_k = ctypes.c_void_p(k.data_ptr())
        a_w = ctypes.c_void_p(w.data_ptr())
        a_m = ctypes.c_void_p(_HELD[index].data_ptr())
        a_s = ctypes.c_uint32(s)
        a_f = ctypes.c_uint32(0)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(a_q),
            ctypes.addressof(a_k),
            ctypes.addressof(a_w),
            ctypes.addressof(a_m),
            ctypes.addressof(a_s),
            ctypes.addressof(a_f),
        )
        rc = launch(score_fn, score_grid_x, score_grid_y, 1, SCORE_THREADS, 1, 1, 0, stream, params, None)
        if rc != 0:
            _refused(_runtime_library(), rc, "hipModuleLaunchKernel returned %d for the score kernel" % rc)

    def launch_select(idx):
        stream = torch.cuda.current_stream(dev).cuda_stream
        a_m = ctypes.c_void_p(_HELD[index].data_ptr())
        a_o = ctypes.c_void_p(idx.data_ptr())
        a_s = ctypes.c_uint32(s)
        params = (ctypes.c_void_p * 3)(ctypes.addressof(a_m), ctypes.addressof(a_o), ctypes.addressof(a_s))
        rc = launch(select_fn, s, 1, 1, SELECT_THREADS, 1, 1, 0, stream, params, None)
        if rc != 0:
            _refused(_runtime_library(), rc, "hipModuleLaunchKernel returned %d for the select kernel" % rc)

    def whole(q, k, w):
        guard(q, k, w)
        # released, or replaced by a longer build that ran out of memory: grown again for this length (an
        # out-of-memory error here is raised), so a failed longer length never turns working ones off
        _grow(index, s, dev)
        with torch.cuda.device(dev):  # the launches under the tensors' device, whichever is current
            _order(index, torch.cuda.current_stream(dev))
            # the output is allocated before the score launch: nothing is allocated between the two launches
            idx = torch.empty((1, s, TOPK), dtype=torch.int32, device=dev)
            launch_score(q, k, w)
            launch_select(idx)
        return idx

    return whole
