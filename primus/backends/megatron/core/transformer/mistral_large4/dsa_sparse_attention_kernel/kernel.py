###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""The top-k sparse attention kernels' wrapper: ``build(s, b, H, device) -> f``; ``f(q, k, v, idx) -> (o, lse)``,
differentiable in q, k and v.

``f.fwd`` and ``f.bwd`` are the same forward and backward outside autograd, the forward returning its kept state.

``build`` loads the four code objects (``k2v0_abi.py`` names them and their argument layouts) through the HIP runtime
torch is bound to (``hip_runtime``: with a second runtime copy mapped, e.g. hip-python's on the TP-overlap path, the
one torch uses, not the first one mapped). ``f``'s forward checks its inputs' metadata (shape, dtype, device,
contiguity; it reads no value), allocates the output, the log-sum-exp and the state its backward needs (the keys'
bitmask and the rows' scaled log-sum-exp), and launches the mask build and the forward on the current stream; the
backward allocates the gradients and a row-term scratch and launches the row term (output · output gradient) and one
kernel whose workgroups compute dk and dv (key-outer) and dq (query-outer). No framework operation computes any part
of the op.
"""
import ctypes
import os
import types

import torch

from primus.backends.megatron.core.transformer.mistral_large4.hip_runtime import (
    RuntimeChoiceError,
    torch_hip_runtime,
)


class KernelError(RuntimeError):
    """The kernels' own failure: no unambiguous runtime, the runtime refused a code object or a launch, or a call that
    does not match a kernel's arguments. The caller turns the kernels off for the device; any other error is not the
    kernels' and propagates. A refusal by the runtime is cleared from its per-thread last error first."""


# HIP's error codes (hip_runtime_api.h) for a fault that leaves the context unusable, not a refusal of this call:
# hipErrorECCNotCorrectable 214, hipErrorIllegalAddress 700, hipErrorLaunchTimeOut 702, hipErrorContextIsDestroyed 709,
# hipErrorAssert 710, hipErrorLaunchFailure 719, hipErrorUnknown 999. Other codes refuse the call (701
# hipErrorLaunchOutOfResources, 704/705 peer access, 708, 712/713 host memory registration, ...).
STICKY = frozenset([214, 700, 702, 709, 710, 719, 999])
OUT_OF_MEMORY = 2  # hipErrorOutOfMemory

_HERE = os.path.dirname(os.path.abspath(__file__))
_D = 128
_H = 8
_TOPK = 2048
_S_BLOCK = 256
_S_MAX = 8192


def _load_abi():
    # the table's text, executed into a plain namespace: no import machinery, no cache
    ns = {"__name__": "k2v0_abi"}
    with open(os.path.join(_HERE, "k2v0_abi.py")) as fh:
        exec(compile(fh.read(), "k2v0_abi.py", "exec"), ns)
    return types.SimpleNamespace(T=ns["T"], KERNELS=ns["KERNELS"])


def build(s, b, H, device):
    if not (isinstance(s, int) and isinstance(b, int) and isinstance(H, int)):
        raise ValueError("k2v0: s, b and H are Python ints")
    if b != 1 or H != _H or s < _S_BLOCK or s > _S_MAX or s % _S_BLOCK != 0:
        raise ValueError("k2v0: refused: b must be 1, H 8, s a multiple of 256 from 256 to 8192")
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("k2v0: refused: a device of the framework's accelerator kind is required")
    abi = _load_abi()
    T = abi.T

    # Load the staged objects inside the framework's own device context manager: it selects the device for the
    # load, restores the earlier one on exit and sets nothing that outlives build().
    funcs, keep = {}, []
    with torch.cuda.device(dev):
        # maps the runtime, makes the context; dev as the framework resolves it
        dev = torch.empty(1, device=dev).device
        # the runtime torch is bound to, not merely the first one mapped (hip_runtime)
        try:
            hip = torch_hip_runtime("k2v0")
        except RuntimeChoiceError as e:
            raise KernelError(str(e)) from None
        hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        hip.hipModuleLoadData.restype = ctypes.c_int
        hip.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        hip.hipModuleGetFunction.restype = ctypes.c_int
        hip.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p]
            + [ctypes.c_uint32] * 7
            + [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        )
        hip.hipModuleLaunchKernel.restype = ctypes.c_int
        hip.hipGetLastError.argtypes = []
        hip.hipGetLastError.restype = ctypes.c_int

        def refused(rc, what):
            # out of memory is raised (cleared first), never a fallback: the eager path needs more memory
            if rc == OUT_OF_MEMORY:
                hip.hipGetLastError()
                raise torch.cuda.OutOfMemoryError("k2v0: %s: out of memory (HIP error %d)" % (what, rc))
            # a sticky fault (the context is unusable, often from an earlier kernel) is raised and not cleared
            if rc in STICKY:
                raise RuntimeError(
                    "k2v0: %s: a device fault (HIP error %d): the context is unusable" % (what, rc)
                )
            hip.hipGetLastError()  # a refusal: cleared first, so torch's next check does not see it
            raise KernelError("k2v0: " + what)

        for name, spec in abi.KERNELS.items():
            with open(os.path.join(_HERE, spec["file"]), "rb") as fh:
                image = ctypes.create_string_buffer(fh.read())
            module, fn = ctypes.c_void_p(), ctypes.c_void_p()
            rc = hip.hipModuleLoadData(ctypes.byref(module), image)
            if rc != 0:
                refused(rc, "the runtime refused the code object %s" % spec["file"])
            rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, spec["symbol"].encode())
            if rc != 0:
                refused(rc, "no kernel %s in %s" % (spec["symbol"], spec["file"]))
            funcs[name] = fn
            keep.append((image, module))

    stride = b * H * _D  # elements per sequence position
    words = s // 32

    def _launch(name, grid, values):
        spec = abi.KERNELS[name]
        if len(values) != len(spec["args"]):
            raise KernelError("k2v0: argument count of %s" % name)
        cells = []
        for (_, kind), val in zip(spec["args"], values):
            if kind == T:
                cells.append(ctypes.c_void_p(val.data_ptr()))
                cells.append(ctypes.c_int32(val.numel()))
            else:
                cells.append(ctypes.c_int32(int(val)))
        params = (ctypes.c_void_p * len(cells))(
            *[ctypes.cast(ctypes.pointer(c), ctypes.c_void_p) for c in cells]
        )
        # the framework's current stream, taken at the call
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = hip.hipModuleLaunchKernel(
            funcs[name],
            grid[0],
            grid[1],
            grid[2],
            spec["block"],
            1,
            1,
            0,
            ctypes.c_void_p(stream),
            params,
            None,
        )
        if rc != 0:
            refused(rc, "the launch of %s failed (%d)" % (name, rc))

    def _guard(t, shape, dtype, what):
        if (
            not isinstance(t, torch.Tensor)
            or tuple(t.shape) != shape
            or t.dtype != dtype
            or t.device != dev
            or not t.is_contiguous()
        ):
            raise ValueError(
                "k2v0: refused: %s must be %s %s, contiguous, on the device" % (what, dtype, shape)
            )

    qkv_shape = (s, b, H, _D)
    o_shape = (s, b, H * _D)

    def _forward(q, k, v, idx):
        _guard(q, qkv_shape, torch.bfloat16, "q")
        _guard(k, qkv_shape, torch.bfloat16, "k")
        _guard(v, qkv_shape, torch.bfloat16, "v")
        _guard(idx, (b, s, _TOPK), torch.int32, "idx")
        o = torch.empty(o_shape, dtype=torch.bfloat16, device=dev)
        lse = torch.empty((b, H, s), dtype=torch.float32, device=dev)
        mask = torch.empty((b, s, words), dtype=torch.int32, device=dev)  # kept state
        nl2 = torch.empty((b, H, s), dtype=torch.float32, device=dev)  # kept state
        _launch("mask", (s // 16, 1, 1), [idx, mask, s])
        _launch(
            "fwd", (H, s // 128, b), [q, k, v, o, lse, o, o, o, o, o, mask, nl2, s, s, stride, stride, _D, 0]
        )
        return o, lse, mask, nl2

    def _backward(g, q, k, v, o, mask, nl2):
        _guard(g, o_shape, torch.bfloat16, "the output gradient")
        delta = torch.empty((b, H, s), dtype=torch.float32, device=dev)  # the backward's declared scratch
        dq = torch.empty(qkv_shape, dtype=torch.bfloat16, device=dev)
        dk = torch.empty(qkv_shape, dtype=torch.bfloat16, device=dev)
        dv = torch.empty(qkv_shape, dtype=torch.bfloat16, device=dev)
        _launch("delta", (b * 4 * (s // 8), 1, 1), [o, g, delta, delta, b, s])
        _launch(
            "kvqo",
            (2 * b * (s // 128) * H, 1, 1),  # the key-outer role's workgroups, then the query-outer's
            [q, k, v, g, nl2, delta, dk, dv, mask, mask, mask, dq, s, s, s, stride, stride, _D],
        )
        return dq, dk, dv

    class _K2V0(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, idx):
            o, lse, mask, nl2 = _forward(q, k, v, idx)
            # the kept state too: saved-tensor hooks see all of it
            ctx.save_for_backward(q, k, v, o, mask, nl2)
            ctx.mark_non_differentiable(lse)
            ctx.set_materialize_grads(False)  # no zero tensor for lse's gradient
            return o, lse

        @staticmethod
        def backward(ctx, g_o, g_lse):
            q, k, v, o, mask, nl2 = ctx.saved_tensors
            try:
                dq, dk, dv = _backward(g_o, q, k, v, o, mask, nl2)
            except KernelError:  # a launch failure: the caller turns the device off, then it is raised
                getattr(f, "on_failure", lambda: None)()
                raise
            return dq, dk, dv, None

    def f(q, k, v, idx):
        return _K2V0.apply(q, k, v, idx)

    def bwd(g, q, k, v, o, mask, nl2):
        try:
            return _backward(g, q, k, v, o, mask, nl2)
        except KernelError:  # as _K2V0's backward: the caller turns the device off, then it is raised
            getattr(f, "on_failure", lambda: None)()
            raise

    # one call's forward and backward outside autograd, for a caller's own differentiable function (the
    # micro-batch and head-group loop in __init__.py): f.fwd(q, k, v, idx) -> (o, lse, mask, nl2), the last two
    # the call's kept state; f.bwd(g, q, k, v, o, mask, nl2) -> (dq, dk, dv). Same guards, allocations and
    # launches as f's.
    f.fwd = _forward
    f.bwd = bwd

    f._k2v0_keep = keep  # the loaded images and modules live as long as f
    return f
