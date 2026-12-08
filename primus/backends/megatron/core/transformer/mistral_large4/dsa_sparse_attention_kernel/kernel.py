###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""The top-k sparse attention kernels' wrapper: ``build(s, b, H, device) -> f``; ``f(q, k, v, idx) -> (o, lse)``,
differentiable in q, k and v.

``f.fwd`` and ``f.bwd`` are the same forward and backward outside autograd, the forward returning its kept state;
``f.fwd`` can take the key bitmask an earlier ``f.fwd`` on the same ``idx`` returned instead of building it again.

``build`` loads the four code objects (``k2v0_abi.py`` names them and their argument layouts) through the HIP runtime
torch is bound to (``hip_runtime``: with a second runtime copy mapped, e.g. hip-python's on the TP-overlap path, the
one torch uses, not the first one mapped). ``f``'s forward checks its inputs' metadata (shape, dtype, device,
contiguity; it reads no value), allocates the output, the log-sum-exp and the state its backward needs (the keys'
bitmask and the rows' scaled log-sum-exp), and launches the mask build and the forward on the current stream; the
backward allocates the gradients and a row-term scratch and launches the row term (output · output gradient) and one
kernel whose workgroups compute dk and dv (key-outer) and dq (query-outer). No framework operation computes any part
of the op.

A return code of a load or a launch is classified by ``hip_errors.refused`` (the rule the indexer kernels share): a
refusal is ``KernelError``, the kernels' own failure. In a backward, ``f.on_failure(error)`` (set by the caller) is
called before the error is raised: a refused backward launch cannot fall back, since the forward's saved state is the
kernels', so the error propagates out of the backward and fails that step; the caller turns the kernels off for the
device from then on.
"""
import ctypes
import os
import types

import torch

from primus.backends.megatron.core.transformer.mistral_large4.hip_errors import (
    KernelError,
    refused,
)
from primus.backends.megatron.core.transformer.mistral_large4.hip_runtime import (
    RuntimeChoiceError,
    torch_hip_runtime,
)

__all__ = ["build", "KernelError"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_D = 128
_H = 8
_TOPK = 2048
_S_BLOCK = 256
_S_MAX = 8192


def _refused(hip, rc, what):
    """Raise for the runtime's refusal ``rc`` of ``what`` (``hip_errors.refused``): ``KernelError`` after clearing
    the runtime's per-thread last error; a sticky fault (``hip_errors.STICKY``) as RuntimeError, not cleared; out of
    memory (``hip_errors.OUT_OF_MEMORY``) cleared and raised as ``torch.cuda.OutOfMemoryError``, never a fallback:
    the eager path needs more memory."""
    refused(hip, rc, "k2v0", what)


def _load_abi():
    # the table's text, executed into a plain namespace: no import machinery, no cache
    ns = {"__name__": "k2v0_abi"}
    with open(os.path.join(_HERE, "k2v0_abi.py")) as fh:
        exec(compile(fh.read(), "k2v0_abi.py", "exec"), ns)
    return types.SimpleNamespace(T=ns["T"], KERNELS=ns["KERNELS"])


def _prototypes(hip):
    """The module interface's prototypes, set on the runtime library ``hip``."""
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


def _load(hip, spec):
    """One code object of the table (``spec``: its file and symbol), loaded through the module interface: ``(image,
    module, function)``, the first two to be kept alive as long as the function is launched."""
    with open(os.path.join(_HERE, spec["file"]), "rb") as fh:
        image = ctypes.create_string_buffer(fh.read())
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    rc = hip.hipModuleLoadData(ctypes.byref(module), image)
    if rc != 0:
        _refused(hip, rc, "the runtime refused the code object %s" % spec["file"])
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, spec["symbol"].encode())
    if rc != 0:
        _refused(hip, rc, "no kernel %s in %s" % (spec["symbol"], spec["file"]))
    return image, module, fn


def build(s, b, H, device):
    if not (isinstance(s, int) and isinstance(b, int) and isinstance(H, int)):
        raise ValueError("k2v0: s, b and H are Python ints")
    if b != 1 or H != _H or s < _S_BLOCK or s > _S_MAX or s % _S_BLOCK != 0:
        raise ValueError(
            "k2v0: refused: b must be 1, H %d, s a multiple of %d from %d to %d"
            % (_H, _S_BLOCK, _S_BLOCK, _S_MAX)
        )
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("k2v0: refused: a device of the framework's accelerator kind is required")
    abi = _load_abi()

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
        _prototypes(hip)
        for name, spec in abi.KERNELS.items():
            image, module, fn = _load(hip, spec)
            funcs[name] = fn
            keep.append((image, module))

    f = _wrap(s, b, H, dev, _launcher(hip, funcs, abi, dev))
    f._k2v0_keep = keep  # the loaded images and modules live as long as f
    return f


def _launcher(hip, funcs, abi, dev):
    """``launch(name, grid, values)``: one launch of the table's kernel ``name`` (``funcs[name]``, loaded through
    ``hip``) on ``dev``'s current stream, its arguments packed as the table lays them out; a refusal is raised
    (``_refused``)."""
    T = abi.T

    def launch(name, grid, values):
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
            _refused(hip, rc, "the launch of %s failed (%d)" % (name, rc))

    return launch


def _wrap(s, b, H, dev, launch):
    """``f`` (with ``f.fwd`` and ``f.bwd``) for length ``s``, ``b`` and ``H`` on ``dev``, launching through
    ``launch(name, grid, values)`` (``_launcher``'s)."""
    stride = b * H * _D  # elements per sequence position
    words = s // 32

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
    mask_shape = (b, s, words)

    def _forward(q, k, v, idx, mask=None):
        _guard(q, qkv_shape, torch.bfloat16, "q")
        _guard(k, qkv_shape, torch.bfloat16, "k")
        _guard(v, qkv_shape, torch.bfloat16, "v")
        _guard(idx, (b, s, _TOPK), torch.int32, "idx")
        if mask is not None:  # the bitmask an earlier forward on the same idx built: read only, reused
            _guard(mask, mask_shape, torch.int32, "the key bitmask")
        o = torch.empty(o_shape, dtype=torch.bfloat16, device=dev)
        lse = torch.empty((b, H, s), dtype=torch.float32, device=dev)
        nl2 = torch.empty((b, H, s), dtype=torch.float32, device=dev)  # kept state
        if mask is None:
            mask = torch.empty(mask_shape, dtype=torch.int32, device=dev)  # kept state
            launch("mask", (s // 16, 1, 1), [idx, mask, s])
        launch(
            "fwd", (H, s // 128, b), [q, k, v, o, lse, o, o, o, o, o, mask, nl2, s, s, stride, stride, _D, 0]
        )
        return o, lse, mask, nl2

    def _backward(g, q, k, v, o, mask, nl2):
        _guard(g, o_shape, torch.bfloat16, "the output gradient")
        delta = torch.empty((b, H, s), dtype=torch.float32, device=dev)  # the backward's declared scratch
        dq = torch.empty(qkv_shape, dtype=torch.bfloat16, device=dev)
        dk = torch.empty(qkv_shape, dtype=torch.bfloat16, device=dev)
        dv = torch.empty(qkv_shape, dtype=torch.bfloat16, device=dev)
        launch("delta", (b * 4 * (s // 8), 1, 1), [o, g, delta, delta, b, s])
        launch(
            "kvqo",
            (2 * b * (s // 128) * H, 1, 1),  # the key-outer role's workgroups, then the query-outer's
            [q, k, v, g, nl2, delta, dk, dv, mask, mask, mask, dq, s, s, s, stride, stride, _D],
        )
        return dq, dk, dv

    def bwd(g, q, k, v, o, mask, nl2):
        try:
            return _backward(g, q, k, v, o, mask, nl2)
        except (
            KernelError
        ) as e:  # no fallback for this step: the caller is told (off for the device), it is raised
            on_failure = getattr(f, "on_failure", None)
            if on_failure is not None:
                on_failure(e)
            raise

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
            if g_o is None:  # only lse was used: no gradient
                return None, None, None, None
            q, k, v, o, mask, nl2 = ctx.saved_tensors
            dq, dk, dv = bwd(g_o, q, k, v, o, mask, nl2)
            return dq, dk, dv, None

    def f(q, k, v, idx):
        return _K2V0.apply(q, k, v, idx)

    # one call's forward and backward outside autograd, for a caller's own differentiable function (the
    # micro-batch and head-group loop in __init__.py): f.fwd(q, k, v, idx, mask=None) -> (o, lse, mask, nl2), the
    # last two the call's kept state (a mask given is the one an earlier f.fwd on the same idx returned, not built
    # again); f.bwd(g, q, k, v, o, mask, nl2) -> (dq, dk, dv). Same guards, allocations and launches as f's.
    f.fwd = _forward
    f.bwd = bwd
    return f
