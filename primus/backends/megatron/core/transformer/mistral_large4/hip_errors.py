###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The HIP return codes of a code-object load or a launch, for the Mistral Large 4 kernels that launch through HIP's
module interface with ``ctypes`` (``dsa_indexer_kernel``, ``dsa_sparse_attention_kernel``): one table and one rule
for both.

``refused(hip, rc, who, what)`` raises for a non-zero ``rc``:

* out of memory (``OUT_OF_MEMORY``): cleared from the runtime's per-thread last error, raised as
  ``torch.cuda.OutOfMemoryError``, never a fallback: the eager paths need more memory than the kernels;
* a sticky fault (``STICKY``: the context is unusable, often from an earlier kernel): raised as ``RuntimeError`` and
  not cleared, not the kernels' to hide;
* any other code refuses this call: cleared, so torch's next launch check does not report it against an unrelated
  operation, and raised as ``KernelError``, the kernels' own failure (the caller turns them off for the device).
"""

import torch

__all__ = ["KernelError", "STICKY", "OUT_OF_MEMORY", "refused"]


class KernelError(RuntimeError):
    """The kernels' own failure: no unambiguous runtime, the runtime refused a code object or a launch, or a launch
    the wrapper cannot make (no workspace, an argument list that does not match the kernel's). The caller turns the
    kernels off for the device; any other error is not the kernels' and propagates. A refusal by the runtime is
    cleared from its per-thread last error first."""


# HIP's error codes (hip_runtime_api.h) for a fault that leaves the context unusable, not a refusal of this call:
# hipErrorECCNotCorrectable 214, hipErrorIllegalAddress 700, hipErrorLaunchTimeOut 702, hipErrorContextIsDestroyed 709,
# hipErrorAssert 710, hipErrorLaunchFailure 719, hipErrorUnknown 999. Other codes refuse the call (701
# hipErrorLaunchOutOfResources, 704/705 peer access, 708, 712/713 host memory registration, ...).
STICKY = frozenset([214, 700, 702, 709, 710, 719, 999])
OUT_OF_MEMORY = 2  # hipErrorOutOfMemory


def refused(hip, rc, who, what):
    """Raise for the non-zero HIP return code ``rc`` of ``what`` (module docstring); ``who`` prefixes the message.
    ``hip`` is the runtime library (its ``hipGetLastError`` clears the per-thread last error)."""
    if rc == OUT_OF_MEMORY:
        hip.hipGetLastError()
        raise torch.cuda.OutOfMemoryError("%s: %s: out of memory (HIP error %d)" % (who, what, rc))
    if rc in STICKY:
        raise RuntimeError("%s: %s: a device fault (HIP error %d): the context is unusable" % (who, what, rc))
    hip.hipGetLastError()
    raise KernelError("%s: %s" % (who, what))
