###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

# Megatron-LM's megatron/core/jit.py calls torch.jit.script at import time, and
# torch 2.16 nightlies no longer export it. Training is covered because
# primus.backends.megatron runs this before importing Megatron, but many tests
# import megatron.core directly, and torch.multiprocessing.spawn workers
# re-import only the test module. Every test module (and every spawned worker
# that unpickles a test function) imports this package first, so run it here.
try:
    import torch  # noqa: F401
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
else:
    from primus.core.utils.torch_compat import ensure_torch_jit_script

    ensure_torch_jit_script()
