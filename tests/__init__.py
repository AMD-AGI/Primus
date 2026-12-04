###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import multiprocessing

# Workers started with the spawn method (torch.multiprocessing.spawn,
# MultiProcessTestCase) are fresh interpreters: they never run tests/conftest.py,
# but they re-import their test module through this package. Restore
# torch.jit.script here so the worker's `import megatron.core` (whose jit.py calls
# torch.jit.script) works on torch builds that dropped it. The main pytest process
# does this in tests/conftest.py's pytest_configure instead, after the aiter warmup.
#
# A spawned worker imports this package while unpickling its target, BEFORE
# multiprocessing sets parent_process(), but after it names the process (e.g.
# "SpawnProcess-1", or "process 0" for MultiProcessTestCase), so check the name.
if multiprocessing.current_process().name != "MainProcess" or multiprocessing.parent_process() is not None:
    try:
        from primus.core.utils.torch_compat import ensure_torch_jit_script
    except ImportError:  # no torch in this environment (e.g. JAX-only)
        pass
    else:
        ensure_torch_jit_script()
