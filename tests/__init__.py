###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import multiprocessing

# Spawned test workers (torch.multiprocessing.spawn, MultiProcessTestCase) never run
# tests/conftest.py, which restores torch.jit.script for the main pytest process, but
# they import this package before their test module. Restore it here too. Checked by
# process name because parent_process() isn't set yet when a worker imports this.
if multiprocessing.current_process().name != "MainProcess":
    try:
        from primus.core.utils.torch_compat import ensure_torch_jit_script
    except ImportError:  # no torch in this environment (e.g. JAX-only)
        pass
    else:
        ensure_torch_jit_script()
