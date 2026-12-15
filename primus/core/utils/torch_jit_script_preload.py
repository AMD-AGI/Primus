###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Restore ``torch.jit.script`` as a side effect of being imported.

Meant for ``set_forkserver_preload``: the forkserver daemon imports the modules
it is given by name, and every worker it forks inherits that state. Workers
unpickle their dataset, which imports ``megatron.core`` and with it
``megatron/core/jit.py``, which needs ``torch.jit.script`` at import time.
"""

from primus.core.utils.torch_compat import ensure_torch_jit_script

ensure_torch_jit_script()
