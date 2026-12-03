###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
import sys

from primus.agents.dataset_agent.cli import main

if __name__ == "__main__":
    code = main()
    # pyarrow/`datasets` streaming can abort in C++ teardown at interpreter exit ("terminate called
    # without an active exception") and turn a successful run into a non-zero exit. Everything is
    # written and flushed by now, so leave without running interpreter teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
