###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""DIAGNOSTIC launcher: ``primus/cli/main.py`` with the gradient probe (``grad_probe.py``) installed.

    torchrun --nproc_per_node 2 tools/diffusion/train_with_grad_probe.py train pretrain --config X.yaml

Options (YAML, ``primus_diffusion_metrics``): ``grad_probe_params``, ``grad_probe_input_modules``, ``grad_probe_step``.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grad_probe  # noqa: E402

grad_probe.install()

from primus.cli.main import main  # noqa: E402

if __name__ == "__main__":
    main()
