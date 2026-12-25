###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The trainer arguments the setup-check tests (``DiffusersTrainer._validate_run_options``) build: a namespace with only the
``parallelism`` / ``data`` / ``training`` sections."""

from types import SimpleNamespace


def _trainer_args(**parallelism):
    return SimpleNamespace(sections={"parallelism": parallelism, "data": {}, "training": {}})
