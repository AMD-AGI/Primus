###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dataset agent: onboard a Hugging Face dataset onto a Primus backend.

Pipeline: inspect -> infer schema -> normalize to a canonical schema -> validate
(unit tests) -> generate backend glue on a *git branch* -> recommend how to run.
"""
