###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Capability marks for tests of a feature that needs members of torch the image's torch may not have.

``requires_torch_pipelining`` skips a test on a torch that the slice runner refuses
(:func:`slice_runner.torch_pipelining_problems`), and the skip reason is the runner's own message, which names every missing
member. The product refuses such a torch cleanly at setup, so a test of the refused feature cannot run there; a test of the
refusal itself carries no mark.
"""

import pytest

from primus.backends.diffusion.diffusers.distributed import slice_runner

_PIPELINING_PROBLEMS = slice_runner.torch_pipelining_problems()

requires_torch_pipelining = pytest.mark.skipif(
    _PIPELINING_PROBLEMS is not None, reason=_PIPELINING_PROBLEMS or ""
)
