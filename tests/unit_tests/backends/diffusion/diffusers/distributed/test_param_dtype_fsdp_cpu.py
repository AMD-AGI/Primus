###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``param_dtype: bfloat16`` on 2-rank FSDP2 (gloo, CPU, spawned workers): Flux trains in bf16, a bf16 Wan with its fp32 modules
is refused naming the key. See ``param_dtype_worker.py``."""

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    param_dtype_worker,
)


def _rendezvous_file():
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    os.unlink(path)  # the store creates it; a stale file of an earlier run would be read as a live store
    return path


def _spawn(case, bf16_all_gather=False):
    init_file = _rendezvous_file()
    try:
        mp.spawn(param_dtype_worker.run, args=(2, init_file, case, bf16_all_gather), nprocs=2, join=True)
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)


@pytest.mark.parametrize("bf16_all_gather", [False, True], ids=["plain", "bf16_all_gather"])
def test_flux_trains_in_bfloat16_on_two_fsdp2_ranks(bf16_all_gather):
    _spawn("flux", bf16_all_gather)


def test_a_bfloat16_wan_with_fp32_modules_is_refused_before_fsdp_asserts():
    _spawn("wan")
