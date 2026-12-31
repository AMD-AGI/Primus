###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest

from tests.unit_tests.backends.megatron.moe_replica._ranks import Ranks


@pytest.fixture(scope="module")
def run_ranks(tmp_path_factory):
    """``run_ranks(fn, *args, nprocs=2)`` runs ``fn(rank, init_file, *args)`` on ``nprocs`` processes. Consecutive
    calls with the same ``fn`` and ``nprocs`` share the processes and the process group ``fn`` opened in the first
    one; a failure ends them."""
    key = ranks = None

    def run(fn, *args, nprocs=2):
        nonlocal key, ranks
        if ranks is not None and key != (fn, nprocs):
            ranks.close()
            ranks = None
        if ranks is None:
            key, ranks = (fn, nprocs), Ranks(fn, nprocs, str(tmp_path_factory.mktemp("ranks") / "pg_init"))
        try:
            ranks.run(*args)
        except BaseException:
            ranks.kill()
            ranks = None
            raise

    yield run
    if ranks is not None:
        ranks.close()
