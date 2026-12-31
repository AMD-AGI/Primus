###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Two processes, one rank each, stand for two nodes: with a log file that already holds a run, the default
(``log_exists: refuse``) stops every rank at setup with the clear message, not only rank 0 (the others would go on into
the process group and fail at their first collective with an error that names no cause), and ``append`` lets every
rank through to the first collective."""

import json
import socket

import pytest

pytest.importorskip("torch")
pytest.importorskip("mlperf_logging")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.mlperf import (  # noqa: E402
    dist_worker_log,
)


def _two_ranks(tmp_path, log_exists):
    log = tmp_path / "mlperf_logging.out"
    log.write_text(':::MLLOG {"key": "submission_benchmark"}\n:::MLLOG {"key": "run_start"}\n')
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(dist_worker_log.run, args=(2, port, str(tmp_path), str(log), log_exists), nprocs=2, join=True)
    return [json.loads((tmp_path / f"{log_exists}_{r}.json").read_text()) for r in range(2)]


def test_every_rank_refuses_a_log_that_already_holds_a_run(tmp_path):
    r0, r1 = _two_ranks(tmp_path, "refuse")
    # both ranks name the cause; a rank that passed would be on its way into the group, which rank 0 never joins
    for r in (r0, r1):
        assert r["setup"].startswith("refused: the MLPerf log"), (r0, r1)
        assert "already holds a log" in r["setup"] and "group" not in r, (r0, r1)
    assert r0["setup"] == r1["setup"]


def test_with_append_every_rank_reaches_the_first_collective(tmp_path):
    r0, r1 = _two_ranks(tmp_path, "append")
    assert r0 == r1 == {"setup": "passed", "group": "ok 2.0"}
