###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker for test_mlperf_log_check_dist.py: what each rank of a run of several nodes does at setup when the MLPerf log
already holds a run. Two processes stand for two nodes with one rank each: the real ``MLPerfCallback.on_setup`` first,
with no process group yet (as in ``DiffusersTrainer.setup``), then the group (gloo, CPU) and a first collective."""

import datetime
import json
import os
import types

import torch
import torch.distributed as dist

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.mlperf.callback import MLPerfCallback
from primus.backends.diffusion.diffusers.mlperf.config import SECTION

# a rank that passed the check while another one refused fails here, not after the default timeout
GROUP_TIMEOUT_S = 5


def run(rank, world, port, out, log, log_exists):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    options.reset_for_tests()
    options.load(
        {
            SECTION: {
                "enable": True,
                "clear_caches": False,
                "config_filename": "config_test.sh",
                "submission_division": "open",
                "output_file": log,
                "log_exists": log_exists,
            }
        }
    )
    trainer = types.SimpleNamespace(
        objective_name="flux_mlperf",
        backend_args=types.SimpleNamespace(sections={"training": {}, "optimizer": {}, "checkpoint": {}}),
        module_rank=rank,
    )
    res = {}
    try:
        MLPerfCallback().on_setup(trainer)
        res["setup"] = "passed"
    except ValueError as exc:
        res["setup"] = f"refused: {exc}"
    if res["setup"] == "passed":  # what _build_parallel_mesh does next
        try:
            dist.init_process_group(
                "gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=GROUP_TIMEOUT_S)
            )
            t = torch.ones(1)
            dist.all_reduce(t)
            res["group"] = f"ok {t.item()}"
        except Exception as exc:  # noqa: BLE001
            res["group"] = f"failed: {type(exc).__name__}"
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    with open(os.path.join(out, f"{log_exists}_{rank}.json"), "w") as f:
        json.dump(res, f)
