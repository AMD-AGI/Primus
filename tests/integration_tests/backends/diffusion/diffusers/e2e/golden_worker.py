###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""One golden case in its own process: ``python golden_worker.py <case id> <workdir> <trace.json>`` (one rank), or
``python -m torch.distributed.run --nproc_per_node=2 golden_worker.py <case id> <workdir> <trace.json>`` (two ranks).

Run by ``test_golden_gpu.py``: every comparison and every repeat of ``--update-golden`` is a fresh process, so the
values a golden is made from and the values it is compared with come the same way. Rank 0 writes the trace
(``{step: {loss, grad_norm}}``) to ``<trace.json>``. A rank's ``loss`` is its own data shard's; ``grad_norm`` is the
global norm.

The launcher (``test_golden_gpu.launch_worker``) sets the process environment before the interpreter starts: the ``env``
block of the case's YAML (as the Primus runtime would for a launched config; only the reduced Flux case has one: the
Inductor tuning switches), the Inductor and Triton cache directories (a fresh one per run, so a compiled case starts
cold) and the device the worker is pinned to. Run by hand, the worker needs the same environment.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def run_case(case_id: str, workdir: Path) -> dict:
    from tests.integration_tests.backends.diffusion.diffusers.e2e import golden
    from tests.integration_tests.backends.diffusion.diffusers.e2e import (
        smoke_support as sm,
    )

    case = golden.CASES[case_id]
    if case.kind == "config":
        metrics = sm.run_params(sm.config_params(sm.ROOT / case.config, workdir, golden.STEPS))
    else:
        metrics = sm.run_smoke_metrics(case.kind, workdir, golden.STEPS, resume=False)
    return golden.trace_from_metrics(metrics, golden.STEPS)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3:
        print(__doc__)
        return 2
    case_id, workdir, out = argv[0], Path(argv[1]), Path(argv[2])
    from tests.integration_tests.backends.diffusion.diffusers.e2e import golden

    if case_id not in golden.CASES:
        print(f"unknown case {case_id!r}; known: {sorted(golden.CASES)}", file=sys.stderr)
        return 2
    case = golden.CASES[case_id]
    trace = run_case(case_id, workdir)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(golden.dump_trace(trace))
    if case.gpus > 1:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    print(f"GOLDEN_WORKER_OK {case_id} rank={rank} steps={len(trace)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
