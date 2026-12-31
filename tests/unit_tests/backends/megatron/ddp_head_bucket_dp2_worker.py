###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Data-parallel repro for ``ddp_param_gather_after_optimizer`` (run under torchrun, >= 2 GPUs).

A DDP model with the distributed optimizer and ``overlap_param_gather`` trains a few steps without the head-bucket
patches (reference), then with a head bucket (16 elements, ramp just above 1) and
``ddp_param_gather_after_optimizer -1``. The ramp puts every parameter in a bucket of its own, so each
32-element bias bucket (padded) lies wholly in DP rank 0's shard and is absent from the other ranks'
``model_param_gbuf_map``. Every rank must dispatch the same bucket groups after the step; the patched run must
give bitwise the reference parameters.

A second arm does the same with the precision-aware (Transformer Engine FusedAdam) optimizer and
``optimizer_head_first: 2``, against an unpatched precision-aware reference.

  torchrun --nproc_per_node 2 tests/unit_tests/backends/megatron/ddp_head_bucket_dp2_worker.py

``--no-precheck`` skips the cross-rank check of the dispatch list and goes straight to training, which is
how the bug shows in production: mismatched all-gathers, hung until the (short) NCCL timeout aborts.
``--timeout-s N`` sets that timeout (default 60 s).
"""

import datetime
import os
import sys
from types import SimpleNamespace

import torch

from primus.core.utils.torch_compat import ensure_torch_jit_script

# This worker runs under torchrun, outside the pytest process, so tests/__init__.py's shim never runs here:
# restore torch.jit.script before megatron.core (megatron/core/jit.py) is imported.
ensure_torch_jit_script()


def _snapshot():
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    cls = pgb._ParamAndGradBucketGroup
    return [
        (pgb, "_compute_default_per_buffer_param_layout", pgb._compute_default_per_buffer_param_layout),
        (
            DistributedOptimizer,
            "_compute_per_buffer_param_layout",
            DistributedOptimizer.__dict__["_compute_per_buffer_param_layout"],
        ),
        (DistributedOptimizer, "step_with_ready_grads", DistributedOptimizer.step_with_ready_grads),
        (cls, "start_param_sync", cls.__dict__["start_param_sync"]),
        (cls, "finish_param_sync", cls.__dict__["finish_param_sync"]),
    ]


def _train(on, steps=3, head_first=0, precision_aware=False):
    from megatron.core.distributed import (
        DistributedDataParallel,
        DistributedDataParallelConfig,
    )
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.transformer import TransformerConfig

    from primus.backends.megatron.patches import ddp_head_bucket_patches as P

    if on:
        args = SimpleNamespace(
            ddp_head_bucket_size=16,
            ddp_head_bucket_ramp=1.0001,
            ddp_param_gather_after_optimizer=-1,
            optimizer_head_first=head_first,
            overlap_param_gather=True,
            use_precision_aware_optimizer=precision_aware,
        )
        ctx = SimpleNamespace(extra={"module_config": SimpleNamespace(params=args)})
        P.patch_ddp_head_bucket(ctx)
        assert P._gather_after_optimizer_enabled(ctx)
        P.patch_param_gather_after_step(ctx)

    torch.manual_seed(0)
    module = torch.nn.Sequential(*[torch.nn.Linear(32, 32, bias=True) for _ in range(4)])
    module = module.to(device="cuda", dtype=torch.bfloat16)
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        bucket_size=1_000_000,
    )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, module
    )
    extra = {}
    if precision_aware:
        extra = dict(
            use_precision_aware_optimizer=True,
            main_params_dtype=torch.float32,
            main_grads_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
        )
    opt = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam", lr=1e-2, bf16=True, use_distributed_optimizer=True, clip_grad=0.0, **extra
        ),
        [model],
    )
    dp = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    if on:
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

        dopt = next(
            o for o in getattr(opt, "chained_optimizers", [opt]) if isinstance(o, DistributedOptimizer)
        )
        n_groups = len(model.bucket_groups)
        local = len(P.forward_groups(dopt, -1))
        old_rule = sum(
            1 for g in model.bucket_groups if g.params and next(iter(g.params)) in dopt.model_param_gbuf_map
        )
        counts = [None] * dp
        torch.distributed.all_gather_object(counts, (local, old_rule), group=_GLOO[0])
        if rank == 0:
            print(
                f"[dp2] {n_groups} bucket groups; after-step dispatch per rank: {[c[0] for c in counts]}; "
                f"model_param_gbuf_map rule (pre-fix) would give {[c[1] for c in counts]}",
                flush=True,
            )
        if _PRECHECK[0]:
            assert all(c[0] == n_groups for c in counts), f"ranks dispatch different groups: {counts}"
    g = torch.Generator(device="cuda").manual_seed(1 + rank)
    for _ in range(steps):
        model.zero_grad_buffer()
        opt.zero_grad()
        x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16, generator=g)
        model(x).float().pow(2).mean().backward()
        model.finish_grad_sync()
        ok, _, _ = opt.step()
        assert ok
    model(torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16))  # the last step's gathers land
    torch.cuda.synchronize()
    return [p.detach().clone() for p in module.parameters()]


_GLOO = [None]
_PRECHECK = [True]


def main():
    _PRECHECK[0] = "--no-precheck" not in sys.argv
    timeout_s = int(sys.argv[sys.argv.index("--timeout-s") + 1]) if "--timeout-s" in sys.argv else 60
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group("nccl", timeout=datetime.timedelta(seconds=timeout_s))
    _GLOO[0] = torch.distributed.new_group(backend="gloo")
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel import random as tp_random

    ps.initialize_model_parallel(distributed_timeout_minutes=max(1, timeout_s // 60))
    tp_random.model_parallel_cuda_manual_seed(123)

    original = _snapshot()
    arms = [
        ("after-step gathers", dict(), dict()),
        ("head-first (precision-aware FusedAdam)", dict(precision_aware=True), dict(head_first=2)),
    ]
    for name, ref_kw, on_kw in arms:
        ref = _train(on=False, **ref_kw)
        try:
            got = _train(on=True, **ref_kw, **on_kw)
        finally:
            for owner, attr, value in original:  # the patches assign class attributes: undo them per arm
                setattr(owner, attr, value)
        bad = [i for i, (r, g) in enumerate(zip(ref, got)) if not torch.equal(r, g)]
        flags = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(flags, bad, group=_GLOO[0])
        if torch.distributed.get_rank() == 0:
            print(f"[dp2] {name}: params differing from the reference, per rank: {flags}", flush=True)
        assert not any(flags), f"{name}: patched run differs from the reference: {flags}"
    if torch.distributed.get_rank() == 0:
        print("[dp2] PASS", flush=True)
    torch.distributed.barrier(group=_GLOO[0])
    ps.destroy_model_parallel()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
