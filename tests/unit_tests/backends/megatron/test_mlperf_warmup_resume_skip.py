###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host-side tests of the MLPerf warmup skip on resume.

A resumed run (``args.iteration > 0``) must skip the synthetic warmup, hand the
real iterator to the inner train step, leave the loaded counters alone, and
refresh the FSDP2 FP8 all-gather cache (filled at wrap time, before the
checkpoint loaded) only when ``use_fsdp2_fp8_all_gather`` is set.

No GPU computation, but importing ``megatron.training`` pulls in aiter, which
needs a visible GPU arch, so the module is skipped on a host without a GPU.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.patches import mlperf_warmup_patches as wp
from primus.core.patches import PatchContext


def _ctx(**params):
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


@pytest.fixture
def harness(monkeypatch):
    import megatron.training
    import megatron.training.training as mt

    calls = []
    refreshes = []
    fail = {"refresh": False}

    def inner_train_step(forward_step_func, data_iterator, model, *args, **kwargs):
        calls.append(data_iterator)

    def fake_refresh(models, a, fatal=False):
        calls.append("refresh")
        refreshes.append((models, a, fatal))
        if fail["refresh"]:
            raise RuntimeError("refresh failed")

    monkeypatch.setattr(mt, "train_step", inner_train_step)
    monkeypatch.setattr(wp, "_refresh_fsdp2_fp8_cache", fake_refresh)

    def run(iteration, use_fsdp2_fp8, refresh_fails=False):
        calls.clear()
        refreshes.clear()
        fail["refresh"] = refresh_fails
        monkeypatch.setattr(mt, "train_step", inner_train_step)
        margs = SimpleNamespace(
            iteration=iteration,
            consumed_train_samples=40,
            skipped_train_samples=0,
            use_fsdp2_fp8_all_gather=use_fsdp2_fp8,
        )
        monkeypatch.setattr(megatron.training, "get_args", lambda: margs)
        wp.patch_mlperf_warmup(_ctx(warmup_train_steps=2, micro_batch_size=1))
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        optimizer.param_groups[0]["step"] = 5
        mt.train_step(None, "real", model, optimizer, SimpleNamespace(num_steps=iteration), None, None)
        mt.train_step(None, "real2", model, optimizer, SimpleNamespace(num_steps=iteration), None, None)
        return margs, optimizer, model

    return run, calls, refreshes


def test_resume_skips_warmup_and_refreshes_fp8_cache(harness):
    run, calls, refreshes = harness
    margs, optimizer, model = run(5, True)
    assert calls == ["refresh", "real", "real2"]
    assert margs.consumed_train_samples == 40
    assert optimizer.param_groups[0]["step"] == 5
    assert len(refreshes) == 1
    assert refreshes[0][0] == [model]
    assert refreshes[0][1] is margs
    assert refreshes[0][2] is True


def test_resume_refresh_failure_raises_before_first_step(harness):
    run, calls, refreshes = harness
    with pytest.raises(RuntimeError, match="refresh failed"):
        run(5, True, refresh_fails=True)
    assert "real" not in calls


def test_resume_without_fsdp2_fp8_does_not_refresh(harness):
    run, calls, refreshes = harness
    run(5, False)
    assert calls == ["real", "real2"]
    assert refreshes == []


def test_refresh_helper_passes_config_and_is_nonfatal(monkeypatch):
    import primus.backends.megatron.core.distributed.fsdp2_fp8_all_gather as ag

    seen = {}
    monkeypatch.setattr(ag, "precompute_fp8_scales_for_fsdp", lambda m, **kw: seen.update(m=m, **kw))
    model = torch.nn.Linear(2, 2)
    wp._refresh_fsdp2_fp8_cache([model], SimpleNamespace(use_cpp_fp8_quantize=True))
    assert seen == {
        "m": model,
        "cache_data": True,
        "use_cpp_quantize": True,
        "stochastic_rounding": False,
    }

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(ag, "precompute_fp8_scales_for_fsdp", boom)
    warnings = []
    monkeypatch.setattr(wp, "warning_rank_0", lambda msg, *a, **k: warnings.append(msg))
    wp._refresh_fsdp2_fp8_cache([model], SimpleNamespace())
    assert len(warnings) == 1 and "x" in warnings[0]
    with pytest.raises(RuntimeError, match="x"):
        wp._refresh_fsdp2_fp8_cache([model], SimpleNamespace(), fatal=True)


def test_rewind_counter_calls_hook_or_warns(monkeypatch):
    warnings = []
    monkeypatch.setattr(wp, "warning_rank_0", lambda msg, *a, **k: warnings.append(msg))
    seen = []

    def with_hook():
        pass

    with_hook.reset_forward_step_count = seen.append
    wp._rewind_forward_step_counter(with_hook, 7)
    assert seen == [7] and warnings == []

    wp._rewind_forward_step_counter(lambda: None, 7)
    assert len(warnings) == 1 and "no reset_forward_step_count" in warnings[0]
