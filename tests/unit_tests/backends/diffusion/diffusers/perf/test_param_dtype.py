###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.param_dtype`` through the trainer on the tiny Wan (CPU): absent and ``float32`` are bit for bit the old
fp32-master run; ``bfloat16`` stores parameters, gradients and AdamW state in bf16 without autocast, ``optimizer.impl: auto`` still
resolves, the folded clip pins off with its reason, and an explicit ``sync_free: true`` stays active."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.perf.test_trainer_policy import (  # noqa: E402
    history,
    run,
    same,
    state,
)
from tests.unit_tests.backends.diffusion.diffusers.trainer.test_trainer import (  # noqa: E402,F401
    tiny_source,
)

PERF = {"policy": "performance", "sync_free": True}


def test_absent_and_float32_are_bitwise_the_old_run(tmp_path, fresh_options, tiny_source):
    absent = run(tmp_path / "a", fresh_options, tiny_source)
    f32 = run(
        tmp_path / "b",
        fresh_options,
        tiny_source,
        primus_diffusion_parallel={"param_dtype": "float32"},
    )
    assert fsdp.param_dtype_from_options() == "float32"
    assert history(absent) == history(f32) and same(state(absent), state(f32))
    assert absent.engine.config.autocast_dtype is torch.bfloat16
    assert all(p.dtype is torch.float32 for p in f32.engine.module.parameters())


def test_bfloat16_stores_params_grads_and_optimizer_state_in_bf16(tmp_path, fresh_options, tiny_source):
    t = run(
        tmp_path,
        fresh_options,
        tiny_source,
        primus_diffusion_parallel={"param_dtype": "bfloat16"},
        primus_diffusion_perf=PERF,
    )
    params = [p for p in t.engine.module.parameters() if p.requires_grad]
    assert params
    # the Wan class keeps a few small modules in fp32 (scale_shift_table, time embedder, norm2): bf16 holds the bulk
    bf16 = sum(p.numel() for p in params if p.dtype is torch.bfloat16)
    assert bf16 > 0.9 * sum(p.numel() for p in params)
    assert all(
        p.grad is None or p.grad.dtype is p.dtype for p in params
    )  # a gradient has its parameter's dtype
    assert any(p.grad is not None and p.grad.dtype is torch.bfloat16 for p in params)
    states = [
        (p.dtype, st[k].dtype)
        for p, st in ((p, t.engine.optimizer.state[p]) for p in params)
        for k in ("exp_avg", "exp_avg_sq")
    ]
    assert states and all(a is b for a, b in states)  # AdamW state follows the parameter dtype
    assert any(a is torch.bfloat16 for a, _ in states)
    assert t.engine.config.autocast_dtype is None  # nothing to cast: no autocast, as AutoModel
    assert all(torch.isfinite(torch.tensor(m["loss"])) for m in t.loop.history)


def test_bfloat16_optimizer_resolves_and_the_fold_pins_off_with_its_reason(
    tmp_path, fresh_options, tiny_source
):
    t = run(
        tmp_path,
        fresh_options,
        tiny_source,
        primus_diffusion_parallel={"param_dtype": "bfloat16"},
        primus_diffusion_perf=PERF,
    )
    rec = t.engine.perf_record
    assert rec["values"][pp.K_IMPL] in ("fused", "local_shard") and "auto" in rec["notes"][pp.K_IMPL]
    assert rec["values"][pp.K_FOLD] is False
    assert "not fp32" in rec["notes"][pp.K_FOLD] and pp.K_FOLD in rec["pinned"]


def test_sync_free_stays_active_with_bfloat16(tmp_path, fresh_options, tiny_source):
    t = run(
        tmp_path,
        fresh_options,
        tiny_source,
        primus_diffusion_parallel={"param_dtype": "bfloat16"},
        primus_diffusion_perf=PERF,
    )
    rec = t.engine.perf_record
    assert rec["values"][pp.K_SYNC] is True and pp.K_SYNC not in rec["pinned"]
    assert t.engine.config.sync_free is True


def test_a_bad_value_is_refused(tmp_path, fresh_options, tiny_source):
    with pytest.raises(ValueError, match="param_dtype"):
        run(tmp_path, fresh_options, tiny_source, primus_diffusion_parallel={"param_dtype": "float16"})


def test_the_flux_model_loads_in_bf16_with_every_parameter_in_bf16():
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux import CFG

    m = PrimusFluxTransformer.load({"arch": CFG, "seed": 0}, torch_dtype=torch.bfloat16)
    assert all(p.dtype is torch.bfloat16 for p in m.parameters())
    m32 = PrimusFluxTransformer.load({"arch": CFG, "seed": 0}, torch_dtype=torch.float32)
    assert all(p.dtype is torch.float32 for p in m32.parameters())
