###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.param_dtype`` through the trainer on the tiny Wan (CPU): absent and ``float32`` are bit for bit the old
fp32-master run; ``bfloat16`` stores parameters, gradients and AdamW state in bf16 without autocast, ``optimizer.impl: auto`` still
resolves, the folded clip pins off with its reason, and an explicit ``sync_free: true`` stays active. FSDP refuses a model with
mixed trainable dtypes, MLPerf mode refuses ``bfloat16``, and a checkpoint resumes only under the ``param_dtype`` it was written with."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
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


# ---- FSDP: one trainable dtype per wrap unit ------------------------------------------------------------------


def _bf16_wan(tmp_path):
    """A tiny Wan loaded in bf16: diffusers keeps ``scale_shift_table``, the time embedder and ``norm2`` in fp32."""
    tm.tiny_wan().save_pretrained(tmp_path / "wan")
    return tm.TinyWan.load({"load_from_pretrained_path": str(tmp_path / "wan")}, torch_dtype=torch.bfloat16)


def test_fsdp_refuses_a_bf16_model_that_keeps_fp32_modules_naming_the_key(tmp_path, fresh_options):
    fresh_options.load({"primus_diffusion_parallel": {"param_dtype": "bfloat16"}})
    model = _bf16_wan(tmp_path)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16, torch.float32}
    with pytest.raises(
        ValueError, match=r"primus_diffusion_parallel\.param_dtype: bfloat16 cannot be used with FSDP"
    ):
        fsdp.check_uniform_param_dtype(model)


def test_fsdp_accepts_float32_masters_a_uniform_bf16_model_and_frozen_fp32_parameters(
    tmp_path, fresh_options
):
    model = _bf16_wan(tmp_path)
    fresh_options.load({})
    fsdp.check_uniform_param_dtype(model)  # float32 (default): the model's dtypes are not looked at
    fresh_options.load({"primus_diffusion_parallel": {"param_dtype": "bfloat16"}})
    for p in model.parameters():  # LoRA freezes the base: only the trainable parameters count
        p.requires_grad_(p.dtype is torch.bfloat16)
    fsdp.check_uniform_param_dtype(model)
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux import CFG

    fsdp.check_uniform_param_dtype(
        PrimusFluxTransformer.load({"arch": CFG, "seed": 0}, torch_dtype=torch.bfloat16)
    )


# ---- MLPerf mode keeps the fp32 masters -----------------------------------------------------------------------


@pytest.mark.parametrize("param_dtype,refused", [("bfloat16", True), ("float32", False)])
def test_mlperf_mode_refuses_bfloat16_storage(fresh_options, param_dtype, refused):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    components.load_all()
    options.load(
        {
            "primus_diffusion_parallel": {"param_dtype": param_dtype},
            "primus_diffusion_mlperf": {"enable": True},
        }
    )
    args = SimpleNamespace(sections={"parallelism": {}, "data": {}, "training": {}})
    if not refused:
        DiffusersTrainer._validate_run_options(args)
        return
    with pytest.raises(
        ValueError, match=r"primus_diffusion_parallel\.param_dtype: bfloat16 is not allowed in MLPerf mode"
    ):
        DiffusersTrainer._validate_run_options(args)


# ---- a checkpoint resumes under the dtype it was written with -------------------------------------------------


def _engine(param_dtype):
    model = tm.tiny_wan(0)
    if param_dtype == "bfloat16":
        model = model.to(torch.bfloat16)
    eng = DiffusersEngine(model, EngineConfig(lr=1e-3, autocast_dtype=None, param_dtype=param_dtype))
    eng.initialize()
    return eng


def _saved(tmp_path, param_dtype):
    path = tmp_path / f"ckpt_{param_dtype}"
    _engine(param_dtype).save_checkpoint(str(path), global_step=1, async_save=False)
    return path


@pytest.mark.parametrize("written,resumed", [("float32", "bfloat16"), ("bfloat16", "float32")])
def test_a_resume_under_another_param_dtype_is_refused_naming_the_key(tmp_path, written, resumed):
    path = _saved(tmp_path, written)
    with pytest.raises(ValueError, match=rf"param_dtype: {written}, this run has {resumed}"):
        _engine(resumed).load_checkpoint(str(path))


@pytest.mark.parametrize("param_dtype", ["float32", "bfloat16"])
def test_a_resume_under_the_same_param_dtype_loads(tmp_path, param_dtype):
    path = _saved(tmp_path, param_dtype)
    meta = torch.load(path / "trainer_state.pt", weights_only=True)
    assert meta["param_dtype"] == param_dtype
    assert _engine(param_dtype).load_checkpoint(str(path))["param_dtype"] == param_dtype


def test_a_checkpoint_without_the_record_counts_as_float32(tmp_path):
    path = _saved(tmp_path, "float32")
    meta = torch.load(path / "trainer_state.pt", weights_only=True)
    del meta["param_dtype"]  # written before the key existed
    torch.save(meta, path / "trainer_state.pt")
    _engine("float32").load_checkpoint(str(path))
    with pytest.raises(ValueError, match="param_dtype: float32, this run has bfloat16"):
        _engine("bfloat16").load_checkpoint(str(path))
