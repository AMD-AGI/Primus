###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``sampler_parity.py`` on CPU with a random tiny Wan: the stock-pipeline construction, the ODE comparison in both
dtypes, the SDE replay variants and the JSON output. The real-weight run is the GPU test next to this file."""

import json

import pytest
import torch

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusion_parity import sampler_parity as sp  # noqa: E402

TINY_ARGS = ["--tiny", "--device", "cpu", "--height", "32", "--width", "32", "--frames", "5", "--steps", "4",
             "--sde-steps", "3"]  # fmt: skip


@pytest.fixture(scope="module")
def tiny_result(tmp_path_factory):
    out = tmp_path_factory.mktemp("sp") / "r.json"
    res = sp.run(sp.parse_args(TINY_ARGS + ["--out", str(out)]))
    assert res["status"] == "ok", res.get("traceback")
    return res, out


def test_ode_fp32_equals_the_stock_pipeline(tiny_result):
    ode = tiny_result[0]["ode"]["fp32"]
    assert ode["rel_l2"] < 1e-6 and ode["max_abs"] < 1e-5, ode
    assert ode["stock_repeat_rel_l2"] == 0.0 and ode["primus_repeat_rel_l2"] == 0.0


def test_ode_bf16_is_inside_the_gate_and_reports_the_floor(tiny_result):
    res = tiny_result[0]
    assert res["ode"]["bf16"]["rel_l2"] <= sp.GATE_ODE_BF16_REL_L2, res["ode"]["bf16"]
    assert 0.0 < res["ode"]["floor"]["stock_bf16_vs_fp32_rel_l2"] < 0.2
    assert res["gates"]["ode_bf16_rel_l2"] is True


def test_sde_replay_reproduces_the_recorded_log_probs(tiny_result):
    sde = tiny_result[0]["sde"]
    assert set(sde) == {"fp32", "bf16_autocast", "bf16_rollout"}
    assert sde["fp32"]["max_abs"] <= sp.GATE_SDE_FP32_MAX_ABS
    assert len(sde["fp32"]["max_abs_per_step"]) == 3
    assert sde["bf16_autocast"]["max_abs"] < 0.5 and sde["bf16_rollout"]["max_abs"] < 0.5


def test_json_file_is_complete(tiny_result):
    res, out = tiny_result
    on_disk = json.loads(out.read_text())
    assert on_disk["status"] == "ok" and on_disk["meta"]["tiny"] is True
    assert on_disk["meta"]["latent_shape"] == [1, 16, 2, 4, 4]
    assert set(on_disk["gates"]) == {"ode_bf16_rel_l2", "ode_fp32_bit_equal", "sde_fp32_max_abs"}


def test_a_broken_comparison_is_detected(monkeypatch):
    """The comparison is not vacuous: perturbing the Primus side moves the relative error far above the gate."""
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    orig = PrimusWanTransformer.predict
    monkeypatch.setattr(PrimusWanTransformer, "predict", lambda self, *a, **k: orig(self, *a, **k) * 1.05)
    args = sp.parse_args(TINY_ARGS + ["--out", "/dev/null", "--skip-sde"])
    primus_model, stock_model, e, ne = sp.tiny_inputs(args)
    noise = torch.randn(1, 16, 2, 4, 4)
    res, _ = sp.ode_parity(primus_model, stock_model, noise, e, ne, args.__class__(**{**vars(args), "shift": 3.0}),
                           torch.float32)  # fmt: skip
    assert res["rel_l2"] > 1e-2


def test_scheduler_swap_is_euler_with_the_given_shift():
    from diffusers import FlowMatchEulerDiscreteScheduler

    args = sp.parse_args(TINY_ARGS + ["--out", "/dev/null"])
    primus_model, stock_model, _, _ = sp.tiny_inputs(args)
    pipe = sp.build_stock_pipeline(stock_model, 3.0)
    assert isinstance(pipe.scheduler, FlowMatchEulerDiscreteScheduler) and pipe.scheduler.config.shift == 3.0
    assert pipe.vae is None and pipe.text_encoder is None


def test_text_pipeline_builds_from_components_without_model_index(tmp_path):
    """The hub snapshot on the node has no model_index.json: the pipeline is built from its subfolders."""
    from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline
    from transformers import UMT5Config, UMT5EncoderModel

    snap = tmp_path / "snap"
    UMT5EncoderModel(
        UMT5Config(vocab_size=64, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2)
    ).save_pretrained(snap / "text_encoder")
    FlowMatchEulerDiscreteScheduler(shift=3.0).save_pretrained(snap / "scheduler")
    assert not (snap / "model_index.json").exists()
    pipe = sp.load_text_pipeline(str(snap), torch.float32)
    assert isinstance(pipe, WanPipeline)
    assert pipe.transformer is None and pipe.vae is None and pipe.tokenizer is None
    assert pipe.text_encoder.config.d_model == 16
    assert isinstance(pipe.scheduler, FlowMatchEulerDiscreteScheduler) and pipe.scheduler.config.shift == 3.0


def test_sde_fp32_variant_runs_with_bf16_prompt_embeds():
    """The real run's embeds are bf16; the fp32 and autocast SDE variants cast them in the harness."""
    args = sp.parse_args(TINY_ARGS + ["--out", "/dev/null"])
    args.shift = 3.0
    primus_model, _, e, ne = sp.tiny_inputs(args)
    noise = torch.randn(1, 16, 2, 4, 4, generator=torch.Generator().manual_seed(0))
    for mode in ("fp32", "bf16_autocast"):
        r = sp.sde_parity(primus_model, noise, e.bfloat16(), ne.bfloat16(), args, mode)
        assert r["max_abs"] == r["max_abs"] and len(r["max_abs_per_step"]) == args.sde_steps


def test_ode_reports_the_stock_noise_floor(tiny_result):
    res, _ = tiny_result
    assert "stock_math_sdpa_rel_l2" in res["ode"]["fp32"]


def test_missing_weights_fail_with_the_file_names(tmp_path):
    snap = tmp_path / "snap"
    (snap / "transformer").mkdir(parents=True)
    (snap / "transformer" / "config.json").write_text("{}")
    missing = sp.missing_weight_files(str(snap))
    assert "text_encoder/config.json" in missing and "tokenizer/tokenizer_config.json" in missing
    out = tmp_path / "r.json"
    res = sp.run(sp.parse_args(["--weights", str(snap), "--device", "cpu", "--out", str(out)]))
    assert res["status"] == "error" and "text_encoder/config.json" in res["error"]
    assert json.loads(out.read_text())["status"] == "error"


def test_cli_validates_geometry():
    with pytest.raises(SystemExit):
        sp.parse_args(["--tiny", "--out", "/dev/null", "--height", "30"])
    with pytest.raises(SystemExit):
        sp.parse_args(["--tiny", "--out", "/dev/null", "--frames", "6"])


def test_real_weight_test_skips_when_the_weights_are_not_cached(monkeypatch, tmp_path):
    from diffusion_parity.tests.test_sampler_parity_gpu import real_snapshot_or_skip

    with pytest.raises(pytest.skip.Exception, match="weights not available"):
        real_snapshot_or_skip(str(tmp_path / "no-such-wan-snapshot"))
    monkeypatch.setattr(sp, "DEFAULT_WEIGHTS", str(tmp_path / "no-such-wan-snapshot"))
    with pytest.raises(pytest.skip.Exception, match="weights not available"):
        real_snapshot_or_skip()
