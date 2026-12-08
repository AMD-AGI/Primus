###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""The [PERF] model-TFLOP line: dispatch, scope, setting, and the write -> read round trip.

A fake recipe stands in for AutoModel's (``model.config`` plus ``cfg.get`` with
dotted keys), and stand-ins for the two synthetic dataloader modules supply their
defaults, so these tests need neither torch nor nemo_automodel.
"""

import sys
from types import SimpleNamespace

import pytest

from primus.backends.automodel.automodel_pretrain_trainer import (
    AutoModelPretrainTrainer,
)
from primus.backends.automodel.patches import model_tflops_patches as mt
from primus.tools.metrics import automodel_log, flops

WAN_14B = {
    "_class_name": "WanTransformer3DModel",
    "num_layers": 40,
    "num_attention_heads": 40,
    "attention_head_dim": 128,
    "ffn_dim": 13824,
    "in_channels": 16,
    "out_channels": 16,
    "patch_size": [1, 2, 2],
    "text_dim": 4096,
}
FLUX_SCHNELL = {
    "_class_name": "FluxTransformer2DModel",
    "num_layers": 19,
    "num_single_layers": 38,
    "num_attention_heads": 24,
    "attention_head_dim": 128,
    "in_channels": 64,
    "pooled_projection_dim": 768,
}
WAN_GEOMETRY = {
    "data.dataloader.latent_t": 8,
    "data.dataloader.latent_h": 60,
    "data.dataloader.latent_w": 104,
}


class _Cfg:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def _recipe(model_config, cfg):
    return SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(**model_config)), cfg=_Cfg(cfg))


class SyntheticWanDataloaderConfig:  # stands in for the real class: matched by dotted name
    pass


SyntheticWanDataloaderConfig.__module__ = "primus.backends.automodel.models.wan.data.synthetic"


@pytest.fixture(autouse=True)
def synthetic_loader_modules(monkeypatch):
    """Stand-ins for the torch-importing synthetic loader modules (defaults only)."""
    monkeypatch.setitem(
        sys.modules,
        "primus.backends.automodel.models.wan.data.synthetic",
        SimpleNamespace(DEFAULT_LATENT_T=21, DEFAULT_LATENT_H=64, DEFAULT_LATENT_W=64, DEFAULT_TEXT_SEQ=226),
    )
    monkeypatch.setitem(
        sys.modules,
        "primus.backends.automodel.models.flux.data.synthetic",
        SimpleNamespace(
            SyntheticFluxDataloaderConfig=SimpleNamespace(latent_h=128, latent_w=128, text_seq_len=512)
        ),
    )


def _expected_wan(t, h, w, text):
    geometry = flops.WanGeometry.from_diffusers(SimpleNamespace(**WAN_14B))
    tokens = geometry.query_tokens_per_sample(t, h, w)
    return flops.wan_tflops_per_sample(geometry, query_tokens=tokens, context_tokens=text)


def test_wan_on_the_synthetic_loader_uses_the_configured_geometry():
    cfg = {
        "data.dataloader._target_": mt.WAN_SYNTHETIC_LOADER,
        "data.dataloader.text_seq_len": 512,
        **WAN_GEOMETRY,
    }
    got = mt.model_tflops_per_sample(_recipe(WAN_14B, cfg))
    assert got == pytest.approx(_expected_wan(8, 60, 104, 512))


def test_a_resolved_target_class_is_matched_like_its_dotted_name():
    # AutoModel's ConfigNode resolves `_target_` to the class itself.
    cfg = {"data.dataloader._target_": SyntheticWanDataloaderConfig, **WAN_GEOMETRY}
    assert mt.model_tflops_per_sample(_recipe(WAN_14B, cfg)) == pytest.approx(_expected_wan(8, 60, 104, 226))


def test_unset_geometry_falls_back_to_the_loader_defaults():
    cfg = {"data.dataloader._target_": mt.WAN_SYNTHETIC_LOADER}
    assert mt.model_tflops_per_sample(_recipe(WAN_14B, cfg)) == pytest.approx(_expected_wan(21, 64, 64, 226))


@pytest.mark.parametrize(
    "target",
    [
        "nemo_automodel.components.datasets.diffusion.build_video_multiresolution_dataloader",
        None,
    ],
)
def test_real_data_or_unknown_loaders_report_nothing(target):
    """Real-data loaders pick their resolution at run time: no count for a guessed shape."""
    cfg = {"data.dataloader._target_": target, **WAN_GEOMETRY}
    assert mt.model_tflops_per_sample(_recipe(WAN_14B, cfg)) is None
    assert mt.perf_line(_recipe(WAN_14B, cfg)) is None


@pytest.mark.parametrize("class_name", ["Flux3Transformer2DModel", "WanTransformer3DModelV2", "", None])
def test_only_exact_architectures_dispatch(class_name):
    config = {**FLUX_SCHNELL, "_class_name": class_name}
    cfg = {"data.dataloader._target_": mt.FLUX_SYNTHETIC_LOADER}
    assert mt.model_tflops_per_sample(_recipe(config, cfg)) is None


def test_flux_on_the_synthetic_loader_dispatches_to_the_flux_formula(monkeypatch):
    seen = {}

    def fake_flux(geometry, *, image_tokens, text_tokens):
        seen.update(image_tokens=image_tokens, text_tokens=text_tokens)
        return 10.0

    monkeypatch.setattr(mt, "flux_tflops_per_sample", fake_flux)
    cfg = {
        "data.dataloader._target_": mt.FLUX_SYNTHETIC_LOADER,
        "data.dataloader.latent_h": 32,
        "data.dataloader.latent_w": 32,
    }
    assert mt.model_tflops_per_sample(_recipe(FLUX_SCHNELL, cfg)) == 10.0
    # 32x32 VAE latent packs 2x2 into 256 image tokens; text length from the loader default.
    assert seen == {"image_tokens": 256, "text_tokens": 512}


def test_perf_line_round_trips_through_the_log_reader(tmp_path):
    cfg = {"data.dataloader._target_": mt.WAN_SYNTHETIC_LOADER, **WAN_GEOMETRY}
    line = mt.perf_line(_recipe(WAN_14B, cfg))
    assert line.startswith(automodel_log.PERF_LINE_PREFIX)
    log = tmp_path / "train.log"
    log.write_text(f"[20260101 00:00:00][rank-0/8][INFO] [x.py:1] : {line}\n")
    assert automodel_log.find_tflops_per_sample(str(log)) == pytest.approx(
        _expected_wan(8, 60, 104, 226), rel=1e-5
    )


def test_a_failing_count_degrades_to_no_line(monkeypatch):
    def boom(recipe, config):
        raise RuntimeError("geometry")

    monkeypatch.setitem(mt._FORMULAS, "WanTransformer3DModel", boom)
    assert mt.perf_line(_recipe(WAN_14B, {})) is None
    assert mt.perf_line(SimpleNamespace(model=None, cfg=_Cfg({}))) is None


def test_the_setting_is_on_by_default_and_read_per_call(set_option):
    set_option("primus_perf.emit_model_tflops", None)
    assert mt.enabled() is True
    set_option("primus_perf.emit_model_tflops", False)
    assert mt.enabled() is False


def _trainer_with(recipe):
    trainer = AutoModelPretrainTrainer.__new__(AutoModelPretrainTrainer)
    trainer._recipe = recipe
    return trainer


def test_trainer_logs_the_line_once_before_the_loop(monkeypatch, set_option):
    import primus.backends.automodel.automodel_pretrain_trainer as trainer_module

    logged, order = [], []
    monkeypatch.setattr(trainer_module, "log_rank_0", lambda msg, *a, **k: logged.append(msg))
    cfg = {"data.dataloader._target_": mt.WAN_SYNTHETIC_LOADER, **WAN_GEOMETRY}
    recipe = _recipe(WAN_14B, cfg)
    recipe.run_train_validation_loop = lambda: order.append(len([m for m in logged if "[PERF]" in m]))

    set_option("primus_perf.emit_model_tflops", None)
    _trainer_with(recipe).train()
    assert order == [1]  # exactly one [PERF] line, written before the loop ran

    logged.clear(), order.clear()
    set_option("primus_perf.emit_model_tflops", False)
    _trainer_with(recipe).train()
    assert order == [0]
