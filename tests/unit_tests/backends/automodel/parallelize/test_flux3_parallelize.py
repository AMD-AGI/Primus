###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit and contract tests for the FLUX.3 block-checkpointing sidecar."""

import importlib.util
import types

import pytest

from primus.backends.automodel.models.flux3 import parallelize as flux3
from tests.unit_tests.backends.automodel.parallelize._support import (
    FakeMeshContext,
    attach_and_parallelize,
    install_stub_automodel,
    is_checkpoint_wrapped,
    patch_context,
    real_mesh_context,
    record_strategy_dispatch,
    registered_patch,
    requires_automodel,
)


def _has_flux3():
    try:
        return importlib.util.find_spec("diffusers.models.transformers.transformer_flux3") is not None
    except ModuleNotFoundError:
        return False


requires_flux3 = pytest.mark.skipif(not _has_flux3(), reason="diffusers has no FLUX.3 transformer")


def tiny_flux3():
    """A CPU FLUX.3 transformer with 2 text, 2 + 2 per-mode image and 3 single-stream blocks."""
    from diffusers import Flux3Transformer2DModel

    return Flux3Transformer2DModel(
        in_channels=8,
        cond_in_channels=8,
        num_layers=2,
        num_single_layers=3,
        num_attention_heads=2,
        attention_head_dim=16,
        axes_dims_rope=[4, 4, 4, 4],
        joint_attention_dim=32,
        timestep_channels=16,
        mlp_ratio=2.0,
    )


def all_blocks(model):
    return [
        *model.txt_mode_blocks,
        *model.mode_blocks["image"],
        *model.mode_blocks["image_cond"],
        *model.single_transformer_blocks,
    ]


class TestStubbed:
    @pytest.fixture
    def automodel(self, monkeypatch):
        return install_stub_automodel(monkeypatch)

    def test_registered_under_the_flux3_class_name(self, automodel):
        assert flux3.install() is True
        assert isinstance(automodel.registry["Flux3Transformer2DModel"], automodel.ModelParallelizer)

    def test_every_block_list_is_checkpointed_in_forward_order(self, automodel):
        flux3.install()
        model = types.SimpleNamespace(
            txt_mode_blocks=["t0"],
            mode_blocks=types.SimpleNamespace(image=["i0", "i1"], image_cond=["c0"]),
            single_transformer_blocks=["s0"],
        )
        automodel.registry["Flux3Transformer2DModel"].parallelize(
            model, FakeMeshContext(activation_checkpointing=True)
        )
        assert automodel.full == [["t0", "i0", "i1", "c0", "s0"]]

    def test_it_steps_aside_under_tensor_parallelism(self, automodel, caplog):
        flux3.install()
        model = types.SimpleNamespace(txt_mode_blocks=["t0"], single_transformer_blocks=["s0"])
        context = FakeMeshContext(activation_checkpointing=True, tp_size=2)
        with caplog.at_level("WARNING"):
            automodel.registry["Flux3Transformer2DModel"].parallelize(model, context)
        assert automodel.full == []
        assert automodel.parallelize[-1] is context, "upstream gets the request unchanged"
        assert "tp_size=2" in caplog.text


class TestPatchRegistration:
    @pytest.mark.parametrize(
        "transformer_cls, runs",
        [
            ("Flux3Transformer2DModel", True),
            ("FluxTransformer2DModel", False),
            ("WanTransformer3DModel", False),
            (None, True),
        ],
    )
    def test_it_runs_unless_another_model_is_configured(self, transformer_cls, runs):
        patch = registered_patch("automodel.models.flux3.parallelize")
        assert patch.condition(patch_context(transformer_cls)) is runs

    def test_the_flux1_sidecar_skips_a_flux3_config(self):
        patch = registered_patch("automodel.models.flux.parallelize")
        assert patch.condition(patch_context("Flux3Transformer2DModel")) is False


@requires_automodel
@requires_flux3
class TestUpstreamContract:
    """The real attach-then-parallelize sequence on a tiny CPU FLUX.3."""

    @pytest.fixture(autouse=True)
    def isolated_registry(self, monkeypatch):
        from diffusers import Flux3Transformer2DModel
        from nemo_automodel._diffusers import parallelization

        monkeypatch.setattr(parallelization, "_PARALLELIZERS", dict(parallelization._PARALLELIZERS))
        monkeypatch.setattr(Flux3Transformer2DModel, "parallelizer", None, raising=False)

    def test_every_block_is_wrapped_and_upstream_sees_ac_off(self, monkeypatch):
        seen = record_strategy_dispatch(monkeypatch)
        assert flux3.install() is True
        model = tiny_flux3()
        attach_and_parallelize(model, real_mesh_context("fsdp2", True))

        blocks = all_blocks(model)
        assert len(blocks) == 9 and all(is_checkpoint_wrapped(b) for b in blocks)
        ((dispatched, ctx),) = seen
        assert dispatched == "fsdp2"
        assert ctx.activation_checkpointing is False
        assert not getattr(ctx.strategy_config, "activation_checkpointing", False)

    def test_ac_off_leaves_the_model_alone(self, monkeypatch):
        seen = record_strategy_dispatch(monkeypatch)
        flux3.install()
        model = tiny_flux3()
        attach_and_parallelize(model, real_mesh_context("fsdp2", False))
        assert not any(is_checkpoint_wrapped(b) for b in all_blocks(model))
        assert len(seen) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
