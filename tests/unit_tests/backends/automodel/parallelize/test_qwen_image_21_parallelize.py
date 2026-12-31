###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit and contract tests for the Qwen-Image-2.1 block-checkpointing sidecar."""

import importlib.util
import types

import pytest

from primus.backends.automodel.models.qwen_image_21 import parallelize as qwen_image_21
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

MODEL_NAME = "QwenImage21Transformer2DModel"


def _has_qwen_image_21():
    try:
        return importlib.util.find_spec("diffusers.models.transformers.transformer_qwenimage21") is not None
    except ModuleNotFoundError:
        return False


requires_qwen_image_21 = pytest.mark.skipif(
    not _has_qwen_image_21(), reason="diffusers has no Qwen-Image-2.1 transformer"
)


def tiny_qwen_image_21():
    """A CPU Qwen-Image-2.1 transformer with 3 blocks."""
    from diffusers import QwenImage21Transformer2DModel

    return QwenImage21Transformer2DModel(
        num_layers=3,
        num_attention_heads=2,
        attention_head_dim=32,
        axes_dims_rope=[8, 12, 12],
        context_in_dim=32,
        in_channels=8,
        out_channels=8,
        mlp_ratio=2,
    )


class TestStubbed:
    @pytest.fixture
    def automodel(self, monkeypatch):
        return install_stub_automodel(monkeypatch)

    def test_registered_under_the_qwen_image_21_class_name(self, automodel):
        assert qwen_image_21.install() is True
        assert isinstance(automodel.registry[MODEL_NAME], automodel.ModelParallelizer)

    def test_install_is_idempotent(self, automodel):
        qwen_image_21.install()
        first = automodel.registry[MODEL_NAME]
        qwen_image_21.install()
        assert automodel.registry[MODEL_NAME] is first

    def test_every_block_is_checkpointed_whole(self, automodel):
        qwen_image_21.install()
        model = types.SimpleNamespace(transformer_blocks=["b0", "b1", "b2"])
        automodel.registry[MODEL_NAME].parallelize(model, FakeMeshContext(activation_checkpointing=True))
        assert automodel.full == [["b0", "b1", "b2"]]
        assert automodel.selective == []

    def test_selective_checkpointing_covers_the_same_blocks(self, automodel):
        qwen_image_21.install()
        model = types.SimpleNamespace(transformer_blocks=["b0", "b1"])
        automodel.registry[MODEL_NAME].parallelize(
            model, FakeMeshContext(activation_checkpointing="selective")
        )
        assert automodel.selective == [["b0", "b1"]]
        assert automodel.full == []

    def test_nothing_is_wrapped_with_checkpointing_off(self, automodel):
        qwen_image_21.install()
        model = types.SimpleNamespace(transformer_blocks=["b0"])
        automodel.registry[MODEL_NAME].parallelize(model, FakeMeshContext())
        assert automodel.full == [] and automodel.selective == []

    def test_it_steps_aside_under_tensor_parallelism(self, automodel, caplog):
        qwen_image_21.install()
        model = types.SimpleNamespace(transformer_blocks=["b0"])
        context = FakeMeshContext(activation_checkpointing=True, tp_size=2)
        with caplog.at_level("WARNING"):
            automodel.registry[MODEL_NAME].parallelize(model, context)
        assert automodel.full == []
        assert automodel.parallelize[-1] is context, "upstream gets the request unchanged"
        assert "tp_size=2" in caplog.text


class TestPatchRegistration:
    @pytest.mark.parametrize(
        "transformer_cls, runs",
        [
            (MODEL_NAME, True),
            ("QwenImageTransformer2DModel", False),
            ("Flux3Transformer2DModel", False),
            ("WanTransformer3DModel", False),
            (None, True),
        ],
    )
    def test_it_runs_unless_another_model_is_configured(self, transformer_cls, runs):
        patch = registered_patch("automodel.models.qwen_image_21.parallelize")
        assert patch.condition(patch_context(transformer_cls)) is runs

    def test_the_patch_module_imports_nothing_heavy(self):
        import ast
        from pathlib import Path

        import primus.backends.automodel.patches.qwen_image_21_parallelize_patches as patches

        tree = ast.parse(Path(patches.__file__).read_text())
        top_level = {node.module for node in tree.body if isinstance(node, ast.ImportFrom)} | {
            alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names
        }
        assert top_level == {"primus.backends.automodel.patches._conditions", "primus.core.patches"}


@requires_automodel
@requires_qwen_image_21
class TestUpstreamContract:
    """The real attach-then-parallelize sequence on a tiny CPU Qwen-Image-2.1."""

    @pytest.fixture(autouse=True)
    def isolated_registry(self, monkeypatch):
        from diffusers import QwenImage21Transformer2DModel
        from nemo_automodel._diffusers import parallelization

        monkeypatch.setattr(parallelization, "_PARALLELIZERS", dict(parallelization._PARALLELIZERS))
        monkeypatch.setattr(QwenImage21Transformer2DModel, "parallelizer", None, raising=False)

    def test_every_block_is_wrapped_whole_and_upstream_sees_ac_off(self, monkeypatch):
        seen = record_strategy_dispatch(monkeypatch)
        assert qwen_image_21.install() is True
        model = tiny_qwen_image_21()
        attach_and_parallelize(model, real_mesh_context("fsdp2", True))

        blocks = list(model.transformer_blocks)
        assert len(blocks) == 3 and all(is_checkpoint_wrapped(b) for b in blocks)
        ((dispatched, ctx),) = seen
        assert dispatched == "fsdp2"
        assert ctx.activation_checkpointing is False
        assert not getattr(ctx.strategy_config, "activation_checkpointing", False)

    def test_ac_off_leaves_the_model_alone(self, monkeypatch):
        seen = record_strategy_dispatch(monkeypatch)
        qwen_image_21.install()
        model = tiny_qwen_image_21()
        attach_and_parallelize(model, real_mesh_context("fsdp2", False))
        assert not any(is_checkpoint_wrapped(b) for b in model.transformer_blocks)
        assert len(seen) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
