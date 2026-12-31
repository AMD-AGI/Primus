###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the config-only download of a Hub model that pretraining builds
from random weights (``models/config_only_download.py``).

AutoModel's ``from_config`` downloads the whole repository of a Hub id and then
reads only its config files. The repair hands it a config-only snapshot instead.
Most tests drive the wrapper with a stand-in class and a stand-in download; the
last one runs the real pinned ``from_config`` on a config-only folder.
"""

import importlib.util
import json

import pytest

from primus.backends.automodel.models import config_only_download as cod

requires_automodel = pytest.mark.skipif(
    importlib.util.find_spec("nemo_automodel") is None or importlib.util.find_spec("diffusers") is None,
    reason="AutoModel or diffusers is not installed",
)


class FakeDownload:
    def __init__(self, result="/hub/snapshots/rev", error=None):
        self.calls, self.result, self.error = [], result, error

    def __call__(self, repo_id, **kwargs):
        self.calls.append((repo_id, kwargs))
        if self.error:
            raise self.error
        return self.result


SPEC = {"transformer_cls": "WanTransformer3DModel", "subfolder": "transformer", "load_full_pipeline": False}


class TestConfigOnlyDir:
    def test_a_hub_id_is_downloaded_config_files_only(self):
        download = FakeDownload()
        assert cod.config_only_dir("Wan-AI/Wan2.1-T2V-14B-Diffusers", SPEC, download) == "/hub/snapshots/rev"
        assert download.calls == [("Wan-AI/Wan2.1-T2V-14B-Diffusers", {"allow_patterns": ["*.json"]})]

    @pytest.mark.parametrize(
        "spec",
        [
            pytest.param(
                {**SPEC, "load_full_pipeline": True, "pipeline_cls": "WanPipeline"}, id="full-pipeline"
            ),
        ],
    )
    def test_the_full_pipeline_keeps_the_whole_repository(self, spec):
        download = FakeDownload()
        assert cod.config_only_dir("Wan-AI/Wan", spec, download) == "Wan-AI/Wan"
        assert download.calls == []

    def test_load_full_pipeline_without_a_pipeline_class_is_transformer_only(self):
        # AutoModel loads the full pipeline only when both are set.
        download = FakeDownload()
        spec = {**SPEC, "load_full_pipeline": True}
        assert cod.config_only_dir("Wan-AI/Wan", spec, download) == "/hub/snapshots/rev"

    def test_a_local_directory_is_used_as_it_is(self, tmp_path):
        download = FakeDownload()
        assert cod.config_only_dir(str(tmp_path), SPEC, download) == str(tmp_path)
        assert download.calls == []

    @pytest.mark.parametrize("model_id", ["/models/FLUX.1-schnell", "relative/../path", "no-namespace", None])
    def test_what_is_not_a_hub_id_is_passed_on(self, model_id):
        download = FakeDownload()
        assert cod.config_only_dir(model_id, SPEC, download) == model_id
        assert download.calls == []

    def test_offline_mode_is_left_to_automodel(self, monkeypatch):
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        download = FakeDownload()
        assert cod.config_only_dir("Wan-AI/Wan", SPEC, download) == "Wan-AI/Wan"
        assert download.calls == []

    def test_a_failed_download_falls_back_to_automodel(self, caplog):
        download = FakeDownload(error=OSError("401 gated"))
        with caplog.at_level("WARNING"):
            assert cod.config_only_dir("black-forest-labs/FLUX.1-schnell", SPEC, download) == (
                "black-forest-labs/FLUX.1-schnell"
            )
        assert "AutoModel downloads the whole repository" in caplog.text

    def test_a_config_node_like_spec_is_read(self):
        class Node:
            def __init__(self, d):
                self.d = d

            def get(self, key, default=None):
                return self.d.get(key, default)

        spec = Node({**SPEC, "load_full_pipeline": True, "pipeline_cls": "WanPipeline"})
        assert cod.loads_full_pipeline(spec)
        assert not cod.loads_full_pipeline(Node(SPEC))


class TestInstall:
    def make_pipeline_cls(self):
        class Pipeline:
            seen = []

            @classmethod
            def from_config(cls, model_id, pipeline_spec, torch_dtype=None, **kwargs):
                cls.seen.append((cls, model_id, pipeline_spec, torch_dtype, kwargs))
                return "pipe"

        return Pipeline

    def test_from_config_gets_the_config_only_snapshot(self, monkeypatch):
        pipeline = self.make_pipeline_cls()
        monkeypatch.setattr(cod, "config_only_dir", lambda model_id, spec: f"local:{model_id}")
        assert cod.install(pipeline)
        assert pipeline.from_config("Wan-AI/Wan", SPEC, torch_dtype="bf16", device="cpu") == "pipe"
        assert pipeline.seen == [(pipeline, "local:Wan-AI/Wan", SPEC, "bf16", {"device": "cpu"})]

    def test_install_is_idempotent(self, monkeypatch):
        pipeline = self.make_pipeline_cls()
        calls = []
        monkeypatch.setattr(cod, "config_only_dir", lambda model_id, spec: calls.append(model_id) or model_id)
        assert cod.install(pipeline) and cod.install(pipeline)
        pipeline.from_config("Wan-AI/Wan", SPEC)
        assert calls == ["Wan-AI/Wan"]

    def test_a_changed_upstream_is_left_alone(self, caplog):
        class Pipeline:
            def from_config(self, model_id):  # not a classmethod
                return model_id

        with caplog.at_level("WARNING"):
            assert not cod.install(Pipeline)
        assert "not installed" in caplog.text
        assert Pipeline().from_config("x") == "x"

    def test_the_patch_is_registered_without_a_condition(self):
        import primus.backends.automodel.patches  # noqa: F401
        from primus.core.patches.patch_registry import PatchRegistry

        matches = [
            p
            for p in PatchRegistry.iter_patches(backend="automodel", phase="before_train")
            if p.id == "automodel.models.config_only_download"
        ]
        assert matches and matches[0].condition is None


@requires_automodel
def test_the_pinned_from_config_builds_from_a_config_only_folder(tmp_path, monkeypatch):
    """What the repair relies on: AutoModel builds the random-init transformer from
    a folder holding only the repository's JSON files, and downloads nothing more."""
    import torch
    import transformers.utils.hub

    if not hasattr(transformers.utils.hub, "resolve_revision"):
        pytest.skip("this transformers is older than the pinned AutoModel needs")
    from nemo_automodel._diffusers import _hf_cache
    from nemo_automodel._diffusers.auto_diffusion_pipeline import (
        NeMoAutoDiffusionPipeline,
    )

    (tmp_path / "transformer").mkdir()
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "FluxPipeline", "transformer": ["diffusers", "FluxTransformer2DModel"]})
    )
    (tmp_path / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "FluxTransformer2DModel",
                "patch_size": 1,
                "in_channels": 16,
                "num_layers": 1,
                "num_single_layers": 1,
                "attention_head_dim": 16,
                "num_attention_heads": 2,
                "joint_attention_dim": 32,
                "pooled_projection_dim": 16,
                "guidance_embeds": False,
                "axes_dims_rope": [4, 6, 6],
            }
        )
    )

    def no_full_download(*args, **kwargs):
        raise AssertionError(f"AutoModel downloaded the repository: {args} {kwargs}")

    monkeypatch.setattr(_hf_cache, "snapshot_download", no_full_download)
    import huggingface_hub

    download = FakeDownload(result=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    # install() rebinds the real class's from_config; monkeypatch restores both.
    monkeypatch.setattr(
        NeMoAutoDiffusionPipeline, "from_config", NeMoAutoDiffusionPipeline.__dict__["from_config"]
    )
    monkeypatch.setattr(NeMoAutoDiffusionPipeline, cod._PATCHED_ATTR, False, raising=False)
    assert cod.install()

    pipe = NeMoAutoDiffusionPipeline.from_config(
        "black-forest-labs/FLUX.1-schnell",
        {
            "transformer_cls": "FluxTransformer2DModel",
            "subfolder": "transformer",
            "load_full_pipeline": False,
        },
        torch_dtype=torch.float32,
        device=torch.device("cpu"),
        mesh_context=None,
    )
    assert download.calls == [("black-forest-labs/FLUX.1-schnell", {"allow_patterns": ["*.json"]})]
    assert type(pipe.transformer).__name__ == "FluxTransformer2DModel"
    assert pipe.transformer.config.num_layers == 1 and pipe.transformer.config.guidance_embeds is False
