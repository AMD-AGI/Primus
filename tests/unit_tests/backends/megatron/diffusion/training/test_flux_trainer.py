# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Unit tests for FluxPretrainTrainer.

Tests initialization, configuration, method overrides, scheduler setup,
and CFG dropout encoding discovery.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus.backends.megatron.flux_pretrain_trainer import FluxPretrainTrainer


def _build_flux_trainer(monkeypatch: pytest.MonkeyPatch, backend_args=None):
    """Helper to build FluxPretrainTrainer with stubbed dependencies."""

    # Stub out MegatronBaseTrainer.__init__ to avoid real Megatron imports
    def dummy_init(self, backend_args: any = None):
        self.backend_args = backend_args

    monkeypatch.setattr(
        "primus.backends.megatron.megatron_base_trainer.MegatronBaseTrainer.__init__",
        dummy_init,
    )

    # Silence logging
    monkeypatch.setattr(
        "primus.backends.megatron.flux_pretrain_trainer.log_rank_0",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "primus.backends.megatron.diffusion_trainer.log_rank_0",
        lambda *args, **kwargs: None,
    )

    if backend_args is None:
        backend_args = SimpleNamespace(
            guidance_embed=False,
            guidance_scale=3.5,
            num_train_timesteps=1000,
            scheduler_shift=1.0,
            use_dynamic_shifting=False,
        )

    return FluxPretrainTrainer(backend_args=backend_args)


class TestFluxPretrainTrainer:
    """Tests for FluxPretrainTrainer."""

    def test_flux_trainer_scheduler_creation(self, monkeypatch: pytest.MonkeyPatch):
        """Test that scheduler is created correctly."""
        backend_args = SimpleNamespace(
            guidance_embed=False,
            guidance_scale=3.5,
            num_train_timesteps=1000,
            scheduler_shift=1.0,
            use_dynamic_shifting=False,
        )
        trainer = _build_flux_trainer(monkeypatch, backend_args)

        # Create scheduler
        scheduler = trainer.create_scheduler()

        # Should be FlowMatchEulerDiscreteScheduler
        from primus.backends.megatron.training.diffusion.schedulers import (
            FlowMatchEulerDiscreteScheduler,
        )

        assert isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
        assert scheduler.num_train_timesteps == 1000
        assert scheduler.shift == 1.0
        assert scheduler.use_dynamic_shifting is False

    def test_flux_trainer_scheduler_with_dynamic_shifting(self, monkeypatch: pytest.MonkeyPatch):
        """Test scheduler creation with dynamic shifting enabled."""
        backend_args = SimpleNamespace(
            guidance_embed=False,
            guidance_scale=3.5,
            num_train_timesteps=1000,
            scheduler_shift=1.0,
            use_dynamic_shifting=True,
            base_shift=0.5,
            max_shift=1.15,
        )
        trainer = _build_flux_trainer(monkeypatch, backend_args)

        scheduler = trainer.create_scheduler()

        assert scheduler.use_dynamic_shifting is True
        assert scheduler.base_shift == 0.5
        assert scheduler.max_shift == 1.15

    def test_flux_trainer_scheduler_lazy_initialization(self, monkeypatch: pytest.MonkeyPatch):
        """Test that scheduler is lazily initialized via property."""
        trainer = _build_flux_trainer(monkeypatch)

        # Scheduler should not be created yet
        assert trainer._scheduler is None

        # Accessing scheduler property should create it
        scheduler1 = trainer.scheduler
        assert scheduler1 is not None
        assert trainer._scheduler is scheduler1

        # Accessing again should return same instance
        scheduler2 = trainer.scheduler
        assert scheduler2 is scheduler1

    def test_resumed_forward_step_does_not_replay_step0_draws(self, monkeypatch: pytest.MonkeyPatch):
        import megatron.core.parallel_state as parallel_state
        import megatron.training
        import torch

        from primus.backends.megatron.diffusion_trainer import DiffusionPretrainTrainer

        monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda *a, **k: 1)
        monkeypatch.setattr(
            DiffusionPretrainTrainer,
            "forward_step",
            lambda self, *a, **k: torch.rand(8),
        )

        def first_step_draws(iteration):
            monkeypatch.setattr(
                megatron.training, "get_args", lambda: SimpleNamespace(seed=1234, iteration=iteration)
            )
            return _build_flux_trainer(monkeypatch).forward_step(None, None)

        assert torch.equal(first_step_draws(0), first_step_draws(0))
        assert not torch.equal(first_step_draws(0), first_step_draws(500))


def _create_encoding_files(directory):
    """Create minimal t5_empty.npy and clip_empty.npy in a directory."""
    os.makedirs(directory, exist_ok=True)
    np.save(os.path.join(directory, "t5_empty.npy"), np.zeros((1, 256, 4096), dtype=np.float32))
    np.save(os.path.join(directory, "clip_empty.npy"), np.zeros((1, 768), dtype=np.float32))


class TestCFGDropoutDiscovery:
    """Tests for CFG dropout empty encoding discovery and error handling."""

    def test_discover_encodings_inside_data_path(self, monkeypatch, tmp_path):
        """Auto-discovers encodings at {data_path}/empty_encodings/."""
        monkeypatch.setattr(
            "primus.backends.megatron.flux_pretrain_trainer.log_rank_0",
            lambda *a, **kw: None,
        )
        enc_dir = tmp_path / "empty_encodings"
        _create_encoding_files(str(enc_dir))

        params = SimpleNamespace(data_path=str(tmp_path))
        result = FluxPretrainTrainer._discover_empty_encodings(params)

        assert result == str(enc_dir)

    def test_discover_encodings_alongside_data_path(self, monkeypatch, tmp_path):
        """Falls back to {data_path}/../empty_encodings/ when not inside."""
        monkeypatch.setattr(
            "primus.backends.megatron.flux_pretrain_trainer.log_rank_0",
            lambda *a, **kw: None,
        )
        data_dir = tmp_path / "dataset"
        data_dir.mkdir()
        enc_dir = tmp_path / "empty_encodings"
        _create_encoding_files(str(enc_dir))

        params = SimpleNamespace(data_path=str(data_dir))
        result = FluxPretrainTrainer._discover_empty_encodings(params)

        assert result == str(enc_dir)

    def test_discover_encodings_explicit_path(self, tmp_path):
        """Explicit empty_encodings_path takes priority."""
        explicit_dir = tmp_path / "custom_encodings"
        _create_encoding_files(str(explicit_dir))

        inside_dir = tmp_path / "data" / "empty_encodings"
        _create_encoding_files(str(inside_dir))

        params = SimpleNamespace(
            data_path=str(tmp_path / "data"),
            empty_encodings_path=str(explicit_dir),
        )
        result = FluxPretrainTrainer._discover_empty_encodings(params)

        assert result == str(explicit_dir)

    def test_discover_encodings_returns_none_when_missing(self, tmp_path):
        """Returns None when no encoding files exist anywhere."""
        params = SimpleNamespace(data_path=str(tmp_path))
        result = FluxPretrainTrainer._discover_empty_encodings(params)

        assert result is None

    def test_discover_encodings_returns_none_for_partial_files(self, tmp_path):
        """Returns None when only one of the two required files exists."""
        enc_dir = tmp_path / "empty_encodings"
        enc_dir.mkdir()
        np.save(str(enc_dir / "t5_empty.npy"), np.zeros((1, 256, 4096), dtype=np.float32))

        params = SimpleNamespace(data_path=str(tmp_path))
        result = FluxPretrainTrainer._discover_empty_encodings(params)

        assert result is None

    def test_discover_encodings_handles_list_data_path(self, monkeypatch, tmp_path):
        """Handles data_path passed as a list (takes first element)."""
        monkeypatch.setattr(
            "primus.backends.megatron.flux_pretrain_trainer.log_rank_0",
            lambda *a, **kw: None,
        )
        enc_dir = tmp_path / "empty_encodings"
        _create_encoding_files(str(enc_dir))

        params = SimpleNamespace(data_path=[str(tmp_path), "/nonexistent"])
        result = FluxPretrainTrainer._discover_empty_encodings(params)

        assert result == str(enc_dir)

    def test_cfg_dropout_raises_when_no_encodings_found(self, monkeypatch, tmp_path):
        """Real data without encodings raises FileNotFoundError with instructions."""
        backend_args = SimpleNamespace(
            cfg_dropout_prob=0.1,
            mock_data=False,
            data_path=str(tmp_path),
            tensor_model_parallel_size=1,
        )

        with pytest.raises(FileNotFoundError, match="primus data diffusion-encoded"):
            _build_flux_trainer(monkeypatch, backend_args)


class TestFluxCfgEmptyEncodingsResident:
    """The CFG empty encodings are moved to the rank's device once, at set-up."""

    @staticmethod
    def _write_encodings(enc_dir, t5_seq_len=8, context_dim=16, vec_in_dim=12):
        enc_dir.mkdir()
        rng = np.random.default_rng(0)
        t5 = rng.standard_normal((1, t5_seq_len, context_dim)).astype(np.float32)
        clip = rng.standard_normal((1, vec_in_dim)).astype(np.float32)
        np.save(enc_dir / "t5_empty.npy", t5)
        np.save(enc_dir / "clip_empty.npy", clip)
        return t5, clip

    def test_loaded_encodings_land_on_the_local_rank_device_in_compute_dtype(self, monkeypatch, tmp_path):
        import torch

        t5, clip = self._write_encodings(tmp_path / "empty_encodings")
        monkeypatch.setenv("LOCAL_RANK", "0")
        backend_args = SimpleNamespace(
            cfg_dropout_prob=0.1,
            empty_encodings_path=str(tmp_path / "empty_encodings"),
            tensor_model_parallel_size=1,
            bf16=True,
        )
        trainer = _build_flux_trainer(monkeypatch, backend_args)

        assert trainer.empty_t5_encodings.device == torch.device("cuda", 0)
        assert trainer.empty_clip_encodings.device == torch.device("cuda", 0)
        assert trainer.empty_t5_encodings.dtype == torch.bfloat16
        # Bit-identical to what forward_step's per-step .to("cuda", bf16) used to produce.
        expected_t5 = torch.from_numpy(t5)[0].unsqueeze(1).to(device="cuda", dtype=torch.bfloat16)
        expected_clip = torch.from_numpy(clip)[0].to(device="cuda", dtype=torch.bfloat16)
        assert torch.equal(trainer.empty_t5_encodings, expected_t5)
        assert torch.equal(trainer.empty_clip_encodings, expected_clip)
        # So the per-step move is now an identity.
        moved = trainer.empty_t5_encodings.to(device="cuda", dtype=torch.bfloat16, non_blocking=True)
        assert moved is trainer.empty_t5_encodings

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a second GPU for LOCAL_RANK=1")
    def test_device_comes_from_local_rank_not_the_current_device(self, monkeypatch, tmp_path):
        """Before Megatron's initialize, the current device is cuda:0 on every local rank."""
        self._write_encodings(tmp_path / "empty_encodings")
        monkeypatch.setenv("LOCAL_RANK", "1")

        def current_device():
            raise AssertionError("current_device() must not be consulted when LOCAL_RANK is set")

        monkeypatch.setattr(torch.cuda, "current_device", current_device)
        backend_args = SimpleNamespace(
            cfg_dropout_prob=0.1,
            empty_encodings_path=str(tmp_path / "empty_encodings"),
            tensor_model_parallel_size=1,
        )
        trainer = _build_flux_trainer(monkeypatch, backend_args)
        assert trainer.empty_t5_encodings.device == torch.device("cuda", 1)

    def test_without_local_rank_the_current_device_is_used(self, monkeypatch, tmp_path):
        import torch

        self._write_encodings(tmp_path / "empty_encodings")
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        backend_args = SimpleNamespace(
            cfg_dropout_prob=0.1,
            empty_encodings_path=str(tmp_path / "empty_encodings"),
            tensor_model_parallel_size=1,
        )
        trainer = _build_flux_trainer(monkeypatch, backend_args)
        assert trainer.empty_t5_encodings.device == torch.device("cuda", 0)

    @staticmethod
    def _mock_args(**overrides):
        args = dict(
            cfg_dropout_prob=0.1,
            mock_data=True,
            tensor_model_parallel_size=1,
            seq_length=512,
            context_dim=16,
            vec_in_dim=12,
        )
        args.update(overrides)
        return SimpleNamespace(**args)

    def test_unset_bf16_defaults_to_bf16_like_the_flux_config(self, monkeypatch):
        """FluxConfig is built with bf16=True when the config does not set it."""
        import torch

        monkeypatch.setenv("LOCAL_RANK", "0")
        trainer = _build_flux_trainer(monkeypatch, self._mock_args())
        assert trainer.empty_t5_encodings.is_cuda and trainer.empty_clip_encodings.is_cuda
        assert trainer.empty_t5_encodings.dtype == torch.bfloat16
        assert trainer.empty_clip_encodings.shape == (12,)

    def test_mock_encodings_keep_fp32_with_bf16_and_fp16_off(self, monkeypatch):
        import torch

        monkeypatch.setenv("LOCAL_RANK", "0")
        trainer = _build_flux_trainer(monkeypatch, self._mock_args(bf16=False, fp16=False))
        assert trainer.empty_t5_encodings.dtype == torch.float32
        assert trainer.empty_clip_encodings.dtype == torch.float32
