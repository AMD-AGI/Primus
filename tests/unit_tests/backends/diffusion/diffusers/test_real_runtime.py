###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# requires-diffusers
"""``model.impl: diffusers`` through the real core runtime (``PrimusRuntime.run_train_module``): the YAML loader,
the adapter's ``convert_config``, the runtime's ``merge_namespace`` of the module params into the args, the trainer
construction and the setup / init / train / cleanup lifecycle, on CPU with a tiny Wan transformer."""

import argparse
import os
import socket
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.multiprocessing as mp  # noqa: E402

_EXPERIMENT = """
work_group: local
user_name: local
exp_name: cpu_runtime
workspace: {work}

platform:
  config: platform_local.yaml

modules:
  pre_trainer:
    framework: diffusion
    config: pre_trainer.yaml
    model: wan2.1_t2v_1.3b_diffusers.yaml
    overrides:
      model:
        config:
          load_from_pretrained_path: {model}
      training:
        steps: 3
        output_dir: {out}
        save_steps: 3
        seed: 1
      data:
        source: synthetic_latents
      optimizer:
        lr: 1.0e-4
      primus_diffusion_data:
        batch_size: 1
        synthetic:
          latent_c: 16
          latent_t: 2
          latent_h: 4
          latent_w: 4
          text_len: 8
          text_dim: 32
      primus_diffusion_objective:
        name: flow_matching
        profile: generic
"""


def _tiny_wan_dir(path):
    import torch
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=16,
        out_channels=16,
        text_dim=32,
        freq_dim=32,
        ffn_dim=64,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
    ).save_pretrained(path)


def _write_experiment(tmp_path):
    _tiny_wan_dir(tmp_path / "model")
    exp = tmp_path / "exp.yaml"
    exp.write_text(
        textwrap.dedent(_EXPERIMENT).format(
            work=tmp_path / "work", model=tmp_path / "model", out=tmp_path / "out"
        )
    )
    return exp


def _run_rank(rank, world, port, exp, data_path):
    """One launched rank: the environment torchrun sets, then the same call ``primus train pretrain`` makes."""
    from primus.core.runtime.train_runtime import PrimusRuntime

    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
        LOCAL_WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    args = argparse.Namespace(config=str(exp), data_path=data_path, backend_path=None)
    runtime = PrimusRuntime(args=args)
    runtime.run_train_module(module_name="pre_trainer", overrides=[])
    assert runtime.ctx.trainer.loop is not None


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_diffusers_impl_trains_through_the_real_core_runtime(tmp_path):
    """One rank. Run in a spawned process: the runtime binds the process-wide Primus logger and exports
    RANK / MASTER_* into the environment, which must not leak into the other tests."""
    exp = _write_experiment(tmp_path)
    mp.spawn(_run_rank, args=(1, _free_port(), str(exp), str(tmp_path / "data")), nprocs=1, join=True)
    assert any((tmp_path / "out").iterdir())  # the final checkpoint


def test_diffusers_impl_trains_on_two_ranks_through_the_real_core_runtime(tmp_path):
    """The launched shape of a smoke run: two ranks, FSDP2, the process group created by the trainer (gloo here)."""
    if torch.cuda.is_available() and torch.cuda.device_count() < 2:
        pytest.skip("one GPU visible: the 2-rank case needs two")
    exp = _write_experiment(tmp_path)
    mp.spawn(_run_rank, args=(2, _free_port(), str(exp), str(tmp_path / "data")), nprocs=2, join=True)
    assert any((tmp_path / "out").iterdir())
