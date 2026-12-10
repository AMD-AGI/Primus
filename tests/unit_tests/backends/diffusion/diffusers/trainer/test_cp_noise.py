###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Trainer level: the ranks of a context-parallel group draw the same timesteps and noise (and read the same samples), the
data-parallel ranks draw different ones. 4 gloo ranks, ``sp_size: 2`` (dp 2 x cp 2), through ``DiffusersTrainer``."""

import json
import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    write_dataset,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.trainer import (  # noqa: E402
    cp_noise_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.trainer.test_wan22_trainer import (  # noqa: E402
    _model_dir,
)


def test_cp_ranks_draw_the_same_timesteps_and_noise_and_dp_ranks_different_ones(tmp_path):
    ranks = _run(tmp_path, world=4, tp=1)
    assert [r["cp"] for r in ranks] == [2, 2, 2, 2]
    assert [r["dp_rank"] for r in ranks] == [
        0,
        0,
        1,
        1,
    ]  # CP ranks are consecutive, so (0, 1) and (2, 3) are CP groups
    for r in ranks:
        assert len(r["hashes"]) == 3
    assert ranks[0]["hashes"] == ranks[1]["hashes"] and ranks[2]["hashes"] == ranks[3]["hashes"]
    assert all(a != b for a, b in zip(ranks[0]["hashes"], ranks[2]["hashes"]))
    assert ranks[0]["seed"] == ranks[1]["seed"] != ranks[2]["seed"]
    assert (
        ranks[0]["loss"] == ranks[1]["loss"]
    )  # the logged loss is the full-sequence loss of the CP group's sample


def test_cp_x_tp_peers_draw_the_same_timesteps_and_noise_and_dp_ranks_different_ones(tmp_path):
    """dp 2 x cp 2 x tp 2 (8 gloo ranks) through ``DiffusersTrainer`` (zero3): the trainer's own wiring (``dp_rank``,
    ``seed + dp_rank``, the sample stream) with TP. gloo is not the RCCL path; this checks rank arithmetic."""
    ranks = _run(tmp_path, world=8, tp=2)
    assert [r["tp"] for r in ranks] == [2] * 8 and [r["cp"] for r in ranks] == [2] * 8
    assert [r["dp_rank"] for r in ranks] == [0] * 4 + [1] * 4  # a (CP x TP) group is 4 consecutive ranks
    for r in ranks:
        assert len(r["hashes"]) == 3
    group0, group1 = ranks[:4], ranks[4:]
    for group in (group0, group1):
        assert all(r["hashes"] == group[0]["hashes"] for r in group)  # timestep and noised latents
        assert all(r["seed"] == group[0]["seed"] for r in group)
        assert all(
            r["loss"] == group[0]["loss"] for r in group
        )  # the full-sequence loss, equal on all 4 peers
    assert all(a != b for a, b in zip(group0[0]["hashes"], group1[0]["hashes"]))
    assert group0[0]["seed"] != group1[0]["seed"]


def _run(tmp_path, world, tp):
    _model_dir(tmp_path)
    if tp > 1:  # head-sharded Wan TP: (heads / tp) must divide by the Ulysses degree 2, so 8 heads
        from primus.backends.diffusion.diffusers.models.wan.a14b import (
            PrimusWan22A14BTransformer,
        )

        torch.manual_seed(0)
        PrimusWan22A14BTransformer(**dict(tm.WAN_CONFIG, num_attention_heads=8)).save_pretrained(
            tmp_path / "model"
        )
    write_dataset(tmp_path / "data", [(64, 64, 5)] * 8, text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "result.json"
    mp.spawn(cp_noise_worker.run, args=(world, port, str(tmp_path), str(out), tp), nprocs=world, join=True)
    return json.loads(out.read_text())["ranks"]  # gathered in rank order
