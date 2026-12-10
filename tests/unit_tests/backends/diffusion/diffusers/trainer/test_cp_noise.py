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
    _model_dir(tmp_path)
    write_dataset(tmp_path / "data", [(64, 64, 5)] * 8, text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "result.json"
    mp.spawn(cp_noise_worker.run, args=(4, port, str(tmp_path), str(out)), nprocs=4, join=True)
    ranks = json.loads(out.read_text())["ranks"]  # gathered in rank order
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
