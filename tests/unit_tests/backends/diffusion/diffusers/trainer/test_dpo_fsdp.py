###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``DiffusersTrainer`` from a YAML-shaped config on 2 ranks: DPO + LoRA + FSDP2 + the real pair source.

Runs on gloo/CPU everywhere; in a container with GPUs visible the same case runs on NCCL (HIP_VISIBLE_DEVICES=a,b)."""

import json
import math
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
    dpo_fsdp_worker,
)


def test_dpo_lora_fsdp2_two_ranks_from_yaml(tmp_path):
    if torch.cuda.is_available() and torch.cuda.device_count() < 2:
        pytest.skip("one GPU visible: the 2-rank case needs two")
    tm.tiny_wan().save_pretrained(tmp_path / "model")
    shapes = [(64, 64, 5)] * 8
    kw = dict(text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    write_dataset(tmp_path / "chosen", shapes, **kw)
    write_dataset(tmp_path / "rejected", shapes, **kw)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "result.json"
    mp.spawn(dpo_fsdp_worker.run, args=(2, port, str(tmp_path), str(out)), nprocs=2, join=True)
    res = json.loads(out.read_text())
    print("dpo_fsdp result:", res)  # pytest -s: shows whether the run was on GPUs (cuda true) or gloo/CPU
    assert res["world"] == 2 and all(math.isfinite(x) and x > 0 for x in res["loss"])
