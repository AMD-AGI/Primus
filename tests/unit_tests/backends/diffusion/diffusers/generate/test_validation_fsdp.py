###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Validation sampling under FSDP2 + LoRA on 2 gloo ranks: both ranks sample (the sharded forward is a collective),
get the same latents for the same prompt, and only rank 0 writes the files. (Without ``conditioning_path`` each rank
samples its own slice of the latest training batch, so the ranks' samples differ; rank 0's are written.)"""

import os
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
from tests.unit_tests.backends.diffusion.diffusers.generate import (  # noqa: E402
    validation_fsdp_worker,
)


def test_validation_sampling_fsdp2_two_ranks_from_yaml(tmp_path):
    if torch.cuda.is_available() and torch.cuda.device_count() < 2:
        pytest.skip("one GPU visible: the 2-rank case needs two")
    tm.tiny_wan().save_pretrained(tmp_path / "model")
    write_dataset(tmp_path / "data", [(64, 64, 5)] * 8, text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    torch.save({"conditioning": [tm.wan_batch(batch_size=1, seed=3)[2]]}, tmp_path / "prompts.pt")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(validation_fsdp_worker.run, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    a, b = (torch.load(tmp_path / f"rank{r}.pt") for r in (0, 1))
    assert a.isfinite().all() and torch.equal(
        a, b
    )  # same noise, same prompt, one sharded model: the same sample
    written = sorted(os.listdir(tmp_path / "out" / "validation"))
    assert written == ["step_0000001", "step_0000002"]
    assert sorted(os.listdir(tmp_path / "out" / "validation" / "step_0000001")) == ["sample_00_latents.pt"]
