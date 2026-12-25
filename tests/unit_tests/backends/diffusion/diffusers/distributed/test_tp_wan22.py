###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan 2.2 A14B (one timestep expert per run) under tensor parallelism: the capability, the plan and a 2-rank gloo run
through ``DiffusersTrainer`` that resumes the same expert bit-exactly and refuses the other one."""

import json
import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import tp  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan.a14b import (  # noqa: E402
    PrimusWan22A14BTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    write_dataset,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    tp_wan22_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def test_the_a14b_expert_declares_tp_and_inherits_the_wan_plan():
    registry.validate_requests(PrimusWan22A14BTransformer, {"tp": 2})
    model = PrimusWan22A14BTransformer(**tm.WAN_CONFIG)
    assert dict(model.tp_plan()).keys() == dict(tm.TinyWan(**tm.WAN_CONFIG).tp_plan()).keys()
    assert tp.check_plan(model, 2)


def test_tp2_resume_continues_the_same_expert_bit_exact_and_refuses_the_other(tmp_path):
    torch.manual_seed(0)
    PrimusWan22A14BTransformer(**tm.WAN_CONFIG).save_pretrained(tmp_path / "model")
    write_dataset(tmp_path / "data", [(64, 64, 5)] * 8, text_dim=tm.WAN_CONFIG["text_dim"], latent_ch=4)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "result.json"
    mp.spawn(tp_wan22_worker.run, args=(2, port, str(tmp_path), str(out)), nprocs=2, join=True)
    res = json.loads(out.read_text())
    assert res["world"] == 2
    r0, r1 = res["ranks"]
    assert r0["straight"] == r1["straight"] and r0["resumed"] == r1["resumed"]  # TP peers see the same losses
    for r in (r0, r1):
        assert r["step"] == 5 and len(r["resumed"]) == 2 and len(r["straight"]) == 5
        assert r["resumed"] == r["straight"][3:], (r["resumed"], r["straight"])
        assert "low_noise expert" in r["other_error"] and "this run is high_noise" in r["other_error"], r[
            "other_error"
        ]
