###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks for the 16-node MUSE LoRA launchers."""

import os
import subprocess
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[3] / "examples" / "mlperf" / "muse_spark_open"
SYSTEM = "MI355X_16x8x1_lora"


def test_lora_config(monkeypatch):
    from primus.core.config.yaml_loader import parse_yaml

    config = RECIPE / f"config_{SYSTEM}.sh"
    out = subprocess.check_output(
        ["bash", "-c", 'source "$1" && env -0', "bash", str(config)],
        env={"PATH": os.environ["PATH"], "PRIMUS_PATH": str(RECIPE.parents[2])},
    )
    env = dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert env["DGXSYSTEM"] == SYSTEM and env["MLLOG_SUBMISSION_ORG"] == "AMD"
    assert int(env["NNODES"]) * int(env["GPUS_PER_NODE"]) == 128
    assert env["PRIMUS_PRETRAINED_CHECKPOINT"].endswith("_native_torch_dist_vision")
    opts = parse_yaml(env["EXP"])["modules"]["post_trainer"]["overrides"]
    assert opts["num_layers"] == 62 and opts["muse_spark_vision"]
    assert opts["tensor_model_parallel_size"] == opts["pipeline_model_parallel_size"] == 1
    assert opts["expert_model_parallel_size"] == 64 and not opts["sequence_parallel"]
    assert opts["global_batch_size"] == 128 and opts["micro_batch_size"] == 1
    assert opts["lr"] == 1e-4 and opts["min_lr"] == 1e-5 and opts["train_iters"] == 540
    lora = opts["lora"]
    assert lora["enabled"] and (lora["dim"], lora["alpha"], lora["dropout"]) == (16, 32, 0.1)
    assert lora["target_modules"] == [
        "decoder.layers.*.self_attention.linear_qkv",
        "decoder.layers.*.self_attention.linear_proj",
    ]
    assert lora["trainable_modules"] == ["vision.vision_projection"]


@pytest.mark.parametrize("nodes", [8, 16])
def test_spur_allocation(tmp_path, nodes):
    for name in ("primus-cli", "third_party/Megatron-LM/megatron/core/__init__.py", "config.json",
                 "latest_checkpointed_iteration.txt", "release/.metadata", "train.jsonl",
                 "validation.jsonl", "mlperf_logging/__init__.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for name, script in [("scontrol", f"seq {nodes}"), ("srun", 'echo "$@"')]:
        path = tmp_path / name
        path.write_text(f"#!/bin/bash\n{script}\n")
        path.chmod(0o755)
    run = subprocess.run(
        ["bash", str(RECIPE / "run_with_spur.sh"), *([str(tmp_path)] * 6), "PRIMUS_TRAIN_ITERS=5"],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "SPUR_JOB_ID": "99", "SPUR_JOB_NODELIST": "test"},
        capture_output=True,
        text=True,
    )
    if nodes == 8:
        assert run.returncode != 0 and "Expected 16 nodes" in run.stderr
    else:
        assert run.returncode == 0, run.stderr
        assert "-N16 -n16 --ntasks-per-node=1" in run.stdout
        assert "--node " in run.stdout and "PRIMUS_TRAIN_ITERS=5" in run.stdout
