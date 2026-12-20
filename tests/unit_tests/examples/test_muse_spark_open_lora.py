###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks for the MI355X Muse LoRA and SFT launchers."""

import os
import subprocess
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[3] / "examples" / "mlperf" / "muse_spark_open"
SYSTEM = "MI355X_16x8x1_lora"
LORA_CURVE = "MI355X_4x8x1_lora_curve"
SFT_CURVE = "MI355X_16x8x1_sft_curve"


def load_config(monkeypatch, system, **overrides):
    from primus.core.config.yaml_loader import parse_yaml

    config = RECIPE / f"config_{system}.sh"
    out = subprocess.check_output(
        ["bash", "-c", 'source "$1" && env -0', "bash", str(config)],
        env={"PATH": os.environ["PATH"], "PRIMUS_PATH": str(RECIPE.parents[2]), **overrides},
    )
    env = dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return env, parse_yaml(env["EXP"])["modules"]["post_trainer"]["overrides"]


def test_lora_config(monkeypatch):
    env, opts = load_config(monkeypatch, SYSTEM)
    assert env["DGXSYSTEM"] == SYSTEM and env["MLLOG_SUBMISSION_ORG"] == "AMD"
    assert int(env["NNODES"]) * int(env["GPUS_PER_NODE"]) == 128
    assert env["PRIMUS_PRETRAINED_CHECKPOINT"].endswith("_native_torch_dist_vision")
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


@pytest.mark.parametrize(
    "system, nodes, layout, rate, overrides",
    [
        (SFT_CURVE, 16, (8, 2, 64, True), 1.25e-7, {}),
        (LORA_CURVE, 4, (1, 1, 32, False), 1e-4, {}),
        (LORA_CURVE, 4, (1, 1, 32, False), 2.5e-5, {"PRIMUS_LR": "2.5e-5", "PRIMUS_MIN_LR": "2.5e-6"}),
    ],
)
def test_curve_config(monkeypatch, system, nodes, layout, rate, overrides):
    env, opts = load_config(monkeypatch, system, **overrides)
    assert env["DGXSYSTEM"] == system and int(env["NNODES"]) == nodes
    assert (
        opts["tensor_model_parallel_size"],
        opts["pipeline_model_parallel_size"],
        opts["expert_model_parallel_size"],
        opts["sequence_parallel"],
    ) == layout
    assert opts["global_batch_size"] == 64 and opts["micro_batch_size"] == 1
    assert opts["lr"] == rate and opts["min_lr"] == pytest.approx(rate / 10)
    assert opts["lr_warmup_iters"] == 20 and opts["lr_decay_style"] == "cosine"
    assert opts["train_iters"] == 1080 and opts["eval_interval"] == 54 and opts["seed"] == 56842545
    assert opts["sft_eval_generation_samples"] == opts["mlperf_eval_samples"] == 1000
    assert opts.get("lora", {}).get("enabled", False) == (system == LORA_CURVE)
    output = subprocess.check_output(
        ["bash", str(RECIPE / "run_and_time.sh")], env={**env, "MLPERF_DRY_RUN": "1"}, text=True
    )
    assert "1080 at GBS 64, evaluation every 54" in output
    assert "--sft_eval_generation true --sft_eval_loss true --sft_eval_loss_samples 1000" in output


@pytest.mark.parametrize(
    "system, nodes, expected",
    [(None, 8, 16), (None, 16, 16), (LORA_CURVE, 4, 4), (LORA_CURVE, 16, 4), (SFT_CURVE, 16, 16)],
)
def test_spur_allocation(tmp_path, system, nodes, expected):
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
    config = ["--config", system] if system else []
    override = "PRIMUS_LR=2.5e-5" if system else "PRIMUS_TRAIN_ITERS=5"
    run = subprocess.run(
        ["bash", str(RECIPE / "run_with_spur.sh"), *config, *([str(tmp_path)] * 6), override],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "SPUR_JOB_ID": "99", "SPUR_JOB_NODELIST": "test"},
        capture_output=True,
        text=True,
    )
    if nodes != expected:
        assert run.returncode != 0 and f"Expected {expected} nodes" in run.stderr
    else:
        assert run.returncode == 0, run.stderr
        assert f"-N{nodes} -n{nodes} --ntasks-per-node=1" in run.stdout
        assert f"--config {system or SYSTEM} --node " in run.stdout and override in run.stdout
        if system:
            assert (tmp_path / "99/seed").read_text().strip() == "56842545"
