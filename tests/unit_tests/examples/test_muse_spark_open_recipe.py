###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The examples/mlperf/muse_spark_open recipe, without GPUs: the shell scripts parse, the
experiment resolves (Primus's own YAML loader, the single-node config's environment) to the
intended overrides, and the depth-cut script keeps the right tensors and config entries."""

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[3] / "examples" / "mlperf" / "muse_spark_open"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, RECIPE / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "name",
    [
        "run_and_time.sh",
        "run_with_docker.sh",
        "run_with_slurm.sh",
        "runtime_tunables.sh",
        "config_MI355X_1x8x1_cut4.sh",
        "config_MI355X_16x8x1.sh",
        "configs/MI455X/config_MI455X_1x1x1_cut1.sh",
        "configs/MI455X/run_MI455X_1x1x1_cut1.sh",
        "configs/MI455X/setup_MI455X_1x1x1_cut1.sh",
    ],
)
def test_the_shell_scripts_parse(name):
    subprocess.run(["bash", "-n", str(RECIPE / name)], check=True)


def _config_env(name="config_MI355X_1x8x1_cut4.sh"):
    out = subprocess.run(
        ["bash", "-c", f"set -a; source '{RECIPE}/{name}'; env -0"],
        check=True,
        capture_output=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp")},
    ).stdout.decode()
    return dict(kv.split("=", 1) for kv in out.split("\0") if "=" in kv)


def test_the_experiment_resolves_for_the_single_node_cut(monkeypatch):
    from primus.core.config.yaml_loader import parse_yaml

    env = _config_env()
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("SEED", "7")
    cfg = parse_yaml(str(RECIPE / "configs" / "MI355X" / "muse_spark_open_textvqa_sft.yaml"))
    o = cfg["modules"]["post_trainer"]["overrides"]
    assert o["num_layers"] == 4 and o["seed"] == 7
    assert o["muse_spark_vision"] is True and o["muse_spark_vision_trainable"] is True
    assert o["sft_conversation_format"] == "image_qa" and o["sft_eval_generation"] is True
    assert o["sft_eval_kv_cache"] is True
    assert o["sft_dataset_name"] == "/data/textvqa/train.jsonl"
    assert o["sft_valid_dataset_name"] == "/data/textvqa/validation.jsonl"
    assert o["tokenizer_model"] == o["sft_image_processor_path"] == "/data/Muse-Spark-Open-816B-A42B-cut4"
    assert '"current_date": "2026-01-04"' in o["sft_chat_template_kwargs"]
    assert o["mlperf_mode"] is True and o["mlperf_benchmark"] == "muse_spark_open"
    assert (
        o["mlperf_train_samples"] == 34602
        and o["mlperf_eval_samples"] == 512 == o["sft_eval_generation_samples"]
    )
    assert o["sft_image_max_tokens"] == 1600
    # the short-answer instruction: the released model otherwise answers TextVQA in sentences
    assert o["sft_image_qa_question_suffix"] == "\nAnswer the question using a single word or phrase."
    # per-question loss mean, independent of the micro-batch size (README.md, "Loss")
    assert o["calculate_per_token_loss"] is True and o["sft_loss_average"] == "sample"
    assert o["dataloader_type"] == "single"  # the order is the dataset's seeded permutation, any layout
    assert o["expert_model_parallel_size"] == 8 and o["tensor_model_parallel_size"] == 1
    assert o["sequence_parallel"] is False and o["train_iters"] == 100 and o["global_batch_size"] == 32
    # no ${VAR:null} defaults: Primus's loader would keep "null" as a string
    assert not [k for k, v in o.items() if v == "null"]
    assert env["EXP"].endswith("muse_spark_open/configs/MI355X/muse_spark_open_textvqa_sft.yaml")
    assert env["MLLOG_SUBMISSION_BENCHMARK"] == "muse_spark_open"


def test_the_full_model_config_uses_the_memory_checked_layout(monkeypatch):
    from primus.core.config.yaml_loader import parse_yaml

    for k, v in _config_env("config_MI355X_16x8x1.sh").items():
        monkeypatch.setenv(k, v)
    o = parse_yaml(str(RECIPE / "configs" / "MI355X" / "muse_spark_open_textvqa_sft.yaml"))["modules"][
        "post_trainer"
    ]["overrides"]
    assert (
        o["tensor_model_parallel_size"],
        o["pipeline_model_parallel_size"],
        o["expert_model_parallel_size"],
    ) == (
        8,
        2,
        64,
    )
    assert o["sequence_parallel"] is True and o["num_layers"] == 62 and o["global_batch_size"] == 128
    assert o["sft_eval_generation_samples"] == 0  # the whole validation set
    assert o["sft_eval_kv_cache"] is True
    assert o["distributed_timeout_minutes"] == 20  # a dead node stops the run in minutes


def test_the_mi455x_experiment_resolves_for_the_one_gpu_cut(monkeypatch):
    from primus.core.config.yaml_loader import parse_yaml

    env = _config_env("configs/MI455X/config_MI455X_1x1x1_cut1.sh")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert env["EXP"].endswith("muse_spark_open/configs/MI455X/muse_spark_open_textvqa_sft.yaml")
    assert env["NNODES"] == "1" and env["GPUS_PER_NODE"] == "1"
    cfg = parse_yaml(str(RECIPE / "configs" / "MI455X" / "muse_spark_open_textvqa_sft.yaml"))
    o = cfg["modules"]["post_trainer"]["overrides"]
    assert o["num_layers"] == 1
    assert o["tokenizer_model"] == o["sft_image_processor_path"] == "/data/Muse-Spark-Open-816B-A42B-cut1"
    assert (o["tensor_model_parallel_size"], o["pipeline_model_parallel_size"]) == (1, 1)
    assert o["expert_model_parallel_size"] == 1
    # 12 micro-batches per step, as the MAIDAS projection's Config 1
    assert o["micro_batch_size"] == 1 and o["global_batch_size"] == 12
    assert o["use_turbo_attention"] is True and o["turbo_grouped_gemm_backend"] == "default"
    assert o["muse_spark_compile_norms"] is True and o["muse_spark_fused_qk_norm_rope"] is True
    assert cfg["env"]["PRIMUS_FUSED_ADAM_CLIP"] == "1"
    # the tower stays fp32 unless PRIMUS_MUSE_VISION_FP32=false
    assert o["muse_spark_vision_fp32"] is True and env["PRIMUS_MUSE_VISION_FP32"] == "true"
    assert o["profile"] is True and o["use_pytorch_profiler"] is True
    assert (o["profile_step_start"], o["profile_step_end"]) == (20, 22)
    assert not [k for k, v in o.items() if v == "null"]


def test_the_cut_keeps_the_first_layers_and_every_other_tensor():
    cut = _script("make_hf_cut")
    cfg = {
        "text_config": {
            "num_hidden_layers": 6,
            "layer_types": ["s", "f"] * 3,
            "mlp_layer_types": ["sparse"] * 6,
            "layer_rope_theta": [1, 0, 1, 0, 1, 0],
            "eos_token_id": [1, 2],  # a list of another length stays
        },
        "vision_config": {"num_hidden_layers": 50},
    }
    out = cut.cut_config(cfg, 2)
    t = out["text_config"]
    assert t["num_hidden_layers"] == 2 and t["layer_types"] == ["s", "f"] and t["layer_rope_theta"] == [1, 0]
    assert t["mlp_layer_types"] == ["sparse"] * 2 and t["eos_token_id"] == [1, 2]
    assert out["vision_config"] == {"num_hidden_layers": 50} and cfg["text_config"]["num_hidden_layers"] == 6
    assert cut.kept("model.language_model.layers.1.mlp.router.weight", 2)
    assert not cut.kept("model.language_model.layers.2.mlp.router.weight", 2)
    assert cut.kept("model.vision_tower.layers.40.mlp.fc1.weight", 2)  # the tower is never cut
    assert cut.kept("lm_head.weight", 2) and cut.kept("model.language_model.embed_tokens.weight", 2)
    with pytest.raises(SystemExit):
        cut.cut_config(cfg, 7)


def test_the_textvqa_pins_are_complete():
    prep = _script("prepare_textvqa")
    assert len(prep.SHARDS["train"]) == 19 and len(prep.SHARDS["validation"]) == 3
    assert prep.ROWS == {"train": 34602, "validation": 5000}
    assert len(prep.REVISION) == 40


def _host_env(**kw):
    """A minimal host environment (no inherited SLURM_* or PRIMUS_* values)."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp")}
    env.update({k: str(v) for k, v in kw.items()})
    return env


def _run_and_time(**kw):
    """run_and_time.sh's training command (MLPERF_DRY_RUN) under config_MI355X_16x8x1.sh."""
    out = subprocess.run(
        [
            "bash",
            "-c",
            f"set -a; source '{RECIPE}/config_MI355X_16x8x1.sh'; set +a; bash '{RECIPE}/run_and_time.sh'",
        ],
        capture_output=True,
        text=True,
        env=_host_env(PRIMUS_PATH=RECIPE.parents[2], MLPERF_DRY_RUN=1, **kw),
    )
    return out.returncode, out.stdout + out.stderr


def test_run_and_time_keeps_the_accuracy_target_and_the_step_schedule_by_default():
    rc, out = _run_and_time()
    assert rc == 0
    assert "PRIMUS_TRAIN_ITERS=540 PRIMUS_EVAL_INTERVAL=54 " in out
    assert "--target_val_loss" not in out and "TextVQA accuracy >= 1.0" in out


@pytest.mark.parametrize("gbs, iters, interval", [(64, 540, 54), (128, 270, 27), (256, 135, 14)])
def test_run_and_time_turns_the_validation_loss_and_samples_into_the_run(gbs, iters, interval):
    rc, out = _run_and_time(
        QUALITY_METRIC="val_loss",
        TARGET_VAL_LOSS="0.21",
        TRAIN_EPOCHS=1,
        EVAL_INTERVAL_SAMPLES=3456,
        PRIMUS_GLOBAL_BATCH_SIZE=gbs,
    )
    assert rc == 0, out
    # one epoch in whole batches; the evaluation at the nearest step (3,456 samples: 13.5 -> 14 at 256)
    assert f"PRIMUS_TRAIN_ITERS={iters} PRIMUS_EVAL_INTERVAL={interval} " in out
    assert (
        "--sft_eval_generation false --sft_eval_loss true --sft_eval_loss_samples 0 "
        "--mlperf_target_accuracy null --target_val_loss 0.21" in out
    )


def test_run_and_time_evaluates_at_least_every_step():
    # fewer samples than half a batch would round the interval to 0, which turns the evaluation off
    rc, out = _run_and_time(EVAL_INTERVAL_SAMPLES=100, PRIMUS_GLOBAL_BATCH_SIZE=256)
    assert rc == 0, out
    assert "PRIMUS_EVAL_INTERVAL=1 " in out


def test_run_and_time_refuses_an_incomplete_metric():
    assert _run_and_time(QUALITY_METRIC="val_loss")[0] != 0  # no TARGET_VAL_LOSS
    assert _run_and_time(QUALITY_METRIC="bleu")[0] != 0


def _stub_slurm(tmp_path, hosts):
    """srun and scontrol stand-ins: srun runs its command once per node, in order, with that node's
    SLURM_NODEID, as Slurm runs one task per node."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "scontrol").write_text("#!/bin/bash\nprintf '%s\\n' " + " ".join(hosts) + "\n")
    (bin_dir / "srun").write_text(
        "#!/bin/bash\n"
        "n=1\n"
        "while [[ $# -gt 0 && $1 == --* ]]; do case $1 in --nodes=*) n=${1#--nodes=} ;; esac; shift; done\n"
        'for ((i = 0; i < n; i++)); do SLURM_NODEID=$i "$@" || exit $?; done\n'
    )
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return bin_dir


def _launch(tmp_path, runtime, **kw):
    bin_dir = _stub_slurm(tmp_path, ["nodeA", "nodeB"])
    (tmp_path / "img.sif").write_text("")
    values = dict(
        PATH=f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        SLURM_JOB_ID=4242,
        SLURM_NNODES=2,
        SLURM_JOB_NODELIST="node[A-B]",
        NNODES=2,
        CONT=tmp_path / "img.sif",
        DATADIR=tmp_path / "data",
        LOGDIR=tmp_path / "logs",
        MUSE_NODE_TMP=tmp_path,
        CONTAINER_RUNTIME=runtime,
        RUN_ID="r1",
        DRY_RUN=1,
        NCCL_IB_HCA="ib0",
        PRIMUS_PATH="/host/Primus",  # a host value must not reach the container
    )
    args = kw.pop("args", [])
    values.update(kw)
    return subprocess.run(
        ["bash", str(RECIPE / "run_with_slurm.sh"), *args],
        capture_output=True,
        text=True,
        env=_host_env(**values),
    )


@pytest.mark.parametrize("runtime", ["apptainer", "docker"])
def test_the_slurm_launcher_gives_every_node_one_rendezvous_and_one_seed(tmp_path, runtime):
    out = _launch(tmp_path, runtime, NEXP=2)
    assert out.returncode == 0, out.stderr
    lines = [l for l in out.stdout.splitlines() if l.startswith("[run_with_slurm]") and " node " in l]
    assert len(lines) == 4  # 2 trials x 2 nodes
    for trial in (lines[:2], lines[2:]):
        assert [" node 0 of 2" in trial[0], " node 1 of 2" in trial[1]] == [True, True]
        assert len({l.split("seed ")[1].split(",")[0] for l in trial}) == 1  # one seed per trial
        assert all("master nodeA:24242" in l for l in trial)
    cmd = out.stdout
    assert "NODE_RANK=0" in cmd and "NODE_RANK=1" in cmd and "NNODES=2" in cmd
    assert "PRIMUS_PATH=/workspace/Primus" in cmd and "/host/Primus/third_party" not in cmd
    assert "NCCL_IB_HCA=ib0" in cmd  # the site's network settings pass through
    assert "--rocm" not in cmd  # Apptainer: the image's own ROCm
    if runtime == "apptainer":
        assert "apptainer exec --cleanenv --overlay" in cmd
    else:
        assert "docker run --rm --init --detach --net=host" in cmd
    assert (tmp_path / "logs" / "r1" / "trial2" / "node1").is_dir()


def test_the_slurm_launcher_refuses_to_run_outside_slurm_or_on_the_wrong_node_count(tmp_path):
    out = subprocess.run(
        ["bash", str(RECIPE / "run_with_slurm.sh")], capture_output=True, text=True, env=_host_env()
    )
    assert out.returncode != 0 and "Slurm allocation" in out.stderr
    out = _launch(tmp_path, "apptainer", NNODES=16)  # config_MI355X_16x8x1.sh needs 16 nodes
    assert out.returncode != 0 and "needs 16" in out.stderr


def test_the_slurm_launcher_converts_once_on_the_first_node(tmp_path):
    # the cut's config does not name the conversion: the host's PRIMUS_PRETRAINED_CHECKPOINT is passed
    out = _launch(
        tmp_path,
        "apptainer",
        DGXSYSTEM="MI355X_1x8x1_cut4",
        PRIMUS_PRETRAINED_CHECKPOINT="/data/conv",
        args=["--convert"],
    )
    assert out.returncode == 0, out.stderr
    nodes = [l for l in out.stdout.splitlines() if l.startswith("[run_with_slurm]") and " node " in l]
    assert len(nodes) == 1 and " node 0 of " in nodes[0]
    assert (
        "scripts/convert_checkpoint.py" in out.stdout
        and "PRIMUS_PRETRAINED_CHECKPOINT=/data/conv" in out.stdout
    )
    assert "run_and_time.sh" not in out.stdout
    assert (tmp_path / "logs" / "r1" / "convert").is_dir()
