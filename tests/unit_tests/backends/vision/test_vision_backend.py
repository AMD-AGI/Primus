###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import json
from pathlib import Path

import pytest

from primus.backends.vision.argument_builder import VisionArgBuilder
from primus.backends.vision.registry import (
    DATASET_BUILDERS,
    MODEL_BUILDERS,
    TRAINER_BUILDERS,
    get_model_builder,
)
from primus.backends.vision.trainers.schedule import lr_factor
from primus.backends.vision.vision_adapter import VisionAdapter


def _build(params):
    builder = VisionArgBuilder()
    builder.update(params)
    return builder.finalize()


def test_vggt_preset_uses_its_learning_rate_and_dataset():
    args = _build({"model": {"name": "vggt", "config": {}}})
    assert args.model["name"] == "vggt"
    assert args.dataset["name"] == "vggt"
    assert args.trainer["name"] == "fsdp2"
    assert args.trainer["args"]["learning_rate"] == 5.0e-5
    assert args.trainer["args"]["parallelism_mode"] == "ddp"
    assert args.dataset["config"]["dataset_path"].endswith("/co3d")


def test_sections_override_trainer_and_data():
    args = _build(
        {
            "model": {"name": "synthetic", "config": {"embed_dim": 8}},
            "training": {"steps": 3, "output_dir": "/tmp/vision-out", "local_batch_size": 2},
            "parallelism": {"mode": "fsdp2"},
            "runtime": {"bf16": "false", "attention_backend": "sdpa"},
            "metrics": {"log_freq": 4},
        }
    )
    assert args.trainer["args"]["max_steps"] == 3
    assert args.trainer["args"]["output_dir"] == "/tmp/vision-out"
    assert args.trainer["args"]["parallelism_mode"] == "fsdp2"
    assert args.trainer["args"]["bf16"] is False
    assert args.trainer["args"]["logging_steps"] == 4
    assert args.dataset["config"]["batch_size"] == 2


def test_public_dataset_section_is_rejected():
    with pytest.raises(ValueError, match="data"):
        _build({"model": {"name": "vggt", "config": {}}, "dataset": {"name": "vggt"}})


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unsupported vision model"):
        _build({"model": {"name": "not-a-model", "config": {}}})


def test_worldmirror_stage2_requires_a_checkpoint():
    with pytest.raises(ValueError, match="stage 2"):
        _build({"model": {"name": "worldmirror", "config": {"enable_gs": True, "pretrained": ""}}})
    args = _build(
        {"model": {"name": "worldmirror", "config": {"enable_gs": True, "pretrained": "/ckpt/stage1.pt"}}}
    )
    assert args.dataset["name"] == "worldmirror"
    assert args.model["config"]["pretrained"] == "/ckpt/stage1.pt"


def test_registry_names_match_the_builders():
    assert set(MODEL_BUILDERS) == {"vggt", "worldmirror", "mapanything", "synthetic"}
    assert set(DATASET_BUILDERS) == {"vggt", "worldmirror", "mapanything", "synthetic"}
    assert set(TRAINER_BUILDERS) == {"fsdp2"}
    with pytest.raises(KeyError, match="Unknown vision model"):
        get_model_builder("missing")


def test_adapter_reports_the_in_tree_package():
    adapter = VisionAdapter()
    assert adapter.detect_backend_version() == "in-tree"
    with pytest.raises(ValueError):
        adapter.load_trainer_class("rl")
    pytest.importorskip("torch")
    assert adapter.load_trainer_class("pretrain").__name__ == "VisionPretrainTrainer"
    assert adapter.load_trainer_class("posttrain").__name__ == "VisionPretrainTrainer"


def test_cosine_schedule_warms_up_and_ends_at_the_floor():
    assert lr_factor(0, scheduler_type="cosine", warmup_steps=10, total_steps=100, eta_min_ratio=0.1) == 0.1
    assert lr_factor(9, scheduler_type="cosine", warmup_steps=10, total_steps=100, eta_min_ratio=0.1) == 1.0
    end = lr_factor(100, scheduler_type="cosine", warmup_steps=10, total_steps=100, eta_min_ratio=0.1)
    assert end == pytest.approx(0.1)
    warmed = lr_factor(
        20,
        scheduler_type="constant_with_warmup",
        warmup_steps=10,
        total_steps=100,
        eta_min_ratio=0.1,
    )
    assert warmed == 1.0
    constant = lr_factor(5, scheduler_type="constant", warmup_steps=10, total_steps=100, eta_min_ratio=0.1)
    assert constant == 1.0


def test_vision_package_does_not_import_a_checkout():
    root = Path(__file__).resolve().parents[4] / "primus" / "backends" / "vision"
    owned = [
        path
        for path in root.rglob("*.py")
        if not path.relative_to(root).as_posix().startswith(("vggt_model/", "worldmirror/", "mapanything/"))
    ]
    for path in owned:
        text = path.read_text()
        assert "third_party/vggt" not in text, path
        assert "third_party/Hunyuan" not in text, path
        assert "sys.path" not in text, path
        assert "resolve_vggt_repo" not in text, path
    vggt = (root / "vggt_model" / "models" / "vggt.py").read_text()
    assert "from primus.backends.vision.vggt_model.models.aggregator import Aggregator" in vggt
    worldmirror = (root / "worldmirror" / "src" / "models" / "models" / "worldmirror.py").read_text()
    assert (
        "from primus.backends.vision.worldmirror.src.models.models.visual_transformer import" in worldmirror
    )
    assert "GaussianSplatRenderer" not in worldmirror.split("if self.enable_gs:", 1)[0]
    mapanything = (root / "mapanything" / "models" / "mapanything" / "model.py").read_text()
    assert "from primus.backends.vision.mapanything.utils.geometry import" in mapanything


def test_synthetic_model_trains_one_step(tmp_path: Path):
    torch = pytest.importorskip("torch")
    model = get_model_builder("synthetic")({"embed_dim": 8})
    from primus.backends.vision.registry import get_dataset_builder, get_trainer_builder

    dataset, processor = get_dataset_builder("synthetic")(
        {"length": 2, "views": 2, "image_size": 8, "batch_size": 1, "num_workers": 0}
    )
    before = [param.detach().clone() for param in model.parameters()]
    trainer = get_trainer_builder("fsdp2")(
        model=model,
        dataset=dataset,
        processor=processor,
        trainer_args={
            "max_steps": 1,
            "num_train_epochs": 1,
            "gradient_accumulation_steps": 1,
            "learning_rate": 1.0e-2,
            "weight_decay": 0.0,
            "adam_beta1": 0.9,
            "adam_beta2": 0.95,
            "adam_epsilon": 1.0e-8,
            "max_grad_norm": 1.0,
            "lr_scheduler_type": "constant",
            "warmup_steps": 0,
            "eta_min_ratio": 0.1,
            "bf16": False,
            "gradient_checkpointing": False,
            "compile_transformer_blocks": False,
            "logging_steps": 1,
            "save_steps": 0,
            "save_total_limit": 1,
            "seed": 0,
            "output_dir": str(tmp_path),
            "parallelism_mode": "ddp",
            "profile": False,
        },
    )
    trainer.train()
    assert trainer.steps == 1
    assert trainer.skipped_steps == 0
    # The trainer moves the model to the GPU in place, so compare on the CPU.
    assert any(not torch.equal(old, param.detach().cpu()) for old, param in zip(before, model.parameters()))
    assert (tmp_path / "last.pt").is_file()


def test_eval_and_logging_keys_reach_the_trainer_and_dataset_args():
    args = _build(
        {
            "model": {"name": "worldmirror", "config": {}},
            "training": {"steps": 10, "logging_steps": 1, "eval_steps": 4, "eval_batches": 3},
            "data": {"hypersim_dir": "/train", "val_hypersim_dir": "/val"},
        }
    )
    assert args.trainer["args"]["eval_steps"] == 4
    assert args.trainer["args"]["eval_batches"] == 3
    assert args.trainer["args"]["logging_steps"] == 1
    assert args.dataset["config"]["hypersim_dir"] == "/train"
    assert args.dataset["config"]["val_hypersim_dir"] == "/val"
    # Off by default, so existing configs behave as before.
    default = _build({"model": {"name": "worldmirror", "config": {}}})
    assert default.trainer["args"]["eval_steps"] == 0


def test_eval_builder_registry_and_no_validation_data():
    pytest.importorskip("torch")
    from primus.backends.vision.registry import get_eval_dataset_builder

    assert get_eval_dataset_builder("worldmirror") is not None
    assert get_eval_dataset_builder("synthetic") is None
    # No val_hypersim_dir, so there is nothing to evaluate on.
    assert get_eval_dataset_builder("worldmirror")({"hypersim_dir": "/x"}, 2) is None


def _synthetic_trainer(tmp_path, eval_dataset, **overrides):
    from primus.backends.vision.registry import get_dataset_builder, get_trainer_builder

    model = get_model_builder("synthetic")({"embed_dim": 8})
    dataset, processor = get_dataset_builder("synthetic")(
        {"length": 8, "views": 2, "image_size": 8, "batch_size": 1, "num_workers": 0}
    )
    args = {
        "max_steps": 4,
        "num_train_epochs": 10,
        "gradient_accumulation_steps": 1,
        "learning_rate": 1.0e-2,
        "weight_decay": 0.0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_epsilon": 1.0e-8,
        "max_grad_norm": 1.0,
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "eta_min_ratio": 0.1,
        "bf16": False,
        "gradient_checkpointing": False,
        "compile_transformer_blocks": False,
        "logging_steps": 1,
        "save_steps": 0,
        "save_total_limit": 1,
        "seed": 0,
        "output_dir": str(tmp_path),
        "parallelism_mode": "ddp",
        "profile": False,
    }
    args.update(overrides)
    return get_trainer_builder("fsdp2")(
        model=model,
        dataset=dataset,
        processor=processor,
        trainer_args=args,
        eval_dataset=eval_dataset,
    )


def test_trainer_logs_every_step_and_evals_every_n_steps(tmp_path: Path):
    torch = pytest.importorskip("torch")
    eval_batches = [
        {"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(i))} for i in range(2)
    ]
    trainer = _synthetic_trainer(tmp_path, eval_batches, eval_steps=2, max_steps=4)
    trainer.train()
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    train_steps = [r["step"] for r in records if r["type"] == "train"]
    eval_steps = [r["step"] for r in records if r["type"] == "eval"]
    assert train_steps == [1, 2, 3, 4]  # train loss on every step
    assert eval_steps == [0, 2, 4]  # baseline, then every 2 steps (the last step is also a multiple)
    assert all("eval_loss_all" in r for r in records if r["type"] == "eval")


def _random_loss_model():
    """Its loss draws from the Python and torch RNGs, the way WorldMirror's condition flags do."""
    torch = pytest.importorskip("torch")
    import random

    class RandomLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, batch):
            self.last_metrics = dict(batch.get("metrics", {}))
            return (self.weight * (torch.rand(1) + random.random())).sum()

    return RandomLoss()


def test_eval_is_repeatable_and_does_not_touch_the_training_rng(tmp_path: Path):
    torch = pytest.importorskip("torch")
    import random

    trainer = _synthetic_trainer(tmp_path, [{}], eval_steps=1)
    device = torch.device("cpu")
    # Without the eval seed the two evals would differ, and without the restore the draws below would.
    trainer.model = _random_loss_model()
    trainer._metrics_path = tmp_path / "metrics.jsonl"
    random.seed(5)
    torch.manual_seed(5)
    expected = (random.random(), torch.rand(1).item())
    random.seed(5)
    torch.manual_seed(5)
    trainer._evaluate(trainer.model, device, False, 10)
    trainer._evaluate(trainer.model, device, False, 10)
    # Eval restored the RNG, so the next draws are what they would have been without it.
    assert (random.random(), torch.rand(1).item()) == expected
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    first, second = [json.loads(line)["eval_loss_all"] for line in lines]
    assert first == second


def test_eval_averages_each_metric_over_the_batches_that_report_it(tmp_path: Path):
    torch = pytest.importorskip("torch")

    # Novel-view metrics exist only on batches with target views.
    batches = [{"metrics": {"nvs_psnr": 20.0}}, {"metrics": {"nvs_psnr": 30.0}}, {}]
    trainer = _synthetic_trainer(tmp_path, batches, eval_steps=1)
    trainer.model = _random_loss_model()
    trainer._metrics_path = tmp_path / "metrics.jsonl"
    trainer._evaluate(trainer.model, torch.device("cpu"), False, 10)
    record = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert record["eval_nvs_psnr"] == pytest.approx(25.0)
    assert "eval_geometry_score" not in record


def test_eval_records_the_geometry_score(tmp_path: Path):
    torch = pytest.importorskip("torch")

    batches = [
        {"metrics": {"loss_conf_depth": -0.30, "loss_conf_point": -0.20}},
        {"metrics": {"loss_conf_depth": -0.10, "loss_conf_point": -0.40}},
    ]
    trainer = _synthetic_trainer(tmp_path, batches, eval_steps=1)
    trainer.model = _random_loss_model()
    trainer._metrics_path = tmp_path / "metrics.jsonl"
    trainer._evaluate(trainer.model, torch.device("cpu"), False, 10)
    record = json.loads((tmp_path / "metrics.jsonl").read_text())
    # The scorer's definition: held-out loss_all minus the two confidence terms.
    expected = record["eval_loss_all"] - record["eval_loss_conf_depth"] - record["eval_loss_conf_point"]
    assert record["eval_geometry_score"] == pytest.approx(expected)
    assert record["eval_loss_conf_depth"] == pytest.approx(-0.20)
    assert record["eval_loss_conf_point"] == pytest.approx(-0.30)


def test_skipped_step_still_runs_the_scheduled_eval_and_save(tmp_path: Path):
    torch = pytest.importorskip("torch")

    eval_batches = [{"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(3))}]
    trainer = _synthetic_trainer(
        tmp_path, eval_batches, eval_steps=2, save_steps=2, save_total_limit=0, max_steps=4
    )
    original = trainer.model.forward
    calls = {"train": 0}

    def forward(batch):
        loss = original(batch)
        if torch.is_grad_enabled():  # eval runs without gradients
            calls["train"] += 1
            if calls["train"] == 2:
                return loss * float("nan")
        return loss

    trainer.model.forward = forward
    trainer.train()
    assert trainer.skipped_steps == 1
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records if r["type"] == "train"] == [1, 3, 4]
    assert [r["step"] for r in records if r["type"] == "eval"] == [0, 2, 4]
    assert (tmp_path / "step_2.pt").is_file()


def test_fresh_run_starts_a_new_metrics_log(tmp_path: Path):
    pytest.importorskip("torch")
    (tmp_path / "metrics.jsonl").write_text('{"type": "train", "step": 99}\n')
    trainer = _synthetic_trainer(tmp_path, None, max_steps=2)
    trainer.train()
    steps = [json.loads(line)["step"] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert steps == [1, 2]
    assert '"step": 99' in (tmp_path / "metrics.prev.jsonl").read_text()


def test_eval_list_is_split_over_ranks_and_padded_with_weight_zero():
    pytest.importorskip("torch")
    from primus.backends.vision.trainers.fsdp2 import VisionFSDP2Trainer

    shard = VisionFSDP2Trainer._shard_eval_batches
    assert shard(list("abcde"), 0, 2) == [(0, "a", 1.0), (2, "c", 1.0), (4, "e", 1.0)]
    # Rank 1 runs out first and repeats a batch with weight 0, so both ranks run three forwards.
    assert shard(list("abcde"), 1, 2) == [(1, "b", 1.0), (3, "d", 1.0), (0, "a", 0.0)]
    for world in (1, 2, 3, 8):
        counted = sorted(i for r in range(world) for i, _, w in shard(list("abcde"), r, world) if w)
        assert counted == [0, 1, 2, 3, 4]
        assert len({len(shard(list("abcde"), r, world)) for r in range(world)}) == 1
    assert shard(None, 0, 2) == []


def _fake_ranks(monkeypatch, fsdp2, rank: int, world: int, gathered: dict):
    """Run as ``rank`` of ``world``. all_gather_object returns the other ranks' objects from ``gathered``
    once every rank has run, and this rank's own object in every slot before that."""
    monkeypatch.setattr(fsdp2, "_rank", lambda: rank)
    monkeypatch.setattr(fsdp2, "_world", lambda: world)

    def all_gather_object(out, obj):
        if isinstance(obj, int):  # the eval-list size check
            out[:] = [gathered.get(("size", r), obj) for r in range(world)]
            return
        gathered.setdefault(rank, obj)
        out[:] = [gathered.get(r, obj) for r in range(world)]

    monkeypatch.setattr(fsdp2.dist, "all_gather_object", all_gather_object)


def test_eval_result_does_not_depend_on_the_number_of_ranks(tmp_path: Path, monkeypatch):
    torch = pytest.importorskip("torch")
    from primus.backends.vision.trainers import fsdp2

    batches = [{"metrics": {"nvs_psnr": 10.0 + i}} if i % 2 else {} for i in range(5)]

    def run(rank, world, gathered, name):
        out = tmp_path / name
        trainer = _synthetic_trainer(out, batches, eval_steps=1)
        trainer.model = _random_loss_model()
        trainer._metrics_path = out / "metrics.jsonl"
        _fake_ranks(monkeypatch, fsdp2, rank, world, gathered)
        trainer._evaluate(trainer.model, torch.device("cpu"), False, 10)
        return _records(out)[-1] if (out / "metrics.jsonl").exists() else None

    single = run(0, 1, {}, "single")
    gathered: dict = {}
    for rank in range(3):  # every rank contributes its local sums
        run(rank, 3, gathered, f"first_{rank}")
    merged = run(0, 3, gathered, "merged")  # rank 0 again, now with every rank's sums
    # Each batch is seeded from its global index, so the random loss is the same whichever rank runs it.
    assert merged["eval_loss_all"] == pytest.approx(single["eval_loss_all"])
    # Novel-view keys are averaged over the batches that have them (2 of 5), on any rank count.
    assert merged["eval_nvs_psnr"] == pytest.approx(single["eval_nvs_psnr"]) == pytest.approx(12.0)
    assert merged["eval_batches_total"] == 5 and merged["eval_nonfinite_batches"] == 0


def test_eval_lists_of_different_sizes_are_rejected(tmp_path: Path, monkeypatch):
    pytest.importorskip("torch")
    from primus.backends.vision.trainers import fsdp2

    trainer = _synthetic_trainer(tmp_path, [{}, {}], eval_steps=1)
    _fake_ranks(monkeypatch, fsdp2, 0, 2, {("size", 1): 3})
    with pytest.raises(RuntimeError, match="same eval list"):
        trainer._eval_items()
    trainer = _synthetic_trainer(tmp_path, [{}, {}, {}], eval_steps=1)
    assert [index for index, _, weight in trainer._eval_items() if weight] == [0, 2]
    # Only this rank's share is kept.
    assert trainer.eval_dataset is None


@pytest.mark.parametrize(
    "setup",
    [
        lambda torch: None,
        lambda torch: torch.set_float32_matmul_precision("medium"),
        lambda torch: torch.backends.set_flags("tf32"),
    ],
    ids=["default", "legacy-medium", "new-api-tf32"],
)
def test_training_leaves_the_matmul_precision_as_it_found_it(tmp_path: Path, setup):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("train() changes TF32 only on CUDA")
    from primus.backends.vision.trainers import fsdp2

    matmul = torch.backends.cuda.matmul

    def settings():
        values = []
        for read in (
            lambda: matmul.allow_tf32,
            lambda: matmul.fp32_precision,
            torch.get_float32_matmul_precision,
        ):
            try:
                values.append(read())
            except RuntimeError as error:  # a mix of the legacy and new APIs
                values.append(str(error))
        return values

    found = fsdp2._matmul_precision()
    try:
        # Assigning torch.backends.fp32_precision raises once torch.testing._internal
        # has been imported in this worker; flags() and set_flags() still work.
        with torch.backends.flags(fp32_precision="none"):
            fsdp2._set_matmul_precision("highest", "none", "none")  # a fresh process
            setup(torch)
            before = settings()
            _synthetic_trainer(tmp_path, None, max_steps=1, allow_tf32=True).train()
            assert settings() == before
    finally:
        fsdp2._set_matmul_precision(*found)


def test_eval_without_data_is_switched_off(tmp_path: Path):
    pytest.importorskip("torch")
    trainer = _synthetic_trainer(tmp_path, None, eval_steps=2, max_steps=2)
    trainer.train()
    assert trainer.steps == 2
    text = (tmp_path / "metrics.jsonl").read_text()
    assert '"type": "eval"' not in text


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]


def test_training_stops_at_the_first_eval_that_meets_the_target(tmp_path: Path):
    torch = pytest.importorskip("torch")
    eval_batches = [{"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(1))}]
    trainer = _synthetic_trainer(
        tmp_path,
        eval_batches,
        eval_steps=1,
        eval_at_start=False,
        max_steps=4,
        target_metric="eval_loss_all",
        target_value=1.0e9,
        target_mode="min",
    )
    trainer.train()
    assert trainer.converged and trainer.steps == 1
    records = _records(tmp_path)
    assert [r["step"] for r in records if r["type"] == "eval"] == [1]
    stop = [r for r in records if r["type"] == "run_stop"]
    assert stop == [{"type": "run_stop", "status": "success", "step": 1, "samples": stop[0]["samples"]}]
    assert stop[0]["samples"] > 0


def test_a_run_that_never_meets_the_target_is_aborted(tmp_path: Path):
    torch = pytest.importorskip("torch")
    eval_batches = [{"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(1))}]
    trainer = _synthetic_trainer(
        tmp_path, eval_batches, eval_steps=2, max_steps=4, target_metric="eval_loss_all", target_value=-1.0e9
    )
    trainer.train()
    assert not trainer.converged and trainer.steps == 4
    assert [r["status"] for r in _records(tmp_path) if r["type"] == "run_stop"] == ["aborted"]


def test_target_without_value_is_rejected():
    with pytest.raises(ValueError, match="target_value"):
        _build({"model": {"name": "synthetic", "config": {}}, "training": {"target_metric": "eval_loss_all"}})
    with pytest.raises(ValueError, match="target_mode"):
        _build(
            {
                "model": {"name": "synthetic", "config": {}},
                "training": {"target_metric": "eval_loss_all", "target_value": 1.0, "target_mode": "lowest"},
            }
        )


def test_schedule_length_is_separate_from_max_steps(tmp_path: Path):
    torch = pytest.importorskip("torch")
    trainer = _synthetic_trainer(
        tmp_path, None, max_steps=2, lr_scheduler_type="cosine", lr_schedule_steps=100, eta_min_ratio=0.0
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    scheduler = trainer._scheduler(optimizer)
    for _ in range(2):
        optimizer.step()
        scheduler.step()
    # Two steps into a 100-step cosine, not the end of a 2-step one.
    expected = lr_factor(2, scheduler_type="cosine", warmup_steps=0, total_steps=100, eta_min_ratio=0.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)
    assert optimizer.param_groups[0]["lr"] > 0.99


def test_dynamic_sampler_draws_follow_the_seed():
    pytest.importorskip("torch")
    from primus.backends.vision.worldmirror.training.data.sampler.dynamic_sampler import (
        DynamicBatchSampler,
        DynamicDistributedSampler,
    )

    def draws(seed, epoch):
        sampler = DynamicDistributedSampler(list(range(200)), num_replicas=1, rank=0, shuffle=True, seed=seed)
        batches = DynamicBatchSampler(sampler, 2, 24, seed=seed, aspect_ratio_range=[0.5, 2.0])
        batches.set_epoch(epoch)
        return [(len(b), b[0][0], b[0][2][0]) for b in batches]

    assert draws(1, 0) == draws(1, 0)
    assert draws(1, 0) != draws(2, 0)
    assert draws(1, 0) != draws(1, 1)


@pytest.mark.parametrize("width,height", [(518, 392), (518, 518), (392, 518), (518, 294), (252, 518)])
def test_fixed_shape_gives_exactly_the_configured_resolution(width, height):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")  # the dataset module imports the WorldMirror cropping utilities
    from primus.backends.vision.data.worldmirror import _batch_sampler
    from primus.backends.vision.worldmirror.training.data.multiview_dataset import (
        compute_adjusted_resolution,
    )

    config = {"fixed_num_views": 8, "fixed_resolution": [width, height]}
    batches = _batch_sampler(list(range(60)), config, shuffle=True, seed=3, num_replicas=1, rank=0)
    for batch in batches:
        _, aspect, _, pixels = batch[0]
        assert compute_adjusted_resolution((518, 518), aspect, 14, pixels) == (width, height)


def test_fixed_shape_draws_the_same_view_count_every_step():
    pytest.importorskip("torch")
    from primus.backends.vision.data.worldmirror import _batch_sampler, samples_per_gpu

    config = {"fixed_num_views": 8, "fixed_resolution": [518, 392], "max_images_per_gpu": 24}
    assert samples_per_gpu(config) == 3
    batches = list(_batch_sampler(list(range(60)), config, shuffle=True, seed=3, num_replicas=1, rank=0))
    assert [len(batch) for batch in batches] == [3] * 20
    view_counts = {item[2][0] for batch in batches for item in batch}
    assert view_counts == {8}
    # The source/target split keeps the paper's rule, so stage 2 still has photos to render.
    sources = [batch[0][2][1] for batch in batches]
    assert min(sources) >= 4 and any(count < 8 for count in sources)


_FIXED = {"fixed_num_views": 8, "fixed_resolution": [518, 392], "max_images_per_gpu": 24}


@pytest.mark.parametrize(
    "world,gbs,accum",
    [
        (8, None, 1),
        (8, 16, 1),
        (8, 24, 1),
        (8, 48, 2),
        (16, 32, 1),
        (16, 48, 1),
        (32, 96, 1),
        (64, 64, 1),
        (64, 192, 1),
        (64, 384, 2),
    ],
)
def test_every_training_step_is_full_on_the_reference_gpu_counts(world, gbs, accum):
    pytest.importorskip("torch")
    from primus.backends.vision.data.worldmirror import (
        _batch_sampler,
        check_full_steps,
        global_batch_size,
        samples_per_epoch,
        samples_per_gpu,
    )

    config = dict(_FIXED, global_batch_size=gbs)
    epoch = samples_per_epoch(config)
    assert epoch == 384
    per_gpu = samples_per_gpu(config, world, accum)
    assert global_batch_size(config, world, accum) == (gbs or 3 * world)
    check_full_steps(epoch, per_gpu, world, accum, max_per_gpu=3)
    for rank in (0, world - 1):
        sampler = _batch_sampler(
            list(range(epoch)),
            config,
            shuffle=True,
            seed=3,
            num_replicas=world,
            rank=rank,
            batch_size=per_gpu,
        )
        sizes = [len(batch) for batch in sampler]
        assert sizes == [per_gpu] * (epoch // world // per_gpu)


def test_a_batch_that_does_not_divide_the_epoch_fails_at_startup():
    from primus.backends.vision.data.worldmirror import (
        check_full_steps,
        samples_per_gpu,
    )

    # 384 does not split evenly over 72 GPUs, so no batch size works there.
    with pytest.raises(ValueError, match="none does with 72 GPUs"):
        check_full_steps(384, samples_per_gpu(_FIXED, 72), 72)
    # The old 400-sample epoch on 8 GPUs: 50 samples per GPU is not a multiple of 3.
    with pytest.raises(ValueError, match=r"short or cross an epoch.*\[8, 16, 40, 80, 200, 400\]"):
        check_full_steps(400, 3, 8)
    # The suggestions only list batches that fit on a GPU (3 samples of 8 views).
    with pytest.raises(ValueError, match=r"8 GPUs x 1 accumulation steps: \[8, 16, 24\]\."):
        check_full_steps(400 - 16, 5, 8, max_per_gpu=3)
    # 24 GPUs x 3 = 72 does not divide 384; the message lists the batch sizes that do.
    with pytest.raises(ValueError, match=r"\[24, 48, 96, 192, 384\]"):
        check_full_steps(384, 3, 24)


def test_global_batch_size_is_validated():
    from primus.backends.vision.data.worldmirror import samples_per_gpu

    assert samples_per_gpu(_FIXED, 8) == 3
    assert samples_per_gpu(dict(_FIXED, global_batch_size=16), 8) == 2
    assert samples_per_gpu(dict(_FIXED, global_batch_size=48), 8, 2) == 3
    with pytest.raises(ValueError, match="max_images_per_gpu"):
        samples_per_gpu(dict(_FIXED, global_batch_size=48), 8, 1)  # 6 samples x 8 views = 48 images
    with pytest.raises(ValueError, match="not divisible"):
        samples_per_gpu(dict(_FIXED, global_batch_size=20), 8)
    with pytest.raises(ValueError, match="fixed input shape"):
        samples_per_gpu({"max_images_per_gpu": 24, "global_batch_size": 24}, 8)


def test_epoch_size_and_held_out_batches_do_not_follow_the_global_batch():
    pytest.importorskip("torch")
    from primus.backends.vision.data.worldmirror import (
        _batch_sampler,
        _train_expression,
    )

    assert _train_expression(dict(_FIXED, hypersim_dir="/train")).startswith("384 @ HyperSim_Multi(")
    assert _train_expression({"hypersim_dir": "/train"}).startswith("400 @ HyperSim_Multi(")
    assert _train_expression(dict(_FIXED, hypersim_dir="/t", samples_per_epoch=768)).startswith("768 @")
    # The held-out loader passes no batch_size, so its batches stay at 3 samples whatever the training batch.
    held_out = _batch_sampler(
        list(range(48)), dict(_FIXED, global_batch_size=16), shuffle=False, seed=1234, num_replicas=1, rank=0
    )
    assert [len(batch) for batch in held_out] == [3] * 16


def test_global_batch_settings_reach_the_dataset_config():
    args = _build(
        {
            "model": {"name": "worldmirror", "config": {}},
            "training": {"gradient_accumulation_steps": 2},
            "data": {"fixed_num_views": 8, "global_batch_size": 48, "samples_per_epoch": 384},
        }
    )
    config = args.dataset["config"]
    assert (config["global_batch_size"], config["samples_per_epoch"]) == (48, 384)
    assert config["gradient_accumulation_steps"] == 2


def test_fixed_shape_is_validated_and_off_by_default():
    from primus.backends.vision.data.worldmirror import fixed_shape, samples_per_gpu

    assert fixed_shape({}) is None
    assert fixed_shape({"fixed_num_views": 0}) is None
    assert samples_per_gpu({"max_images_per_gpu": 24}) is None
    assert fixed_shape({"fixed_num_views": "8"}) == (8, 518, 392)
    with pytest.raises(ValueError, match="patch"):
        fixed_shape({"fixed_num_views": 8, "fixed_resolution": [512, 392]})
    with pytest.raises(ValueError, match="max_images_per_gpu"):
        fixed_shape({"fixed_num_views": 32, "max_images_per_gpu": 24})
    args = _build(
        {
            "model": {"name": "worldmirror", "config": {}},
            "data": {"fixed_num_views": 8, "fixed_resolution": [518, 392]},
        }
    )
    assert args.dataset["config"]["fixed_num_views"] == 8
    assert args.dataset["config"]["fixed_resolution"] == [518, 392]
    assert "fixed_num_views" not in _build({"model": {"name": "worldmirror", "config": {}}}).dataset["config"]


def _module_constant(path: Path, name: str):
    import ast

    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not defined in {path}")


def _self_attributes(*paths: Path) -> set[str]:
    import ast

    names = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Attribute) and getattr(target.value, "id", None) == "self":
                        names.add(target.attr)
    return names


def test_worldmirror_new_module_names_exist_in_the_model():
    root = Path(__file__).resolve().parents[4] / "primus/backends/vision"
    models = root / "worldmirror/src/models/models"
    modules = _self_attributes(models / "worldmirror.py", models / "visual_transformer.py")
    names = _module_constant(root / "models/worldmirror.py", "_DEFAULT_NEW_PARAMS")
    assert names
    for name in names:
        assert name in modules, f"{name} is not a module of WorldMirror, so it would get the backbone rate"
    pretrained = _module_constant(root / "models/worldmirror.py", "_DEFAULT_PRETRAINED_PARAMS")
    assert [name.rsplit(".", 1)[-1] for name in pretrained] == ["patch_embed"]
    assert "patch_embed" in modules


def test_worldmirror_needs_an_explicit_starting_checkpoint():
    pytest.importorskip("torch")
    pytest.importorskip("lightning_utilities")
    from primus.backends.vision.models.worldmirror import WorldMirrorForTraining

    for pretrained in (None, "", "none", "null"):
        with pytest.raises(ValueError, match="pretrained"):
            WorldMirrorForTraining({"enable_gs": False, "pretrained": pretrained})


def test_mlperf_log_records_the_run(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mlperf_logging")
    from primus.backends.vision.trainers import mlperf_log

    log_file = tmp_path / "mlperf_result.log"
    eval_batches = [{"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(1))}]
    overrides = dict(
        eval_steps=1,
        eval_at_start=False,
        max_steps=3,
        target_metric="eval_loss_all",
        target_value=1.0e9,
        mlperf_logging=True,
        mlperf_log_file=str(log_file),
    )
    trainer = _synthetic_trainer(tmp_path, eval_batches, **overrides)
    mlperf_log.configure(trainer.args)
    try:
        trainer.train()
    finally:
        mlperf_log.configure({})
    events = [json.loads(line.split(":::MLLOG ", 1)[1]) for line in log_file.read_text().splitlines()]
    keys = [event["key"] for event in events]
    for key in (
        "run_start",
        "block_start",
        "block_stop",
        "eval_start",
        "eval_accuracy",
        "eval_stop",
        "run_stop",
    ):
        assert key in keys
    assert keys.index("run_start") < keys.index("eval_accuracy") < keys.index("run_stop")
    stop = next(event for event in events if event["key"] == "run_stop")
    assert stop["metadata"]["status"] == "success"


def test_mlperf_log_records_the_optimizer_groups_not_the_trainer_defaults(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("mlperf_logging")
    from primus.backends.vision.trainers import mlperf_log

    log_file = tmp_path / "mlperf_result.log"
    trainer = _synthetic_trainer(
        tmp_path,
        None,
        max_steps=1,
        learning_rate=1.0e-4,
        weight_decay=0.05,
        lr_scheduler_type="cosine",
        warmup_steps=4,
        mlperf_logging=True,
        mlperf_log_file=str(log_file),
    )
    params = list(trainer.model.parameters())
    # Like WorldMirror: every group sets its own rate and weight decay, so the trainer settings are unused.
    trainer.model.param_groups = lambda: [
        {"name": "backbone", "params": params[:1], "lr": 1.0e-4, "weight_decay": 0.1},
        {"name": "new", "params": params[1:], "lr": 2.0e-4, "weight_decay": 0.1},
    ]
    mlperf_log.configure(trainer.args)
    try:
        trainer.train()
    finally:
        mlperf_log.configure({})
    events = [json.loads(line.split(":::MLLOG ", 1)[1]) for line in log_file.read_text().splitlines()]
    value = {event["key"]: event["value"] for event in events}
    keys = [event["key"] for event in events]
    # The peak rates, not the warmup-scaled rates the scheduler sets before the first step.
    assert value["opt_base_learning_rate"] == pytest.approx(2.0e-4)
    assert value["opt_adamw_weight_decay"] == pytest.approx(0.1)
    groups = {group["name"]: group for group in value["opt_param_groups"]}
    assert groups["backbone"]["lr"] == pytest.approx(1.0e-4)
    assert groups["new"]["lr"] == pytest.approx(2.0e-4)
    assert groups["new"]["params"] == sum(param.numel() for param in params[1:])
    assert keys.index("opt_base_learning_rate") < keys.index("init_stop") < keys.index("run_start")
    assert keys.count("opt_base_learning_rate") == 1
    assert value["opt_name"] == "adamw"
    assert (value["opt_adamw_beta_1"], value["opt_adamw_beta_2"]) == (0.9, 0.95)
    assert value["opt_adamw_epsilon"] == pytest.approx(1.0e-8)


def test_cache_clear_is_logged_only_when_the_launcher_dropped_the_cache(monkeypatch):
    pytest.importorskip("torch")
    from primus.backends.vision.vision_pretrain_trainer import _cache_cleared

    monkeypatch.delenv("MLPERF_CACHE_CLEARED", raising=False)
    assert _cache_cleared() is False
    monkeypatch.setenv("MLPERF_CACHE_CLEARED", "0")
    assert _cache_cleared() is False
    monkeypatch.setenv("MLPERF_CACHE_CLEARED", "1")
    assert _cache_cleared() is True


def test_worldmirror_optimizer_groups_are_named_with_their_rates():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning_utilities")
    from types import SimpleNamespace

    from primus.backends.vision.models.worldmirror import WorldMirrorForTraining

    wm = torch.nn.Module()
    wm.patch_embed = torch.nn.Linear(2, 2)
    wm.frame_blocks = torch.nn.Linear(2, 2)
    wm.ray_embed = torch.nn.Linear(2, 2)
    fake = SimpleNamespace(
        wm=wm,
        _frozen=[],
        _new_names=["ray_embed"],
        _pretrained_names=["patch_embed"],
        _group_lrs={"pretrained": 2.0e-5, "backbone": 1.0e-4, "new": 2.0e-4},
    )
    groups = WorldMirrorForTraining.param_groups(fake)
    assert [(g["name"], g["lr"], g["weight_decay"], len(g["params"])) for g in groups] == [
        ("pretrained", 2.0e-5, 0.1, 2),
        ("backbone", 1.0e-4, 0.1, 2),
        ("new", 2.0e-4, 0.1, 2),
    ]


def test_the_baseline_eval_never_meets_the_target(tmp_path: Path):
    torch = pytest.importorskip("torch")
    eval_batches = [{"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(1))}]
    trainer = _synthetic_trainer(
        tmp_path,
        eval_batches,
        eval_steps=1,
        eval_at_start=True,
        max_steps=4,
        target_metric="eval_loss_all",
        target_value=1.0e9,
    )
    trainer.train()
    # The step-0 eval is logged but is not a quality check; the first eval after training stops the run.
    assert trainer.converged and trainer.steps == 1
    records = _records(tmp_path)
    assert [(r["step"], "target_reached" in r) for r in records if r["type"] == "eval"] == [
        (0, False),
        (1, True),
    ]
    assert [(r["status"], r["step"]) for r in records if r["type"] == "run_stop"] == [("success", 1)]


def test_a_target_metric_the_eval_does_not_produce_fails_at_the_first_eval(tmp_path: Path):
    torch = pytest.importorskip("torch")
    eval_batches = [{"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(1))}]
    trainer = _synthetic_trainer(
        tmp_path, eval_batches, eval_steps=2, max_steps=4, target_metric="geometry_score", target_value=1.0
    )
    with pytest.raises(RuntimeError, match="'geometry_score' is not an eval metric"):
        trainer.train()
    assert trainer.steps == 0  # the baseline eval caught it before any training


def test_an_eval_with_a_non_finite_batch_cannot_meet_the_target(tmp_path: Path):
    torch = pytest.importorskip("torch")

    class NanOnSecond(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, batch):
            return self.weight.sum() * (float("nan") if batch.get("bad") else 1.0)

    trainer = _synthetic_trainer(
        tmp_path, [{}, {"bad": True}], eval_steps=1, target_metric="eval_loss_all", target_value=1.0e9
    )
    trainer.model = NanOnSecond()
    trainer._metrics_path = tmp_path / "metrics.jsonl"
    trainer.steps = 1
    trainer._evaluate(trainer.model, torch.device("cpu"), False, 10)
    record = _records(tmp_path)[-1]
    assert record["eval_nonfinite_batches"] == 1 and record["eval_loss_all"] == pytest.approx(1.0)
    assert not trainer.converged and "target_reached" not in record


def test_eval_condition_flags_apply_to_every_eval_batch_and_are_cleared_after(tmp_path: Path):
    torch = pytest.importorskip("torch")

    class RecordsFlags(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.eval_condition_flags = None
            self.seen = []

        def forward(self, batch):
            self.seen.append(self.eval_condition_flags)
            return self.weight.sum()

    trainer = _synthetic_trainer(tmp_path, [{}, {}, {}], eval_steps=1, eval_condition_flags=[1, 0, 1])
    trainer.model = RecordsFlags()
    trainer._metrics_path = tmp_path / "metrics.jsonl"
    trainer._evaluate(trainer.model, torch.device("cpu"), False, 10)
    assert trainer.model.seen == [[1, 0, 1]] * 3
    assert trainer.model.eval_condition_flags is None  # training draws random flags again


def test_worldmirror_condition_flags_are_fixed_only_when_asked():
    pytest.importorskip("torch")
    pytest.importorskip("lightning_utilities")
    from types import SimpleNamespace

    from primus.backends.vision.models.worldmirror import WorldMirrorForTraining

    flags = WorldMirrorForTraining._condition_flags
    assert flags(SimpleNamespace(enable_cond=True, eval_condition_flags=[1, 0, 1])) == [1, 0, 1]
    assert flags(SimpleNamespace(enable_cond=False, eval_condition_flags=[1, 1, 1])) == [0, 0, 0]
    drawn = flags(SimpleNamespace(enable_cond=True, eval_condition_flags=None))
    assert len(drawn) == 3 and set(drawn) <= {0, 1}


def test_eval_condition_flags_are_validated():
    args = _build(
        {"model": {"name": "synthetic", "config": {}}, "training": {"eval_condition_flags": [1, 0, 1]}}
    )
    assert args.trainer["args"]["eval_condition_flags"] == [1, 0, 1]
    for bad in ([1, 0], [1, 2, 0], "101"):
        with pytest.raises(ValueError, match="eval_condition_flags"):
            _build({"model": {"name": "synthetic", "config": {}}, "training": {"eval_condition_flags": bad}})


def test_a_non_numeric_target_value_is_rejected_at_startup():
    with pytest.raises(ValueError, match="target_value must be a number"):
        _build(
            {
                "model": {"name": "synthetic", "config": {}},
                "training": {"target_metric": "eval_loss_all", "target_value": "0.5x"},
            }
        )
    args = _build(
        {
            "model": {"name": "synthetic", "config": {}},
            "training": {"target_metric": "eval_loss_all", "target_value": "0.5"},
        }
    )
    assert args.trainer["args"]["target_value"] == 0.5


def test_batch_settings_reject_negative_and_malformed_values():
    from primus.backends.vision.data.worldmirror import (
        fixed_shape,
        samples_per_epoch,
        samples_per_gpu,
    )

    with pytest.raises(ValueError, match="global_batch_size must be positive"):
        samples_per_gpu(dict(_FIXED, global_batch_size=-24), 8)
    with pytest.raises(ValueError, match="global_batch_size must be a whole number"):
        samples_per_gpu(dict(_FIXED, global_batch_size="24x"), 8)
    with pytest.raises(ValueError, match="samples_per_epoch must be positive"):
        samples_per_epoch(dict(_FIXED, samples_per_epoch=-5))
    with pytest.raises(ValueError, match=r"\[width, height\]"):
        fixed_shape(dict(_FIXED, fixed_resolution=[518, 392, 3]))
    # "0" (an empty or zero env substitution) means unset, like an empty value.
    assert samples_per_gpu(dict(_FIXED, global_batch_size="0"), 8) == 3
    assert samples_per_epoch(dict(_FIXED, samples_per_epoch="0")) == 384


def test_an_optimizer_step_never_crosses_an_epoch_with_gradient_accumulation():
    from primus.backends.vision.data.worldmirror import (
        check_full_steps,
        samples_per_gpu,
    )

    # 72 per optimizer step (3 per GPU x 8 GPUs x 3 accumulation steps) does not divide 384.
    per_gpu = samples_per_gpu(dict(_FIXED, global_batch_size=72), 8, 3)
    with pytest.raises(ValueError, match=r"8 GPUs x 3 accumulation steps: \[24, 48\]\."):
        check_full_steps(384, per_gpu, 8, 3, max_per_gpu=3)
    check_full_steps(384, samples_per_gpu(dict(_FIXED, global_batch_size=48), 8, 2), 8, 2, max_per_gpu=3)


def test_eval_total_batches_is_explicit_or_scales_with_the_ranks(monkeypatch):
    pytest.importorskip("torch")
    from primus.backends.vision.vision_pretrain_trainer import _eval_total_batches

    monkeypatch.setenv("WORLD_SIZE", "8")
    assert _eval_total_batches({"eval_total_batches": 16, "eval_batches": 5}) == 16
    assert _eval_total_batches({"eval_batches": 2}) == 16
    assert _eval_total_batches({}) == 16


def test_resume_restores_the_samples_the_schedule_and_convergence(tmp_path: Path):
    torch = pytest.importorskip("torch")
    trainer = _synthetic_trainer(
        tmp_path / "a", None, max_steps=3, lr_scheduler_type="cosine", lr_schedule_steps=10
    )
    trainer.train()
    saved = (
        trainer.steps,
        trainer.train_samples,
        trainer.scheduler.last_epoch,
        trainer.optimizer.param_groups[0]["lr"],
    )
    assert saved[1] > 0
    resumed = _synthetic_trainer(
        tmp_path / "b",
        None,
        max_steps=3,
        lr_scheduler_type="cosine",
        lr_schedule_steps=10,
        resume_from_checkpoint=str(tmp_path / "a" / "last.pt"),
    )
    resumed.train()  # already at max_steps, so it only reloads and finishes
    restored = (resumed.steps, resumed.train_samples, resumed.scheduler.last_epoch)
    assert restored == saved[:3]
    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(saved[3])
    checkpoint = torch.load(tmp_path / "a" / "last.pt", map_location="cpu")
    assert checkpoint["converged"] is False and checkpoint["scheduler"]["last_epoch"] == 3


def test_mlperf_logging_refuses_to_resume(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("mlperf_logging")
    from primus.backends.vision.trainers import mlperf_log

    trainer = _synthetic_trainer(
        tmp_path, None, max_steps=1, mlperf_logging=True, resume_from_checkpoint=str(tmp_path / "last.pt")
    )
    mlperf_log.configure(trainer.args)
    try:
        with pytest.raises(RuntimeError, match="resume_from_checkpoint"):
            trainer.train()
    finally:
        mlperf_log.configure({})


def test_mlperf_log_leaves_out_the_baseline_eval(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mlperf_logging")
    from primus.backends.vision.trainers import mlperf_log

    log_file = tmp_path / "mlperf_result.log"
    eval_batches = [{"images": torch.rand(1, 2, 3, 8, 8, generator=torch.Generator().manual_seed(1))}]
    trainer = _synthetic_trainer(
        tmp_path, eval_batches, eval_steps=2, max_steps=2, mlperf_logging=True, mlperf_log_file=str(log_file)
    )
    mlperf_log.configure(trainer.args)
    try:
        trainer.train()
    finally:
        mlperf_log.configure({})
    events = [json.loads(line.split(":::MLLOG ", 1)[1]) for line in log_file.read_text().splitlines()]
    evals = [event["metadata"]["step"] for event in events if event["key"] == "eval_start"]
    assert evals == [2]
    assert [r["step"] for r in _records(tmp_path) if r["type"] == "eval"] == [0, 2]


def test_mlperf_batch_events_come_from_the_dataset():
    from primus.backends.vision.registry import get_mlperf_batch_events

    assert get_mlperf_batch_events("synthetic") is None
    events = {key: value for key, value, _ in get_mlperf_batch_events("worldmirror")(dict(_FIXED), 8, 1)}
    assert events == {
        "global_batch_size": 24,
        "samples_per_epoch": 384,
        "views_per_sample": 8,
        "image_resolution": [518, 392],
    }


def test_the_epoch_sample_draw_follows_the_data_seed():
    pytest.importorskip("torch")
    from primus.backends.vision.worldmirror.training.data.base_dataset import (
        SampledDataset,
    )

    class Base:
        def __init__(self, seed):
            self.seed = seed

        def __len__(self):
            return 1000

    def draw(seed, epoch):
        sampled = SampledDataset(384, Base(seed))
        sampled.set_epoch(epoch)
        return list(sampled._indices)

    assert draw(1, 1) == draw(1, 1)
    assert draw(1, 1) != draw(2, 1)
    assert draw(1, 1) != draw(1, 2)
    assert draw(None, 1) == draw(None, 1)


def test_the_data_seed_defaults_to_the_run_seed(monkeypatch):
    monkeypatch.delenv("DATA_SEED", raising=False)
    config = _build({"model": {"name": "worldmirror", "config": {}}, "runtime": {"seed": 7}}).dataset[
        "config"
    ]
    assert config["seed"] == 7
    explicit = {"model": {"name": "worldmirror", "config": {}}, "runtime": {"seed": 7}, "data": {"seed": 3}}
    assert _build(explicit).dataset["config"]["seed"] == 3
    monkeypatch.setenv("DATA_SEED", "5")
    assert (
        "seed"
        not in _build({"model": {"name": "worldmirror", "config": {}}, "runtime": {"seed": 7}}).dataset[
            "config"
        ]
    )


def test_the_scorer_counts_only_a_met_target_as_complete(tmp_path: Path):
    import importlib.util

    path = Path(__file__).resolve().parents[4] / "examples/vision/benchmark/score_worldmirror.py"
    spec = importlib.util.spec_from_file_location("score_worldmirror", path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)

    log = tmp_path / "metrics.jsonl"
    rows = [
        {"type": "train", "step": 5, "loss_all": 1.0},
        {"type": "run_stop", "status": "success", "step": 5, "samples": 10},
        {"type": "train", "step": 4, "loss_all": 1.0},
        {"type": "run_stop", "status": "aborted", "step": 4, "samples": 8},
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    train, ev, stop = scorer.load(str(log))
    # The latest run_stop in the file wins, even though an older one has a higher step.
    assert stop["status"] == "aborted"
    assert scorer.stage_checks(train, ev, 4, stop)["complete"] is False
    assert scorer.stage_checks(train, ev, 4, None)["complete"] is True


def test_aiter_attention_patches_only_the_model_module(monkeypatch):
    torch = pytest.importorskip("torch")
    import types

    from primus.backends.vision.attention import install_aiter_attention

    monkeypatch.setenv("VISION_ATTN_BACKEND", "aiter")
    shared = torch.nn.functional.scaled_dot_product_attention
    module = types.ModuleType("fake_attention")
    module.F = torch.nn.functional
    install_aiter_attention(module)
    # Other code in the process (diffusers, for one) calls SDPA by keyword; it must still get PyTorch's.
    assert torch.nn.functional.scaled_dot_product_attention is shared
    assert module.F.scaled_dot_product_attention is not shared
    assert module.F.softmax is torch.nn.functional.softmax
    q = torch.rand(1, 2, 4, 8)
    expected = shared(query=q, key=q, value=q)
    assert torch.allclose(module.F.scaled_dot_product_attention(q, q, q), expected, atol=1e-2)


def test_mapanything_preset_uses_its_learning_rate_and_dataset():
    args = _build(
        {
            "model": {"name": "mapanything", "config": {"pretrained": "random"}},
            "data": {
                "root_data_dir": "/data/blendedmvs",
                "metadata_dir": "/data/metadata",
                "max_images_per_gpu": 36,
                "num_views": 4,
            },
        }
    )
    assert args.model["name"] == "mapanything"
    assert args.dataset["name"] == "mapanything"
    assert args.trainer["name"] == "fsdp2"
    assert args.trainer["args"]["learning_rate"] == 1.0e-4
    assert args.dataset["config"]["root_data_dir"] == "/data/blendedmvs"
    assert args.dataset["config"]["metadata_dir"] == "/data/metadata"
    assert args.dataset["config"]["max_images_per_gpu"] == 36
    assert args.dataset["config"]["num_views"] == 4


def test_mapanything_data_expression_and_mlperf_events():
    from primus.backends.vision.data.mapanything import (
        _eval_expression,
        _train_expression,
        mlperf_batch_events,
    )

    cfg = {
        "root_data_dir": "/data/blendedmvs",
        "val_root_data_dir": "/data/blendedmvs_val",
        "metadata_dir": "/data/meta",
        "dataset_class": "BlendedMVSWAI",
        "max_images_per_gpu": 48,
        "num_views": 4,
        "samples_per_epoch": 1000,
    }
    train_expr = _train_expression(cfg)
    assert train_expr.startswith("1000 @ BlendedMVSWAI(")
    assert "split='train'" in train_expr
    assert "ROOT='/data/blendedmvs'" in train_expr
    val_expr = _eval_expression(cfg)
    assert val_expr is not None and "split='val'" in val_expr
    events = mlperf_batch_events(cfg, world=8, accum=2)
    assert events == [("global_batch_size", 48 * 8 * 2, {"unit": "images", "kind": "max_per_step"})]


def test_mapanything_wrapper_forward_eval_and_param_groups(monkeypatch):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from primus.backends.vision.models import mapanything as ma_mod

    class _DummyMapAnything(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.head = nn.Linear(4, 4)

        def forward(self, views):
            return [{"pred": self.head(self.encoder(v["img"].mean(dim=(2, 3))))} for v in views]

    def _dummy_criterion(scale):
        def _fn(views, preds):
            total = sum((p["pred"] ** 2).mean() for p in preds) * scale
            return total, {"part": float(scale)}

        return _fn

    monkeypatch.setattr(ma_mod, "_build_mapanything_instance", lambda cfg: _DummyMapAnything())
    monkeypatch.setattr(
        ma_mod,
        "_build_criterion",
        lambda expr: _dummy_criterion(1.0 if expr == "train" else 3.0),
    )

    wrapper = ma_mod.MapAnythingForTraining(
        {
            "train_criterion": "train",
            "eval_criterion": "eval",
            "base_lr": 1.0e-4,
            "weight_decay": 0.05,
            "submodule_configs": {"encoder": {"lr": 5.0e-6, "weight_decay": 0.05}},
        }
    )
    groups = wrapper.param_groups()
    # encoder (decay + no_decay) and default head (decay + no_decay) -> 4 groups
    assert len(groups) == 4
    lrs = {g["lr"] for g in groups}
    wds = {g["weight_decay"] for g in groups}
    assert lrs == {5.0e-6, 1.0e-4}
    assert wds == {0.0, 0.05}

    # 4 views -> view-count scaling multiplies loss by 2/4 = 0.5
    batch = [{"img": torch.ones(2, 4, 2, 2), "data_norm_type": ["dinov2"]} for _ in range(4)]
    loss_train = wrapper(batch)
    assert wrapper.last_metrics["num_images"] == 8.0
    assert wrapper.last_metrics["part"] == 1.0

    wrapper.eval_mode = True
    loss_eval = wrapper(batch)
    assert wrapper.last_metrics["part"] == 3.0
    assert torch.isclose(loss_eval, loss_train * 3.0)
    assert set(wrapper.export_state_dict().keys()) == {
        "encoder.weight",
        "encoder.bias",
        "head.weight",
        "head.bias",
    }
