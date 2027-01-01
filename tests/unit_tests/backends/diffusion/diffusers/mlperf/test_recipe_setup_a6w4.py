###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""CPU dry run of ``DiffusersTrainer.setup()`` for the A6W4 MLPerf recipe of ``examples/mlperf/flux1``: one run per node config
``config_<GPU>_<n>x8x32_diffusers_a6w4.sh``. The config is sourced by bash as a launch does, its exports resolve the
``${VAR:default}`` values of the recipe YAML, and the setup stages run up to the parallel mesh: config load, the argument builder,
every key declared by a component, the public keys, the performance policy, the run options, the sharding rules, the callbacks'
setup checks (MLPerf mode, the FP8 forward switch: only FSDP2, the copy-engine gather with the FP8 payloads) and the compile
options against this torch's Inductor config. No GPU, no model, no data and no process group are involved.

Not covered, because it needs a GPU: the signature probe of Primus-Turbo's A6W4 fused ops (they are checked at model build) and
the copy-engine gather itself (``rccl_sdma`` with the FP8 payloads is accepted by the setup checks and has not run on a GPU). The
recipe has not run on a GPU.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[6]
FLUX1 = ROOT / "examples" / "mlperf" / "flux1"
NODE_CONFIG = re.compile(r"config_[A-Za-z0-9]+_(\d+)x(\d+)x(\d+)_diffusers_a6w4\.sh$")
CONFIGS = sorted(p for p in FLUX1.glob("config_*_diffusers_a6w4.sh") if NODE_CONFIG.search(p.name))


def _exports(script, **given):
    """The variables ``script`` exports, as a launch sees them: bash sources it with nothing but ``PATH`` set (and the
    variables the caller passes, as a launcher's environment would)."""
    env = {"PATH": os.environ["PATH"], **given}
    cmd = f'set -a; . "{script}" >/dev/null 2>&1 || exit 7; env -0'
    run = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, check=True)
    pairs = (item.split("=", 1) for item in run.stdout.decode().split("\0") if "=" in item)
    return {k: v for k, v in pairs if k not in {"PATH", "PWD", "SHLVL", "_", "OLDPWD"}}


def test_the_a6w4_node_configs_are_found():
    assert {NODE_CONFIG.search(p.name).group(1) for p in CONFIGS} == {"1", "4", "8"}


def test_the_one_node_config_takes_the_batch_values_of_the_environment():
    """As the native 1-node config does: ``LOCAL_BATCH_SIZE`` and ``GRADIENT_ACCUMULATION_STEPS`` keep the value the launcher
    gives and default to the submission's; the global batch it exports follows them."""
    script = next(p for p in CONFIGS if NODE_CONFIG.search(p.name).group(1) == "1")
    default = _exports(script)
    assert (
        default["LOCAL_BATCH_SIZE"],
        default["GRADIENT_ACCUMULATION_STEPS"],
        default["GLOBAL_BATCH_SIZE"],
    ) == ("32", "2", "512")
    given = _exports(script, LOCAL_BATCH_SIZE="16", GRADIENT_ACCUMULATION_STEPS="4")
    assert (given["LOCAL_BATCH_SIZE"], given["GRADIENT_ACCUMULATION_STEPS"]) == ("16", "4")
    assert given["EVAL_BATCH_SIZE"] == "16"
    assert int(given["GLOBAL_BATCH_SIZE"]) == 16 * 4 * int(given["NNODES"]) * int(given["GPUS_PER_NODE"])


def _load_recipe(script, monkeypatch, tmp_path):
    """Source the node config as a launch does, resolve the recipe YAML with its exports and build the trainer's arguments:
    ``(env, world, args)``; the ``primus_diffusion_*`` sections are loaded into ``options`` once the argument builder has run.
    """
    nodes, gpus, local_batch = NODE_CONFIG.search(script.name).groups()
    env = _exports(script)
    assert env["NNODES"] == nodes and env["GPUS_PER_NODE"] == gpus and env["LOCAL_BATCH_SIZE"] == local_batch
    env.update(MLLOG_OUTPUT_FILE=str(tmp_path / "mllog.out"), PRIMUS_WORKSPACE=str(tmp_path / "ws"))
    world = int(nodes) * int(gpus)
    # the log check runs on every rank and reads no rank: RANK=1 here must not change what setup says
    for key, value in {**env, "WORLD_SIZE": str(world), "RANK": "1"}.items():
        monkeypatch.setenv(key, value)

    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.core.config.primus_config import get_module_config, load_primus_config
    from primus.core.utils.yaml_utils import nested_namespace_to_dict

    # the ${VAR:default} values of the YAML resolve from the environment set above
    cfg = load_primus_config(
        script.parent / Path(env["EXP"]).name
    )  # EXP: the YAML next to the config, mounted at /workspace/code
    module = get_module_config(cfg, "pre_trainer")
    builder = DiffusersArgBuilder()
    builder.update(nested_namespace_to_dict(module.params))
    args = builder.finalize()
    assert args.model["impl"] == "diffusers" and args.stage == "pretrain"
    return env, world, args


@pytest.mark.parametrize("script", CONFIGS, ids=lambda p: p.stem)
def test_setup_accepts_every_node_config_of_the_a6w4_recipe(script, monkeypatch, tmp_path, fresh_options):
    env, world, args = _load_recipe(script, monkeypatch, tmp_path)

    from primus.backends.diffusion.diffusers import components, models, options
    from primus.backends.diffusion.diffusers.args import validate_public_keys
    from primus.backends.diffusion.diffusers.mlperf import logging as mllog
    from primus.backends.diffusion.diffusers.mlperf.config import MlperfConfig
    from primus.backends.diffusion.diffusers.protocols import extension_points
    from primus.backends.diffusion.diffusers.quantization.precision import Precision
    from primus.backends.diffusion.diffusers.trainer import trainer as trainer_mod

    models.load_all()
    components.load_all()
    assert options.undeclared() == []  # every key of the recipe is declared by a component
    options.validate()
    validate_public_keys(args.sections)

    trainer = object.__new__(trainer_mod.DiffusersTrainer)
    trainer.backend_args = args
    trainer.objective_name = trainer_mod.resolve_objective_name(
        args.stage, args.sections["data"].get("source", "unset")
    )
    trainer.perf = trainer._resolve_perf_policy(args)
    trainer._validate_run_options(args)
    trainer._validate_sharding(args)
    # the recipe's log already holds a line, as the second trial of a launcher that runs every trial into one file
    # sees it: without ``log_exists: append`` in the recipe the setup refuses it (every rank checks)
    log = Path(env["MLLOG_OUTPUT_FILE"])
    assert MlperfConfig.from_options().output_file == str(log)
    log.write_text('{"key": "submission_benchmark"}\n')
    extension_points.validate_setup(
        trainer
    )  # the callbacks' setup checks: MLPerf mode, the FP8 forward switch

    # the MLPerf precision disclosure accounts for every loaded option and derives the recipe's lowest precisions
    loaded = options.loaded_sections()
    assert all(not set(loaded.get(sec) or {}) - known for sec, known in mllog.UNDERSTOOD_KEYS.items())
    precision = Precision.from_options()
    assert mllog.derived_precisions(precision.linear, "bfloat16", True, "float32", precision.mxfp6_backward)

    import torch._inductor.config as inductor_config

    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    compile_cfg = CompileConfig.from_options()
    assert [k for k, _ in compile_cfg.options if not hasattr(inductor_config, k)] == []

    # the values the node config sets are the ones the run gets
    training, optimizer = args.sections["training"], args.sections["optimizer"]
    local = int(options.get("primus_diffusion_data.batch_size"))
    accumulation = int(training["gradient_accumulation_steps"])
    assert local * world * accumulation == int(env["GLOBAL_BATCH_SIZE"])
    assert float(optimizer["lr"]) == float(env["LR"]) and int(training["steps"]) == int(env["MAX_STEPS"])
    assert int(args.sections["lr_scheduler"]["warmup_steps"]) == int(env["WARMUP_STEPS"])

    # FSDP2 (HSDP from DP_REPLICATE) with the copy-engine gather; the FP8 switch step is the one the node config sets
    assert options.get("primus_diffusion_parallel.sharding") == "zero3"
    assert options.get("primus_diffusion_parallel.all_gather_backend") == "rccl_sdma"
    assert precision.fprop_switch_step == int(env.get("FLUX_FPROP_SWITCH_STEP") or 0)
    assert precision.a6w4_fp8_switch is (precision.fprop_switch_step > 0)


@pytest.mark.parametrize("script", CONFIGS, ids=lambda p: p.stem)
def test_the_recipe_leaves_the_one_pass_key_at_its_default_and_its_gather_builds_with_or_without_the_records(
    script, monkeypatch, tmp_path, fresh_options
):
    """The recipe does not set ``mxfp6_prequant_gather_one_pass_copy_out``: an explicit ``true`` is refused on a torch that cannot install the one-pass
    copy-out (2.15), so the default is what lets the recipe build there. Without the ``AllGatherInput`` records and without a route the gather falls back
    to flat bf16 payloads (no refusal); with the records and a route it takes the one-pass copy-out. The fake Turbo and both torch states stand in for
    the two images, so the test says the same on any torch."""
    _load_recipe(script, monkeypatch, tmp_path)

    from primus.backends.diffusion.diffusers import components, models, options
    from primus.backends.diffusion.diffusers.distributed import (
        mx6_prequant_gather as gather,
    )
    from primus.backends.diffusion.diffusers.distributed import (
        mx6_prequant_shard as shard,
    )
    from primus.backends.diffusion.diffusers.quantization.precision import Precision
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
        fake_mxfp6_a6w4_prequant as fake4,
    )

    models.load_all()
    components.load_all()
    assert Precision.from_options().mxfp6_prequant_gather_one_pass_copy_out is True
    assert gather.one_pass_from_options() is True
    assert not options.explicit(gather.ONE_PASS_KEY)  # left at the default: only a set key can be refused

    monkeypatch.setattr(
        shard, "AllGatherInput", None
    )  # a torch 2.14 / 2.15: no records, no route for the function
    no_route = fake4.fake_ops(route="none")
    assert gather.resolve_one_pass_copy_out(no_route) is False  # falls back, does not raise
    assert (
        shard.a6w4_flat_payloads(no_route) is True
    )  # flat bf16 payloads, shards of 32 rows, torch's own copy-out

    monkeypatch.setattr(
        shard, "AllGatherInput", type("Record", (), {})
    )  # a torch 2.16: the records, and a route
    assert gather.resolve_one_pass_copy_out(fake4.fake_ops()) is True
    assert shard.a6w4_flat_payloads(fake4.fake_ops()) is False
