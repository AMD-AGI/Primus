###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""CPU dry run of ``DiffusersTrainer.setup()`` for every diffusers MLPerf recipe of ``examples/mlperf/flux1``: one run per node
config ``config_<GPU>_<n>x8x32_diffusers_<recipe>.sh``. The config is sourced by bash as a launch does, its exports resolve the
``${VAR:default}`` values of the recipe YAML, and the setup stages run up to the parallel mesh: config load, the argument builder,
every key declared by a component, the public keys, the performance policy, the run options, the sharding rules, the callbacks'
setup checks (MLPerf mode and its precision disclosure) and the compile options against this torch's Inductor config. No GPU, no
model, no data and no process group are involved.

Not covered, because it needs a GPU: the signature probe of Primus-Turbo's ``main_grad`` ops (``flat_wgrad.check_turbo`` imports a
module that initializes CUDA; the probe itself is tested with a fake Turbo in ``distributed/test_flat_fused_wgrad.py``).
The recipes have not run on a GPU.

A recipe added later is picked up by the glob, with its own node configs: the harness is shared.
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
NODE_CONFIG = re.compile(r"config_[A-Za-z0-9]+_(\d+)x(\d+)x(\d+)_diffusers_([A-Za-z0-9]+)\.sh$")
CONFIGS = sorted(p for p in FLUX1.glob("config_*_diffusers_*.sh") if NODE_CONFIG.search(p.name))


def _exports(script, **given):
    """The variables ``script`` exports, as a launch sees them: bash sources it with nothing but ``PATH`` set (and the
    variables the caller passes, as a launcher's environment would)."""
    env = {"PATH": os.environ["PATH"], **given}
    cmd = f'set -a; . "{script}" >/dev/null 2>&1 || exit 7; env -0'
    run = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, check=True)
    pairs = (item.split("=", 1) for item in run.stdout.decode().split("\0") if "=" in item)
    return {k: v for k, v in pairs if k not in {"PATH", "PWD", "SHLVL", "_", "OLDPWD"}}


def _recipe_yaml(env):
    """The config points EXP at the recipe YAML next to it (the launcher mounts the directory at /workspace/code)."""
    return Path(env["EXP"]).name


def test_the_recipe_configs_are_found():
    assert len(CONFIGS) >= 2 and {NODE_CONFIG.search(p.name).group(1) for p in CONFIGS} >= {"1", "4"}


def test_the_one_node_config_takes_the_batch_values_of_the_environment():
    """As the native 1-node config does: ``LOCAL_BATCH_SIZE`` and ``GRADIENT_ACCUMULATION_STEPS`` keep the value the
    launcher gives and default to the submission's; the global batch it exports follows them."""
    script = next(p for p in CONFIGS if NODE_CONFIG.search(p.name).group(1, 4) == ("1", "a6w6"))
    default = _exports(script)
    assert (
        default["LOCAL_BATCH_SIZE"],
        default["GRADIENT_ACCUMULATION_STEPS"],
        default["GLOBAL_BATCH_SIZE"],
    ) == ("32", "1", "256")
    given = _exports(script, LOCAL_BATCH_SIZE="16", GRADIENT_ACCUMULATION_STEPS="4")
    assert (given["LOCAL_BATCH_SIZE"], given["GRADIENT_ACCUMULATION_STEPS"]) == ("16", "4")
    assert given["EVAL_BATCH_SIZE"] == "16"
    assert int(given["GLOBAL_BATCH_SIZE"]) == 16 * 4 * int(given["NNODES"]) * int(given["GPUS_PER_NODE"])


@pytest.mark.parametrize("script", CONFIGS, ids=lambda p: p.stem)
def test_setup_accepts_every_node_config_of_the_diffusers_recipes(
    script, monkeypatch, tmp_path, fresh_options
):
    nodes, gpus, local_batch, recipe = NODE_CONFIG.search(script.name).groups()
    env = _exports(script)
    assert env["NNODES"] == nodes and env["GPUS_PER_NODE"] == gpus and env["LOCAL_BATCH_SIZE"] == local_batch
    env.update(MLLOG_OUTPUT_FILE=str(tmp_path / "mllog.out"), PRIMUS_WORKSPACE=str(tmp_path / "ws"))
    world = int(nodes) * int(gpus)
    # the log check runs on every rank and reads no rank: RANK=1 here must not change what setup says
    for key, value in {**env, "WORLD_SIZE": str(world), "RANK": "1"}.items():
        monkeypatch.setenv(key, value)

    from primus.backends.diffusion.diffusers import components, models, options
    from primus.backends.diffusion.diffusers.args import (
        DiffusersArgBuilder,
        validate_public_keys,
    )
    from primus.backends.diffusion.diffusers.distributed import flat_wgrad
    from primus.backends.diffusion.diffusers.mlperf import logging as mllog
    from primus.backends.diffusion.diffusers.mlperf.config import MlperfConfig
    from primus.backends.diffusion.diffusers.protocols import extension_points
    from primus.backends.diffusion.diffusers.quantization.precision import Precision
    from primus.backends.diffusion.diffusers.trainer import trainer as trainer_mod
    from primus.core.config.primus_config import get_module_config, load_primus_config
    from primus.core.utils.yaml_utils import nested_namespace_to_dict

    monkeypatch.setattr(flat_wgrad, "check_turbo", lambda: None)  # needs CUDA: see the module docstring

    # the ${VAR:default} values of the YAML resolve from the environment set above
    cfg = load_primus_config(script.parent / _recipe_yaml(env))
    module = get_module_config(cfg, "pre_trainer")
    builder = DiffusersArgBuilder()
    builder.update(nested_namespace_to_dict(module.params))
    args = builder.finalize()
    assert args.model["impl"] == "diffusers" and args.stage == "pretrain"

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
    )  # the callbacks' setup checks: MLPerf mode, the precision schedule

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
    if recipe == "a6w6":  # this recipe is the zero1_flat one; another recipe's configs set their own sharding
        assert options.get("primus_diffusion_parallel.sharding") == "zero1_flat"
