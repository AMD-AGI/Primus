###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""End-to-end smokes of the diffusers path: the configs of ``examples/diffusion/configs/smoke/`` (tiny random-init
Wan, Flux and Qwen-Image, 1 GPU, 20 steps on a fixed synthetic batch) run through ``DiffusersTrainer`` with real
checkpoints, and the generation CLI on the stock Wan2.1-T2V-1.3B-Diffusers directory.

Per model: (1) the loss falls (mean of the last 5 steps below the mean of the first 5), (2) a run that stops at step 10
and is resumed to step 20 reproduces the losses of an uninterrupted 20-step run (exactly on CPU; within 2 % relative on a
GPU, where bf16 kernels are not bit-reproducible).

The ``gpu`` tests run on a gfx950 machine; ``test_smoke_cpu`` runs the same body on a machine without a GPU, so the
logic is checked where the unit tests run. The generation smoke is skipped when the stock directory is not mounted.
"""

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from ..hardware import require_gpus, require_peft  # noqa: E402
from . import smoke_support as sm  # noqa: E402

#: Mount points tried for the stock Wan 2.1 1.3B diffusers directory (a data volume of the CI / GPU node).
WAN_STOCK_DIRS = (
    Path("/data/models/Wan2.1-T2V-1.3B-Diffusers"),
    Path("/data/Wan2.1-T2V-1.3B-Diffusers"),
)


def check_smoke(kind: str, tmp_path: Path, rel: float) -> None:
    require_peft()
    straight = sm.run_smoke(kind, tmp_path / "straight", sm.STEPS)
    assert sorted(straight) == list(range(1, sm.STEPS + 1))
    assert all(v == v and abs(v) < 1e6 for v in straight.values()), straight  # finite
    first, last = sm.first_last_means(straight)
    assert last < first, f"{kind}: the loss did not fall (first 5 steps {first:.4f}, last 5 {last:.4f})"

    stopped = sm.run_smoke(kind, tmp_path / "resumed", sm.SAVE_AT)  # saves step_10, then "dies"
    assert sorted(stopped) == list(range(1, sm.SAVE_AT + 1))
    resumed = sm.run_smoke(kind, tmp_path / "resumed", sm.STEPS)  # picks step_10 up
    assert sorted(resumed) == list(
        range(sm.SAVE_AT + 1, sm.STEPS + 1)
    ), "the resumed run must start at step 11"
    for step, loss in resumed.items():
        assert loss == pytest.approx(
            straight[step], rel=rel, abs=1e-6
        ), f"{kind}: resume differs at step {step}"


@pytest.mark.gpu
@pytest.mark.parametrize("kind", sm.KINDS)
def test_smoke_gpu(kind, tmp_path):
    require_gpus(1)
    check_smoke(kind, tmp_path, rel=2e-2)


@pytest.mark.skipif(torch.cuda.is_available(), reason="the GPU variant runs this on a machine with a GPU")
@pytest.mark.parametrize("kind", sm.KINDS)
def test_smoke_cpu(kind, tmp_path):
    check_smoke(kind, tmp_path, rel=1e-6)


@pytest.mark.gpu
def test_generate_cli_on_the_stock_wan_directory(tmp_path):
    require_gpus(1)
    stock = next((d for d in WAN_STOCK_DIRS if (d / "model_index.json").exists()), None)
    if stock is None:
        pytest.skip(
            f"stock Wan2.1-T2V-1.3B-Diffusers is not mounted (tried {[str(d) for d in WAN_STOCK_DIRS]})"
        )
    out = tmp_path / "gen"
    cmd = [
        sys.executable, "-m", "primus.backends.diffusion.diffusers.generate",
        "--config", str(sm.CONFIGS / "generate" / "wan2.1_t2v_1.3b-generate-smoke.yaml"),
        "--set", f"model_path={stock}", "--set", f"pipeline_path={stock}", "--set", f"output_dir={out}",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=sm.ROOT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    frames = sorted((out / "sample_0000").glob("frame_*.png"))
    assert len(frames) == 9, proc.stdout[-500:]
    assert (out / "sample_0000_latents.pt").exists()
    latents = torch.load(out / "sample_0000_latents.pt", map_location="cpu")
    assert torch.isfinite(latents.float()).all()


def test_generate_smoke_config_builds(tmp_path, fresh_options_for_generate):
    """The contact config parses into a valid ``GenerateConfig`` once its two placeholder paths are given (CPU)."""
    from primus.backends.diffusion.diffusers.generate import cli

    args = cli.parse_args(
        [
            "--config", str(sm.CONFIGS / "generate" / "wan2.1_t2v_1.3b-generate-smoke.yaml"),
            "--set", "model_path=/m", "--set", "pipeline_path=/m", "--set", f"output_dir={tmp_path}",
        ]
    )  # fmt: skip
    cfg = cli.build_config(args)
    assert (cfg.model, cfg.subfolder, cfg.frames, cfg.num_steps, cfg.height) == (
        "wan",
        "transformer",
        9,
        4,
        256,
    )
    assert cfg.prompts and cfg.save_latents


@pytest.fixture
def fresh_options_for_generate():
    from primus.backends.diffusion.diffusers import options

    options.reset_for_tests()
    yield
    options.reset_for_tests()
