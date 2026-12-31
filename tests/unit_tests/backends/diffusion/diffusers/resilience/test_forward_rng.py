###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Forward-time randomness (LoRA dropout draws from the process-wide generator) across a checkpoint: the ``rng``
provider holds the process-wide state next to the loop's noise generator, so a resumed run continues the dropout stream
instead of starting it over (CPU, tiny Wan)."""

import hashlib

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
)
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def make_batch(i):
    x0, _, cond = tm.wan_batch(seed=i % 4)
    return {"latents": x0, "conditioning": cond}


def run(steps, out=None, save_steps=0, resume=False, process_seed=0):
    """One process: the generators start from ``process_seed`` (what a fresh process has), the LoRA adapters are built,
    the loop runs; returns the dropout masks of each step (one hash per dropout call)."""
    torch.manual_seed(process_seed)
    ext = ExtensionPoints()
    eng = DiffusersEngine(
        tm.tiny_wan(0), EngineConfig(lr=3e-3, lora=LoraConfig(rank=4, dropout=0.5)), extension_points=ext
    )
    eng.initialize()
    torch.manual_seed(1234)  # what the trainer does after the build: the same stream on every start
    masks = []
    dropouts = [m for m in eng.module.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    assert dropouts
    for m in dropouts:
        m.register_forward_hook(
            lambda mod, inp, outp: masks.append(hashlib.md5((outp == 0).numpy().tobytes()).hexdigest())
        )
    loop = TrainerLoop(
        eng,
        FlowMatchingObjective(),
        CallableSource(make_batch),
        steps=steps,
        save_steps=save_steps,
        output_dir=out,
        seed=7,
        extension_points=ext,
    )
    loop.run(resume=resume)
    n = len(dropouts)
    return [masks[i : i + n] for i in range(0, len(masks), n)]


def test_a_resumed_run_continues_the_dropout_stream(tmp_path):
    full = run(4)
    run(2, out=str(tmp_path), save_steps=2)  # killed after step 2
    resumed = run(4, out=str(tmp_path), resume=True)
    assert len(full) == 4 and len(resumed) == 2
    assert resumed == full[2:4]  # steps 3 and 4 draw what an uninterrupted run drew there
    assert resumed != full[0:2]  # not the stream started over


def test_the_rng_provider_round_trips_the_process_wide_generator():
    from primus.backends.diffusion.diffusers.trainer.loop import _RngState

    provider = _RngState(torch.Generator().manual_seed(3))
    torch.manual_seed(5)
    state = provider.state_dict()
    expected = torch.rand(3)
    torch.manual_seed(99)
    provider.load_state_dict(state)
    assert torch.equal(torch.rand(3), expected)
    old = {"generator": state["generator"]}  # a checkpoint from before the process-wide state was kept
    torch.manual_seed(11)
    marker = torch.get_rng_state()
    provider.load_state_dict(old)
    assert torch.equal(torch.get_rng_state(), marker)  # left as it is
