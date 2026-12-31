###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A keep key with LoRA under ``primus_diffusion_compile`` (CPU): the Inductor options that keep a kept output intact reach
``torch.compile``. The gradients themselves are checked by ``test_kept_output_lora_compile_gpu.py``; this file checks the
option logic, which needs no compiler: when the options are added, that a caller's value wins, which cases leave the arguments
alone, the refusal of a compile mode, and that the compile hook and the trainer's setup call it."""

import types

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.distributed import selective_ac  # noqa: E402

SEC = "primus_diffusion_parallel"
KEEP_KEYS = [key.split(".", 1)[1] for key in selective_ac.KEPT_OUTPUT_KEYS]
FIXED = {"inplace_buffers": False, "allow_buffer_reuse": False}


def load(keep=None, lora=4, compile_cfg=None):
    sections = {SEC: {"activation_checkpointing": True}}
    if keep:
        sections[SEC][keep] = True
    if lora:
        sections["primus_diffusion_lora"] = {"rank": lora}
    sections["primus_diffusion_compile"] = {"enable": True, **(compile_cfg or {})}
    options.load(sections)


def kwargs(**cfg):
    return CompileConfig(enable=True, **cfg).compile_kwargs()


@pytest.mark.parametrize("keep", KEEP_KEYS)
def test_a_keep_key_with_lora_turns_off_buffer_reuse_and_in_place_buffers(fresh_options, keep):
    load(keep)
    base = kwargs()
    got = selective_ac.kept_output_compile_kwargs(base)
    assert got["options"] == FIXED
    assert {k: v for k, v in got.items() if k != "options"} == base  # nothing else changes
    assert "options" not in base  # the input is not modified


@pytest.mark.parametrize(
    "case",
    ["no keep key", "no lora", "lora rank 0", "other backend", "callable backend"],
)
def test_other_cases_leave_the_arguments_alone(fresh_options, case):
    keep = None if case == "no keep key" else KEEP_KEYS[0]
    load(keep, lora=0 if case in ("no lora", "lora rank 0") else 4)
    if case == "lora rank 0":
        options.load(
            {
                SEC: {"activation_checkpointing": True, KEEP_KEYS[0]: True},
                "primus_diffusion_lora": {"rank": 0},
            }
        )
    backend = {"other backend": "eager", "callable backend": (lambda gm, inputs: gm.forward)}.get(
        case, "inductor"
    )
    base = kwargs(backend=backend)
    assert selective_ac.kept_output_compile_kwargs(base) == base


def test_ffn_down_fused_keeps_the_block_output_and_adds_nothing(fresh_options):
    options.load(
        {
            SEC: {"activation_checkpointing": True},
            "primus_diffusion_wan": {"ffn_down_fused": True},
            "primus_diffusion_lora": {"rank": 4},
        }
    )
    base = kwargs()
    assert selective_ac.kept_output_compile_kwargs(base) == base


def test_an_option_the_caller_set_wins_and_the_others_are_kept(fresh_options):
    load(KEEP_KEYS[0])
    base = {**kwargs(), "options": {"inplace_buffers": True, "combo_kernels": True}}
    got = selective_ac.kept_output_compile_kwargs(base)
    assert got["options"] == {"inplace_buffers": True, "combo_kernels": True, "allow_buffer_reuse": False}
    assert base["options"] == {
        "inplace_buffers": True,
        "combo_kernels": True,
    }  # the caller's mapping is not modified


def test_a_compile_mode_is_refused_with_a_keep_key_and_lora(fresh_options):
    load(KEEP_KEYS[0], compile_cfg={"mode": "max-autotune"})
    with pytest.raises(ValueError, match=r"mode: max-autotune is not supported with .*keep_.*LoRA"):
        selective_ac.kept_output_compile_kwargs(kwargs(mode="max-autotune"))
    # no keep key, or no LoRA: the mode is fine
    load(None, compile_cfg={"mode": "max-autotune"})
    assert selective_ac.kept_output_compile_kwargs(kwargs(mode="max-autotune"))["mode"] == "max-autotune"
    load(KEEP_KEYS[0], lora=0, compile_cfg={"mode": "max-autotune"})
    assert "options" not in selective_ac.kept_output_compile_kwargs(kwargs(mode="max-autotune"))


class Toy(torch.nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(n))

    def fsdp_wrap_units(self):
        return list(self.blocks)


def compiled_with(model):
    """The keyword arguments ``apply_compile`` gave each block's ``compile`` (the call is recorded, not made)."""
    calls = []
    for block in model.blocks:
        block.compile = lambda **kw: calls.append(kw)
    chook.apply_compile(model, CompileConfig.from_options())
    return calls


def test_the_compile_hook_passes_the_options_to_every_block(fresh_options):
    load(KEEP_KEYS[0])
    calls = compiled_with(Toy())
    assert len(calls) == 2 and all(call["options"] == FIXED for call in calls)
    load(None)
    assert all("options" not in call for call in compiled_with(Toy()))


def test_an_engine_config_lora_counts_as_lora_without_the_option(fresh_options):
    """An engine built directly with ``EngineConfig(lora=LoraConfig(rank=...))`` has LoRA but no
    ``primus_diffusion_lora.rank`` option: the compile hook reads the engine's config as well."""
    from primus.backends.diffusion.diffusers.engine import EngineConfig, LoraConfig

    load(KEEP_KEYS[0], lora=0)  # a keep key and compile, no LoRA option
    assert "options" not in selective_ac.kept_output_compile_kwargs(kwargs())
    hook = chook.CompileBuildHook()
    for config, expected in (
        (EngineConfig(lora=LoraConfig(rank=4)), FIXED),
        (EngineConfig(lora=LoraConfig(rank=0)), None),
        (EngineConfig(), None),
        (types.SimpleNamespace(autocast_dtype=None), None),  # a config without a lora field
    ):
        model = Toy()
        calls = []
        for block in model.blocks:
            block.compile = lambda **kw: calls.append(kw)
        hook.apply(model, config)
        assert len(calls) == 2 and all(call.get("options") == expected for call in calls), config
    assert selective_ac.kept_output_compile_kwargs(kwargs(), lora=True)["options"] == FIXED
    load(
        KEEP_KEYS[0], lora=0, compile_cfg={"mode": "max-autotune"}
    )  # a mode is refused for the engine's LoRA too
    with pytest.raises(ValueError, match="mode: max-autotune is not supported"):
        hook.apply(Toy(), EngineConfig(lora=LoraConfig(rank=4)))


def test_trainer_setup_refuses_a_compile_mode_with_a_keep_key_and_lora(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    args = types.SimpleNamespace(sections={"parallelism": {}, "data": {}, "training": {}})
    load(KEEP_KEYS[0], compile_cfg={"mode": "max-autotune"})
    with pytest.raises(ValueError, match="mode: max-autotune is not supported"):
        DiffusersTrainer._validate_run_options(args)
    load(KEEP_KEYS[0])
    DiffusersTrainer._validate_run_options(args)  # without a mode it passes


def test_a_user_compile_option_survives_next_to_the_kept_output_options(fresh_options):
    """``primus_diffusion_compile.options`` reaches ``apply_compile`` as ``cfg.compile_kwargs()["options"]``: the kept-output options fill in what
    the user left unset, and a value the user set (here ``allow_buffer_reuse: true``) wins, also for a MoE model whose blocks get ``fullgraph=False``.
    """
    user = {"allow_buffer_reuse": True, "combo_kernels": True}
    load(KEEP_KEYS[0], compile_cfg={"options": user})
    expected = {"allow_buffer_reuse": True, "combo_kernels": True, "inplace_buffers": False}
    calls = compiled_with(Toy())
    assert len(calls) == 2 and all(call["options"] == expected for call in calls)

    class MoeToy(Toy):
        def ep_plan(self):
            return [self.blocks[0]]

    calls = compiled_with(MoeToy())
    assert len(calls) == 2 and all(
        call["options"] == expected and call["fullgraph"] is False for call in calls
    )
