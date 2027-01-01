###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A keep key with LoRA under ``primus_diffusion_compile`` (CPU): the Inductor options that keep a kept output intact reach
``torch.compile``. The gradients themselves are checked by ``test_kept_output_lora_compile_gpu.py``; this file checks the
option logic, which needs no compiler: when the options are added, that a caller's value wins, which cases leave the arguments
alone, the refusal of a compile mode, and that the compile hook and the trainer's setup call it."""

import ast
import inspect
import logging
import re
import types
from pathlib import Path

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


#: What ``selective_ac`` reads through ``options`` and does not keep an output with
NOT_KEEP_OPTIONS = {f"{SEC}.activation_checkpointing", selective_ac.LORA_RANK_KEY}
#: The readers of ``options``: its public functions that take an option path first (``flag``, ``get``, ``integer``, ...)
OPTION_READERS = {
    name
    for name, fn in vars(options).items()
    if inspect.isfunction(fn)
    and not name.startswith("_")
    and next(iter(inspect.signature(fn).parameters), None) == "path"
}


def _options_read_by_selective_ac():
    """``(keys, unresolved)`` for what ``selective_ac`` reads through ``options``, from its source.

    ``keys`` are the keys passed to a reader as a string literal, a module string constant, or an f-string made of those.
    ``unresolved`` lists every read whose key this cannot work out (an attribute, a call, any other expression, an f-string
    part that is not a module string) and every reader used other than by calling it (``read = options.flag``). A loop
    variable over ``KEPT_OUTPUT_KEYS`` or ``KEEP_OPTIONS`` is the registry itself and is skipped."""
    tree = ast.parse(Path(selective_ac.__file__).read_text())
    constants = {name: value for name, value in vars(selective_ac).items() if isinstance(value, str)}
    registry = {"KEPT_OUTPUT_KEYS", "KEEP_OPTIONS"}
    from_registry = {
        node.target.id
        for node in ast.walk(tree)
        if isinstance(node, (ast.comprehension, ast.For))
        and isinstance(node.target, ast.Name)
        and isinstance(node.iter, ast.Name)
        and node.iter.id in registry
    }

    def resolve(node):
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        if isinstance(node, ast.JoinedStr):
            pieces = []
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    if part.conversion != -1 or part.format_spec is not None:
                        return None
                    part = part.value
                piece = resolve(part)
                if piece is None:
                    return None
                pieces.append(piece)
            return "".join(pieces)
        return None

    calls = {id(node.func): node for node in ast.walk(tree) if isinstance(node, ast.Call)}
    keys, unresolved = set(), []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "options"
            and node.attr in OPTION_READERS
        ):
            continue
        call = calls.get(id(node))
        if call is None:
            unresolved.append(f"line {node.lineno}: options.{node.attr} is used without being called")
            continue
        path = (
            call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "path"), None)
        )
        if isinstance(path, ast.Name) and path.id in from_registry:
            continue
        key = resolve(path) if path is not None else None
        if key is None:
            unresolved.append(f"line {call.lineno}: {ast.unparse(call)}")
        else:
            keys.add(key)
    return keys, unresolved


def test_the_keep_set_is_derived_from_the_options_selective_ac_registers(fresh_options):
    """Whether a key keeps an output of the compiled block is stated where the key is registered (``KEEP_OPTIONS``), and
    ``KEPT_OUTPUT_KEYS`` is taken from it, whatever the key is called. The source of ``selective_ac`` is read: a key it passes
    to a reader of ``options`` (``flag``, ``get``, ``integer``, ...) as a literal, a module constant or an f-string of those
    has to be registered, or be one of the two listed in ``NOT_KEEP_OPTIONS``, and a registered key has to be read. A read
    whose key the scan cannot work out fails too and names the line, so it cannot pass unseen. The scan does not see a key that
    another module reads to keep an output."""
    import primus.backends.diffusion.diffusers.distributed.fsdp  # noqa: F401 - declares the parallel keys
    import primus.backends.diffusion.diffusers.models.wan.ffn_down_fused  # noqa: F401 - declares its key

    read, unresolved = _options_read_by_selective_ac()
    assert unresolved == [], "selective_ac reads an option this test cannot resolve to a key: " + "; ".join(
        unresolved
    )
    unregistered = sorted(read - NOT_KEEP_OPTIONS - set(selective_ac.KEEP_OPTIONS))
    unread = sorted(set(selective_ac.KEEP_OPTIONS) - read)
    assert (unregistered, unread) == (
        [],
        [],
    ), f"read and not in KEEP_OPTIONS: {unregistered}; in it and not read: {unread}"
    assert selective_ac.KEPT_OUTPUT_KEYS == tuple(
        k for k, middle in selective_ac.KEEP_OPTIONS.items() if middle
    )
    assert selective_ac.FFN_DOWN_FUSED_KEY in selective_ac.KEEP_OPTIONS
    assert selective_ac.FFN_DOWN_FUSED_KEY not in selective_ac.KEPT_OUTPUT_KEYS  # the block's own output
    for key in selective_ac.KEEP_OPTIONS:  # every registered key is a declared option
        section, name = key.split(".", 1)
        options.load({section: {name: True}})
        assert options.undeclared() == [], key
    declared = {f"{SEC}.{k}" for k in options.snapshot_declarations()[SEC] if k.startswith("keep_")}
    assert declared <= set(selective_ac.KEEP_OPTIONS)  # a keep_* option that nothing here registers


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
    """Setup refuses ``ffn_down_fused`` with LoRA (its FFN-down weight is frozen): this checks the option logic only."""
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


def kept_output_warnings(caplog):
    return [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "kept" in r.getMessage()
    ]


@pytest.mark.parametrize("keep", KEEP_KEYS)
@pytest.mark.parametrize("option", sorted(FIXED))
def test_a_user_value_that_brings_the_overwrite_back_is_warned_about(fresh_options, caplog, keep, option):
    """``allow_buffer_reuse: true`` or ``inplace_buffers: true`` next to a keep key and LoRA wins (the caller's value is kept)
    and brings the wrong gradients back: the helper says so when asked to warn."""
    load(keep)
    base = {**kwargs(), "options": {option: True}}
    with caplog.at_level(logging.WARNING):
        got = selective_ac.kept_output_compile_kwargs(base, warn=True)
    assert got["options"][option] is True  # the caller's value still wins
    (message,) = kept_output_warnings(caplog)
    assert f"{option}: True" in message and keep in message and "wrong gradients" in message
    assert all(other not in message for other in FIXED if other != option)


@pytest.mark.parametrize(
    "case",
    ["set to false", "unrelated option", "not asked to warn", "no keep key", "no lora", "other backend"],
)
def test_no_warning_unless_the_users_value_brings_the_overwrite_back(fresh_options, caplog, case):
    keep = None if case == "no keep key" else KEEP_KEYS[0]
    load(keep, lora=0 if case == "no lora" else 4)
    user = {"set to false": {"allow_buffer_reuse": False}, "unrelated option": {"combo_kernels": True}}.get(
        case, {"allow_buffer_reuse": True, "inplace_buffers": True}
    )
    base = {**kwargs(backend="eager" if case == "other backend" else "inductor"), "options": user}
    with caplog.at_level(logging.WARNING):
        selective_ac.kept_output_compile_kwargs(base, warn=case != "not asked to warn")
    assert kept_output_warnings(caplog) == []


def test_the_compile_hook_warns_once_about_a_user_value_that_brings_the_overwrite_back(fresh_options, caplog):
    load(KEEP_KEYS[0], compile_cfg={"options": {"inplace_buffers": True}})
    with caplog.at_level(logging.WARNING):
        calls = compiled_with(Toy(n=3))
    assert len(calls) == 3 and all(call["options"]["inplace_buffers"] is True for call in calls)
    assert len(kept_output_warnings(caplog)) == 1  # one line for the model, not one per block
    caplog.clear()
    load(KEEP_KEYS[0], compile_cfg={"options": {"inplace_buffers": False}})
    with caplog.at_level(logging.WARNING):
        compiled_with(Toy())
    assert kept_output_warnings(caplog) == []


def test_the_keep_set_is_the_keys_selective_ac_registers():
    """A key that keeps an output of a checkpointed block has to be in ``KEPT_OUTPUT_KEYS``, or a keep key with LoRA and
    compile leaves the Inductor options unset for it. The constants ``KEEP_*_KEY`` of ``selective_ac`` and the ``keep_*``
    keys declared for ``primus_diffusion_parallel`` must both be exactly that tuple."""
    import primus.backends.diffusion.diffusers.distributed.fsdp  # noqa: F401 - declares the parallel keys

    constants = {v for n, v in vars(selective_ac).items() if re.fullmatch(r"KEEP_\w+_KEY", n)}
    declared = {f"{SEC}.{k}" for k in options.snapshot_declarations()[SEC] if k.startswith("keep_")}
    assert set(selective_ac.KEPT_OUTPUT_KEYS) == constants == declared
    assert len(set(selective_ac.KEPT_OUTPUT_KEYS)) == len(selective_ac.KEPT_OUTPUT_KEYS)
