###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Setup refusals of the Wan projection, fused-op and head/tail keys (``trainer.wan_key_refusals``, checked by
``DiffusersTrainer._validate_run_options``): one case per key and refused parallelism axis, LoRA for the key that refuses it,
and the helper on its own. They fail before any model is built, from the options alone.

``tp_size`` / ``pp_size`` cannot come from a config on a base that has no tensor or pipeline parallelism (the argument
validator rejects them first), so the layouts are handed to ``_validate_run_options`` directly."""

import re

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    trainer as trainer_module,
)
from primus.backends.diffusion.diffusers.trainer.trainer import (  # noqa: E402
    DiffusersTrainer,
    KeyRefusal,
    refuse_keys,
    wan_key_refusals,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (  # noqa: E402
    _trainer_args,
)

AXIS_NAMES = {"sp_size": "context", "tp_size": "tensor", "pp_size": "pipeline"}
CASES = [
    pytest.param(row.key, axis, id=f"{row.key.rsplit('.', 1)[-1]}-{axis}")
    for row in wan_key_refusals()
    for axis in row.axes
]
LORA_KEYS = [pytest.param(row.key, id=row.key.rsplit(".", 1)[-1]) for row in wan_key_refusals() if row.lora]


@pytest.fixture(autouse=True)
def _ffn_down_reader_without_the_turbo_build(monkeypatch):
    """``ffn_down_fused_option`` also demands a Turbo that registers the op: this file is about the refusal table, and
    the dependency check has its own tests (``distributed/test_kept_turbo_ops.py``)."""
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    monkeypatch.setattr(
        selective_ac, "ffn_down_fused_option", lambda: options.flag(selective_ac.FFN_DOWN_FUSED_KEY, False)
    )


def _load(key, **extra):
    """The key on, with activation checkpointing (the keep and FFN-down keys need it), plus ``extra`` sections."""
    section, name = key.rsplit(".", 1)
    sections = {"primus_diffusion_parallel": {"activation_checkpointing": True}, **extra}
    sections.setdefault(section, {})[name] = True
    options.load(sections)


def test_the_table_lists_the_wan_projection_ffn_and_head_tail_keys():
    assert {row.key for row in wan_key_refusals()} == {
        "primus_diffusion_parallel.keep_qkv_outputs",
        "primus_diffusion_wan.fused_qkv",
        "primus_diffusion_wan.ffn_down_fused",
        "primus_diffusion_wan.patch_embed_linear",
        "primus_diffusion_wan.compile_head_tail",
    }
    assert {row.family for row in wan_key_refusals()} == {"wan"}
    assert {a for row in wan_key_refusals() for a in row.axes} <= set(AXIS_NAMES)


def test_the_ffn_down_fused_row_refuses_context_and_pipeline_parallelism():
    """ffn_down_fused under pipeline parallelism: a stage walks only its slice of ``model.blocks``, so the key joins the
    ``pp_size`` refusal; tensor parallelism is refused at build, on the DTensor weights. The ``pp_size`` case of
    ``test_setup_refuses_the_key_with_the_axis`` below runs it through setup with ``pp_size: 2``."""
    (row,) = [r for r in wan_key_refusals() if r.key.endswith("ffn_down_fused")]
    assert row.axes == ("sp_size", "pp_size")


@pytest.mark.parametrize("key, axis", CASES)
def test_setup_refuses_the_key_with_the_axis(fresh_options, key, axis):
    _load(key)
    with pytest.raises(
        ValueError,
        match=rf"{re.escape(key)} is not supported with {AXIS_NAMES[axis]} parallelism \(parallelism\.{axis} > 1\)",
    ):
        DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 2}))
    DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 1}))  # degree 1 passes
    DiffusersTrainer._validate_run_options(_trainer_args())  # the default layout (no key) passes


@pytest.mark.parametrize("key, axis", CASES)
def test_setup_accepts_the_axis_without_the_key(fresh_options, key, axis):
    options.load({"primus_diffusion_parallel": {"activation_checkpointing": True}})
    DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 2}))


@pytest.mark.parametrize("key", LORA_KEYS)
def test_setup_refuses_the_key_with_lora(fresh_options, key):
    _load(key, primus_diffusion_lora={"rank": 4})
    with pytest.raises(ValueError, match=rf"{re.escape(key)} is not supported with LoRA"):
        DiffusersTrainer._validate_run_options(_trainer_args())
    _load(key)  # without LoRA the setup check passes
    DiffusersTrainer._validate_run_options(_trainer_args())


def test_setup_refuses_ffn_down_fused_with_two_pipeline_stages(fresh_options):
    """A literal case that is not generated from the table: a row without ``pp_size`` (or without the key) fails it."""
    _load("primus_diffusion_wan.ffn_down_fused")
    with pytest.raises(
        ValueError,
        match=r"primus_diffusion_wan\.ffn_down_fused is not supported with pipeline parallelism "
        r"\(parallelism\.pp_size > 1\) yet",
    ):
        DiffusersTrainer._validate_run_options(_trainer_args(pp_size=2))


def test_the_trainer_uses_the_table(fresh_options, monkeypatch):
    """A row added to the table is refused by setup without another check."""
    extra = KeyRefusal("primus_diffusion_wan.some_new_key", "wan", ("sp_size",), lambda: True)
    monkeypatch.setattr(trainer_module, "wan_key_refusals", lambda: (extra,))
    options.load({"primus_diffusion_parallel": {"activation_checkpointing": True}})
    with pytest.raises(ValueError, match=r"some_new_key is not supported with context parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=2))


def test_refuse_keys_names_the_reason_of_the_family_and_the_first_refused_key():
    on = lambda: True  # noqa: E731
    wan = KeyRefusal("a.wan_key", "wan", ("tp_size", "pp_size"), on)
    other = KeyRefusal("a.other_key", "other", ("tp_size",), on)
    off = KeyRefusal("a.off_key", "wan", ("sp_size",), lambda: False)
    with pytest.raises(
        ValueError, match=r"a\.wan_key is not supported with tensor parallelism .*: tensor parallelism shards"
    ):
        refuse_keys((off, wan, other), {"tp_size": 2}, False)
    with pytest.raises(
        ValueError, match=r"a\.wan_key is not supported with pipeline parallelism .*: pipeline stages run"
    ):
        refuse_keys((wan,), {"tp_size": 1, "pp_size": 2}, False)
    with pytest.raises(
        ValueError,
        match=r"a\.other_key is not supported with tensor parallelism \(parallelism\.tp_size > 1\) yet$",
    ):
        refuse_keys((other,), {"tp_size": 2}, False)  # a family without a reason gets none
    refuse_keys(
        (off, wan, other), {}, True
    )  # no axis above 1, and LoRA is refused only for a key that says so
    refuse_keys((off,), {"sp_size": 4}, False)  # a key that is off is never refused
