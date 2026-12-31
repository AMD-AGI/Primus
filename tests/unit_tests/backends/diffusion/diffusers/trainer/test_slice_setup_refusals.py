###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A slice run (``primus_diffusion_pp.virtual``, ``parallelism.pp_size: 1``) refuses at setup what a real pipeline refuses.

The slice plays one rank of a pipeline of ``pp`` stages, so the setup checks that read ``parallelism.pp_size`` read the
emulated degree (``DiffusersTrainer._pipeline_degree``): the key-refusal table (``wan_key_refusals``: the Wan projection,
fused-op and head/tail keys, the Flux fused-op keys) and the packed variable-length batches (``varlen.validate_options``).
Without it a slice run accepted the keys and ran blocks that a stage forward does not run, and varlen with no packed
call at all. From the options alone; no model is built."""

import re
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.attention import varlen  # noqa: E402
from primus.backends.diffusion.diffusers.trainer.trainer import (  # noqa: E402
    DiffusersTrainer,
    KeyRefusal,
    refuse_keys,
    wan_key_refusals,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (  # noqa: E402
    _trainer_args,
)

SLICE = {"pp": 2, "V": 1, "rank": 0, "microbatches": 2, "schedule": "1f1b", "neighbours": "synthetic"}
PIPELINE_KEYS = [
    pytest.param(row.key, id=row.key.rsplit(".", 1)[-1])
    for row in wan_key_refusals()
    if "pp_size" in row.axes
]
WAN_KEYS = {row.key for row in wan_key_refusals() if row.family == "wan"}
SLICE_WHERE = r"\(a slice run of a pipeline of 2: primus_diffusion_pp\.virtual\)"


@pytest.fixture(autouse=True)
def _ffn_down_reader_without_the_turbo_build(monkeypatch):
    """``ffn_down_fused_option`` also demands a Turbo that registers the op: this file is about which degree the table reads."""
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    monkeypatch.setattr(
        selective_ac, "ffn_down_fused_option", lambda: options.flag(selective_ac.FFN_DOWN_FUSED_KEY, False)
    )


def _load(key, **extra):
    section, name = key.rsplit(".", 1)
    sections = {"primus_diffusion_parallel": {"activation_checkpointing": True}, **extra}
    sections.setdefault(section, {})[name] = True
    options.load(sections)


def test_the_table_has_keys_that_a_pipeline_refuses():
    assert len(PIPELINE_KEYS) >= 18  # the Wan keys and the 13 Flux keys


@pytest.mark.parametrize("key", PIPELINE_KEYS)
def test_a_slice_run_refuses_the_key_as_a_real_pipeline_does(fresh_options, key):
    _load(key, primus_diffusion_pp={"virtual": SLICE})
    with pytest.raises(
        ValueError,
        match=rf"{re.escape(key)} is not supported with pipeline parallelism {SLICE_WHERE} yet: pipeline stages run only",
    ):
        DiffusersTrainer._validate_run_options(_trainer_args())  # pp_size is 1, as in a slice run
    if (
        key in WAN_KEYS
    ):  # a Flux key can need another one (fused_adaln needs fused_gelu): only the Wan rows pass alone
        _load(key)  # the same key without the slice or a pipeline: the setup check passes
        DiffusersTrainer._validate_run_options(_trainer_args())
    _load(key)
    with pytest.raises(ValueError, match=rf"{re.escape(key)} is not supported with pipeline parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(pp_size=2))  # the real pipeline is refused too


def test_a_slice_run_without_the_keys_passes_setup(fresh_options):
    options.load(
        {
            "primus_diffusion_parallel": {"activation_checkpointing": True},
            "primus_diffusion_pp": {"virtual": SLICE},
        }
    )
    DiffusersTrainer._validate_run_options(_trainer_args())


def test_refuse_keys_reads_the_pipeline_degree_it_is_given():
    row = KeyRefusal("a.wan_key", "wan", ("pp_size",), lambda: True)
    with pytest.raises(
        ValueError,
        match=rf"a\.wan_key is not supported with pipeline parallelism {SLICE_WHERE} yet: pipeline stages",
    ):
        refuse_keys((row,), {"pp_size": 1}, False, pp_degree=2)
    with pytest.raises(
        ValueError, match=r"\(parallelism\.pp_size > 1\) yet"
    ):  # a real pipeline keeps its message
        refuse_keys((row,), {"pp_size": 2}, False, pp_degree=2)
    with pytest.raises(ValueError, match=r"\(parallelism\.pp_size > 1\) yet"):
        refuse_keys((row,), {"pp_size": 2}, False)
    refuse_keys((row,), {"pp_size": 1}, False, pp_degree=1)
    refuse_keys((row,), {"pp_size": 1}, False)


def _args(**parallelism):
    return SimpleNamespace(
        sections={"parallelism": parallelism, "data": {"source": "latents"}, "training": {}}
    )


def test_a_slice_run_refuses_packed_text_as_a_real_pipeline_does(fresh_options):
    sections = {"primus_diffusion_varlen": {"enable": True}}
    options.load({**sections, "primus_diffusion_pp": {"virtual": SLICE}})
    with pytest.raises(
        ValueError,
        match=rf"primus_diffusion_varlen\.enable is not supported with pipeline or expert parallelism {SLICE_WHERE} in v1",
    ):
        DiffusersTrainer._validate_run_options(_args())
    options.load(sections)
    with pytest.raises(ValueError, match=r"pipeline or expert parallelism \(parallelism\.pp_size: 2\) in v1"):
        DiffusersTrainer._validate_run_options(_args(pp_size=2))  # the real pipeline is refused too
    DiffusersTrainer._validate_run_options(_args())  # varlen alone passes


def test_varlen_validate_options_reads_the_pipeline_degree_it_is_given(fresh_options):
    options.load({"primus_diffusion_varlen": {"enable": True}})
    sections = {"parallelism": {"pp_size": 1}, "data": {"source": "latents"}}
    with pytest.raises(ValueError, match=rf"pipeline or expert parallelism {SLICE_WHERE} in v1"):
        varlen.validate_options(sections, pp_degree=2)
    varlen.validate_options(sections, pp_degree=1)
    varlen.validate_options(sections)
