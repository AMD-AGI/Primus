###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Parallelism options that the chosen layout does not read are said to be ignored, not accepted silently: the
FSDP-only options under ``sharding: ddp`` / ``zero1`` (the DDP hook never reads them), and
``activation_checkpointing_skip_last_blocks`` without ``activation_checkpointing`` (the hook that reads it is the one
that does not run) (CPU)."""

import logging

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    flat_buckets,
    fsdp,
    state,
)
from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer  # noqa: E402

TRAINER_LOGGER = "primus.backends.diffusion.diffusers.trainer.trainer"


def _validated(fresh_options, **parallel):
    """``_validate_run_options`` over a minimal run that sets ``primus_diffusion_parallel`` to ``parallel``."""
    components.load_all()
    params = {
        "model": {"name": "wan", "impl": "diffusers", "config": {}},
        "training": {"steps": 1, "output_dir": "unused"},
        "data": {"source": "latents", "path": "unused"},
    }
    if parallel:
        params["primus_diffusion_parallel"] = parallel
    builder = DiffusersArgBuilder()
    builder.update(params)
    DiffusersTrainer._validate_run_options(builder.finalize())  # finalize loads the options sections


def _warned(caplog, text):
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


def test_skip_last_blocks_without_checkpointing_warns(fresh_options, caplog):
    with caplog.at_level(logging.WARNING, logger=TRAINER_LOGGER):
        _validated(fresh_options, activation_checkpointing_skip_last_blocks=2)
    assert _warned(
        caplog, "activation_checkpointing_skip_last_blocks is set without activation_checkpointing"
    )


@pytest.mark.parametrize(
    "parallel",
    [
        {},
        {"activation_checkpointing_skip_last_blocks": 0},
        {"activation_checkpointing": True, "activation_checkpointing_skip_last_blocks": 2},
        {"activation_checkpointing": False},
    ],
)
def test_skip_last_blocks_that_apply_or_are_unset_do_not_warn(fresh_options, caplog, parallel):
    with caplog.at_level(logging.WARNING, logger=TRAINER_LOGGER):
        _validated(fresh_options, **parallel)
    assert not _warned(caplog, "activation_checkpointing_skip_last_blocks")


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_fsdp_only_options_warn_under_a_layout_without_fsdp(fresh_options, caplog, sharding):
    components.load_all()
    fresh_options.load(
        {
            "primus_diffusion_parallel": {
                "sharding": sharding,
                "reduce_dtype": "bfloat16",
                "no_reshard_units": [0],
                "bf16_all_gather": "blocks",
            }
        }
    )
    fresh_options.validate()
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not fsdp.FsdpBuildHook().applies(None, None)
    messages = _warned(caplog, "ignored")
    assert len(messages) == 1
    assert "no_reshard_units, bf16_all_gather ignored" in messages[0]  # reduce_dtype is read by ddp and zero1
    assert "reduce_dtype" not in messages[0]
    assert f"sharding: {sharding}" in messages[0]


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_reduce_dtype_is_read_under_ddp_and_zero1_so_it_is_not_called_ignored(
    fresh_options, caplog, sharding
):
    """``reduce_dtype: bfloat16`` makes ddp and zero1 compress the gradient all-reduce (``bf16_compress_hook``): the
    FSDP hook, which does not run there, must not say the key is ignored."""
    components.load_all()
    fresh_options.load({"primus_diffusion_parallel": {"sharding": sharding, "reduce_dtype": "bfloat16"}})
    fresh_options.validate()
    assert ddp.ddp_reduce_dtype() == "bfloat16"  # the key is read
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not fsdp.FsdpBuildHook().applies(None, None)
    assert not caplog.records


def test_a_key_the_layout_reads_is_not_called_ignored(fresh_options, caplog, monkeypatch):
    """The keys each layout without FSDP reads are listed in ``FSDP_KEYS_READ_BY_LAYOUT``; the hook reports only the
    other explicit FSDP-only keys of that layout, and nothing when it reads every one of them."""
    monkeypatch.setitem(fsdp.FSDP_KEYS_READ_BY_LAYOUT, "ddp", ("reduce_dtype",))
    monkeypatch.setitem(fsdp.FSDP_KEYS_READ_BY_LAYOUT, "zero1", ())
    components.load_all()
    parallel = {"reduce_dtype": "bfloat16", "no_reshard_units": [0], "bf16_all_gather": "blocks"}

    def warned_for(sharding, **keys):
        fresh_options.load({"primus_diffusion_parallel": {"sharding": sharding, **keys}})
        fresh_options.validate()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
            assert not fsdp.FsdpBuildHook().applies(None, None)
        return _warned(caplog, "ignored")

    messages = warned_for("ddp", **parallel)
    assert len(messages) == 1 and "no_reshard_units, bf16_all_gather ignored" in messages[0]
    assert "reduce_dtype" not in messages[0]
    assert not warned_for("ddp", reduce_dtype="bfloat16")  # every explicit key is read: nothing to say
    messages = warned_for("zero1", **parallel)  # a layout that reads none of the keys reports all three
    assert len(messages) == 1 and "reduce_dtype, no_reshard_units, bf16_all_gather ignored" in messages[0]


def test_zero1_flat_reads_reduce_dtype_so_it_is_not_called_ignored(fresh_options, caplog):
    """``validate_flat`` reads ``reduce_dtype`` (bfloat16 or unset; the flat gradient buckets reduce-scatter in bf16),
    so the warning for FSDP-only options leaves it out and keeps naming the options this layout does not read.
    """
    components.load_all()
    fresh_options.load(
        {
            "primus_diffusion_parallel": {
                "sharding": "zero1_flat",
                "reduce_dtype": "bfloat16",
                "no_reshard_units": [0],
            }
        }
    )
    fresh_options.validate()
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not fsdp.FsdpBuildHook().applies(None, None)
    messages = _warned(caplog, "ignored")
    assert len(messages) == 1 and "no_reshard_units ignored" in messages[0]
    assert "reduce_dtype" not in messages[0] and "sharding: zero1_flat" in messages[0]


def _flat_hooks(fresh_options, caplog, parallel, mesh):
    """What the FSDP hook and the flat hook answer, and say, for ``parallel`` with or without a device mesh."""
    import types

    components.load_all()
    fresh_options.load({"primus_diffusion_parallel": parallel})
    fresh_options.validate()
    state.set_parallel_mesh(
        types.SimpleNamespace(mesh=object(), dims=types.SimpleNamespace(dp_replicate=1, cp=1))
        if mesh
        else None
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="primus.backends.diffusion.diffusers.distributed"):
        answers = (fsdp.FsdpBuildHook().applies(None, None), flat_buckets.FlatBuildHook().applies(None, None))
    return answers, _warned(caplog, "ignored")


def test_zero1_flat_in_one_process_says_that_reduce_dtype_is_ignored(fresh_options, caplog):
    """The flat buckets are built only with a device mesh. The FSDP hook leaves ``reduce_dtype`` out of its warning because
    the layout reads it, so in one process (no mesh) the flat hook says that nothing does, as the FSDP hook does for the
    keys it does not read.
    """
    parallel = {"sharding": "zero1_flat", "reduce_dtype": "bfloat16", "no_reshard_units": [0]}
    answers, messages = _flat_hooks(fresh_options, caplog, parallel, mesh=False)
    assert answers == (False, False)
    assert sorted(messages) == [
        "primus_diffusion_parallel.no_reshard_units ignored: sharding: zero1_flat does not use FSDP",
        "primus_diffusion_parallel.reduce_dtype ignored: zero1_flat is not applied (no device mesh, single process)",
    ]
    # an unset key is not named
    answers, messages = _flat_hooks(fresh_options, caplog, {"sharding": "zero1_flat"}, mesh=False)
    assert answers == (False, False) and messages == []


def test_zero1_flat_in_one_process_says_that_the_copy_engine_keys_are_ignored(fresh_options, caplog):
    """The copy-engine all-gather is attached to the flat buckets, which are built only with a device mesh: in one process
    ``all_gather_backend`` and ``sdma_modules`` are ignored like ``reduce_dtype``, and one line names the three.
    """
    parallel = {
        "sharding": "zero1_flat",
        "reduce_dtype": "bfloat16",
        "all_gather_backend": "rccl_sdma",
        "sdma_modules": ["flat"],
        "bf16_all_gather": "blocks",
    }
    answers, messages = _flat_hooks(fresh_options, caplog, parallel, mesh=False)
    assert answers == (False, False)
    assert sorted(messages) == [
        "primus_diffusion_parallel.bf16_all_gather ignored: sharding: zero1_flat does not use FSDP",
        "primus_diffusion_parallel.reduce_dtype, all_gather_backend, sdma_modules ignored: "
        "zero1_flat is not applied (no device mesh, single process)",
    ]
    # with a device mesh the keys are read: only the FSDP-only key is named
    answers, messages = _flat_hooks(fresh_options, caplog, parallel, mesh=True)
    assert answers == (False, True)
    assert messages == [
        "primus_diffusion_parallel.bf16_all_gather ignored: sharding: zero1_flat does not use FSDP"
    ]


def test_zero1_flat_with_a_device_mesh_reads_reduce_dtype_and_says_nothing_of_it(fresh_options, caplog):
    parallel = {"sharding": "zero1_flat", "reduce_dtype": "bfloat16", "no_reshard_units": [0]}
    answers, messages = _flat_hooks(fresh_options, caplog, parallel, mesh=True)
    assert answers == (False, True)  # the flat hook builds the buckets, which read the key
    assert messages == [
        "primus_diffusion_parallel.no_reshard_units ignored: sharding: zero1_flat does not use FSDP"
    ]


@pytest.mark.parametrize("sharding", ["zero3", "ddp", "zero1"])
def test_the_flat_hook_says_nothing_under_another_sharding(fresh_options, caplog, sharding):
    answers, messages = _flat_hooks(
        fresh_options, caplog, {"sharding": sharding, "reduce_dtype": "bfloat16"}, mesh=False
    )
    assert answers[1] is False
    assert not [m for m in messages if "zero1_flat" in m]


def test_zero1_flat_reads_the_copy_engine_keys_so_they_are_not_called_ignored(fresh_options, caplog):
    """``zero1_flat`` takes ``all_gather_backend: rccl_sdma`` and ``sdma_modules`` (the copy-engine all-gather of the
    flat buckets, ``sdma_all_gather.attach_flat``): the A6W6 recipe sets both, next to ``reduce_dtype``."""
    components.load_all()
    fresh_options.load(
        {
            "primus_diffusion_parallel": {
                "sharding": "zero1_flat",
                "reduce_dtype": "bfloat16",
                "all_gather_backend": "rccl_sdma",
                "sdma_modules": ["flat"],
                "bf16_all_gather": "blocks",
            }
        }
    )
    fresh_options.validate()
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not fsdp.FsdpBuildHook().applies(None, None)
    messages = _warned(caplog, "ignored")
    assert len(messages) == 1 and "bf16_all_gather ignored" in messages[0]
    for key in ("reduce_dtype", "all_gather_backend", "sdma_modules"):
        assert key not in messages[0], key


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_a_layout_without_fsdp_says_nothing_when_no_fsdp_option_is_set(fresh_options, caplog, sharding):
    components.load_all()
    fresh_options.load({"primus_diffusion_parallel": {"sharding": sharding}})
    fresh_options.validate()
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not fsdp.FsdpBuildHook().applies(None, None)
    assert not caplog.records


def test_a_value_the_policy_injects_does_not_warn_under_a_layout_without_fsdp(fresh_options, caplog):
    """Only what the user set is reported: the performance policy's own defaults must not warn."""
    components.load_all()
    fresh_options.load({"primus_diffusion_parallel": {"sharding": "ddp"}})
    fresh_options.inject("primus_diffusion_parallel.reduce_dtype", "bfloat16")
    fresh_options.inject("primus_diffusion_parallel.bf16_all_gather", "blocks")
    with caplog.at_level(logging.WARNING, logger=fsdp.__name__):
        assert not fsdp.FsdpBuildHook().applies(None, None)
    assert not caplog.records
