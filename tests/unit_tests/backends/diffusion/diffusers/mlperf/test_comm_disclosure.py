###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The MLPerf comm-precision disclosure under the ``performance`` policy: ``bf16_all_gather: blocks`` is injected into the
options, but the bf16 gather only happens when FSDP was built. At one rank (``_is_fsdp() is False``) nothing is gathered
in bf16, so the callback must disclose fp32 params as the comm dtype, not ``bfloat16``."""

import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.mlperf import callback as cbmod  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


def _trainer(fsdp: bool):
    engine = types.SimpleNamespace(
        module=torch.nn.Linear(2, 2),  # fp32 parameters
        _is_fsdp=lambda: fsdp,
    )
    return types.SimpleNamespace(engine=engine)


def _comm(fsdp: bool) -> str:
    options.load({"primus_diffusion_perf": {"policy": "performance"}})
    options.validate()
    pp.validate()
    pp.apply(pp.resolve(pp.Facts(fsdp=fsdp), {}))  # injects bf16_all_gather: blocks either way
    cb = cbmod.MLPerfCallback.__new__(cbmod.MLPerfCallback)  # _precisions reads no instance state
    return cb._precisions(_trainer(fsdp))["comm"]


def test_performance_without_fsdp_discloses_fp32_comm():
    assert _comm(False) == "fp32"


def test_performance_with_fsdp_discloses_bfloat16_comm():
    assert _comm(True) == "bfloat16"


def test_the_attention_disclosure_follows_the_installed_backend_with_the_key_unset(monkeypatch):
    """With ``primus_diffusion_attention.backend`` unset the disclosure reads the accessor: a shipped default of fp8
    is disclosed when Turbo can serve it, and bfloat16 when it cannot (the run then uses SDPA)."""
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo")

    turbo.reset_installed()
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "fp8")
    cb = cbmod.MLPerfCallback.__new__(cbmod.MLPerfCallback)
    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    assert cb._precisions(_trainer(False))["attn"] == "bfloat16"
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # a fake Turbo imports
    assert cb._precisions(_trainer(False))["attn"] == "fp8"


MXFP6_RECIPE = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}


def _comm_of(fsdp: bool, precision=None, parallel=None) -> str:
    options.load(
        {
            "primus_diffusion_precision": {**MXFP6_RECIPE, **(precision or {})},
            "primus_diffusion_parallel": parallel or {},
        }
    )
    cb = cbmod.MLPerfCallback.__new__(cbmod.MLPerfCallback)
    return cb._precisions(_trainer(fsdp))["comm"]


def test_the_prequantized_gather_discloses_the_packs_on_the_wire_only_when_fsdp_gathers_them():
    gather = {"mxfp6_prequant_gather": True}
    assert _comm_of(True, gather) == "mxfp4"
    assert _comm_of(False, gather) == "fp32"  # no FSDP: nothing is gathered
    assert _comm_of(True) == "fp32"  # the key off: the fp32 module gathers fp32 and reduces fp32


def test_a_bf16_reduce_scatter_is_disclosed_and_is_inert_without_fsdp():
    assert _comm_of(True, parallel={"reduce_dtype": "bfloat16"}) == "bfloat16"
    assert _comm_of(False, parallel={"reduce_dtype": "bfloat16"}) == "fp32"


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_a_bf16_reduce_dtype_with_a_replicated_sharding_is_refused(sharding):
    """The disclosure takes the reduce dtype from ``reduce_dtype`` only where FSDP2 reduces and says fp32 for the replicated
    shardings, so it would say fp32 for a run configured with bfloat16. Refused at setup and at train begin; fp32 and the
    FSDP shardings are not.
    """
    parallel = {"sharding": sharding, "reduce_dtype": "bfloat16"}
    with pytest.raises(ValueError, match=f"reduce_dtype=bfloat16 with sharding: {sharding}"):
        _comm_of(False, parallel=parallel)
    options.load({"primus_diffusion_parallel": parallel})
    with pytest.raises(ValueError, match="reduce_dtype=bfloat16") as refused:
        cbmod.MLPerfCallback._check_reduce_dtype()  # the check on_setup runs before the model is built
    # the reason holds whether or not the DDP hook honours the key (it is the disclosure that says fp32): it does not say
    # that the key does nothing or that the replicated shardings have no reduce
    reason = str(refused.value)
    assert "disclosure" in reason and "fp32" in reason
    # the second sentence of the message starts with a capital
    assert f"sharding: {sharding}. The precision disclosure" in reason
    assert "have none" not in reason and "does nothing" not in reason
    assert _comm_of(False, parallel={"sharding": sharding}) == "fp32"
    assert _comm_of(False, parallel={"sharding": sharding, "reduce_dtype": "float32"}) == "fp32"
    for fsdp_sharding in ("zero2", "zero3"):
        assert _comm_of(True, parallel={"sharding": fsdp_sharding, "reduce_dtype": "bfloat16"}) == "bfloat16"


def test_the_fp8_forward_switch_leaves_the_disclosed_precisions_of_the_a6w4_gather_unchanged():
    """After the switch the gather carries FP8 rows and the same MXFP4 gradient planes: the disclosure is the one without the keys."""
    a6w4 = {"mxfp6_fprop_weight": "mxfp4", "mxfp6_backend": "default", "mxfp6_prequant_gather": True}
    switch = {"fprop_switch_step": 100, "fprop_after_switch": "fp8", "fprop_switch_scaling": "delayed"}
    assert _comm_of(True, {**a6w4, **switch}) == _comm_of(True, a6w4) == "mxfp4"
