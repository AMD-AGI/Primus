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


def _trainer(fsdp: bool, flat: bool = False):
    engine = types.SimpleNamespace(
        # fp32 parameters; the ``zero1_flat`` model's parameters are bf16 views of the flat buckets
        module=torch.nn.Linear(2, 2).bfloat16() if flat else torch.nn.Linear(2, 2),
        _is_fsdp=lambda: fsdp,
        _is_flat=lambda: flat,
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


def test_mutation_drop_the_fsdp_condition_is_caught(monkeypatch):
    """Mutation: the old code (``!= "off"`` only). The first test must fail under it."""
    from primus.backends.diffusion.diffusers.distributed import fsdp as fsdp_options

    real = cbmod.MLPerfCallback._precisions

    def dropped(self, trainer):  # the disclosure without ``and _is_fsdp()``
        trainer.engine._is_fsdp = lambda: True
        return real(self, trainer)

    monkeypatch.setattr(cbmod.MLPerfCallback, "_precisions", dropped)
    assert fsdp_options.bf16_gather_mode_from_options is not None
    with pytest.raises(AssertionError):
        test_performance_without_fsdp_discloses_fp32_comm()


def test_mutation_inverted_fsdp_condition_is_caught(monkeypatch):
    """Mutation: ``and not _is_fsdp()``. The second test must fail under it."""
    real = cbmod.MLPerfCallback._precisions

    def inverted(self, trainer):
        fsdp = trainer.engine._is_fsdp()
        trainer.engine._is_fsdp = lambda: not fsdp
        return real(self, trainer)

    monkeypatch.setattr(cbmod.MLPerfCallback, "_precisions", inverted)
    with pytest.raises(AssertionError):
        test_performance_with_fsdp_discloses_bfloat16_comm()


MXFP6_RECIPE = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}


def _comm_of(fsdp: bool, precision=None, parallel=None, flat: bool = False) -> str:
    options.load(
        {
            "primus_diffusion_precision": {**MXFP6_RECIPE, **(precision or {})},
            "primus_diffusion_parallel": parallel or {},
        }
    )
    cb = cbmod.MLPerfCallback.__new__(cbmod.MLPerfCallback)
    return cb._precisions(_trainer(fsdp, flat))["comm"]


def test_the_prequantized_gather_discloses_the_packs_on_the_wire_only_when_fsdp_gathers_them():
    gather = {"mxfp6_prequant_gather": True}
    assert _comm_of(True, gather) == "mxfp4"
    assert _comm_of(False, gather) == "fp32"  # no FSDP: nothing is gathered
    assert _comm_of(True) == "fp32"  # the key off: the fp32 module gathers fp32 and reduces fp32


def test_a_bf16_reduce_scatter_is_disclosed_and_is_inert_without_fsdp():
    assert _comm_of(True, parallel={"reduce_dtype": "bfloat16"}) == "bfloat16"
    assert _comm_of(False, parallel={"reduce_dtype": "bfloat16"}) == "fp32"


def test_a_zero1_flat_run_discloses_its_bf16_reduce_and_is_inert_at_one_rank():
    flat = {"sharding": "zero1_flat", "reduce_dtype": "bfloat16"}
    # the bf16 buckets and the bf16 reduce-scatter
    assert _comm_of(False, None, flat, flat=True) == "bfloat16"
    # one rank builds no buckets: nothing is gathered, the module's own fp32 parameters are the comm dtype
    assert _comm_of(False, None, flat, flat=False) == "fp32"


def test_the_zero1_flat_planes_gather_discloses_the_packs_on_the_wire():
    flat = {"sharding": "zero1_flat", "reduce_dtype": "bfloat16"}
    gather = {"mxfp6_prequant_gather": True}
    assert _comm_of(False, gather, flat, flat=True) == "mxfp4"
    # one rank builds no buckets: nothing is gathered, the module's own fp32 parameters are the comm dtype
    assert _comm_of(False, gather, flat, flat=False) == "fp32"
