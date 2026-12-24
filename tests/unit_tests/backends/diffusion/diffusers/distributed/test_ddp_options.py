###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""DDP hygiene options (one process, no process group): the constructor kwargs, the comm-hook registration and the
validation of ``ddp_bucket_cap_mb`` / ``reduce_dtype``."""

import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn.parallel as nnp  # noqa: E402
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import ddp  # noqa: E402


class _FakeDDP:
    last = None

    def __init__(self, module, **kwargs):
        self.module = module
        self.kwargs = kwargs
        self.hooks = []
        _FakeDDP.last = self

    def register_comm_hook(self, state, hook):
        assert not self.hooks, "torch allows one comm hook"
        self.hooks.append((state, hook))


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)

    def predict(self, x):
        return self.lin(x)


@pytest.fixture
def fake_ddp(monkeypatch):
    monkeypatch.setattr(nnp, "DistributedDataParallel", _FakeDDP)
    _FakeDDP.last = None
    yield _FakeDDP
    options.reset_for_tests()


def _wrap(parallel):
    options.load({"primus_diffusion_parallel": parallel})
    pmesh = types.SimpleNamespace(dp_group="DPGROUP")
    ddp.apply_ddp(_Model(), pmesh, device=None)
    return _FakeDDP.last


def test_defaults_keep_the_constructor_kwargs_and_add_only_gradient_as_bucket_view(fake_ddp):
    got = _wrap({"sharding": "ddp"})
    assert got.kwargs == {
        "process_group": "DPGROUP",
        "broadcast_buffers": False,
        "find_unused_parameters": False,
        "gradient_as_bucket_view": True,
    }
    assert (
        "bucket_cap_mb" not in got.kwargs
    )  # unset: torch keeps its default, including its small first bucket
    assert got.hooks == []  # fp32 reduce: no comm hook


def test_bucket_cap_flows_from_the_yaml(fake_ddp):
    assert _wrap({"sharding": "ddp", "ddp_bucket_cap_mb": 64}).kwargs["bucket_cap_mb"] == 64.0


def test_bf16_reduce_dtype_registers_the_bf16_compress_hook_on_the_dp_group(fake_ddp):
    got = _wrap({"sharding": "zero1", "reduce_dtype": "bfloat16"})
    assert got.hooks == [("DPGROUP", default_hooks.bf16_compress_hook)]


def test_float32_reduce_dtype_registers_no_hook(fake_ddp):
    assert _wrap({"sharding": "ddp", "reduce_dtype": "float32"}).hooks == []


@pytest.mark.parametrize("bad", [0, -1, -0.5, "0", "abc", True, float("nan"), float("inf"), "inf", "-inf"])
def test_bucket_cap_must_be_a_positive_number(bad):
    options.load({"primus_diffusion_parallel": {"ddp_bucket_cap_mb": bad}})
    try:
        with pytest.raises(ValueError, match="ddp_bucket_cap_mb"):
            ddp.validate_sharding("ddp", 1, 1, 1, False)
        with pytest.raises(ValueError, match="ddp_bucket_cap_mb"):
            ddp.validate_sharding("zero3", 1, 1, 1, False)  # checked for every sharding
    finally:
        options.reset_for_tests()


def test_a_bad_reduce_dtype_is_refused_at_setup_under_ddp_and_zero1():
    options.load({"primus_diffusion_parallel": {"reduce_dtype": "float16"}})
    try:
        for sharding in ("ddp", "zero1"):
            with pytest.raises(ValueError, match="reduce_dtype"):
                ddp.validate_sharding(sharding, 1, 1, 1, False)
    finally:
        options.reset_for_tests()


def test_valid_settings_pass_validation():
    options.load({"primus_diffusion_parallel": {"ddp_bucket_cap_mb": 1, "reduce_dtype": "bfloat16"}})
    try:
        ddp.validate_sharding("ddp", 1, 1, 1, False)
        assert ddp.bucket_cap_mb_from_options() == 1.0
    finally:
        options.reset_for_tests()


def test_unset_bucket_cap_validates_to_none():
    options.load({"primus_diffusion_parallel": {}})
    try:
        assert ddp.bucket_cap_mb_from_options() is None
    finally:
        options.reset_for_tests()


def test_bucket_cap_is_ignored_with_a_warning_when_ddp_is_not_applied(caplog):
    options.load({"primus_diffusion_parallel": {"sharding": "zero3", "ddp_bucket_cap_mb": 8}})
    try:
        with caplog.at_level("WARNING"):
            assert ddp.DdpBuildHook().applies(_Model(), None) is False
        assert "ddp_bucket_cap_mb ignored" in caplog.text
    finally:
        options.reset_for_tests()


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_reduce_dtype_is_ignored_with_a_warning_when_ddp_meets_no_mesh(sharding, caplog):
    options.load({"primus_diffusion_parallel": {"sharding": sharding, "reduce_dtype": "bfloat16"}})
    try:
        with caplog.at_level("WARNING"):
            assert ddp.DdpBuildHook().applies(_Model(), None) is False
        assert "reduce_dtype ignored" in caplog.text
    finally:
        options.reset_for_tests()
