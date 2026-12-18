###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import primus.backends.megatron.patches.turbo_vk_wgrad_accum_launch_patches as mod

CUS = 256


def _ctx(**args):
    defaults = dict(use_turbo_grouped_gemm=True, turbo_grouped_gemm_wgrad_accum_fusion=True)
    defaults.update(args)
    return SimpleNamespace(extra={"args": SimpleNamespace(**defaults)})


@pytest.fixture(autouse=True)
def _args(monkeypatch):
    monkeypatch.setattr(mod, "get_args", lambda ctx: ctx.extra["args"])


class _Kernel:
    """A Triton JIT function's launch: records the grid and the launch arguments."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return run


def _fake_turbo(monkeypatch, *, gfx950=True, has_launch=False):
    calls = []

    def orig(lhs, rhs, group_offs, *, num_cu=None, work_steal=False, **kwargs):
        calls.append(dict(num_cu=num_cu, work_steal=work_steal, **kwargs))
        return "orig"

    gk = ModuleType("primus_turbo.triton.grouped_gemm.grouped_gemm_kernel")
    gk.grouped_gemm_variable_k_triton_kernel = orig
    gk._grouped_variable_k_gemm_kernel = _Kernel()
    gk._get_gg_bf16_vk_config = lambda *a: (256, 256, 32, 4, ".ca", ".ca", 3, 32)
    if has_launch:
        gk._get_gg_bf16_vk_accum_launch = lambda *a: None
    impl = ModuleType("primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl")
    impl.grouped_gemm_variable_k_triton_kernel = orig
    utils = ModuleType("primus_turbo.pytorch.core.utils")
    utils.get_num_cus = lambda: CUS
    utils.is_gfx950 = lambda: gfx950
    helper = ModuleType("primus_turbo.triton.grouped_gemm.grouped_gemm_helper")
    helper.NUM_XCDS = 8
    knobs = ModuleType("primus_turbo.triton.utils.triton_knobs_helper")
    knobs.scoped_amd_knobs = lambda f: f
    for name in (
        "primus_turbo",
        "primus_turbo.pytorch",
        "primus_turbo.pytorch.core",
        "primus_turbo.pytorch.kernels",
        "primus_turbo.triton",
        "primus_turbo.triton.grouped_gemm",
        "primus_turbo.triton.utils",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    grouped = ModuleType("primus_turbo.pytorch.kernels.grouped_gemm")
    grouped.grouped_gemm_impl = impl
    sys.modules["primus_turbo.triton.grouped_gemm"].grouped_gemm_kernel = gk
    for name, m in (
        ("primus_turbo.pytorch.kernels.grouped_gemm", grouped),
        ("primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl", impl),
        ("primus_turbo.triton.grouped_gemm.grouped_gemm_kernel", gk),
        ("primus_turbo.pytorch.core.utils", utils),
        ("primus_turbo.triton.grouped_gemm.grouped_gemm_helper", helper),
        ("primus_turbo.triton.utils.triton_knobs_helper", knobs),
    ):
        monkeypatch.setitem(sys.modules, name, m)
    return gk, impl, orig, calls


def _operands(G=4, out_m=512, out_n=384, rows=1000, out_dtype=torch.float32):
    lhs = torch.zeros(rows, out_m, dtype=torch.bfloat16)
    rhs = torch.zeros(rows, out_n, dtype=torch.bfloat16)
    offs = torch.zeros(G + 1, dtype=torch.int64)
    out = torch.zeros(G, out_m, out_n, dtype=out_dtype)
    return lhs, rhs, offs, out


def test_condition_follows_the_fusion_switch():
    assert mod._fusion_on(_ctx().extra["args"])
    assert not mod._fusion_on(_ctx(turbo_grouped_gemm_wgrad_accum_fusion=False).extra["args"])
    assert not mod._fusion_on(_ctx(use_turbo_grouped_gemm=False).extra["args"])
    null = _ctx(turbo_grouped_gemm_wgrad_accum_fusion=None, gradient_accumulation_fusion=True)
    assert mod._fusion_on(null.extra["args"])
    assert not mod._fusion_on(_ctx(turbo_grouped_gemm_wgrad_accum_fusion=None).extra["args"])


def test_fp32_accumulation_runs_two_ctas_per_cu(monkeypatch):
    gk, impl, orig, calls = _fake_turbo(monkeypatch)
    mod.patch_turbo_vk_wgrad_accum_launch(_ctx())
    assert impl.grouped_gemm_variable_k_triton_kernel is gk.grouped_gemm_variable_k_triton_kernel is not orig

    lhs, rhs, offs, out = _operands()
    assert gk.grouped_gemm_variable_k_triton_kernel(lhs, rhs, offs, beta=1.0, out=out) is out
    assert not calls
    ((grid, args, kwargs),) = gk._grouped_variable_k_gemm_kernel.launches
    assert grid == (2 * CUS,) and kwargs["NUM_SMS"] == 2 * CUS
    assert (kwargs["BLOCK_SIZE_M"], kwargs["BLOCK_SIZE_N"], kwargs["BLOCK_SIZE_K"]) == (128, 128, 64)
    assert (kwargs["num_warps"], kwargs["num_stages"], kwargs["waves_per_eu"]) == (4, 2, 2)
    assert kwargs["BETA_IS_ONE"] is True and kwargs["IS_FP8"] is False
    assert args[2] is out and args[6:9] == (4, 512, 384)


@pytest.mark.parametrize(
    "call",
    [
        dict(beta=0.0),  # overwrite
        dict(beta=1.0, out_dtype=torch.bfloat16),  # a 16-bit main_grad
        dict(beta=1.0, out_n=2880),  # a partial last N tile
        dict(beta=1.0, work_steal=True),
        dict(beta=1.0, num_cu=64),  # a capped grid
    ],
    ids=["overwrite", "bf16_out", "partial_n_tile", "work_steal", "num_cu"],
)
def test_other_calls_go_to_turbo(monkeypatch, call):
    gk, _, _, calls = _fake_turbo(monkeypatch)
    mod.patch_turbo_vk_wgrad_accum_launch(_ctx())
    lhs, rhs, offs, out = _operands(
        out_n=call.pop("out_n", 384), out_dtype=call.pop("out_dtype", torch.float32)
    )
    beta = call.pop("beta")
    assert gk.grouped_gemm_variable_k_triton_kernel(lhs, rhs, offs, beta=beta, out=out, **call) == "orig"
    assert len(calls) == 1 and calls[0]["beta"] == beta
    assert not gk._grouped_variable_k_gemm_kernel.launches


@pytest.mark.parametrize(
    "kw", [dict(has_launch=True), dict(gfx950=False)], ids=["turbo_has_it", "not_gfx950"]
)
def test_not_patched(monkeypatch, kw):
    gk, impl, orig, _ = _fake_turbo(monkeypatch, **kw)
    mod.patch_turbo_vk_wgrad_accum_launch(_ctx())
    assert (
        gk.grouped_gemm_variable_k_triton_kernel is orig
        and impl.grouped_gemm_variable_k_triton_kernel is orig
    )


def test_applying_twice_wraps_once(monkeypatch):
    gk, _, _, _ = _fake_turbo(monkeypatch)
    mod.patch_turbo_vk_wgrad_accum_launch(_ctx())
    first = gk.grouped_gemm_variable_k_triton_kernel
    mod.patch_turbo_vk_wgrad_accum_launch(_ctx())
    assert gk.grouped_gemm_variable_k_triton_kernel is first
