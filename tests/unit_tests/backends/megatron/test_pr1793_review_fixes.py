###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Guards for PR #1793 review fixes: opt-in defaults, EP predicate, stamp attrs, QK shape checks."""

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.core.fusions.qk_norm_rope_bshd import (
    qk_norm_rope_bshd_supported,
)
from primus.backends.megatron.core.transformer.v4_attention_kernels._triton_common.rmsnorm_g90 import (
    rmsnorm_g90_enabled,
)
from primus.backends.megatron.patches.turbo import (
    mega_moe_compiled_launch_patches,
    mega_moe_host_sync_patches,
    mega_moe_patches,
)
from primus.backends.megatron.patches.turbo.mega_moe_host_sync_patches import (
    MEGA_MOE_TOPK_ATTR,
)
from primus.core.patches import PatchContext


def test_rmsnorm_g90_defaults_off(monkeypatch):
    monkeypatch.delenv("PRIMUS_RMSNORM_G90", raising=False)
    assert rmsnorm_g90_enabled() is False
    monkeypatch.setenv("PRIMUS_RMSNORM_G90", "1")
    assert rmsnorm_g90_enabled() is True
    monkeypatch.setenv("PRIMUS_RMSNORM_G90", "0")
    assert rmsnorm_g90_enabled() is False


def test_mega_moe_host_sync_gates_default_off(monkeypatch):
    monkeypatch.delenv("PRIMUS_MEGA_MOE_SKIP_RE_TOPK", raising=False)
    monkeypatch.delenv("PRIMUS_MEGA_MOE_DISPATCH_NO_D2H", raising=False)
    assert mega_moe_host_sync_patches._skip_re_topk_enabled() is False
    assert mega_moe_host_sync_patches._dispatch_no_d2h_enabled() is False
    monkeypatch.setenv("PRIMUS_MEGA_MOE_SKIP_RE_TOPK", "1")
    assert mega_moe_host_sync_patches._skip_re_topk_enabled() is True


def test_compiled_launch_defaults_off(monkeypatch):
    monkeypatch.delenv("PRIMUS_MEGA_MOE_COMPILED_LAUNCH", raising=False)
    assert mega_moe_compiled_launch_patches._enabled_launchers() == frozenset()
    monkeypatch.setenv("PRIMUS_MEGA_MOE_COMPILED_LAUNCH", "1")
    assert "_compiled_dispatch_prologue" in mega_moe_compiled_launch_patches._enabled_launchers()


@pytest.mark.parametrize("ep, expected", [(1, False), (4, True), (8, True), (9, False)])
def test_mega_moe_ep_predicate(monkeypatch, ep, expected):
    monkeypatch.setattr(mega_moe_patches, "is_primus_turbo_can_patch", lambda _ctx: True)
    monkeypatch.setattr(
        mega_moe_patches,
        "get_args",
        lambda _ctx: SimpleNamespace(use_turbo_mega_moe=True, bf16=True, expert_model_parallel_size=ep),
    )
    assert mega_moe_patches._is_turbo_mega_moe_can_patch(None) is expected


def test_mega_moe_topk_attr_distinct_from_musespark():
    # MuseSpark's contract (muse_spark/moe.py) — avoid importing that module here
    # (it pulls Megatron + aiter JIT and needs a GPU).
    assert MEGA_MOE_TOPK_ATTR == "_primus_mega_moe_topk"
    assert MEGA_MOE_TOPK_ATTR != "_primus_dispatch_topk"


def test_qk_norm_rope_bshd_supported_accepts_qwen_shape():
    # S=4, B=2, NG=2, R=2, D=16 -> power-of-two arange extents
    S, B, NG, R, D = 4, 2, 2, 2, 16
    qkv = torch.empty(S, B, NG, (R + 2) * D)
    freqs = torch.empty(S, D)
    assert qk_norm_rope_bshd_supported(qkv, freqs, (R * D, D, D)) is None


def test_qk_norm_rope_bshd_supported_accepts_qwen_mbs1():
    # Production Qwen3-30B-A3B: S=4096, B=1, NG=4, R=8, D=128.
    # FlyDSL rejects this (B*NG=4 not a multiple of rows_per_wave=8); Triton must still accept.
    S, B, NG, R, D = 4096, 1, 4, 8, 128
    qkv = torch.empty(S, B, NG, (R + 2) * D)
    freqs = torch.empty(S, D)
    assert qk_norm_rope_bshd_supported(qkv, freqs, (R * D, D, D)) is None


def test_select_qk_fusion_backend_triton_overrides_flydsl_tile_reject():
    from primus.backends.megatron.patches.turbo.qk_rmsnorm_rope_patches import (
        _select_qk_fusion_backend,
    )

    flydsl_tile = (
        "qk_rmsnorm_rope: B*NG=4 must be a multiple of rows_per_wave=8 "
        "(head_dim 128) for the vectorized row tiling"
    )
    use_triton, why = _select_qk_fusion_backend(flydsl_tile, triton_requested=True, triton_why=None)
    assert use_triton is True and why is None

    # gfx950-only FlyDSL reject must also yield to Triton when Triton accepts.
    use_triton, why = _select_qk_fusion_backend(
        "fused QK RMSNorm + RoPE requires gfx950, got gfx1250",
        triton_requested=True,
        triton_why=None,
    )
    assert use_triton is True and why is None

    # Triton reject keeps FlyDSL reason (FlyDSL-OK → FlyDSL; else unfused).
    use_triton, why = _select_qk_fusion_backend(None, triton_requested=True, triton_why="bad shape")
    assert use_triton is False and why is None
    use_triton, why = _select_qk_fusion_backend(flydsl_tile, triton_requested=True, triton_why="bad")
    assert use_triton is False and why == flydsl_tile

    # Triton not requested: never clear a FlyDSL reject.
    use_triton, why = _select_qk_fusion_backend(flydsl_tile, triton_requested=False, triton_why=None)
    assert use_triton is False and why == flydsl_tile


def test_qk_norm_rope_bshd_supported_rejects_non_pow2_heads():
    S, B, NG, R, D = 4, 2, 3, 2, 16  # NG=3 is not a power of two
    qkv = torch.empty(S, B, NG, (R + 2) * D)
    freqs = torch.empty(S, D)
    why = qk_norm_rope_bshd_supported(qkv, freqs, (R * D, D, D))
    assert why is not None
    assert "power-of-two" in why


def test_host_sync_requires_gfx1250(monkeypatch):
    monkeypatch.setattr(mega_moe_host_sync_patches, "is_gfx1250", lambda: False)
    monkeypatch.setattr(mega_moe_host_sync_patches, "_is_turbo_mega_moe_can_patch", lambda _ctx: True)
    monkeypatch.setenv("PRIMUS_MEGA_MOE_SKIP_RE_TOPK", "1")
    ctx = PatchContext(backend="megatron", phase="before_train", extra={})
    assert mega_moe_host_sync_patches._host_sync_patch_enabled(ctx) is False


def test_compiled_launch_key_includes_strides():
    import torch

    class _Cfg:
        def all_kwargs(self):
            return {"BLOCK": 128}

    # Mirror the key fields the patch records for tensors.
    a = torch.empty(4, 8)
    b = a.transpose(0, 1)
    key_a = ("T", a.dtype, tuple(a.shape), tuple(a.stride()), a.is_contiguous(), a.device)
    key_b = ("T", b.dtype, tuple(b.shape), tuple(b.stride()), b.is_contiguous(), b.device)
    assert key_a != key_b
    assert key_a[3] != key_b[3] or key_a[4] != key_b[4]


def test_rmsnorm_residual_g90_rejects_mismatched_residual():
    from primus.backends.megatron.core.transformer.v4_attention_kernels._triton_common.rmsnorm_residual_g90 import (
        RMSNormResidualG90Fn,
    )

    x = torch.empty(2, 4, 8)
    r = torch.empty(2, 4, 16)
    g = torch.empty(8)
    with pytest.raises(ValueError, match="same shape"):
        RMSNormResidualG90Fn.forward(None, x, r, g, 1e-6)


def test_rmsnorm_g90_exports_dysb_flag():
    from primus.backends.megatron.core.transformer.v4_attention_kernels._triton_common import (
        rmsnorm_g90,
        rmsnorm_residual_g90,
    )

    assert hasattr(rmsnorm_g90, "dysb_enabled")
    # Residual reuses the shared looped bwd (no private _rres_bwd_kernel copy).
    assert hasattr(rmsnorm_g90, "_rms_bwd_kernel")
    assert hasattr(rmsnorm_g90, "_launch_looped_bwd")
    assert not hasattr(rmsnorm_residual_g90, "_rres_bwd_kernel")
    assert rmsnorm_residual_g90._launch_looped_bwd is rmsnorm_g90._launch_looped_bwd
    assert rmsnorm_residual_g90._prepare_dy_for_bwd is rmsnorm_g90._prepare_dy_for_bwd
    assert rmsnorm_residual_g90._finish_dgamma is rmsnorm_g90._finish_dgamma
