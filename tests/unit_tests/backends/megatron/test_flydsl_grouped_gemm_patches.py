###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches.turbo import flydsl_grouped_gemm_patches as patch


def _import_turbo():
    """``primus_turbo.pytorch``, or a skip where it is missing or its import needs a GPU (RuntimeError)."""
    try:
        import primus_turbo.pytorch as turbo
    except ImportError as e:
        pytest.skip(f"Primus-Turbo not importable: {e}")
    except RuntimeError as e:
        if torch.cuda.is_available():
            raise
        pytest.skip(f"Primus-Turbo not importable without a GPU: {e}")
    return turbo


@pytest.mark.parametrize(
    ("cap", "num_local_experts", "gfx1250", "expected"),
    [
        (64, 128, True, 128),
        (64, 160, True, 160),
        (64, 161, True, None),
        (64, 64, True, None),
        (64, 32, True, None),
        (64, 128, False, None),
        (128, 128, True, None),
    ],
)
def test_raised_max_groups(cap, num_local_experts, gfx1250, expected):
    assert patch.raised_max_groups(cap, num_local_experts, gfx1250) == expected


def test_local_experts():
    assert patch.local_experts(SimpleNamespace(num_experts=128, expert_model_parallel_size=4)) == 32
    assert patch.local_experts(SimpleNamespace(num_experts=128, expert_model_parallel_size=1)) == 128
    assert patch.local_experts(SimpleNamespace(num_experts=None, expert_model_parallel_size=1)) == 0


@pytest.mark.parametrize(
    ("gfx1250", "own_cap", "expected", "warned"),
    [(True, 256, 64, False), (True, 96, 64, True), (True, None, 128, False), (False, 256, 64, True)],
)
def test_leaves_a_turbo_with_its_own_gfx1250_cap_alone(monkeypatch, gfx1250, own_cap, expected, warned):
    """128 local experts: on gfx1250 a Primus-Turbo with MAX_G_GFX1250 keeps its caps (and is warned about when
    128 is over it), one without gets MAX_G raised; elsewhere MAX_G decides, and 128 is over it."""
    _import_turbo()
    from primus_turbo.pytorch.core import utils as turbo_utils
    from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_impl

    backend = (
        SimpleNamespace(MAX_G=64) if own_cap is None else SimpleNamespace(MAX_G=64, MAX_G_GFX1250=own_cap)
    )
    warnings = []
    monkeypatch.setattr(grouped_gemm_impl, "GroupedGEMMVariableKFlyDSLBackend", backend, raising=False)
    monkeypatch.setattr(turbo_utils, "is_gfx1250", lambda: gfx1250)
    monkeypatch.setattr(patch, "warning_rank_0", warnings.append)
    monkeypatch.setattr(
        patch, "get_args", lambda ctx: SimpleNamespace(num_experts=512, expert_model_parallel_size=4)
    )
    patch.patch_flydsl_grouped_gemm_max_groups(None)
    assert backend.MAX_G == expected
    assert bool(warnings) is warned


def test_flydsl_grouped_gemm_over_64_experts(monkeypatch):
    turbo = _import_turbo()
    from primus_turbo.pytorch.core.utils import is_gfx1250
    from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_impl

    if not torch.cuda.is_available() or not is_gfx1250():
        pytest.skip("needs gfx1250")
    # Primus-Turbo 4c74631's gfx1250 forward rejects groups that average 64 rows or fewer
    G, rows, K, N = 128, 128, 1024, 1024
    backend = grouped_gemm_impl.GroupedGEMMVariableKFlyDSLBackend
    monkeypatch.setattr(backend, "MAX_G", patch.raised_max_groups(backend.MAX_G, G, True))
    monkeypatch.setenv("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", "bf16:flydsl")

    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(G * rows, K, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16, generator=gen) / K**0.5
    dy = torch.randn(G * rows, N, device="cuda", dtype=torch.bfloat16, generator=gen)
    group_lens = torch.full((G,), rows, dtype=torch.int64, device="cuda")
    xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    turbo.ops.grouped_gemm(xg, wg, group_lens, trans_b=True).backward(dy)

    xs, dys = x.view(G, rows, K).float(), dy.view(G, rows, N).float()
    ref_dw = torch.bmm(dys.transpose(1, 2), xs)
    ref_dx = torch.bmm(dys, w.float()).view(G * rows, K)
    torch.testing.assert_close(wg.grad.float(), ref_dw, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(xg.grad.float(), ref_dx, rtol=2e-2, atol=2e-2)
