###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Gradient clipping across parameters on several device meshes (plain tensors stand in for the mesh groups, CPU)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers.engine import engine as eng  # noqa: E402


def _params(*grads):
    out = []
    for g in grads:
        p = torch.nn.Parameter(torch.zeros_like(g))
        p.grad = g.clone()
        out.append(p)
    return out


def test_a_plain_gradient_set_is_one_group():
    ps = _params(torch.ones(3), torch.ones(2))
    assert len(eng._mesh_groups(ps)) == 1


def test_a_parameter_without_a_gradient_is_left_out():
    ps = _params(torch.ones(3))
    ps.append(torch.nn.Parameter(torch.zeros(2)))
    assert sum(len(g) for g in eng._mesh_groups(ps).values()) == 1


def test_plain_gradients_next_to_dtensor_gradients_are_refused():
    class _Sharded(torch.Tensor):
        device_mesh = object()

    plain, sharded = _params(torch.ones(2))[0], _params(torch.ones(2))[0]
    sharded.grad = torch.ones(2).as_subclass(_Sharded)
    with pytest.raises(ValueError, match="plain tensor gradients next to DTensor"):
        eng._mesh_groups([plain, sharded])
    assert len(eng._mesh_groups([sharded])) == 1  # sharded gradients alone are fine


def test_the_mixed_norm_is_the_global_norm_of_every_gradient():
    a, b = _params(torch.tensor([3.0, 0.0])), _params(torch.tensor([0.0, 4.0]))
    groups = {"mesh_a": a, "mesh_b": b}
    assert float(eng._mixed_mesh_norm(groups)) == pytest.approx(5.0)


def test_the_mixed_clip_scales_every_group_by_the_same_coefficient_like_the_stock_clip():
    g1, g2 = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 4.0])
    a, b = _params(g1), _params(g2)
    total = eng._mixed_mesh_clip({"mesh_a": a, "mesh_b": b}, 1.0)
    ref = _params(g1, g2)
    ref_total = torch.nn.utils.clip_grad_norm_(ref, 1.0)
    assert float(total) == pytest.approx(float(ref_total))
    assert torch.allclose(a[0].grad, ref[0].grad) and torch.allclose(b[0].grad, ref[1].grad)


def test_nothing_is_clipped_below_the_maximum():
    a, b = _params(torch.tensor([0.3, 0.0])), _params(torch.tensor([0.0, 0.4]))
    eng._mixed_mesh_clip({"mesh_a": a, "mesh_b": b}, 10.0)
    assert torch.allclose(a[0].grad, torch.tensor([0.3, 0.0])) and torch.allclose(
        b[0].grad, torch.tensor([0.0, 0.4])
    )


def test_a_mutant_that_clips_each_group_alone_is_caught():
    g1, g2 = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 4.0])
    a, b = _params(g1), _params(g2)
    for grp in (a, b):  # the mutant: every group clipped by its own norm
        torch.nn.utils.clip_grad_norm_(grp, 1.0)
    ref = _params(g1, g2)
    torch.nn.utils.clip_grad_norm_(ref, 1.0)
    assert not torch.allclose(a[0].grad, ref[0].grad)
