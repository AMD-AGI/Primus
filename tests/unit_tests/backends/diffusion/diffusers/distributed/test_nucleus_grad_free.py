###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image declares the modules no gradient reaches (``grad_free_prefixes``): the ``attn.norm_added_q`` of every
block, which the stock attention builds and its processor never applies. One gloo rank on CPU, fp32."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers.metrics import flops as flops_lib  # noqa: E402
from primus.backends.diffusion.diffusers.models.nucleus_image.model import (  # noqa: E402
    PrimusNucleusMoEImageTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker as epw,
)


def _model(seed=0):
    torch.manual_seed(seed)
    model = PrimusNucleusMoEImageTransformer(**epw.ARCH)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():  # diffusers zero-initialises some layers: make every gradient path live
        for p in model.parameters():
            if p.dim() >= 2 or not p.abs().sum():
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return model


def _step(predict, i=0):
    g = torch.Generator().manual_seed(100 + i)
    latents = torch.randn(1, 16, 16, generator=g)
    cond = {"encoder_hidden_states": torch.randn(1, 6, 48, generator=g), "img_shapes": [(1, 4, 4)]}
    predict(latents, torch.full((1,), 0.4), cond).float().pow(2).mean().backward()


def _under(prefixes, model):
    return sorted(n for n, _ in model.named_parameters() if n.startswith(tuple(prefixes)))


def test_the_declaration_names_exactly_the_parameters_that_get_no_gradient():
    model = _model()
    _step(model.predict)
    none = sorted(n for n, p in model.named_parameters() if p.grad is None)
    assert none and none == _under(model.grad_free_prefixes(), model)
    assert none == [f"transformer_blocks.{i}.attn.norm_added_q.weight" for i in range(epw.LAYERS)]
    assert all(p.grad.any() for n, p in model.named_parameters() if n not in none)  # nothing else is dead


def test_the_declared_modules_hold_no_linear_so_a_forward_only_flops_count_is_unchanged():
    model = _model()
    for prefix in model.grad_free_prefixes():
        assert not any(flops_lib.layer_flops(m, 1) for m in model.get_submodule(prefix).modules())
    rules = [("*", 1)]
    plain = flops_lib.matmul_flops(model, rules, default_tokens=1, training=True)
    declared = flops_lib.matmul_flops(
        model, rules, default_tokens=1, training=True, forward_only=model.grad_free_prefixes()
    )
    assert declared == plain


@pytest.fixture
def one_rank(tmp_path):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        yield build_mesh(resolve_dims(1), "cpu")
    finally:
        dist.destroy_process_group()


def test_ddp_passes_step_two_with_the_declaration_and_stops_without_it(one_rank, monkeypatch):
    from primus.backends.diffusion.diffusers.distributed.ddp import apply_ddp

    model = apply_ddp(_model(), one_rank)
    assert model._primus_ddp.find_unused_parameters
    for i in range(3):
        model.zero_grad(set_to_none=True)
        _step(model.predict, i)

    undeclared = _model()
    monkeypatch.setattr(PrimusNucleusMoEImageTransformer, "grad_free_prefixes", lambda self: ())
    undeclared = apply_ddp(undeclared, one_rank)
    assert not undeclared._primus_ddp.find_unused_parameters
    _step(undeclared.predict, 0)
    with pytest.raises(RuntimeError, match="Expected to have finished reduction"):
        _step(undeclared.predict, 1)
