###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``expert_backend: bmm`` at ``ep_size`` 1 for expert-choice routing : the batched-matmul experts equal the diffusers
per-expert loop (CPU, fp32). GPU speed is not measured here."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_ep_unit import (  # noqa: E402,F401
    _load,
    _model,
)


def _layer_run(layer, seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden = layer.hidden_size
    x = torch.randn(1, 16, hidden, generator=g).requires_grad_()
    unmod = torch.randn(1, 16, hidden, generator=g)
    t = torch.randn(1, hidden, generator=g)
    for p in layer.parameters():
        p.grad = None
    y = layer(x, unmod, t)
    (y * torch.randn_like(y, generator=g)).sum().backward()
    return (
        y.detach(),
        x.grad.clone(),
        {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None},
    )


def _compare(layer):
    ref = _layer_run(layer)
    ep.apply_bmm_experts(type("M", (), {"ep_plan": lambda self: [layer]})())
    got = _layer_run(layer)
    torch.testing.assert_close(got[0], ref[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got[1], ref[1], rtol=1e-5, atol=1e-6)
    assert set(got[2]) == set(ref[2])
    for n in ref[2]:
        torch.testing.assert_close(got[2][n], ref[2][n], rtol=1e-4, atol=1e-6)


def _moe_layer():
    return _model().ep_plan()[0]


def test_bmm_experts_equal_the_diffusers_loop_forward_and_gradients():
    layer = _moe_layer()
    assert type(layer.experts) is not ep.PrimusBmmExperts
    _compare(layer)
    assert type(layer.experts) is ep.PrimusBmmExperts


def test_mutant_swapped_gate_and_up_halves_are_caught(monkeypatch):
    def forward(self, x, num_tokens_per_expert):
        batch = x.reshape(self.num_experts, x.shape[0] // self.num_experts, x.shape[-1])
        up, gate = torch.bmm(batch, self.gate_up_proj).chunk(2, dim=-1)  # wrong
        return torch.bmm(F.silu(gate) * up, self.down_proj).reshape(x.shape[0], -1)

    monkeypatch.setattr(ep.PrimusBmmExperts, "forward", forward)
    with pytest.raises(AssertionError):
        _compare(_moe_layer())


def test_the_build_hook_applies_only_to_an_explicit_bmm_at_ep1_with_expert_choice(fresh_options):
    model = _model()
    hook = ep.BmmExpertsBuildHook()
    _load()
    assert not hook.applies(model, None)  # default: the diffusers loop stays
    _load(primus_diffusion_moe={"expert_backend": "bmm"})
    assert hook.applies(model, None)
    hook.apply(model, None)
    assert all(type(layer.experts) is ep.PrimusBmmExperts for layer in model.ep_plan())
    _load(primus_diffusion_moe={"router": "token_choice", "expert_backend": "loop"})
    assert not hook.applies(model, None)
