###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The lockstep diagnostic: ``GlobalRngObjective`` makes the hf objective draw from the global RNGs as native does
(CPU, tiny stub model; no native code needed)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusion_parity.flux import GlobalRngObjective, seed_global_rngs  # noqa: E402

from primus.backends.diffusion.diffusers.models.flux.objective import (  # noqa: E402
    FluxMLPerfObjective,
)

B, C, H, L, D, CLIP = 4, 4, 8, 6, 32, 16


class Stub(torch.nn.Module):
    training = True

    def __init__(self):
        super().__init__()
        self.seen = {}

    def pack_latents(self, x):
        return x

    def predict(self, latents, timestep, conditioning, guidance=None):
        self.seen = {"img": latents.clone(), "t": timestep.clone()}
        return 0.5 * latents


def batch():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    return {
        "mean": r(B, C, H, H), "logvar": r(B, C, H, H) * 0.5,
        "conditioning": {"encoder_hidden_states": r(B, L, D), "pooled_projections": r(B, CLIP)},
    }  # fmt: skip


def test_global_rng_objective_ignores_the_loops_generator_and_draws_like_native():
    obj = FluxMLPerfObjective()
    seed_global_rngs(5)
    ref = obj.compute_loss(Stub(), batch(), generator=None).loss  # native's own call: the global RNG
    seed_global_rngs(5)
    other = torch.Generator().manual_seed(999)  # the loop's generator: must not be used
    wrapped = GlobalRngObjective(obj)
    got = wrapped.compute_loss(Stub(), batch(), generator=other).loss
    assert torch.equal(ref, got)
    # the generator was not consumed, and without the wrapper it does change the draw
    assert torch.equal(other.get_state(), torch.Generator().manual_seed(999).get_state())
    seed_global_rngs(5)
    assert not torch.equal(ref, obj.compute_loss(Stub(), batch(), generator=other).loss)


def test_global_rng_objective_forwards_attributes():
    w = GlobalRngObjective(FluxMLPerfObjective())
    assert w.dtype == torch.bfloat16 and callable(w.sample_labels)


def test_seed_global_rngs_uses_the_native_per_rank_formula():
    seed_global_rngs(5, dp_rank=3)
    a = torch.rand(3)
    torch.manual_seed(5 + 300)
    assert torch.equal(a, torch.rand(3))


def test_global_rng_objective_survives_copy():
    import copy

    w = GlobalRngObjective(FluxMLPerfObjective())
    assert copy.deepcopy(w).dtype == torch.bfloat16
