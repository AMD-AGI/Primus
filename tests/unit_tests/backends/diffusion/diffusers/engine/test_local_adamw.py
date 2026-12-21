###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``optimizer.impl: local_shard`` against the native ``LocalShardAdamW`` and ``torch.optim.AdamW`` (CPU)."""

import copy

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.engine.engine import EngineConfig  # noqa: E402
from primus.backends.diffusion.diffusers.engine.local_adamw import (  # noqa: E402
    LocalShardAdamW,
    clip_grads_with_norm_local_,
)

KW = dict(lr=1e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01)


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4))


def _train(model, opt, steps, start=0):
    for i in range(start, start + steps):
        g = torch.Generator().manual_seed(100 + i)
        x = torch.randn(5, 8, generator=g)
        opt.zero_grad(set_to_none=True)
        model(x).pow(2).mean().backward()
        opt.step()


def _equal(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def _native_cls():
    # native module has no dependencies beyond torch; skip if the native package cannot be imported here
    mod = pytest.importorskip("primus.backends.diffusion.optim.flux_local_adamw")
    return mod.LocalShardAdamW


def test_bitwise_equal_to_native():
    """Drift guard: hf's port is a copy of the native class, so on plain tensors the two are the same code. The
    evidence that the local-shard update equals DTensor dispatch (and the native class on real shards) is
    ``distributed/test_local_adamw_fsdp_cpu.py``."""
    a, b = _model(), _model()
    oa = LocalShardAdamW(a.parameters(), **KW)
    ob = _native_cls()(b.parameters(), **KW)
    _train(a, oa, 6)
    _train(b, ob, 6)
    assert _equal(a, b)
    for pa, pb in zip(a.parameters(), b.parameters()):
        for k in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(oa.state[pa][k], ob.state[pb][k])


def test_close_to_torch_adamw():
    a, b = _model(), _model()
    _train(a, LocalShardAdamW(a.parameters(), **KW), 6)
    _train(b, torch.optim.AdamW(b.parameters(), **KW), 6)
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)


def test_state_dict_resume_is_exact_and_interchangeable():
    full, half = _model(), _model()
    of = LocalShardAdamW(full.parameters(), **KW)
    _train(full, of, 6)
    oh = LocalShardAdamW(half.parameters(), **KW)
    _train(half, oh, 3)
    sd_opt, sd_model = copy.deepcopy(oh.state_dict()), copy.deepcopy(half.state_dict())
    resumed = _model()
    resumed.load_state_dict(sd_model)
    orr = LocalShardAdamW(resumed.parameters(), **KW)
    orr.load_state_dict(sd_opt)
    _train(resumed, orr, 3, start=3)
    assert _equal(full, resumed)
    # the layout is torch.optim.AdamW's: a state_dict loads across implementations
    other = torch.optim.AdamW(_model().parameters(), **KW)
    other.load_state_dict(sd_opt)
    assert set(other.state_dict()["state"][0]) == {"step", "exp_avg", "exp_avg_sq"}


def test_clip_local_matches_torch_clip():
    a, b = _model(), _model()
    for m in (a, b):
        m(torch.ones(3, 8)).sum().mul(50).backward()
    pa, pb = list(a.parameters()), list(b.parameters())
    total = torch.nn.utils.get_total_norm([p.grad for p in pa], 2.0)
    clip_grads_with_norm_local_(pa, 1.0, total)
    torch.nn.utils.clip_grad_norm_(pb, 1.0)
    for p, q in zip(pa, pb):
        torch.testing.assert_close(p.grad, q.grad)


def test_engine_config_option():
    assert EngineConfig.from_sections({}).optimizer_impl == "torch"
    assert EngineConfig.from_sections({"optimizer": {"impl": "local_shard"}}).optimizer_impl == "local_shard"
    for ok in ("fused", "auto"):  # added by the perf policy
        assert EngineConfig.from_sections({"optimizer": {"impl": ok}}).optimizer_impl == ok
    with pytest.raises(ValueError, match="optimizer.impl"):
        EngineConfig.from_sections({"optimizer": {"impl": "foreach"}})


def test_impl_is_a_public_key():
    from primus.backends.diffusion.diffusers import args

    args.validate_public_keys({"optimizer": {"impl": "local_shard"}})
