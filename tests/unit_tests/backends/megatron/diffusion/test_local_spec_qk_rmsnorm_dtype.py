###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The local specs' QK RMSNorm keeps bf16 q/k bf16 under the diffusion autocast.

``flux_forward_step_func`` runs the model under ``torch.autocast("cuda", bf16)``,
where ``rms_norm`` is on autocast's fp32 list. With ``torch.nn.RMSNorm`` as the
local spec's QK norm, q/k left the norm as fp32 while v stayed bf16, and
Primus-Turbo flash attention raised "No compatible backend found for
FlashAttnDenseDispatcher" on the first step of every ``*_local_spec_*`` Flux recipe.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from megatron.core.transformer.torch_norm import WrappedTorchNorm  # noqa: E402

from primus.backends.megatron.core.extensions.primus_turbo_local_spec import (  # noqa: E402
    InputDtypeRMSNorm,
    LocalQKRMSNorm,
    PrimusTurboFloat8LocalSpecProvider,
    PrimusTurboLocalSpecProvider,
    PrimusTurboMXFP4LocalSpecProvider,
)

PROVIDERS = (
    PrimusTurboLocalSpecProvider,
    PrimusTurboFloat8LocalSpecProvider,
    PrimusTurboMXFP4LocalSpecProvider,
)
CONFIG = SimpleNamespace(
    layernorm_zero_centered_gamma=False,
    persist_layer_norm=False,
    sequence_parallel=False,
    memory_efficient_layer_norm=False,
)


@pytest.mark.parametrize("provider", PROVIDERS, ids=lambda p: p.__name__)
def test_qk_rmsnorm_spec(provider):
    assert provider().layer_norm(rms_norm=True, for_qk=True) is LocalQKRMSNorm
    # Everything else is LocalSpecProvider's choice, unchanged.
    assert provider().layer_norm(rms_norm=True, for_qk=False) is WrappedTorchNorm


@pytest.mark.parametrize(
    "flag",
    [
        "layernorm_zero_centered_gamma",
        "persist_layer_norm",
        "sequence_parallel",
        "memory_efficient_layer_norm",
    ],
)
def test_unsupported_norm_options_are_rejected(flag):
    # Same fail-fast asserts as WrappedTorchNorm, which the QK norm replaced.
    config = SimpleNamespace(**{**vars(CONFIG), flag: True})
    with pytest.raises(AssertionError):
        LocalQKRMSNorm(config, hidden_size=128)


def _qk_like(head_dim=128):
    # A query slice of a fused QKV projection, as _split_qkv produces it (non-contiguous).
    mixed = torch.randn(64, 4, 6, 3 * head_dim, device="cuda", dtype=torch.bfloat16)
    return torch.split(mixed, [head_dim] * 3, dim=3)[0]


def test_autocast_keeps_bf16_and_matches_torch_rmsnorm():
    q = _qk_like()
    norm = LocalQKRMSNorm(CONFIG, hidden_size=q.shape[-1], eps=1e-6).cuda().bfloat16()
    assert isinstance(norm, InputDtypeRMSNorm) and isinstance(norm, torch.nn.RMSNorm)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    ref = torch.nn.RMSNorm(q.shape[-1], eps=1e-6).cuda().bfloat16()
    ref.load_state_dict(norm.state_dict())  # same parameter names as torch.nn.RMSNorm

    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref_out = ref(q)
        out = norm(q)
    # The failure mode: autocast runs rms_norm in fp32 and returns fp32.
    assert ref_out.dtype == torch.float32
    assert out.dtype == torch.bfloat16
    # Same fp32 computation, rounded once to bf16.
    torch.testing.assert_close(out, ref_out.to(torch.bfloat16), rtol=0, atol=0)

    # Outside autocast it is exactly torch.nn.RMSNorm.
    torch.testing.assert_close(norm(q), ref(q), rtol=0, atol=0)


def test_autocast_compiled_and_backward():
    q = _qk_like().detach().requires_grad_(True)
    norm = LocalQKRMSNorm(CONFIG, hidden_size=q.shape[-1], eps=1e-6).cuda().bfloat16()
    compiled = torch.compile(norm)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = compiled(q)
    assert out.dtype == torch.bfloat16
    out.float().square().sum().backward()
    assert q.grad is not None and q.grad.dtype == torch.bfloat16
    assert norm.weight.grad is not None and norm.weight.grad.dtype == torch.bfloat16
