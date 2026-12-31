###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A keep key with LoRA and Inductor on a GPU: the gradients equal those of the same compiled graph that recomputes everything.

The case that went wrong: LoRA on layers that leave the first layers of block 0 without an adapter. Block 0's input needs no
gradient, so an output computed before the first LoRA layer is not saved for the backward; Inductor reused its buffer, the
checkpoint's recompute read the overwritten tensor, and block 0 got wrong gradients with the same loss and no error. The compile
hook now turns buffer reuse and in-place buffers off for a keep key with LoRA (``selective_ac.kept_output_compile_kwargs``).
Real Inductor, real Wan blocks, a tiny model; skipped without a GPU. Each run builds the same model (same seed and weights, nonzero
LoRA B) and compiles it from a reset dynamo; the reference keeps nothing.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from primus.backends.automodel.models.wan import (  # noqa: E402,F401  (registers the op)
    kept_linear,
)
from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (real Inductor kernels)")

SEC = "primus_diffusion_parallel"
BLOCKS = 2
CFG = dict(
    patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
    text_dim=16, freq_dim=16, ffn_dim=48, num_layers=BLOCKS,
)  # fmt: skip
#: (keep key, LoRA target): the adapter sits after the kept outputs of block 0 (``to_out`` follows the attention, ``ffn.net.2``
#: the FFN up-projection), so they are not saved for the backward
CASES = [("keep_ffn_up_outputs", "ffn.net.2"), ("keep_qkv_outputs", "attn1.to_out.0")]
#: the bar: the repeat of a compiled run differs by far less; the overwritten buffers gave errors of 0.1 to 2
BAR = 1e-3


def gradients(keep, target):
    """One step of a LoRA'd, checkpointed, compiled tiny Wan: ``{parameter name: gradient}`` of the trainable parameters."""
    from peft import LoraConfig, get_peft_model

    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    section = {"activation_checkpointing": True}
    if keep:
        section[keep] = True
    loaded = {
        SEC: section,
        "primus_diffusion_lora": {"rank": 4},
        "primus_diffusion_compile": {"enable": True},
    }
    options.load(loaded)
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = PrimusWanTransformer(**CFG).cuda()
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=4, target_modules=[target]))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(
                param, std=0.05
            )  # B starts at zero: a zero B would hide most of the gradient
    model = fsdp.apply_activation_checkpointing(model)
    chook.apply_compile(model, CompileConfig.from_options())
    torch.manual_seed(1)
    latents, text = torch.randn(1, 4, 2, 4, 4, device="cuda"), torch.randn(1, 5, 16, device="cuda")
    out = model(
        hidden_states=latents,
        timestep=torch.tensor([10.0], device="cuda"),
        encoder_hidden_states=text,
        return_dict=False,
    )[0]
    out.float().square().sum().backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def largest_relative_error(got, want):
    assert got.keys() == want.keys() and got
    return max(((got[n] - want[n]).norm() / want[n].norm().clamp_min(1e-30)).item() for n in want)


@pytest.fixture(autouse=True)
def _reset(fresh_options):
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("keep,target", CASES)
def test_gradients_equal_the_recomputed_run_under_compile(keep, target):
    reference = gradients(None, target)
    repeat = gradients(None, target)
    assert largest_relative_error(repeat, reference) < BAR  # the bar is above the run-to-run difference
    kept = gradients(keep, target)
    assert largest_relative_error(kept, reference) < BAR


@pytest.mark.parametrize("keep,target", CASES)
def test_without_the_options_the_gradients_are_wrong(monkeypatch, keep, target):
    """The test reaches the hazard: with the two options taken out of the hook, the same case gives wrong gradients."""
    reference = gradients(None, target)
    monkeypatch.setattr(selective_ac, "KEPT_OUTPUT_INDUCTOR_OPTIONS", {}, raising=False)
    assert largest_relative_error(gradients(keep, target), reference) > 10 * BAR
