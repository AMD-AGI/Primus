###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Pins the conventions of AutoModel's ``qwen_image_21`` adapter that Qwen-Image-2.1
pretraining relies on.

Primus reuses the upstream adapter unchanged, so nothing else would notice an
AutoModel bump that changed one of these. Each is something a run would train
through silently:

  * the transformer gets sigma in [0, 1] per sample (it multiplies by 1000 itself)
    and its prediction comes back unpacked with no sign change, since both it and
    the flow-matching target are noise minus data;
  * latents are fed unpatched, one token per latent pixel in row-major order, and
    ``img_mask`` is the text slots followed by one slot per 2x2 group of them;
    odd latent sides are refused;
  * every sample is its own transformer call, trimmed to its prompt length, with
    no attention mask, so padding is never attended to; the number of calls is
    the local batch size whatever the lengths, which keeps FSDP collectives in
    step across ranks;
  * the prediction is the trailing target-image block of the joint sequence;
  * caption dropout zeroes the text features;
  * with a tiny real transformer every parameter gets a gradient, and one call on
    two equal-length prompts equals two single-prompt calls.

The adapter is the real one. The call contract is checked against a recording
model; the last two use a tiny real transformer on CPU.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nemo_automodel")
pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")

from diffusers import QwenImage21Transformer2DModel  # noqa: E402
from nemo_automodel.components.flow_matching.adapters.base import (  # noqa: E402
    FlowMatchingContext,
)
from nemo_automodel.components.flow_matching.adapters.qwen_image_21 import (  # noqa: E402
    QwenImage21Adapter,
)

TINY = dict(
    num_layers=2,
    num_attention_heads=2,
    attention_head_dim=32,
    axes_dims_rope=[8, 12, 12],
    context_in_dim=32,
    in_channels=8,
    out_channels=8,
    mlp_ratio=2,
)

CALL_KEYS = {
    "hidden_states",
    "encoder_hidden_states",
    "encoder_hidden_states_mask",
    "timestep",
    "img_shapes",
    "img_mask",
    "return_dict",
}


class RecordingTransformer(torch.nn.Module):
    """Records its keyword arguments and returns the joint sequence: its text rows, then its image tokens."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        image = kwargs["hidden_states"]
        text = torch.full(
            (image.shape[0], kwargs["encoder_hidden_states"].shape[1], image.shape[2]),
            -7.0,
            dtype=image.dtype,
        )
        return (torch.cat([text, image], dim=1),)


def make_context(
    *,
    channels=8,
    h=4,
    w=6,
    text_len=5,
    text_dim=32,
    sigma=(0.25, 0.75),
    cfg=0.0,
    dtype=torch.float32,
    **batch,
):
    batch_size = len(sigma)
    latents = torch.randn(batch_size, channels, h, w)
    batch.setdefault("text_embeddings", torch.randn(batch_size, text_len, text_dim))
    return FlowMatchingContext(
        noisy_latents=latents,
        latents=latents,
        timesteps=torch.tensor(sigma) * 1000,
        sigma=torch.tensor(sigma),
        task_type="t2v",
        data_type="image",
        device=torch.device("cpu"),
        dtype=dtype,
        batch=batch,
        cfg_dropout_prob=cfg,
    )


def run(context, model=None):
    model = model or RecordingTransformer()
    adapter = QwenImage21Adapter()
    return adapter.forward(model, adapter.prepare_inputs(context)), model


def ragged_mask(lengths, width):
    return torch.arange(width).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)


def test_the_registered_qwen_image_21_adapter_is_this_class():
    from nemo_automodel.components.flow_matching.pipeline import create_adapter

    assert isinstance(create_adapter("qwen_image_21"), QwenImage21Adapter)


class TestTimeAndSign:
    def test_the_timestep_is_sigma_per_sample(self):
        _, model = run(make_context(sigma=(0.25, 0.75)))
        assert [call["timestep"].tolist() for call in model.calls] == [[0.25], [0.75]]

    def test_the_timestep_is_cast_to_the_compute_dtype_before_dividing(self):
        context = make_context(sigma=(0.123, 0.789), dtype=torch.bfloat16)
        _, model = run(context)
        expected = context.timesteps.to(torch.bfloat16) / 1000
        assert torch.equal(torch.cat([call["timestep"] for call in model.calls]), expected)

    def test_the_prediction_is_unpacked_without_a_sign_change(self):
        context = make_context()
        prediction, _ = run(context)
        assert torch.equal(prediction, context.noisy_latents)


class TestLayout:
    def test_latents_are_fed_unpatched_in_row_major_order(self):
        context = make_context(h=4, w=6)
        _, model = run(context)
        tokens = model.calls[0]["hidden_states"]
        assert tokens.shape == (1, 24, 8)
        for k in range(24):
            assert torch.equal(tokens[0, k], context.noisy_latents[0, :, k // 6, k % 6])

    def test_img_mask_is_text_slots_then_one_slot_per_2x2_group(self):
        _, model = run(make_context(h=4, w=6, text_len=5))
        call = model.calls[0]
        assert call["img_mask"].tolist() == [[False] * 5 + [True] * 6]
        assert call["img_shapes"] == [[(1, 4, 6)]]

    @pytest.mark.parametrize("h, w", [(3, 6), (4, 5)])
    def test_odd_latent_sides_are_refused(self, h, w):
        with pytest.raises(ValueError, match="even"):
            run(make_context(h=h, w=w))

    def test_the_prediction_is_the_trailing_image_block(self):
        prediction, _ = run(make_context(text_len=5))
        assert not (prediction == -7.0).any()


class TestPromptsAndCalls:
    def test_each_sample_sees_exactly_its_own_prompt(self):
        text = torch.randn(3, 9, 32)
        context = make_context(
            sigma=(0.1, 0.5, 0.9), text_embeddings=text, text_attention_mask=ragged_mask([4, 9, 2], 9)
        )
        _, model = run(context)
        assert len(model.calls) == 3
        for i, (call, length) in enumerate(zip(model.calls, [4, 9, 2])):
            assert torch.equal(call["encoder_hidden_states"], text[i : i + 1, :length])
            assert call["encoder_hidden_states_mask"] is None
            assert call["img_mask"].shape == (1, length + 6)

    @pytest.mark.parametrize("lengths", [[5, 5, 5, 5], [1, 2, 3, 4], [5, 1, 1, 1]])
    def test_the_call_count_is_the_local_batch_size_whatever_the_lengths(self, lengths):
        context = make_context(sigma=(0.2,) * 4, text_len=5, text_attention_mask=ragged_mask(lengths, 5))
        _, model = run(context)
        assert len(model.calls) == 4

    def test_nothing_else_reaches_the_transformer(self):
        context = make_context(
            text_attention_mask=torch.ones(2, 5, dtype=torch.bool), pooled_prompt_embeds=torch.randn(2, 16)
        )
        _, model = run(context)
        assert all(set(call) == CALL_KEYS for call in model.calls)

    def test_caption_dropout_zeroes_the_text_features(self):
        _, model = run(make_context(cfg=1.0))
        assert all(not call["encoder_hidden_states"].any() for call in model.calls)


class TestWithATinyTransformer:
    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        return QwenImage21Transformer2DModel(**TINY)

    def test_every_parameter_gets_a_gradient_with_ragged_prompts(self, model):
        context = make_context(text_len=7, text_attention_mask=ragged_mask([7, 3], 7))
        prediction, _ = run(context, model)
        assert prediction.shape == (2, 8, 4, 6)
        prediction.pow(2).mean().backward()
        assert [name for name, p in model.named_parameters() if p.grad is None] == []

    def test_one_call_on_equal_length_prompts_equals_one_call_per_prompt(self, model):
        torch.manual_seed(1)
        hidden = torch.randn(2, 24, 8)
        text = torch.randn(2, 5, 32)
        timestep = torch.tensor([0.3, 0.8])
        img_mask = QwenImage21Adapter._build_img_mask(2, 5, 24, torch.device("cpu"))

        def call(sl):
            return model(
                hidden_states=hidden[sl],
                encoder_hidden_states=text[sl],
                timestep=timestep[sl],
                img_shapes=[[(1, 4, 6)]] * (sl.stop - sl.start),
                img_mask=img_mask[sl],
                return_dict=False,
            )[0]

        with torch.no_grad():
            together = call(slice(0, 2))
            apart = torch.cat([call(slice(0, 1)), call(slice(1, 2))])
        assert (together - apart).abs().max().item() < 1e-6
