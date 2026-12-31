###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Pins the conventions of AutoModel's ``flux3`` adapter that FLUX.3 pretraining relies on.

Primus reuses the upstream adapter unchanged, so nothing else would notice an
AutoModel bump that changed one of these. Each is something a run would train
through silently:

  * the transformer gets sigma in [0, 1] per sample (it multiplies by 1000 itself)
    and its prediction comes back unpacked with no sign change, since both it and
    the flow-matching target are noise minus data;
  * position ids are unbatched float32 ``[S, 4]`` with axes (t, h, w, l): image
    H/W scaled by 0.5, the reference image at l = -1, text along l;
  * nothing else reaches the transformer: no attention mask (the cache loader
    emits one), guidance, pooled embedding or ``target_timestep``;
  * caption dropout zeroes the text features;
  * in text-to-image mode exactly the reference-image stream gets no gradient,
    which is why a run trains one mode only;
  * the step-distilled ``flow_map`` model cannot be driven by this adapter.

The adapter is the real one. The call contract is checked against a recording
model; the gradient and ``flow_map`` checks use a tiny real transformer on CPU.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nemo_automodel")
pytest.importorskip("diffusers.models.transformers.transformer_flux3")

from diffusers import Flux3Transformer2DModel  # noqa: E402
from nemo_automodel.components.flow_matching.adapters.base import (  # noqa: E402
    FlowMatchingContext,
)
from nemo_automodel.components.flow_matching.adapters.flux3 import (  # noqa: E402
    Flux3Adapter,
)

REFERENCE_STREAM_PREFIXES = (
    "mode_blocks.image_cond.",
    "x_embedders.image_cond.",
    "early_stream_modulations.image_cond.",
    "single_stream_modulations.image_cond.",
)

TINY = dict(
    in_channels=8,
    cond_in_channels=8,
    num_layers=1,
    num_single_layers=1,
    num_attention_heads=2,
    attention_head_dim=16,
    axes_dims_rope=[4, 4, 4, 4],
    joint_attention_dim=32,
    timestep_channels=16,
    mlp_ratio=2.0,
)

# A 2 x 3 image grid: (t, h, w, l) with h and w scaled by 0.5, row-major.
IMAGE_IDS_2x3 = [
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.5, 0.0, 0.0],
    [0.0, 0.5, 0.5, 0.0],
    [0.0, 0.5, 1.0, 0.0],
]


class RecordingTransformer(torch.nn.Module):
    """Records its keyword arguments and returns its image tokens unchanged."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        return (kwargs["hidden_states"],)


def make_context(*, channels=8, h=2, w=3, text_len=5, text_dim=32, sigma=(0.25, 0.75), cfg=0.0, **batch):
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
        dtype=torch.float32,
        batch=batch,
        cfg_dropout_prob=cfg,
    )


def run(context, model=None):
    model = model or RecordingTransformer()
    adapter = Flux3Adapter()
    return adapter.forward(model, adapter.prepare_inputs(context)), model


def test_the_registered_flux3_adapter_is_this_class():
    from nemo_automodel.components.flow_matching.pipeline import create_adapter

    assert isinstance(create_adapter("flux3"), Flux3Adapter)


class TestTimeAndSign:
    def test_the_timestep_is_sigma_per_sample(self):
        _, model = run(make_context(sigma=(0.25, 0.75)))
        timestep = model.calls[0]["timestep"]
        assert timestep.shape == (2,)
        assert torch.equal(timestep, torch.tensor([0.25, 0.75]))

    def test_the_prediction_is_unpacked_without_a_sign_change(self):
        context = make_context()
        prediction, _ = run(context)
        assert torch.equal(prediction, context.noisy_latents)


class TestPositionIds:
    def test_image_ids_scale_h_and_w_by_one_half(self):
        _, model = run(make_context(h=2, w=3))
        ids = model.calls[0]["img_ids"]
        assert ids.dtype == torch.float32
        assert ids.tolist() == IMAGE_IDS_2x3

    def test_text_ids_advance_along_l(self):
        _, model = run(make_context(text_len=4))
        assert model.calls[0]["txt_ids"].tolist() == [[0.0, 0.0, 0.0, float(i)] for i in range(4)]

    def test_reference_ids_are_image_ids_at_l_minus_one(self):
        context = make_context(context_latents=[torch.randn(2, 8, 2, 3)])
        _, model = run(context)
        expected = [row[:3] + [-1.0] for row in IMAGE_IDS_2x3]
        assert model.calls[0]["image_cond_ids"].tolist() == expected
        assert model.calls[0]["image_cond_hidden_states"].shape == (2, 6, 8)

    def test_they_match_the_modular_pipeline_where_its_helpers_exist(self):
        """A cross-check only: the helpers are private and may be renamed in a later diffusers."""
        before_denoise = pytest.importorskip("diffusers.modular_pipelines.flux3.before_denoise")
        image_ids = getattr(before_denoise, "_prepare_image_ids", None)
        text_step = getattr(before_denoise, "Flux3TextRoPEInputsStep", None)
        text_ids = getattr(text_step, "_prepare_text_ids", None)
        if image_ids is None or text_ids is None:
            pytest.skip("this diffusers has no _prepare_image_ids / _prepare_text_ids to compare against")

        context = make_context(h=3, w=4, text_len=7, context_latents=[torch.randn(2, 8, 2, 5)])
        _, model = run(context)
        call = model.calls[0]
        assert torch.equal(call["img_ids"], image_ids(3, 4, 0.5))
        assert torch.equal(call["image_cond_ids"], image_ids(2, 5, 0.5, l_coord=-1))
        assert torch.equal(call["txt_ids"], text_ids(context.batch["text_embeddings"]))


class TestNothingElseReachesTheTransformer:
    T2I_KEYS = {"hidden_states", "encoder_hidden_states", "timestep", "img_ids", "txt_ids", "return_dict"}

    def test_text_to_image_passes_only_the_image_and_text_streams(self):
        context = make_context(
            text_attention_mask=torch.ones(2, 5, dtype=torch.bool),
            pooled_prompt_embeds=torch.randn(2, 16),
        )
        _, model = run(context)
        assert set(model.calls[0]) == self.T2I_KEYS

    def test_image_to_image_adds_only_the_reference_stream(self):
        context = make_context(
            context_latents=[torch.randn(2, 8, 2, 2)],
            text_attention_mask=torch.ones(2, 5, dtype=torch.bool),
        )
        _, model = run(context)
        assert set(model.calls[0]) == self.T2I_KEYS | {"image_cond_hidden_states", "image_cond_ids"}

    def test_caption_dropout_zeroes_the_text_features(self):
        _, model = run(make_context(cfg=1.0))
        assert not model.calls[0]["encoder_hidden_states"].any()


class TestWithATinyTransformer:
    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        return Flux3Transformer2DModel(**TINY)

    def _params_without_grad(self, model, context):
        prediction, _ = run(context, model)
        prediction.pow(2).mean().backward()
        return {name for name, p in model.named_parameters() if p.grad is None}

    def test_text_to_image_leaves_exactly_the_reference_stream_without_gradient(self, model):
        no_grad = self._params_without_grad(model, make_context())
        reference = {n for n, _ in model.named_parameters() if n.startswith(REFERENCE_STREAM_PREFIXES)}
        assert reference
        assert no_grad == reference

    def test_image_to_image_gives_every_parameter_a_gradient(self, model):
        context = make_context(context_latents=[torch.randn(2, 8, 2, 2)])
        assert self._params_without_grad(model, context) == set()

    def test_the_flow_map_variant_cannot_be_driven(self):
        model = Flux3Transformer2DModel(**TINY, flow_map=True)
        with pytest.raises(ValueError, match="target_timestep"):
            run(make_context(), model)
