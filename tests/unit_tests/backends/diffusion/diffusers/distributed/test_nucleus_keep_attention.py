###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image declares that ``keep_self_attention_outputs`` keeps nothing (``ac_keep_self_attention_refusal``), and the
declaration is true: the query of its joint attention holds the image tokens, the key the image tokens followed by the text tokens,
so the selective-AC rule (query and key of one shape) never matches. The refusal itself is ``fsdp.apply_activation_checkpointing``'s
(``test_selective_ac.py`` tests it with a stand-in model); the last test here runs it on the real model class."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)
from primus.backends.diffusion.diffusers.models.nucleus_image.model import (  # noqa: E402
    PrimusNucleusMoEImageTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker as epw,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

TEXT_TOKENS = 6


def _forward_attention_shapes(monkeypatch):
    """The ``(query shape, key shape)`` of every attention call of one forward of a tiny model."""
    from diffusers.models.transformers import transformer_nucleusmoe_image as nucleus

    seen = []
    real = nucleus.dispatch_attention_fn

    def spy(query, key, value, *args, **kwargs):
        seen.append((tuple(query.shape), tuple(key.shape)))
        return real(query, key, value, *args, **kwargs)

    monkeypatch.setattr(nucleus, "dispatch_attention_fn", spy)
    torch.manual_seed(0)
    model = PrimusNucleusMoEImageTransformer(**epw.ARCH)
    g = torch.Generator().manual_seed(1)
    latents = torch.randn(1, 16, 16, generator=g)
    cond = {"encoder_hidden_states": torch.randn(1, TEXT_TOKENS, 48, generator=g), "img_shapes": [(1, 4, 4)]}
    with torch.no_grad():
        model.predict(latents, torch.full((1,), 0.4), cond)
    return seen


def test_the_model_declares_a_reason_and_it_names_the_text_tokens():
    reason = PrimusNucleusMoEImageTransformer.ac_keep_self_attention_refusal(object())
    assert isinstance(reason, str) and "text tokens" in reason


def test_the_declaration_is_true_query_and_key_never_have_the_same_shape(monkeypatch):
    seen = _forward_attention_shapes(monkeypatch)
    assert len(seen) == epw.LAYERS  # one joint attention per block
    for query, key in seen:
        assert query[1] + TEXT_TOKENS == key[1]  # the key holds the text tokens after the image tokens
        assert not selective_ac.is_self_attention((torch.empty(query), torch.empty(key)))


def test_setup_refuses_keep_self_attention_outputs_for_nucleus_image_and_not_for_a_model_without_the_declaration(
    fresh_options,
):
    options.load(
        {"primus_diffusion_parallel": {"activation_checkpointing": True, "keep_self_attention_outputs": True}}
    )
    with pytest.raises(
        ValueError,
        match=r"keep_self_attention_outputs is refused for PrimusNucleusMoEImageTransformer: the policy would keep none "
        r"of its attention outputs \(its attention keys hold the text tokens",
    ):
        fsdp.apply_activation_checkpointing(PrimusNucleusMoEImageTransformer(**epw.ARCH))
    fsdp.apply_activation_checkpointing(tm.tiny_wan())  # a model without the declaration is not asked
