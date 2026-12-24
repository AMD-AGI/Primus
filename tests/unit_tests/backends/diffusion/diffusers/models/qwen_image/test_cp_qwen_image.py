###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Qwen-Image context parallelism, declaration and refusals (CPU, tiny). Equivalence against one process is in
``attention/test_cp_equivalence.py``."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.attention import cp  # noqa: E402
from primus.backends.diffusion.diffusers.models.qwen_image.model import (  # noqa: E402
    PrimusQwenImageTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def pretend_cp(model, ulysses=2, ring=1):
    cfg = SimpleNamespace(ulysses_degree=ulysses, ring_degree=ring)
    model._parallel_config = SimpleNamespace(context_parallel_config=cfg)
    return model


def test_qwen_declares_cp_and_validates_the_request():
    assert PrimusQwenImageTransformer.capabilities.cp
    registry.validate_requests(tm.tiny_qwen_image(), {"cp": 2})


def test_the_plan_splits_the_joint_sequence_inputs_the_rope_tables_and_gathers_the_output():
    plan = tm.tiny_qwen_image().cp_plan()
    first = plan["transformer_blocks.0"]
    assert first["hidden_states"].split_dim == 1 and first["encoder_hidden_states"].split_dim == 1
    assert (
        plan["pos_embed"][0].split_output and plan["pos_embed"][1].split_output
    )  # image and text rope tables
    assert plan["transformer_blocks.*"]["encoder_hidden_states_mask"].split_dim == 1
    assert plan["proj_out"].gather_dim == 1


def test_the_default_resolution_is_refused_with_a_readable_error():
    """1328x1328: 83x83 = 6889 packed tokens, which no even split divides."""
    m = pretend_cp(tm.tiny_qwen_image(), ulysses=2)
    with pytest.raises(cp.ContextParallelUnsupported, match=r"image_tokens=6889"):
        cp.require_even_split(m, image_tokens=83 * 83, text_tokens=1024)


@pytest.mark.parametrize("h,w", [(64, 64), (104, 58), (92, 69)])
def test_the_standard_qwen_aspect_ratios_that_divide_evenly(h, w):
    """1024x1024, 1664x928 and 1472x1104 (patch grids): even up to CP4."""
    m = pretend_cp(tm.tiny_qwen_image(), ulysses=4)
    cp.require_even_split(m, image_tokens=h * w, text_tokens=1024)


def test_a_prompt_mask_is_refused_under_ring_but_accepted_under_ulysses():
    latents, t, cond = tm.qwen_batch(batch_size=1)
    masked = {**cond, "encoder_hidden_states_mask": torch.ones(1, 6, dtype=torch.long)}
    ring = pretend_cp(tm.tiny_qwen_image(), ulysses=1, ring=2)
    with pytest.raises(cp.ContextParallelUnsupported, match="ring context parallelism has no masked"):
        ring._check_cp_inputs(latents, masked)
    uly = pretend_cp(tm.tiny_qwen_image(), ulysses=2)
    assert (
        uly._check_cp_inputs(latents, masked) is masked
    )  # 6 text tokens divide by 2: passed through unchanged


def test_uneven_text_is_padded_with_mask_zeros_under_ulysses_with_or_without_a_mask_and_refused_under_ring():
    latents, t, cond = tm.qwen_batch(batch_size=1)
    mask = torch.ones(1, 6, dtype=torch.long)
    m = pretend_cp(tm.tiny_qwen_image(), ulysses=4)
    out = m._check_cp_inputs(latents, {**cond, "encoder_hidden_states_mask": mask})
    assert out["encoder_hidden_states"].shape[1] == 8 and out["encoder_hidden_states_mask"].shape == (1, 8)
    assert (
        out["encoder_hidden_states_mask"][:, 6:].sum() == 0
        and out["encoder_hidden_states"][:, 6:].abs().sum() == 0
    )
    # no mask (every prompt of the batch has the same length): padded under a mask built by the model
    odd = {
        **cond,
        "encoder_hidden_states_mask": None,
        "encoder_hidden_states": cond["encoder_hidden_states"][:, :5],
    }
    out = m._check_cp_inputs(latents, odd)
    assert out["encoder_hidden_states"].shape[1] == 8 and out["encoder_hidden_states_mask"].shape == (1, 8)
    assert out["encoder_hidden_states_mask"].tolist() == [[1] * 5 + [0] * 3]
    assert out["encoder_hidden_states"][:, 5:].abs().sum() == 0
    # a length that divides keeps the unmasked kernel: no mask is built
    even = {
        **cond,
        "encoder_hidden_states_mask": None,
        "encoder_hidden_states": cond["encoder_hidden_states"][:, :4],
    }
    assert m._check_cp_inputs(latents, even)["encoder_hidden_states_mask"] is None
    # ring has no masked path, so an uneven unmasked text is refused
    ring = pretend_cp(tm.tiny_qwen_image(), ulysses=1, ring=4)
    with pytest.raises(cp.ContextParallelUnsupported, match="text_tokens=5"):
        ring._check_cp_inputs(latents, odd)
    # image tokens are never padded
    with pytest.raises(cp.ContextParallelUnsupported, match="image_tokens=15"):
        m._check_cp_inputs(latents[:, :15], {**cond, "encoder_hidden_states_mask": mask})


def test_without_cp_a_mask_and_any_length_still_run():
    m = tm.tiny_qwen_image()
    latents, t, cond = tm.qwen_batch(batch_size=1)
    assert m.predict(latents, t, cond).shape == latents.shape


@pytest.mark.parametrize("backend", [None, "sdpa", "flash", "fp8"])
def test_a_mask_under_ulysses_is_padded_whichever_attention_backend_is_set(fresh_options, backend):
    """A masked call runs on torch SDPA on every backend (the Turbo override hands it to diffusers' native backend), so
    no backend refuses it. ``None`` leaves the key unset."""
    if backend is not None:
        fresh_options.load({"primus_diffusion_attention": {"backend": backend}})
    latents, t, cond = tm.qwen_batch(batch_size=1)
    m = pretend_cp(tm.tiny_qwen_image(), ulysses=4)
    masked = {**cond, "encoder_hidden_states_mask": torch.ones(1, 6, dtype=torch.long)}
    out = m._check_cp_inputs(latents, masked)  # a user mask that needs padding
    assert out["encoder_hidden_states"].shape[1] == 8 and out["encoder_hidden_states_mask"].shape[1] == 8
    odd = {
        **cond,
        "encoder_hidden_states_mask": None,
        "encoder_hidden_states": cond["encoder_hidden_states"][:, :5],
    }
    # no mask, same-length uneven text: a mask is built over the padding
    out = m._check_cp_inputs(latents, odd)
    assert out["encoder_hidden_states_mask"].tolist() == [[1, 1, 1, 1, 1, 0, 0, 0]]


@pytest.mark.parametrize("backend", [None, "sdpa", "flash", "fp8"])
def test_text_that_divides_keeps_the_unmasked_call_whichever_attention_backend_is_set(fresh_options, backend):
    if backend is not None:
        fresh_options.load({"primus_diffusion_attention": {"backend": backend}})
    latents, t, cond = tm.qwen_batch(batch_size=1)
    m = pretend_cp(tm.tiny_qwen_image(), ulysses=2)
    even = {**cond, "encoder_hidden_states_mask": None}
    assert m._check_cp_inputs(latents, even) is even  # 6 text tokens divide by 2: no mask is built


@pytest.mark.parametrize("backend", [None, "sdpa", "flash", "fp8"])
def test_ring_refuses_a_mask_whichever_attention_backend_is_set(fresh_options, backend):
    if backend is not None:
        fresh_options.load({"primus_diffusion_attention": {"backend": backend}})
    latents, t, cond = tm.qwen_batch(batch_size=1)
    ring = pretend_cp(tm.tiny_qwen_image(), ulysses=1, ring=2)
    masked = {**cond, "encoder_hidden_states_mask": torch.ones(1, 6, dtype=torch.long)}
    with pytest.raises(cp.ContextParallelUnsupported, match="ring context parallelism has no masked"):
        ring._check_cp_inputs(latents, masked)
