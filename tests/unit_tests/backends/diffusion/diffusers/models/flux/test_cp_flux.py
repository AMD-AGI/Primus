###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux context parallelism, declaration and refusals (CPU, tiny). Equivalence against one process is in
``attention/test_cp_equivalence.py``."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.attention import cp  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def tiny():
    torch.manual_seed(0)
    return PrimusFluxTransformer(**tm.FLUX_CONFIG)


def pretend_cp(model, ulysses=2, ring=1):
    """What ``enable_parallelism`` records on the model, without a process group."""
    cfg = SimpleNamespace(ulysses_degree=ulysses, ring_degree=ring)
    model._parallel_config = SimpleNamespace(context_parallel_config=cfg)
    return model


def test_flux_declares_cp_and_validates_the_request():
    assert PrimusFluxTransformer.capabilities.cp
    registry.validate_requests(tiny(), {"cp": 4})


def test_the_plan_splits_image_and_text_tokens_with_their_ids_and_gathers_the_output():
    plan = tiny().cp_plan()
    root = plan[""]
    assert set(root) == {"hidden_states", "encoder_hidden_states", "img_ids", "txt_ids"}
    assert root["hidden_states"].split_dim == 1 and root["encoder_hidden_states"].split_dim == 1
    assert root["img_ids"].split_dim == 0 and root["txt_ids"].split_dim == 0
    assert plan["proj_out"].gather_dim == 1


def test_fused_projections_are_refused_under_cp():
    m = tiny()
    m.fuse_qkv_projections()
    with pytest.raises(cp.ContextParallelUnsupported, match="unfused"):
        m.cp_plan()


def test_an_uneven_split_is_refused_with_a_readable_error_before_the_forward():
    m = pretend_cp(tiny(), ulysses=2)
    g = torch.Generator().manual_seed(0)
    cond = {
        "encoder_hidden_states": torch.randn(1, 6, 32, generator=g),
        "pooled_projections": torch.randn(1, 16, generator=g),
        "packed_hw": (3, 5),  # 15 image tokens
    }
    with pytest.raises(cp.ContextParallelUnsupported, match=r"image_tokens=15"):
        m.predict(torch.randn(1, 15, 16, generator=g), torch.rand(1), cond)
    cond["encoder_hidden_states"] = torch.randn(1, 5, 32, generator=g)  # odd text, even image grid
    cond["packed_hw"] = (4, 4)
    with pytest.raises(cp.ContextParallelUnsupported, match=r"text_tokens=5"):
        m.predict(torch.randn(1, 16, 16, generator=g), torch.rand(1), cond)


def test_without_cp_any_length_runs():
    m = tiny()
    g = torch.Generator().manual_seed(0)
    cond = {
        "encoder_hidden_states": torch.randn(1, 5, 32, generator=g),
        "pooled_projections": torch.randn(1, 16, generator=g),
        "packed_hw": (3, 5),
    }
    assert m.predict(torch.randn(1, 15, 16, generator=g), torch.rand(1), cond).shape == (1, 15, 16)


@pytest.mark.parametrize("res,text", [(1024, 512), (256, 512)])
def test_the_flux_training_shapes_split_evenly_up_to_cp8(res, text):
    """1024px (4096 tokens) and the MLPerf 256px recipe (256 tokens) with the T5 length 512."""
    tokens = (res // 16) ** 2
    for degree in (2, 4, 8):
        m = pretend_cp(tiny(), ulysses=degree)
        cp.require_even_split(m, image_tokens=tokens, text_tokens=text)  # does not raise
