###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Qwen-Image checkpoint loading on the diffusers path (CPU, tiny random model)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers import QwenImageTransformer2DModel  # noqa: E402

from primus.backends.diffusion.diffusers.models.qwen_image.model import (  # noqa: E402
    PrimusQwenImageTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.tiny_models import (  # noqa: E402
    QWEN_CONFIG,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    checkpoint_edit as ckpt,
)


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_load_refuses_a_missing_or_an_unexpected_key(tmp_path, layout):
    stock = QwenImageTransformer2DModel(**QWEN_CONFIG)
    ckpt.check_strict_load(
        lambda path: PrimusQwenImageTransformer.load({"load_from_pretrained_path": path}),
        stock,
        tmp_path,
        layout,
    )
