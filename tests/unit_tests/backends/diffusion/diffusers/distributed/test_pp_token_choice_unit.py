###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The forward context the pipeline engine registers for ``stage_metadata: dynamic`` with token-choice gates (CPU, a fake stage):
it marks torch's metadata probe so the gates skip it, and it fails loudly where it cannot tell the probe from a step forward."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    PipelineEngine,
)


class _Stage:
    """The part of ``PipelineStage`` the engine touches: ``register_forward_context(factory)``."""

    def __init__(self):
        self.factory = None

    def register_forward_context(self, factory):
        self.factory = factory


def _engine():
    return SimpleNamespace(
        module=torch.nn.Sequential(tc.TokenChoiceMoE(16, 12, tc.TokenChoiceConfig(num_experts=4, top_k=2)))
    )


def test_the_registered_context_marks_the_metadata_probe_and_nothing_else():
    stage = _Stage()
    PipelineEngine._skip_gate_counting_in_metadata_probe(_engine(), stage)
    assert stage.factory is not None
    with stage.factory(SimpleNamespace(is_metadata_inference=True)):
        assert tc.in_metadata_inference()
    assert not tc.in_metadata_inference()
    with stage.factory(SimpleNamespace(is_metadata_inference=False)):
        assert not tc.in_metadata_inference()


def test_a_context_info_without_the_flag_fails_loudly():
    stage = _Stage()
    PipelineEngine._skip_gate_counting_in_metadata_probe(_engine(), stage)
    with pytest.raises(RuntimeError, match="is_metadata_inference"):
        with stage.factory(SimpleNamespace()):
            pass


def test_a_stage_with_gates_and_without_the_registration_api_is_refused():
    with pytest.raises(RuntimeError, match="register_forward_context"):
        PipelineEngine._skip_gate_counting_in_metadata_probe(_engine(), SimpleNamespace())
