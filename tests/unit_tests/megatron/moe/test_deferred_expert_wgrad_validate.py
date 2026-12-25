###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fused_grouped_gemm_delay_wgrad``'s start-up validation: pure argument logic, no GPU needed."""

from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches.moe_patches import (
    deferred_expert_wgrad_patches as patch_mod,
)

_OK = dict(
    turbo_fused_grouped_gemm_delay_wgrad=True,
    turbo_fused_grouped_gemm=True,
    overlap_moe_expert_parallel_comm=True,
)


def test_off_or_complete_passes():
    patch_mod.validate_turbo_fused_grouped_gemm_delay_wgrad(
        SimpleNamespace(turbo_fused_grouped_gemm_delay_wgrad=False)
    )
    patch_mod.validate_turbo_fused_grouped_gemm_delay_wgrad(SimpleNamespace(**_OK))


@pytest.mark.parametrize("missing", ["turbo_fused_grouped_gemm", "overlap_moe_expert_parallel_comm"])
def test_a_missing_requirement_is_refused(missing):
    with pytest.raises(ValueError, match=f"requires {missing}=True"):
        patch_mod.validate_turbo_fused_grouped_gemm_delay_wgrad(SimpleNamespace(**{**_OK, missing: False}))


@pytest.mark.parametrize(
    "refused", ["patch_zero_bubble", "patch_primus_pipeline", "use_megatron_fsdp", "use_torch_fsdp2"]
)
def test_schedules_without_backward_dw_and_fsdp_are_refused(refused):
    with pytest.raises(ValueError, match=f"does not support {refused}=True"):
        patch_mod.validate_turbo_fused_grouped_gemm_delay_wgrad(SimpleNamespace(**{**_OK, refused: True}))
