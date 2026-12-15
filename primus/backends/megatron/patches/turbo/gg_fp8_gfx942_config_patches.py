###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx942 forward tiles for Primus-Turbo's Triton FP8 tensorwise grouped GEMM.

On gfx942 (MI300X / MI325X), Turbo's ``_get_gg_fp8_tw_fwd_config`` gives every
tensorwise grouped GEMM that is not a weight gradient a 256x256x128 tile. For the
GPT-OSS-20B expert shapes, the forward (NT, ``trans_b=True``) calls are faster with
other tiles. One MI325X, four local experts of 32768 rows each:

- fc1, N 5760, K 2944: 256x256x64.
- fc2, N 2880, K 2944: 256x128x128.

The outputs are bitwise equal: each output element still adds the same K products
in the same order into an fp32 accumulator. The dgrad calls (NN layout) and the
variable-K wgrads keep Turbo's tiles.

``turbo_gg_fp8_gfx942_tuned_configs: true`` wraps Turbo's config function so that
these (N, K) forward calls on gfx942 get the tiles above. Every other call, and
every other architecture, gets Turbo's own config.
"""

import functools

from primus.backends.megatron.patches.turbo.utils import is_primus_turbo_can_patch
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

# (N, K) of the forward call -> (BLOCK_M, BLOCK_N, BLOCK_K)
GFX942_FWD_TILES = {
    (5760, 2944): (256, 256, 64),
    (2880, 2944): (256, 128, 128),
}

_WRAPPED_ATTR = "_primus_gfx942_fwd_tiles"


def forward_tile(N, K, a_dtype, b_dtype, trans_b, stride_bk):
    """The tuned tile of a forward call, or None to keep Turbo's config.

    A forward call is NT (``trans_b`` with a unit K stride in B). Mixed FP8 operands
    are excluded, since Turbo needs BLOCK_K 128 for them.
    """
    if not trans_b or stride_bk != 1 or a_dtype != b_dtype:
        return None
    return GFX942_FWD_TILES.get((N, K))


def tuned_config(base_config, tile):
    """Turbo's config tuple with its block sizes replaced by ``tile``.

    The tuple is (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, cache_a, cache_b, num_stages,
    chunk, grid). The grid is at most one program per CU and stays valid, since a
    persistent program loops over the tiles.
    """
    return (*tile, *base_config[3:])


def wrap_fwd_config(get_config):
    @functools.lru_cache(maxsize=256)
    def get_config_gfx942(
        avg_m, N, K, out_dtype, a_dtype, b_dtype, trans_b, G, num_sms, M_total, stride_ak, stride_bk
    ):
        config = get_config(
            avg_m, N, K, out_dtype, a_dtype, b_dtype, trans_b, G, num_sms, M_total, stride_ak, stride_bk
        )
        tile = forward_tile(N, K, a_dtype, b_dtype, trans_b, stride_bk)
        return config if tile is None else tuned_config(config, tile)

    setattr(get_config_gfx942, _WRAPPED_ATTR, True)
    return get_config_gfx942


def _is_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return (
        bool(getattr(args, "turbo_gg_fp8_gfx942_tuned_configs", False))
        and bool(getattr(args, "use_turbo_grouped_gemm", False))
        and is_primus_turbo_can_patch(ctx)
    )


@register_patch(
    "megatron.turbo.gg_fp8_gfx942_tuned_configs",
    backend="megatron",
    phase="before_train",
    description="gfx942 forward tiles for Primus-Turbo's Triton FP8 tensorwise grouped GEMM",
    condition=_is_enabled,
)
def patch_gg_fp8_gfx942_tuned_configs(ctx: PatchContext):
    from primus_turbo.pytorch.core.utils import is_gfx942
    from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as kernel

    tag = "[Patch:megatron.turbo.gg_fp8_gfx942_tuned_configs]"
    if not is_gfx942():
        log_rank_0(f"{tag} not gfx942, skipped")
        return
    if getattr(kernel._get_gg_fp8_tw_fwd_config, _WRAPPED_ATTR, False):
        return
    kernel._get_gg_fp8_tw_fwd_config = wrap_fwd_config(kernel._get_gg_fp8_tw_fwd_config)
    log_rank_0(f"{tag} forward tiles {GFX942_FWD_TILES}")
