###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MaxText remat patches.

- ``maxtext.remat.extra_saved_names``: ``remat_extra_saved_names`` (list of checkpoint names) are saved in
  addition to what the remat policy saves, for every policy. The ``minimal*`` policies (``minimal``,
  ``minimal_with_context`` / ``minimal_flash``, ...) save the attention projections and the dense MLP outputs
  only, so the MoE tensors (``moe_x_sorted``, ``moe_routing_maps``, ``moe_mlpwi_0`` / ``moe_mlpwi_1`` /
  ``moe_mlpwo``) and the MLA projections (``mla_q``, ``mla_kv``) are recomputed in the backward pass: with expert
  parallelism that re-runs the dispatch (e.g. DeepEP) and the expert GEMMs. ``remat_policy: full`` saves nothing,
  so there the extra names are the only saved tensors; the other named policies (``save_dot_*``, ``custom``, ...)
  save them on top of their own. ``deepep_dispatch`` (the DeepEP dispatch outputs and handle) keeps the backward
  pass from re-running the dispatch.
"""

import functools

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_PREFIX = "[Patch:maxtext.remat.extra_saved_names]"


@register_patch(
    patch_id="maxtext.remat.extra_saved_names",
    backend="maxtext",
    phase="setup",
    description="remat_extra_saved_names: save extra checkpoint names under every remat policy",
    condition=lambda ctx: True,
)
def patch_remat_extra_saved_names(ctx: PatchContext) -> None:
    del ctx
    try:
        import jax
        from maxtext.layers import nnx_decoders
    except ImportError as e:
        warning_rank_0(f"{_PREFIX} maxtext.layers.nnx_decoders not importable; skipped: {e}")
        return
    cls = getattr(nnx_decoders, "NNXDecoder", None)
    if cls is None or not hasattr(cls, "minimal_policy"):
        warning_rank_0(f"{_PREFIX} NNXDecoder.minimal_policy not found; skipped.")
        return

    orig = cls.minimal_policy

    @functools.wraps(orig)
    def minimal_policy(self, *args, **kwargs):
        policy = orig(self, *args, **kwargs)
        extra = list(getattr(self.config, "remat_extra_saved_names", None) or [])
        if not extra:
            return policy
        return jax.checkpoint_policies.save_from_both_policies(
            policy, jax.checkpoint_policies.save_only_these_names(*extra)
        )

    cls.minimal_policy = minimal_policy

    if hasattr(cls, "get_remat_policy") and hasattr(cls, "_effective_remat_policy"):
        orig_get = cls.get_remat_policy

        @functools.wraps(orig_get)
        def get_remat_policy(self, *args, **kwargs):
            policy = orig_get(self, *args, **kwargs)
            extra = list(getattr(self.config, "remat_extra_saved_names", None) or [])
            if not extra:
                return policy
            name = self._effective_remat_policy()
            if policy is None:
                # full remat saves nothing (policy None); save only the extra names. No remat: nothing to add
                return jax.checkpoint_policies.save_only_these_names(*extra) if name == "full" else None
            if name.startswith("minimal"):
                return policy  # minimal_policy() above already adds them
            # the other named policies (save_dot_*, save_qkv_proj, custom, ...): save the extra names too
            return jax.checkpoint_policies.save_from_both_policies(
                policy, jax.checkpoint_policies.save_only_these_names(*extra)
            )

        cls.get_remat_policy = get_remat_policy
        if hasattr(cls, "_get_scan_safe_remat_policy"):
            orig_scan = cls._get_scan_safe_remat_policy

            @functools.wraps(orig_scan)
            def _get_scan_safe_remat_policy(self, *args, **kwargs):
                policy = orig_scan(self, *args, **kwargs)
                extra = list(getattr(self.config, "remat_extra_saved_names", None) or [])
                if policy is None and extra and self._effective_remat_policy() == "full":
                    return jax.checkpoint_policies.save_only_these_names(*extra)
                return policy

            cls._get_scan_safe_remat_policy = _get_scan_safe_remat_policy
    log_rank_0(
        f"{_PREFIX} NNXDecoder remat policies (minimal*, full and the others) save remat_extra_saved_names too."
    )
