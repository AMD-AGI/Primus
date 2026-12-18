###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Primus MoE All-to-All dispatcher D2H patch.

Patches ``MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize`` so that when
``use_turbo_grouped_gemm`` is enabled, ``tokens_per_expert`` is kept on-device
(PrimusTurbo grouped gemm consumes it on the GPU) instead of being copied to the
host. All other splits are still moved to CPU.

With ``PRIMUS_MOE_SYNC_FREE_EP1=1`` the copy and the event synchronize are skipped
altogether when they would move nothing the host uses (TP=EP=1, dropless routing;
see ``_nothing_for_host``).
"""

import os

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

SYNC_FREE_EP1_ENV = "PRIMUS_MOE_SYNC_FREE_EP1"


def _sync_free_ep1_enabled() -> bool:
    """``PRIMUS_MOE_SYNC_FREE_EP1=1`` opts in to skipping the (empty) D2H + event sync at TP=EP=1."""
    raw = os.environ.get(SYNC_FREE_EP1_ENV, "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{SYNC_FREE_EP1_ENV} must be unset, 0 or 1, got {raw!r}")
    return raw == "1"


def _nothing_for_host(dispatcher) -> bool:
    """True when the dispatcher's D2H copy would move nothing the host consumes.

    At TP=EP=1 with dropless routing (no capacity factor, no router padding):
      * ``input_splits`` / ``output_splits`` / ``output_splits_tp`` are never set (stay None),
        no all-to-all / all-gather needs host split sizes;
      * ``num_out_tokens`` is the static Python int ``tokens * topk``;
      * with ``moe_permute_fusion`` the local-expert sort consumes its sizes on device
        (and is skipped entirely when it is the identity permutation);
      * PrimusTurbo grouped GEMM (this patch's condition) consumes ``tokens_per_expert`` on device.
    The event synchronize then only blocks the host on GPU progress, with no data dependency.
    """
    return (
        dispatcher.ep_size == 1
        and dispatcher.tp_size == 1
        and dispatcher.input_splits is None
        and dispatcher.output_splits is None
        and dispatcher.output_splits_tp is None
        and not torch.is_tensor(dispatcher.num_out_tokens)
        and (dispatcher.num_local_experts == 1 or dispatcher.config.moe_permute_fusion)
    )


def _moe_alltoall_dtoh_enabled(ctx: PatchContext) -> bool:
    _sync_free_ep1_enabled()  # an invalid value stops the run whether or not the patch applies
    return getattr(get_args(ctx), "use_turbo_grouped_gemm", False)


@register_patch(
    "megatron.moe_alltoall_dtoh_turbo_grouped_gemm",
    backend="megatron",
    phase="before_train",
    description=(
        "Skip tokens_per_expert D2H copy in MoEAlltoAllTokenDispatcher "
        "when PrimusTurbo grouped gemm is enabled, and the whole D2H copy and sync at TP=EP=1 "
        "with PRIMUS_MOE_SYNC_FREE_EP1=1"
    ),
    condition=_moe_alltoall_dtoh_enabled,
)
def patch_moe_alltoall_dtoh(ctx: PatchContext):
    """Replace ``MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize``."""
    from megatron.core.transformer.moe import token_dispatcher

    cls = token_dispatcher.MoEAlltoAllTokenDispatcher

    sync_free_ep1 = _sync_free_ep1_enabled()
    unmet_logged = False

    def _maybe_dtoh_and_synchronize(self, point, tokens_per_expert=None):
        """
        Move all possible GPU tensors to CPU and make a synchronization at the expected point.
        """
        nonlocal unmet_logged
        if sync_free_ep1:
            if _nothing_for_host(self):
                # Nothing is copied to the host, so neither the side-stream event nor the
                # event synchronize at cuda_sync_point is needed (see _nothing_for_host).
                return tokens_per_expert
            if not unmet_logged:
                unmet_logged = True
                log_rank_0(
                    f"[Patch:megatron.moe_alltoall_dtoh_turbo_grouped_gemm] {SYNC_FREE_EP1_ENV}=1 has no effect "
                    "here: it needs TP=EP=1, dropless routing without router padding, and one local expert "
                    "or moe_permute_fusion"
                )

        maybe_move_tensor_to_cpu = token_dispatcher.maybe_move_tensor_to_cpu

        if not self.drop_and_pad:
            if point == self.cuda_dtoh_point:
                # Move all possible GPU tensors to CPU at self.cuda_dtoh_point.
                on_side_stream = torch.cuda.current_stream() != self.cuda_dtoh_stream
                if on_side_stream:
                    self.cuda_dtoh_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.cuda_dtoh_stream):
                    # NOTE: PrimusTurbo grouped gemm consumes tokens_per_expert on device,
                    # so keep it on the GPU and skip the D2H copy when enabled.
                    # tokens_per_expert = maybe_move_tensor_to_cpu(
                    #     tokens_per_expert, record_stream=on_side_stream
                    # )
                    self.input_splits = maybe_move_tensor_to_cpu(
                        self.input_splits, as_numpy=True, record_stream=on_side_stream
                    )
                    self.output_splits = maybe_move_tensor_to_cpu(
                        self.output_splits, as_numpy=True, record_stream=on_side_stream
                    )
                    self.output_splits_tp = maybe_move_tensor_to_cpu(
                        self.output_splits_tp, as_numpy=True, record_stream=on_side_stream
                    )
                    self.num_out_tokens = maybe_move_tensor_to_cpu(
                        self.num_out_tokens, record_stream=on_side_stream
                    )
                    if self.num_local_experts > 1 and not self.config.moe_permute_fusion:
                        self.num_global_tokens_per_local_expert = maybe_move_tensor_to_cpu(
                            self.num_global_tokens_per_local_expert, record_stream=on_side_stream
                        )
                self.d2h_event = self.cuda_dtoh_stream.record_event()

            if point == self.cuda_sync_point:
                # Synchronize with the DtoH stream at self.cuda_sync_point.
                self.d2h_event.synchronize()

        return tokens_per_expert

    cls._maybe_dtoh_and_synchronize = _maybe_dtoh_and_synchronize

    log_rank_0(
        "[Patch:megatron.moe_alltoall_dtoh_turbo_grouped_gemm]   Patched "
        "MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize "
        f"({SYNC_FREE_EP1_ENV}={int(sync_free_ep1)})"
    )
