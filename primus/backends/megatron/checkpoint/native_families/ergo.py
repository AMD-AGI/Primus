###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Amazon Ergo (``ergo``) in the native converter's registry: ``native_loader_ergo`` converts
it and builds ``ErgoModel`` (``model_type: ergo``).

``native_ckpt_ergo_grouped_gemm`` -> ``convert(moe_grouped_gemm=...)``: save the routed experts
in the grouped-GEMM layout training uses (default true; set false for a sequential-experts run).
"""

from primus.backends.megatron.checkpoint.native_registry import (
    NativeFamily,
    NativeOption,
    register_native_family,
)

register_native_family(
    NativeFamily(
        name="ergo",
        label="Amazon Ergo",
        converter="primus.backends.megatron.checkpoint.native_loader_ergo",
        architectures=("ErgoForCausalLM",),
        model_types=("ergo",),
        model_type="ergo",
        options=(
            NativeOption(
                key="native_ckpt_ergo_grouped_gemm",
                kwarg="moe_grouped_gemm",
                default=None,
                help="save the routed experts in the grouped-GEMM layout (default: true)",
            ),
        ),
    )
)
