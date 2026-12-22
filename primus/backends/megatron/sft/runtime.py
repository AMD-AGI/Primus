###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Runtime wiring helpers for Megatron-native SFT."""

import inspect
from collections.abc import Callable
from typing import Any, Optional

from primus.backends.megatron.sft.dataset import build_train_valid_test_datasets
from primus.core.utils.module_utils import log_rank_0


def _safe_signature(fn: Callable[..., Any]) -> inspect.Signature | None:
    """Best-effort signature lookup for dynamic wrappers."""
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _supports_kwarg(sig: inspect.Signature, name: str) -> bool:
    """Return whether a callable signature safely accepts the given keyword."""
    if name in sig.parameters:
        return True

    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in sig.parameters.values())


def create_sft_datasets_provider() -> Callable:
    """Create Megatron-compatible SFT dataset provider."""

    def train_valid_test_datasets_provider(
        train_val_test_num_samples: list[int],
        vp_stage: Optional[int] = None,
    ):
        """Build train/valid/test datasets for SFT."""
        del vp_stage

        from megatron.training import get_args, get_tokenizer

        args = get_args()
        tokenizer = get_tokenizer()
        from primus.backends.megatron.sft.forward_step import check_loss_average

        log_rank_0(f"SFT loss average: {check_loss_average(args)}")

        dataset_name = getattr(args, "sft_dataset_name", "tatsu-lab/alpaca")
        conversation_format = getattr(args, "sft_conversation_format", "alpaca")
        enable_packed_sequences = bool(getattr(args, "enable_packed_sequences", False))
        use_packed_attention = bool(getattr(args, "use_packed_attention", False))
        # Opt-in: reproduce NeMo Megatron-Bridge's packed-parquet token layout
        # (per-segment tokenize -> inline BOS in front of each supervised
        # segment -> trailing EOS). Used only for numerical A/B against Bridge.
        bridge_compat_inline_bos = bool(getattr(args, "sft_bridge_compat_inline_bos", False))
        # Round every packed segment up to this many tokens. DeepSeek-V4's compressed
        # branches under context parallelism need it set to the largest compress_ratio;
        # see _build_packed_sequence. 1 (default) leaves packing unchanged.
        segment_align = int(getattr(args, "sft_packing_segment_align", 1) or 1)

        log_rank_0(f"Building SFT datasets from: {dataset_name}")
        log_rank_0(f"Using conversation format: {conversation_format}")
        if enable_packed_sequences:
            iso_mode = (
                "STRICT (cu_seqlens-based, qkv_format='thd')"
                if use_packed_attention
                else "implicit-multi-turn (causal across whole pack, loss_mask only on responses)"
            )
            log_rank_0(
                "Sequence packing ENABLED -- multiple samples concatenated into "
                f"max_seq_length sequences. Attention isolation: {iso_mode}."
            )
        if bridge_compat_inline_bos:
            log_rank_0(
                "Bridge-parity tokenize ENABLED via sft_bridge_compat_inline_bos=True: "
                "each supervised segment will be wrapped with an inline BOS + trailing "
                "EOS to mirror NeMo Megatron-Bridge's packed parquet. Iter-1 loss will "
                "rise from ~0.15 to ~4.3 because the inline BOS is OOD for Llama-2."
            )

        if conversation_format == "image_qa":
            from primus.backends.megatron.sft.image_qa_dataset import (
                build_image_qa_datasets,
            )

            if enable_packed_sequences:
                raise ValueError("sft_conversation_format: image_qa does not support enable_packed_sequences")
            return build_image_qa_datasets(
                dataset_name=dataset_name,
                processor_path=getattr(args, "sft_image_processor_path", None)
                or getattr(args, "tokenizer_model", None),
                max_seq_length=args.seq_length,
                train_val_test_num_samples=train_val_test_num_samples,
                max_image_patches=int(getattr(args, "sft_max_image_patches", 16384) or 16384),
                valid_dataset_name=getattr(args, "sft_valid_dataset_name", None),
                chat_template_kwargs=getattr(args, "sft_chat_template_kwargs", None),
                shuffle_seed=getattr(args, "seed", None),
                max_image_tokens=getattr(args, "sft_image_max_tokens", None),
                question_suffix=getattr(args, "sft_image_qa_question_suffix", None) or "",
            )

        return build_train_valid_test_datasets(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            max_seq_length=args.seq_length,
            train_val_test_num_samples=train_val_test_num_samples,
            formatter=conversation_format,
            seed=args.seed,
            enable_packed_sequences=enable_packed_sequences,
            bridge_compat_inline_bos=bridge_compat_inline_bos,
            segment_align=segment_align,
        )

    # Required by Megatron pretrain dataset setup path.
    train_valid_test_datasets_provider.is_distributed = True
    return train_valid_test_datasets_provider


def run_sft_pretrain(
    *,
    pretrain_fn: Callable[..., Any],
    datasets_provider: Callable[..., Any],
    model_provider: Callable[..., Any],
    forward_step: Callable[..., Any],
) -> None:
    """Run Megatron pretrain entrypoint for SFT with Megatron API compatibility."""
    from megatron.core.enums import ModelType

    wrapped_pretrain = pretrain_fn
    store = None
    try:
        from megatron.training import inprocess_restart

        if hasattr(inprocess_restart, "maybe_wrap_for_inprocess_restart"):
            wrapped_pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain_fn)
    except (ImportError, AttributeError) as exc:
        log_rank_0(f"Inprocess restart not available for SFT pretrain: {exc}")

    # Prefer wrapped signature when available, then fall back to the original
    # pretrain function if a dynamic wrapper hides introspection metadata.
    sig = _safe_signature(wrapped_pretrain) or _safe_signature(pretrain_fn)
    kwargs = {}
    if sig is not None:
        if _supports_kwarg(sig, "args_defaults"):
            kwargs["args_defaults"] = {"tokenizer_type": "GPT2BPETokenizer"}
        if _supports_kwarg(sig, "extra_args_provider"):
            kwargs["extra_args_provider"] = None
        if _supports_kwarg(sig, "store"):
            kwargs["store"] = store

    from primus.backends.megatron.training.run_config import (
        build_run_config,
        uses_cfg_container_api,
    )

    if uses_cfg_container_api(pretrain_fn):
        wrapped_pretrain(
            build_run_config(),
            datasets_provider,
            ModelType.encoder_or_decoder,
            forward_step,
            model_provider=model_provider,
            **kwargs,
        )
    else:
        wrapped_pretrain(
            datasets_provider,
            model_provider,
            ModelType.encoder_or_decoder,
            forward_step,
            **kwargs,
        )
