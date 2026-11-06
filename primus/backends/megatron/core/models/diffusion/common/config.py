# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Configuration classes for diffusion models.

This module defines configuration dataclasses that extend Megatron-Core's
TransformerConfig to include diffusion-specific parameters.
"""

from dataclasses import dataclass
from typing import Optional

from megatron.core.enums import Fp8Recipe
from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class BaseDiffusionConfig(TransformerConfig):
    """
    Base configuration for all diffusion models in Primus.

    This class extends Megatron-Core's TransformerConfig to add common
    diffusion model parameters. Model-specific configurations (FluxConfig,
    DiTConfig, etc.) should inherit from this class.

    Attributes:
        model_type: Type of diffusion model (e.g., 'flux', 'dit', 'moviegen')
        in_channels: Number of input channels in latent space
        out_channels: Number of output channels (default: same as in_channels)
        patch_size: Patch size for patchification (if applicable)
        fp8_scaling_strategy: FP8 scaling strategy for local spec provider (default: 'dynamic')
        fp8_force_nt_layout: FP8 backward GEMM layout (default: False)
        fp8_reduce_amax: Whether to allreduce amax across ranks (default: False)
        mxfp4_backward_precision: MXFP4 backward precision, 'mxfp4' or 'fp8' (default: 'mxfp4')
        mxfp4_forward_precision: MXFP4 forward precision, 'mxfp4' or 'bf16' (default: 'mxfp4')
        mxfp4_gradient_stochastic_rounding: Stochastic rounding on gradients (default: False)
        fp6: MXFP6 (E2M3) linear layers in the local spec, 'mxfp6' or None (default: None)
        mxfp6_fused_wgrad_accum: MXFP6 linears write their weight gradient into main_grad
            (default: False)
        mxfp6_fused_mlp: MXFP6 MLPs fold the bias + GELU into the packer (default: False)
        mxfp6_default_backend: Primus-Turbo's MXFP6 GEMM backend the linears try first
            (``Float6QuantConfig.default_backend``): 'default' (Turbo's own: the native FLYDSL kernel), 'flydsl_hybrid'
            (opt in to the generated-asm GEMMs and the tilescale operand layout; falls back through Turbo's
            dispatcher where it cannot take a GEMM), 'flydsl' or 'aiter' (default: 'default')
        mxfp6_bwd_fp4_dgrad / mxfp6_bwd_fp4_wgrad: MXFP6 linears run dgrad / wgrad in MXFP4
            (default: False)
        mxfp6_fwd_fp4_joint_mlp / _parts / mxfp6_fwd_fp4_joint_txt_proj: Flux joint blocks'
            linears that run the MXFP4 forward (default: off / 'all' / off)
        mxfp6_fused_qk_rope: Flux QK RMSNorm + RoPE as one Triton kernel per direction (Primus-Turbo's
            dit_qk_norm_rope; default: False)
        mxfp6_fused_qkv: Flux QKV projection + QK norm + RoPE as one MXFP6 Function whose backward
            packs d(mixed_qkv) in the packer's prologue, 'off' / 'auto' / 'on' (default: 'off')
        mxfp6_strided_v: under mxfp6_fused_qkv, V goes to attention as a strided view of the QKV
            output instead of a contiguous copy (default: False)
        mxfp6_joint_qkv: under mxfp6_fused_qkv + mxfp6_strided_v, the joint blocks' two streams
            write one joint QKV, so q / k / v need no concatenation (default: False)
        mxfp6_shared_grad_pack: Flux single blocks run the MLP and the attention out-projection as one
            MXFP6 Function that packs their shared gradient once (default: False)
        mxfp6_shared_grad_pack_bias: ...and takes fc2's bias gradient from that pack's column sums
            (default: False)
        mxfp6_gate_mul_pack: ...and owns the gated residual's multiply, packing gate * dy in the packer's
            prologue (default: False)
        mxfp6_gate_mul_pack_bias: ...and takes fc2's bias gradient from that pack's column sums
            (default: False)
        mxfp6_single_linear2_cat: ...and runs the out-projection and fc2 forward as one two-segment
            tilescale GEMM with fc2's bias and the gated residual in its epilogue (default: False)
        mxfp6_joint_proj: Flux joint blocks' two attention out-projections as one MXFP6 Function whose
            dgrads write one dO (default: False)
        mxfp6_fused_small_grads: the small reduction gradients of the MXFP6 Functions (QK-norm weights,
            QKV bias, fc1 bias; fc2 bias when a single block's Function takes it from its gradient
            pack) written into main_grad by the Function (default: False)
        mxfp6_ln_mod_strided: the fused LN-modulate reads the AdaLN scale / shift chunks in place,
            no contiguous copies (default: False)
        mxfp6_fused_ln_mod_bwd: single-pass LN-modulate backward (default: False)
        mxfp6_ln_bwd_fused_sum: the LN-modulate backward sums its two incoming gradients while loading
            (an Inductor post-grad pass; default: False)
        adaln_gemm_backend: AdaLN modulation linear GEMMs, 'hipblaslt' (torch) or 'turbo'
            (Primus-Turbo's AdaLN GEMMs where they serve the shape) (default: 'hipblaslt')
        adaln_wgrad_main_grad: AdaLN modulation wgrad into main_grad (default: False)
        sensitive_layers_enabled: Enable sensitive layer configuration (default: False)
        sensitive_layers_start: Number of sensitive layers at start (default: 0)
        sensitive_layers_end: Number of sensitive layers at end (default: 0)
        sensitive_layer_precision: Precision for sensitive layers (default: 'bf16')

    Inherited from TransformerConfig:
        hidden_size: Hidden dimension size
        num_attention_heads: Number of attention heads
        ffn_hidden_size: FFN intermediate dimension
        layernorm_epsilon: LayerNorm epsilon value
        bf16, fp16, params_dtype: Precision settings
        And many more Megatron-Core transformer parameters...
    """

    # Model identification
    model_type: str = "base"

    # Input/output dimensions
    in_channels: int = 64
    out_channels: Optional[int] = None  # Defaults to in_channels if None

    # Patchification
    patch_size: int = 1

    # FP8 scaling strategy for local spec provider
    fp8_scaling_strategy: str = "dynamic"

    # FP8 backward GEMM layout for the local spec provider (tensorwise path only).
    # False (default) = native layouts (dgrad=NN, wgrad=TN), the validated 0-NaN path
    # on hipBLASLt 1.3. True = forced-NT (every GEMM normalized to NT via pre-transposed
    # operands); faster on some stacks but NaN-prone on hipBLASLt 1.3 (gfx950).
    # Only affects ScalingGranularity.TENSORWISE; rowwise/blockwise ignore it.
    fp8_force_nt_layout: bool = False

    # Whether to allreduce amax across DP/TP ranks for delayed FP8 scaling
    fp8_reduce_amax: bool = False

    # MXFP4 backward precision: "mxfp4" (pure) or "fp8" (hybrid)
    mxfp4_backward_precision: str = "mxfp4"

    # MXFP4 forward precision: "mxfp4" (pure) or "bf16" (bf16 forward GEMM,
    # MXFP4 backward). Read by the MXFP4 local linears.
    mxfp4_forward_precision: str = "mxfp4"

    # Stochastic rounding on MXFP4 gradients (paper Section 4.4)
    mxfp4_gradient_stochastic_rounding: bool = False

    # MXFP6 (E2M3) linear layers of the local spec (PrimusTurboMXFP6LocalSpecProvider).
    # A field of its own rather than an fp4 value: Megatron validates fp4 against fp8 and
    # has no MXFP6, so the cross-checks live in __post_init__.
    fp6: Optional[str] = None

    # MXFP6 linears write their weight gradient into main_grad themselves -- with a beta=0
    # store that the grad-buffer ownership patch may skip clearing when the step has a single
    # contribution, otherwise added. Megatron's gradient_accumulation_fusion does the same for
    # the MXFP6 linears but also moves every other linear onto its fused kernel.
    mxfp6_fused_wgrad_accum: bool = False

    # Build MLPs as MXFP6FusedMLP: fc1 -> bias + GELU(tanh) -> fc2 as one op, with the
    # activation applied inside the MXFP6 packer. Raises at build time if an MLP cannot be
    # fused (activation other than tanh GELU, gated linear unit, ...).
    mxfp6_fused_mlp: bool = False

    # Primus-Turbo's MXFP6 GEMM backend, as Float6QuantConfig.default_backend: "default" leaves Turbo's own (the
    # native FLYDSL kernel, AITER's operand layout); "flydsl_hybrid" opts in to the generated-asm GEMMs (and the
    # tilescale layout where they take the shape). A default, not a pin: where the backend cannot take a GEMM
    # Turbo's dispatcher falls back (a warning; an error under PRIMUS_TURBO_STRICT_DISPATCH), unlike
    # turbo_gemm_backend: fp6:... .
    mxfp6_default_backend: str = "default"

    # Per-direction precision of the MXFP6 linears (the keys of the MXFP6 / MXFP4 Flux recipe: MXFP6
    # forward, MXFP4 backward). The backward GEMMs in MXFP4 (A4W4), every operand rounded to nearest,
    # from MXFP4 directions of the same packs.
    mxfp6_bwd_fp4_dgrad: bool = False
    mxfp6_bwd_fp4_wgrad: bool = False
    # The forward in MXFP4 for the Flux joint blocks' stream MLP GEMMs named by _parts ("all" or a comma
    # list of img_fc1, img_fc2, txt_fc1, txt_fc2) and for the text stream's attention out-projection,
    # until mxfp6_fwd_fp4_heal_iter (a training argument, see mxfp6_fwd_fp4_heal_patches).
    mxfp6_fwd_fp4_joint_mlp: bool = False
    mxfp6_fwd_fp4_joint_mlp_parts: str = "all"
    mxfp6_fwd_fp4_joint_txt_proj: bool = False

    # Flux attention prologue fusions (opt-in). mxfp6_fused_qk_rope: the
    # QK RMSNorm and the interleaved RoPE as one Triton kernel per direction, per stream before the
    # joint concatenation. mxfp6_fused_qkv ("off" / "auto": fall back with a warning / "on": raise if
    # unusable): the QKV projection, the norm and RoPE as one MXFP6 autograd Function whose backward
    # never writes d(mixed_qkv) -- the packer computes it while staging (Primus-Turbo's QK-norm + RoPE
    # prologue). mxfp6_strided_v: V reaches attention as a strided view of the QKV output, not a copy.
    # mxfp6_joint_qkv: the joint blocks' streams project into one buffer, so q / k / v are emitted joint.
    # The mxfp6_ prefix groups the keys with the MXFP6 recipe: mxfp6_fused_qk_rope also works without fp6.
    mxfp6_fused_qk_rope: bool = False
    mxfp6_fused_qkv: str = "off"
    mxfp6_strided_v: bool = False
    mxfp6_joint_qkv: bool = False

    # Flux out-projection fusions (opt-in). mxfp6_shared_grad_pack: a single
    # block's MLP and attention out-projection receive the same gradient, so one Function packs it once.
    # mxfp6_gate_mul_pack: that Function also owns the gate multiply of the gated residual, and the packer forms
    # gate * dy while staging (Primus-Turbo's gate prologue). *_bias: fc2's bias gradient from the pack's column
    # sums instead of a separate reduction. mxfp6_single_linear2_cat: the out-projection and fc2 forward GEMMs as
    # one two-segment tilescale GEMM whose epilogue adds fc2's bias and the gated residual (one rounding of
    # proj + fc2 instead of two; where Primus-Turbo has the kernel for the shape). mxfp6_joint_proj: a joint
    # block's two out-projections as one Function whose dgrads store into one dO.
    mxfp6_shared_grad_pack: bool = False
    mxfp6_shared_grad_pack_bias: bool = False
    mxfp6_gate_mul_pack: bool = False
    mxfp6_gate_mul_pack_bias: bool = False
    mxfp6_single_linear2_cat: bool = False
    mxfp6_joint_proj: bool = False

    # Small gradients and the LN-modulate backward (opt-in).
    # mxfp6_fused_small_grads: the MXFP6 Functions write the gradients they reduce themselves -- the
    # QK-norm weights' and the QKV bias's (fused QKV path), fc1's bias (fused MLP) and fc2's when a single
    # block's Function takes it from its gradient pack (mxfp6_*_pack_bias) -- into main_grad,
    # under the same rule as their weight gradient (mxfp6_fused_wgrad_accum: a beta=0 overwrite the
    # grad-buffer ownership patch may skip clearing when the step has one microbatch, else an add), so
    # they reach neither autograd's .grad nor the DDP hook's add.
    # mxfp6_ln_mod_strided: the fused LN-modulate reads AdaLN's scale / shift chunks in place.
    # mxfp6_fused_ln_mod_bwd: the LN-modulate backward as one pass over grad_output and x (dx, dscale,
    # dshift from one read; 16 sequence slices), and
    # mxfp6_ln_bwd_fused_sum an Inductor post-grad pass that folds the sum of the norm output's two
    # incoming gradients (Flux single blocks: attention and MLP) into that pass.
    mxfp6_fused_small_grads: bool = False
    mxfp6_ln_mod_strided: bool = False
    mxfp6_fused_ln_mod_bwd: bool = False
    mxfp6_ln_bwd_fused_sum: bool = False
    # The AdaLN modulation linear (bf16; not tied to fp6), the MXFP6 / MXFP4 Flux recipe's mxfp6_adaln_* keys
    # without the mxfp6_ prefix: "turbo" runs its
    # forward (bias in the epilogue), dgrad and wgrad on Primus-Turbo's AdaLN GEMMs where they serve the shape,
    # per pass (gfx950; M up to 64, the dgrad up to 32), torch otherwise; adaln_wgrad_main_grad writes its weight
    # gradient into main_grad by the MXFP6 linears' rules (see diffusion/common/adaln_linear.py).
    adaln_gemm_backend: str = "hipblaslt"
    adaln_wgrad_main_grad: bool = False

    # Sensitive layer configuration (clean naming, maps to Megatron internals)
    sensitive_layers_enabled: bool = False
    sensitive_layers_start: int = 0
    sensitive_layers_end: int = 0
    sensitive_layer_precision: str = "bf16"  # "bf16", "tw_fp8", or "mxfp8" (future)

    def __post_init__(self):
        """Post-initialization processing."""
        # Pipeline parallelism is not implemented for diffusion models: the
        # forward path runs embeddings/output head on every rank and does not
        # relay activations between stages, so PP > 1 would silently
        # miscompute. Reject it explicitly (before TransformerConfig validation)
        # rather than producing wrong results.
        if self.pipeline_model_parallel_size > 1:
            raise ValueError(
                "Diffusion models do not support pipeline parallelism; "
                f"got pipeline_model_parallel_size={self.pipeline_model_parallel_size}. "
                "Set pipeline_model_parallel_size=1."
            )

        if self.sensitive_layers_enabled:
            if self.num_layers <= 1:
                raise ValueError(
                    "sensitive_layers_enabled=True requires num_layers to be set by the child config "
                    "BEFORE calling super().__post_init__(). Set self.num_layers in your model config's "
                    "__post_init__ before the super() call."
                )
            if self.sensitive_layers_start + self.sensitive_layers_end <= 0:
                raise ValueError("sensitive_layers_enabled=True but both start and end counts are 0")
            if self.sensitive_layers_start + self.sensitive_layers_end > self.num_layers:
                raise ValueError(
                    f"sensitive_layers_start ({self.sensitive_layers_start}) + "
                    f"sensitive_layers_end ({self.sensitive_layers_end}) exceeds "
                    f"num_layers ({self.num_layers})"
                )
            self.first_last_layers_bf16 = True
            self.num_layers_at_start_in_bf16 = self.sensitive_layers_start
            self.num_layers_at_end_in_bf16 = self.sensitive_layers_end

        self._validate_fp6()

        if self.sensitive_layers_enabled and self.sensitive_layer_precision == "tw_fp8":
            _deferred_fp8 = "e4m3" if self.fp8 is None else None
            _deferred_fp8_recipe = (
                Fp8Recipe.tensorwise
                if self.fp8_recipe is None or self.fp8_recipe == Fp8Recipe.delayed
                else None
            )
        else:
            _deferred_fp8 = None
            _deferred_fp8_recipe = None

        super().__post_init__()

        # Apply deferred FP8 settings for sensitive layers (set after super to
        # avoid Megatron's "fp4 and fp8 cannot coexist" validation).
        if _deferred_fp8 is not None:
            self.fp8 = _deferred_fp8
        if _deferred_fp8_recipe is not None:
            self.fp8_recipe = _deferred_fp8_recipe

        # Re-run the FP8 validations that Megatron skipped because self.fp8 was
        # None during super().__post_init__() (TransformerConfig lines 988-1017).
        if self.fp8 and self.sensitive_layers_enabled:
            if self.first_last_layers_bf16 and self.fp8_recipe == Fp8Recipe.delayed:
                raise ValueError("Delayed scaling does not support first / last layer in BF16.")
            max_bf16 = self.num_layers // self.pipeline_model_parallel_size
            if self.first_last_layers_bf16:
                if not (0 <= self.num_layers_at_start_in_bf16 <= max_bf16):
                    raise ValueError(
                        f"num_layers_at_start_in_bf16 ({self.num_layers_at_start_in_bf16}) "
                        f"must be between 0 and {max_bf16}."
                    )
                if not (0 <= self.num_layers_at_end_in_bf16 <= max_bf16):
                    raise ValueError(
                        f"num_layers_at_end_in_bf16 ({self.num_layers_at_end_in_bf16}) "
                        f"must be between 0 and {max_bf16}."
                    )

        if self.out_channels is None:
            self.out_channels = self.in_channels

        # Run configuration validation on construction. (Subclass fields used by
        # validate() are plain dataclass fields, so they are already populated.)
        self.validate()

    def _validate_fp6(self):
        """Cross-checks for the Primus-owned MXFP6 fields (before the deferred FP8 settings)."""
        if self.mxfp6_fused_qkv not in ("off", "auto", "on"):
            raise ValueError(f"mxfp6_fused_qkv must be 'off', 'auto' or 'on', got {self.mxfp6_fused_qkv!r}.")
        if self.mxfp6_joint_qkv and not (self.mxfp6_strided_v and self.mxfp6_fused_qkv != "off"):
            raise ValueError(
                "mxfp6_joint_qkv needs mxfp6_fused_qkv ('auto' or 'on') and mxfp6_strided_v: v is taken as a "
                "strided view of the joint QKV output."
            )
        if self.mxfp6_strided_v and self.mxfp6_fused_qkv == "off":
            raise ValueError("mxfp6_strided_v applies to the mxfp6_fused_qkv path; set mxfp6_fused_qkv.")
        for key, needs in (
            ("mxfp6_shared_grad_pack", "mxfp6_fused_mlp"),
            ("mxfp6_shared_grad_pack_bias", "mxfp6_shared_grad_pack"),
            ("mxfp6_gate_mul_pack", "mxfp6_shared_grad_pack"),
            ("mxfp6_gate_mul_pack_bias", "mxfp6_gate_mul_pack"),
            ("mxfp6_single_linear2_cat", "mxfp6_gate_mul_pack"),
        ):
            if getattr(self, key) and not getattr(self, needs):
                raise ValueError(f"{key} needs {needs}.")
        if self.mxfp6_gate_mul_pack and self.mxfp6_shared_grad_pack_bias:
            raise ValueError(
                "mxfp6_gate_mul_pack and mxfp6_shared_grad_pack_bias cannot both be set: the gated Function takes "
                "fc2's bias gradient from its own pack (mxfp6_gate_mul_pack_bias)."
            )
        if self.mxfp6_fused_small_grads and not (
            self.mxfp6_fused_wgrad_accum or getattr(self, "gradient_accumulation_fusion", False)
        ):
            raise ValueError(
                "mxfp6_fused_small_grads writes main_grad like the fused weight gradient does; it needs "
                "mxfp6_fused_wgrad_accum (or gradient_accumulation_fusion)."
            )
        if self.mxfp6_ln_bwd_fused_sum and not self.mxfp6_fused_ln_mod_bwd:
            raise ValueError("mxfp6_ln_bwd_fused_sum applies to mxfp6_fused_ln_mod_bwd; set it.")
        if self.adaln_gemm_backend not in ("hipblaslt", "turbo"):
            raise ValueError(
                f"adaln_gemm_backend must be 'hipblaslt' or 'turbo', got {self.adaln_gemm_backend!r}."
            )
        if self.fp6 is None:
            if self.mxfp6_fused_qkv != "off":
                raise ValueError("mxfp6_fused_qkv needs fp6='mxfp6'.")
            for key in (
                "mxfp6_fused_wgrad_accum",
                "mxfp6_fused_mlp",
                "mxfp6_bwd_fp4_dgrad",
                "mxfp6_bwd_fp4_wgrad",
                "mxfp6_fwd_fp4_joint_mlp",
                "mxfp6_fwd_fp4_joint_txt_proj",
                "mxfp6_shared_grad_pack",
                "mxfp6_joint_proj",
                "mxfp6_fused_small_grads",
            ):
                if getattr(self, key):
                    raise ValueError(f"{key}=True needs fp6='mxfp6'.")
            if self.mxfp6_default_backend != "default":
                raise ValueError(f"mxfp6_default_backend={self.mxfp6_default_backend!r} needs fp6='mxfp6'.")
            return
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local import (
            parse_default_backend,
        )

        parse_default_backend(self.mxfp6_default_backend)  # raises on an unknown backend name
        if self.mxfp6_fwd_fp4_joint_mlp:
            from primus.backends.megatron.core.extensions.mxfp6_precision import (
                joint_mlp_parts,
            )

            joint_mlp_parts(self.mxfp6_fwd_fp4_joint_mlp_parts)  # raises on an unknown part
        if self.fp6 != "mxfp6":
            raise ValueError(f"fp6 must be None or 'mxfp6', got {self.fp6!r}.")
        if self.fp4 is not None:
            raise ValueError("fp6 and fp4 cannot both be set.")
        if self.fp8 is not None:
            raise ValueError(
                "fp6 and fp8 cannot both be set (sensitive_layer_precision may still be tw_fp8)."
            )
        if self.transformer_impl != "local":
            raise ValueError(
                f"fp6 needs transformer_impl='local' (the MXFP6 linears are local-spec modules), "
                f"got {self.transformer_impl!r}."
            )

    def validate(self):
        """
        Validate configuration parameters.

        Raises:
            ValueError: If configuration is invalid
        """
        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {self.in_channels}")

        if self.out_channels <= 0:
            raise ValueError(f"out_channels must be positive, got {self.out_channels}")

        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")

        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")

        if self.num_attention_heads <= 0:
            raise ValueError(f"num_attention_heads must be positive, got {self.num_attention_heads}")

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
