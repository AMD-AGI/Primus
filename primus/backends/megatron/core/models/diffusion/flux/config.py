# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Configuration for Flux diffusion model.

Flux is a flow-based diffusion model with MMDiT (Multimodal Diffusion Transformer)
architecture that uses separate "joint" and "single" transformer blocks.

Reference:
    - https://github.com/black-forest-labs/flux
    - NeMo's Flux implementation
"""

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn

from ..common.config import BaseDiffusionConfig

# Try to import erf_gelu from megatron, fallback to custom implementation
try:
    from megatron.core.transformer.utils import erf_gelu
except ImportError:
    # Fallback used when Megatron's erf_gelu is unavailable
    def erf_gelu(x):
        """GELU activation using error function approximation."""
        return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


__all__ = ["FluxConfig", "openai_gelu_no_jit", "erf_gelu", "token_block_size"]


# Custom non-JIT compiled openai_gelu to avoid ROCm bugs
def openai_gelu_no_jit(x):
    """
    OpenAI's GELU implementation without JIT compilation (for ROCm compatibility).

    This is the tanh-based approximation of GELU used in the original Flux model.
    We use a non-JIT version to avoid ROCm compilation bugs that cause NaN values.
    """
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)))


# Tokens per scale block along the token axis of a linear's weight-gradient GEMM (the activation and the output
# gradient are quantized in blocks of that many tokens). The MX formats take 32. FP8 blockwise takes the recipe's
# block size, fp8_utils.SCALING_BLOCK_SIZE, which Primus-Turbo's blockwise GEMM quantizes the token axis in; it is a
# literal here because this module imports without Primus-Turbo.
MX_TOKEN_BLOCK = 32
FP8_BLOCKWISE_TOKEN_BLOCK = 128


def token_block_size(config) -> Optional[int]:
    """Tokens per scale block of the linears' weight-gradient GEMMs, or None where they have none.

    32 under an MX format (MXFP6, MXFP4 or MXFP8), 128 under FP8 with the blockwise recipe; tensor-wise and delayed
    FP8 and bf16 scale the token axis as one block.
    """
    if getattr(config, "fp6", None) or getattr(config, "fp4", None):
        return MX_TOKEN_BLOCK
    if getattr(config, "fp8", None):
        recipe = getattr(config, "fp8_recipe", None)
        if recipe == "mxfp8":
            return MX_TOKEN_BLOCK
        if recipe == "blockwise":
            return FP8_BLOCKWISE_TOKEN_BLOCK
    return None


# BaseDiffusionConfig keys that option AdaLN's fused LayerNorm + modulate op (Primus-Turbo's ln_modulate).
LN_MODULATE_KEYS = (
    "adaln_ln_modulate_strided",
    "adaln_ln_modulate_single_pass_bwd",
    "adaln_ln_modulate_bwd_fused_sum",
)


@dataclass
class FluxConfig(BaseDiffusionConfig):
    """
    Flux-specific configuration.

    Configuration for Flux flow-based diffusion model. Flux uses a dual-stream
    architecture with joint (multimodal) and single (image-only) transformer layers.

    Standard Configurations:
        - Flux.1 [dev/schnell]: 12B parameters (19 joint + 38 single layers)
        - Flux 535M: Minimal config for testing (1 joint + 1 single layer)

    Key Configuration Groups:
        - Architecture: num_joint_layers, num_single_layers, hidden_size
        - Context: context_dim (T5), vec_in_dim (CLIP), model_channels (timestep)
        - Position Encoding: theta, axes_dim, rotary_interleaved
        - Guidance: guidance_embed, guidance_scale

    For architecture details, see Flux class documentation.

    Attributes:
        num_joint_layers: Number of joint (multimodal) transformer layers
        num_single_layers: Number of single (image-only) transformer layers
        context_dim: Dimension of text context embeddings (T5-XXL: 4096)
        vec_in_dim: Dimension of pooled text embeddings (CLIP-L: 768)
        model_channels: Channels for timestep embedding (default: 256)
        guidance_embed: Whether to use guidance embedding for CFG
        guidance_scale: Guidance scale for classifier-free guidance (default: 3.5)
        theta: Base for RoPE position embeddings (default: 10000)
        axes_dim: Dimension for each axis in 3D RoPE (default: [16, 56, 56])
        rotary_interleaved: Whether RoPE dimensions are interleaved (default: True)
        apply_rope_fusion: Whether to apply RoPE fusion optimization (default: False)
        add_qkv_bias: Whether to add bias to QKV projections (default: True)
        single_block_bias: Whether to add bias to single block linear layers (default: True)
        hetereogenous_dist_checkpoint: Keep joint and single blocks in distinct
            per-layer distributed-checkpoint namespaces (required, always True)
        flux_last_block_image_only: Run the last single block's MLP, out-projection, gate and residual on the
            image rows only (default: False). This is dead-code elimination: the model discards the last
            single block's text-row output downstream, so the block's text rows are not computed (they are
            returned as the incoming ones, detached). The loss and the image rows are mathematically
            equivalent. The image rows' forward is bitwise equal to the full block's and the gradients differ
            only in reduction order, when the token-axis blocks of the block's GEMMs line up: the weight-gradient
            GEMMs scale the token axis in blocks (the MX formats, with the MXFP4 Hadamard along M, take 32
            tokens per block; FP8 with the blockwise recipe takes 128), so ``text_len x micro_batch`` must be a
            multiple of that block under such a format (the model raises otherwise). Tensor-wise FP8 on the last
            layer takes its amax over fewer rows, so its scales, and the block's values, differ slightly. Opt-in.
        activation_func: Activation function (default: openai_gelu_no_jit)
        use_te_rng_tracker: Whether to use Transformer Engine RNG tracker (default: False)
    """

    # Model identification
    model_type: str = "flux"

    # Dummy layer for compatibility (actual layers defined below)
    num_layers: int = 1  # Not used in Flux, kept for compatibility

    # Architecture: Number of layers
    num_joint_layers: int = 19  # Default: Flux 12B
    num_single_layers: int = 38  # Default: Flux 12B
    # Megatron preserves this misspelling in its public TransformerConfig API.
    # Flux's joint and single blocks have different parameter sets and shapes,
    # so they cannot share the homogeneous layer-stacked checkpoint namespace.
    hetereogenous_dist_checkpoint: bool = True

    # Architecture: Dimensions (Flux standard: 3072)
    hidden_size: int = 3072
    num_attention_heads: int = 24

    # Input dimensions
    in_channels: int = 64  # Packed latent channels (16 VAE channels * 4 from 2x2 patch packing)

    # Context dimensions
    context_dim: int = 4096  # T5-XXL hidden dimension
    vec_in_dim: int = 768  # CLIP-L pooled dimension
    model_channels: int = 256  # Channels for timestep embedding

    # Guidance (for classifier-free guidance)
    guidance_embed: bool = False  # Set True for CFG support
    guidance_scale: float = 3.5  # CFG guidance scale
    cfg_dropout_prob: float = (
        0.0  # Probability of replacing text embeddings with empty encodings (MLPerf: 0.1)
    )

    # Training: timestep sampling strategy
    # Options: "logit_normal" (SD3 default), "direct_uniform" (NVIDIA MLPerf), "uniform", "mode"
    timestep_sampling_strategy: str = "logit_normal"

    # Position embeddings (RoPE)
    theta: int = 10000  # Base for RoPE frequencies
    axes_dim: tuple = (16, 56, 56)  # 3D RoPE: (channels, height, width)
    rotary_interleaved: bool = True  # Whether RoPE dimensions are interleaved
    apply_rope_fusion: bool = False  # Whether to apply RoPE fusion optimization

    # Patchification (Flux uses 1x1 patches by default)
    patch_size: int = 1

    # Attention configuration
    add_qkv_bias: bool = True  # Whether to add bias to QKV projections

    # Single block configuration
    single_block_bias: bool = True  # Whether to add bias to single block linear layers
    # Opt-in, default False. The model keeps only the image tokens of the last single block, so that block's MLP,
    # out-projection, gate and residual can run on the image rows alone; its attention still reads every token's
    # keys and values, and its text rows return as the incoming ones, detached. This is dead-code elimination:
    # the block's text-row output is discarded downstream, and the image rows are the same computation on fewer
    # rows. Forward bitwise and gradients in another reduction order when the token-axis blocks line up (the
    # weight-gradient GEMMs scale the token axis in blocks of 32 tokens under an MX format and 128 under FP8
    # blockwise: text_len x micro_batch must be a multiple of that block, else the model raises); tensor-wise FP8
    # on that layer takes its amax over fewer rows.
    flux_last_block_image_only: bool = False

    # Default: non-JIT tanh GELU (ROCm-safe). Override via YAML activation_func:
    # "openai_gelu" -> fused F.gelu(approximate="tanh"); "erf_gelu" -> erf-based GELU.
    activation_func: Callable = openai_gelu_no_jit

    # Dropout (Flux typically uses 0)
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0

    # Normalization
    layernorm_epsilon: float = 1e-6
    # Flux specs always fill q/k_layernorm; Megatron-core 0.19+ reject them unless this is on.
    qk_layernorm: bool = True

    # Initialization
    use_cpu_initialization: bool = True

    # Optimization flags
    gradient_accumulation_fusion: bool = False
    use_dual_fp8_output_projection: bool = False
    use_triton_ops: bool = False
    adaln_plain_ops: bool = False
    # Megatron's enable_primus_turbo as the trainer forwards it (None: not given). False selects AdaLN's plain ops,
    # as adaln_plain_ops: true does (see __post_init__), so no Primus-Turbo ln_modulate op is needed.
    enable_primus_turbo: Optional[bool] = None
    adaln_always_jit_fuser: bool = False
    # Initialize the single blocks' split linears (qkv, fc1 | proj, fc2) with the Xavier
    # bound of the reference's fused linear1 | linear2, as MLPerf closed division requires
    # ("the same ... random value distribution as the reference implementation").
    single_block_reference_init: bool = False

    # FSDP2 prefetch depth: number of layers to prefetch ahead for all-gather overlap.
    # 1 = prefetch next layer (default), 2 = prefetch next 2 layers, 0 = no prefetch.
    fsdp_prefetch_depth: int = 1

    # FP8 all-gather data cache: batch-quantize all weights upfront and cache
    # the FP8 data so fsdp_pre_all_gather skips per-layer quantization.
    # When false, only scales are precomputed; quantization happens on-demand.
    fp8_precompute_data_cache: bool = True

    # Optimizer foreach batching: use _foreach_copy_ for batched grad/weight
    # copies instead of per-parameter loops.
    optimizer_foreach: bool = True

    # Overlap grad norm with reduce-scatter: accumulate squared norms
    # incrementally inside FSDP2's post-reduce stream via
    # register_post_accumulate_grad_hook, replacing the full recompute
    # in clip_grad_norm with a single all-reduce + sqrt + clip.
    overlap_grad_norm: bool = False

    # Use the C++ quantize_fp8 kernel from primus_turbo for tensorwise FP8
    # quantization instead of the default inline implementation.
    use_cpp_fp8_quantize: bool = False

    # FP4 autocast backend (TE-spec only). When True, the model-level FP4 autocast
    # uses TE's native fp8_autocast with the MXFP4BlockScaling recipe (TE -> AITER
    # a4w4) instead of Primus-Turbo's primus_turbo_fp4_autocast, forcing
    # get_fp4_context onto the TE-native branch. Enables pure-TE MXFP4
    # (enable_primus_turbo=false); requires use_turbo_gemm=false (native TE linears)
    # because PrimusTurboLinear quantizes only under the Turbo autocast and would
    # otherwise fall back to BF16. Enforced in validate_args_on_rocm.
    fp4_use_native_te_autocast: bool = False

    # CUDA graph support
    enable_cuda_graph: bool = False
    cuda_graph_scope: Optional[str] = None  # Options: "full", "full_iteration"
    cuda_graph_warmup_steps: int = 2

    # Transformer Engine
    use_te_rng_tracker: bool = False

    # Torch compile configuration (applied AFTER distributed setup)
    enable_torch_compile: bool = False  # Enable compilation (applied after FSDP/DDP wrapping)
    torch_compile_backend: str = "inductor"  # Compilation backend
    torch_compile_mode: str = "default"  # "default", "reduce-overhead", "max-autotune"
    torch_compile_fullgraph: bool = False  # Allow graph breaks (recommended for distributed)
    torch_compile_optimizer: bool = False  # Whether to compile optimizer step
    torch_compile_optimizer_scope: str = (
        "full"  # "full" = compile FSDP2FP32Optimizer.step(), "inner_only" = compile only inner AdamW.step()
    )

    # Selective stack compilation (TE spec only — local spec falls back to per_block)
    torch_compile_strategy: str = "per_block"
    # "per_block": compile each transformer layer individually (default, recommended)
    # "whole_model": compile entire forward (incompatible with overlap_param_gather)
    # "double_stack": compile only the double (joint) block loop
    # "single_stack": compile only the single block loop
    # "stack": compile both double and single block loops
    # "full_dit": compile the entire DiT (double + cat + single + output) as one region
    torch_compile_replace_qk_rmsnorm: bool = False
    torch_compile_disable_inductor_cudagraphs: bool = True
    torch_compile_emulate_precision_casts: bool = True  # Preserve eager BF16 precision in Triton kernels
    torch_compile_fused_ln_modulate: bool = True  # Use Primus-Turbo's fused LN+modulate kernel in AdaLN

    def __post_init__(self):
        """Post-initialization processing."""
        # MUST set num_layers BEFORE super().__post_init__() -- convention for BaseDiffusionConfig
        # Required because BaseDiffusionConfig maps sensitive_layer_* fields using num_layers,
        # and TransformerConfig validates num_layers_at_start_in_bf16 against num_layers.
        self.num_layers = self.num_joint_layers + self.num_single_layers

        super().__post_init__()  # BaseDiffusionConfig (mapping) -> TransformerConfig (validation)

        if not self.hetereogenous_dist_checkpoint:
            raise ValueError(
                "Flux requires hetereogenous_dist_checkpoint=True because its joint "
                "and single transformer blocks have different checkpoint schemas"
            )

        # Refused before enable_primus_turbo: false sets adaln_plain_ops, so the messages see what was given.
        self._validate_ln_modulate_options()
        self._validate_adaln_gemm_backend()

        if self.enable_primus_turbo is False and not self.adaln_plain_ops:
            # Primus-Turbo is off for this run: AdaLN runs its plain ops, as adaln_plain_ops: true does, and
            # needs no ln_modulate op from it.
            self.adaln_plain_ops = True
            from primus.core.utils.module_utils import warning_rank_0

            warning_rank_0(
                "enable_primus_turbo: false selects AdaLN's plain LayerNorm and modulate ops, not Primus-Turbo's "
                "ln_modulate op: adaln_plain_ops is set to true, whatever it was given as (the fused op needs "
                "enable_primus_turbo: true). Set adaln_plain_ops: true to silence this warning."
            )

        # Xavier uniform for Megatron parallel linear layers (common Flux reference default).
        self.init_method = nn.init.xavier_uniform_
        self.output_layer_init_method = nn.init.xavier_uniform_

        # Ensure axes_dim is a tuple
        if isinstance(self.axes_dim, list):
            self.axes_dim = tuple(self.axes_dim)

    def _validate_ln_modulate_options(self):
        """Refuse LN-modulate keys that would do nothing.

        The ``adaln_ln_modulate_*`` keys option AdaLN's fused LayerNorm + modulate op. ``adaln_plain_ops`` runs the
        plain ops instead, and so does ``enable_primus_turbo: false``. Under torch.compile,
        ``torch_compile_fused_ln_modulate: false`` builds AdaLN and AdaLNContinuous without the fused op as well
        (AdaLN runs LayerNorm and its ``modulate``, AdaLNContinuous LayerNorm and Primus's Triton modulate
        kernel); with torch.compile off that switch is not read. None of
        these paths reads the keys.
        ``adaln_ln_modulate_bwd_fused_sum`` is an Inductor pass on the opaque ``ln_modulate_backward`` op: the
        Flux compile step installs it, so it needs torch.compile, and it does not match the ``triton_op`` pair
        that ``use_triton_ops`` selects, which Inductor traces through. It is for the single blocks, whose norm
        output feeds attention and MLP, and the ``double_stack`` strategy of the transformer_engine spec compiles
        the double blocks only.
        """
        keys = [k for k in LN_MODULATE_KEYS if getattr(self, k)]
        if not keys:
            return
        # Every setting that turns the fused op off is named with its fix: setting one alone would be refused again
        # by the next.
        off, fix = [], []
        if self.enable_primus_turbo is False:
            off.append("enable_primus_turbo: false")
            fix.append("enable_primus_turbo: true")
        if self.adaln_plain_ops:
            off.append("adaln_plain_ops: true")
            fix.append("adaln_plain_ops: false")
        if self.enable_torch_compile and not self.torch_compile_fused_ln_modulate:
            off.append("torch_compile.fused_ln_modulate: false")
            fix.append("torch_compile.fused_ln_modulate: true")
        if off:
            raise ValueError(
                f"{', '.join(keys)} option AdaLN's fused LayerNorm + modulate, which {' and '.join(off)} "
                f"turn{'s' if len(off) == 1 else ''} off, so they would do nothing. Unset them or set "
                f"{' and '.join(fix)}."
            )
        if self.adaln_ln_modulate_bwd_fused_sum:
            if not self.enable_torch_compile:
                raise ValueError(
                    "adaln_ln_modulate_bwd_fused_sum is an Inductor pass that the compile step installs, so "
                    "without torch.compile it does nothing. Enable torch_compile or unset the key."
                )
            if self.use_triton_ops:
                raise ValueError(
                    "adaln_ln_modulate_bwd_fused_sum rewrites the opaque ln_modulate_backward op; with "
                    "use_triton_ops: true Inductor traces through the triton_op pair instead, which the pass "
                    "does not match, so the key would do nothing. Set use_triton_ops: false or unset the key."
                )
            # The local spec runs double_stack as per_block (model.py), which compiles the single blocks.
            if (
                self.transformer_impl == "transformer_engine"
                and self.torch_compile_strategy == "double_stack"
            ):
                raise ValueError(
                    "adaln_ln_modulate_bwd_fused_sum rewrites the backward of the single blocks, and "
                    "torch_compile_strategy: double_stack compiles the double blocks only, so the key would do "
                    "nothing. Use per_block, whole_model, single_stack, stack or full_dit, or unset the key."
                )

    def _validate_adaln_gemm_backend(self):
        """Refuse ``adaln_gemm_backend: turbo`` with ``enable_primus_turbo: false``.

        The AdaLN modulation linear's Turbo GEMMs are Primus-Turbo's, which that switch turns off, as it does the
        fused LayerNorm + modulate op the ``adaln_ln_modulate_*`` keys option. ``adaln_wgrad_main_grad`` is not
        refused: on ``hipblaslt`` it adds the weight gradient into ``main_grad`` on torch (no Turbo op, no
        ownership record), as Megatron's ``gradient_accumulation_fusion`` does.
        """
        if self.enable_primus_turbo is False and self.adaln_gemm_backend == "turbo":
            raise ValueError(
                "adaln_gemm_backend: turbo runs the AdaLN modulation linear on Primus-Turbo's AdaLN GEMMs, which "
                "enable_primus_turbo: false turns off. Set adaln_gemm_backend: hipblaslt or "
                "enable_primus_turbo: true."
            )

    def validate(self):
        """
        Validate Flux-specific configuration.

        Raises:
            ValueError: If configuration is invalid
        """
        # Call parent validation
        super().validate()

        # Flux-specific validations
        if self.num_joint_layers <= 0:
            raise ValueError(f"num_joint_layers must be positive, got {self.num_joint_layers}")

        if self.num_single_layers <= 0:
            raise ValueError(f"num_single_layers must be positive, got {self.num_single_layers}")

        if self.context_dim <= 0:
            raise ValueError(f"context_dim must be positive, got {self.context_dim}")

        if self.vec_in_dim <= 0:
            raise ValueError(f"vec_in_dim must be positive, got {self.vec_in_dim}")

        if self.theta <= 0:
            raise ValueError(f"theta must be positive, got {self.theta}")

        if len(self.axes_dim) != 3:
            raise ValueError(f"axes_dim must have 3 elements for 3D RoPE, got {len(self.axes_dim)}")

        if any(d <= 0 for d in self.axes_dim):
            raise ValueError(f"All axes_dim values must be positive, got {self.axes_dim}")

        self._validate_sensitive_layers_on_te_spec()

        # Validate RoPE fusion constraints
        if self.apply_rope_fusion:
            import warnings

            warnings.warn(
                "\n"
                "=" * 80 + "\n"
                "RoPE Fusion Enabled: Same-Resolution Batch Requirement\n"
                "=" * 80 + "\n"
                "RoPE fusion optimization requires ALL images in each training batch to have\n"
                "the SAME resolution (height and width). Variable-resolution batches will\n"
                "produce incorrect positional encodings and degrade model quality.\n"
                "\n"
                "Recommended data pipeline configurations:\n"
                "  1. Fixed resolution: All images resized to same size (e.g., 512x512)\n"
                "  2. Resolution bucketing: Group images by resolution in separate batches\n"
                "  3. Aspect ratio bucketing: Use bucketing with consistent dimensions\n"
                "\n"
                "=" * 80,
                UserWarning,
                stacklevel=2,
            )

    def _validate_sensitive_layers_on_te_spec(self):
        """Reject sensitive-layer settings the TransformerEngine spec cannot honour."""
        from primus.backends.megatron.core.transformer.diffusion_transformer_block import (
            uses_per_layer_quantization_context,
        )

        if self.transformer_impl == "local":
            return

        # Megatron can only switch a first/last layer's quantization off, so on
        # this spec those layers run in bf16 whatever else is asked for.
        if self.sensitive_layers_enabled and self.sensitive_layer_precision != "bf16":
            raise ValueError(
                f"sensitive_layer_precision={self.sensitive_layer_precision!r} is not supported on "
                "transformer_impl='transformer_engine', which can only keep sensitive layers in bf16; "
                "use sensitive_layer_precision: bf16, or transformer_impl: local with fp4"
            )

        # The stack and full_dit runners call the layers directly, so they miss
        # the per-layer contexts DiffusionTransformerBlock enters. This also
        # applies when first_last_layers_bf16 is set without sensitive_layers_enabled.
        if uses_per_layer_quantization_context(self) and self.torch_compile_strategy not in (
            "whole_model",
            "per_block",
        ):
            raise ValueError(
                f"bf16 first/last layers with fp8/fp4 on transformer_impl='transformer_engine' "
                f"needs torch_compile_strategy 'per_block' or 'whole_model', got "
                f"{self.torch_compile_strategy!r}: the stack runners bypass the per-layer "
                "quantization contexts that keep sensitive layers in bf16"
            )

        # An MXFP4 weight has no lazy column-wise copy, and TE quantizes one for
        # recompute only when an autocast is already active where the checkpoint
        # starts, which the per-layer contexts rule out.
        if uses_per_layer_quantization_context(self) and self.fp4 and self.recompute_granularity == "full":
            raise ValueError(
                "bf16 first/last layers with fp4 on transformer_impl='transformer_engine' cannot run "
                "with full activation recompute: the recomputed MXFP4 linears miss the column-wise "
                "weight their backward needs; turn recompute off, or use transformer_impl: local"
            )

    def get_num_layers(self):
        """
        Get total number of transformer layers.

        Returns:
            Total number of layers (joint + single)
        """
        return self.num_joint_layers + self.num_single_layers

    @classmethod
    def flux_535m(cls, **kwargs):
        """
        Create configuration for Flux 535M (minimal model for testing).

        Args:
            **kwargs: Override default parameters

        Returns:
            FluxConfig instance
        """
        defaults = {
            "num_joint_layers": 1,
            "num_single_layers": 1,
            "hidden_size": 3072,
            "num_attention_heads": 24,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def flux_12b(cls, **kwargs):
        """
        Create configuration for Flux 12B (standard model).

        Args:
            **kwargs: Override default parameters

        Returns:
            FluxConfig instance
        """
        defaults = {
            "num_joint_layers": 19,
            "num_single_layers": 38,
            "hidden_size": 3072,
            "num_attention_heads": 24,
        }
        defaults.update(kwargs)
        return cls(**defaults)
