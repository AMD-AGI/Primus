# AutoModel Diffusion Examples

Text-to-image and text-to-video training through the `automodel` backend,
which runs [AutoModel](https://github.com/NVIDIA-NeMo/Automodel)'s diffusion
recipe with Primus patches applied at startup. No AutoModel or diffusers source is
modified; see the [backend README](../../primus/backends/automodel/README.md)
for how the patches are organised.

Experiments live in [`configs/MI355X/diffusion/`](./configs/MI355X/diffusion/):

| Model | Experiments |
| --- | --- |
| Wan 2.2 T2V A14B | `wan2_2_t2v_a14b-*.yaml` (pretrain, finetune, synthetic, TE FP8), and `wan2_2_t2v_a14b_480p29f-{BF16,FP8}-pretrain.yaml` (synthetic 480x832 clips; FP8 with the traceable FP8 linear) |
| Wan 2.1 T2V 14B | `wan2_1_t2v_14b_480p29f-{BF16,FP8}-pretrain.yaml` (synthetic 480x832 clips; FP8 with the traceable FP8 linear) |
| FLUX.1-dev / schnell | `flux_1_dev-pretrain.yaml`, `flux_1_dev-synthetic.yaml`, `flux_1_schnell-synthetic.yaml`, `flux_1_schnell_sq256_synthetic-MXFP8-pretrain.yaml` (synthetic data, MX linear: MXFP8 forward and MXFP4 backward; it also sets the speed options: fused QKV with the fused q/k op, non-deterministic attention, Triton AdamW, and no host reads per step, with the `env:` lines explained in its header), `flux_1_schnell_sq256-{BF16,FP8}-pretrain.yaml` (256x256 encoded cache, BF16 with the FLUX fused ops or FP8 linears), `flux_1_schnell_sq256_synthetic-{BF16,FP8}-pretrain.yaml` (the same two recipes on synthetic data, so they need no dataset staged; half the batch), with `flux_1_schnell_sq256_bs64_synthetic-{BF16,FP8}-pretrain.yaml` siblings at the cache recipes' batch. The sq256 configs set their environment in a top-level `env:` block, which overrides the `GPU_MAX_HW_QUEUES=6` of the launch line below |
| FLUX.3 Image Klein base | `flux_3_klein_base-synthetic.yaml` (synthetic, text-to-image) |
| Qwen-Image-2.1 | `qwen_image_21-synthetic.yaml` (synthetic, text-to-image) |
| Ideogram-4 | `ideogram4-pretrain.yaml` (synthetic), `ideogram4-pretrain-cache.yaml` (encoded cache), `ideogram4-pretrain-ddp.yaml` (DDP + ZeRO-1), `ideogram4-pretrain-ddp-cache.yaml` (DDP + ZeRO-1, encoded cache) |

The `<model>-<PRECISION>-pretrain.yaml` names are the ones QA (Constellation) and the
[`tools/perf`](../../tools/perf/) catalog run: both read precision and mode from the
file name. `flux_1_schnell_sq256_synthetic-*` and the Wan `480p29f` configs set a
Hugging Face Hub id themselves, so they run without a local `/models` mount (the other
FLUX.1-schnell and Wan 2.2 configs read the preset's `/models` path); FLUX.1-schnell is
gated, so `HF_TOKEN` must belong to an account that accepted its license.

### Renamed configs

| Before | After |
| --- | --- |
| `flux_1_schnell-sq256-{bf16,fp8}-synthetic.yaml` | `flux_1_schnell_sq256_synthetic-{BF16,FP8}-pretrain.yaml` |
| `flux_1_schnell-sq256-{bf16,fp8}-synthetic-bs64.yaml` | `flux_1_schnell_sq256_bs64_synthetic-{BF16,FP8}-pretrain.yaml` |
| `flux_1_schnell-sq256-{bf16,fp8}.yaml` | `flux_1_schnell_sq256-{BF16,FP8}-pretrain.yaml` |
| `wan2_1_t2v_14b-480p29f{,-fp8}.yaml` | `wan2_1_t2v_14b_480p29f-{BF16,FP8}-pretrain.yaml` |
| `wan2_2_t2v_a14b-480p29f{,-fp8}.yaml` | `wan2_2_t2v_a14b_480p29f-{BF16,FP8}-pretrain.yaml` |

## Launch

Inside the Primus container, from the repository root:

```bash
USE_HIPBLASLT=1 TORCH_BLAS_PREFER_HIPBLASLT=1 HIP_FORCE_DEV_KERNARG=1 GPU_MAX_HW_QUEUES=6 \
GPUS_PER_NODE=8 \
bash ./runner/primus-cli direct -- train pretrain \
    --config examples/automodel/configs/MI355X/diffusion/<experiment>.yaml
```

Any config key can be overridden after `--config` as `key=value`, for example
`step_scheduler.max_steps=10`. Each experiment's header lists what it needs
before the first launch (model weights, a dataset, or a cache).

Pretraining (`model.mode: pretrain`) builds the transformer with random weights
from its `config.json`, so for a Hugging Face Hub id it downloads only the
repository's JSON files, not its weights and encoders (tens of GB per model).
A config that loads the full pipeline (`pipeline_spec.load_full_pipeline` with a
`pipeline_cls`), and fine-tuning, download the whole repository as before.

### The AutoModel pin

Primus pins AutoModel to the commit in `primus/_thirdparty.lock`, which is also the
`third_party/Automodel` submodule pointer. That commit requires
`transformers==5.18.0`, `torchao>=0.16.0` and, through its `diffusion` extra,
`diffusers>=0.39.0`. The prepare hook raises the diffusers floor to 0.42.1: the
FLUX.3 and Qwen-Image-2.1 recipes import classes first released in 0.42.0, and
0.42.1 is its security release. So the first launch in an image that ships an
older diffusers upgrades it, and installs torchao 0.18.0 from PyPI in place of
the image's ROCm build (its Python API is what diffusers uses; its compiled
extensions do not load on ROCm). These examples are verified with diffusers 0.42.1,
and FLUX.3 Image Klein's and Qwen-Image-2.1's GPU runs with 0.43.0; their CPU tests pass with both.
Published Primus images may ship no AutoModel or an older one, so
initialise the submodule before the first launch:

```bash
git submodule update --init third_party/Automodel
```

On each launch the prepare hook compares the importable AutoModel with
the pinned commit. If they differ, or the installed copy's metadata or
dependencies do not match its code, it installs the submodule editable with the
image's ROCm packages (torch, triton, aiter, flash-attn) held at their installed
versions, and logs why and every package version the install moved. If the
container runs as root over a checkout owned by your host user, git refuses the
checkout, so the hook adds the AutoModel checkout to git's global
`safe.directory` and says so.

Environment variables change that (`PRIMUS_SKIP_PIP` is the switch the other
backends' install hooks honour too):

| Variable | Effect |
| --- | --- |
| `AUTOMODEL_REINSTALL=1` | Always install. An explicit `BACKEND_PATH` / `AUTOMODEL_PATH` does too, and takes precedence over `AUTOMODEL_REINSTALL=0`. |
| `AUTOMODEL_REINSTALL=0` | Keep whatever copy is importable, with a warning if it looks stale. |
| `PRIMUS_SKIP_PIP=1` | Install nothing; stop if AutoModel is not importable. |

On a copy other than the pinned commit, a Primus repair that cannot find the
AutoModel code it patches logs a warning and leaves AutoModel's stock behaviour in
place.

## Settings

Training behaviour is set in the YAML: batch sizes, `fsdp.activation_checkpointing`
(`true` or `selective`), `fsdp.reshard_after_forward`, `fsdp.enable_compile`, and
so on. The Primus repairs that make those keys take effect are always on.

`fsdp.backend: megatron_fsdp` trains the diffusion transformer on Megatron-FSDP
instead of FSDP2, with `fsdp.zero_dp_strategy` (1, 2 or 3) and the other
`MegatronFSDPConfig` fields. It needs the `megatron-fsdp` package AutoModel pins
(0.5.0), and `model.torch_dtype` and `model.compute_dtype` both `bfloat16`. As on
FSDP2, gradients are reduced and the optimizer keeps its main weights in fp32,
unless `fsdp.reduce_dtype` or `fsdp.preserve_fp32_weights: false` says otherwise.
Context parallelism, LoRA, `fsdp.cpu_offload`, Dion-family optimizers and
`fsdp.overlap_param_gather: false` below ZeRO-3 are refused. FSDP2-only keys such
as `fsdp.reshard_after_forward` are dropped with a log line. Unlike FSDP2,
activation checkpointing stays off unless `fsdp.activation_checkpointing: true`
turns it on, and then covers FLUX.1, FLUX.3, Qwen-Image-2.1 and Ideogram-4 only: Primus checkpoints
their blocks itself, and AutoModel skips its own checkpointing on Megatron-FSDP,
so any other model stops after wrapping. `selective` is refused. Checkpoint
saving is untested on this path. Runs so far are on one MI355X node with
synthetic data: FLUX.1-schnell and Ideogram-4 on ZeRO-1. FLUX.3 and Qwen-Image-2.1
have not been run on this path yet. ZeRO-1 keeps a full copy
of the parameters and gradients on every rank, and a run that does not fit can
fail on one rank with a hipBLAS allocation error while the others wait in a
collective until the timeout, which looks like a hang.

Primus features that AutoModel has no setting for are configured in top-level
`primus_*` sections of the module config, either in the experiment's
`overrides:` or on the launch line (`primus_profiler.enabled=true`). Primus
removes these sections before the config reaches AutoModel. Every feature is
off by default, and the module that implements it documents its remaining keys.

| Setting | Effect |
| --- | --- |
| `primus_profiler.enabled` | torch profiler traces of a few steady-state steps, one per rank, written under `diffusion_profile/` in the experiment directory |
| `primus_turbo.fp8_linear`, `primus_turbo.mxfp4_linear`, `primus_te.mxfp4_linear` | FP8 / MXFP4 linear layers. At most one of these and `primus_turbo.mx_linear` applies, and it turns on `model.transformer_engine_linear`, the AutoModel setting that performs the swap. MXFP4 is experimental. |
| `primus_turbo.fp8_linear_impl: traceable`, `fp8_linear_dgrad_layout` | Tensorwise FP8 linear that torch.compile traces: Turbo's quantize and FP8 GEMM ops with the native layouts and primitive-only autograd state, so a block compiles as one graph. `fp8_linear_dgrad_layout: nt` runs the input-gradient GEMM against a transpose of the FP8 weight. Tensorwise granularity only. |
| `primus_turbo.fp8_linear_delayed_scaling`, `fp8_linear_amax_warmup_steps`, `fp8_linear_amax_refresh_interval`, `fp8_linear_inductor_cast`, `fp8_linear_shared_input_scales`, `fp8_linear_gemm_backend`, `fp8_linear_delayed_gradient_scale`, `fp8_linear_scale_log` | With `fp8_linear_impl: traceable`: keep one scale per operand and refresh it on a schedule (the first forwards, then every n-th), cast with the stored scale in between, optionally as plain ops Inductor fuses, shared between linears that read one tensor; set the default FP8 GEMM backend. An operand whose amax grows past its stored scale between refreshes can be clipped. The output gradient keeps a dynamic scale unless `fp8_linear_delayed_gradient_scale: true` (default false). See `quantization/_fp8_delayed_scaling.py`. With `fp8_linear_scale_log: <dir>` (needs `fp8_linear_delayed_scaling: true`) each rank logs the stored scales before every refresh, to see how far each operand's amax moves between refreshes (a growing amax is a clipping risk); a failed write stops the log, not the run. |
| `primus_turbo.fp8_linear_bf16_names` | A regular expression: FP8 swap candidates whose module name inside the transformer (as the swap's log prints it, after the transformer's name) it matches (`re.search`, unanchored) stay in bf16, for example `ffn[.]net[.]2$` for the FFN down-projection. Applies with either `fp8_linear_impl`; the MXFP4 swaps do not read it. |
| `primus_turbo.mx_linear` | MX linear layers: the forward GEMM runs in MXFP8 and the two backward GEMMs in MXFP4, on Primus-Turbo's FlyDSL kernels, which run on gfx950 only. Each layer calls Primus-Turbo's `gemm_fp8` with an MXFP4 backward, which Primus-Turbo pull requests #800 and #826 add, and the swap refuses a Primus-Turbo without it. It converts only layers whose input and output sizes are both multiples of 256. Like the other linear swaps it turns on `model.transformer_engine_linear`, and at most one swap applies: it wins over `primus_turbo.fp8_linear` and `primus_turbo.mxfp4_linear` and loses to `primus_te.mxfp4_linear`. The FP8 swap's `fp8_linear_granularity: mx_blockwise` runs all three GEMMs in MXFP8, and this one pairs the two formats. FlyDSL is the layer's own default library. Set `PRIMUS_TURBO_STRICT_DISPATCH=1` and `PRIMUS_TURBO_AUTO_TUNE=0` for the job, as the example config's `env:` block does, so that a GEMM FlyDSL cannot take stops the run instead of falling back to another library, and repeated runs pick the same kernels. A library that `PRIMUS_TURBO_GEMM_BACKEND` names for FP8 or FP4 still overrides `mx_gemm_backend`, and the swap logs a warning when it does. The layer needs BF16 weights and BF16 activations on one device, and raises at the first forward otherwise. The other keys, all in the `primus_turbo` section: `mx_forward` (`mxfp8`, the only value), `mx_backward` (`mxfp4`, the only value), `mx_scale_rounding_mode` (`0`, `1` or `2`, default `1`; the E8M0 scale rule of the backward's MXFP4 quantizers. Mode 1 raises a block's scale whenever its largest value would not fit, so it never clips that value. Primus-Turbo's default, mode 0, which `primus_turbo.mxfp4_linear` keeps, clips it when its mantissa lies between 1.5 and 1.75), `mx_gemm_backend` (`flydsl`, the only value) and `mx_keep_bf16` (name prefixes kept in BF16, as a list or a comma-separated string, default `condition_embedder.`). Any other value raises when the swap runs. `mx_backward` is this layer's own key: the MXFP4 swap's `mxfp4_backward` does nothing here, and the TorchTitan backend's `use_turbo_mx_linear` is that backend's own layer. Convergence with this layer is not established. The example config leaves `flux_fused_gelu` and `flux_fused_adaln` off, because they need stock BF16 linears, and turns `flux_fused_qk_norm_rope` on with fused q, k and v projections. |
| `primus_turbo.fp8_attention`, `primus_turbo.nondeterministic_attention` | Primus-Turbo kernels behind `model.attention_backend: flash` or `aiter`. No effect with another backend, or with Ideogram-4's variable-length attention. Under context parallelism (`fsdp.cp_size` above 1), `nondeterministic_attention` runs Turbo's sequence-parallel kernel on diffusers' ulysses and ring groups; causal attention, `ulysses_anything` / `ring_anything`, cross-attention and head counts that do not divide by the ulysses degree keep the backend's own path, with a warning, as does every context-parallel call with `fp8_attention`. With `fsdp.activation_checkpointing: selective`, the Turbo attention output is kept rather than recomputed in the backward. |
| `primus_turbo.attention_backend: xattention`, `primus_turbo.xattention_fp8_ds_headroom` | Experimental. xAttention's kernels behind `model.attention_backend: flash` or `aiter`, in place of the two overrides above: `primus_turbo.fp8_attention` then selects xAttention's fp8 kernels (off: bf16, whose backward has an open issue; MI355X has fp8 kernels only), and `nondeterministic_attention` is refused with a warning. Needs an xAttention build (`XATTENTION_ROOT`, or `BUILD_XATTENTION=1`); calls the kernels cannot serve keep the backend's own path, with a warning. Checked with unit tests only: no AutoModel run has trained on it end to end. The earlier `primus_xattention.*` settings are refused. |
| `primus_mfsdp.no_param_reshard` | With `fsdp.backend: megatron_fsdp` below ZeRO-3, gather the parameters once per step instead of releasing them after each block's forward and gathering them again for its backward. |
| `primus_train.defer_host_sync` | Move the train loop's per-step loss and gradient-norm host syncs to logging steps, so the CPU can queue work ahead of the GPU. Logged values are unchanged; between logging steps the loss and gradient norm stay GPU tensors. If AutoModel's loop no longer matches the rewrite, the patch logs an error naming this setting and the loop runs unchanged. |
| `primus_train.fast_grad_clip` | Scale clipped gradients with one fused multiply per device and dtype instead of one kernel per tensor, on AutoModel's sharding-aware clip (FSDP2 DTensor gradients, pipeline or expert parallelism); DDP and single-GPU runs are unaffected. Bit-identical to torch's clipping. It rebinds `torch.nn.utils.clip_grads_with_norm_` for the whole process, and the binding calls torch's own function while the setting is off. |
| `primus_train.clip_in_adam` | Applies AutoModel's gradient-clipping scale inside the fused AdamW step (`grad_scale`) instead of one multiply per parameter, when a single fused, non-capturable `torch.optim.AdamW` owns exactly the clipped parameters that have a gradient and the gradients are fp32 (the optimizers the diffusion recipe's loop steps after each clip; a clip made outside that loop is applied as usual). Any other optimizer, or several, get the usual clip before their step. Between the clip call and the step the gradients are unclipped. Not combined with `primus_train.fast_grad_clip`. |
| `primus_perf.emit_model_tflops` | **On by default.** Before the train loop, log one `[PERF] model_tflops_per_sample=<f> tflops_convention=model_flops` line on rank 0: the model FLOPs (1 forward + 2 backward, no recompute) of one sample, so a log reader can derive TFLOP/s per GPU as that times `samples_per_sec_per_gpu` (`primus.tools.metrics.automodel_log`). FLUX.1 and Wan on the synthetic dataloaders only; other models and real-data loaders log nothing. Changes no numerics; set `false` to omit the line. |
| `primus_perf.flux_single_block_fresh_outputs` | FLUX.1: the single-stream blocks return two fresh tensors instead of two slices of one, which removes a fill, a copy and an add at every block boundary in the backward when the blocks are compiled (`fsdp.enable_compile: true`). Without compilation the clones are extra copies. |
| `primus_perf.flux_fused_gelu` | FLUX.1: the MLP's up-projection and tanh GELU (both block types), and the single-stream block's concatenation, as Primus-Turbo's `linear_gelu`. Takes stock `nn.Linear` modules in BF16 only. |
| `primus_perf.flux_fused_qk_norm_rope` | FLUX.1 attention's q/k RMSNorm, RoPE and text/image concatenation as Primus-Turbo's `dit_qk_norm_rope`, which also adds the QKV biases and returns their gradients. Needs fused QKV projections (`model.fuse_qkv_projections`) and head dimension 128. |
| `primus_perf.flux_fused_adaln` | FLUX.1 single-stream blocks: concatenation, LayerNorm and modulation as Primus-Turbo's `adaln_modulate`. gfx950 only; needs `primus_perf.flux_fused_gelu`. |
| `primus_perf.flux_fused_adaln_dual` | FLUX.1 dual-stream blocks: the gated residual and the second LayerNorm and modulation of both streams as Primus-Turbo's `gated_residual_adaln`. gfx950 only. |
| `primus_perf.flux_qkv_bias_in_op` | FLUX.1, default off: with MX linears (`primus_turbo.mx_linear`) as the fused QKV projections, their GEMMs run without the bias add, and the q/k op adds each bias once and returns its gradient. Needs `primus_perf.flux_fused_qk_norm_rope` and fused QKV projections. |
| `primus_perf.flux_qk_rope_bf16_tables` | FLUX.1, default off: hands the q/k op the rotary tables cast to BF16, which the op's FlyDSL backward on gfx950 needs (training passes FP32 tables, for which it runs its Triton backward). Needs `primus_perf.flux_fused_qk_norm_rope`. Not bit-identical, since RoPE then uses cos and sin values rounded to BF16. |
| `primus_perf.inductor_coordinate_descent_tuning` | Default off: turns on `torch._inductor.config.coordinate_descent_tuning` before any model is compiled, so each generated Triton kernel's launch parameters are tuned (faster kernels, longer compile). Any model of this backend. |
| `primus_perf.inductor_combo_kernels` | Default off: turns on `torch._inductor.config.combo_kernels`, so independent small kernels of a compiled graph launch as one. Not bit-identical to separate kernels, since a combined reduction can sum in a different order. Any model of this backend. |
| `primus_wan.compact_cross_kv` | Wan: with `model.fuse_qkv_projections` and `model.compact_fused_qkv_projections`, also remove the cross-attention `to_k` / `to_v` that fusion leaves unused (cross-attention uses `to_q` and `to_kv`). Saves their FSDP all-gathers and optimizer state; the forward is unchanged. |
| `primus_wan.skip_zero_dropout` | Wan: `nn.Dropout(p=0)` returns its input instead of copying it (ATen's dropout copies even at `p == 0`; outside a compiled region that is a copy of each attention output and FFN gradient). Every other dropout is unchanged. |
| `primus_wan.ac_keep_self_attention`, `primus_wan.ac_keep_ffn_up`, `primus_wan.ac_keep_qkv` | Wan, with `fsdp.activation_checkpointing: true` on FSDP2: full activation checkpointing that keeps each block's self-attention outputs, so the recompute does not run the attention forward again; `ac_keep_ffn_up` / `ac_keep_qkv` also keep the FFN up-projection's / fused QKV projection's outputs. Costs the memory of the kept tensors. Not applied with tensor parallelism. |
| `primus_perf.wan_ac_keep_ffn_down_fused` | Wan, with `primus_wan.ac_keep_self_attention`: the FFN down-projection and its gated residual run as Primus-Turbo's `ffn_down_gated_residual`, and its output is kept through full recompute, so the recompute skips the FFN-down GEMM and the backward forms the gate gradient without the FFN-down output. Declines with a warning when Primus-Turbo has no such op; not applied with tensor parallelism. |
| `primus_wan.ac_wrap_blocks` | Wan, with `primus_wan.ac_keep_self_attention` and full activation checkpointing on FSDP2: checkpoint only the first N transformer blocks, so the remaining blocks keep all their activations (more memory, less recompute). Unset or `0` checkpoints every block, exactly as without the key. Any other value must be an integer from 1 to the number of blocks, otherwise the run stops with an error before the model is changed; the log line `wrapped N of M blocks` confirms the count. N is counted per transformer: each transformer this parallelizer receives gets its first N blocks checkpointed. Ignored, with a warning (never an error, whatever the value), without `ac_keep_self_attention`, under selective checkpointing, with checkpointing off and with tensor parallelism. |
| `primus_perf.wan_fused_qk_norm_rope` | Wan self-attention: the QK RMSNorm across heads and the RoPE on the packed QKV as Primus-Turbo's `qk_rmsnorm_rope_across_heads`. Any head layout that op supports (an even RoPE head dim and at most 16384 channels for q; see its documentation), with fused QKV projections; other calls keep the stock path. Declines with a warning when the installed Primus-Turbo lacks its ops or diffusers' code differs from the one it re-implements. |
| `primus_perf.wan_fused_adaln_ln_bwd` | Wan blocks: the three LayerNorms (adaLN modulation, gated residual + affine LayerNorm) with Primus-Turbo's single-pass backwards (`adaln_modulate_bsh`, `adaln_modulate_bsh_alias`, `ln_gated_residual_bsh`). BF16 blocks only. Declines with a warning when the installed Primus-Turbo lacks its ops or diffusers' code differs from the one it re-implements. |
| `primus_perf.wan_fused_gelu_bwd_bias` | Wan FFN: the tanh-GELU backward and the up-projection's bias gradient in one pass with Primus-Turbo's `gelu_tanh_backward_bias`. Declines with a warning when the installed Primus-Turbo lacks its ops or diffusers' code differs from the one it re-implements. |
| `primus_ideogram4.varlen_attention` | Ideogram-4 variable-length packed attention. Its backward is non-deterministic: the deterministic kernel needs far more memory at image-sized sequences. |
| `primus_ideogram4.ac_every: n` | Ideogram-4: checkpoint every nth block instead of all |
| `primus_ideogram4.zero1` | ZeRO-1 optimizer sharding on the DDP path. A ZeRO-1 run cannot save or resume: model checkpoint saving (`checkpoint.enabled`, which defaults to true) must be set to false, or the optimizer build raises. Single-rank and FSDP2 runs keep the plain optimizer, with a warning. Tested on a single node only. |

### Numerics of the FLUX speed options

Each speed option below is labelled "not bit-identical" when it changes the order or the precision of some arithmetic by design, with the reason. When a test holds an option within BF16 noise or a stated tolerance of its control, the option's row says so and names the control. "Not checked" means neither the design nor a test settles it. Comparing whole runs cannot settle it either: two identical deterministic runs of the example config already differ in the last digits of the loss from the second step.

| Option | Label |
| --- | --- |
| `primus_perf.flux_fused_qk_norm_rope` | not bit-identical: the op adds the QKV bias after the GEMM output is rounded to BF16, and sums the bias gradient in another order. The block tests hold outputs and gradients within BF16 noise of diffusers' block. |
| `primus_perf.flux_qkv_bias_in_op` | not bit-identical: the bias gradient is summed in another order. The block tests hold the MX block within tolerance of the same block run by diffusers' processor. |
| `primus_perf.flux_qk_rope_bf16_tables` | not bit-identical: RoPE uses cos and sin values rounded to BF16, so the pair is no longer an exact rotation. The block tests hold outputs and gradients within BF16 noise of diffusers' block. |
| `primus_turbo.nondeterministic_attention` | not bit-identical: the backward is non-deterministic by design, so two runs differ |
| `primus_perf.inductor_coordinate_descent_tuning` | not bit-identical: a tuned block size can change the order in which a generated reduction sums |
| `primus_perf.inductor_combo_kernels` | not bit-identical: a combined reduction can sum in a different order |
| `NCCL_MAX_CTAS`, `NCCL_MIN_CTAS` in the example config's `env:` block | not checked |
| `TritonFusedAdamW` as the example config's optimizer | not bit-identical: its own kernel computes the update. The TorchTitan backend's tests hold it within tolerance of PyTorch's fused AdamW. |

## Ideogram-4 setup

The transformer is randomly initialised from a weightless config directory, so no
transformer weights are needed. Writing that directory needs the diffusers the
pinned AutoModel brings in, so on a fresh image install it first by running the
prepare hook once (a launch runs the same hook):

```bash
PYTHONPATH=. python3 runner/helpers/hooks/train/pretrain/automodel/prepare.py \
    --primus_path . --data_path ./data \
    --config examples/automodel/configs/MI355X/diffusion/ideogram4-pretrain.yaml
python tools/automodel/make_ideogram4_config_dir.py --out <config_dir>
```

Then launch with `model.pretrained_model_name_or_path=<config_dir>`. The cache
experiment also needs an encoded cache, built once on a single GPU. The text
encoder (Qwen3-VL-8B-Instruct) is public. The autoencoder is read from
`ideogram-ai/ideogram-4-nf4-diffusers`, which is gated on Hugging Face: accept
its terms and set `HF_TOKEN` for the build, or pass `--vae-source` a local copy.
Training reads only the cache and needs neither.

```bash
bash ./runner/primus-cli direct --single -- data automodel-cache --model ideogram4 \
    --image-dir /path/to/images --caption-dir /path/to/captions \
    --output-dir /path/to/cache --resolution 256 --max-text-tokens 256
```

A caption longer than `--max-text-tokens` is skipped, not truncated, and the
skip counts are printed at the end and recorded in the cache's `metadata.json`.
The budget counts the chat-templated tokens the text encoder sees, not only the
caption's own. The default is 128, which drops most long prompts; raise it
before treating a small cache as the whole dataset. A rebuild into the same
`--output-dir` replaces the cache there.

Then launch with `data.dataloader.cache_dir=/path/to/cache` as well.

Use `ideogram4-pretrain-cache.yaml` for FSDP2, or `ideogram4-pretrain-ddp-cache.yaml` for the DDP/ZeRO-1 path.

The presets train on the stock attention path. The variable-length attention
processor is opt-in, because its backward is non-deterministic and it needs
Primus-Turbo. To enable it, and the per-layer compilation it is designed for,
add to the experiment's `overrides:`

```yaml
primus_ideogram4:
  varlen_attention: true
  # precompute_cu_seqlens: true   (the default) the adapter builds the packing on
  #                               the host; false falls back to deriving it from
  #                               the mask in every layer, for A/B comparison only
fsdp:
  enable_compile: true
```

Context parallelism (`fsdp.cp_size` above 1) is available on the FSDP2 path. The
degree has to divide both the world size and the attention head count, and it
cannot be combined with `primus_ideogram4.varlen_attention`. The packed sequence
is left-padded so its length is divisible by the degree; a caption plus grid
that is not already a multiple still trains.

## FLUX.3 Image Klein setup

The base transformer is randomly initialised from a weightless config directory.
Both FLUX.3 Image Klein repositories on Hugging Face are gated, their config files
included, so the tool writes the released base config from values it holds itself
and downloads nothing. As for Ideogram-4, run the prepare hook once on a fresh
image so the FLUX.3 diffusers is installed:

```bash
PYTHONPATH=. python3 runner/helpers/hooks/train/pretrain/automodel/prepare.py \
    --primus_path . --data_path ./data \
    --config examples/automodel/configs/MI355X/diffusion/flux_3_klein_base-synthetic.yaml
python tools/automodel/make_flux3_config_dir.py --out <config_dir>
```

Then launch with `model.pretrained_model_name_or_path=<config_dir>`. Training uses
AutoModel's `flux3` adapter unchanged, on synthetic latents and text features.
`--overrides '{"num_layers": 1, "num_single_layers": 4}'` writes a smaller model
for a single-GPU smoke run.

The experiment is text-to-image only. FLUX.3's reference-image stream gets no
gradient in that mode, which FSDP2 accepts because every rank skips it in every
step; the exported checkpoint carries it untrained. There is no DDP preset, since
DDP would need `find_unused_parameters`, and context parallelism is not available
(`fsdp.cp_size` must stay 1). FLUX.3 has not been run on Megatron-FSDP
(`fsdp.backend: megatron_fsdp`). The step-distilled checkpoint (`flow_map`)
cannot be trained with this adapter, and the tool refuses it.

## Qwen-Image-2.1 setup

The transformer is randomly initialised from a weightless config directory. The
tool writes the released transformer config from values it holds itself, with no
Hub access, so a run works offline and reads nothing from the model repository;
given the repo id instead, Primus fetches only the repository's JSON config
files. As for FLUX.3, run the prepare hook once on a fresh image so the
Qwen-Image-2.1 diffusers is installed:

```bash
PYTHONPATH=. python3 runner/helpers/hooks/train/pretrain/automodel/prepare.py \
    --primus_path . --data_path ./data \
    --config examples/automodel/configs/MI355X/diffusion/qwen_image_21-synthetic.yaml
python tools/automodel/make_qwen_image_21_config_dir.py --out <config_dir>
```

Then launch with `model.pretrained_model_name_or_path=<config_dir>`. Training uses
AutoModel's `qwen_image_21` adapter unchanged, on synthetic latents and
right-padded text features with a mask. `--overrides '{"num_layers": 4}'` writes
a smaller model for a single-GPU smoke run. An override of `context_in_dim` or
`in_channels` also needs `data.dataloader.text_dim` or `data.dataloader.in_channels`
set to match, or the run fails at its first forward.

The adapter runs one transformer call per sample, trimmed to that sample's
prompt, so a step makes `local_batch_size` forward calls per block, and with
`fsdp.reshard_after_forward: true` each call all-gathers every block again. With
activation checkpointing on and `local_batch_size` above 1, that setting does not
lower peak memory either; it does at `local_batch_size` 1.
`data.dataloader.min_text_seq_len` gives the synthetic prompts varying lengths.
Setting it together with `fsdp.enable_compile: true` and whole-block
checkpointing fails at the first backward, so keep it unset when compiling. Attention runs on PyTorch SDPA:
diffusers' block-causal attention dispatches with no backend in training, so
`model.attention_backend` and the Primus-Turbo attention settings do not apply.
Context parallelism is not available (`fsdp.cp_size` must stay 1).
