# Model breadth on the diffusers path: FLUX.2 / Klein and Mochi-1

Two models are registered on the diffusers path (`model.impl: diffusers`). Both subclass the stock diffusers transformer
(`Flux2Transformer2DModel`, `MochiTransformer3DModel`; present in diffusers 0.43), keep its parameter names, and save
checkpoints that load in stock diffusers.

| Model name | Stock class | Declared capabilities | Not declared |
|---|---|---|---|
| `flux2` (FLUX.2 dev and Klein) | `Flux2Transformer2DModel` | `cp`, `fp8` (linears only), `mx` with `mx_formats` `mxfp8` (MXFP8 only), `lora` (`cp`, `lora` CPU-tested on tiny configs; `fp8` and `mx` see below) | every other MX format (not in `mx_formats`), `tp`, `ep`, `pp`, `varlen` |
| `mochi` (Mochi-1) | `MochiTransformer3DModel` | `lora` (CPU-tested on tiny configs) | `fp8`, `cp` (no stock `_cp_plan`), `mx`, `tp`, `ep`, `pp`, `varlen` |

Asking for an undeclared capability fails at config validation with the capability named.

Most of what follows was tested on CPU with tiny random-init configs and synthetic data. On MI355X GPUs both models have
run from random init on synthetic latents: a short smoke run each with every step finite, and a 200-step overfit run on one
fixed batch in which the loss falls; FLUX.2 Klein also ran with Ulysses context parallelism of 2. Both have also run with
released weights (FLUX.2 Klein base 4B, and Mochi-1 with all its blocks): the checkpoints load with no missing and no
unexpected key, 20 training steps keep the loss and the gradient norm finite, and the forward equals the diffusers
pipeline's bit for bit in fp32 and in bf16. With the trainer's default precision mode (fp32 weights under bf16 autocast) the
output differs from the stock bf16 pipeline's by that mode: the stock transformer under the same autocast gives ours bit for
bit. Those runs feed random numbers as latents and prompt, so their loss says nothing about fit, and there is no
performance claim.

**`fp8` is declared for FLUX.2 and not for Mochi-1.** Both models select the block linears for the FP8 swap
(`quant_filters`), and that selection is CPU-tested with a fake backend. A gradient and loss check against the real
Primus-Turbo FP8 linear on MI355X GPUs (tiny models, tensorwise and MXFP8) passed for FLUX.2 Klein, so FLUX.2 declares
`fp8`, and `mx` with `mx_formats=("mxfp8",)`: `linear: fp8` and `linear: mxfp8` pass config validation for it. The
attention backend was not part of that check, so `attention.backend: fp8` is refused for FLUX.2 at setup (the model
refuses it, before any weights are read) until a gate covers FP8 attention; `attention.backend: flash` and `sdpa` are
accepted, and the linears can stay FP8. No check has run any other MX format on FLUX.2, so a recipe that runs a GEMM in
one is refused, with the formats it runs and the ones FLUX.2 declares named (for example `linear: mxfp4`, or a group in
`mxfp4`). For Mochi-1 the gradient
cosines passed and the loss check failed: the BF16 reference itself diverges on the tiny Mochi-1 at the check's learning
rate, so that check cannot be read for it at that rate. At a lower learning rate, where the reference is stable, the
tensorwise FP8 loss gap was above the check's tolerance (the BF16 run was not repeated, so no noise floor was measured),
so Mochi-1 does not meet the loss check. The capability is not declared for Mochi-1, so `linear: fp8` and
`attention.backend: fp8` are refused at config validation for it.

## FLUX.2 / Klein

One class serves both: Klein is the same transformer with a smaller config and `guidance_embeds: false`; the checkpoint
config decides. Preset: `primus/configs/models/diffusion/flux2_klein_diffusers.yaml` (`model.name: flux2`).

* `predict`: `timestep` in `[0, 1]`, passed unscaled (the stock forward multiplies by 1000, `guidance` likewise). A model
  with a guidance embedder requires `guidance`; one without ignores it. Text-to-image only (no reference-image KV cache).
* Latents: 2x2-patchified, batch-norm normalized, packed to `[B, N, in_channels]`. The batch-norm statistics live in the
  VAE, so a dataset must hold normalized, patchified latents with `in_channels` channels (the model-space layout). The
  adapter refuses the VAE layout (`in_channels // 4` channels, which is not normalized) for datasets (`latents`, `online`,
  `preference_pairs`); only `synthetic_latents`, whose values are random, accepts it and patchifies it. Latents are
  `[B, C, H, W]`, or `[B, C, 1, H, W]` as the in-tree data sources emit them (the adapter squeezes `T == 1` and refuses
  `T > 1`). `conditioning` carries `encoder_hidden_states`, 3-D `img_ids` `[B, N, 4]` and `txt_ids` `[B, L, 4]`.
* Text: the stock pipeline always passes the encoder's own 512 rows (`max_sequence_length`), whose padding rows are not zero,
  and the transformer takes no text mask. The adapter passes every text row, so a batch whose text mask has padding (a data
  source that zero-padded short prompts to a common length) is refused: the prompt would train on another conditioning than
  inference uses, and a sample's prediction would depend on the other prompts of its batch. A cache must hold the full 512
  encoder rows of every prompt, padding rows included. The `synthetic_latents` source (all-true mask) is not affected, and
  neither is an `online` encoder that pads with non-zero rows and returns its tokenizer mask (only masked-out rows that are
  all zero count as padding). The refusal only sees padding inside a batch: a batch of one, or prompts of equal length, never
  show it, so a text length other than 512 is also warned about once per run (outside `synthetic_latents`).
* FLUX.2 dev training has no in-tree `guidance` source (no data source provides `batch["guidance"]`; Flux-1 dev has the
  same gap), and the dev shape is about 32B parameters (inferred from the diffusers defaults), which does not fit a
  1-GPU AdamW run. Use the Klein shape for single-GPU runs.
* Context parallelism uses the stock `_cp_plan` (splits image, text and both id tensors along dim 1: lengths must divide
  by the CP degree). Tested on CPU: gloo Ulysses 2 and 4 against one process, forward output and parameter gradients
  (`test_cp_flux2.py`). On two GPUs, a tiny random-init model with Ulysses 2 matched one GPU (compared: the parameters
  after one step in fp32, and the gradient norm in bf16 with the flash backend; a control that has to fail did fail), a
  short smoke run with Ulysses 2 had every step finite, and a separate one-step comparison with the `sdpa` backend is in
  the bullet on fp32 block parameters below. Not validated: ring CP, Ulysses 4 on GPUs, context parallelism at full size.
* `primus_diffusion_validation.decode` has no family for FLUX.2: `flux` is the FLUX.1 pipeline's decode, and FLUX.2's
  latents are patchified 4x wider with the batch-norm statistics in the VAE. Any `decode` value is refused at the start of
  the run (`validation_decode_families = ()` on the model), not at the first sample. Mochi-1 is the same.
* Context parallelism with fp32 block parameters under bf16 autocast and the native `sdpa` backend trains: tiny FLUX.2 on
  2 GPUs with Ulysses 2, one engine step, gave the loss and the parameter gradients of one GPU within bf16 tolerance.
  A tiny Qwen-Image, which has the same dtypes and is not refused, followed one GPU as well with Ulysses 2 and `sdpa`
  (two steps, same sample and noise).
  diffusers' `_native_attention_backward_op` (0.43.0) re-runs `scaled_dot_product_attention` on the saved q, k, v in the
  backward pass, and the fp32 QK-norm weights leave those tensors a mix of float and bfloat16, which SDPA accepts only
  under autocast. The engine (and so the trainer) calls `backward` inside its autocast context, so the combination is
  not refused at build time, and `compute_log_probs` inside the loss function of `train_batch` works. A caller with its
  own loop that runs the backward outside autocast fails there on the mixed dtypes (the same check ran on the GPU); it
  should use `backend: flash`, gather the blocks in bf16 under FSDP2 (`primus_diffusion_parallel.bf16_all_gather:
  blocks`) or load the model in bf16. Still refused: the backward of `DiffusersEngine.compute_log_probs` when it
  starts outside autocast (a hook on the result raises then), for FLUX.2 with context parallelism, fp32 blocks and
  the native `sdpa` backend. What fails is the backward, so what counts is the autocast state when `backward()` runs, not
  at the call: call `compute_log_probs` and run its backward inside `torch.autocast`, or use one of the ways out above.
  A loop of your own that builds its graph some other way is not checked.
* Random init (smokes): omit `load_from_pretrained_path` and give `model.config.arch` (diffusers constructor arguments,
  `{}` = stock dev shape) and optionally `seed`.
* Fine-tune example: `black-forest-labs/FLUX.2-klein-base-4B`, the undistilled Klein and the preset default.
  `FLUX.2-klein-4B` is the step-distilled variant: it has the same transformer shape, but it is not the usual fine-tuning
  target. Klein 4B shape (read from the hub `transformer/config.json`; no weights were loaded): 24 heads x 128, `num_layers`
  5, `num_single_layers` 20, `joint_attention_dim` 7680, `in_channels` 128, `mlp_ratio` 3.0, `axes_dims_rope` [32]*4,
  `rope_theta` 2000, `timestep_guidance_channels` 256, `guidance_embeds` false. A meta-device construction test uses it.

## Mochi-1

Preset: `primus/configs/models/diffusion/mochi_diffusers.yaml` (`model.name: mochi`).

* The stock network takes `1000 * (1 - sigma)` and predicts `x0 - noise`; the path contract is `sigma` in `[0, 1]`
  (1 = noise) and a `noise - x0` velocity. `predict` converts both. The convention is derived from `pipeline_mochi.py`
  and the scheduler's `invert_sigmas` and checked on CPU against the stock forward with the pipeline's reversed timestep
  and sign, and with released weights the forward equals `MochiPipeline`'s bit for bit; the stock scheduler step itself is not
  exercised. That the samplers need no Mochi code is inferred, not run. The per-sample loss equals
  the native Mochi loss at equal sigma only: the native port draws sigma from a shifted logit-normal, while this preset
  sets no timestep scheme, so a training run's loss curves are not comparable without matching the scheme.
* Attention backend: the Mochi attention processor calls `scaled_dot_product_attention` directly and has no
  attention-backend dispatch, so no Turbo backend can take effect. With `primus_diffusion_attention.backend` unset, the
  run uses and records `sdpa` for Mochi whatever the default backend of the other models is (the model sets
  `attention_dispatch = False`, which `attention.turbo.configured_backend(model)` reads). An explicit
  `backend: flash` or `fp8` is not silenced: it fails at setup, `fp8` at config validation (not declared) and `flash` in
  `set_attention_backend`.
* VAE `scaling_factor`: `normalize_latents` is `(x - mean) * scaling_factor / std` and `denormalize_latents` is
  `x * std / scaling_factor + mean`, the inverse that `MochiPipeline` applies before decoding. `load` reads
  `scaling_factor` from `vae/config.json` of a pipeline directory or hub repo (`vae_scaling_factor`); a bare transformer
  directory, a random-init model or a VAE config without the key gives 1.0, the diffusers default. The released files confirm
  both points that were open: the released VAE config's `scaling_factor` is that default, and the released scheduler config
  sets `invert_sigmas: true`.
* Zero gradients: the last block is built with `context_pre_only`, so its text output is dropped and the text query of
  its attention gets a gradient of exactly zero. `grad_zero_prefixes()` declares `attn1.add_q_proj.weight` and
  `attn1.norm_added_q.weight` of that block (a zero tensor, not `None`; they still run their backward, so the FLOPs count
  keeps them). Every other parameter gets a non-zero gradient. A check that wants a non-zero gradient on every
  parameter should skip the declared ones; the declared set is checked against a measured backward on a tiny model.
  A zero tensor is still a gradient, so these two parameters are not left alone: with a weight decay above 0
  (`optimizer.weight_decay`, default 0, which no Mochi preset sets) the optimizer shrinks each of them by
  `1 - lr * weight_decay` per step, and nothing else moves them. That holds under every sharding of this backend
  (`zero3`, `zero2`, `zero1` and `ddp` alike: each one reduces and steps the zero tensor like any other gradient), and with
  weight decay 0 they stay at their loaded values. The forward still computes with them, but the output does not depend on their values (the output of a tiny model
  is bit-equal with their initial values put back), so the shrinkage changes no output, and the checkpoint and the
  export keep both parameters. (Measured on a tiny Mochi-1 on CPU, 2 ranks for the sharded runs; not run on a GPU.)
* Known perf limit: the stock `MochiAttnProcessor2_0` does a `torch.nonzero` per sample per block, which is a host
  sync each time. That defeats the sync-free loop (it still resolves on under `policy: performance` when nothing else
  pins it off, and `sync_census: error` would raise) and is slow at batch > 1. The processor is correct otherwise; this is a limit of the
  stock code, not a correctness issue.
* Latents `[B, 12, F, H, W]`, used unpacked. `conditioning`: `encoder_hidden_states` (T5, 4096) and a boolean
  `encoder_attention_mask` (all-ones when the batch has none). `conditioning_adapter(normalize_latents=True)` applies the
  per-channel VAE statistics and the scaling factor to a raw-posterior dataset.
* Text mask of a latent cache: the `latents` source derives `text_mask` from the non-zero rows, so a Mochi cache must
  zero-pad its prompts. A cache that stored the T5 encoder's own padding rows, which are not zero, would get an all-true
  mask, and the padded positions would be attended to (`MochiPipeline` passes the tokenizer's attention mask). No shipped
  cache has that format, and no check can tell a raw padding row from a real one, so nothing refuses it; FLUX.2's
  refusal above has the same blind spot.
* Released weights: the repo `genmo/mochi-1-preview`, which the preset names, is gone from the Hub; it is not gated. The Hub
  answers `Repository not found`, with or without a token, so the preset's default path cannot download it. Set
  `PRETRAINED_PATH` (or `model.config.load_from_pretrained_path`) to a local directory in the diffusers format (the
  pipeline directory with `transformer`, `vae` and `model_index.json`). The native Mochi path falls back to a mirror when the
  Hub fails; this path does not.
* Random init: as for FLUX.2 (`arch`, `seed`).

## Not validated

Ring CP; Ulysses 4 and full-size context parallelism of FLUX.2 on GPUs; convergence and fit on real data; an FP8
capability for Mochi-1, and FP8 attention for FLUX.2 (refused at setup); the sync-free limit and any performance.
