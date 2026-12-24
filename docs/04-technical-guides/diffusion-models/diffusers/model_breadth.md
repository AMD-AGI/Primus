# Model breadth on the diffusers path: FLUX.2 / Klein and Mochi-1

Two models are registered on the diffusers path (`model.impl: diffusers`). Both subclass the stock diffusers transformer
(`Flux2Transformer2DModel`, `MochiTransformer3DModel`; present in diffusers 0.43), keep its parameter names, and save
checkpoints that load in stock diffusers.

| Model name | Stock class | Declared capabilities | Not declared |
|---|---|---|---|
| `flux2` (FLUX.2 dev and Klein) | `Flux2Transformer2DModel` | `cp`, `lora` (CPU-tested on tiny configs) | `fp8`, `mx`, `tp`, `ep`, `pp`, `varlen` |
| `mochi` (Mochi-1) | `MochiTransformer3DModel` | `lora` (CPU-tested on tiny configs) | `fp8`, `cp` (no stock `_cp_plan`), `mx`, `tp`, `ep`, `pp`, `varlen` |

Asking for an undeclared capability fails at config validation with the capability named.

Everything below was tested on CPU with tiny random-init configs and synthetic data. Nothing here has run on a GPU or with
released weights, and there is no performance claim.

**`fp8` is not declared for either model.** Both models select the block linears for the FP8 swap (`quant_filters`), and
that selection is CPU-tested with a fake backend. No gradient check against the real Primus-Turbo FP8 linear has been
run, so `linear: fp8` and `attention.backend: fp8` are refused at config validation until one passes.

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
* FLUX.2 dev training has no in-tree `guidance` source (no data source provides `batch["guidance"]`; Flux-1 dev has the
  same gap), and the dev shape is about 32B parameters (inferred from the diffusers defaults), which does not fit a
  1-GPU AdamW run. Use the Klein shape for single-GPU runs.
* Context parallelism uses the stock `_cp_plan` (splits image, text and both id tensors along dim 1: lengths must divide
  by the CP degree). Tested on CPU only: gloo Ulysses 2 and 4 against one process, forward output and parameter gradients
  (`test_cp_flux2.py`). Not validated: ring CP, CP4, real shapes, any GPU run.
* Context parallelism with fp32 block parameters under bf16 autocast needs `primus_diffusion_attention.backend: flash`.
  With the native `sdpa` backend, diffusers' `_native_attention_backward_op` (0.43.0) re-runs
  `scaled_dot_product_attention` on the saved q, k, v in the backward pass, outside the forward's autocast, and the fp32
  QK-norm weights leave those tensors a mix of float and bfloat16, which SDPA rejects. The model refuses the combination
  when the context-parallel plan is built (`check_context_parallel`), so the run stops at setup instead of at the first
  backward. The ways out are `backend: flash`, gathering the blocks in bf16 under FSDP2
  (`primus_diffusion_parallel.bf16_all_gather: blocks`) or loading the model in bf16. The failure is read from the
  diffusers source; this combination has not been run on a GPU against 0.43.0.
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
  and sign; the stock scheduler step itself is not exercised, and it was not run with released weights. That the samplers need no Mochi code is inferred, not run. The per-sample loss equals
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
  directory, a random-init model or a VAE config without the key gives 1.0, the diffusers default. Not confirmed (the repo
  `genmo/mochi-1-preview` is gated, HTTP 401 without a token): the value the released VAE config carries, and that the
  released scheduler config sets `invert_sigmas: true`.
* Known perf limit: the stock `MochiAttnProcessor2_0` does a `torch.nonzero` per sample per block, which is a host
  sync each time. That defeats the sync-free loop (it still resolves on under `policy: performance` when nothing else
  pins it off, and `sync_census: error` would raise) and is slow at batch > 1. The processor is correct otherwise; this is a limit of the
  stock code, not a correctness issue.
* Latents `[B, 12, F, H, W]`, used unpacked. `conditioning`: `encoder_hidden_states` (T5, 4096) and a boolean
  `encoder_attention_mask` (all-ones when the batch has none). `conditioning_adapter(normalize_latents=True)` applies the
  per-channel VAE statistics and the scaling factor to a raw-posterior dataset.
* Random init: as for FLUX.2 (`arch`, `seed`).

## Not validated

Released weights; any GPU run (smoke, context parallelism, FP8, diffusers 0.43.0); ring CP and CP4; real shapes and
memory (Klein 4B, Mochi-1 10B); the sync-free limit and any performance.
