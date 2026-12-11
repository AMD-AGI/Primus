# Model breadth on the diffusers path: FLUX.2 / Klein and Mochi-1

Two models are registered on the diffusers path (`model.impl: diffusers`). Both subclass the stock diffusers transformer
(`Flux2Transformer2DModel`, `MochiTransformer3DModel`; present in diffusers 0.43), keep its parameter names, and save
checkpoints that load in stock diffusers.

| Model name | Stock class | Declared capabilities | Not declared |
|---|---|---|---|
| `flux2` (FLUX.2 dev and Klein) | `Flux2Transformer2DModel` | `cp`, `fp8`, `lora` (`cp`: CPU-tested and run on 2 GPUs, tiny configs; `fp8`: CPU-tested on tiny configs, GPU not run) | `mx`, `tp`, `ep`, `pp`, `varlen` |
| `mochi` (Mochi-1) | `MochiTransformer3DModel` | `fp8` (linears only; CPU-tested on tiny configs; fp8 GPU not run), `lora` | `cp` (no stock `_cp_plan`), `mx`, `tp`, `ep`, `pp`, `varlen` |

Asking for an undeclared capability fails at config validation with the capability named.

## FLUX.2 / Klein

One class serves both: Klein is the same transformer with a smaller config and `guidance_embeds: false`; the checkpoint
config decides. Preset: `primus/configs/models/diffusion/flux2_klein_diffusers.yaml` (`model.name: flux2`).

* `predict`: `timestep` in `[0, 1]`, passed unscaled (the stock forward multiplies by 1000, `guidance` likewise). A model
  with a guidance embedder requires `guidance`; one without ignores it. Text-to-image only (no reference-image KV cache).
* Latents: 2x2-patchified, batch-norm normalized, packed to `[B, N, in_channels]`. The batch-norm statistics live in the
  VAE, so a dataset must hold normalized latents (the adapter accepts the model-space layout, or the VAE layout and then
  only patchifies). Latents are `[B, C, H, W]`, or `[B, C, 1, H, W]` as the in-tree data sources (`synthetic_latents`,
  `latents`, `online`) emit them (the adapter squeezes `T == 1` and refuses `T > 1`). `conditioning` carries
  `encoder_hidden_states`, 3-D `img_ids` `[B, N, 4]` and `txt_ids` `[B, L, 4]`.
* FLUX.2 dev training has no in-tree `guidance` source (no data source provides `batch["guidance"]`; Flux-1 dev has the
  same gap), and the dev shape is about 32B parameters (inferred from the diffusers defaults), which does not fit a
  1-GPU AdamW run. Use the Klein shape for single-GPU runs.
* Context parallelism uses the stock `_cp_plan` (splits image, text and both id tensors along dim 1: lengths must divide
  by the CP degree). Tested on CPU only: gloo Ulysses 2 and 4 against one process, forward output and parameter gradients
  (`test_cp_flux2.py`). Also measured on 2 GPUs (see "GPU evidence" below): Ulysses 2 against one GPU in fp32, and Turbo
  Ulysses in bf16. Not validated: ring CP, CP4, real shapes, bf16 with the native sdpa backend under CP.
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
* Mochi `fp8` is linears only: the Mochi attention processor calls `scaled_dot_product_attention` directly and has no
  attention-backend dispatch, so `primus_diffusion_attention.backend: fp8` (or any Turbo backend) is refused at setup.
* Not confirmed (the repo `genmo/mochi-1-preview` is gated, HTTP 401 without a token): the VAE `scaling_factor` (the
  adapter ignores it, which is right if it is 1.0, the diffusers default; the docstring quotes 1.15258426) and that the
  released scheduler config sets `invert_sigmas: true`.
* Known perf limit: `MochiAttnProcessor2_0` does a `torch.nonzero` per sample per block (host syncs): incompatible with
  the sync-free loop and slow at batch > 1.
* Latents `[B, 12, F, H, W]`, used unpacked. `conditioning`: `encoder_hidden_states` (T5, 4096) and a boolean
  `encoder_attention_mask` (all-ones when the batch has none). `conditioning_adapter(normalize_latents=True)` applies the
  per-channel VAE statistics to a raw-posterior dataset.
* Random init: as for FLUX.2 (`arch`, `seed`).

## GPU evidence

Measured on 2 GPUs with diffusers 0.40.0 (not 0.43, which the source reading above refers to). Everything here uses tiny
random-init configs and synthetic data; there are no released weights, no real shapes and no performance claim.

* Smoke, FSDP2 on 2 GPUs, 20 steps through the normal trainer: FLUX.2 and Mochi both finish with every loss and gradient
  norm finite, equal gradient norms on both ranks, and a falling loss (mean of steps 1-5 to 16-20: 2.395 to 2.123 for
  FLUX.2, 2.316 to 1.992 for Mochi). The loss criterion is noisy (a random sigma per step, one reused batch).
* FLUX.2 context parallelism, Ulysses 2 on 2 GPUs against one GPU, fp32 parameters, tolerance 1e-4 per parameter fixed
  before the run: the largest per-parameter relative gradient error is 7.2e-7, both for plain CP2 and for FSDP2 x CP2. A
  control with a wrong FSDP divide factor gives errors of 0.5 or more, so the check can fail.
* FLUX.2 with Primus-Turbo flash attention in bf16 autocast: Ulysses 2 (`flash_attn_usp_func`) matches one GPU within the
  bf16 noise of the single-GPU run (gradient-norm relative difference 3.7e-5).
* Known limitation, not a result: FLUX.2 with Ulysses 2 on 2 GPUs, fp32 parameters under bf16 autocast and the native
  sdpa backend, fails in the backward pass, in diffusers code (`_native_attention_backward_op` rejects mixed float and
  bfloat16 q, k, v). Seen on diffusers 0.40.0 and reproduced on 0.43.0. The fp32 native path and the Primus-Turbo flash
  path above pass. Primus does not refuse this combination at setup: it fails at runtime, at the first backward. It has
  not been worked around; use the Primus-Turbo flash backend for bf16 CP. Mochi declares no CP, so it is not covered.
* Still not validated: fp8 on GPU for both models; Mochi CP (the model declares none); released weights; diffusers 0.43
  on GPU; ring CP and CP4; real shapes and memory (Klein 4B, Mochi-1 10B); the sync-free limit and any performance.

## Support-matrix lines

* FLUX.2 / Klein: `diffusers/flux2`: cp, fp8, lora; CPU-tested (tiny); 20-step FSDP2 smoke and cp (Ulysses 2, fp32 gradients match one GPU to 7e-7) run on 2 GPUs (tiny random init, diffusers 0.40.0); fp8 GPU not run; released-weight checks open.
* Mochi-1: `diffusers/mochi`: fp8 (linears only), lora; CPU-tested (tiny); 20-step FSDP2 smoke run on 2 GPUs (tiny random init, diffusers 0.40.0); fp8 GPU not run; released-weight checks open.
