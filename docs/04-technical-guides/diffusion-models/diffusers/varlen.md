# Packed variable-length text batches (diffusers backend)

`primus_diffusion_varlen.enable: true` makes the attention layers that read the text ignore the text padding of a
batch of prompts with different lengths (no padded-key attention, one batch). Supported models: Wan 2.1, Wan 2.2 A14B,
Qwen-Image (`Capabilities(varlen=True)`). **Flux is not supported** (`varlen=False`, refused at setup): its processors
and joint-attention layout are implemented and tested, but no allowed data source carries a T5 mask (the Flux adapter
reads `t5_encodings` / `clip_encodings`, `flux_precomputed*` has no mask), so the option could not run. It becomes
available when a Flux source provides a text mask and the adapter forwards it.

```yaml
primus_diffusion_varlen:
  enable: true
primus_diffusion_attention:
  backend: flash       # Primus-Turbo varlen kernel (bf16/fp16); sdpa = masked SDPA (any device and dtype)
```

## Read this first: what it changes

| Model | Stock behaviour | With varlen |
|---|---|---|
| Wan 2.1 / 2.2 A14B | text padded to 512 tokens, **attends to all of them** | attends to the real tokens only |
| Flux (not supported at setup; processor level only) | T5 padded to the max length, **no mask**, attends to the padding | attends to the real tokens only |
| Qwen-Image | the pipeline already passes the text mask | **unchanged function**; the gain is the flash route instead of masked SDPA |

* For **Wan, varlen changes the model function** relative to the stock padding behaviour (the diffusers
  pipelines, the original Wan code, the exported checkpoint's inference). Fine-tuning released weights with varlen
  trains a different function than stock inference runs: a train/inference mismatch. It is not a free optimization.
* **Never use it for MLPerf Flux** (the MLPerf reference attends to the padding).
* The tests prove "a padded batch equals each sample run with only its real tokens". For Wan that is not
  "each sample run alone through the stock pipeline".
* Speed only on `backend: flash`. With `backend: sdpa` the boolean mask moves SDPA off its flash kernel: expect
  varlen on sdpa to be slower than padded sdpa. The build logs one rank-0 line stating which case applies.
* **A speed run on `synthetic_latents` shows no packing**: its text mask is all ones (every sample has the full text
  width), so every key row is real and varlen does the padded path's work plus the gather. Measure the gain on a real
  dataset, or on cached text whose lengths vary.
* Expected gain (INFERRED, not measured): small on Wan (cross-attention keys are at most 512 against tens of thousands
  of query tokens), possibly negative on Flux (joint attention gathers all image keys and values per layer to drop at
  most `512 - len` text keys), Qwen "flash instead of masked SDPA". A `seqused_k`-style Turbo API would remove the
  gather (Turbo ask, not v1). The text stream (projections, `txt_mlp`) still runs on every padded row.
* **Multi-resolution sequence packing is not offered**: image token counts must be equal inside a batch (the data
  source buckets by shape); only the text length varies. Packing several different-resolution images into one sequence
  needs per-sample timestep modulation and RoPE grids inside the stock forwards (copied forwards). AutoModel's
  ideogram4 does not do it either.

## What it does

* **Data**: the conditioning adapter is wrapped; every batch gets `conditioning["text_packing"]` built on the host from
  the text mask: real lengths (host ints), an int32 `cu_seqlens` and the mask. The engine moves the tensors with the
  batch (no change to `engine.py`); the attention layers derive their per-layout key mask, `cu_seqlens_k` and gather
  index **on the device** from those moved tensors (no per-forward pageable host-to-device copy; no device-to-host
  read). If the tensors are not on the model device (a batch that skipped the engine move) it falls back to host-built
  tensors and warns once.
* **Model**: a model-build hook (order 110) wraps `predict` and the cross-attention (Wan `attn2`) and joint-attention
  (Flux, Qwen-Image) processors. No `forward` is copied. The processors pass a key-padding mask to the stock processor
  (Qwen-Image builds its own from `encoder_hidden_states_mask`). `predict` refuses a packing whose batch or text width
  does not match the model inputs.
* **FLOPs and MFU**: the throughput log counts every text position (text embedder, text-stream and cross-attention
  projections, attention matmuls) at each sample's real length (the host `lengths` of the packing), the mean over the
  batch: what the samples cost run alone. The padded rows, which the projections and the `sdpa` backend still compute,
  are not model work. A batch that is not packed is counted at its padded width as before.
* **Activation checkpointing**: the block is recomputed inside `backward()`, after `predict` returned. The state is
  also kept on a holder shared by the model's processors (replaced by the next `predict`) and used when the context
  variable is empty and the call runs inside a backward. One forward must be followed by its backward before the next
  `predict` (gradient accumulation does that). Tested: loss and every parameter gradient with AC equal the no-AC run on
  tiny Wan, Qwen-Image and Flux (also with `keep_self_attention_outputs`). On the Turbo joint route the varlen op is
  not in `ATTENTION_FORWARD_OPS`, so `keep_self_attention_outputs` keeps nothing there (the attention is recomputed:
  performance only).
  A grad-enabled direct `model(...)` call after a `predict` with AC on would be recomputed with that `predict`'s stale
  state, so it raises a `RuntimeError` (no AC, `torch.no_grad()`, or before the first `predict`: a pass-through).
* **Turbo** (`backend: flash`): the diffusers FLASH backend (already Primus-Turbo) gets a wrapper that sends a call
  whose mask is the active key-padding mask (for Wan and Flux: the very object the processor injected; for Qwen-Image:
  a mask of the right dtype and shape built by diffusers, equal by construction and tested) to Primus-Turbo
  `flash_attn_varlen_func`: queries `[B*Nq]` with a fixed stride, keys gathered to the real rows. Other calls are
  untouched. A call the kernel does not serve (non-CUDA, fp32, grouped-query) falls back to masked SDPA with a
  once-only warning.

## Not supported in v1 (refused at setup)

context parallelism (`parallelism.sp_size > 1`), **tensor parallelism** (`tp_size > 1`: the gathered key layout has
not been run on TP-local activations), pipeline / expert parallelism, `torch.compile` (the perf policy pins compile off;
an explicit `primus_diffusion_compile.enable: true` is refused), **validation sampling**
(`primus_diffusion_validation.every_n_steps > 0`: validation slices and concatenates the conditioning without the text
packing; teaching `generate/validation.py` and `samplers/batching.py` about `text_packing` is a follow-up), `primus_diffusion_attention.backend: fp8` (no FP8 varlen kernel), data sources without a text mask
(`flux_precomputed*`, `preference_pairs`), a model without `Capabilities(varlen=True)` (Flux today), image-to-video Wan (an image cross-attention branch prepends the image context to the text keys; refused at build, and at the first forward when the conditioning carries `encoder_hidden_states_image`). An all-zero cached text
embedding stops the run; the error names the sample path.

## Status and the GPU check

CPU tests (fp32, masked SDPA reference, a torch stand-in for the Turbo kernel) cover packed vs unpacked outputs, loss and
all-parameter gradients for the three models, and AC equality. The Primus-Turbo kernel path is checked on a GPU by
`tests/unit_tests/backends/diffusion/diffusers/attention/test_varlen_gpu.py`, which passes. It fails (it does not skip)
on a GPU host where Primus-Turbo's `flash_attn_varlen_func` is unavailable; without a GPU it is skipped.

The check compares the right pairs:

* **Numerics**: varlen-flash vs varlen-masked-SDPA (same semantics), forward **and** backward: dq, dk, dv through the
  gather (lengths including 1 and the full width, key extra 0 and 64), then a multi-layer tiny Wan and Qwen-Image
  fwd+bwd with activation checkpointing on, `deterministic` on and off. Every test counts the calls of the Turbo varlen
  kernel and fails when there is none, so a dispatch that does not recognise the call (and falls back to masked SDPA, the
  reference of the test) cannot pass. The Turbo varlen backend that serves these calls is logged: the dispatcher is
  asked with the arguments of a non-causal call. Turbo's default backend, FlyDSL, serves causal calls only, so these calls
  run on the aiter backend, which the log line shows on a GPU.
* **Throughput** (the only padded-vs-varlen comparison): varlen-flash vs padded-flash on Wan 1.3B and Qwen-Image with a
  real prompt-length distribution. A run, not a test; no config exists yet.

## Design: binding the state through the checkpoint `context_fn` (not enabled; PP x varlen stays refused)

The holder serves "one forward, then its backward". A 1F1B pipeline schedule runs several forwards before their
backwards, so the recompute of micro-batch j would read the latest micro-batch's lengths. The robust fix binds the state
to the checkpoint itself instead of to the model:

* In `distributed/fsdp.py` `apply_activation_checkpointing`, always pass a `context_fn` to `checkpoint_wrapper` (chained
  with the selective-AC one from `selective_ac.prepare`, which returns the `(forward_ctx, recompute_ctx)` pair).
* The forward context manager reads `varlen.current_state()` when the checkpointed block runs its forward and keeps it
  (a per-call closure object, one per forward). The recompute context manager enters `varlen.use_state(captured)` (and
  restores the previous value on exit). The state is thereby tied to the saved forward, whatever ran in between.
* `StateHolder`, `_in_backward()` and the direct-call guard are then not needed; the processors read only the
  ContextVar. `use_state` must also be re-entered on the autograd device thread, which the recompute context does
  (it runs there).
* Needed tests before PP is lifted: the two-micro-batch AC test with all forwards before all backwards (reverse order),
  a 1F1B-like interleave on CPU, and the GPU AC run. `fsdp.py` is outside this change.

Until then `validate_options` refuses `pp_size`/`pipeline*`/`ep*` > 1 with varlen
(`test_the_pp_refusal_stays_until_the_state_is_bound_per_forward`), and a slice run of an emulated pipeline
(`primus_diffusion_pp.virtual`, `pp_size: 1`) alike: the trainer hands it the emulated degree.
