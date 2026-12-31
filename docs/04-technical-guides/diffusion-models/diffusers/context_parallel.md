# Context parallelism (diffusers backend)

Context parallelism (CP) splits the token sequence of each sample over several ranks, so that a sequence too long for one GPU
(high-resolution images, long videos) is processed by a group of GPUs together. Attention exchanges keys and values between
the ranks of the group; every other layer works on its own shard. The diffusers backend uses diffusers' own context-parallel
hooks with the model's `_cp_plan`; there is no copied model `forward`.

## Modes

| Mode | What it does | When to use |
|---|---|---|
| Ulysses | All-to-all over the attention heads: each rank attends over the full sequence for a subset of heads | Default. Needs the Ulysses degree to divide the head count. |
| Ring | Each rank keeps its query shard and the key/value shards rotate around the group | More ranks than heads, or a head count that does not divide. Not available with FP8 attention. |
| Ulysses x ring | Ring groups of Ulysses groups: `sp_size = ulysses degree * ring_degree` | Large CP degrees, for example Ulysses inside a node and ring across nodes. |

## Configuration

CP is configured with YAML keys under `parallelism`; there are no environment variables.

```yaml
parallelism:
  sp_size: 4          # total CP degree (ulysses degree * ring_degree); 1 disables CP
  ring_degree: 2      # ring part of sp_size (default 1: all Ulysses); the Ulysses degree is sp_size / ring_degree
  dp_replicate: 1     # optional: replicate groups (HSDP); the rest of the world is data parallel / FSDP2 shards
```

The launched world size must be divisible by `sp_size`; the remaining factor is the data-parallel size. Ranks of one CP
group read the same samples, and different data-parallel ranks read different ones. Attention must run on a CP-capable kernel:
`primus_diffusion_attention.backend: flash` (Primus-Turbo), which supports Ulysses and ring, or `sdpa`, which supports Ulysses
only: diffusers' native SDPA backend cannot run a ring attention call, so `ring_degree > 1` with `sdpa` is refused at setup.

The parallel layout is one device mesh `(dp_replicate, dp_shard, ring, ulysses, tp)`. `tp` (tensor parallelism, size 1 by
default) is the innermost axis, so with TP the CP ranks of a group are strided by `tp`. Within the CP axes `ulysses` is the inner
one (consecutive ranks, so the all-to-all stays inside a node first) and `ring` sits outside it. `cp` (ring x ulysses) and `dp_shard_cp`
(the group FSDP2 shards over) are flattened from these axes. The same mesh is handed to diffusers, so there is no separate CP
mesh.

With CP the output is gathered before the loss, so every CP rank computes the full-sequence loss. Parameter gradients are partial
sums over the sequence shards; they are summed over the CP ranks and averaged over the data-parallel ranks by the FSDP2 reduce.

## Constraints and errors

| Condition | Result |
|---|---|
| `ring_degree` below 1, or not a divisor of `sp_size` | `ValueError` at setup |
| `ring_degree > 1` with `primus_diffusion_attention.backend: fp8` | `ValueError` at setup (no FP8 ring kernel); use Ulysses only or `backend: flash` |
| `ring_degree > 1` with `primus_diffusion_attention.backend: sdpa`, or with the key unset on a machine where Primus-Turbo cannot be used (the default then falls back to `sdpa`) | `ValueError` at setup (diffusers' native SDPA backend has no `return_lse`, which every ring step needs); use Ulysses only, or install Primus-Turbo and set `backend: flash` |
| `primus_diffusion_compile.enable` with `sp_size > 1` | `ValueError` at setup (`torch.compile` with CP is not supported) |
| Ulysses degree does not divide the number of attention heads | `ContextParallelUnsupported` when CP is enabled |
| Flux and Qwen-Image: an image or text sequence length that does not divide by `sp_size` | `ContextParallelUnsupported` naming the axis, before the forward. Image tokens are never padded; choose a resolution whose token count divides. (Qwen-Image text is padded under Ulysses, see below.) |
| Wan: a video token count that does not divide by `sp_size` | `ContextParallelUnsupported` naming `video_tokens` and the degree, at the first forward (after model build and weight load; the token count is known at setup only for `synthetic_latents`, so `predict` is the check of record). Video tokens are never padded. At 81 frames, 1280x720 (75,600 tokens) divides by 8 and 16 but not by 32; 832x480 (32,760 tokens) divides by 8 but not by 16. The text context is not split, so its length is unconstrained. |
| Wan 14B and A14B (40 attention heads): a Ulysses degree (`sp_size / ring_degree`) that does not divide 40 | `ContextParallelUnsupported` when CP is enabled. 2, 4, 5, 8, 10, 20 and 40 fit; Wan 1.3B has 12 heads. |
| Qwen-Image: a prompt mask, or an uneven text length that would need one, with `ring_degree > 1` | `ContextParallelUnsupported` (the ring loop has no mask path); use Ulysses only |
| Nucleus-Image: `ring_degree > 1` | `ContextParallelUnsupported` when CP is enabled (Ulysses only; the ring loop has not been checked with image queries against image + text keys) |
| Nucleus-Image: `sp_size > 1` on a diffusers other than 0.43.x | `ContextParallelUnsupported` naming the version: the image queries meet image + text keys of a different length, and the Primus fix of diffusers' Ulysses backward is written for 0.43.x |
| Nucleus-Image: a text mask under CP | `ContextParallelUnsupported` (the joint image + text mask does not follow the Ulysses key order); an all-ones mask is dropped by the adapter |
| Nucleus-Image: an image or text length that does not divide by `sp_size` | `ContextParallelUnsupported` naming the axis (for example 32,760 image tokens at `sp_size: 16`) |
| Nucleus-Image with `primus_diffusion_moe.router: expert_choice` and `sp_size > 1` (at any `ep_size`) | `ValueError` at setup (use `token_choice`): expert-choice routing picks tokens over a sample's whole sequence, a shard would change the choice |
| `parallelism.pp_size > 1` with `sp_size > 1` for a model that does not declare `pp_cp` (every model except Nucleus-Image) | `ValueError` at setup (not supported yet); Nucleus-Image runs it, see [Context parallelism](pipeline_parallel.md#context-parallelism) in the pipeline-parallel guide |
| The model does not declare CP support | `ContextParallelUnsupported` |
| CP degrees in the model hook differ from the parallel layout, or the launched world differs from the CP group without the parallel mesh | `ValueError` |

Model-specific notes:

- Flux: the unfused attention layout only. If `fuse_qkv_projections` was applied before CP is enabled, CP is refused.
- Nucleus-Image: the image queries meet image + text keys, so keys and queries have different lengths. Whether
  `primus_diffusion_attention.backend: flash` serves that with Primus-Turbo depends on the installed Primus-Turbo:
  - A Primus-Turbo whose `flash_attn_usp_func` takes a separate key/value length (the Primus override detects this from the signature of the
    helper behind it; the install log line then carries "keys of another length than the queries included") serves the call with its Ulysses
    kernel. Ulysses only: with a ring degree above 1 the call is not served by Primus-Turbo (Nucleus-Image refuses a ring anyway). Under `fp8`
    it also needs both global lengths (local length times the Ulysses degree) to be multiples of 64, which 32,760 image tokens are not, so
    `fp8` falls back there (next item).
  - Otherwise (a Primus-Turbo whose usp attention takes equal lengths) the call is **not** served by Primus-Turbo: it falls back to torch SDPA
    (diffusers' native backend; one warning per rank, reason "keys of length ... meet queries of length ...") through the same Ulysses class,
    with the backward replaced on diffusers 0.43.x so that the key and value gradients use their own length. The same holds for the `sdpa`
    backend.
  - Pipeline stages carry the text at its full length; each block splits it again.
- Qwen-Image: a prompt mask is supported under Ulysses only (the ring loop has no mask path, so ring refuses a mask). Text that
  does not divide by the CP degree is zero-padded to the next multiple under a mask, which leaves the attention result
  unchanged; this also applies when every prompt of a batch has the same length and no mask was passed. A masked call runs on
  torch SDPA whichever `primus_diffusion_attention.backend` is set: the Primus-Turbo kernels take no mask, so the Turbo override
  hands such a call to diffusers' native SDPA backend. A batch that needs a mask can therefore run a different SDPA kernel than a
  batch that does not, so step time can vary between batches. The default 1328x1328 resolution has
  83x83 = 6889 packed tokens and does not split; use for example 1024x1024 (4096 tokens) or 1664x928 (6032 tokens, divisible
  by 4).

## Which kernel served attention

With `primus_diffusion_attention.backend: flash`, the log shows one line when Primus-Turbo first serves a context-parallel call
and one warning per fallback reason. `primus_diffusion_metrics.attention_calls: true` adds per-step counts to the step metrics, the minimum and
maximum over ranks: `attn_calls_usp_fwd_min` / `_max` (Primus-Turbo Ulysses forward calls, the activation-checkpoint recompute included, so a
full-AC block counts twice), `attn_calls_usp_bwd_min` / `_max` (their backward executions) and `attn_calls_fallback_max` (calls that took the
torch SDPA or the original kernel; 0 means no rank fell back). The counts cover the whole step, all micro-batches. Off by default (no collective when off); not
available in the sync-free loop; a compiled call is not counted (compile is refused with CP).

## Supported models

| Model | Split | Output |
|---|---|---|
| Wan | video tokens (the text context is not split: every rank attends to the full text) | gathered before the loss |
| Qwen-Image | image and text tokens, their rope tables, the prompt mask (Ulysses only) | `proj_out` gathered |
| Flux | image and text tokens, `img_ids`, `txt_ids` | `proj_out` gathered |
| FLUX.2 / Klein (Ulysses 2 and 4 tested on CPU; Ulysses 2 on two GPUs matched one GPU on a tiny model; no ring) | image and text tokens, `img_ids`, `txt_ids` (the stock diffusers `_cp_plan`; lengths must divide by the CP degree) | `proj_out` gathered |
| Nucleus-Image MoE (Ulysses only, token-choice with EP) | image tokens at the first block, text tokens at every block (a block returns only the image stream), the rope tables from `pos_embed`; `temb` is not split | `proj_out` gathered |

The `cp` column of [the support matrix](support_matrix.md) lists which models declare CP.

## Tests

CPU tests (gloo, fp32, tiny models) compare the forward output and the summed parameter gradients of CP runs against a single
process for Flux and Qwen-Image (Ulysses 2 and 4, ring 2, Ulysses 2 x ring 2, padded and unmasked uneven prompts),
tiny-Wan per-parameter gradients (Ulysses 2, ring 2, Ulysses 2 x ring 2; plain and FSDP2), weight export under CP (the CP export cases force sum reduction, because gloo has no PREMUL_SUM, so they check the exported tensors, not the CP gradient scale; the FSDP2 gradient tests above check the scale, and carry controls that must fail on a wrong divide factor and a wrong ring log-sum-exp), data parallel x CP on the main mesh, FSDP2 x CP, and equal noise inside a CP group in the trainer. The
rank membership of the mesh axes is checked on a fake process group. On CPU, attention is the native math (the ring cases through test-only log-sum-exp stand-ins, since the Primus-Turbo kernels do not run there). GPU runs with the Primus-Turbo ring kernel and HSDP x CP are
not covered by these tests.

## CP x TP

`parallelism.sp_size > 1` together with `parallelism.tp_size > 1` is not refused: the CP groups are the `ring` and `ulysses` axes
of the main mesh and the TP group is its innermost axis. CP peers and TP peers read the same sample and draw the same noise and
timesteps. The CPU tests (gloo, fp32, tiny models) check the group membership with TP, tiny Qwen-Image and tiny-Wan equivalence at
CP 2 x TP 2 against one process, dp 2 x CP 2 x TP 2 noise identity in the trainer, and the refusals of `enable_context_parallel`.
The opt-in sequence parallelism of TP (`parallelism.tp_sequence_parallel`) is refused with `sp_size > 1`. See [tensor_parallel.md](tensor_parallel.md) for the TP side and its status.
