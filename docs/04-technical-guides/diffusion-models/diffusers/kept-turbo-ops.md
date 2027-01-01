# Kept Primus-Turbo ops in selective activation checkpointing (diffusers backend)

Two custom ops let selective AC keep an output by op identity instead of recomputing it in the backward.
Primus only wires them; the FFN-down kernel lives in Primus-Turbo, the FFN-up op is this backend's own copy of the AutoModel backend's.

| Option | Op | What is kept | Needs |
|---|---|---|---|
| `primus_diffusion_parallel.keep_ffn_up_outputs` | `primus_diffusion::kept_linear` (a copy of the AutoModel backend's op under this backend's namespace; no Turbo version needed) | the FFN up-projection output of each block | AC on; accepted under `primus_diffusion_compile` (a custom op stays one dispatcher call); the pair has run on MI355X GPUs on this backend, eager and compiled, with the AutoModel backend's op before it was copied |
| `primus_diffusion_parallel.keep_qkv_outputs` (Wan only) | `primus_diffusion::kept_linear`, as above | the outputs of each block's self-attention `to_q`, `to_k`, `to_v` (three per block, or one `to_qkv` per block with `primus_diffusion_wan.fused_qkv`) | AC on; works under `primus_diffusion_compile`; refused with context parallelism (`sp_size > 1`), tensor or pipeline parallelism (`tp_size > 1`, `pp_size > 1`), DTensor or non-plain linears; refused together with `keep_ffn_up_outputs` when the q/k/v and FFN up weights have the same shape (with `fused_qkv`: when `ffn_dim` is three times the model width; the kept outputs could not be counted per kind) |
| `primus_diffusion_wan.fused_qkv` (Wan only) | none (pure PyTorch; no Turbo) | not a kept output: it fuses each block's self-attention `to_q/to_k/to_v` into one `to_qkv` and cross-attention `to_k/to_v` into one `to_kv` (originals removed), so `keep_qkv_outputs` keeps one output per block instead of three | no AC needed; refused with LoRA, context parallelism (`sp_size > 1`), tensor or pipeline parallelism (`tp_size > 1`, `pp_size > 1`), DTensor or non-plain projections, a diffusers-fused model and I2V `added_kv_proj_dim`; diffusers-format save and export are split back to stock names; a resume needs the same value; not bit-identical to unfused (accumulation order only; FP8 tensorwise shares one weight scale over q/k/v) |
| `primus_diffusion_wan.ffn_down_fused` (Wan only) | `primus_turbo::ffn_down_gated_residual` | the block output (= the next block's checkpoint input: zero extra memory) | AC on; **Primus-Turbo >= v0.8.0** (the public fused FFN-down op, AMD-AGI/Primus-Turbo#745) |

Dependencies: `ffn_down_fused` needs Primus-Turbo >= v0.8.0, whose public `primus_turbo.pytorch.ops.ffn_down_gated_residual` it calls (AMD-AGI/Primus-Turbo#745); it raises at setup on an older Turbo (the v26.8 and v26.10 images ship Turbo 0.5.1 and 0.6.1, which lack it). Primus calls no aiter API: the only Turbo names it uses are that public op and the registered op names it matches in the checkpoint policy.
The op's `wgrad_dtype` argument stays at its fp32 default (not an option). `keep_ffn_up_outputs` needs no Turbo: it
imports `distributed/kept_linear.py`, which registers `primus_diffusion::kept_linear`. The op is copied from the AutoModel
backend's `primus/backends/automodel/models/wan/kept_linear.py`, as `models/flux/fused_forwards.py` copies the AutoModel
FLUX forwards, so that a diffusers run does not import `primus.backends.automodel` (importing it registers the AutoModel
adapter and trainer class in `BackendRegistry`); the AutoModel file is unchanged and registers its own
`primus_automodel::kept_linear`, so both backends load in one process. `kept_linear` is not a kernel but a custom op whose forward
is `F.linear` and whose backward is the linear's (so the checkpoint policy can keep its output by name), which is why it
is in Primus and not in Primus-Turbo. Moving it to a module both backends import is a possible follow-up. There is no compile pin for `keep_ffn_up_outputs`; the one compile refusal is a compile `mode` with a keep key and LoRA (next section).

Scope with `activation_checkpointing_skip_last_blocks`: only the checkpointed blocks are routed through `kept_linear` /
switched to the fused block. A skipped block has nothing to keep and keeps the stock forward. DTensor-weight linears
(tensor parallelism) are not routed (AutoModel's own `route()` has no such exclusion). `ffn_down_fused` has no
fallback: it raises when the op is missing.

## Compile with LoRA

A keep key (`keep_self_attention_outputs`, `keep_ffn_up_outputs`, `keep_qkv_outputs`) with LoRA (`primus_diffusion_lora.rank > 0`, or
`EngineConfig(lora=...)` on an engine built directly: the compile hook reads both) and
`primus_diffusion_compile` needs two Inductor options. The checkpoint policy holds a kept output by reference, outside the
compiled block. Block 0's input needs no gradient, so where LoRA leaves the first layers of the block without an adapter the
backward saves no output of those layers for itself; Inductor then sees their buffers as free after the last use inside the
block and writes over them, and the recompute reads the overwritten tensor. The loss is unchanged, the gradients of block 0
are wrong, and nothing raises (PyTorch's version check does not see the write). A step that keeps an FFN up-projection
output with LoRA on `ffn.net.2` is enough to hit it, and so is keeping the q/k/v outputs with LoRA on `attn1.to_out.0` (LoRA on
q/k/v itself is refused with `keep_qkv_outputs`, so any LoRA it accepts inside the blocks leaves block 0's q/k/v exposed).

With a keep key, LoRA and compile all on, the compile hook passes `inplace_buffers: false` and `allow_buffer_reuse: false` to
`torch.compile(options=...)` for every block (the first `[compile]` log line shows them). The blocks then reuse less memory
inside their graphs. An option the caller already set is kept (`primus_diffusion_compile.options`, where the backend has the
key); a caller's `allow_buffer_reuse: true` or `inplace_buffers: true` brings the overwrite back, so the compile hook
logs a warning for it and the run goes on with the caller's value. `torch.compile` takes a mode or options, never both,
so setup refuses a compile `mode` with this combination: leave it unset. Other backends than `inductor` are left alone.
`ffn_down_fused` gets no options: the output it keeps is the block's
own output, which the compiled graph returns. Nor does full training without LoRA: every first layer of a block has a weight
that needs a gradient, so its output is saved for the backward anyway.

`test_kept_output_lora_compile_gpu.py` (in the `distributed` test directory) runs real Inductor on a GPU and compares the gradients with those
of the same compiled graph that recomputes everything; `test_kept_output_compile_options.py` checks the option logic on CPU.

## Precision

* The trainer loads fp32 master parameters and runs the step under bf16 autocast. The fused block casts the FFN-down
  weight and bias to bf16 inside its forward (what autocast does for the stock `F.linear`); the gradient returns to the
  fp32 master. With bf16 parameters (`bf16_all_gather`, or a bf16 model) the cast is a no-op. fp32 parameters without
  bf16 autocast are refused at the first forward. The modulation gate stays fp32.
* The backward of the fused op differs from the stock block by design (fp32 weight-gradient products, Triton residual):
  the loss is not bit-identical after step 1.

## Refusals (build time unless noted)

`ffn_down_fused` refuses: no activation checkpointing; the Turbo op missing; a diffusers whose `WanTransformerBlock.forward`
is not the code the fused forward copies (compared by a digest of its syntax tree, diffusers 0.39.0 to 0.43.0); a non-plain (quantized / LoRA-wrapped)
FFN-down linear; a DTensor weight (tensor parallelism); context parallelism (`parallelism.sp_size > 1`: the fused forward would replace the context-parallel input split on the first block, so setup and the build refuse it); a frozen FFN-down weight (LoRA: the op's backward computes
the weight gradient regardless, so it would be slower than stock until Turbo honours `needs_input_grad`); an FFN with
dropout or other than three stages; a per-token timestep (Wan 2.2 TI2V, refused at the first forward).

## Turbo import

* Only a missing `primus_turbo` package counts as "absent". Any other import failure (ABI, symbol, Triton, `_C`) raises
  `RuntimeError` on a GPU host. On a host without a GPU, Turbo's import fails with "No CUDA GPUs are available" and is
  treated as absent (recorded; the message of the refusals includes it).
* The import happens during option validation (`ffn_down_fused_option`) and at the first checkpointed region, before `torch.cuda.set_device`. To keep it
  from opening a context on GPU 0 in every rank, the loader first selects the launcher's `LOCAL_RANK` device (the
  trainer does the same later). The pin is a precaution (it reads the launcher's `LOCAL_RANK`, as the trainer does): an earlier measurement without the pin showed no GPU-0 context either.

## Logging

The first training forward (no-grad forwards are ignored) logs how many outputs each kind kept. For `keep_ffn_up_outputs`
(routed) and `ffn_down_fused` the expected count is the number of checkpointed blocks, for `keep_qkv_outputs` three times
that (once with `fused_qkv`); any other count logs a WARNING. The kinds of `kept_linear` are told apart by the weight shape.

## Where the option is applied

The option is declared in `models/wan/ffn_down_fused.py`. `distributed/fsdp.py` calls the option and
`selective_ac.prepare` because the fused block needs the selective-AC context.

## Memory

Every output that selective AC keeps for a checkpointed block costs `tokens x out_features x 2` bytes (bf16), where
`tokens` is the tokens of one rank's micro-batch (the packed tokens of one sample times the micro-batch) and
`out_features` the width of the linear that produced it:

| Key | Kept per checkpointed block |
|---|---|
| `keep_self_attention_outputs` | the attention output: `tokens x dim x 2` bytes |
| `keep_qkv_outputs` | `to_q`, `to_k`, `to_v`: three outputs, `3 x tokens x dim x 2` bytes together |
| `keep_qkv_outputs` with `fused_qkv` | one `to_qkv` output of width `3 x dim`: the same bytes as the three outputs. `fused_qkv` changes the count of kept outputs, not their size |
| `keep_ffn_up_outputs` | `tokens x ffn_dim x 2` bytes |
| `ffn_down_fused` | nothing extra: the kept output is the next block's checkpoint input |

Worked arithmetic for the Wan 14B shape (`dim` 5120, `ffn_dim` 13824), not a measurement: at 32,760 tokens (the Wan 2.1
81-frame preset, micro-batch 1) one 5120-wide output is 32,760 x 5,120 x 2 bytes, q/k/v together are three times that, and
the FFN up-projection is 13,824 / 5,120 = 2.7 times that. At 24,960 tokens (the A14B 480p29f cell, micro-batch 2) every
size is 24,960 / 32,760 = 0.76 of the size at 32,760 tokens. Each size is per checkpointed block and adds to that block's
checkpoint input.

## Performance

All four keys are opt-in and none carries a performance claim. On an 8-GPU FSDP2 Wan 2.2 A14B run with compile,
`ffn_down_fused` kept 12 of 12 outputs, left the torch peak memory unchanged (as designed: the kept output is the next
block's checkpoint input) and its step time was within the run-to-run spread of the unfused run, so it is not a
measured speed-up. `keep_ffn_up_outputs` costs one bf16 output per checkpointed block; the memory is usually better
spent on `activation_checkpointing_skip_last_blocks`, so it is not recommended for a production config. No matched-skip
comparison exists.

## What ran, what did not

* Ran on GPU: `ffn_down_fused` on 8-GPU FSDP2 with compile (12 outputs kept) and Primus-Turbo v0.8.0's own GPU tests
  of the op. The FFN-up keep first ran on GPU through an earlier routing (a Turbo-local op, not part of v0.8.0); the
  `kept_linear` routing has run since, with the AutoModel backend's op before it was copied (below).
* CPU tests: the `ffn_down_fused` tests run against an in-repo `torch.library` fake of
  `primus_turbo::ffn_down_gated_residual` when the installed Turbo does not register it (the real op is used when it
  does), so they run without Turbo installed. The fake enforces the public v0.8.0 entry checks (bf16 `a` / `weight` /
  `resid`, shapes, gate size, `wgrad_dtype` in {fp32, bf16}). The `kept_linear` tests run against the real op on CPU
  (eager and compiled, kept-not-recomputed counts, deepcopy, fp32 masters under autocast, mutants).
* Ran on a GPU: `primus_diffusion_wan.fused_qkv`, `primus_diffusion_parallel.keep_qkv_outputs` and
  `primus_diffusion_parallel.keep_ffn_up_outputs` (the last also compiled, the default under the performance policy),
  on MI355X GPUs in an image built on v26.10 with this backend's pins (diffusers 0.43.0 and the other pins of
  `requirements.txt`; the stock v26.10 image stops at the prepare hook, see `dependencies.md`): kept outputs counted
  per key, eager and compiled (one per checkpointed block with `fused_qkv`, three without), and, eager, the loss and
  gradient norm of each key within the run-to-run spread of the run without it (that run does not repeat bitwise on
  8 GPUs); the compiled `keep_ffn_up_outputs` pair stayed within twice the run-to-run spread of compiled runs without
  the key. `ffn_down_fused` was also compared with the unfused FFN down at the 14B shape with a fixed seed: loss and
  gradient norm agreed within 1e-4 relative. With `fused_qkv` the stock processor takes `to_qkv(h).chunk(3)`, so `v`
  reaches the Turbo flash attention as a strided view (its last dimension stays contiguous); `keep_qkv_outputs` adds
  `kept_linear` under compile. The `kept_linear` runs used the AutoModel backend's op before it was copied.
* Not run: a long convergence run with the fused block, a real tensor-parallel run.

## Interaction with other parallel modes

`ffn_down_fused` and `keep_ffn_up_outputs` are not validated with tensor or pipeline parallelism. Under pipeline
parallelism `ffn_down_fused` is refused at setup (a row of the table below: a stage forward walks only its slice of
`model.blocks`, which may hold placeholders), and `keep_self_attention_outputs` and `keep_ffn_up_outputs` by the
pipeline-parallel setup itself, each with its own reason (the attention keep is by op identity, the FFN keep routes the
GEMM through `kept_linear`; neither is validated under a stage forward). Under tensor parallelism `ffn_down_fused` and
`keep_ffn_up_outputs` are refused at build, on the DTensor weights (the fused op takes plain bf16 weights; the kept
linear is not validated on DTensor weights); `keep_self_attention_outputs` is allowed.

`keep_qkv_outputs` and `fused_qkv` are refused at setup with context, tensor and pipeline parallelism (and `ffn_down_fused` with context
and pipeline parallelism), one row per key in
`trainer.wan_key_refusals()` (the table that every key refused with a parallelism axis joins; `tp_size` and `pp_size` are
read by name and exist only once the tensor and pipeline-parallel backends are merged). Each refusal lifts only together
with a CPU parity test of the key under that axis:

* context parallelism (`sp_size > 1`): a two-rank gloo parity test of the key against one process (a strided `v` into the
  Ulysses all-to-all is untested);
* tensor parallelism (`tp_size > 1`): a test with sharded (DTensor) q/k/v weights, which the fusion and the kept linear do
  not accept today;
* pipeline parallelism (`pp_size > 1`): a two-stage CPU pipeline test with `fused_qkv`, since a stage walks only its slice
  of `model.blocks`.

## Changes to existing behaviour

* `keep_ffn_up_outputs` no longer pins `primus_diffusion_compile` off and no longer refuses an explicit
  `compile.enable: true`: compile is on by default under the performance policy, and the FFN up-projections go through
  the `kept_linear` custom op instead of the eager marks. `kept_linear` under compile has run on MI355X GPUs on this
  backend, with the AutoModel backend's op before it was copied (kept counts, and loss and gradient norm within twice
  the run-to-run spread of compiled runs without the key).
* `keep_self_attention_outputs` now resolves the Turbo attention op at the first checkpointed region (it never raises
  there). An earlier same-image GPU run showed no time effect (n=1).
