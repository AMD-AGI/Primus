# Pipeline parallelism (diffusers backend)

> **Status: experimental. GPU validation pending for real model sizes and the shipped example configs.** Pipeline parallelism (PP) splits the transformer blocks of a model into
> stages, one stage per rank of the `pp` mesh axis, to fit models whose parameters, gradients and optimizer state do not fit
> next to FSDP2 alone. It is tested on CPU (gloo). On MI355X GPUs (RCCL) the GPU smoke of the worker cases and the `pp4_uneven` case passed on the tiny Wan model with 2 and 4 GPUs; the other worker cases, Wan 2.2 A14B, real model sizes and the example configs below have not been run on a GPU. Only Wan 2.1 and Wan 2.2 A14B declare
> it. No speedup and no memory saving is claimed; per-GPU memory is expected to be higher than FSDP over the same GPUs.
> MLPerf mode refuses `parallelism.pp_size > 1`.

## Configuration

```yaml
modules:
  pre_trainer:
    overrides:
      parallelism:
        pp_size: 4              # number of stages (default 1 = off)
      training:
        gradient_accumulation_steps: 8   # the pipeline micro-batches M
      primus_diffusion_pp:
        schedule: 1f1b          # 1f1b (default) | gpipe
        split: [10, 10, 10, 10] # blocks per stage; default: as even as possible
        stage_metadata: static  # static (default) | dynamic
```

`parallelism.pp_size: N` cuts the block list into N stages. The micro-batches of one optimizer step are the gradient
accumulation micro-batches (`training.gradient_accumulation_steps`); there is no separate micro-batch key. With `1f1b` they
must number at least `pp_size`. Examples are in `examples/diffusion/configs/MI355X/pp/` (each PP config has a reference with
no pipeline that sees the same data and noise).

## The mesh

The parallel mesh is `(pp, dp_replicate, dp_shard, ring, ulysses, tp)`; the `pp` axis exists only when `pp_size > 1`, so a
run without PP builds exactly the mesh of the other parallelism guides. `pp` is the outermost axis:

* ranks of one stage are consecutive: `rank = pp_rank * stage_size + (rank within the stage)`, and inside a stage the layout is
  the one described in the context- and tensor-parallel guides (`tp` consecutive, `cp` strided by `tp`, then the data axes);
* the PP group of a rank is one rank per stage with the same position inside the stage, so activations and gradients move
  point to point between ranks that hold the same data-parallel slice;
* with the stage as the outer block, the collectives that run every layer (tp, cp, FSDP2 all-gather) stay on the
  innermost, consecutive ranks, and the few point-to-point hops between stages are the traffic that crosses nodes;
* ranks of other stages in the PP group share the `dp_rank`, so they read the same samples and draw the same noise.

`world = pp x dp_replicate x dp_shard x cp x tp`. Every stage keeps its own provider state (data position, noise generator, the
process-wide generators that dropout draws from): one rank per data-parallel group and stage writes it, and a resume loads
each stage's own (a stage's file missing from such a checkpoint is an error; a checkpoint from before, with stage 0's file
only, loads with a warning). The rank that holds the loss is on the last stage, and every rank reports the same loss and metrics.

## What a stage is

A stage is the model itself with the blocks of other stages removed (`blocks` becomes an `nn.ModuleDict` keyed by the original
index), the embedders on the first stage and the output norm and projection on the last. Parameter names stay the full-model
names, so checkpoints, export and hooks keep working; only the forward is replaced, by the model's `pp_plan()`. FSDP2 wraps the
stage as its root. The global gradient norm is the all-reduce over the PP group of the mesh-aware squared norm, and the clip uses it.

`primus_diffusion_parallel.reshard_after_forward` defaults to `false` under PP so a stage is not all-gathered again for every
micro-batch; this costs memory (the stage's unsharded parameters and fp32 gradients stay resident through the step).
Activation checkpointing is expected to be needed for Wan 14B.

## Refusals (at setup)

A model without the `pp` capability, context parallelism, tensor parallelism, `sharding: ddp` or `zero1`, quantized linears or the
fp8 attention backend, LoRA, the `dpo` objective, explicit `primus_diffusion_compile.enable: true`, in-loop validation sampling,
explicit sync-free or folded clipping, `keep_*` selective activation checkpointing,
`data.source: online`, `primus_diffusion_data.drop_last: false`, and `1f1b` with fewer micro-batches than stages. The loop needs
one latent shape per run (the stage metadata is fixed at the first step). Sampling, RL and frozen roles are not available under
PP. A PP checkpoint resumes only under the same `pp_size`, block split and data-parallel size.

## Evidence

| Check | Status |
|---|---|
| Stage glue against the stock Wan forward, bit for bit (tiny Wan 2.1 and 2.2 TI2V) | tested on CPU |
| PP 2 and 4 (also PP x data parallel, HSDP) against one-process gradient accumulation: gradients, global clip norm, loss, noise replay | tested on CPU (gloo) |
| Checkpoint save and resume, export, bf16 autocast, a non-finite gradient on one stage, buffering and drop-last edge cases, an uneven stage split | tested on CPU (gloo) |
| Mesh layout and group membership of the `pp` axis, each refusal above, the MLPerf refusal | tested on CPU |
| NCCL / RCCL runs of the worker cases of the GPU smoke on the tiny Wan model (`pp_worker.py --device cuda`: PP 2 and 4, also with data parallel and HSDP, activation checkpointing, dynamic stage metadata, checkpoint save and resume, export, a non-finite gradient, a mismatched micro-batch shape, the FSDP-root guard) and of `pp4_uneven`, on 2 and 4 GPUs | run on GPU (tiny model) |
| `pp_worker.py --device cuda --cases trainer` on 2 GPUs (tiny Wan, `primus_diffusion_attention.backend` unset): the attention hook installed the Primus-Turbo flash backend and Primus did not fall back to torch SDPA (at the tiny head size Primus-Turbo itself picks its AITER kernel) | run on GPU (tiny model) |
| The other worker cases (`--cases all` beyond the GPU smoke) and Wan 2.2 A14B | not run on a GPU at this revision |
| Real Wan sizes, memory, step time, convergence, the example configs in this guide | GPU validation pending |
