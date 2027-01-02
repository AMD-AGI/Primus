# Pipeline parallelism (diffusers backend)

> **Status: experimental. GPU validation pending for real model sizes and the shipped example configs.** Pipeline parallelism (PP) splits the transformer blocks of a model into
> stages, one stage per rank of the `pp` mesh axis, to fit models whose parameters, gradients and optimizer state do not fit
> next to FSDP2 alone. It is tested on CPU (gloo). On MI355X GPUs (RCCL) the GPU smoke of the worker cases and the `pp4_uneven` case passed on the tiny Wan model with 2 and 4 GPUs; the other worker cases, Wan 2.2 A14B, real model sizes and the example configs below have not been run on a GPU. Only Wan 2.1, Wan 2.2 A14B and the Nucleus-Image MoE (`nucleus_moe`, with expert parallelism: see
> [expert_parallel.md](expert_parallel.md)) declare it. No speedup and no memory saving is claimed; per-GPU memory is expected to be higher than FSDP over the same GPUs.
> MLPerf mode refuses `parallelism.pp_size > 1` and a slice run (`primus_diffusion_pp.virtual`).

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
        schedule: 1f1b          # 1f1b (default) | gpipe | zbv | dualpipev (zbv and dualpipev need virtual_stages: 2)
        split: [10, 10, 10, 10] # blocks per stage; default: as even as possible
        stage_metadata: static  # static (default) | dynamic
```

### Stage layout: less work on the first and last stage

By default the blocks are spread as evenly as possible (the remainder goes to the middle stages first, then stage 0,
then the last stage). The first stage also holds the embedders and keeps the most micro-batches in flight, the last
stage holds the output layers and the loss, so a lighter first or last stage often balances memory or time better.
`resolve_layout` (`distributed/pp_layout.py`) turns these keys into the block ranges; with none of them set the layout is
the default rule, unchanged.

| Key (`primus_diffusion_pp.`) | Values | Default | Meaning |
|---|---|---|---|
| `split` | list of `pp_size` block counts | unset | Explicit blocks per stage. Wins over every other layout key; combining it with `first_stage_blocks` / `last_stage_blocks`, `balance` (even an explicit `even`) or `prologue_cost` / `epilogue_cost` is refused at setup. |
| `first_stage_blocks` | integer >= 1 | unset | Fix the number of blocks on stage 0 (Megatron's `decoder_first_pipeline_num_layers`); the other stages share the rest as `balance` says. |
| `last_stage_blocks` | integer >= 1 | unset | The same for the last stage. With `pp_size: 2` the two must add up to the block count. |
| `balance` | `even`, `cost` | `even` | How the blocks that no key fixed are spread. `even` is the rule above. `cost` minimises the heaviest stage, by forward FLOPs of the blocks, the first stage's embedders and the last stage's output layers; among the layouts with that heaviest stage it makes the loads as even as possible, and a remaining tie goes as in `even`. With equal block costs `cost` gives the `even` layout, and the first and last stage stay the lighter ones. |
| `prologue_cost` | `auto` or a number >= 0 | `auto` | With `balance: cost`: weight of the stage-0 embedders in block-equivalents (the mean block is 1). `auto` takes the model's own count. |
| `epilogue_cost` | `auto` or a number >= 0 | `auto` | The same for the output layers on the last stage. |
| `build` | `auto`, `meta`, `full` | `auto` | How a rank builds its model. `meta` (and `auto`, when the model and checkpoint allow it): the model is built on the `meta` device, the build hooks and the pipeline trim run on it, and only the stage's own parameters are allocated and filled afterwards, so a rank never holds the whole model (host or device). Random init is seeded per module name (and per global expert), so the weights are the same for every pipeline degree, split and expert-parallel degree; a pretrained load reads only the owned tensors of a local safetensors directory (and, for expert weights, the rank's rows and columns). A hub id that is in the local Hugging Face cache counts as a local directory. `auto` builds in full (with a warning) for any other hub id or a `.bin` checkpoint, `meta` refuses them. `full` is the whole-model build followed by the trim. Without pipeline parallelism the default build is unchanged (Nucleus keeps its legacy random init); an explicit `build: meta` at `pp_size: 1` opts into the same seeded per-module init, so a `pp_size: 1` run and a `pp_size: N` run can start from identical weights. Wan takes `model.config.arch` + `seed` for a random-init model; the Wan 2.2 A14B class builds in full. |
| `virtual_stages` | `1`, `2` | `1` | Model chunks per rank. `1` is one stage per rank (the engine above). `2` cuts the blocks into `2 x pp_size` stages: with `schedule: 1f1b` they are placed looped (stage `s` on rank `s % pp_size`, so every rank holds two chunks) and run under torch's interleaved 1F1B (see "Two chunks per rank"); with `schedule: zbv` or `dualpipev` they are placed as a V (see "Zero-bubble V and DualPipeV"). Any other value is refused (not supported yet). `parallelism.virtual_pipeline_*` keys point here in their error message. |
| `schedule` | `1f1b`, `gpipe`, `zbv`, `dualpipev` | `1f1b` | The pipeline schedule. `zbv` (torch's `ScheduleZBVZeroBubble`) and `dualpipev` (torch's `ScheduleDualPipeV`) need `virtual_stages: 2`; with `virtual_stages: 2`, `1f1b` is the interleaved 1F1B and `gpipe` is refused. |
| `overlap` | `sequential`, `threaded` | `sequential` | Only with `schedule: dualpipev`: how its overlapped forward-and-backward actions run. `sequential` is torch's own execution (the forward, then the backward). `threaded` runs the forward on the schedule thread and the backward on a second thread, with hooks around the expert-parallel all-to-alls that keep at most one thread inside a collective (see "Zero-bubble V and DualPipeV"). On a GPU it needs the HIP runtime to honour stream priorities (see "Stream priority and hardware queues"). Setting it with another schedule is refused. |
| `defer_wgrad` | `false`, `true` | `false` | Only with `schedule: zbv` or `dualpipev` and `primus_diffusion_moe.expert_backend: grouped_mm`: the experts' weight gradient is computed in the `W` step instead of inside the grouped GEMM's backward (see "Deferred expert weight gradients"). With it off the V schedules refuse `grouped_mm`. Refused without `grouped_mm`, with another schedule, without pipeline parallelism, and with a Primus-Turbo whose `grouped_gemm` has no `wgrad_sink` parameter. |

```yaml
      parallelism:
        pp_size: 4
      primus_diffusion_pp:
        first_stage_blocks: 8   # stage 0: 8 blocks
        last_stage_blocks: 8    # last stage: 8 blocks; the 24 others are split evenly over stages 1 and 2
```

Costs are forward FLOPs of the linear and convolution layers of each block, read from the module shapes (no data, works on
a `meta` model; the Nucleus-Image MoE provides its own `pp_block_costs()`: active experts only, plus the all-to-all bytes per token the setup report prints, and the report divides expert weights by the expert-parallel size times `ep_shard`); attention matmuls are not counted, and a model can provide a `pp_block_costs()` method (no arguments, returns a `PpCosts`) when its blocks
differ in more than their linear layers. `balance: cost` is refused for blocks whose parameters sit mostly in 3-D tensors the
counter cannot see (expert weights run by bmm / grouped_mm) unless the model provides `pp_block_costs()`. `split` and the layout keys
are refused without `pp_size > 1` (`schedule` and `stage_metadata` are ignored without PP); `split` together with `first_stage_blocks` / `last_stage_blocks` / `balance` /
`prologue_cost` / `epilogue_cost`, and `prologue_cost` / `epilogue_cost` without `balance: cost`, fail at setup; a split of the
wrong length or sum, a stage with no block and `first_stage_blocks` + `last_stage_blocks` leaving a stage empty fail once the
block count is known. `stage_metadata: dynamic` with `primus_diffusion_moe.router: token_choice` is refused unless torch provides
`PipelineStage.register_forward_context` (see [expert_parallel.md](expert_parallel.md)).

`examples/diffusion/configs/MI355X/pp/wan2.1_t2v_14b_diffusers-pp4_dp2_m8-lightends.yaml` is the example above (8/12/12/8
blocks of Wan 14B; Wan's blocks are all alike, so `balance: cost` would give the same layout). At setup rank 0 logs one
line per stage with its blocks, parameters, share of the FLOPs and a memory projection (arithmetic, activations not
included; it follows the resolved `reshard_after_forward`, and the pipeline default `false` keeps the gathered copies in
it). The lines below are the output of `layout_report` for the 14B config, computed on a `meta` model on CPU with
`shard 2` (they are not a measurement):

```
  stage 0: blocks 0-7 (8), params 3.044B, FLOP share 21.3%, projected memory 42.6 GB, micro-batches in flight <=4
  stage 1: blocks 8-19 (12), params 4.217B, FLOP share 29.5%, projected memory 59.0 GB, micro-batches in flight <=3
  stage 2: blocks 20-31 (12), params 4.217B, FLOP share 29.5%, projected memory 59.0 GB, micro-batches in flight <=2
  stage 3: blocks 32-39 (8), params 2.811B, FLOP share 19.7%, projected memory 39.4 GB, micro-batches in flight <=1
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

## Context parallelism

A model that declares `pp_cp` in [the support matrix](support_matrix.md) (Nucleus-Image MoE with the token-choice router, Ulysses only;
the expert-choice router is refused with CP at any `ep_size`) runs
`parallelism.pp_size > 1` together with `parallelism.sp_size > 1`. The mesh above already has both axes; the stage needs nothing of its own:
the context-parallel plan hooks module *instances* (the block, `pos_embed`, `proj_out`) when the model is built, before the stage is cut, so
a stage keeps the hooks of the blocks it keeps, and the stage forward calls them by keyword like the stock forward does. The first stage
splits the image tokens where block 0 is called, every block splits the text, `pos_embed` splits the rotary table, and the last stage's
`proj_out` gathers the prediction, so the loss sees the full sequence on every CP rank, as without PP.

* **The carry** between two stages is the CP-local one: image `S/cp`, the text at its **full** length (each block splits it again), `temb`
  unsplit; its shapes are `nucleus_cp_carry_meta`. Every CP rank sends and receives its own shard to and from the same CP rank of the next
  and the previous stage (the PP group is one rank per stage at the same position inside the stage).
* **Gradients** are partial sums over the sequence shards, as in a CP run: FSDP2 reduces them over `dp_shard x cp` and divides by the
  data-parallel size. The token-choice expert loads are summed over the stage's `dp x cp` group.
* **Refused at the first step, on every rank together**: a text mask, an image or text length that does not divide by `sp_size` (the
  refusals `predict` makes). **Refused at setup**: the ring degree above 1, and `primus_diffusion_pp.stage_metadata: dynamic` with
  `primus_diffusion_moe.router: token_choice` (the CPU tests of PP x CP run the static metadata only).
* **Recording and slice.** The replay recording of a real run is per CP rank (each rank holds a different shard): put `{cp_rank}` in
  `record_pipeline`, in `record_actions` and in the replay path (a path shared by the CP ranks is refused; a recording without a
  context-parallel size counts as size 1). A slice with `sp_size` equal to `virtual.cp` runs the
  stage under the same hooks; a recording taken at another CP size is refused.
* **Not validated with** full activation checkpointing (the Nucleus-Image video preset turns it on), with
  `primus_diffusion_pp.stage_metadata: dynamic` (accepted with the expert-choice router, refused with the token-choice router, see above),
  or with a data-parallel size above 1: the CPU tests of PP x CP run `stage_metadata: static`,
  no activation checkpointing and a world of pp x cp (data-parallel size 1).
* Every other model with `pp` keeps the refusal of PP x CP.

## What a stage is

A stage is the model itself with the blocks of other stages removed (`blocks` becomes an `nn.ModuleDict` keyed by the original
index), the embedders on the first stage and the output norm and projection on the last. Parameter names stay the full-model
names, so checkpoints, export and hooks keep working; only the forward is replaced, by the model's `pp_plan()`. FSDP2 wraps the
stage as its root. The global gradient norm is the all-reduce over the PP group of the mesh-aware squared norm, and the clip uses it.

`primus_diffusion_parallel.reshard_after_forward` defaults to `false` under PP so a stage is not all-gathered again for every
micro-batch; this costs memory (the stage's unsharded parameters and fp32 gradients stay resident through the step).
Activation checkpointing is expected to be needed for Wan 14B.

**Compile.** `primus_diffusion_compile.enable: true` is accepted with `schedule: 1f1b`, `gpipe`, the interleaved 1F1B
(`virtual_stages: 2`), `dualpipev` and `zbv` with `defer_wgrad: true` (CPU-tested on the tiny Wan with `1f1b`, `gpipe`, the interleaved
1F1B and `dualpipev`, and on the tiny Nucleus with `dualpipev` and `zbv` against the one-chunk 1F1B reference; Nucleus compile with
`gpipe` or the interleaved 1F1B has no CPU case, the interleaved one is only in the GPU smoke; see "Zero-bubble V and DualPipeV" for the
V schedules): each transformer block of a stage (of a chunk, with two chunks per rank) is compiled in place after
FSDP2 wraps it, as without PP, and `fullgraph: true` stays the default for a dense model, so a graph break raises. A model with MoE layers
(Nucleus with token-choice or expert-choice routing, with or without expert parallelism) compiles with each MoE layer run eagerly: its
dispatch reads the expert token counts on the host, so each MoE block is two graphs around one deliberate graph break, and
`fullgraph: true` is refused for such a model (see the expert-parallel guide). The dry run that fixes the stage metadata of the first step
(`stage_metadata: static`) runs eagerly (`torch.compiler.set_stance("force_eager")`), so it builds no graph of its own. Rank 0 logs the
dynamo graph count after step 1 and after step 2 with the number of graph breaks. A dense model has one graph per compiled block class and
no graph break; a model with MoE layers has more, all created in step 1: its dense and MoE blocks are separate entries of one block
class, and each MoE block is two graphs around its break (under GPU bf16 autocast the stock Nucleus MoE layer returns fp32, so the block input dtype
changes after the first MoE block and each dtype is an entry of its own; with `primus_diffusion_moe.output_dtype: compute` the layer returns the
autocast compute dtype, as the dense FFN does, so the residual stream stays bf16 through the MoE blocks and a stage sends bf16 activations). A rise between the two logged counts is a recompile. The first step compiles the stages one after the other (a stage waits in
point-to-point for the previous stage's compile, and the first backwards wait in reverse order), so it is slow, and with
`max-autotune-no-cudagraphs` at a real size it can reach the collective timeout: raise it for that step if it does. **Default.** The
performance policy turns the compile default on under PP for `schedule: 1f1b` (one chunk or the interleaved 1F1B) and for `dualpipev` with
`defer_wgrad: true` (`perf.policy.COMPILE_PP_DEFAULT_ON`, `COMPILE_PP_DEFAULT_SCHEDULES`; this is a changed default: the policy used to keep it
off under PP), and, for a model with MoE layers, only with `router: token_choice` and without activation checkpointing. Of the dense models only Wan runs under PP, and `dualpipev`
with `defer_wgrad` needs the token-choice experts' `grouped_mm` backend, so for a dense model the default covers Wan under `1f1b` (one chunk or
interleaved). `gpipe`, `zbv` with `defer_wgrad` and `dualpipev` without `defer_wgrad` stay opt-in (no step-time check), and so does expert
choice under PP (not validated on a GPU): an explicit `primus_diffusion_compile.enable: true` compiles them. An explicit `enable: false` and
`perf.policy: conservative` keep compile off, and the refusals below still pin the default off, as does a run that records its pipeline
(`record_pipeline` or `record_actions`: the slice replay is bitwise only against an eager rank) and a token-choice model with an explicit
`fullgraph: true` (refused once compile is on). The default rests on a compile on / off step-time check on a reduced token-choice Nucleus
(`dualpipev` with the threaded overlap and `defer_wgrad`, and the interleaved 1F1B) and on the tiny-model GPU smokes. It also covers,
without a step-time check: the one-chunk 1F1B, the sequential overlap of `dualpipev` (the default overlap), an `ep_size` other than 4, the `loop` expert backend
(the token-choice default), and any dense model (no dense real-size check yet; the tiny dense smokes ran activation checkpointing). A model with
MoE layers and `primus_diffusion_parallel.activation_checkpointing` keeps the default off (no run has compile with it and an eagerly run MoE layer;
an explicit `enable: true` compiles it; the V schedules refuse activation checkpointing anyway). What stays refused
with compile on: a CUDA-graph mode or backend (`primus_diffusion_compile.mode: reduce-overhead` or
`max-autotune`, or `backend: cudagraphs`; use `default` or `max-autotune-no-cudagraphs` with the `inductor` backend, because a replay
reuses an output pool while the pipeline still holds the outputs of earlier micro-batches), `stage_metadata: dynamic` (torch would
compile every block inside the first step's metadata exchange, which is not validated; the default `static` runs it eagerly), `zbv`
without `primus_diffusion_pp.defer_wgrad: true` (torch's input / weight backward split cannot divide the one autograd node of a compiled
block's backward, so every weight gradient would be computed in the input step and the W steps would be empty), the slice run, quantized
linears and the fp8 attention backend, and the refusals the compile option already has without PP (context parallelism among them).

## The slice runner (one virtual rank on one node)

`primus_diffusion_pp.virtual` (`distributed/slice_runner.py`) plays **one** rank of a larger interleaved or ZBV pipeline on a
world of one stage: it builds only the chunks of that virtual rank (the meta build keeps the prologue only if the rank owns stage 0
and the epilogue only if it owns the last stage), runs torch's own action list for the rank (F, I, W, full backward) with the real
stage modules, and stands in for the neighbours. With FSDP2 each chunk is its own FSDP2 root and the runner runs torch's lowered action list (`UNSHARD`, `RESHARD`, `REDUCE_GRAD`, `WAIT_REDUCE_GRAD` as well as the compute actions), checked against a real FSDP2 pipeline.
The trainer runs it for one configuration (see "The trainer's slice run" below); the other layouts are driven from code only.

`zbv` is refused with a FSDP2 unit that reshards after its forward (`reshard_after_forward: true`, the default outside a pipeline; `reshard_root_after_forward`, `no_reshard_units`): torch splits each backward into an input and a weight half and reads the stage's parameters before FSDP2 gathers them again, so the weight half finds nothing to differentiate and the gradients go missing without an error (in the real pipeline too). Use `reshard_after_forward: false`, the pipeline default.

```yaml
      primus_diffusion_pp:
        virtual:
          pp: 4                  # ranks of the emulated pipeline
          V: 2                   # chunks per rank
          rank: 1                # the virtual rank this process plays
          schedule: interleaved  # interleaved | zbv (zbv: V = 2) | 1f1b (V = 1)
          microbatches: 8
          neighbours: synthetic  # synthetic | replay ({mode: replay, path: file}) | traffic (real-size point-to-point between the two ranks of a pair)
          timing: free           # free | replay (idle gaps from the schedule simulator before each receive)
          cp: 1                  # context-parallel degree (equal to parallelism.sp_size): the carry is the CP-local shape
          dp_replicas: 1         # R > 1: all-reduce the replicate buffers of hybrid sharding at the end of each step (nothing held between steps)
```

`synthetic` hands the stage a seeded carry of the exact shape and a seeded gradient and drops what it sends; `replay` uses the
tensors a `PipelineRecorder` took from a real run of the same layout. The rank that owns the last stage computes the real loss; the
MoE aux loss and the token-choice statistics are the real modules' and stay stage-local. The carry between stages must have one
shape and dtype signature (CP-local with `cp > 1`: with the model's context-parallel plan applied, the signature is read from stage 0's own
output). The per-action times leave out the receive.

The runner and the recorder call and patch members of torch's private `torch.distributed.pipelining` (`PipelineStage` and its
`_prepare_forward_infra`, `_prepare_backward_infra`, `_retrieve_recv_activations` and `_retrieve_recv_grads`, the schedules' `_Action`,
`_ComputationType`, `_add_reduce_grad` and `_add_unshard_reshard`). Building a runner or a recorder checks that each exists with the
parameters the runner passes; a torch that lacks one is refused with the member named. After a torch bump run the slice tests
(`tests/unit_tests/backends/diffusion/diffusers/distributed/test_slice_*.py`), which compare the slice bitwise with a real pipeline.

### `neighbours: traffic` (the pipeline's point-to-point at real size)

`synthetic` makes the neighbours up and sends nothing. `traffic` keeps the made-up carry (so the stage computes on the same values and
every gradient is bitwise the `synthetic` one) and makes the real pipeline's sends and receives of rank `k` as well, with the dtype, shape
and count of the tensors the real `get_{fwd,bwd}_{send,recv}_ops` build for each action: a forward send per stage whose next stage is on
another rank, the input gradients as the backward send (a missing gradient is not sent), the receives into buffers of the carry's
signature. The slice's world is split into pairs of ranks (`2j` with `2j + 1`, so it needs an even number of ranks; each pair has a
process group of its own, passed to `SliceRunner` as `traffic_group`). Pair rank 0 plays the real rank (it sends where the real rank sends
and receives where it receives); pair rank 1 plays the neighbour side of each message, so both sides run the same schedule, reach the
same points together and cannot deadlock. The received data is scratch and is dropped. A send is posted after the action's timer has
stopped (the real pipeline's sends are actions of their own, outside the stage's forward and backward) and the step waits for all of
them at its end. `SliceResult.p2p` is the step's message log, `(direction, kind, stage, micro-batch) -> ((dtype, shape), ...)` (the key and
value of `PipelineRecorder.p2p`); the counts come from `slice_runner.p2p_bytes(result.p2p)`, which gives `{"send": [tensors, bytes],
"recv": [tensors, bytes]}` of the step. On CPU/gloo every message has its own tag; NCCL and RCCL match by order.

It keeps `synthetic`'s receive (a CPU draw and a blocking copy of the made-up carry), so `traffic` is for checking and sizing the traffic
and not for timing a stage on a GPU; the trainer takes it for rank 0 only (a rank that is not 0 needs a recording to know the carry's
shapes), like `synthetic`.

Tested on CPU (gloo) only: the traffic over RCCL, which matches messages by order and not by tag, has not run on a GPU.

### `timing: replay` (the idle gaps of the real pipeline)

`timing: free` runs the actions back to back, so an action that waits for a neighbour in the real pipeline starts at once. `timing:
replay` puts the real pipeline's idle time back: before each action that receives (the forward of a stage whose previous stage is on
another rank, the `I` or `B` of a stage whose next stage is) the stage waits the gap that the schedule simulator
(`slice_runner.simulate_schedule`) gives for that action. The simulator runs torch's action lists of all `pp` ranks against each other with
a cost for each `F`, `I`, `W` or `B` of each stage: a rank runs its actions in order and an action starts when the rank is free and its
input has been sent (plus `p2p` seconds between ranks; the V turn inside a rank is immediate). Sends take no rank time and receives do not
block, as in the real runtime. With uniform costs it gives the closed forms of `1f1b` (`(p - 1) / (M + p - 1)`) and of the interleaved
schedule (`(p - 1) / V` of a stage's time on top of `M`), and with `lockstep=True` (one unit step per action, sends and receives included)
it puts every action of every schedule, ZBV included, at the step of torch's own `_simulate_comms_compute`.

Where the costs come from: the first `primus_diffusion_pp.record_warmup_steps` steps of the run (default 1: the steps the real run's
records skip as well, because on a GPU the first step carries lazy initialisation and first launches) run without gaps and are not
measured; the next step runs without gaps too and records the time of every action; the median per kind and stage (a stage this rank
does not run costs the mean of the ones it does) is the cost table, and the steps after it wait the gaps. Pass
`replay=ReplayTiming(costs=..., p2p=..., jitter=..., seed=..., warmup_steps=..., calibration_steps=...)` from code to give the costs of
every stage, a message latency, a seeded spread or the number of steps to skip and to measure (`warmup_steps` is 0 there; the trainer
passes `record_warmup_steps`). `SliceResult.gaps` lists the gap asked for and the time the wait took, per receiving action, and
`SliceRunner.simulation` is the simulator's run. The gaps change no value (the numerics of `free` and `replay` are the same bits).

On a CUDA device the gap is a busy wait on the current stream (`DeviceWaiter`: torch's own sleep op, `torch.cuda._sleep`, calibrated to
cycles per second once per run with CUDA events), because the real stage idles in a receive that keeps the stream busy; a host sleep would
only delay the next launch. On the CPU it is a host sleep (`HostWaiter`). The gap is placed before the receive. With the interleaved and
ZBV schedules, whose action lists carry the gather as an action of its own, the stage's gather for the next action has been issued before
the gap, so the all-gather overlaps the idle time as it does in the real pipeline. With `1f1b`, the only schedule the trainer's slice
runs, FSDP gathers inside `F` and `B` (its hooks), after the gap: no gather overlaps the idle time, and the all-gather time is inside the
action's own record.

Tested on CPU (gloo) only: `DeviceWaiter` (the sleep op, its calibration and the wait on a stream) has run with fakes and has not run on a
GPU, so it is not known that the device wait lasts the time asked for.

### `dp_replicas` (the data-parallel replicas of hybrid sharding)

A slice has one data-parallel replica; the real run, with hybrid sharding (`parallelism.dp_replicate: R`), has R. FSDP2 reduce-scatters
the gradient of each of its parameter groups over the shard group and then all-reduces the scattered gradient over the replicate group,
**in place** on the reduce-scatter output: the group's padded shard in the reduce dtype (`float32` by default), the tensor that backs the
sharded gradients (each `.grad` is a view of it when the reduce dtype is the gradient's dtype). So a real HSDP rank holds no buffer beside
its gradients, and at the same shard size it holds what the slice holds at `dp_replicas: 1`. A group whose parameters got no gradient does
not reduce.

With `dp_replicas: R` (R > 1) the slice, at the end of every step, all-reduces what the replicate group would all-reduce: one buffer per
FSDP2 parameter group that has a parameter with a gradient, with that group's padded-shard size and reduce dtype, over the slice's world
(the stage's world in the trainer; `replicate_group=` of `SliceRunner` from code). The all-reduces run one after the other through **one
scratch tensor** of the largest group's bytes, allocated inside the call and freed at its end: **nothing is held between steps**, the same
operations and bytes cross the links as in the real run, and the memory after a step equals the memory at `dp_replicas: 1`. No gradient,
loss or parameter changes (bitwise equal to `dp_replicas: 1`). `SliceResult.replicate` gives `groups` (the all-reduces), `ops`, `bytes` (the
payload of the step), `scratch_bytes` (the transient peak), `resident_bytes` (0: what the call leaves allocated; on a CUDA device the
allocator's own count of it) and `seconds` of the all-reduces (CUDA events on a device), and the trainer logs the first step once. The payload
does not depend on R: a ring all-reduce over R ranks moves `2 (R - 1) / R` of it per rank and the emulation's ring is over the slice's world,
so the difference to the real replicate group's time (for example one over the NIC) is added by the projection, not measured. The
all-reduces are issued after the last action, so they are not overlapped with the stage's compute as a real replicate all-reduce is (which
starts when a stage's last backward ends).

Refused, because the slice would report less than a real rank holds or counts: a group whose reduce dtype is not its gradient's dtype
(`reduce_dtype: bfloat16` with float32 master parameters: a real rank keeps the bfloat16 reduce output until the backward ends, next to the
gradient), and a chunk that has trainable parameters and ran a backward but got no gradient in any of its groups (the gradient went missing, so a
count of its all-reduce would be short; the message names the stage). Every chunk must be an FSDP2 root; the trainer's slice already is. It is not hybrid sharding itself:
`parallelism.dp_replicate > 1` is still refused for a slice.

Tested on CPU (gloo) only: the all-reduce on RCCL and the CUDA allocator's count of the memory (`resident_bytes`) have not run on a GPU.
The ZBV test cases shard with `reshard_after_forward: false` (with `true` the slice runner refuses the schedule when it is made, see the
`zbv` note above; the test makes one with `true` and checks the refusal) and compare every parameter's gradient of the slice with the real
rank's.

### The trainer's slice run

With `parallelism.pp_size: 1` and `primus_diffusion_pp.virtual` set, the trainer plays pipeline rank `rank` of the emulated pipeline on
the `data x expert` ranks that stage has in the real run (the world is the stage's: `dp_shard x ep`). The model is built on `meta`,
trimmed to the stage with the layout of `PpConfig` (`split`, `balance`, ...), the stage's chunk is the FSDP2 root with the same policy as a real
stage (`reshard_after_forward`, `bf16_all_gather`, ...), and `SliceEngine` steps it with the slice runner. The optimizer, the loss, the
autocast, the aux-loss scale, the token-choice bias update and the data stream are the pipeline engine's: rank `(k, s)` of the slice
reads the samples and draws the noise rank `(k, s)` of the real run does. What it leaves out is the pipeline traffic: a slice that
does not own the last stage logs `loss=nan` (no loss, not zero), and the global gradient norm is the recorded one of the step
(`neighbours: replay`) or the stage's local norm (`neighbours: synthetic`, said once in the log).

Supported: `V: 1`, `schedule: 1f1b`, `neighbours: replay`, or `synthetic` or `traffic` for rank 0, `timing: free` or `replay`, `cp: 1` or, for a model that declares
`pp_cp`, `cp` equal to `parallelism.sp_size` (see "Context parallelism" above; the recording paths then need `{cp_rank}`; with `cp > 1` only
`neighbours: replay` or `synthetic`, `timing: free` and `dp_replicas: 1`: `traffic`, `timing: replay` and `dp_replicas > 1` are refused), no tensor
parallelism, no hybrid sharding (`dp_replicas` emulates it), activation checkpointing off or full (`activation_checkpointing_skip_last_blocks` is refused), expert parallelism off or token-choice, and no checkpoint or
export (`training.save_steps` unset, no `training.output_dir` with `checkpoint.final_save`). `microbatches` must equal
`training.gradient_accumulation_steps`. Everything else is refused at setup with a message that names the key and says "not supported yet".
A slice run is refused what a real pipeline is refused by the key table (`keep_qkv_outputs`, the Wan projection, fused-op and head/tail keys, the
Flux fused-op keys) and by packed variable-length batches (`primus_diffusion_varlen.enable`): those checks read the emulated degree (`pp` of
`primus_diffusion_pp.virtual`), because `parallelism.pp_size` is 1 in a slice run. The flat-bucket sharding (`sharding: zero1_flat`) and MLPerf mode
refuse a slice run as they refuse a real pipeline, each with its own message.

A trainer-runnable slice of pipeline rank 1 of a 2-stage `1f1b` pipeline, replaying a recording of the real run:

```yaml
      parallelism:
        pp_size: 1                    # the slice's world is one stage
      training:
        gradient_accumulation_steps: 4
      primus_diffusion_pp:
        virtual:
          pp: 2
          V: 1
          rank: 1
          schedule: 1f1b
          microbatches: 4             # = gradient_accumulation_steps
          neighbours: {mode: replay, path: /path/pipeline_pp{pp_rank}_dp{dp_rank}_s{step}.pt}
```

Three record keys, off by default, write what the slice replays and what it is compared with. `{pp_rank}` and `{dp_rank}` in a path are
the rank's stage and data-parallel index (a path that several ranks would share is refused):

```yaml
      primus_diffusion_pp:
        record_pipeline: /path/pipeline_pp{pp_rank}_dp{dp_rank}_s{step}.pt  # real pipeline: what the rank received in each step + the global squared gradient norm
        record_actions: /path/actions_pp{pp_rank}_dp{dp_rank}.jsonl         # real pipeline or slice: the per-action record of every step after the warm-up
        record_warmup_steps: 1                                              # steps <= this are neither recorded nor written (default 1)
```

`replay` feeds step `n` of the slice the boundary tensors and the global gradient norm of step `n` of the real run: the real run writes one
recording per step (`{step}` is required in both paths), so every step of the slice, not only the first, is bitwise equal to the real
rank's (set `record_warmup_steps: 0` on the real run to record step 1 as well). A slice run longer than the recorded steps is refused at the
first step without a recording, and a recording of another step, data-parallel size or expert-parallel size is refused. The slice logs once that
each step replays the real step with the same number. It reads each step's file before the step's actions, so no read runs during a timed
action, and on a GPU it page-locks the tensors there: a replayed receive is an asynchronous copy on the current stream (no host wait, no
CPU copy), as the real stage's receive is a stream wait, and a pageable source is refused. With `timing: free` the actions run back to back,
without the real pipeline's idle gaps. A recording holds the activations and gradients of `microbatches` micro-batches per step and rank. It is copied inside the step's `F`
and `B` calls, so `record_pipeline` and `record_actions` are refused together: record the replay in one real run and the times in another. A run that sets `record_pipeline` or
`record_actions` keeps the performance policy's compile default off (the slice replays a recording bitwise only against an eager rank); an
explicit `primus_diffusion_compile.enable: true` records a compiled pipeline.

The per-action record is JSON lines: a header (`source` is `engine` or `slice`, the layout, `microbatches`, `warmup_steps`), then per
step `{"step", "actions": [[type, stage, micro-batch, seconds], ...], "peak_allocated", "peak_reserved"}` (peaks since the step began, `null`
on the CPU). The real engine times the stage's own forward, backward and gradient-reduction calls, the slice the same actions of its
list; the pipeline's sends and receives are outside both, and the last stage's loss is inside its `F`.

## Two chunks per rank (`virtual_stages: 2`)

With `primus_diffusion_pp.virtual_stages: 2` the blocks are cut into `2 x pp_size` stages and rank `r` holds stages `r` and
`r + pp_size` (looped placement); the schedule is torch's `ScheduleInterleaved1F1B` with its defaults, and it is the only schedule
this setting takes. Each chunk is a `StageChunk` (the slice runner's chunk class) over the model's own blocks (the embedders go to the first chunk, the
output layers and the loss to the last) and its own FSDP2 root, because torch's runtime shards, unshards, reshards and reduces
each stage separately. The model's bare parameters (Wan's `scale_shift_table`) are owned by their chunk and re-bound on the
model after every sharding, forward and step. Parameter names stay the full-model names. At setup rank 0 logs
`pipeline identity: pp_size N virtual_stages V stages S schedule ... world W` for both values of the option.

Micro-batches are `training.gradient_accumulation_steps` as before. Torch's interleaved schedule takes `M` only when `M` is a
multiple of its number of rounds `max(1, M // pp_size)`: with `pp_size: 2` it refuses 5, 7, 9 and 11, with `pp_size: 4` 9 and 11
(it also takes `M` below `pp_size`, which the one-chunk `1f1b` refuses). A refused `M` fails at setup and the message names the
nearest values that work.

Two chunks refuse, at setup and with a message that says so: `schedule: gpipe`, `stage_metadata: dynamic`, the layout keys
(`split`, `first_stage_blocks`, `last_stage_blocks`, `balance: cost`, `prologue_cost`, `epilogue_cost`: the layout is the even
split of the blocks over the `2 x pp_size` stages), hybrid sharding (`dp_replicate > 1`), anything that writes a checkpoint or an
export (`save_steps`, a final save, `primus_diffusion_export`), resuming from a checkpoint (`checkpoint.resume` on while
`training.output_dir` holds a complete `step_N`: set `checkpoint.resume: false` or use an empty directory), the recording keys (`record_pipeline`, `record_actions`,
`record_warmup_steps`: the interleaved schedule does not attach the recorder yet) and an explicit
`primus_diffusion_parallel.no_reshard_units` (its indices would apply to each chunk's own units, not to the model's; the perf
policy's default is kept). The zero-bubble V and DualPipeV are `schedule` values of their own (next section).
Every refusal of the one-chunk pipeline (context and tensor parallelism, `ddp` / `zero1`, quantized linears, LoRA, `dpo`,
validation sampling, `keep_*`, online data, `drop_last: false`) holds unchanged; compile is allowed as with one chunk (see
"What a stage is").

CPU evidence (gloo, fp32, `tests/unit_tests/backends/diffusion/diffusers/distributed/test_pp_virtual_cpu.py`): against the
one-chunk engine on the same seeded model and data, tiny Wan and tiny Nucleus with the token-choice router (EP 2) and the
expert-choice router, FSDP2 zero3 shard 2, `pp_size` 2 and 4, activation checkpointing on and off, `M` 8 and the smallest `M`
each takes: the step-0 loss and every gradient shard are bitwise equal; the clip norm and the parameters after three AdamW steps
agree to within the regrouping of the squared-norm sum; with no clip every loss and parameter is bitwise equal; the executed
action list of every rank equals the list torch lowered. `vpp_worker.py --device cuda` runs the same cases on NCCL / RCCL (`pp_size` 2 and
4 with a shard group of 2 need 4 and 8 GPUs; `--cases gpu-smoke` runs the Wan cases that fit the visible GPUs): the point-to-point order of two
chunks that exchange with the same neighbour rank is what gloo cannot show. The Wan cases of `--cases gpu-smoke` passed on
MI355X GPUs (the four `pp_size` 2 cases on 4 GPUs, the three `pp_size` 4 cases on 8 GPUs; no case runs on fewer than 4); the cases with the
Nucleus-Image MoE, with ZeRO-2 and without a clip (`--cases all` beyond the GPU smoke) have not been run on a GPU.

## Zero-bubble V and DualPipeV (`schedule: zbv`, `schedule: dualpipev`)

Both schedules take `virtual_stages: 2` and place the `2 x pp_size` stages as a V: rank `r` holds stages `r` and
`2 x pp_size - 1 - r` (torch's `style="v"` mapping), so rank 0 holds the first **and** the last stage and the two middle stages
sit next to each other on the last rank (their activations are handed over inside the rank, without a send). The loss is computed
on rank 0 and the step's outputs are broadcast from rank 0 (with the looped placement it is the last pipeline rank). The chunks,
the FSDP2 roots, the static stage metadata and the setup line are those of "Two chunks per rank"; the identity line names the
schedule (`zero-bubble V`, `DualPipeV, overlap sequential|threaded`).

- `zbv` is torch's `ScheduleZBVZeroBubble`: each backward is split into an input-gradient half and a weight-gradient half, and the
  weight halves fill the bubbles. It takes every `M >= 1` (tested at `M = 2` on `pp_size` 2, below `2 x pp_size`, and at `2 x pp_size`
  and 8).
- `dualpipev` is torch's `ScheduleDualPipeV`: the same V placement with a forward and a backward of two different stages overlapped
  in one `OVERLAP_F_B` action. It needs `M >= 2 x pp_size`. With `overlap: sequential` torch runs the two halves of such an action one
  after the other. With `overlap: threaded` the forward runs on the schedule thread (the engine's autocast and grad mode are
  thread-local) and the backward on a second thread that is given the same autocast state, device and stream; the expert-parallel
  modules bracket their dispatch and combine all-to-alls with four hook points (`A` before the counts exchange, `B` after the dispatch,
  `C` before the combine, `D` after it; the expert-choice router has the same four around its two all-to-alls), and a barrier at each
  hook pairs the forward's all-to-all with the backward's compute and the other way round, so at most one thread is inside a collective
  and every expert-parallel rank issues its collectives in the same order whatever the relative speed of the threads. The coordination covers the smaller of the
  two stages' MoE layer counts; a stage without an expert-parallel layer is not coordinated. The hooks are identities that exist in the
  autograd graph only while the threaded step runs. The hook design follows TorchTitan's `dual_pipe_v.py` (BSD-3-Clause, attribution
  in `pp_overlap.py`). The port differs from it in several places, all listed in the header of `pp_overlap.py`: the hooks are placed by
  the expert-parallel modules and are in the graph only while the step runs; the backward thread keeps its own flag for "first hook"
  (TorchTitan reads the forward thread's layer count, which a slow forward thread has not advanced yet); a failure on either thread is
  re-raised on the schedule thread and releases the other; the FSDP unshard waits of both stages happen on the schedule thread; the
  backward thread is given the schedule thread's autocast state and grad mode, and its device and stream.

With `overlap: threaded` the expert-parallel all-to-alls are also **asynchronous**. Under torch's sequential execution (and in
every non-threaded path) the dispatch and the combine are synchronous calls on the compute stream, and the token-choice count read
(`.tolist()`) waits for that whole stream. Inside a threaded step the dispatch and the combine, forward and backward, are issued with
`async_op=True` and the issuing thread waits for each one right after the **next** hook point it passes, once the other thread's
compute of that window has been enqueued: forward `A [issue dispatch] B wait ... C [issue combine] D wait`, backward
`D' [issue combine backward] C' wait ... B' [issue dispatch backward] A' wait`. On an accelerator each hook point first records an
event on the compute stream, before its barrier, and the collective is issued on a stream of its own that waits for that event only
(the contiguous copy of its input and its output buffer are made there too; a non-contiguous input is recorded on the issue stream,
whose copy kernel reads it, the copy is recorded on the compute stream as well, because it is released after the compute stream's wait
(c10d lets go of the inputs it stashes at the wait, and the wait orders the compute stream only), and the buffer is recorded on the
compute stream, which reads it after the wait; so the issue stream's next allocation cannot reuse their blocks before the compute stream
is past that wait): c10d makes the process group's stream wait for the
issuing thread's current stream, and on the shared compute stream that would include every kernel the other thread has queued by then.
The count exchange of the token-choice router is issued the same way, and its host read waits for that exchange alone (the wait, the
small reduction and the copy run on a side stream of its own, so the host does not wait for the other thread's kernels on the shared
compute stream). Under the coordinator the expert counts are a scatter-add into a fixed-size tensor, not `torch.bincount`, which would
read the maximum on the host (integers: the same values). A call that no hook follows
stays synchronous, and so does everything outside the threaded step, including the static-metadata dry run: the options are
unchanged and the default path (`overlap: sequential`, no pipeline) issues exactly the calls it issued before. Every thread's waits
are placed by its own hook points, so a step that ends with a collective in flight fails.

The setup report's `micro-batches in flight` column is the 1F1B bound (the number of stages minus the stage index, `<=n-k`) and `M` for GPipe; for
`zbv` and `dualpipev` it prints `n/a`, because the V schedules hold a different number per stage and the report does not compute it.

Each stage's weight gradients land in micro-batch order, as in the 1F1B (the test asserts it from torch's action lists, so a torch
change fails loudly), which is what lets the gradients be bitwise equal to the one-chunk run's.

Both schedules refuse, at setup: everything "Two chunks per rank" refuses, `virtual_stages` other than 2, activation checkpointing
(TorchTitan refuses it with expert parallelism and DualPipeV; the zero-bubble V is held to the same rule in this version),
`primus_diffusion_moe.expert_backend: grouped_mm` unless `primus_diffusion_pp.defer_wgrad: true` is set (the grouped GEMM's backward
computes the input and the weight gradient in one call, so torch's input / weight split would run it twice; use `loop`, or see
"Deferred expert weight gradients" below), `defer_wgrad: true` without `grouped_mm`, with another schedule or with a Primus-Turbo whose `grouped_gemm` has no `wgrad_sink` parameter, `dualpipev` with `M < 2 x pp_size`, `overlap` with any other
schedule, and `primus_diffusion_parallel.reshard_after_forward: true` or `primus_diffusion_parallel.reshard_root_after_forward: true`
in every `overlap` mode (torch's input / weight backward split reads a stage's parameters before FSDP2 re-gathers them, so the weight
half of a resharded unit, or of a chunk root, which each chunk is, runs on sharded parameters and their gradients are lost or wrong:
`zbv` leaves a stage without gradients, `dualpipev` gives every parameter a wrong one; the interleaved 1F1B, whose backward is whole,
takes both; setup sees an explicit true, a value the policy resolves to true is refused when the schedule is built, an unset root value
follows `reshard_after_forward` and `zero2` never reshards). Context and tensor parallelism, quantized linears, LoRA, checkpoints and exports and the recording keys are refused as for two chunks.
Compile (`primus_diffusion_compile.enable: true`) is accepted for `dualpipev`, and for `zbv` only with `defer_wgrad: true`. Torch's input /
weight split would run a compiled block's backward node twice, so with compile both schedules build each stage with the deferred-weight-gradient
stage (the store is empty without `defer_wgrad`): every backward is one full backward, a compiled backward graph runs once per micro-batch, and the
W action runs only the deferred expert tasks. `zbv` without `defer_wgrad` is refused (every W step would be empty: the zero-bubble V would keep
its bubbles); use `dualpipev` (the overlap is its gain), or the interleaved 1F1B, or leave compile off. With `overlap: threaded` the first
schedule step runs its `OVERLAP_F_B` actions sequentially, so every compile (dynamo on the first forward, AOTAutograd on the first
backward) runs while nothing else runs; the threaded overlap applies from step 2. A recompile after step 1 (rank 0 logs a rise in the
graph count) compiles while the other thread runs, which is not validated: keep the shapes and the presence of the text mask fixed.
Memory: a stage built with the deferred-weight-gradient stage makes torch keep every non-last stage output alive until its backward
instead of releasing it after the send, so a compiled `dualpipev` without `defer_wgrad` can hold more activation memory than the
uncompiled one (not measured yet).

CPU evidence (gloo, fp32, `test_pp_dualpipev_unit.py`, `test_pp_dualpipev_cpu.py`): against the one-chunk 1F1B engine on the same
seeded model and data, tiny Wan (`pp_size` 2 and 4) and tiny Nucleus with the token-choice and expert-choice routers (EP 2, a MoE
block on every stage, and a layout with a dense-only stage), FSDP2 zero3 shard 2, `M` of `2 x pp_size` and 8 (and `M = 2` for `zbv` on
`pp_size` 2): the executed action list of every rank equals the list torch lowered for the schedule; at step 0 the loss, the
micro-batch losses, every gradient shard and the aux values are bitwise equal, and the token-choice loads and the bias are bitwise
equal at every step; the clip norm and the parameters after three AdamW steps agree to within 1e-6 (the V placement groups the
clip norm's squared-norm partial sums differently, so where the clip is active later steps agree to within rel 4.7e-8 for the
loss and 1.3e-7 for the aux values, not bitwise); without a clip, or while it is inactive, every value but the reported clip norm itself is bitwise equal at every step
(tested with the clip off for Wan and for token-choice Nucleus with a MoE block on every stage); the threaded run equals the
sequential one bit for bit on every step; and under bf16 autocast with seeded delays at
random hook points of either thread (20 patterns) the expert-parallel collective logs of the peers are equal, nothing hangs and the
values are the sequential run's. With the engine's refusal of resharded chunks switched off in a test-only path (`wan_pp2_reshard_units`,
`wan_pp2_reshard_root`), `dualpipev` still gives every parameter a gradient, so the presence check passes, but a wrong one (relative error up to
0.87 against the one-chunk run with `reshard_after_forward: true`, 0.41 in the chunk root's own parameters with only
`reshard_root_after_forward: true`) and the gradient comparison fails; `zbv` loses gradients. The cases of the paragraph above also hold with the asynchronous all-to-alls: the threaded run is bitwise equal to the
sequential run, the sequential and zero-bubble runs issue no asynchronous collective, every collective of the threaded step is
asynchronous, and per thread each in-flight collective is followed by exactly one hook point and then by its wait; a second threaded
variant completes every asynchronous collective only at its `wait()` (its result is poison until then), so a tensor read before its
wait would differ from the sequential run.

### Deferred expert weight gradients (`primus_diffusion_pp.defer_wgrad: true`)

`defer_wgrad` (default `false`; `zbv` and `dualpipev` only, and only with `primus_diffusion_moe.expert_backend: grouped_mm`) lifts the
refusal above. It needs a Primus-Turbo with the `wgrad_sink` keyword on `grouped_gemm` (the Primus-Turbo pull request "feat(grouped_gemm): defer the weight
gradient of the grouped ops to a sink with wgrad_sink", branch `feat/grouped_gemm/deferred-wgrad-sink`): setup checks the signature of `grouped_gemm` and refuses a
Turbo without it, naming that pull request, instead of failing at the first expert forward of the step. The two grouped GEMMs of each expert layer are called with Primus-Turbo's `wgrad_sink`: their backward computes the input
gradient only and hands a task to a per-stage store (`wgrad_store.py`), and the weight gradient is computed in the stage's `W` action (in
`dualpipev`'s whole backward, right after the backward). Turbo takes a leaf weight; the weight the backend passes is the cast of the local
shard of an expert-parallel `DTensor` parameter, not a leaf, so the call is made on a throwaway leaf (`w.detach().requires_grad_(True)`) and
the store keeps the gradient edge of the real `w` (`get_gradient_edge(w)`, not `w` itself: the edge is all the `W` step needs; Turbo's task
still keeps its alias, which shares the storage of `w`, until the task is dropped after the `W` step, so with fp32 gathers the bf16 cast of the
local experts is held from the input backward to the `W` step, and freeing it earlier would need a task that does not keep its `params`; under
`bf16_all_gather` the cast is a no-op and there is no copy): the `W` step runs the tasks one after the other, feeds each result to its edge with one
`torch.autograd.backward` per task (a weight has one task per micro-batch) and releases the task before the next one computes, so it holds one task's
operands and one gradient at a time, as the immediate path does, and the cast back to the parameter's dtype, `from_local` and the parameter's own
accumulator and hooks run once per parameter and micro-batch with the same values. Primus-Turbo is not changed and keeps its guard. With the key on, torch's stage backward is a whole backward for
everything but the expert weights (the dense layers' weight gradients are no longer split from their input gradients); the pipeline stage
(`PipelineStage` with the store as its `dw_builder`) checks that the store is empty before every backward. At `REDUCE_GRAD` (the stage) and at
the end of the schedule (the engine) every pushed task must have run: the store is empty, no list of tasks taken for a `W` action is still
waiting, and `pushed == ran + discarded`; the check raises otherwise (a weight gradient that arrives after the stage's gradient reduction
would be lost silently). A failed step releases the pending tasks, the taken ones included, and counts them as discarded; a `W` step that fails part-way counts the tasks it had fed as run and the rest as discarded. The sink is a
module attribute (autograd's device thread and DualPipeV's backward thread see it; thread-local state would not). `defer_wgrad` does not
reach the slice runner, which builds plain stages; it is ignored there, not refused.

With `bf16_all_gather: blocks` or `all` the expert unsharded parameters are bf16, and two `W` steps of one stage with no backward between
them sum their weight gradients in bf16 in the unsharded parameter's `.grad` before FSDP2 upcasts it for the reduction, while 1F1B upcasts
after every micro-batch. The result is then not bitwise against 1F1B (the same holds for torch's own `W` split with the loop backend), and
the bitwise statements in this section hold for fp32 gathers only (the CPU runs).

CPU evidence (gloo, `test_pp_dualpipev_wgrad_unit.py`, `test_pp_dualpipev_cpu.py`): a stand-in of Turbo's grouped GEMM carries its exact leaf
check, so passing the non-leaf weight with a sink raises and the alias is what the contract needs; with an expert-parallel `DTensor` parameter
(a one-rank mesh) under bf16 autocast, after the input backward the parameter has no gradient and the store holds one task per GEMM, and after
the executor `param.grad` is a `DTensor` with the parameter's placements, bitwise equal to the immediate path's, the post-accumulate hook fired
once and the alias has none (also with the backward on another thread); `nuc_tc_pp2_defer` (pp 2 x EP 2, FSDP2 zero3, M 4, bf16 autocast, the
stand-in as the grouped GEMM) compares `zbv`, sequential and threaded `dualpipev` with deferral on against the one-chunk 1F1B without it: every
expert gradient shard of step 0 is bitwise equal and non-zero, the threaded run equals the sequential one on every step, and every store pushed
and ran its tasks (`pushed == ran + discarded`, none discarded) and its check passed at every `REDUCE_GRAD` and at the end of every schedule. Not
run on a CPU, and what the 2-GPU deferred-versus-immediate gate has to show: the real Turbo grouped GEMM (its task and its stream wait), the
accumulation of bf16 weight gradients into the expert-parallel `DTensor` parameters of FSDP2 outside the backward (the CPU runs are fp32
masters with a bf16 compute dtype; the bf16 gathers above are not bitwise against 1F1B), and the memory the deferred tasks hold from the
input backward to the `W` step.

The timed GPU comparison of `dualpipev` with the threaded overlap against `zbv` and the interleaved 1F1B is the step-time row of the Evidence table below, and the placement of the queues is in "Stream priority and hardware queues". What a CPU run cannot show, and the GPU runs have to: that the all-to-all runs on the process group's
stream and not on the compute stream (the earlier profile showed the synchronous call on the compute stream, so confirm it with a trace
of the asynchronous one); that the waits are stream waits and not host waits; that the collective really overlaps the other thread's
kernels (the collective starts after the event recorded before the hook's barrier, not after the other thread's kernels; confirm it
from the trace: the collective's start must not wait for the same window's expert compute); that the issue stream, the side stream and
the process groups' streams are different streams (the issue and side streams come from the high-priority pool and c10d takes the
process groups' streams from the default-priority pool, but the high-priority pool is shared too: FSDP2 takes three streams per root from
it, and c10d does under `TORCH_NCCL_HIGH_PRIORITY=1`; each pool has 32 streams per priority, handed out round-robin, so a collision takes
more than 32 high-priority streams on the device, about 8 here, and the trace shows it, by the hardware queue of each GPU event and not by the
stream id alone (see "Stream priority and hardware queues"); torch has no private stream that is not a pool member); that the count read's side stream and its wait on the exchange's own
end event order correctly against the count produced on the compute stream; allocator behaviour with tensors allocated on the issue
stream and used on the compute stream (`record_stream`) and with the inputs the process group stashes; that the sync-free count
leaves no host synchronisation before the hook `A`; and the backward thread's device and stream adoption.

### Stream priority and hardware queues (`overlap: threaded` on a GPU)

The threaded overlap overlaps only if the compute stream and the streams of the expert-parallel all-to-alls (and of the pipeline's send and
receive) run on different hardware queues. That is decided by the HIP runtime, not by this backend. The Primus runner exports
`TORCH_NCCL_HIGH_PRIORITY=1` and `GPU_MAX_HW_QUEUES=2`. The HIP runtime variable `DEBUG_HIP_IGNORE_STREAM_PRIORITY` decides whether stream
priorities count: its default changed in HIP 7.17 from honouring them to ignoring them, so every stream then draws from one pool of
`GPU_MAX_HW_QUEUES` queues, and the compute stream can end up on the queue that a high-priority stream (the all-to-all's) holds. With the
variable set to `0` the runtime keeps a queue pool per priority.

So with `overlap: threaded`, set it in the run YAML's top-level `env:` block (the Primus runtime exports that block before any backend or
device work). It is an existing HIP variable, not a Primus option, and Primus adds no option for it:

```yaml
env:
  DEBUG_HIP_IGNORE_STREAM_PRIORITY: "0"
```

- Keep the runner's default of 2 hardware queues: do not set `GPU_MAX_HW_QUEUES` for this. In the diagnostic launches below the priority
  setting alone took the all-to-all kernels off the compute queue; a larger count is not needed for that, and 8 is not recommended (the
  launches with 8 queues showed longer compute kernels).
- It is a `DEBUG_` variable of the HIP runtime, not a supported interface, and its default has already changed once. After an image or ROCm
  change, check the placement again (below) before relying on it.
- It is process-wide: it applies to every stream of the process, FSDP's and those of the other schedules included. On the same proxy it was
  also run with `zbv` and the interleaved 1F1B, with loss and gradient norm in band; this guide recommends it only for the threaded `dualpipev`.
- With `overlap: threaded` on a ROCm device and the variable unset or not `0`, the engine logs one warning on rank 0, at the first
  step. It is a warning, not a refusal: the run is correct either way, and `overlap: sequential` and the other schedules never log it.

Reading the placement. A profiled step shows it, but the stream id is only a label (with the setting, the kernels of one stream id ran on
two different queues). Read the `hsa_queue` argument of each GPU event of the trace (kernels and memory copies): no all-to-all kernel and no token-choice count-read copy (the small
device-to-host copy of the exchanged counts) on the compute kernels' queue, no count-read copy on a queue the pipeline's send and receive
kernels use, and part of the all-to-all time running under compute kernels, on every pipeline rank.

What the diagnostic launches showed (one profiled step each, a PP 2 x EP 4 x FSDP 4 Nucleus-Image MoE proxy on 8 GPUs): with the variable
unset the all-to-all kernels of pipeline rank 0 ran on the compute queue and none of their time ran under compute kernels, at 2 queues and at
8; with the variable set to `0` they ran on queues other than the compute queue (shared with the pipeline's send and receive) and part of
their time ran under compute kernels on both pipeline ranks. One placement item still failed with the setting at 2 queues: on pipeline rank 0 the count-read copies were on a queue
that some of the pipeline's send and receive kernels also use.

Recommendation. On an 8-GPU Nucleus-Image MoE proxy (PP 2 x EP 4, `M >= 2 x pp_size`, `defer_wgrad: true`), `schedule: dualpipev` with
`overlap: threaded` and `DEBUG_HIP_IGNORE_STREAM_PRIORITY: "0"` had the shortest step of the three schedules (`dualpipev`, `zbv` and the
interleaved 1F1B), and it holds more peak memory than both. Without the setting the threaded DualPipeV was slower than both. So the setting
is part of the recommendation: use it with the threaded `dualpipev`, and only for that schedule until the other schedules have been
measured for it. What the comparison covers is in the Evidence table (one node, a proxy of the model, short runs, no convergence run).

## Refusals (at setup)

A model without the `pp` capability, context parallelism (a model that declares `pp_cp` is the exception: see "Context parallelism"), tensor parallelism, `sharding: ddp` or `zero1`, quantized linears or the
fp8 attention backend, LoRA, the `dpo` objective, explicit `primus_diffusion_compile.enable: true` with `schedule: zbv` and no `defer_wgrad: true`, the slice run or a CUDA-graph `primus_diffusion_compile.mode` or `backend: cudagraphs`, or `stage_metadata: dynamic` (the other compile runs are allowed: see "What a stage is"), in-loop validation sampling,
explicit sync-free or folded clipping, `keep_*` selective activation checkpointing,
`data.source: online`, `primus_diffusion_data.drop_last: false`, `1f1b` with fewer micro-batches than stages, an impossible layout (see above), and what `virtual_stages: 2` and the `zbv` / `dualpipev` schedules do not take (see "Two chunks per rank" and "Zero-bubble V and DualPipeV"). The loop needs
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
| NCCL / RCCL runs of the two-chunk worker cases of the GPU smoke (`vpp_worker.py --device cuda`, the Wan cases: `pp_size` 2 on 4 GPUs and `pp_size` 4 on 8 GPUs), with the checks of the CPU run | run on GPU (tiny model) |
| The two-chunk worker cases beyond the Wan GPU smoke (the Nucleus-Image MoE, ZeRO-2 and no-clip cases) | not run on a GPU at this revision |
| Slice runner with replayed neighbours against a real PP4 x V2 pipeline (interleaved and ZBV; tiny Wan and token-choice Nucleus MoE): action order, parameter gradients, losses and gate statistics bitwise equal on every virtual rank | tested on CPU (gloo) |
| The trainer's slice run (`primus_diffusion_pp.virtual`, pp 2 x shard 2 real pipeline, tiny Wan and token-choice Nucleus MoE at EP 1 and 2, with and without activation checkpointing): gradient shards, losses, token-choice statistics, bias and every parameter after the optimizer step bitwise equal to the real rank's at every step of a 3-step run (each step replays the real step with its number); per-action records of both | tested on CPU (gloo) |
| Zero-bubble V and DualPipeV (sequential and threaded overlap) against the one-chunk engine (tiny Wan pp 2 and 4; token-choice and expert-choice Nucleus, EP 2): action lists; step 0: losses, gradients and aux values bitwise; loads and bias bitwise at every step; later steps and the parameters within 1e-6 where the clip is active (the clip norm's partial sums regroup), bitwise at every step without a clip (the reported clip norm itself within 1e-6); threaded bitwise equal to sequential; forced interleave of the two threads (20 seeded delay patterns, bf16 autocast) | tested on CPU (gloo) |
| Asynchronous all-to-alls of the threaded overlap: values bitwise equal to the sequential run (also with the deferred completion), no asynchronous call on the default path, each wait right after the next hook point, the count read waiting for its own exchange, the issue stream's call order (ready event before the barrier, copy, buffer and issue inside the stream that waits for it), the sync-free expert counts, the stale-state drop (call order with a stand-in accelerator) | tested on CPU (gloo); streams, events and real overlap: GPU validation pending |
| The stream-priority warning of the threaded overlap: logged once per process, on rank 0, on a ROCm device with `DEBUG_HIP_IGNORE_STREAM_PRIORITY` unset or not `0`; never with `0`, off ROCm, with `overlap: sequential` or with another schedule | tested on CPU (the device check is a seam) |
| Queue placement of the all-to-alls, the count reads and the compute kernels of a profiled threaded DualPipeV step, with the variable unset and set to `0` (Nucleus-Image MoE proxy, PP 2 x EP 4 x FSDP 4, 8 GPUs) | run on GPU (diagnostic launches, one profiled step each) |
| Step time and peak memory of `dualpipev` with the threaded overlap against `zbv` and the interleaved 1F1B, with and without the setting (the same proxy, 8 GPUs, three launches per schedule, ten-step runs; loss and gradient norm of the first launch of each schedule in band against the interleaved 1F1B; the threaded DualPipeV without the setting is from an earlier revision of this branch) | run on GPU (timed A/B) |
| Deferred expert weight gradients (`defer_wgrad`) with a stand-in of Turbo's grouped GEMM that carries its leaf check: bitwise equal to the immediate gradients (one-process `DTensor` test; pp 2 x EP 2 `zbv` and `dualpipev` against the one-chunk run), every task run (`pushed == ran + discarded`) at `REDUCE_GRAD`; the real Turbo grouped GEMM and bf16 accumulation into the expert-parallel parameters of FSDP2 are not covered | tested on CPU (gloo); GPU validation pending |
| Resharded chunks under the V schedules (`reshard_after_forward: true`, `reshard_root_after_forward: true`; refused; tiny Wan pp 2, refusal switched off in the test): the gradient comparison against the one-chunk engine fails where the presence check passes | tested on CPU (gloo) |
| Compiled pipeline against the compiled one-process gradient accumulation (tiny Wan; `aot_eager` and `inductor`, `fullgraph`, pp 2 and 4, GPipe, pp 2 x dp 2, a meta-device build, with and without a clip): step-0 loss and every gradient bitwise; clip norm, later losses and the parameters after three steps within 1e-6 (every loss and parameter bitwise without a clip; within 1e-5 of the tensor's scale with data parallel 2); one dynamo graph per block class in the pipeline and in the reference, flat over the steps, none from the stage-metadata dry run, no graph break | tested on CPU (gloo) |
| Compiled interleaved 1F1B (`virtual_stages: 2`) against the compiled one-chunk engine (tiny Wan pp 2 and 4; `aot_eager` and `inductor`): action lists, step-0 loss and gradients bitwise, clip norm and parameters within 1e-6 (bitwise without a clip), one graph per block class in each run, flat, none from the dry run | tested on CPU (gloo) |
| Compile with activation checkpointing when the backward runs on another thread (as the autograd engine's device thread does on a GPU), one-chunk and two-chunk engines: the graph count stays at one per block class | tested on CPU (gloo) |
| Compiled `dualpipev` (sequential and threaded; first threaded step sequential) and `zbv` with `defer_wgrad` against the compiled one-chunk engine (tiny Wan pp 2 and 4, `aot_eager` and `inductor`; tiny Nucleus token-choice and expert-choice EP 2, MoE layer eager): step-0 loss and every gradient bitwise, threaded equals sequential on every step, graph count per rank flat (Wan one per block class; Nucleus two per MoE block class and one more for the dense block of pipeline rank 0; no dtype variants), the only graph break the eager MoE layer, none from the dry run; each compiled backward graph runs once per micro-batch (counting backend); deferred expert gradients pushed == ran; five seeded interleavings of the two threads with compile | tested on CPU (gloo) |
| Each compile refusal above with its message (`zbv` without `defer_wgrad`, a CUDA-graph mode or backend, dynamic stage metadata, the slice run, quantized linears), compile passing setup for `1f1b`, `gpipe`, the interleaved 1F1B, `dualpipev` and `zbv` with `defer_wgrad`, the policy's resolution per schedule (on for `1f1b`, the interleaved 1F1B and `dualpipev` with `defer_wgrad`; opt-in for `gpipe`, `zbv` with `defer_wgrad` and `dualpipev` without it; the token-choice and expert-choice Nucleus cases; the recording keys `record_pipeline` and `record_actions`, and an explicit `fullgraph: true` with token choice, which keep it opt-in; an explicit false and the conservative policy), the pin with `COMPILE_PP_DEFAULT_ON` off, the sequential first step | tested on CPU |
| Tiny-model GPU smokes of compile under PP, compile on against off within the smoke bands, a flat graph count after the first step: tiny dense Wan (1F1B, 1F1B with activation checkpointing, the interleaved 1F1B) and tiny token-choice Nucleus (PP 2 x EP 2: the threaded DualPipeV and the zero-bubble V with `defer_wgrad`, the interleaved 1F1B; the eager MoE layer is the only graph break, every deferred task runs) | validated locally on an AMD GPU container (tiny models) |
| Step time of compile on against off under PP on a reduced token-choice Nucleus (PP 2 x EP 4, FSDP2 `zero3`, bf16 autocast, no activation checkpointing; `dualpipev` with the threaded overlap and `defer_wgrad`, and the interleaved 1F1B): compile faster than eager on both schedules, loss and gradient norm within the bands, one graph break per rank (the eager MoE layer); the basis of the performance-policy default under PP | measured locally on one AMD GPU node (reduced model) |
| Compile under PP on GPU at real sizes: step time and memory of a dense model and of a full-size Nucleus, expert choice, the Turbo flash attention backend, activation checkpointing with MoE blocks, compiled `dualpipev` without `defer_wgrad`, `gpipe` and `zbv` (the policy default stays opt-in for the last three) | GPU validation pending (no speedup at real sizes is claimed) |
| Real Wan sizes, memory, step time, convergence, the example configs in this guide | GPU validation pending |
