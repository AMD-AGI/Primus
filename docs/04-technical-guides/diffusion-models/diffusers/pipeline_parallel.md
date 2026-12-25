# Pipeline parallelism (diffusers backend)

> **Status: experimental. GPU validation pending for real model sizes and the shipped example configs.** Pipeline parallelism (PP) splits the transformer blocks of a model into
> stages, one stage per rank of the `pp` mesh axis, to fit models whose parameters, gradients and optimizer state do not fit
> next to FSDP2 alone. It is tested on CPU (gloo). On MI355X GPUs (RCCL) the GPU smoke of the worker cases and the `pp4_uneven` case passed on the tiny Wan model with 2 and 4 GPUs; the other worker cases, Wan 2.2 A14B, real model sizes and the example configs below have not been run on a GPU. Only Wan 2.1, Wan 2.2 A14B and the Nucleus-Image MoE (`nucleus_moe`, with expert parallelism: see
> [expert_parallel.md](expert_parallel.md)) declare it. No speedup and no memory saving is claimed; per-GPU memory is expected to be higher than FSDP over the same GPUs.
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
| `virtual_stages` | `1` | `1` | Model chunks per rank (interleaved / virtual pipeline). Only 1 is accepted; any other value is refused (not supported yet). `parallelism.virtual_pipeline_*` keys point here in their error message. |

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
and `B` calls, so `record_pipeline` and `record_actions` are refused together: record the replay in one real run and the times in another.

The per-action record is JSON lines: a header (`source` is `engine` or `slice`, the layout, `microbatches`, `warmup_steps`), then per
step `{"step", "actions": [[type, stage, micro-batch, seconds], ...], "peak_allocated", "peak_reserved"}` (peaks since the step began, `null`
on the CPU). The real engine times the stage's own forward, backward and gradient-reduction calls, the slice the same actions of its
list; the pipeline's sends and receives are outside both, and the last stage's loss is inside its `F`.

## Refusals (at setup)

A model without the `pp` capability, context parallelism (a model that declares `pp_cp` is the exception: see "Context parallelism"), tensor parallelism, `sharding: ddp` or `zero1`, quantized linears or the
fp8 attention backend, LoRA, the `dpo` objective, explicit `primus_diffusion_compile.enable: true`, in-loop validation sampling,
explicit sync-free or folded clipping, `keep_*` selective activation checkpointing,
`data.source: online`, `primus_diffusion_data.drop_last: false`, `1f1b` with fewer micro-batches than stages, and an impossible layout (see above). The loop needs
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
| The other worker cases (`--cases all` beyond the GPU smoke) and Wan 2.2 A14B | not run on a GPU at this revision |
| Slice runner with replayed neighbours against a real PP4 x V2 pipeline (interleaved and ZBV; tiny Wan and token-choice Nucleus MoE): action order, parameter gradients, losses and gate statistics bitwise equal on every virtual rank | tested on CPU (gloo) |
| The trainer's slice run (`primus_diffusion_pp.virtual`, pp 2 x shard 2 real pipeline, tiny Wan and token-choice Nucleus MoE at EP 1 and 2, with and without activation checkpointing): gradient shards, losses, token-choice statistics, bias and every parameter after the optimizer step bitwise equal to the real rank's at every step of a 3-step run (each step replays the real step with its number); per-action records of both | tested on CPU (gloo) |
| Real Wan sizes, memory, step time, convergence, the example configs in this guide | GPU validation pending |
