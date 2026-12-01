# Native HyLo 1B training

Primus can reproduce the first stage of the public HyLo training procedure,
Enhanced-ILD, without the reference TRL trainer. It trains an all-MLA student
and an all-Mamba-2 student from `meta-llama/Llama-3.2-1B-Instruct` at 4K
context. The public reference config uses 2K; these recipes start at 4K.

The runtime currently supports TP=PP=CP=1 without activation recompute. It is intended for eight-way data
parallel training on MI300X with `rocm/primus:v26.9`. The recipes are under `MI300X/`, but every
number on this page was measured on 8x MI355X; their memory fit on MI300X is not checked yet.

The distillation recipes set `model_type: hylo`. That model family builds the
Mamba-family student through Megatron's model provider, adds the frozen
teacher, and trains with HyLo's forward step; a startup patch checks the HyLo
settings. The constructor recipes keep `model_type: mamba`.

## Prepare public assets

Accept access to the gated Meta Llama repository, then keep the token in the
environment only:

```bash
export HF_TOKEN=...
docker run --rm --entrypoint bash \
  --device /dev/kfd --device /dev/dri --group-add video \
  -e HF_TOKEN \
  -v "$PWD:/workspace/src" -w /workspace/src \
  rocm/primus:v26.9 -lc \
  'python tools/hybrid/prepare_hylo_assets.py --root /workspace/src/data/hylo'
```

This downloads the 1B model, which is both the teacher and the source of every
upcycled init, converts it to a TP=PP=1 Megatron checkpoint, and exports
`JunxiongWang/sftdatasetv3` as JSONL. The token is not written to disk.

## Create from-teacher initial checkpoints

For each student, first save a constructor checkpoint with `lr: 0`,
`train_iters: 1`, and `save_interval: 1`: `hylo_mla_1B-constructor.yaml` for
all-MLA, which has the grouped key/value heads that section
[All-MLA Enhanced-ILD](#all-mla-enhanced-ild) describes, and
`hylo_m2_1B-constructor.yaml` for all-Mamba-2. Upcycle it from the converted
1B checkpoint:

```bash
python tools/hybrid/upcycle_dense_to_hybrid.py \
  --dense-checkpoint data/hylo/megatron/llama32-1b \
  --hybrid-init-checkpoint /path/to/constructor-checkpoint \
  --output-dir /path/to/upcycled-checkpoint \
  --hybrid-pattern '*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-'
```

Use `M-M-M-M-M-M-M-M-M-M-M-M-M-M-M-M-` for all-Mamba-2. The stage recipes are
under `examples/megatron/configs/MI300X/`. Set `HYLO_ILD_TRAIN_ITERS=1` for a
smoke run.

## Enhanced-ILD loss

The loss follows the reference `kd_trainer.py`. For each of the 16 blocks it
adds the mean L2 distance between student and teacher block outputs and
between their token-mixer outputs. The last block's outputs are compared after
each model's final norm, as in Hugging Face's `hidden_states[-1]`, so the
student's final norm trains in this stage.

The loss is already a per-token mean, so each micro-batch counts once and
Megatron does not divide it by the token count again. The logged `hylo ild`
is the mean over data-parallel ranks, the value the reference logs.

The SFT recipes pad every sample to `seq_length`, so their means cover only each
sample's real tokens, every position but its padding. The
packed recipes below have no padding, and every position counts.

## All-MLA Enhanced-ILD

`hylo_mla_1B-enhanced-ild.yaml` follows Zebra-Llama's
`configs/llama3.2_1B/zebra_MLA_ILD.yaml` in AMD-Hybrid-Models (`feat/HyLo`):

- The MLA keeps Llama's 8 key/value heads (`use_full_kv_head: false`).
  `hylo_grouped_mla_hybrid_stack_spec` uses `GroupedKVUpProjection`: its
  `linear_kv_up_proj.weight` has one 96-row block per key/value head, 768 rows
  in place of 3072. Each block's output feeds 4 consecutive query heads, as
  `repeat_kv` does. `hylo_mla_kv_heads` sets the count. The upcycler reads the
  head count from that weight, so `re_init_kv` factors the 8 teacher heads
  without repeating them, like the reference.
- The student runs YaRN with factor 32 over 8192 positions, and the teacher
  keeps its own Llama-3 rope scaling (`hylo_teacher_use_rope_scaling: true`):
  Zebra-Llama's `train_distill.py` builds the teacher from its own config.
  HyLo's newer copy gives the teacher the student's YaRN
  (`hylo_teacher_yarn_factor`), which the reference stage-1 checkpoints were
  not trained with: against that teacher the reference all-MLA model's
  Enhanced-ILD loss rises from 29 to 70.
- `seed: 42`, `weight_decay: 0.0`, and `adam_beta2: 0.999` are the Hugging Face
  Trainer values, as in the all-Mamba-2 recipe.

Build the init checkpoint with `hylo_mla_1B-constructor.yaml`, upcycle it with
`--hybrid-pattern '*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-'`, then train with
`HYLO_MLA_UPCYCLED_CKPT` set.

## All-Mamba-2 Enhanced-ILD

`hylo_m2_1B-enhanced-ild.yaml` is the Primus form of Zebra-Llama's
`configs/llama3.2_1B/zebra_M2_ILD.yaml` in AMD-Hybrid-Models (`feat/HyLo`).
All 16 Llama-3.2-1B attention blocks become Mamba-2 and train with the same
Enhanced-ILD objective as the MLA recipe.

The mixer is MambaInLlama's grouped Mamba-2 (`Mamba2DxbMixer` in
`hylo_m2_hybrid_stack_spec`, widths in `hylo_m2_1B_hybrid.yaml`). x and B are
projected to the 8 key/value groups and each group feeds 4 consecutive heads,
the way GQA shares keys and values:

| Part | Width |
| --- | --- |
| `in_proj` rows for z, x, B, C, dt | 2048, 512, 512, 2048, 32 |
| Causal convolution over x, B, C | 3072 channels, kernel 4, SiLU |
| SSM heads | 32 heads of 64, state 64 |
| Gated RMSNorm | 32 groups of 64, gate applied before the norm |
| Scan chunk | 256 |

The upcycler applies HyLo's `init_with_kqvo`: V goes into x, K into B, Q into
C, `o_proj` into `out_proj`, and the attention input norm into the mixer's
fused input norm. z, dt, the convolution, `A_log`, `D`, and `dt_bias` keep the
constructor's init, which follows HyLo's: `nn.Linear` and `nn.Conv1d` defaults,
`A = U(1, 16)`, `D = 1`, and `softplus(dt_bias)` log-uniform in [0.001, 0.1].

The teacher keeps its own Llama-3 rope scaling, as in the MLA recipe.
`seed: 42`, `weight_decay: 0.0`, and `adam_beta2: 0.999` are the Hugging Face
Trainer values the reference trained with, in place of the SFT trainer
defaults (1234, 0.1, and 0.95).

Build the init checkpoint, then train:

```bash
PRIMUS_EXP_NAME=hylo-m2-1b-constructor ./primus-cli direct -- train pretrain \
  --config examples/megatron/configs/MI300X/hylo_m2_1B-constructor.yaml
python tools/hybrid/upcycle_dense_to_hybrid.py \
  --dense-checkpoint data/hylo/megatron/llama32-1b \
  --hybrid-init-checkpoint output/amd/root/hylo-m2-1b-constructor/checkpoints \
  --output-dir /path/to/all-m2-upcycled \
  --hybrid-pattern 'M-M-M-M-M-M-M-M-M-M-M-M-M-M-M-M-'
HYLO_M2_UPCYCLED_CKPT=/path/to/all-m2-upcycled ./primus-cli direct -- train posttrain \
  --config examples/megatron/configs/MI300X/hylo_m2_1B-enhanced-ild.yaml
```

The mixer needs `mamba-ssm`, uses `causal-conv1d` when it is installed, and
supports training with TP=1 and CP=1 only.

## Reproduce the reference stage-1 checkpoints

The recipes above train on the public SFT set at 4K. The Zebra-Llama stage-1
checkpoints were trained differently: TRL packed a 20% selection of
`JunxiongWang/sftdatasetv3` into 2048-token windows, with attention across
conversations and no padding, for one epoch of 6934 steps of 96 windows.
`hylo_m2_1B-enhanced-ild-packed.yaml` and `hylo_mla_1B-enhanced-ild-packed.yaml`
keep the model, teacher, and optimizer of the recipes above and train on that data and schedule through the pretrain data
path. With them the trained students
match the reference checkpoints.

1. Build the packed training and test text. Each conversation becomes one
   document; `<out>-stats.json` records the counts, and the training split's
   `trl_steps` is the reference's step count, 6934.

   ```bash
   python tools/hybrid/prepare_hylo_packed_data.py --split train --ratio 0.2 \
     --tokenizer /path/to/Llama-3.2-1B-Instruct --out data/hylo/packed/train
   python tools/hybrid/prepare_hylo_packed_data.py --split test \
     --tokenizer /path/to/Llama-3.2-1B-Instruct --out data/hylo/packed/test
   ```

2. Build each upcycled init as in the sections above. For all-Mamba-2, also
   rebuild the reference's random draw. The from-teacher init leaves the z and dt
   rows of `in_proj`, the convolution, `A_log`, and `dt_bias` at random values,
   and they barely move in Enhanced-ILD, so a run from another draw ends far from
   the reference in every tensor that adapts to them. The reference drew them
   with seed 42 on a GPU, and PyTorch's GPU generator orders its stream by the
   compute-unit count of the GPU it runs on, so the draw depends on the GPU the
   reference was initialized on. The scan finds that count on the CPU by
   rebuilding the draw for each candidate count and matching it against the
   reference's tensors; the writer then puts that draw into a copy of the
   upcycled checkpoint:

   ```bash
   python tools/hybrid/scan_mamba2_reference_draw.py \
     --reference /path/to/reference-m2/model.safetensors
   python tools/hybrid/write_mamba2_reference_init.py \
     --reference /path/to/reference-m2/model.safetensors \
     --template /path/to/all-m2-upcycled --compute-units <count from the scan> \
     --output-dir /path/to/all-m2-reference-init
   ```

   The all-MLA init is a deterministic factorization of the teacher and needs no
   such step.

3. Train each student on eight GPUs:

   ```bash
   export HYLO_PACKED_TRAIN_DATA="$PWD/data/hylo/packed/train"
   export HYLO_LLAMA32_1B_MEGATRON_CKPT="$PWD/data/hylo/megatron/llama32-1b"
   export HYLO_TOKENIZER_MODEL=/path/to/Llama-3.2-1B-Instruct
   HYLO_M2_UPCYCLED_CKPT=/path/to/all-m2-reference-init PRIMUS_EXP_NAME=hylo-m2-ild \
     ./primus-cli direct -- train pretrain \
     --config examples/megatron/configs/MI300X/hylo_m2_1B-enhanced-ild-packed.yaml
   HYLO_MLA_UPCYCLED_CKPT=/path/to/all-mla-upcycled PRIMUS_EXP_NAME=hylo-mla-ild \
     ./primus-cli direct -- train pretrain \
     --config examples/megatron/configs/MI300X/hylo_mla_1B-enhanced-ild-packed.yaml
   ```

   Checkpoints go to `<workspace>/<work_group>/<user_name>/<exp_name>/checkpoints`,
   `output/amd/root/hylo-m2-ild/checkpoints` with the defaults. A recipe's
   `save:` value only turns saving on: Primus replaces any non-null `save` with
   that directory.

   `hylo_warmup_ratio: 0.01` sets the warmup the way the Trainer's `warmup_ratio` does,
   `ceil(0.01 * train_iters)` steps (70 of 6934), so `HYLO_ILD_TRAIN_ITERS` can change
   without touching it.

4. Compare with the reference:

   - Training loss: `summarize_hylo_ild_loss.py` reads the log of the rank that
     prints iteration lines and reports 10-step means. The reference logs every
     10 steps, so its final training loss is the last such mean.
   - Test-split Enhanced-ILD: write the reference as a Megatron checkpoint, score
     the init, the run's checkpoints, and the reference with
     `run_hylo_ild_eval.sh` against the same teacher, and summarize the logs.
     Each evaluation step scores two windows, so set `HYLO_EVAL_ITERS` to half the
     test split's `windows` count (696 windows, so 348, for the public test split).
   - Weights: `compare_hylo_ild_to_reference.py` reports, per tensor group, the
     cosine and relative distance to the reference, and the cosine and norm ratio
     of the student's and the reference's updates from the init. Pass
     `--shared-random-init` for an all-Mamba-2 run from the rebuilt draw, so the
     random tensors are compared too.

   ```bash
   python tools/hybrid/summarize_hylo_ild_loss.py /path/to/m2-run/logs/<rank>/debug.log
   python tools/hybrid/convert_hylo_reference_to_megatron.py --kind m2 \
     --template /path/to/all-m2-reference-init \
     --reference /path/to/reference-m2/model.safetensors --output-dir /path/to/reference-m2-megatron
   tools/hybrid/run_hylo_ild_eval.sh m2 reference /path/to/reference-m2-megatron data/hylo/packed/test \
     > eval-reference.log 2>&1
   tools/hybrid/run_hylo_ild_eval.sh m2 final output/amd/root/hylo-m2-ild/checkpoints data/hylo/packed/test > eval-final.log 2>&1
   python tools/hybrid/summarize_hylo_ild_eval.py final=eval-final.log reference=eval-reference.log
   python tools/hybrid/compare_hylo_ild_to_reference.py --kind m2 --shared-random-init \
     --ours output/amd/root/hylo-m2-ild/checkpoints --init /path/to/all-m2-reference-init \
     --reference /path/to/reference-m2/model.safetensors \
     --dense /path/to/Llama-3.2-1B-Instruct/model.safetensors
   ```

### Train in lockstep with a HyLo run

The packed recipes follow the reference's schedule, but Megatron's packing orders and cuts the
windows differently from TRL's `ConstantLengthDataset`. To train on exactly the batches a HyLo
`train_distill.py` run used, record them, along with its init, while it trains.
`tools/hybrid/hylo_train_dump.py` runs `train_distill.py` unchanged and writes each rank's
per-step `input_ids` as int32 `(steps, micro_batch, seq_len)` to `batches_rank<r>.bin`,
`meta.json` with `micro_batch`, `seq_len`, `world_size`, and `steps`, and the student's init to
`init/model.safetensors`. Launch it from the HyLo checkout in place of `train_distill.py`:

```bash
cd /path/to/AMD-Hybrid-Models/HyLo
HYLO_DUMP_DIR=/data/dump/mla accelerate launch --config_file <HyLo accelerate config> \
  /path/to/Primus/tools/hybrid/hylo_train_dump.py <HyLo all-MLA recipe.yaml>
```

The HyLo recipe must use `gradient_accumulation_steps: 1`, so that each recorded batch is one
optimizer step. `meta.json` is written only when the run finishes.

The numbers below were recorded against AMD-Hybrid-Models `feat/HyLo` at `84871cc` with
`tools/hybrid/hylo_primus_parity.patch` applied (`git apply`). The patch adds the
`teacher_rope_from_student` option, which the recordings set to false so the teacher keeps its own
RoPE scaling as in Primus, and fixes padded-batch Enhanced-ILD.

Point `HYLO_ORDER_DATA_DIR` at the dump and `HyLoOrderDataset` replays the batches. The startup patch
switches the sampler to `dataloader_type: single`, so every rank receives, at every step, the
batch the HyLo rank with its index used. The run must use the HyLo run's micro-batch, sequence
length, and data-parallel size, CP=1, and `global_batch_size` equal to micro-batch times
data-parallel size: one recorded micro-batch per rank per step. Startup fails if `meta.json` and
the rank files disagree on the step count or record fewer steps than `train_iters`. Set
`HYLO_ILD_TRAIN_ITERS` to the recording's `steps` as well: the cosine schedule is computed from
`train_iters`, so with more recorded steps than `train_iters` the learning rate no longer follows
HyLo's. Replay builds
no validation or test set, so in-training evaluation is off; score checkpoints afterwards with
`run_hylo_ild_eval.sh`. Convert the recorded init with `convert_hylo_reference_to_megatron.py` and
load it as the upcycled checkpoint. Only the packed recipes read `HYLO_ORDER_DATA_DIR`:

```bash
HYLO_ORDER_DATA_DIR=/data/dump/mla HYLO_ILD_TRAIN_ITERS=<steps in meta.json> \
HYLO_MLA_UPCYCLED_CKPT=/path/to/converted-init ./primus-cli direct -- train pretrain \
  --config examples/megatron/configs/MI300X/hylo_mla_1B-enhanced-ild-packed.yaml
```

The teacher keeps Llama-3's rope scaling. HyLo's `train_distill.py` gives the teacher the
student's YaRN by default (`teacher_rope_from_student`); to match that, set
`HYLO_TEACHER_YARN_FACTOR` and `HYLO_TEACHER_YARN_ORIGINAL_MAX` to the student's `factor` and
`original_max_position_embeddings` (32 and 8192 for all-MLA, 1 and 2048 for all-Mamba-2).

On Megatron-LM `d3528a2` in `rocm/primus:v26.8`, for 1000 steps from the same init on the same
batches, Primus and HyLo give the same per-step
loss to within 0.3% over the first 25 steps. They drift apart only as bf16 runs do, ending within
0.3%. The final students score within 0.12% of each other on the test split.

On Megatron-core 0.19 in `rocm/primus:v26.9` the replays end within 0.42% to 0.59% (three all-MLA
runs) and 0.30% and 0.75% (two all-Mamba-2 runs) of HyLo over the last 250 steps. The two
all-Mamba-2 runs, with the same inputs, are themselves 0.45% apart there, so bf16 nondeterminism
sets that spread. On the test split they score all-MLA 34.263 and 34.217 and all-Mamba-2 48.847
and 48.640, against HyLo's 34.186 and 48.657. The same all-MLA replay in `rocm/primus:v26.8`
scores 34.189, so the small all-MLA shift comes with the newer image's kernels.
