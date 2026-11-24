# Native HyLo training — change notes

This note records the Primus implementation of the public HyLo 1B procedure.
The runbook is [hylo-native-training.md](hylo-native-training.md). The reference
is [AMD-Hybrid-Models `feat/HyLo`](https://github.com/AMD-AGI/AMD-Hybrid-Models/tree/feat/HyLo),
especially `train_hybrid/train_distill.py` and
`configs/llama3.2_1B/zebra_4MLA12GDN_8bT_SFT_8k_combined.yaml`.

No Megatron-LM submodule files or Primus trainers were edited, and the reference
TRL trainer is not vendored. Distillation is the `hylo` model family
(`model_type: hylo`): its builder adds the frozen teacher to the Mamba-family
student, and its forward step computes the HyLo loss.

## Files

| File | Why it is here |
| --- | --- |
| `primus/backends/megatron/training/hylo_distillation.py` | Frozen dense teacher, Enhanced-ILD (over real tokens only on the padded SFT path), and masked `KL(teacher \|\| student)`, either through FLA's fused `kl_div_kernel` on bf16 logits (`hylo_kl_impl: fused`) or the chunked PyTorch loop. Optional Hugging Face YaRN for the teacher. The teacher is built from its checkpoint's saved args, with fields that Megatron predates (and the dense teacher's `moe_*` defaults), its parallel layout, and its precision from the run. Derives `lr_warmup_iters` from `hylo_warmup_ratio`. The `hylo` family's builder (the Mamba-family student plus the teacher), forward step, and datasets: the hybrid script's, or in replay a HyLo run's recorded batches. The hybrid entry point is `pretrain_mamba` before Megatron-core 0.19 and `pretrain_hybrid` from it, whose `get_batch` returns its fields in `BATCH_KEYS` order. |
| `primus/backends/megatron/core/models/registry.py` | Registers the `hylo` family: Megatron's `model_provider` with `hylo_builder`, trained by `hylo_distillation`. |
| `primus/backends/megatron/patches/hylo_patches.py` | Before training with `model_type: hylo`: rejects settings HyLo does not support, sets the warmup, switches replay to the sequential sampler with its batch-layout checks, and gives the SFT trainer HyLo's forward step. |
| `primus/backends/megatron/patches/mamba_rocm_patches.py` | Applies the Mamba ROCm patches to `model_type: hylo` too. |
| `primus/backends/megatron/training/hylo_order_dataset.py` | Replay of a HyLo run's recorded batches in its order (`hylo_order_data_dir`), with an all-ones loss mask. |
| `primus/backends/megatron/checkpoint/hybrid_upcycle.py` | From-teacher MLA, GDN, and Mamba-2 init, plus stage-1 checkpoint assembly. The recurrent mixer's input norm also accepts the TE-fused `linear_qkv.layer_norm_weight` of a converted Llama. Assembly compares layouts on parameters and takes each layer's `_extra_state` from its ILD checkpoint, since `use_fla_fused_gated_norm` replaces the GDN `out_norm` TE norm with one that has none. |
| `primus/backends/megatron/patches/checkpoint_patches.py` | The finetune `load_checkpoint` wrapper forwards every argument, including the process groups Megatron-core 0.19 passes by keyword. |
| `primus/backends/megatron/checkpoint/native_loader_llama.py` | Preserves Llama-3 `rope_scaling` when converting the teachers. |
| `primus/backends/megatron/core/models/hybrid/hybrid_mamba_mla_layer_specs.py` | `hylo_gdn_hybrid_stack_spec`: RMSNorm, with MLA LoRA latent norms off. `hylo_m2_hybrid_stack_spec`: the same with the grouped Mamba-2 mixer. `hylo_grouped_mla_hybrid_stack_spec`: the same with 8 MLA key/value heads. |
| `primus/backends/megatron/core/models/hybrid/mamba2_dxb_mixer.py` | MambaInLlama's Mamba-2 with x and B on the key/value groups (`d_xb`). Accepts the `name` Megatron-core 0.19's `MambaLayer` passes. |
| `primus/backends/megatron/core/models/hybrid/grouped_kv_mla.py` | MLA `linear_kv_up_proj` with one block per key/value head, repeated for its query heads. |
| `primus/configs/models/megatron/hylo_gdn_1B_hybrid.yaml` | 1B 4MLA12GDN widths. MLA blocks are 1, 5, 10, and 14. MLA YaRN uses `mscale: 1.0` and `mscale_all_dim: 0.0`, as HyLo's `rope_scaling` sets neither: the softmax scale stays `1/sqrt(q_head_dim)` and cos and sin are scaled by `0.1 ln(factor) + 1`. |
| `primus/configs/models/megatron/hylo_m2_1B_hybrid.yaml` | 1B all-Mamba-2 widths. |
| `examples/megatron/configs/MI300X/hylo_1B-constructor.yaml` | One mock step that saves a hybrid init checkpoint. |
| `examples/megatron/configs/MI300X/hylo_m2_1B-constructor.yaml` | The same for the all-Mamba-2 layout. |
| `examples/megatron/configs/MI300X/hylo_mla_1B-constructor.yaml` | The same for the all-MLA layout with grouped key/value heads. |
| `examples/megatron/configs/MI300X/hylo_gdn_1B-enhanced-ild.yaml` | All-GDN Enhanced-ILD. |
| `examples/megatron/configs/MI300X/hylo_mla_1B-enhanced-ild.yaml` | All-MLA Enhanced-ILD, from Zebra-Llama `zebra_MLA_ILD.yaml`. |
| `examples/megatron/configs/MI300X/hylo_m2_1B-enhanced-ild.yaml` | All-Mamba-2 Enhanced-ILD, from Zebra-Llama `zebra_M2_ILD.yaml`. |
| `examples/megatron/configs/MI300X/hylo_m2_1B-enhanced-ild-packed.yaml`, `hylo_mla_1B-enhanced-ild-packed.yaml`, `hylo_gdn_1B-enhanced-ild-packed.yaml` | The same students on the reference's packed 2048-token data and schedule, 6934 steps of 96 windows: the recipes that reproduce the reference stage-1 checkpoints. |
| `examples/megatron/configs/MI300X/hylo_m2_1B-ild-eval.yaml`, `hylo_mla_1B-ild-eval.yaml` | Enhanced-ILD of fixed weights (learning rate 0) on the packed test split. |
| `examples/megatron/configs/MI300X/hylo_4MLA12GDN_1B-8K-sft.yaml` | 8K pure-KL stage 2 on padded samples. |
| `examples/megatron/configs/MI300X/hylo_4MLA12GDN_1B-8K-sft-packed.yaml` | 8K pure-KL stage 2 on the reference's packed 8192-token windows, 32 a step. |
| `tools/hybrid/prepare_hylo_assets.py` | Downloads and converts the gated Llama teachers and exports the public SFT set. |
| `tools/hybrid/assemble_hylo_ild.py` | Copies trained GDN and MLA blocks into the target layout. |
| `tools/hybrid/run_hylo_1b_4mla12gdn.sh` | Constructor, upcycle, both ILD stages, assembly, then stage 2, in `rocm/primus:v26.9` by default. |
| `tools/hybrid/prepare_hylo_packed_data.py` | The reference's training and test text as Megatron datasets: the 20% selection, the recipe's Llama-3 template, HumanEval decontamination, and TRL's tokenization. |
| `primus/backends/megatron/checkpoint/philox_uniform.py` | NumPy model of PyTorch's GPU `uniform_` stream: Philox4x32-10 draws, ordered by the GPU's compute-unit count. |
| `primus/backends/megatron/checkpoint/mamba2_reference_draw.py`, `tools/hybrid/scan_mamba2_reference_draw.py`, `tools/hybrid/write_mamba2_reference_init.py` | Find the compute-unit count that rebuilds a reference all-Mamba-2 student's random init, then write that init into an upcycled checkpoint. |
| `primus/backends/megatron/checkpoint/hylo_reference_compare.py`, `tools/hybrid/compare_hylo_ild_to_reference.py`, `tools/hybrid/convert_hylo_reference_to_megatron.py` | Compare a student with its reference tensor by tensor; write the reference as a Megatron checkpoint for evaluation. |
| `tools/hybrid/run_hylo_ild_eval.sh`, `tools/hybrid/summarize_hylo_ild_eval.py`, `tools/hybrid/summarize_hylo_ild_loss.py` | Test-split Enhanced-ILD of a checkpoint, and summaries of evaluation and training logs. |
| `tools/hybrid/hylo_train_dump.py` | Runs HyLo's `train_distill.py` unchanged and records its student init and every rank's training batches for replay. |
| `tools/hybrid/hylo_primus_parity.patch` | The HyLo change the recordings ran with, for `git am` on AMD-Hybrid-Models `84871cc`: the `teacher_rope_from_student` option and padded-batch Enhanced-ILD. |
| `tests/unit_tests/backends/megatron/test_hylo_distillation.py` | Loss, mask, and argument checks; the ILD step's final-norm pair and per-micro-batch count; the real-token mask on the SFT path, checked against a tokenized sample; the teacher attention capture under an in-place residual add; teacher YaRN against Hugging Face (GPU); the fused KL against the chunked loop (GPU) and the KL dispatch; the batch unpacking on both Megatron versions. |
| `tests/unit_tests/backends/megatron/test_hylo_packed_recipes.py` | The four packed recipes keep the SFT recipes' model, teacher, and optimizer on the reference's schedule; the warmup derivation. |
| `tests/unit_tests/backends/megatron/test_hylo_order_dataset.py`, `test_hylo_patches.py` | Replay through Megatron's sampler and its mask; the `hylo` family's provider, builder, and training module; the startup patch and its layout checks; the datasets on Megatron-core 0.19. |
| `tests/unit_tests/backends/megatron/test_philox_uniform.py` | Philox4x32-10 known answers, the kernel's element order and offsets, and the model against the local GPU's `uniform_` (GPU). |
| `tests/unit_tests/backends/megatron/test_mamba2_reference_draw.py` | The scan recovers a planted compute-unit count; the writer replaces only the random tensors. |
| `tests/unit_tests/backends/megatron/test_hylo_reference_compare.py` | Name mapping, the reference-to-Megatron round trip, comparison statistics, and MLA sign alignment. |
| `tests/unit_tests/tools/test_prepare_hylo_packed_data.py` | Selection, decontamination, and TRL's sequence count. |
| `tests/unit_tests/tools/test_hylo_ild_eval.py` | Evaluation and training-loss summaries, and the evaluation configs. |
| `tests/unit_tests/backends/megatron/test_grouped_kv_mla.py` | Grouped MLA key/value heads against Llama's `repeat_kv`. |
| `tests/unit_tests/backends/megatron/test_hybrid_upcycle.py` | Upcycle and assembly rules, including extra states that differ from the base. |
| `tests/unit_tests/backends/megatron/test_load_checkpoint_patch.py` | The `load_checkpoint` wrapper forwards keywords and treats a missing `model` key as a fresh start. |
| `tests/unit_tests/backends/megatron/test_hybrid_upcycle_hylo_reference.py` | Exact match against HyLo `re_init_q`, `re_init_kv`, and `_copy_llama_attn_to_gdn`. |
| `tests/unit_tests/backends/megatron/test_native_loader_llama_rope.py` | Llama-3 rope-scaling conversion. |
| `tests/unit_tests/backends/megatron/test_mamba2_dxb_mixer.py` | Grouped Mamba-2 head mapping, and the mixer against a token-by-token recurrence (GPU). |
| `tests/fixtures/hylo_smoke.jsonl` | One chat example for a one-step container run. |
| `docs/04-technical-guides/hybrid-models/upcycling-changes.md` | Corrects the MLA RoPE copy: those rows are a full replace. |

## What the runtime does

Enhanced-ILD sums per-layer hidden L2 and token-mixer-output L2, with the last
layer compared after each model's final norm. Each micro-batch's loss counts
once. Each term is a mean over tokens: on the SFT path every sample is padded to
`seq_length`, so the mean covers each sample's real tokens, every position but its
padding; packed data has no padding and every position counts.
During that stage each student mixer is forced to the matching teacher
layer input. The teacher's mixer target is a copy of its self-attention output:
in eval mode without grad, Megatron's bias-dropout-add adds the residual into
that tensor in place, which would turn the target into the post-attention
residual stream. Stage 2
uses pure KL with `hylo_kl_weight: 1.0` (a non-zero `hylo_ce_weight` is rejected), summed over the
loss mask and divided by its count. `hylo_kl_impl: fused` runs FLA's
`kl_div_kernel`, as HyLo does, on Float16Module's bf16 logits; it computes the
gradient in the forward pass, and the mask is applied to the loss and to that
gradient without a host sync. `chunked` is the PyTorch reference, 4096 tokens at
a time. On packed data and in replay every position counts, the last one
included, as in HyLo.

The GDN and 4MLA12GDN recipes also set `use_fla_short_conv`,
`use_fla_fused_gated_norm`, and `grad_reduce_in_bf16`, the kernels and gradient
precision HyLo trains with.

The teacher is a frozen Megatron GPT built from the converted checkpoint. Each
data-parallel rank owns its own copy. Tensor and pipeline parallelism must be 1.
The 1B recipes assume eight-way data parallel: ILD global batch 96 is eight
times micro-batch 12, and stage-2 global batch 32 is eight times micro-batch 4.

`hylo_gdn_hybrid_stack_spec` is separate from the Zebra GDN spec because the
released model sets `use_lora_layer_norm: false`.

## Recipe match

These values follow `configs/llama3.2_1B/`:

| | Enhanced-ILD | 8K stage 2 |
| --- | --- | --- |
| Context | 2048 in the packed recipes, as the reference; the SFT recipes use 4096 | 8192 |
| Learning rate | 2e-4 | 6e-5 |
| Warmup | 0.01 (`hylo_warmup_ratio` in the packed recipes) | 0.01 |
| Schedule | cosine | cosine |
| Micro-batch | 12 | 4 |
| Teacher | Llama-3.2-1B-Instruct | Llama-3.1-8B-Instruct |
| Objective | Enhanced-ILD | KL 1, CE 0 |
| YaRN | MLA ILD factor 32 over an 8192 window | factor 4 over a 2048 window |
| Save interval | 2000 | 1000 |

The reference stage-1 configs also set `data_ratio: 0.2` and
`num_train_epochs: 1`. The SFT recipes default to the full public dataset
for `train_iters: 1000`, so they exercise the same objective without consuming
one epoch of a 20% subset. The packed recipes train on that subset, packed into
2048-token windows, for its one epoch of 6934 steps. Stage 2 in the reference is also one epoch, and its
released run used four AMD-preprocessed datasets that are not in the public
repository. `sftdatasetv3` alone cannot reproduce those weights.

## What was run

On `rocm/primus:v26.8`:

- Real Llama-3.2-1B-Instruct tensors match the HyLo from-teacher init.
- Unit and config checks passed, including 519 example-config tests.
- One all-GDN constructor step, its upcycle, one Enhanced-ILD step, and one
  pure-KL stage-2 step completed on one GPU at sequence length 128.

After the merge of `main` (Megatron-core 0.19, and #1404's label-space SFT
`loss_mask`), `run_hylo_1b_4mla12gdn.sh` ran one step
of each stage at the recipe context lengths on one MI355X GPU in
`rocm/primus:v26.9` (tensor counts leave out `_extra_state`):

| Step | Context | Loss | Checkpoint reload |
| --- | --- | --- | --- |
| all-GDN Enhanced-ILD | 4096 | total 141.000000, hidden 94.000000, mixer 46.750000 | iteration 1, 162 tensors, all finite |
| all-MLA Enhanced-ILD | 4096 | total 135.000000, hidden 90.000000, mixer 45.000000 | iteration 1, 146 tensors, all finite |
| assembled 4MLA12GDN pure KL | 8192 | summed masked KL 6.558015 | iteration 1, 158 tensors, all finite |

Each step used micro-batch 1, global batch 1, and one optimizer step. Assembly
checked that every mixer/MLP pair came from the matching ILD checkpoint.
`run_hylo_1b_4mla12gdn.sh` was not executed as a full
1000-iteration job. The earlier `rocm/primus:v26.8` smokes (360.0, 169.0, and
72.599213) predate the fix to the teacher's attention capture. The KL on the
padded path moved from 43.979050 to 6.558015 with #1404: it now covers each
position whose next token is supervised, not the supervised tokens' own
positions. The ILD rose from 137.0 and 134.0 when the real-token mask came to
include the template text after each response.

In October 2026 the packed all-MLA and all-Mamba-2 recipes ran the reference's
full schedule, 6934 steps of 96 sequences of 2048 tokens, on the reference's
packed 20% selection. The final checkpoints were then scored next to the
reference stage-1 checkpoints on 348 held-out packed batches against the same
teacher:

| Run | Enhanced-ILD, ours | Enhanced-ILD, reference | Weight updates against the reference's |
| --- | --- | --- | --- |
| all-MLA | 28.75 | 28.76 | cosine 0.996 to 0.999, norms within 0.3%, except the final norm |
| all-Mamba-2, our random draw | 34.84 | 35.22 | MLP cosine 0.75 to 0.81, Mamba `in_proj` 0.01 to 0.17 |
| all-Mamba-2, the reference's random draw | 35.25 | 35.22 | cosine 0.98 to 0.9995, norms within 1%, except the final norm and `dt_bias` |

The exceptions move least, by under 1% of their size, so the direction of their
update is mostly noise: the final norm's update has cosine 0.92 and norm ratio
0.94 for all-MLA and 0.89 and 0.89 for all-Mamba-2, and the all-Mamba-2
`dt_bias` update 0.96 and 0.96.

The Mamba-2 convolution, `A_log`, `dt_bias`, and the z and dt rows of
`in_proj` start from random values and barely move in training, so the rest of
each run's mixer adapts to its own draw. The reference drew them with seed 42
on a GPU while building each layer. PyTorch's GPU `uniform_` assigns its
Philox stream to elements by the GPU's compute-unit count, so the same seed
gives other values on a GPU with another count, and these runs used a GPU whose
count differs from the one the reference was initialized on.
`scan_mamba2_reference_draw.py` finds that count by matching rebuilt tensors
against the reference's, and `write_mamba2_reference_init.py` writes the
rebuilt draw into the upcycled checkpoint. Running the same schedule from it
reproduces the reference: the final weights of every tensor group have a median
cosine of 0.993 or more with the reference's. The MLA init is a deterministic
factorization of the teacher, so it needs no such step.
