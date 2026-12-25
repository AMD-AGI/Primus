# DeepSpeed backend

`framework: deepspeed` trains Hugging Face `transformers` causal-LM models with the
[DeepSpeed](https://github.com/deepspeedai/DeepSpeed) engine: data parallelism
with ZeRO stage 0–3, plus expert parallelism for MoE models through DeepSpeed
**AutoEP**.

| | |
|---|---|
| DeepSpeed | `third_party/DeepSpeed`, pinned to **v0.20.2** (`df62f0563`) |
| Models | any `AutoModelForCausalLM` architecture, randomly initialised from an HF config |
| Parallelism | data parallel + ZeRO-0/1/2/3 (optional CPU/NVMe offload); expert parallel via AutoEP |
| Stages | `pretrain` |
| Data | `mock_data: true` (uniform random tokens) |

## Quick start

```bash
git submodule update --init third_party/DeepSpeed
./primus-cli direct -- train pretrain \
    --config examples/deepspeed/configs/MI355X/qwen3_30B_A3B-BF16-pretrain.yaml
```

The pretrain hook `runner/helpers/hooks/train/pretrain/deepspeed/00_install_requirements.sh`
installs DeepSpeed from the submodule (or `--backend_path` / `BACKEND_PATH`) in
editable mode with `DS_BUILD_OPS=0`; ops such as `FusedAdam` are JIT-compiled with
the image's `hipcc` on first use.

## Configuration

* Module defaults: `primus/configs/modules/deepspeed/pre_trainer.yaml`
* Models: `primus/configs/models/deepspeed/*.yaml` — either an inline `hf_config`
  (must include `model_type`; no Hub access needed) or `hf_model_name_or_path`
  (only the config is fetched, no weights).
* Training hyper-parameters reuse the Megatron backend names (`lr`, `min_lr`,
  `lr_warmup_iters`, `lr_decay_style`, `micro_batch_size`, `global_batch_size`,
  `clip_grad`, `init_method_std`, ...) and the LR schedule follows Megatron's
  `OptimizerParamScheduler`. Weight decay skips biases and norm weights.
* Kernels: `attn_implementation` (`flash_attention_2` | `sdpa` | `eager`) and, for
  MoE models, `experts_implementation` (`grouped_mm` | `batched_mm` | `eager`).
* ZeRO: `zero_stage`, `zero_overlap_comm`, bucket sizes, `zero_offload_optimizer`,
  `zero_offload_param`. Anything else goes under `deepspeed_config:`, which is
  deep-merged verbatim over the generated DeepSpeed config.
* `optimizer_impl: deepspeed` (DeepSpeed FusedAdam) or `torch`
  (`torch.optim.AdamW(fused=True)` as a client optimizer).

## Expert parallelism (DeepSpeed AutoEP)

```yaml
autoep_enabled: true
expert_parallel_size: 8          # autoep_size; divides world size and #experts
autoep_preset: null              # null -> DeepSpeed picks it from hf_config.model_type
autoep_compile_non_moe: true     # regional torch.compile of non-MoE decoder work
deepspeed_config:
  expert_parallel:
    gate_up_impl: fused          # any other AutoEP option goes here
```

Inside `deepspeed.initialize()` AutoEP replaces each HF MoE block with an
`AutoEPMoELayer` (`torch._grouped_mm` experts, AllToAll token dispatch); expert
weights are sharded across the EP group and reduced over the expert-data-parallel
group. Presets in v0.20.2: `qwen3_moe` (also Qwen2-MoE), `mixtral`, `deepseek_v2`,
`deepseek_v3`, `qwen3_5_moe`, `minimax_m3`. The trainer fails fast if AutoEP is
enabled but replaces no layer. The DeepEP comm backend (`comm_backend: deepep`)
targets CUDA DeepEP and is not used on ROCm.

## Logging

Iteration lines use the Megatron backend's format (`elapsed time per iteration`,
`TFLOP/s/GPU`, `tokens/s/GPU inst/harmonic mean`), with averages that skip the first
`log_avg_skip_iterations` iterations. TFLOPs use a port of Megatron-LM's
`num_floating_point_operations`, so numbers are directly comparable across backends
for the same model.

## Not yet supported

Real datasets / tokenizers, checkpoint save/load, tensor/pipeline parallelism
(AutoTP), router load-balancing loss under AutoEP, SFT/post-training stages.
