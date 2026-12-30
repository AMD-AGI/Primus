# Primus documentation

Documentation for **Primus**, a large-scale foundation model training framework for AMD GPUs.

---

## Choose your starting point

| I am a... | Start here |
|-----------|------------|
| **New user** | [Getting started](./01-getting-started/overview.md) |
| **User** running training jobs | [User guide](./02-user-guide/pretraining.md) |
| **User** writing YAML configurations | [Configuration reference](./03-configuration-reference/megatron-parameters.md) |
| **Engineer** tuning performance | [Technical guides](./04-technical-guides/performance-tuning.md) |
| **Operator** deploying to production | [Operations](./05-operations/deployment.md) |
| **Contributor** to the codebase | [Developer guide](./06-developer-guide/architecture.md) |

---

## Documentation structure

### [Getting started](./01-getting-started/)

Start here if you are new to Primus.

- [Project overview](./01-getting-started/overview.md): what Primus does, who it is for, key capabilities
- [Installation guide](./01-getting-started/installation.md): prerequisites, Docker/bare-metal/Slurm setup
- [Quickstart](./01-getting-started/quickstart.md): first training run in 5 minutes
- [Release notes](./01-getting-started/release-notes.md): published training image tags and their full software stacks (single source of truth)
- [Glossary](./01-getting-started/glossary.md): terms, acronyms, and domain concepts

### [User guide](./02-user-guide/)

Core workflows and day-to-day usage.

- [CLI reference](./02-user-guide/cli-reference.md): `primus-cli` modes, flags, and subcommands
- [Configuration system](./02-user-guide/configuration-system.md): YAML configuration model, presets, overrides, inheritance
- [Environment and XLA flags](./02-user-guide/environment-and-xla-flags.md): where to set env vars, how to override `XLA_FLAGS` safely, how to verify what took effect
- [Pretraining](./02-user-guide/pretraining.md): pretraining **concepts**: backends, YAML structure, parallelism, configuration inventory
- [End-to-end training recipes](./02-user-guide/end-to-end-training-recipes.md): pretraining **commands**: copy-paste, GPU-arch-specific run commands
- [SpecForge](./04-technical-guides/specforge/introduction.md): capture, offline train, and online train through `primus-cli`. [Run](./04-technical-guides/specforge/running.md) · [Configuration](./04-technical-guides/specforge/configuration.md)
- [Megatron-LM training performance validation](./02-user-guide/megatron-lm-training.md): reproduce the published Megatron backend benchmarks on the `rocm/primus` image
- [TorchTitan training performance validation](./02-user-guide/torchtitan-training.md): reproduce the published TorchTitan backend benchmarks on the `rocm/primus` image
- [JAX MaxText training performance validation](./02-user-guide/jax-maxtext-training.md): reproduce the AMD-published MaxText benchmarks via Primus, MAD, or the standalone scripts
- [Post-training](./02-user-guide/posttraining.md): SFT and LoRA fine-tuning via Megatron Bridge
- [Micro-benchmarking](./02-user-guide/micro-benchmarking.md): GEMM, RCCL, and dense-GEMM benchmark suites
- [Preflight](./02-user-guide/preflight.md): cluster diagnostics and environment validation
- [Projection](./02-user-guide/projection.md): memory and performance projection tools
- [Tuning agent](./02-user-guide/tuning-agent.md): LLM-driven search for an optimal training configuration (uses projection as an oracle)
- [Primus tools](./02-user-guide/primus-tools.md): catalog of all Primus tools and ecosystem projects with how-to starting points

### [Configuration reference](./03-configuration-reference/)

Parameter references for Primus presets, backend-facing keys, and commonly used environment variables.

- [Megatron parameters](./03-configuration-reference/megatron-parameters.md): Megatron-LM backend YAML parameters and Primus overrides
- [TorchTitan parameters](./03-configuration-reference/torchtitan-parameters.md): Primus TorchTitan preset keys and common JobConfig fields
- [MaxText parameters](./03-configuration-reference/maxtext-parameters.md): Primus MaxText overlay defaults and common fields
- [Megatron Bridge parameters](./03-configuration-reference/megatron-bridge-parameters.md): Megatron Bridge recipe, SFT, and pretraining fields surfaced through Primus
- [SpecForge YAML, env, and CLI](./04-technical-guides/specforge/configuration.md): Primus-owned SpecForge fields; SpecForge Hydra stays in SpecForge docs
- [Environment variables](./03-configuration-reference/environment-variables.md): practical reference for commonly encountered environment variables

### [Technical guides](./04-technical-guides/)

Deep technical topics for advanced users.

- [Parallelism strategies](./04-technical-guides/parallelism-strategies.md): DP, TP, PP, SP, CP, EP, FSDP explained
- [Parallelism configuration](./04-technical-guides/parallelism-configuration.md): per-backend parallelism setup and batch size relationships
- [Collective operations](./04-technical-guides/collective-operations.md): NCCL/RCCL operations and their role in each parallelism strategy
- [Performance tuning](./04-technical-guides/performance-tuning.md): HipBLASLt, Primus-Turbo, FP8, MoE optimization
- [Turbo cross entropy](./features/turbo_cross_entropy.md): TP1 fused loss and configuration
- [MoE token dedup and expert placement](./features/moe_token_dedup_expert_placement.md): deduplicated all-to-all dispatch and co-activation expert placement (ROCm/Megatron-LM PR #165 / #166)
- [MoE training deep-dive](./04-technical-guides/moe-training.md): bottlenecks and Primus-Turbo optimizations for Mixture-of-Experts models
- [DeepEP expert parallelism for JAX MaxText](./04-technical-guides/jax-maxtext-deepep.md): when DeepEP helps, single- and multi-node recipes, configuration keys, limitations
- [MegaMoE fused MoE layer](./04-technical-guides/mega-moe.md): FlyDSL-based fused MoE layer for EP-only bf16 training, setup and reproduction
- [CUDA graphs (HIP graphs)](./04-technical-guides/cuda-graphs.md): Megatron graph capture options, measured speedups on MI355X, MoE support and incompatibilities
- [MoE expert replication](./04-technical-guides/moe-expert-replication.md): copy hot experts to lightly loaded EP ranks for the current routing (dynamic redundant experts)
- [Data preparation](./04-technical-guides/data-preparation.md): tokenization, data formats, mock data
- [Checkpoint management](./04-technical-guides/checkpoint-management.md): formats, save/load, distributed checkpointing
- [Multi-node networking](./04-technical-guides/multi-node-networking.md): InfiniBand, RoCE, AINIC configuration
- [AINIC bundle versions](./04-technical-guides/ainic-bundle-versions.md): rebuilding a training image against a different AINIC bundle
- [Profiling and observability](./04-technical-guides/profiling-and-observability.md): Torch profiler, TraceLens, memory snapshots, projection, pp_vis
- [Logging and experiment tracking](./04-technical-guides/logging-and-experiment-tracking.md): TensorBoard, WandB, MLflow setup per backend
- [Fault tolerance and elastic training](./04-technical-guides/fault-tolerance-and-elastic-training.md): graceful exit, auto-resume, in-process restart, torchft
- [Determinism and reproducibility](./04-technical-guides/determinism-and-reproducibility.md): deterministic mode, seeds, trade-offs
- [Diffusion models](./04-technical-guides/diffusion-models/README.md): Flux diffusion architecture, data pipeline, and FP8 / MXFP4 training
- [Recommendation models](./04-technical-guides/recommendation/README.md): DLRMv4 (HSTU on yambda-5b) MLPerf training
- [Native SFT and LoRA](./04-technical-guides/native-sft-lora.md): Megatron-native SFT/LoRA runbook (BF16 / FP8 / FP4), no Megatron-Bridge dependency
- [Fused LoRA](./04-technical-guides/fused-lora.md): opt-in fused LoRA kernels for Megatron SFT: enabling, fallbacks, MI355X numbers
- [SpecForge](./04-technical-guides/specforge/introduction.md): speculative-decoding draft training — capture, offline train, and online train through `primus-cli`

### [Operations](./05-operations/)

Production deployment and operational guidance.

- [Deployment](./05-operations/deployment.md): container, Slurm, and Kubernetes deployment
- [Monitoring and logging](./05-operations/monitoring-logging.md): WandB, TensorBoard, MLflow, Primus logging
- [Troubleshooting](./05-operations/troubleshooting.md): common failures, diagnostics, and fixes
- [Security](./05-operations/security.md): secrets handling, container security, dependencies

### [Developer guide](./06-developer-guide/)

For contributors and maintainers.

- [Architecture](./06-developer-guide/architecture.md): system design, runtime, backends, patch system
- [Contributing](./06-developer-guide/contributing.md): development setup, code style, PR process
- [Testing](./06-developer-guide/testing.md): test types, running tests, CI pipeline
- [Extending backends](./06-developer-guide/extending-backends.md): adding new training backends
- [Adding models](./06-developer-guide/adding-models.md): adding model configurations per backend
- [Model support matrix](./06-developer-guide/model-support-matrix.md): supported models per backend and GPU
- [CLI architecture](./06-developer-guide/cli-architecture.md): CLI internals: subcommand discovery, dispatch, and launch wrappers
- [Backend patch notes](./06-developer-guide/backend-patch-notes.md): Primus-specific backend arguments and the files they patch
- [Tooling](./06-developer-guide/tooling.md): auxiliary analysis, benchmarking, visualization, and diagnostics tools

### [Technical blogs](./07-technical-blogs/)

Long-form articles on the reasoning behind Primus features, most of them published on ROCm Blogs.

- [Blog index](./07-technical-blogs/README.md): every Primus article, published and in progress, with the documentation each one maps to

---

## Common use cases

### I want to...

| Goal | Document |
|------|----------|
| Understand what Primus is | [Overview](./01-getting-started/overview.md) |
| Browse all Primus tools | [Primus tools](./02-user-guide/primus-tools.md) |
| Install Primus | [Installation](./01-getting-started/installation.md) |
| Run my first training | [Quickstart](./01-getting-started/quickstart.md) |
| Find out what is inside a training image | [Release notes](./01-getting-started/release-notes.md) |
| Get an exact run command for my model/GPU | [End-to-end training recipes](./02-user-guide/end-to-end-training-recipes.md) |
| Train a SpecForge drafter on ROCm | [SpecForge](./04-technical-guides/specforge/introduction.md) |
| Write a training YAML configuration | [Configuration system](./02-user-guide/configuration-system.md) |
| Look up a Megatron parameter | [Megatron parameters](./03-configuration-reference/megatron-parameters.md) |
| Look up a TorchTitan parameter | [TorchTitan parameters](./03-configuration-reference/torchtitan-parameters.md) |
| Look up an environment variable | [Environment variables](./03-configuration-reference/environment-variables.md) |
| Understand parallelism strategies | [Parallelism strategies](./04-technical-guides/parallelism-strategies.md) |
| Configure parallelism for my model | [Parallelism configuration](./04-technical-guides/parallelism-configuration.md) |
| Tune training performance | [Performance tuning](./04-technical-guides/performance-tuning.md) |
| Train a Mixture-of-Experts model | [MoE training deep-dive](./04-technical-guides/moe-training.md); with JAX MaxText: [DeepEP expert parallelism for JAX MaxText](./04-technical-guides/jax-maxtext-deepep.md) |
| Use the fused MegaMoE layer | [MegaMoE fused MoE layer](./04-technical-guides/mega-moe.md) |
| Even out an imbalanced expert-parallel MoE layer | [MoE expert replication](./04-technical-guides/moe-expert-replication.md) |
| Train a diffusion (Flux) model | [Diffusion models](./04-technical-guides/diffusion-models/README.md) |
| Fine-tune with native SFT / LoRA | [Native SFT and LoRA](./04-technical-guides/native-sft-lora.md) |
| Speed up LoRA with fused kernels | [Fused LoRA](./04-technical-guides/fused-lora.md) |
| Auto-tune my training configuration | [Tuning agent](./02-user-guide/tuning-agent.md) |
| Profile a training run | [Profiling and observability](./04-technical-guides/profiling-and-observability.md) |
| Track experiments (WandB/MLflow/TensorBoard) | [Logging and experiment tracking](./04-technical-guides/logging-and-experiment-tracking.md) |
| Survive node failures on long runs | [Fault tolerance and elastic training](./04-technical-guides/fault-tolerance-and-elastic-training.md) |
| Reproduce results bit-for-bit | [Determinism and reproducibility](./04-technical-guides/determinism-and-reproducibility.md) |
| Prepare training data | [Data preparation](./04-technical-guides/data-preparation.md) |
| Deploy to a Slurm cluster | [Deployment](./05-operations/deployment.md) |
| Debug a training failure | [Troubleshooting](./05-operations/troubleshooting.md) |
| Contribute to Primus | [Contributing](./06-developer-guide/contributing.md) |
| Understand the code architecture | [Architecture](./06-developer-guide/architecture.md) |
| Add a new training backend | [Extending backends](./06-developer-guide/extending-backends.md) |
| Read the technical blogs behind a feature | [Blog index](./07-technical-blogs/README.md) |
| Cite Primus in a paper | [Citation](https://github.com/AMD-AGI/Primus#-citation) |

---

## External resources

- [ROCm Blogs](https://rocm.blogs.amd.com/): where the Primus technical articles are published
- [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo): high-performance operators and kernels
- [Primus-SaFE](https://github.com/AMD-AGI/Primus-SaFE): external stability/platform layer; this repository does not include a production integration guide
- [AMD ROCm documentation](https://rocm.docs.amd.com/)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [TorchTitan](https://github.com/pytorch/torchtitan)
- [MaxText](https://github.com/AI-Hypercomputer/maxtext)

---

**Need help?** Open an issue on [GitHub](https://github.com/AMD-AGI/Primus/issues).
