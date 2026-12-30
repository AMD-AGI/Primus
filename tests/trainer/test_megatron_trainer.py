###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################


import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

from tests.utils import (
    PrimusUT,
    detect_gpu_platform,
    isolated_torchrun_env,
    run_training_script,
)

GPU_PLATFORM = detect_gpu_platform()


def run_script(
    ut_name: str,
    tag: str,
    exp_path: str,
    env_override: dict = None,
    extra_args: list[str] = None,
):
    shell_entry = "./runner/primus-cli"
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    env["EXP"] = exp_path

    ut_log_path = os.environ.get("UT_LOG_PATH", "ut_out")
    train_log_path = os.path.join(ut_log_path, f"log.test_megatron_trainer-{tag}.txt")
    env["TRAIN_LOG"] = train_log_path

    cmd = [
        "bash",
        shell_entry,
        "direct",
        "--log_file",
        train_log_path,
        "--",
        "train",
        "pretrain",
        "--config",
        exp_path,
    ]
    if extra_args:
        cmd.extend(extra_args)

    return run_training_script(tag=tag, cmd=cmd, train_log_path=train_log_path, env=env)


def run_posttrain_script(
    ut_name: str,
    tag: str,
    exp_path: str,
    env_override: dict = None,
    extra_args: list[str] = None,
):
    """Like run_script, but for the "posttrain" suite (SFT/alignment).

    SFT experiment configs declare a `modules.post_trainer` section (instead
    of `modules.pre_trainer`), which the CLI only loads via `train posttrain`
    (see primus/cli/subcommands/train.py). The "Training completed." marker
    that run_training_script asserts on is emitted generically by
    PrimusRuntime._run_trainer_lifecycle for any module, so it applies here
    unchanged.
    """
    shell_entry = "./runner/primus-cli"
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    env["EXP"] = exp_path

    ut_log_path = os.environ.get("UT_LOG_PATH", "ut_out")
    train_log_path = os.path.join(ut_log_path, f"log.test_megatron_trainer-{tag}.txt")
    env["TRAIN_LOG"] = train_log_path

    cmd = [
        "bash",
        shell_entry,
        "direct",
        "--log_file",
        train_log_path,
        "--",
        "train",
        "posttrain",
        "--config",
        exp_path,
    ]
    if extra_args:
        cmd.extend(extra_args)

    return run_training_script(tag=tag, cmd=cmd, train_log_path=train_log_path, env=env)


# The model shape of test_megatron_trainer_sft_lora.yaml.
_TINY_QWEN2_SHAPE = dict(
    hidden_size=8,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    tie_word_embeddings=False,
)
_TINY_QWEN2_TOKENIZER = (
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    "4b10ebee6e13a2669155516652960f50984399fd",
)
# Copied from the repo as-is rather than re-saved. transformers 5 saves only
# tokenizer.json, while the posttrain hook pins transformers 4.57 for
# Megatron-Bridge, whose Qwen2Tokenizer is the slow class and needs vocab.json
# and merges.txt ("expected str, bytes or os.PathLike object, not NoneType").
_TINY_QWEN2_TOKENIZER_FILES = [
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def tiny_qwen2_hf_dir() -> str:
    """A random-weight Qwen2 HF model dir (bf16, with tokenizer) of the shape above, under DATA_PATH.

    The posttrain hook caches its conversion under the dir's name, so the name
    hashes everything that defines the model.
    """
    spec = dict(
        _TINY_QWEN2_SHAPE,
        tokenizer=_TINY_QWEN2_TOKENIZER,
        tokenizer_files=_TINY_QWEN2_TOKENIZER_FILES,
        seed=0,
    )
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]
    data_path = Path(os.environ.get("DATA_PATH", Path(__file__).resolve().parents[2] / "data"))
    path = data_path / "hf_models" / f"primus-tiny-qwen2-{digest}"
    if path.is_dir():
        return str(path)

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    try:
        repo, revision = _TINY_QWEN2_TOKENIZER
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        torch.manual_seed(spec["seed"])
        config = Qwen2Config(vocab_size=len(tokenizer), **_TINY_QWEN2_SHAPE)
        AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(tmp)
        for name in _TINY_QWEN2_TOKENIZER_FILES:
            shutil.copyfile(hf_hub_download(repo, name, revision=revision), tmp / name)
        # mkdtemp makes the dir 0700; DATA_PATH may be shared with other users.
        tmp.chmod(0o755)
        # The rename is atomic, so a dir at `path` is always complete; another run may get there first.
        try:
            tmp.rename(path)
        except OSError:
            if not path.is_dir():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return str(path)


class TestMegatronTrainer(PrimusUT):
    """One model per architecture, plus one case per feature path.

    Every case is a full training launch, so a model that only scales the dims
    of a sibling earns no coverage and does not belong here: qwen3_235B_A22B
    (same template as qwen3_30B_A3B) and mixtral_8x22B (same template as
    mixtral_8x7B, whose recipe additionally covers DeepEP / sync-free MoE) were
    removed for that reason. Their example yamls are still schema-checked by
    tests/unit_tests/configs/test_example_configs.py.

    Before adding a model, check it is not isomorphic to one already here, and
    before removing one, check it is not the last user of a feature path --
    llama3_70B for instance is the only recipe that enables use_torch_fsdp2.
    See tests/README.md.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_llama3_8B(self):
        run_script(
            self.__class__.__name__,
            "llama3_8B",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/llama3_8B-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    # The only dense FP8 case; every other FP8 case here is MoE.
    @pytest.mark.weekly
    def test_llama3_8B_fp8(self):
        run_script(
            self.__class__.__name__,
            "llama3_8B_fp8",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/llama3_8B-FP8-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    def test_llama3_1_8B_tp2_distributed_dataset_regression(self):
        run_script(
            self.__class__.__name__,
            "llama3.1_8B_tp2_distributed_dataset_regression",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/llama3.1_8B-BF16-pretrain.yaml",
            env_override={
                "GPUS_PER_NODE": "2",
            },
            extra_args=[
                "--num_layers",
                "2",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "2",
                "--tensor_model_parallel_size",
                "2",
                "--distributed_timeout_minutes",
                "3",
            ],
        )

    def test_llama3_70B(self):
        run_script(
            self.__class__.__name__,
            "llama3_70B",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/llama3_70B-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    def test_qwen3_30B_A3B(self):
        run_script(
            self.__class__.__name__,
            "qwen3_30B_A3B",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/qwen3_30B_A3B-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
                "--recompute_granularity",
                "full",
                "--recompute_method",
                "block",
                "--recompute_num_layers",
                "0",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    # Its gated_delta_net attention is an experimental variant and needs
    # flash-linear-attention; qwen3 MoE stays covered per-PR by qwen3_30B_A3B.
    @pytest.mark.weekly
    def test_qwen3_5_35B_A3B(self):
        run_script(
            self.__class__.__name__,
            "qwen3_5_35B_A3B",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/qwen3_5_35B_A3B-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
                "--recompute_granularity",
                "full",
                "--recompute_method",
                "block",
                "--recompute_num_layers",
                "0",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    def test_deepseek_v2_lite(self):
        run_script(
            self.__class__.__name__,
            "deepseek_v2_lite",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/deepseek_v2_lite-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--moe_layer_freq",
                "[0]*1+[1]*3",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    def test_gpt_oss_20B_sink_attention(self):
        run_script(
            self.__class__.__name__,
            "gpt_oss_20B_sink_attention",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/gpt_oss_20B-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "2",
                "--global_batch_size",
                "16",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
                "--use_sink_attention",
                "1",
                "--profile",
                "0",
                "--use_pytorch_profiler",
                "0",
            ],
        )

    # Secondary architecture; MoE with expert parallelism stays covered per-PR by
    # deepseek_v2_lite and qwen3_30B_A3B.
    @pytest.mark.weekly
    def test_mixtral_8x7B(self):
        run_script(
            self.__class__.__name__,
            "mixtral_8x7B_v0.1",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/mixtral_8x7B_v0.1-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--moe_layer_freq",
                "1",
                "--expert_model_parallel_size",
                "8",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    # Its own architecture: rope scaling, qk_layernorm and shared-expert overlap
    # on every layer.
    @pytest.mark.weekly
    def test_llama4_17B16E(self):
        run_script(
            self.__class__.__name__,
            "llama4_17B16E",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/llama4_17B16E-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
            ],
        )

    # Secondary architecture; PP+VPP stay covered per-PR by deepseek_v3 and
    # test_interleaved_pipeline_parallelism.
    @pytest.mark.weekly
    def test_grok2(self):
        run_script(
            self.__class__.__name__,
            "grok2",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/grok2-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "2",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
                "--pipeline_model_parallel_size",
                "1",
                "--num_virtual_stages_per_pipeline_rank",
                "1",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    def test_deepseek_v3(self):
        run_script(
            self.__class__.__name__,
            "deepseek_v3",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/deepseek_v3-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--moe_layer_freq",
                "[0]*1+[1]*3",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
                "--pipeline_model_parallel_size",
                "1",
                "--num_virtual_stages_per_pipeline_rank",
                "1",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
                "--pipeline_model_parallel_layout",
                "null",
                "--recompute_layer_ids",
                "null",
                "--recompute_granularity",
                "full",
                "--recompute_method",
                "block",
                "--recompute_num_layers",
                "0",
            ],
        )

    def test_interleaved_pipeline_parallelism(self):
        run_script(
            self.__class__.__name__,
            "interleaved_pipeline_parallelism",
            exp_path="tests/trainer/test_megatron_trainer.yaml",
            env_override={
                "PRIMUS_PP": "4",
                "PRIMUS_VPP": "2",
                "PRIMUS_NUM_LAYERS": "8",
            },
            extra_args=[
                "--global_batch_size",
                "16",
                "--moe_layer_freq",
                "[0]*1+[1]*7",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
            ],
        )

    # def test_zero_bubble_pipeline_parallelism(self):
    #     run_script(
    #         self.__class__.__name__,
    #         "zero_bubble_pipeline_parallelism",
    #         exp_path="tests/trainer/test_megatron_trainer_zero_bubble.yaml",
    #         env_override={},
    #     )

    def test_turbo_grouped_gemm(self):
        run_script(
            self.__class__.__name__,
            "deepseek_v2_lite_turbo_grouped_gemm",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/deepseek_v2_lite-BF16-pretrain.yaml",
            # Autotune is a performance knob, not what this 3-iteration test checks. With FlyDSL
            # >= 0.5 Turbo's autotune race re-traces every timed launch, which takes the FP8 case
            # far past the test timeout, so keep it off (Primus's own default).
            env_override={
                "PRIMUS_TURBO_AUTO_TUNE": "0",
            },
            extra_args=[
                "--num_layers",
                "4",
                "--moe_layer_freq",
                "[0]*1+[1]*3",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
                "--use_turbo_grouped_gemm",
                "1",
                # use_turbo_grouped_gemm is incompatible with moe_use_legacy_grouped_gemm,
                # so keep the legacy path off even if the config default changes.
                "--moe_use_legacy_grouped_gemm",
                "0",
            ],
        )

    def test_turbo_fp8_grouped_gemm(self):
        run_script(
            self.__class__.__name__,
            "deepseek_v2_lite_turbo_fp8_grouped_gemm",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/deepseek_v2_lite-FP8-pretrain.yaml",
            # Autotune is a performance knob, not what this 3-iteration test checks. With FlyDSL
            # >= 0.5 Turbo's autotune race re-traces every timed launch, which takes the FP8 case
            # far past the test timeout, so keep it off (Primus's own default).
            env_override={
                "PRIMUS_TURBO_AUTO_TUNE": "0",
            },
            extra_args=[
                "--num_layers",
                "4",
                "--moe_layer_freq",
                "[0]*1+[1]*3",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--expert_model_parallel_size",
                "8",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
                "--use_turbo_grouped_gemm",
                "1",
                "--fp8",
                "e4m3",
                "--fp8_recipe",
                "tensorwise",
            ],
        )

    def test_turbo_deepep(self):
        stdout, _ = run_script(
            self.__class__.__name__,
            "turbo_deepep",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/deepseek_v2_lite-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--moe_layer_freq",
                "1",
                "--expert_model_parallel_size",
                "8",
                "--use_turbo_deepep",
                "1",
                "--enable_primus_turbo",
                "1",
                "--moe_router_dtype",
                "fp32",
                "--moe_shared_expert_overlap",
                "0",
                "--moe_use_legacy_grouped_gemm",
                "0",
                # Sync-Free MoE stage 3 requires PrimusTurboGroupedLinear.
                "--use_turbo_grouped_gemm",
                "1",
                "--turbo_sync_free_moe_stage",
                "3",
                "--use_turbo_attention",
                "0",
                "--num_workers",
                "4",
                "--dataloader_mp_context",
                "forkserver",
            ],
        )
        # check dataloader_mp_context patch log
        Dataloader_mp_context_patch_log = "Setting DataLoader multiprocessing_context='forkserver'"
        assert (
            Dataloader_mp_context_patch_log in stdout
        ), "Expected dataloader_mp_context patch log not found in stdout"

    # A fused-op combination on top of llama3_8B, which stays covered per-PR.
    @pytest.mark.weekly
    def test_sdma_allgather_fused_residual_norm(self):
        # Neither patch runs in any other case here: SDMA param all-gather
        # only activates with ENABLE_SDMA_ALLGATHER=1 (env var, not a --arg) +
        # a distributed optimizer; fused residual+RMSNorm needs
        # use_turbo_rms_norm=1 + PRIMUS_FUSED_RESIDUAL_NORM_V2=1. Confirmed via
        # coverage instrumentation that both patches install and execute.
        run_script(
            self.__class__.__name__,
            "sdma_allgather_fused_residual_norm",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/llama3_8B-BF16-pretrain.yaml",
            env_override={
                "ENABLE_SDMA_ALLGATHER": "1",
                "PRIMUS_FUSED_RESIDUAL_NORM_V2": "1",
            },
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--enable_primus_turbo",
                "1",
                "--use_turbo_attention",
                "1",
                "--use_turbo_rms_norm",
                "1",
                "--use_distributed_optimizer",
                "1",
                "--overlap_param_gather",
                "1",
            ],
        )

    def test_mamba_370M(self):
        # Default `auto` attention backend exercises attention_backend_patches:
        # megatron-core's probe must respect the image's baked NVTE_FLASH_ATTN=0.
        run_script(
            self.__class__.__name__,
            "mamba_370M",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/mamba_370M-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "2",
                "--global_batch_size",
                "16",
            ],
        )

    def test_zebra_mamba_1B_hybrid(self):
        # Hybrid Mamba+MLA (HybridStack) path. num_layers=8 is the minimum that
        # keeps the default hybrid_attention_ratio=0.25 from allocating zero
        # attention layers (division by zero).
        run_script(
            self.__class__.__name__,
            "zebra_mamba_1B_hybrid",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/zebra_llama_mamba_1B_BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "8",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "2",
                "--global_batch_size",
                "16",
            ],
        )

    # Muse Spark (muse_spark): one case, the full preset cut to 4 layers and 16 experts on the
    # command line. It checks that the Muse Spark model code was built
    # (the markers below). The parallel layout (TP / PP / EP, batch sizes) is pinned on the
    # command line, so a change of the example's parallel defaults does not change what a
    # case runs; recompute is switched off (--recompute_granularity null), so the example's
    # recompute_method / recompute_num_layers have no effect. CPU coverage of the model
    # code, patches and converter: tests/unit_tests/backends/megatron/muse_spark/.
    _MUSE_SPARK_MARKERS = (
        "Loaded Primus model_provider + builder for model_type 'muse_spark'",
        "[Patch:megatron.args.muse_spark_layer_patterns]",
        # logged by the built MuseSparkModel: the decoder layer, attention, gated residual,
        # MoE layer, router and experts are the Muse Spark classes (not stock GPT layers)
        "layer=MuseSparkTransformerLayer attention=MuseSparkSelfAttention "
        "residual=MuseSparkGatedResidual mlp=MuseSparkMoELayer router=MuseSparkTopKRouter "
        "experts=MuseSpark",
    )

    _MUSE_SPARK_TRAIN_ITERS = 3  # with --log_interval 1: one loss line each

    def _muse_spark(self, tag, exp_path, extra=None, ep=1, markers=()):
        out, _ = run_script(
            self.__class__.__name__,
            tag,
            exp_path=exp_path,
            env_override={"PRIMUS_EP": str(ep), "PRIMUS_PP": "1"},
            extra_args=[
                "--train_iters",
                str(self._MUSE_SPARK_TRAIN_ITERS),
                "--log_interval",
                "1",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--tensor_model_parallel_size",
                "1",
                "--pipeline_model_parallel_size",
                "1",
                "--num_virtual_stages_per_pipeline_rank",
                "null",
                "--expert_model_parallel_size",
                str(ep),
                "--recompute_granularity",
                "null",
                *(extra or []),
            ],
        )
        for marker in (*self._MUSE_SPARK_MARKERS, *markers):
            assert marker in out, f"[{tag}] Muse Spark marker {marker!r} not in the training log"
        # \S+ also takes "nan" / "inf" (float() parses them), so a non-finite loss fails below
        losses = [float(v) for v in re.findall(r"lm loss: (\S+?)(?=\s|\||$)", out)]
        assert (
            len(losses) == self._MUSE_SPARK_TRAIN_ITERS
        ), f"[{tag}] expected one 'lm loss' per iteration: {losses}"
        assert all(math.isfinite(v) and 0.0 < v < 30.0 for v in losses), f"[{tag}] bad lm loss {losses}"
        norms = [float(v) for v in re.findall(r"grad norm: (\S+?)(?=\s|\||$)", out)]
        assert len(norms) == self._MUSE_SPARK_TRAIN_ITERS and all(
            math.isfinite(v) and v > 0.0 for v in norms
        ), f"[{tag}] bad grad norm (non-finite, or 0: no gradient flows) {norms}"

    @pytest.mark.weekly
    def test_muse_Spark_Open_816B_A42B(self):
        # Weekly burn-in (tests/README.md): promote to the per-PR tier by deleting the marker
        # once a weekend run shows it green. The full-model example (62 layers, 256
        # experts, >= 16 nodes) cut on the command line to 4 layers and 16 experts so EP 8
        # fits one node; the full depth is covered by the multi-node run, not by CI.
        self._muse_spark(
            f"muse_Spark_Open_816B_A42B_{GPU_PLATFORM.lower()}",
            f"examples/megatron/configs/{GPU_PLATFORM}/muse_Spark_Open_816B_A42B-BF16-pretrain.yaml",
            [
                "--num_layers",
                "4",
                "--seq_length",
                "1024",
                "--max_position_embeddings",
                "1024",
                "--num_experts",
                "16",
                "--moe_router_topk",
                "4",
                # a 512-key window (HF count) shorter than the 1024-token sequence, so the
                # sliding-window mask takes effect; the config passes 511 to TE (checked below)
                "--window_size",
                "(512,0)",
            ],
            ep=8,
            # the example enables Primus-Turbo grouped GEMM: the experts must be the Turbo
            # class (the generic marker above only proves a Muse Spark experts class)
            markers=("window=(511, 0)", "experts=MuseSparkTurboGroupedMLP"),
        )

    def test_zaya1_8B_bf16(self):
        # Own architecture: alternating CCA and a nonlinear MoE router.
        # The tag includes the platform so the MI300X and MI355X logs stay
        # distinct. Depth is cut to 4 stages. The recipe trains on mock data,
        # so CI does not need /data/zaya1. The full 80-stage BF16 run is in
        # docs/04-technical-guides/zaya1/validation.md.
        run_script(
            self.__class__.__name__,
            f"zaya1_8b_{GPU_PLATFORM.lower()}_bf16",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/zaya1_8B-BF16-pretrain.yaml",
            env_override={"GPUS_PER_NODE": "1"},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "1",
            ],
        )

    def test_zaya1_8B_fp8(self):
        # Same shrink as the BF16 test. The recipe sets fp8: hybrid with
        # tensorwise scaling, so step 1 runs FP8 without an amax history.
        # CCA and expert GEMMs are Transformer Engine linears; the router stays
        # BF16. Hidden size stays 2048 so every FP8 GEMM is a multiple of 16.
        run_script(
            self.__class__.__name__,
            f"zaya1_8b_{GPU_PLATFORM.lower()}_fp8",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/zaya1_8B-FP8-pretrain.yaml",
            env_override={"GPUS_PER_NODE": "1"},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "1",
            ],
        )

    def test_mamba_130M_bridge_pretrain(self):
        # Only E2E covering the megatron_bridge backend (mamba/zebra above use
        # the megatron backend). extra_args pin a tiny shape so the test doesn't
        # depend on the example yaml's sizes. Don't override seq_length: the
        # recipe feeds it to both model and dataset but a CLI override reaches
        # only the dataset, and Bridge asserts the two match.
        run_script(
            self.__class__.__name__,
            "mamba_130M_bridge_pretrain",
            exp_path=f"examples/megatron_bridge/configs/{GPU_PLATFORM}/mamba_130M_pretrain.yaml",
            env_override={},
            extra_args=[
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
            ],
        )

    def test_qwen2_sft_lora(self):
        # Only E2E covering the "posttrain" suite (MegatronSFTTrainer) and
        # peft/*.py; LoRA is enabled in test_megatron_trainer_sft_lora.yaml.
        # The posttrain hook HF->Megatron-converts `hf_path` into the base
        # checkpoint when pretrained_checkpoint/load are unset, so this uses a
        # tiny generated stand-in, not real Qwen2.5-7B weights.
        run_posttrain_script(
            self.__class__.__name__,
            "qwen2_sft_lora",
            exp_path="tests/trainer/test_megatron_trainer_sft_lora.yaml",
            env_override={"PRIMUS_TINY_QWEN2_PATH": tiny_qwen2_hf_dir()},
            # head_dim (2) is below the image's fused-attention CK kernel minimum,
            # so pin the unfused path; attention_backend_patches forces it over
            # the image's baked NVTE_FUSED_ATTN=1.
            extra_args=["--attention_backend", "unfused"],
        )

    # UEP variant; the deepep path stays covered per-PR by test_turbo_deepep.
    @pytest.mark.weekly
    def test_deepseekv2_lite_uep(self):
        run_script(
            self.__class__.__name__,
            "deepseek_v2_lite_uep",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/deepseek_v2_lite-BF16-pretrain.yaml",
            env_override={"USING_UEP": "1", "REBUILD_UEP": "1"},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--moe_layer_freq",
                "1",
                "--expert_model_parallel_size",
                "8",
                "--use_turbo_deepep",
                "1",
                "--enable_primus_turbo",
                "1",
                "--moe_router_dtype",
                "fp32",
                "--moe_shared_expert_overlap",
                "0",
                "--moe_use_legacy_grouped_gemm",
                "0",
                "--turbo_sync_free_moe_stage",
                "3",
            ],
        )

    def _run_deepseek_v2_lite_zbv_fp8_case(
        self,
        tag: str,
        extra_args: list[str] = None,
    ):
        base_env = {
            "BACKEND": "megatron",
        }
        base_extra_args = [
            "--num_layers",
            "8",
            "--moe_layer_freq",
            "[0]*1+[1]*7",
            "--global_batch_size",
            "16",
            "--pipeline_model_parallel_size",
            "4",
            "--num_virtual_stages_per_pipeline_rank",
            "2",
            "--expert_model_parallel_size",
            "2",
            "--pp_algorithm",
            "zbv-formatted",
            "--fp8",
            "hybrid",
            "--fp8_recipe",
            "delayed",
            "--enable_primus_turbo",
            "1",
            "--use_turbo_attention",
            "0",
            "--use_turbo_grouped_gemm",
            "0",
            "--use_turbo_gemm",
            "0",
            "--moe_use_legacy_grouped_gemm",
            "0",
        ]
        stdout, _ = run_script(
            self.__class__.__name__,
            tag,
            exp_path="tests/trainer/test_megatron_trainer_zbv_fp8.yaml",
            env_override=base_env,
            extra_args=base_extra_args + (extra_args or []),
        )
        self.assertIn("Training completed.", stdout)
        return stdout

    # The three zbv cases below differ only in wgrad-split backend (TE / turbo /
    # legacy grouped GEMM), and at 8 layers with PP=4 VPP=2 each costs more than
    # the 4-layer cases above.
    @pytest.mark.weekly
    def test_deepseek_v2_lite_te_fp8_zbv_formatted(self):
        stdout = self._run_deepseek_v2_lite_zbv_fp8_case(
            "deepseek_v2_lite_te_fp8_zbv_formatted",
            extra_args=[
                "--enable_primus_turbo",
                "0",
            ],
        )
        self.assertIn("[Patch:megatron.pp.te_wgrad_split]", stdout)
        self.assertNotIn("[Patch:megatron.pp.legacy_grouped_mlp_wgrad_split]", stdout)

    @pytest.mark.weekly
    def test_deepseek_v2_lite_turbo_bf16_zbv_formatted(self):
        stdout = self._run_deepseek_v2_lite_zbv_fp8_case(
            "deepseek_v2_lite_turbo_fp8_zbv_formatted",
            extra_args=[
                "--fp8",
                "false",
                "--use_turbo_attention",
                "1",
                "--use_turbo_grouped_gemm",
                "1",
                "--use_turbo_gemm",
                "1",
            ],
        )
        self.assertNotIn("[Patch:megatron.pp.legacy_grouped_mlp_wgrad_split]", stdout)

    @pytest.mark.weekly
    def test_deepseek_v2_lite_bf16_lagacy_gg_zbv_formatted(self):
        stdout = self._run_deepseek_v2_lite_zbv_fp8_case(
            "deepseek_v2_lite_bf16_lagacy_gg_zbv_formatted",
            extra_args=[
                "--enable_primus_turbo",
                "0",
                "--fp8",
                "false",
                "--moe_use_legacy_grouped_gemm",
                "1",
            ],
        )
        self.assertIn("[Patch:megatron.pp.legacy_grouped_mlp_wgrad_split]", stdout)

    @pytest.mark.weekly
    def test_mistral_Large_4_1T_A52B(self):
        # runs on the platform tests.utils.detect_gpu_platform maps ("gfx942": "MI300X", "gfx950": "MI355X");
        # the experiment config exists for each (and for MI325X)
        # 4 layers with every per-layer kind of the release: layer 1 reuses layer 0's DSA top-k
        # ("shared"), layer 3 (NoPE) reuses layer 1's latent KV, layers 1 and 3 are NoPE; seq 4096 >
        # index_topk 2048 takes the sparse DSA path. TP2 + SP and EP4 with Primus-Turbo DeepEP on one
        # node (at the released width a PP stage holding the 204800-row head does not fit next to
        # it; the PP latent carrier is covered by the unit tests).
        # Full recompute (block) runs the backward recompute of the shared-indexer chunks on the
        # sparse path. Weekly (the burn-in tier of new
        # trainer cases, tests/README.md).
        stdout, _ = run_script(
            self.__class__.__name__,
            "mistral_Large_4_1T_A52B",
            exp_path=f"examples/megatron/configs/{GPU_PLATFORM}/mistral_Large_4_1T_A52B-BF16-pretrain.yaml",
            env_override={},
            extra_args=[
                "--num_layers",
                "4",
                "--train_iters",
                "3",
                "--micro_batch_size",
                "1",
                "--global_batch_size",
                "8",
                "--seq_length",
                "4096",
                "--tensor_model_parallel_size",
                "2",
                "--sequence_parallel",
                "true",
                "--pipeline_model_parallel_size",
                "1",
                "--expert_model_parallel_size",
                "4",
                "--no_rope_layers",
                "[1,0,1,0]",
                "--indexer_types",
                "['full','shared','full','full']",
                "--kv_source_layers",
                "[0,1,2,1]",
                "--index_topk",
                "2048",
                "--enable_primus_turbo",
                "true",
                "--use_turbo_deepep",
                "true",
                "--recompute_granularity",
                "full",
                "--recompute_method",
                "block",
                "--recompute_num_layers",
                "4",
                # mock data, no checkpoint: the frozen indexer is random (code-path test)
                "--allow_untrained_indexer",
                "true",
                # one log line per iteration: the loss check below sees every iteration
                "--log_interval",
                "1",
            ],
        )
        # every iteration trained with a finite loss
        # any token after "lm loss:" (NAN / INF included, which float() parses), not only numbers
        losses = [float(x) for x in re.findall(r"lm loss: ([0-9A-Za-z.+-]+)", stdout)]
        # exactly one per iteration (train_iters 3, log_interval 1); a random-init model starts near
        # ln(204800) = 12.2 (13.4 measured with the softcap): bounded by (0, 30)
        self.assertEqual(len(losses), 3, losses)
        self.assertTrue(all(math.isfinite(x) and 0.0 < x < 30.0 for x in losses), losses)
        # gradient flows: a finite, non-zero grad norm every iteration
        norms = [float(v) for v in re.findall(r"grad norm: (\S+?)(?=\s|\||$)", stdout)]
        self.assertEqual(len(norms), 3, norms)
        self.assertTrue(all(math.isfinite(v) and v > 0.0 for v in norms), norms)
        # the per-layer kinds the model was built with (each list on its own)
        self.assertIn("[Patch:megatron.mistral_large4.moe_layer_freq] -moe_layer_freq:[0, 1, 1, 1]", stdout)
        for part in (
            "no_rope_layers=[1, 0, 1, 0]",
            "indexer_types=['full', 'shared', 'full', 'full']",
            "kv_source_layers=[0, 1, 2, 1]",
        ):
            self.assertIn(part, stdout)
        # the sparse DSA path ran (logged by the decoder block at its first sparse forward)
        self.assertIn("[Mistral-Large-4] DSA sparse attention: sequence 4096 > index_topk 2048", stdout)
        # Primus-Turbo DeepEP was the token dispatcher the MoE layers used (logged by the builder
        # from the built layers' token_dispatcher)
        self.assertIn(
            "[Primus:Mistral-Large-4] MoE token dispatcher: PrimusTurboDeepEPTokenDispatcher", stdout
        )


@pytest.mark.weekly
class TestMegatronTrainerDeterministic(PrimusUT):
    """Bitwise reproducibility, weekend-only.

    Every case here runs the same config twice and compares the losses as
    strings, so each one costs two full training launches. Determinism breaks
    from the kernel/collective stack rather than from a typical PR, so the pair
    is not worth ~4 launches on the per-PR path.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def extract_loss_from_log(self, log):
        LOSS_PATTERN = r"lm loss: (\d+.\d+E\+\d+)"

        loss = re.findall(LOSS_PATTERN, log)

        return loss

    def check_numerical_reproducility(self, log, log_ref):
        loss = self.extract_loss_from_log(log)
        loss_ref = self.extract_loss_from_log(log_ref)

        is_reproducility = True
        # compare as str, need bitwise equal.
        for i in range(0, len(loss)):
            if loss[i] != loss_ref[i]:
                is_reproducility = False
                break

        return is_reproducility

    def test_llama3_8B(self):
        env_override = {
            "BACKEND": "megatron",
            "PRIMUS_MODEL": "llama3_8B",
            "PRIMUS_GLOBAL_BATCH_SIZE": "8",
            "PRIMUS_NUM_LAYERS": "4",
            # deterministic vars
            "PRIMUS_DETERMINISTIC": "1",
            "NCCL_ALGO": "Ring",
            "TORCH_COMPILE_DISABLE": "1",
            "ROCBLAS_DEFAULT_ATOMICS_MODE": "0",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        }
        stdout, _ = run_script(
            self.__class__.__name__,
            "llama3_8B",
            exp_path="tests/trainer/test_megatron_trainer_deterministic.yaml",
            env_override=env_override,
        )

        stdout_ref, _ = run_script(
            self.__class__.__name__,
            "llama3_8B_ref",
            exp_path="tests/trainer/test_megatron_trainer_deterministic.yaml",
            env_override=env_override,
        )

        assert self.check_numerical_reproducility(stdout, stdout_ref)

    def test_deepseek_v2_lite(self):
        env_override = {
            "BACKEND": "megatron",
            "PRIMUS_MODEL": "deepseek_v2_lite",
            "PRIMUS_GLOBAL_BATCH_SIZE": "8",
            "PRIMUS_MOE_LAYER_FREQ": "[0]*1+[1]*3",
            "PRIMUS_EP": "8",
            "PRIMUS_NUM_LAYERS": "4",
            # deterministic vars
            "PRIMUS_DETERMINISTIC": "1",
            "NCCL_ALGO": "Ring",
            "TORCH_COMPILE_DISABLE": "1",
            "ROCBLAS_DEFAULT_ATOMICS_MODE": "0",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        }
        stdout, _ = run_script(
            self.__class__.__name__,
            "deepseek_v2_lite",
            exp_path="tests/trainer/test_megatron_trainer_deterministic.yaml",
            env_override=env_override,
        )

        stdout_ref, _ = run_script(
            self.__class__.__name__,
            "deepseek_v2_lite_ref",
            exp_path="tests/trainer/test_megatron_trainer_deterministic.yaml",
            env_override=env_override,
        )

        assert self.check_numerical_reproducility(stdout, stdout_ref)


class TestProjectionSimulate(PrimusUT):
    """Projection is an offline planner that training E2E never runs, so it gets no
    E2E coverage otherwise. Two paths are exercised so the coverage .pth records them:

    - simulate (no GPU): origami/SDPA backends, multinode scaling, CLI orchestration.
      A dense + a MoE config; the MoE one adds the expert-parallel / All-to-All /
      router / grouped-GEMM branches the dense config never reaches.
    - benchmark (real GPU layer): _run_layer_benchmark / benchmark_layer /
      memory_capture paths that simulate cannot reach, launched via primus-cli so
      torchrun sets up the distributed env the real layer bench requires.

    Projection auto-limits the stack to 1-2 layers, so all cases are quick."""

    _DENSE = "llama3.1_8B-BF16-pretrain.yaml"
    _MOE = "mixtral_8x7B_v0.1-BF16-pretrain.yaml"
    _BENCH = "qwen2.5_7B-BF16-pretrain.yaml"

    def _check(self, result) -> str:
        # returncode is the robust E2E-smoke contract: projection raises on any
        # real error (bad config/arch, missing data, gated model, ...) which the
        # CLI turns into a non-zero exit. We deliberately do NOT assert on result
        # text -- the result-line wording differs per path (simulate/benchmark,
        # dense/MoE/PP) and is brittle to reword.
        self.assertEqual(result.returncode, 0, msg=(result.stdout[-1500:] + result.stderr[-1500:]))
        return result.stdout

    def _run_simulate(self, suite: str, mode_flag: str, model: str, extra: list | None = None) -> str:
        config = f"examples/megatron/configs/{GPU_PLATFORM}/{model}"
        cmd = [
            sys.executable,
            "-m",
            "primus.cli.main",
            "projection",
            suite,
            "--config",
            config,
            mode_flag,
            "simulate",
            "--gpu-arch",
            GPU_PLATFORM.lower(),
            "--target-nodes",
            "4",
            *(extra or []),
        ]
        return self._check(subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy()))

    def _run_benchmark(self, suite: str, mode_flag: str) -> str:
        # Real GPU layer bench needs torchrun's distributed env -> go through
        # the primus-cli launcher (a plain subprocess won't set NNODES/NODE_RANK).
        config = f"examples/megatron/configs/{GPU_PLATFORM}/{self._BENCH}"
        cmd = [
            "bash",
            "./runner/primus-cli",
            "direct",
            "--",
            "projection",
            suite,
            "--config",
            config,
            mode_flag,
            "benchmark",
            "--benchmark-gpus",
            "8",
            "--target-nodes",
            "2",
        ]
        env = isolated_torchrun_env()
        return self._check(subprocess.run(cmd, capture_output=True, text=True, env=env))

    def _require_origami(self):
        # Performance simulate goes through the GEMM simulation backend, which
        # defaults to origami -- an optional dependency that the image may not
        # ship (factory.get_gemm_simulation_backend raises if it is missing).
        import importlib.util

        if importlib.util.find_spec("origami") is None:
            self.skipTest("projection performance simulate needs the 'origami' package")

    def test_performance_simulate_dense(self):
        self._require_origami()
        self._run_simulate("performance", "--profiling-mode", self._DENSE)

    def test_memory_simulate_dense(self):
        self._run_simulate("memory", "--memory-mode", self._DENSE)

    def test_performance_simulate_moe(self):
        self._require_origami()
        # --target-ep-size drives the expert-parallel projection path.
        self._run_simulate("performance", "--profiling-mode", self._MOE, extra=["--target-ep-size", "8"])

    def test_memory_simulate_moe(self):
        self._run_simulate("memory", "--memory-mode", self._MOE)

    def test_performance_simulate_pp(self):
        self._require_origami()
        # PP>1 is the only thing that runs the pipeline-scheduler simulator
        # (simulator.py); the PP=1 configs all skip pipeline simulation.
        self._run_simulate(
            "performance", "--profiling-mode", self._DENSE, extra=["--pipeline_model_parallel_size", "4"]
        )

    def _require_2_gpus(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("projection benchmark needs >=2 GPUs")

    def test_performance_benchmark(self):
        # Real GPU layer bench: covers _run_layer_benchmark / benchmark_layer /
        # utils.benchmark_layer that simulate can't reach.
        self._require_2_gpus()
        self._run_benchmark("performance", "--profiling-mode")

    def test_memory_benchmark(self):
        # Real GPU memory capture: covers memory_projection/benchmark.py +
        # memory_capture.py (HBM peak hooks) that simulate can't reach.
        self._require_2_gpus()
        self._run_benchmark("memory", "--memory-mode")


if __name__ == "__main__":
    unittest.main(buffer=False)
