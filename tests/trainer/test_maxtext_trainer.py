###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os

import pytest
from absl.testing import absltest

from primus.core.backend.env_registry import ARCH_GFX950, detect_gpu_arch
from tests.utils import PrimusUT, run_training_script

SKIP_TEST = os.getenv("JAX_SKIP_UT", "0") == "1"


def recipe(name: str) -> str:
    """The MaxText recipe `name` for this GPU: MI355X's on gfx950, MI300X's on any other."""
    device = "MI355X" if detect_gpu_arch() == ARCH_GFX950 else "MI300X"
    path = f"examples/maxtext/configs/{device}/{name}"
    if not os.path.exists(path):
        pytest.skip(f"{device} has no MaxText recipe {name}")
    return path


def fp8_quantization() -> str:
    """MaxText's FP8 mode for this GPU: OCP FP8 on gfx950, NANOO FP8 (the fnuz formats) on gfx942."""
    return "fp8" if detect_gpu_arch() == ARCH_GFX950 else "nanoo_fp8"


def run_script(
    ut_name: str,
    tag: str,
    exp_path: str,
    env_override: dict = None,
    extra_args: list[str] = None,
):
    shell_entry = "runner/primus-cli"
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    env["BACKEND"] = "MaxText"
    env["EXP"] = exp_path

    ut_log_path = os.environ.get("UT_LOG_PATH", "ut_out")
    train_log_path = os.path.join(ut_log_path, f"log.test_maxtext_trainer-{tag}.txt")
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


class TestMaxTextTrainer(PrimusUT):
    def test_llama3_8B_BF16(self):
        run_script(
            self.__class__.__name__,
            "llama3_8B-BF16",
            exp_path=recipe("llama3_8B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    def test_llama3_8B_FP8(self):
        run_script(
            self.__class__.__name__,
            "llama3_8B-FP8",
            exp_path=recipe("llama3_8B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama3_70B_BF16(self):
        run_script(
            self.__class__.__name__,
            "llama3_70B-BF16",
            exp_path=recipe("llama3_70B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama3_70B_FP8(self):
        run_script(
            self.__class__.__name__,
            "llama3_70B-FP8",
            exp_path=recipe("llama3_70B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama3_3_70B_BF16(self):
        run_script(
            self.__class__.__name__,
            "llama3_3_70B-BF16",
            exp_path=recipe("llama3.3_70B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama3_3_70B_FP8(self):
        run_script(
            self.__class__.__name__,
            "llama3_3_70B-FP8",
            exp_path=recipe("llama3.3_70B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama2_7B_BF16(self):
        run_script(
            self.__class__.__name__,
            "llama2_7B-BF16",
            exp_path=recipe("llama2_7B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama2_7B_FP8(self):
        run_script(
            self.__class__.__name__,
            "llama2_7B-FP8",
            exp_path=recipe("llama2_7B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama2_70B_BF16(self):
        run_script(
            self.__class__.__name__,
            "llama2_70B-BF16",
            exp_path=recipe("llama2_70B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_llama2_70B_FP8(self):
        run_script(
            self.__class__.__name__,
            "llama2_70B-FP8",
            exp_path=recipe("llama2_70B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_mixtral_8x7B_BF16(self):
        run_script(
            self.__class__.__name__,
            "mixtral_8x7B-BF16",
            exp_path=recipe("mixtral_8x7B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_mixtral_8x7B_FP8(self):
        run_script(
            self.__class__.__name__,
            "mixtral_8x7B-FP8",
            exp_path=recipe("mixtral_8x7B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_grok1_BF16(self):
        run_script(
            self.__class__.__name__,
            "grok1-BF16",
            exp_path=recipe("grok1-nanoo_fp8-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_grok1_FP8(self):
        run_script(
            self.__class__.__name__,
            "grok1-FP8",
            exp_path=recipe("grok1-nanoo_fp8-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_dpsk_v2_16B_BF16(self):
        run_script(
            self.__class__.__name__,
            "dpsk_v2_16B-BF16",
            exp_path=recipe("deepseek_v2_16B-bf16-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
            ],
        )

    @pytest.mark.skipif(SKIP_TEST, reason="JAX_SKIP_UT=1, skipping")
    def test_dpsk_v2_16B_FP8(self):
        run_script(
            self.__class__.__name__,
            "dpsk_v2_16B-FP8",
            # The dropless default (Primus-Turbo grouped GEMM) does not combine with MaxText quantization.
            exp_path=recipe("deepseek_v2_16B-bf16-token_dropping-pretrain.yaml"),
            extra_args=[
                "--override_model.base_num_decoder_layers",
                "4",
                "--steps",
                "3",
                "--quantization",
                fp8_quantization(),
            ],
        )


if __name__ == "__main__":
    absltest.main()
