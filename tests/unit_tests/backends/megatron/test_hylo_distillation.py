###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from primus.backends.megatron.training import hylo_distillation
from primus.backends.megatron.training.hylo_distillation import (
    HyLoRuntime,
    create_sft_forward_step,
    enhanced_ild_loss,
    masked_chunked_kl,
    set_teacher_yarn,
    sft_real_tokens,
    validate_hylo_args,
)
from primus.core.config.primus_config import load_primus_config
from primus.core.utils import file_utils

ROOT = Path(__file__).resolve().parents[4]


def test_enhanced_ild_matches_hylo_equation():
    teacher_hidden = [torch.zeros(2, 3, 4), torch.ones(2, 3, 4)]
    student_hidden = [torch.ones(2, 3, 4), torch.full((2, 3, 4), 3.0)]
    teacher_mixer = [torch.full((2, 3, 4), 2.0), torch.full((2, 3, 4), 4.0)]
    student_mixer = [torch.full((2, 3, 4), 5.0), torch.full((2, 3, 4), 8.0)]
    loss, parts = enhanced_ild_loss(student_hidden, teacher_hidden, student_mixer, teacher_mixer)
    expected_hidden = sum(
        torch.norm(s - t, p=2, dim=-1).mean() for s, t in zip(student_hidden, teacher_hidden)
    )
    expected_mixer = sum(torch.norm(s - t, p=2, dim=-1).mean() for s, t in zip(student_mixer, teacher_mixer))
    assert torch.equal(loss, expected_hidden + expected_mixer)
    assert torch.equal(parts["hylo hidden ild"], expected_hidden)
    assert torch.equal(parts["hylo mixer ild"], expected_mixer)


def _ild_inputs(dtype=torch.float32):
    gen = torch.Generator().manual_seed(0)
    shape = (5, 2, 3)  # sequence, batch, hidden, as Megatron lays out activations
    return [[torch.randn(shape, generator=gen).to(dtype) for _ in range(2)] for _ in range(4)]


def test_enhanced_ild_without_a_mask_is_the_mean_over_every_position():
    # The packed path passes no mask; its loss must stay the plain per-token mean.
    for dtype in (torch.float32, torch.bfloat16):
        sh, th, sm, tm = _ild_inputs(dtype)
        loss, _ = enhanced_ild_loss(sh, th, sm, tm)
        expected = sum(torch.norm(s - t, p=2, dim=-1).mean() for s, t in zip(sh, th)) + sum(
            torch.norm(s - t, p=2, dim=-1).mean() for s, t in zip(sm, tm)
        )
        assert torch.equal(loss, expected)
        all_real, _ = enhanced_ild_loss(sh, th, sm, tm, token_mask=torch.ones(5, 2, dtype=torch.bool))
        torch.testing.assert_close(all_real, loss)


def test_enhanced_ild_with_a_mask_averages_over_real_tokens_only():
    sh, th, sm, tm = _ild_inputs()
    real = torch.ones(5, 2, dtype=torch.bool)
    real[3:, 1] = False  # the second sample ends after three tokens
    padded = [[t.clone() for t in group] for group in (sh, th, sm, tm)]
    for t in padded[0] + padded[2]:
        t[3:, 1] = 1e4  # padding values must not matter
    loss, parts = enhanced_ild_loss(*padded, token_mask=real)

    def masked(students, teachers):
        return sum(torch.norm(s - t, p=2, dim=-1)[real].mean() for s, t in zip(students, teachers))

    torch.testing.assert_close(parts["hylo hidden ild"], masked(sh, th))
    torch.testing.assert_close(parts["hylo mixer ild"], masked(sm, tm))
    torch.testing.assert_close(loss, masked(sh, th) + masked(sm, tm))


def test_enhanced_ild_rejects_a_mask_of_another_shape():
    sh, th, sm, tm = _ild_inputs()
    with pytest.raises(ValueError, match="token_mask"):
        enhanced_ild_loss(sh, th, sm, tm, token_mask=torch.ones(2, 5))


def test_sft_real_tokens_keep_the_prompt_and_template_and_drop_the_padding():
    # Pad id 0. Label-space masks: a supervised target is the input one position later.
    tokens = torch.tensor([[5, 6, 7, 8, 0, 0], [5, 6, 7, 8, 9, 0], [5, 6, 0, 0, 0, 0]])
    loss_mask = torch.tensor(
        [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    )
    # The second sample ends in unsupervised template text; the third in a supervised EOS that is
    # the pad id.
    expected = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    assert torch.equal(sft_real_tokens(tokens, loss_mask, pad_id=0), expected.t())


@pytest.mark.parametrize("formatter", ["alpaca", "openai"])
@pytest.mark.parametrize("pad", [10001, 10000], ids=["pad", "pad-is-eos"])
def test_sft_real_tokens_are_the_tokenized_sample_without_its_padding(formatter, pad):
    from primus.backends.megatron.sft.formatters import create_formatter
    from primus.backends.megatron.sft.preprocessing import (
        normalize_sft_sample,
        tokenize_formatted_sft_sample,
    )

    class Tokenizer:
        eos = 10000

        def __init__(self, pad):
            self.pad = pad

        def tokenize(self, text):
            return text.split()

        def convert_tokens_to_ids(self, tokens):
            return [hash(token) % 10000 for token in tokens]

    sample = create_formatter(formatter).format_sample(
        normalize_sft_sample({"instruction": "What is SFT?", "response": "SFT is supervised fine-tuning."})
    )
    distinct_pad_ids, _labels, _mask = tokenize_formatted_sft_sample(
        sample, Tokenizer(10001), max_seq_length=64
    )
    length = int((distinct_pad_ids != 10001).sum())
    input_ids, _labels, loss_mask = tokenize_formatted_sft_sample(sample, Tokenizer(pad), max_seq_length=64)
    real = sft_real_tokens(input_ids.unsqueeze(0), loss_mask.float().unsqueeze(0), pad_id=pad).t()[0]
    assert 0 < length < 64
    assert torch.equal(real, torch.arange(64) < length)


def test_masked_chunked_kl_matches_dense_reference_and_has_grad():
    generator = torch.Generator().manual_seed(7)
    student = torch.randn(2, 5, 11, generator=generator, requires_grad=True)
    teacher = torch.randn(2, 5, 11, generator=generator)
    mask = torch.tensor([[1, 1, 0, 1, 0], [0, 1, 1, 1, 1]], dtype=torch.float32)
    actual, count = masked_chunked_kl(student, teacher, mask, chunk_size=3)
    per_token = F.kl_div(
        F.log_softmax(student.float(), dim=-1),
        F.softmax(teacher.float(), dim=-1),
        reduction="none",
    ).sum(dim=-1)
    expected = (per_token * mask).sum()
    torch.testing.assert_close(actual, expected)
    assert count.item() == int(mask.sum())
    actual.backward()
    assert student.grad is not None
    assert torch.count_nonzero(student.grad[mask == 0]) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or hylo_distillation._fla_kl_kernel() is None,
    reason="the fused KL needs a GPU and flash-linear-attention",
)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_masked_fused_kl_matches_the_chunked_reference(masked, dtype):
    generator = torch.Generator().manual_seed(3)
    student = (4 * torch.randn(2, 7, 1000, generator=generator)).to("cuda", dtype).requires_grad_()
    teacher = (4 * torch.randn(2, 7, 1000, generator=generator)).to("cuda", dtype)
    mask = (torch.rand(2, 7, generator=generator) > 0.3).float().cuda() if masked else torch.ones(2, 7).cuda()
    # The reference upcasts like Float16Module and returns the gradient in the logits' dtype.
    expected, expected_count = masked_chunked_kl(student, teacher, mask, chunk_size=4)
    (expected_grad,) = torch.autograd.grad(3 * expected, student)
    actual, count = hylo_distillation.masked_fused_kl(student, teacher, mask)
    (3 * actual).backward()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    grad_tol = dict(rtol=1e-5, atol=1e-6) if dtype == torch.float32 else dict(rtol=1.6e-2, atol=1e-5)
    torch.testing.assert_close(student.grad, expected_grad, **grad_tol)
    assert student.grad.dtype == dtype
    assert count.item() == expected_count.item()


@pytest.mark.skipif(
    not torch.cuda.is_available() or hylo_distillation._fla_kl_kernel() is None,
    reason="the fused KL needs a GPU and flash-linear-attention",
)
def test_masked_fused_kl_backward_runs_once():
    # The backward scales its saved gradient in place, so nothing may differentiate through it again.
    student = torch.randn(1, 3, 64, device="cuda", requires_grad=True)
    loss, _count = hylo_distillation.masked_fused_kl(student, torch.randn(1, 3, 64, device="cuda"))
    # Only an incoming gradient that itself requires grad makes a graph through the backward.
    weight = torch.ones((), device="cuda", requires_grad=True)
    (grad,) = torch.autograd.grad(loss, student, grad_outputs=weight, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        grad.sum().backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="off GPU the fused KL is the chunked loop")
def test_masked_fused_kl_without_fla_says_how_to_fall_back(monkeypatch):
    monkeypatch.setattr(hylo_distillation, "_fla_kl_kernel", lambda: None)
    logits = torch.zeros(1, 2, 8, device="cuda")
    with pytest.raises(RuntimeError, match="hylo_kl_impl: chunked"):
        hylo_distillation.masked_fused_kl(logits, logits)


def _megatron_args(monkeypatch, **values):
    # A stub, not the real module: off GPU, importing megatron.training can raise (mamba_ssm queries
    # the device at import).
    args = Namespace(**values)
    megatron_training = ModuleType("megatron.training")
    megatron_training.get_args = lambda: args
    monkeypatch.setitem(sys.modules, "megatron.training", megatron_training)
    return args


def _kl_inputs():
    generator = torch.Generator().manual_seed(5)
    student = torch.randn(2, 3, 11, generator=generator)
    teacher = torch.randn(2, 3, 11, generator=generator)
    return student, teacher, torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def test_teacher_kl_fused_is_the_chunked_loop_off_gpu(monkeypatch):
    _megatron_args(monkeypatch, hylo_kl_impl="fused")
    student, teacher, mask = _kl_inputs()
    loss, count = hylo_distillation.teacher_kl(student, teacher, mask)
    expected, expected_count = masked_chunked_kl(student, teacher, mask)
    torch.testing.assert_close(loss, expected)
    assert count.item() == expected_count.item() == 4


def test_teacher_kl_chunked_uses_the_configured_chunk(monkeypatch):
    _megatron_args(monkeypatch, hylo_kl_impl="chunked", hylo_kl_chunk_size=2)
    seen = []

    def chunked(student, teacher, mask, chunk_size):
        seen.append(chunk_size)
        return masked_chunked_kl(student, teacher, mask, chunk_size=chunk_size)

    monkeypatch.setattr(hylo_distillation, "masked_chunked_kl", chunked)
    hylo_distillation.teacher_kl(*_kl_inputs())
    assert seen == [2]


def test_teacher_kl_rejects_an_unknown_impl(monkeypatch):
    _megatron_args(monkeypatch, hylo_kl_impl="triton")
    with pytest.raises(ValueError, match="hylo_kl_impl"):
        hylo_distillation.teacher_kl(*_kl_inputs())


def test_validate_hylo_args_rejects_unsupported_parallelism():
    base = dict(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        hylo_distill_stage="sft",
        hylo_teacher_checkpoint="/tmp/teacher",
        hylo_ce_weight=0.0,
    )
    validate_hylo_args(Namespace(**base))
    with pytest.raises(ValueError, match="tensor_model_parallel_size=1"):
        validate_hylo_args(Namespace(**{**base, "tensor_model_parallel_size": 2}))
    with pytest.raises(ValueError, match="pipeline_model_parallel_size=1"):
        validate_hylo_args(Namespace(**{**base, "pipeline_model_parallel_size": 2}))
    with pytest.raises(ValueError, match="context_parallel_size=1"):
        validate_hylo_args(Namespace(**{**base, "context_parallel_size": 2}))
    with pytest.raises(ValueError, match="recompute_granularity"):
        validate_hylo_args(Namespace(**{**base, "recompute_granularity": "full"}))
    for stage in ("sft", "ild"):
        with pytest.raises(ValueError, match="hylo_ce_weight must be 0"):
            validate_hylo_args(Namespace(**{**base, "hylo_distill_stage": stage, "hylo_ce_weight": 1.0}))
    with pytest.raises(ValueError, match="LoRA"):
        validate_hylo_args(Namespace(**{**base, "lora": SimpleNamespace(enabled=True)}))
    with pytest.raises(ValueError, match="hylo_distill_stage"):
        validate_hylo_args(Namespace(**{**base, "hylo_distill_stage": "pretrain"}))
    with pytest.raises(ValueError, match="hylo_teacher_checkpoint"):
        validate_hylo_args(Namespace(**{**base, "hylo_teacher_checkpoint": None}))
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        validate_hylo_args(Namespace(**{**base, "hylo_teacher_yarn_factor": 32.0}))


def test_validate_hylo_args_checks_the_kl_settings_at_startup():
    base = dict(hylo_distill_stage="sft", hylo_teacher_checkpoint="/tmp/teacher")
    args = Namespace(**base, hylo_kl_impl="Chunked")
    validate_hylo_args(args)
    assert args.hylo_kl_impl == "chunked"
    for overrides, match in (
        ({"hylo_kl_impl": "triton"}, "hylo_kl_impl"),
        ({"hylo_kl_chunk_size": 0}, "hylo_kl_chunk_size"),
        ({"hylo_kl_weight": 0.0}, "hylo_kl_weight"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_hylo_args(Namespace(**base, **overrides))


@pytest.mark.parametrize(
    "stage, impl, bf16, cuda, expected",
    [
        ("sft", "fused", True, True, {"fp32_output": False}),
        ("sft", "fused", False, True, {}),
        ("sft", "fused", True, False, {}),
        ("sft", "chunked", True, True, {}),
        ("ild", "fused", True, True, {}),
    ],
)
def test_logits_stay_in_model_precision_only_for_the_fused_kl_on_gpu(
    monkeypatch, stage, impl, bf16, cuda, expected
):
    _megatron_args(monkeypatch, hylo_kl_impl=impl, bf16=bf16)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert hylo_distillation._logits_kwargs(stage) == expected


def test_teacher_args_keep_the_checkpoint_and_fill_newer_megatron_fields():
    run = Namespace(num_layers=16, fp4_param_gather=False, bf16=True, moe_deepep_num_sms=None)
    saved = Namespace(num_layers=32, use_rope_scaling=True, moe_deepep_num_sms=20)
    teacher = hylo_distillation.teacher_args_from_checkpoint(run, saved)
    assert (teacher.num_layers, teacher.use_rope_scaling) == (32, True)
    assert (teacher.fp4_param_gather, teacher.bf16, teacher.moe_deepep_num_sms) == (False, True, None)
    assert saved.num_layers == 32 and not hasattr(saved, "fp4_param_gather")


def test_teacher_with_rope_scaling_needs_its_own_rope_scaling_factor(monkeypatch):
    # The run's Megatron default (8.0) must not stand in for Llama-3.2's factor (32).
    import megatron.training.arguments as megatron_arguments

    saved = Namespace(num_layers=2, use_rope_scaling=True, position_embedding_type="rope")
    monkeypatch.setattr(hylo_distillation, "_load_teacher_envelope", lambda path: {"args": saved})
    monkeypatch.setattr(
        megatron_arguments, "core_transformer_config_from_args", lambda a: SimpleNamespace(num_layers=2)
    )
    run = Namespace(hylo_teacher_checkpoint="/tmp/teacher", rope_scaling_factor=8.0)
    with pytest.raises(ValueError, match="rope_scaling_factor"):
        hylo_distillation._build_teacher(run, True, True, None)


def test_teacher_args_take_this_runs_parallel_layout_and_precision():
    run = Namespace(
        tensor_model_parallel_size=1, sequence_parallel=False, bf16=True, fp16=False, seq_length=2048
    )
    saved = Namespace(
        tensor_model_parallel_size=8,
        sequence_parallel=True,
        bf16=False,
        fp16=True,
        seq_length=8192,
        masked_softmax_fusion=False,
    )
    teacher = hylo_distillation.teacher_args_from_checkpoint(run, saved)
    assert (teacher.tensor_model_parallel_size, teacher.sequence_parallel) == (1, False)
    assert (teacher.bf16, teacher.fp16) == (True, False)
    assert (teacher.seq_length, teacher.masked_softmax_fusion) == (8192, False)


def test_validate_hylo_args_derives_the_trainer_warmup():
    args = Namespace(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        hylo_distill_stage="sft",
        hylo_teacher_checkpoint="/tmp/teacher",
        hylo_ce_weight=0.0,
        hylo_warmup_ratio=0.01,
        lr_warmup_fraction=None,
        lr_warmup_iters=0,
        train_iters=1000,
        lr_decay_iters=None,
    )
    validate_hylo_args(args)
    assert args.lr_warmup_iters == 10


def test_enhanced_ild_rejects_mismatched_captures():
    hidden = [torch.zeros(1, 2)]
    with pytest.raises(RuntimeError, match="capture mismatch"):
        enhanced_ild_loss(hidden, [], hidden, hidden)


def test_masked_chunked_kl_rejects_shape_mismatch():
    student = torch.zeros(2, 3)
    teacher = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="student logits"):
        masked_chunked_kl(student, teacher)


class _Symbol:
    def __init__(self, value):
        self.value = value


class _Attention(nn.Module):
    def forward(self, hidden_states):
        return hidden_states


class _TeacherLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = _Attention()

    def forward(self, hidden_states):
        return hidden_states


class _Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([_TeacherLayer()])


class _Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixer = nn.Identity()
        self.seen = None

    def forward(self, hidden_states=None):
        self.seen = hidden_states.detach().clone()
        return hidden_states


class _MLP(nn.Module):
    def forward(self, hidden_states=None):
        return hidden_states


class _Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.mixer = _Mixer()
        self.decoder.mlp = _MLP()
        self.decoder.layer_type_list = [_Symbol("M"), _Symbol("-")]
        self.decoder.layers = nn.ModuleList([self.decoder.mixer, self.decoder.mlp])


def test_teacher_forcing_replaces_only_ild_mixer_inputs():
    runtime = HyLoRuntime(_Teacher(), "ild")
    forced = torch.arange(4, dtype=torch.float32).view(1, 1, 4)
    runtime.teacher_capture.layer_inputs.append(forced)
    student = _Student()
    runtime.install_student_hooks(student)
    original = torch.zeros(1, 1, 4)

    student.decoder.layers[0](hidden_states=original)
    assert torch.equal(student.decoder.mixer.seen, forced)

    sft_runtime = HyLoRuntime(_Teacher(), "sft")
    sft_runtime.teacher_capture.layer_inputs.append(forced)
    sft_student = _Student()
    sft_runtime.install_student_hooks(sft_student)
    sft_student.decoder.layers[0](hidden_states=original)
    assert torch.equal(sft_student.decoder.mixer.seen, original)


class _Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, hidden_states):
        return hidden_states * self.factor


class _ResidualTeacherLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = _Attention()

    def forward(self, hidden_states):
        return hidden_states + self.self_attention(hidden_states)


class _TeacherGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([_ResidualTeacherLayer()])
        self.decoder.final_layernorm = _Scale(3.0)

    def forward(self, tokens, position_ids, attention_mask, labels=None):
        # Sequence first, as Megatron lays out activations.
        hidden = tokens.t().float().unsqueeze(-1).repeat(1, 1, 4)
        for layer in self.decoder.layers:
            hidden = layer(hidden)
        return self.decoder.final_layernorm(hidden)


class _ResidualMixerLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixer = _Scale(5.0)

    def forward(self, hidden_states=None):
        return hidden_states + self.mixer(hidden_states)


class _StudentHybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layer_type_list = [_Symbol("M"), _Symbol("-")]
        self.decoder.layers = nn.ModuleList([_ResidualMixerLayer(), _MLP()])
        self.decoder.final_norm = _Scale(7.0)

    def forward(self, tokens, position_ids, attention_mask, labels=None):
        hidden = torch.zeros(*tokens.t().shape, 4, device=tokens.device)
        for layer in self.decoder.layers:
            hidden = layer(hidden_states=hidden)
        return self.decoder.final_norm(hidden)


def test_ild_step_scores_last_layer_after_final_norm_once_per_micro_batch(monkeypatch):
    monkeypatch.setattr(hylo_distillation, "_RUNTIME", HyLoRuntime(_TeacherGPT(), "ild"))
    monkeypatch.setattr(hylo_distillation, "_sft_pad_id", lambda: 0)
    tokens = torch.tensor([[1, 2]])
    batch = {"input_ids": tokens, "loss_mask": torch.ones(1, 2)}
    _output, loss_func = create_sft_forward_step()(iter([batch]), _StudentHybrid())
    loss, count, report = loss_func(_output)

    # Teacher-forced input x: the teacher's layer gives 2x and its final norm 6x;
    # the student's mixer gives 5x, its layer 6x, and its final norm 42x.
    width = torch.norm(torch.ones(4)) * tokens.float().abs().mean()
    torch.testing.assert_close(report["hylo hidden ild"][0].cpu(), (42 - 6) * width)
    torch.testing.assert_close(report["hylo mixer ild"][0].cpu(), (5 - 1) * width)
    torch.testing.assert_close(loss.cpu(), 40 * width)
    assert count.item() == 1
    assert report["hylo ild"][1].item() == 1


def test_sft_ild_step_ignores_padding(monkeypatch):
    monkeypatch.setattr(hylo_distillation, "_RUNTIME", HyLoRuntime(_TeacherGPT(), "ild"))
    monkeypatch.setattr(hylo_distillation, "_sft_pad_id", lambda: 9)
    # A prompt token, the supervised EOS (the label at position 0), then padding, whose token value
    # would raise the loss if it counted.
    batch = {"input_ids": torch.tensor([[1, 2, 9]]), "loss_mask": torch.tensor([[1.0, 0.0, 0.0]])}
    _output, loss_func = create_sft_forward_step()(iter([batch]), _StudentHybrid())
    loss, _count, _report = loss_func(_output)
    width = torch.norm(torch.ones(4)) * torch.tensor([1.0, 2.0]).mean()
    torch.testing.assert_close(loss.cpu(), 40 * width)


def test_sft_kl_step_is_the_weighted_kl_over_every_real_target(monkeypatch):
    _megatron_args(monkeypatch, hylo_kl_impl="chunked", hylo_kl_weight=0.5)
    monkeypatch.setattr(hylo_distillation, "_sft_pad_id", lambda: 9)
    teacher = _TeacherGPT()
    monkeypatch.setattr(hylo_distillation, "_RUNTIME", HyLoRuntime(teacher, "sft"))
    # Prompt 5, response 6 7, the supervised EOS (the pad id), then padding.
    tokens = torch.tensor([[5, 6, 7, 9, 9]])
    loss_mask = torch.tensor([[0.0, 1.0, 1.0, 0.0, 0.0]])
    masks = []

    def chunked(student_logits, teacher_logits, mask, chunk_size):
        masks.append(mask)
        return masked_chunked_kl(student_logits, teacher_logits, mask, chunk_size=chunk_size)

    monkeypatch.setattr(hylo_distillation, "masked_chunked_kl", chunked)
    student = _StudentHybrid()
    output, loss_func = create_sft_forward_step()(
        iter([{"input_ids": tokens, "loss_mask": loss_mask}]), student
    )
    loss, count, report = loss_func(output)

    # Label space: the targets 6, 7 and the EOS are real, the padding after the EOS is not.
    real_targets = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    torch.testing.assert_close(masks[0].cpu(), real_targets)
    with torch.no_grad():
        expected, _ = masked_chunked_kl(
            student(tokens, None, None), teacher(tokens, None, None), real_targets
        )
    torch.testing.assert_close(loss.cpu(), 0.5 * expected)
    torch.testing.assert_close(report["hylo kl"][0].cpu(), expected)
    assert count.item() == 3


def test_pure_kl_installs_no_capture_hooks():
    teacher, student = _TeacherGPT(), _StudentHybrid()
    runtime = HyLoRuntime(teacher, "sft")
    runtime.install_student_hooks(student)
    tokens = torch.tensor([[1, 2]])
    with torch.no_grad():
        teacher(tokens, None, None)
        student(tokens, None, None)
    for capture in (runtime.teacher_capture, runtime.student_capture):
        assert capture.layer_inputs == capture.hidden == capture.mixer == capture.final == []


def test_removed_hooks_capture_nothing():
    teacher, student = _TeacherGPT(), _StudentHybrid()
    runtime = HyLoRuntime(teacher, "ild")
    runtime.install_student_hooks(student)
    runtime.remove_hooks()
    tokens = torch.tensor([[1, 2]])
    with torch.no_grad():
        teacher(tokens, None, None)
        student(tokens, None, None)
    for capture in (runtime.teacher_capture, runtime.student_capture):
        assert capture.layer_inputs == capture.hidden == capture.mixer == capture.final == []


def test_sft_step_on_an_exhausted_iterator_has_the_sft_trainers_empty_loss(monkeypatch):
    from primus.backends.megatron.sft.forward_step import _empty_loss_result

    monkeypatch.setattr(hylo_distillation, "_RUNTIME", HyLoRuntime(_TeacherGPT(), "sft"))
    for data_iterator in (None, iter([])):
        output, loss_func = create_sft_forward_step()(data_iterator, _StudentHybrid())
        loss, count, report = loss_func(output)
        expected_loss, expected_count, _ = _empty_loss_result()
        assert output is None and report == {}
        assert (loss.device, count.device, count.dtype) == (
            expected_loss.device,
            expected_count.device,
            expected_count.dtype,
        )


def test_ild_requires_final_norm_on_both_models():
    runtime = HyLoRuntime(_TeacherGPT(), "ild")
    runtime.teacher_capture.final.append(torch.zeros(1))
    with pytest.raises(RuntimeError, match="final norm"):
        runtime.ild_captures()


class _InPlaceResidualTeacherLayer(nn.Module):
    """Adds the residual into the attention output in place, like Megatron's eval-mode bias-dropout-add."""

    def __init__(self):
        super().__init__()
        self.self_attention = _Scale(2.0)

    def forward(self, hidden_states):
        return self.self_attention(hidden_states).add_(hidden_states)


def test_teacher_mixer_capture_is_attention_output_without_residual():
    teacher = nn.Module()
    teacher.decoder = nn.Module()
    teacher.decoder.layers = nn.ModuleList([_InPlaceResidualTeacherLayer()])
    runtime = HyLoRuntime(teacher, "ild")
    with torch.no_grad():
        out = teacher.decoder.layers[0](torch.ones(2, 1, 4))
    assert torch.equal(out, torch.full((2, 1, 4), 3.0))
    assert torch.equal(runtime.teacher_capture.mixer[0], torch.full((2, 1, 4), 2.0))


def test_teacher_yarn_matches_hugging_face_llama_yarn():
    yarn = pytest.importorskip("megatron.core.models.common.embeddings.yarn_rotary_pos_embedding")
    rope_utils = pytest.importorskip("transformers.modeling_rope_utils")
    if not torch.cuda.is_available():
        pytest.skip("YarnRotaryEmbedding builds its frequencies on the GPU")
    from transformers import LlamaConfig

    config = SimpleNamespace()
    set_teacher_yarn(config, 32.0, 8192)
    rope = yarn.YarnRotaryEmbedding(
        kv_channels=64,
        rotary_base=500000.0,
        scaling_factor=config.yarn_rotary_scaling_factor,
        original_max_position_embeddings=config.yarn_original_max_position_embeddings,
        beta_fast=config.yarn_beta_fast,
        beta_slow=config.yarn_beta_slow,
        mscale=config.yarn_mscale,
        mscale_all_dim=config.yarn_mscale_all_dim,
        correction_range_round_to_int=config.yarn_correction_range_round_to_int,
    )
    emb, _ = rope.get_emb(16)
    # train_distill.py also raises the teacher's max_position_embeddings to factor * original.
    hf = LlamaConfig(
        hidden_size=2048,
        num_attention_heads=32,
        head_dim=64,
        rope_theta=500000.0,
        max_position_embeddings=32 * 8192,
        rope_scaling={"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 8192},
    )
    inv_freq, attention_factor = rope_utils.ROPE_INIT_FUNCTIONS["yarn"](hf, "cpu")
    expected = torch.outer(torch.arange(16, dtype=torch.float32), inv_freq)
    torch.testing.assert_close(emb[:, 0, 0, :32].cpu(), expected)
    concentration = yarn._yarn_get_concentration_factor_from_config(config)
    assert concentration == pytest.approx(attention_factor)


def test_hylo_recipes_match_stage_contract(monkeypatch):
    monkeypatch.setattr(file_utils, "create_path_if_not_exists", lambda *args, **kwargs: None)
    recipes = {
        "examples/megatron/configs/MI300X/hylo_gdn_1B-enhanced-ild.yaml": ("ild", 4096, 0.0),
        "examples/megatron/configs/MI300X/hylo_mla_1B-enhanced-ild.yaml": ("ild", 4096, 1.0),
        "examples/megatron/configs/MI300X/hylo_m2_1B-enhanced-ild.yaml": ("ild", 4096, 0.0),
        "examples/megatron/configs/MI300X/hylo_4MLA12GDN_1B-8K-sft.yaml": ("sft", 8192, 0.25),
    }
    for relative, (stage, seq_length, attention_ratio) in recipes.items():
        module = load_primus_config(ROOT / relative, None).modules[0]
        params = module.params
        assert params.model_type == "hylo"
        assert params.hylo_distill_stage == stage
        assert getattr(params, "hylo_kl_weight", None) == (1.0 if stage == "sft" else None)
        assert params.seq_length == seq_length
        assert params.tensor_model_parallel_size == 1
        assert params.pipeline_model_parallel_size == 1
        assert params.hybrid_attention_ratio == attention_ratio
        assert params.finetune is True
        assert params.no_load_optim is True
        assert params.no_load_rng is True


def test_hylo_m2_recipes_follow_zebra_m2_ild(monkeypatch):
    monkeypatch.setattr(file_utils, "create_path_if_not_exists", lambda *args, **kwargs: None)
    configs = ROOT / "examples/megatron/configs/MI300X"
    ild = load_primus_config(configs / "hylo_m2_1B-enhanced-ild.yaml", None).modules[0].params
    constructor = load_primus_config(configs / "hylo_m2_1B-constructor.yaml", None).modules[0].params
    for params in (ild, constructor):
        assert params.spec[1] == "hylo_m2_hybrid_stack_spec"
        assert params.hybrid_override_pattern == "M-" * 16
        assert params.hybrid_linear_type == "mamba"
        assert (params.hidden_size, params.mamba_expand, params.mamba_d_xb) == (2048, 1, 512)
        assert (params.mamba_state_dim, params.mamba_head_dim, params.mamba_num_groups) == (64, 64, 32)

    assert ild.hylo_teacher_use_rope_scaling is True
    assert (ild.lr, ild.lr_warmup_fraction, ild.lr_decay_style) == (2.0e-4, 0.01, "cosine")
    assert (ild.micro_batch_size, ild.global_batch_size) == (12, 96)
    assert (ild.seed, ild.weight_decay, ild.adam_beta1, ild.adam_beta2) == (42, 0.0, 0.9, 0.999)
    assert (ild.adam_eps, ild.clip_grad) == (1.0e-8, 1.0)


def test_hylo_mla_recipes_follow_zebra_mla_ild(monkeypatch):
    monkeypatch.setattr(file_utils, "create_path_if_not_exists", lambda *args, **kwargs: None)
    configs = ROOT / "examples/megatron/configs/MI300X"
    ild = load_primus_config(configs / "hylo_mla_1B-enhanced-ild.yaml", None).modules[0].params
    constructor = load_primus_config(configs / "hylo_mla_1B-constructor.yaml", None).modules[0].params
    for params in (ild, constructor):
        assert params.spec[1] == "hylo_grouped_mla_hybrid_stack_spec"
        assert params.hybrid_override_pattern == "*-" * 16
        assert (params.num_attention_heads, params.hylo_mla_kv_heads) == (32, 8)
        assert (params.q_lora_rank, params.kv_lora_rank) == (1344, 128)
        assert (params.qk_head_dim, params.qk_pos_emb_head_dim, params.v_head_dim) == (32, 32, 64)

    assert (ild.rotary_scaling_factor, ild.original_max_position_embeddings) == (32.0, 8192)
    # HyLo's MLA rope_scaling has no mscale_all_dim, so the softmax scale stays 1/sqrt(q_head_dim).
    assert (ild.mscale, ild.mscale_all_dim) == (1.0, 0.0)
    assert ild.hylo_teacher_use_rope_scaling is True
    assert getattr(ild, "hylo_teacher_yarn_factor", None) is None
    assert (ild.lr, ild.lr_warmup_fraction, ild.lr_decay_style) == (2.0e-4, 0.01, "cosine")
    assert (ild.micro_batch_size, ild.global_batch_size) == (12, 96)
    assert (ild.seed, ild.weight_decay, ild.adam_beta1, ild.adam_beta2) == (42, 0.0, 0.9, 0.999)
    assert (ild.adam_eps, ild.clip_grad) == (1.0e-8, 1.0)


@pytest.mark.parametrize("value", [None, "", "null", "None", " NULL "])
def test_unset_values(value):
    assert hylo_distillation.unset(value)


@pytest.mark.parametrize("value", [32.0, "32", "/data/run"])
def test_set_values(value):
    assert not hylo_distillation.unset(value)


LEGACY = ("tokens", "labels", "loss_mask", "attention_mask", "position_ids")


def _module(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _install(monkeypatch, mamba, hybrid=None):
    monkeypatch.setitem(sys.modules, "pretrain_mamba", mamba)
    if hybrid is not None:
        monkeypatch.setitem(sys.modules, "pretrain_hybrid", hybrid)


def test_old_megatron_reads_pretrain_mamba_positionally(monkeypatch):
    # Before 0.19 get_batch returns the legacy five first, then any packing metadata.
    mamba = _module(
        "pretrain_mamba",
        train_valid_test_datasets_provider=object(),
        get_batch=lambda it: [f"{key}:{next(it)}" for key in LEGACY] + ["cu_seqlens", "max_seqlen"],
    )
    _install(monkeypatch, mamba)
    assert hylo_distillation.hybrid_pretrain_module() is mamba
    assert hylo_distillation.hybrid_batch_getter()(iter([7] * 5)) == tuple(f"{key}:7" for key in LEGACY)


def test_megatron_0_19_reads_pretrain_hybrid_by_batch_key(monkeypatch):
    # Megatron-core 0.19 returns [batch[key] for key in BATCH_KEYS], in alphabetical order.
    keys = (
        "attention_mask",
        "cu_seqlens",
        "cu_seqlens_padded",
        "hybrid_cp_group",
        "labels",
        "local_cp_size",
        "loss_mask",
        "max_seqlen",
        "position_ids",
        "tokens",
    )
    hybrid = _module(
        "pretrain_hybrid",
        train_valid_test_datasets_provider=object(),
        BATCH_KEYS=keys,
        get_batch=lambda it: [key for key in keys],
    )
    _install(monkeypatch, _module("pretrain_mamba"), hybrid)
    assert hylo_distillation.hybrid_pretrain_module() is hybrid
    assert hylo_distillation.hybrid_batch_getter()(iter(())) == LEGACY


def test_megatron_0_19_get_batch_must_still_carry_the_legacy_keys(monkeypatch):
    hybrid = _module(
        "pretrain_hybrid",
        train_valid_test_datasets_provider=object(),
        BATCH_KEYS=("tokens", "labels"),
        get_batch=lambda it: ["t", "l"],
    )
    _install(monkeypatch, _module("pretrain_mamba"), hybrid)
    with pytest.raises(KeyError):
        hylo_distillation.hybrid_batch_getter()(iter(()))
