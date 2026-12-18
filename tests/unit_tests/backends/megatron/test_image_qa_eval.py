###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The image-QA generation eval (sft/image_qa_eval.py) and the MLPerf accuracy target, on CPU:
the row sharding, the greedy pick over a padded vocabulary, and the decoding loop (stops,
padding rows, accuracy) with a fake model through a stand-in for Megatron's schedule."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.core")

from primus.backends.megatron.sft import image_qa_eval as ev  # noqa: E402

EOT, EOS, PAD = 3, 2, 0


def test_rows_are_split_evenly_and_padded():
    assert ev.shard_rows(5, None, 0, 2, 1) == [0, 2, 4]
    assert ev.shard_rows(5, None, 1, 2, 1) == [1, 3, -1]
    assert ev.shard_rows(5, 3, 1, 2, 2) == [1, -1]
    assert ev.shard_rows(10, 0, 0, 4, 2) == [0, 4, 8, -1]  # 3 per rank, rounded up to the micro-batch


def test_a_step_runs_the_longest_sequence_rounded_up():
    assert (
        ev.step_length(1, 2048) == 64 and ev.step_length(64, 2048) == 64 and ev.step_length(65, 2048) == 128
    )
    assert ev.step_length(2040, 2048) == 2048 and ev.step_length(5, 2048, multiple=8) == 8


def test_the_padded_vocabulary_never_wins():
    logits = torch.tensor([[0.0, -1.0, -2.0, 5.0], [-3.0, 1.0, 0.0, 9.0]])
    assert ev.pick_next_tokens(logits, 3).tolist() == [0, 1]
    assert ev.pick_next_tokens(logits, 4).tolist() == [3, 3]


class _Tok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(ord("a") + i - 10) for i in ids)

    def __len__(self):
        return 30


class _Dataset:
    """Rows whose answer the fake model spells: row r -> 'b' * (r + 1) then the end of turn."""

    pad_id, eos_id = PAD, EOS

    def __init__(self, n):
        self.rows = [{"question_id": r, "answers": ["b" * (r + 1)] * 10} for r in range(n)]
        self.processor = SimpleNamespace(tokenizer=_Tok())

    def end_of_turn_ids(self):
        return [EOT, 9]

    def encode_prompt(self, idx):
        return torch.tensor([20 + idx, 21]), torch.ones(4, 6), torch.tensor([1, 2, 2]), self.rows[idx]


class _Model(torch.nn.Module):
    """Logits that answer row r (its prompt starts with 20 + r) with r + 1 tokens 11 ('b'),
    then EOT; the padded vocabulary (ids >= 30) always scores highest."""

    def forward(self, tokens, position_ids, attention_mask, pixel_values=None, image_grid_thw=None):
        b, s = tokens.shape
        logits = torch.full((b, s, 32), -10.0, device=tokens.device)
        logits[:, :, 30:] = 100.0
        for i in range(b):
            r = int(tokens[i, 0]) - 20
            for p in range(s):
                generated = p - 1  # tokens after the 2-token prompt
                logits[i, p, 11 if generated < r + 1 else EOT] = 1.0
        return logits


def _schedule(calls):
    def fb(forward_step_func, data_iterator, model, num_microbatches, **kw):
        assert kw["forward_only"] and kw["collect_non_loss_data"]
        out = []
        for _ in range(num_microbatches):
            o, collect = forward_step_func(data_iterator, model[0])
            out.append(collect(o, non_loss_data=True))
        calls.append((num_microbatches, kw["seq_length"]))
        return out

    return fb


def test_greedy_decoding_stops_at_the_end_of_turn_and_scores(monkeypatch, tmp_path):
    from megatron.core import parallel_state as ps

    calls = []
    monkeypatch.setattr("megatron.core.pipeline_parallel.get_forward_backward_func", lambda: _schedule(calls))
    for name, value in dict(
        get_data_parallel_rank=0,
        get_data_parallel_world_size=1,
        is_pipeline_last_stage=True,
        get_pipeline_model_parallel_world_size=1,
        get_tensor_model_parallel_rank=0,
        get_tensor_model_parallel_world_size=1,
        get_pipeline_model_parallel_group=None,
        get_pipeline_model_parallel_last_rank=0,
    ).items():
        monkeypatch.setattr(ps, name, lambda *a, value=value, **k: value)
    model = [_Model()]
    monkeypatch.setattr(ev, "LENGTH_MULTIPLE", 4)
    res = ev.generate_and_score(
        model,
        _Dataset(3),
        limit=0,
        max_new_tokens=8,
        seq_length=64,
        micro_batch_size=2,
        vocab_size=30,
        predictions_path=str(tmp_path / "pred"),
    )
    # row 2 needs 3 tokens + EOT: 4 steps; 2 micro-batches (3 rows + 1 padding row) per step
    assert res == {"accuracy": 1.0, "samples": 3, "steps": 4} and [c[0] for c in calls] == [2, 2, 2, 2]
    # each step runs the longest sequence (prompt 2 + tokens so far) rounded up to 4, not seq_length 64
    assert [c[1] for c in calls] == [4, 4, 4, 8]
    lines = (tmp_path / "pred.dp0.jsonl").read_text().splitlines()
    assert [__import__("json").loads(x)["prediction"] for x in lines] == ["b", "bb", "bbb"]
    assert not model[0].training  # the caller (the patch) puts it back in train mode
    # a cap on new tokens cuts the answers (and the accuracy)
    res = ev.generate_and_score(
        model, _Dataset(3), limit=2, max_new_tokens=1, seq_length=16, micro_batch_size=1, vocab_size=30
    )
    assert res["samples"] == 2 and res["steps"] == 1 and res["accuracy"] == pytest.approx(0.5)


def test_the_textvqa_accuracy_and_the_training_answer():
    from primus.backends.megatron.sft.vqa_metric import (
        normalize_answer,
        training_answer,
        vqa_accuracy,
    )

    assert normalize_answer("The Coca-Cola!") == "coca cola"
    assert (
        normalize_answer("Two") == "2"
        and normalize_answer("1,000") == "1000"
        and normalize_answer("3.5") == "3.5"
    )
    assert normalize_answer("it's a dog.") == "it 's dog" and normalize_answer("Dont") == "don't"
    assert vqa_accuracy("stop", ["stop"] * 10) == 1.0
    assert vqa_accuracy("Stop.", ["stop"] * 3 + ["go"] * 7) == pytest.approx(0.9)  # 3 x 2/3 + 7 x 1, over 10
    assert vqa_accuracy("stop", ["stop"] * 2 + ["go"] * 8) == pytest.approx(0.6)
    assert vqa_accuracy("red", ["stop"] * 10) == 0.0
    assert training_answer(["Go", "stop", "Stop", "go ", "STOP"]) == "stop"  # 3 x stop beat 2 x go
    assert training_answer(["b", "a"]) == "b"  # a tie goes to the earliest


class _LossDataset(_Dataset):
    """Row r: prompt [20 + r, 21], supervised tokens 'b' * (r + 1) then the end of turn."""

    def encode_supervised(self, idx):
        p, pv, grid, row = self.encode_prompt(idx)
        return p, [11] * (idx + 1) + [EOT], pv, grid, row


class _RandomModel(torch.nn.Module):
    """Fixed random logits per (first token, position); the padded vocabulary (ids >= 30) scores high."""

    def forward(self, tokens, position_ids, attention_mask, pixel_values=None, image_grid_thw=None):
        b, s = tokens.shape
        out = torch.empty(b, s, 32)
        for i in range(b):
            g = torch.Generator().manual_seed(int(tokens[i, 0]))
            out[i] = torch.randn(s, 32, generator=g) * 3
        out[:, :, 30:] = 50.0
        return out.to(tokens.device)  # the eval puts its batches on the GPU when there is one


def test_the_validation_loss_is_each_answers_cross_entropy(monkeypatch):
    from megatron.core import parallel_state as ps

    calls = []
    monkeypatch.setattr("megatron.core.pipeline_parallel.get_forward_backward_func", lambda: _schedule(calls))
    for name, value in dict(
        get_data_parallel_rank=0,
        get_data_parallel_world_size=1,
        is_pipeline_last_stage=True,
        get_pipeline_model_parallel_world_size=1,
        get_tensor_model_parallel_world_size=1,
    ).items():
        monkeypatch.setattr(ps, name, lambda *a, value=value, **k: value)
    monkeypatch.setattr(ev, "LENGTH_MULTIPLE", 4)
    model, ds = [_RandomModel()], _LossDataset(3)
    res = ev.validation_loss(model, ds, limit=0, seq_length=64, micro_batch_size=2, vocab_size=30)
    # by hand: row r's logits at positions 1 .. len(answer) predict the answer; the padded vocabulary masked
    per_q, tot, ntok = [], 0.0, 0
    for r in range(3):
        p, a, _, _, _ = ds.encode_supervised(r)
        seq = p.tolist() + a
        logits = model[0](torch.tensor([seq]), None, None)[0, :, :30].cpu()
        lp = torch.log_softmax(logits, -1)
        ce = [-float(lp[len(p) - 1 + j, t]) for j, t in enumerate(a)]
        per_q.append(sum(ce) / len(ce))
        tot, ntok = tot + sum(ce), ntok + len(ce)
    assert res["samples"] == 3 and res["tokens"] == ntok == 2 + 3 + 4
    assert res["loss_per_question"] == pytest.approx(sum(per_q) / 3, rel=1e-5)
    assert res["loss_per_token"] == pytest.approx(tot / ntok, rel=1e-5)
    # one forward pass: 2 micro-batches (3 rows + 1 padding row, not scored), the longest row (2 + 4) rounded to 8
    assert calls == [(2, 8)] and not model[0].training
    # the same rows every call, and limit takes the first rows
    assert ev.validation_loss(model, ds, limit=0, seq_length=64, micro_batch_size=2, vocab_size=30) == res
    one = ev.validation_loss(model, ds, limit=1, seq_length=64, micro_batch_size=1, vocab_size=30)
    assert one["samples"] == 1 and one["loss_per_question"] == pytest.approx(per_q[0], rel=1e-5)


def test_answer_loss_sums_only_the_answer_positions():
    lp = torch.log_softmax(torch.randn(2, 3, 5), -1)
    labels = torch.tensor([[1, 2, 0], [4, 0, 0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    out = ev.answer_loss(lp, labels, mask)
    assert out[0].tolist() == pytest.approx([-float(lp[0, 0, 1] + lp[0, 1, 2]), 2.0], rel=1e-6)
    assert out[1].tolist() == pytest.approx([-float(lp[1, 0, 4]), 1.0], rel=1e-6)
