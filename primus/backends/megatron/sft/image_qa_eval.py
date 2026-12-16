###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Evaluation of the image-QA SFT (``sft_conversation_format: image_qa``): generation and loss.

:func:`validation_loss`: the teacher-forced loss of a fixed set of validation rows (each answer's
cross entropy given the image and the question, the padded vocabulary masked as HF has none), per
question and per token, in one forward pass per row through the same schedule.

:func:`generate_and_score`, generation-based:

Greedy decoding of short answers with the training model, through Megatron's own forward-only
pipeline schedule (so any TP / PP / EP / DP layout the training uses works), then the TextVQA
accuracy (:mod:`vqa_metric`) against each row's human ``answers``.

Each decoding step runs the prompt plus the tokens generated so far (no KV cache: the answers
are a few tokens), padded to the longest such sequence over all ranks rounded up to a multiple of
:data:`LENGTH_MULTIPLE` (at most ``seq_length``): every rank of a step uses that one length, which
the pipeline's stage-to-stage shapes need. The last pipeline stage gathers the vocab-parallel
logits of each sample's last position, masks the padded vocabulary, takes the argmax and
broadcasts it over the pipeline group. A sample stops at the template's end of turn (or EOS, or
``max_new_tokens``). Every rank runs the same number of steps over the same number of
micro-batches (the MoE all-to-alls need it): the rows are split over the data-parallel ranks,
padded with a repeated row that is not scored, and the loop ends only when no rank has an
unfinished sample.
"""

import json
import os
from functools import partial
from typing import List, Optional

import torch

from primus.backends.megatron.sft.vqa_metric import vqa_accuracy

LENGTH_MULTIPLE = 64  # a decoding step's sequence length is rounded up to this (and divides by TP)


def step_length(longest: int, seq_length: int, multiple: Optional[int] = None) -> int:
    """The sequence length of a decoding step whose longest sequence has ``longest`` tokens."""
    multiple = int(multiple or LENGTH_MULTIPLE)
    return min(int(seq_length), -(-int(longest) // multiple) * multiple)


def shard_rows(n_rows: int, limit: Optional[int], dp_rank: int, dp_size: int, micro_batch_size: int):
    """The row indices data-parallel rank ``dp_rank`` decodes, padded with ``-1`` (not scored) so
    every rank has the same count, a multiple of ``micro_batch_size``."""
    n = n_rows if not limit or limit <= 0 else min(int(limit), n_rows)
    mine = list(range(dp_rank, n, dp_size))
    per_rank = -(-n // dp_size)
    per_rank = -(-per_rank // micro_batch_size) * micro_batch_size
    return mine + [-1] * (per_rank - len(mine))


def pick_next_tokens(logits_last: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Greedy next tokens from the full-vocabulary logits ``[n, padded vocab]``: the padded
    vocabulary (ids >= ``vocab_size``) never wins."""
    if logits_last.shape[-1] > vocab_size:
        logits_last = logits_last.clone()
        logits_last[:, vocab_size:] = float("-inf")
    return logits_last.argmax(dim=-1)


def _gather_vocab(logits):
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.mappings import (
        gather_from_tensor_model_parallel_region,
    )

    if ps.get_tensor_model_parallel_world_size() > 1:
        return gather_from_tensor_model_parallel_region(logits)
    return logits


class _Decoder:
    def __init__(self, dataset, rows: List[int], seq_length: int, micro_batch_size: int, device):
        self.dataset = dataset
        self.rows = rows
        self.seq_length = seq_length
        self.mbs = micro_batch_size
        self.device = device
        self.prompts, self.images = [], []
        for r in rows:
            ids, pv, grid, _ = dataset.encode_prompt(max(r, 0))
            self.prompts.append(ids.tolist())
            self.images.append((pv, grid))
        self.generated = [[] for _ in rows]
        self.done = [r < 0 for r in rows]

    def longest(self) -> int:
        return max(len(p) + len(g) for p, g in zip(self.prompts, self.generated))

    def micro_batches(self, length: int):
        for start in range(0, len(self.rows), self.mbs):
            idx = list(range(start, start + self.mbs))
            tokens = torch.full((self.mbs, length), int(self.dataset.pad_id), dtype=torch.long)
            last = torch.zeros(self.mbs, dtype=torch.long)
            for j, i in enumerate(idx):
                seq = self.prompts[i] + self.generated[i]
                if len(seq) > length:
                    raise ValueError(f"image_qa eval: {len(seq)} tokens exceed the step's length {length}")
                tokens[j, : len(seq)] = torch.tensor(seq)
                last[j] = len(seq) - 1
            pv = torch.cat([self.images[i][0] for i in idx], dim=0)
            grid = torch.stack([self.images[i][1] for i in idx], dim=0)
            yield {
                "tokens": tokens.to(self.device),
                "position_ids": torch.arange(length, device=self.device).unsqueeze(0).expand(self.mbs, -1),
                "pixel_values": pv.to(self.device),
                "image_grid_thw": grid.to(self.device),
                "last": last.to(self.device),
            }


def _step(vocab_size, data_iterator, model):
    b = next(data_iterator)
    out = model(
        b["tokens"],
        b["position_ids"],
        None,
        pixel_values=b["pixel_values"],
        image_grid_thw=b["image_grid_thw"],
    )

    def collect(output_tensor, non_loss_data=False):
        rows = torch.arange(output_tensor.shape[0], device=output_tensor.device)
        last = output_tensor[rows, b["last"]].float()  # [mbs, vocab / tp]
        return pick_next_tokens(_gather_vocab(last), vocab_size)

    return out, collect


def answer_loss(log_probs: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per sample ``[summed cross entropy, supervised tokens]`` (``[n, 2]``, fp32) from the
    log-probabilities ``[n, k, vocab]`` at each sample's ``k`` supervised positions, their target
    ids ``[n, k]`` and validity ``[n, k]`` (positions beyond a sample's answer are padding)."""
    ce = -log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * mask
    return torch.stack([ce.sum(-1), mask.sum(-1)], dim=-1).float()


def _loss_step(vocab_size, data_iterator, model):
    b = next(data_iterator)
    out = model(
        b["tokens"],
        b["position_ids"],
        None,
        pixel_values=b["pixel_values"],
        image_grid_thw=b["image_grid_thw"],
    )

    def collect(output_tensor, non_loss_data=False):
        rows = torch.arange(output_tensor.shape[0], device=output_tensor.device)[:, None]
        logits = _gather_vocab(output_tensor[rows, b["positions"]].float())  # [mbs, k, padded vocab]
        if logits.shape[-1] > vocab_size:  # the padded vocabulary takes no probability (as HF)
            logits[..., vocab_size:] = float("-inf")
        return answer_loss(torch.log_softmax(logits, dim=-1), b["labels"], b["mask"])

    return out, collect


def _loss_batches(samples, mbs, length, pad_id, device, k):
    """Micro-batches of whole samples (prompt + answer + end of turn), with each sample's ``k``
    supervised positions (the logits that predict the answer tokens; padded to ``k``, the same on
    every rank) and their targets."""
    for start in range(0, len(samples), mbs):
        chunk = samples[start : start + mbs]
        tokens = torch.full((mbs, length), int(pad_id), dtype=torch.long)
        positions = torch.zeros(mbs, k, dtype=torch.long)
        labels = torch.zeros(mbs, k, dtype=torch.long)
        mask = torch.zeros(mbs, k)
        for j, (p, a, _, _) in enumerate(chunk):
            seq = p + a
            if len(seq) > length:
                raise ValueError(f"image_qa eval: {len(seq)} tokens exceed the step's length {length}")
            tokens[j, : len(seq)] = torch.tensor(seq)
            n = len(a)
            positions[j, :n] = torch.arange(len(p) - 1, len(p) - 1 + n)
            labels[j, :n] = torch.tensor(a)
            mask[j, :n] = 1.0
        yield {
            "tokens": tokens.to(device),
            "position_ids": torch.arange(length, device=device).unsqueeze(0).expand(mbs, -1),
            "pixel_values": torch.cat([pv for _, _, pv, _ in chunk], dim=0).to(device),
            "image_grid_thw": torch.stack([g for _, _, _, g in chunk], dim=0).to(device),
            "positions": positions.to(device),
            "labels": labels.to(device),
            "mask": mask.to(device),
        }


@torch.no_grad()
def validation_loss(
    model, dataset, *, limit: Optional[int], seq_length: int, micro_batch_size: int, vocab_size: int
):
    """Teacher-forced loss of the first ``limit`` rows (all when 0 / None) of ``dataset``, the
    same rows every call: ``{"loss_per_question", "loss_per_token", "samples", "tokens"}``, the
    same on every rank. One forward pass per row through Megatron's forward-only schedule (any
    TP / PP / EP layout), one sequence length for every rank (the longest, rounded up)."""
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from megatron.core.pipeline_parallel import get_forward_backward_func

    if len(model) != 1:
        raise NotImplementedError("image_qa loss eval: virtual pipeline stages are not supported")
    for chunk in model:
        chunk.eval()
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    single = not dist.is_initialized() or dist.get_world_size() == 1
    dp_rank, dp_size = ps.get_data_parallel_rank(), ps.get_data_parallel_world_size()
    rows = shard_rows(len(dataset.rows), limit, dp_rank, dp_size, micro_batch_size)
    samples = []
    for r in rows:
        p, a, pv, grid, _ = dataset.encode_supervised(max(r, 0))
        samples.append((p.tolist(), a, pv, grid))
    longest = torch.tensor([max(len(p) + len(a) for p, a, _, _ in samples)], device=device)
    if not single:
        dist.all_reduce(longest, op=dist.ReduceOp.MAX)
    length = step_length(int(longest), seq_length)
    k = torch.tensor([max(len(a) for _, a, _, _ in samples)], device=device)
    if not single:
        dist.all_reduce(k, op=dist.ReduceOp.MAX)
    k = int(k)
    fb = get_forward_backward_func()
    data = fb(
        forward_step_func=partial(_loss_step, vocab_size),
        data_iterator=_loss_batches(samples, micro_batch_size, length, dataset.pad_id, device, k),
        model=model,
        num_microbatches=len(rows) // micro_batch_size,
        seq_length=length,
        micro_batch_size=micro_batch_size,
        forward_only=True,
        collect_non_loss_data=True,
    )
    per = torch.zeros(len(rows), 2, device=device)
    if ps.is_pipeline_last_stage(ignore_virtual=True):
        per.copy_(torch.cat([d.view(-1, 2) for d in data]))
    if not single and ps.get_pipeline_model_parallel_world_size() > 1:
        dist.broadcast(
            per, src=ps.get_pipeline_model_parallel_last_rank(), group=ps.get_pipeline_model_parallel_group()
        )
    scored = torch.tensor([r >= 0 for r in rows], device=device)
    per = per[scored]
    total = torch.stack(
        [
            (per[:, 0] / per[:, 1].clamp(min=1)).sum(),  # sum over questions of the mean token loss
            per[:, 0].sum(),
            per[:, 1].sum(),
            torch.tensor(float(len(per)), device=device),
        ]
    ).double()
    if not single:
        dist.all_reduce(total, group=ps.get_data_parallel_group())
    n_q, n_tok = max(float(total[3]), 1.0), max(float(total[2]), 1.0)
    return {
        "loss_per_question": float(total[0]) / n_q,
        "loss_per_token": float(total[1]) / n_tok,
        "samples": int(total[3]),
        "tokens": int(total[2]),
    }


@torch.no_grad()
def generate_and_score(
    model,
    dataset,
    *,
    limit: Optional[int],
    max_new_tokens: int,
    seq_length: int,
    micro_batch_size: int,
    vocab_size: int,
    predictions_path: Optional[str] = None,
):
    """Greedy answers for the first ``limit`` rows (all when 0 / None) of ``dataset`` (an
    ``ImageQASFTDataset`` whose rows carry ``answers``), and their TextVQA accuracy:
    ``{"accuracy", "samples", "steps"}``, the same on every rank. ``model``: Megatron's list of
    model chunks (one chunk: virtual pipeline stages are not supported here)."""
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from megatron.core.pipeline_parallel import get_forward_backward_func

    if len(model) != 1:
        raise NotImplementedError("image_qa generation eval: virtual pipeline stages are not supported")
    for chunk in model:
        chunk.eval()
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    single = not dist.is_initialized() or dist.get_world_size() == 1
    dp_rank, dp_size = ps.get_data_parallel_rank(), ps.get_data_parallel_world_size()
    rows = shard_rows(len(dataset.rows), limit, dp_rank, dp_size, micro_batch_size)
    dec = _Decoder(dataset, rows, seq_length, micro_batch_size, device)
    stops = set(dataset.end_of_turn_ids()[:1])
    if dataset.eos_id is not None:
        stops.add(int(dataset.eos_id))
    fb = get_forward_backward_func()
    last_stage = ps.is_pipeline_last_stage(ignore_virtual=True)
    pp_group = ps.get_pipeline_model_parallel_group()
    pp_last = ps.get_pipeline_model_parallel_last_rank()
    steps = 0
    for _ in range(max_new_tokens):
        n_micro = len(rows) // micro_batch_size
        longest = torch.tensor([dec.longest()], device=device)
        if not single:
            dist.all_reduce(longest, op=dist.ReduceOp.MAX)
        length = step_length(int(longest), seq_length)
        data = fb(
            forward_step_func=partial(_step, vocab_size),
            data_iterator=dec.micro_batches(length),
            model=model,
            num_microbatches=n_micro,
            seq_length=length,
            micro_batch_size=micro_batch_size,
            forward_only=True,
            collect_non_loss_data=True,
        )
        nxt = torch.empty(len(rows), dtype=torch.long, device=device)
        if last_stage:
            nxt.copy_(torch.cat([d.view(-1) for d in data]))
        if not single and ps.get_pipeline_model_parallel_world_size() > 1:
            dist.broadcast(nxt, src=pp_last, group=pp_group)
        steps += 1
        for i, t in enumerate(nxt.tolist()):
            if dec.done[i]:
                continue
            if t in stops:
                dec.done[i] = True
            else:
                dec.generated[i].append(t)
                if len(dec.prompts[i]) + len(dec.generated[i]) >= seq_length:
                    dec.done[i] = True
        left = torch.tensor([sum(not d for d in dec.done)], device=device)
        if not single:
            dist.all_reduce(left, op=dist.ReduceOp.MAX)
        if int(left) == 0:
            break

    tok = dataset.processor.tokenizer
    score, count, preds = 0.0, 0, []
    for i, r in enumerate(rows):
        if r < 0:
            continue
        row = dataset.rows[r]
        pred = tok.decode(dec.generated[i], skip_special_tokens=True).strip()
        acc = vqa_accuracy(pred, row["answers"])
        score += acc
        count += 1
        preds.append(
            {
                "row": r,
                "question_id": row.get("question_id"),
                "prediction": pred,
                "accuracy": acc,
                "tokens": dec.generated[i],
            }
        )
    total = torch.tensor([score, float(count)], dtype=torch.float64, device=device)
    if not single:
        dist.all_reduce(total, group=ps.get_data_parallel_group())
    if predictions_path and ps.get_tensor_model_parallel_rank() == 0 and last_stage:
        os.makedirs(os.path.dirname(predictions_path) or ".", exist_ok=True)
        with open(f"{predictions_path}.dp{dp_rank}.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
    return {"accuracy": float(total[0] / max(float(total[1]), 1.0)), "samples": int(total[1]), "steps": steps}
