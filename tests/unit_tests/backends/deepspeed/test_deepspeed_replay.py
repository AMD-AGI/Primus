###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""prepare_replay: Megatron batch dumps -> DeepSpeed (input_ids, shift_labels), with the recorded
Megatron loss_mask checked against the EOD rule. CPU only."""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.deepspeed.deepspeed_pretrain_trainer import prepare_replay  # noqa: E402

EOD, VOCAB, N, MBS, SEQ = 0, 50, 3, 2, 16


def _dump(with_mask=True, mask_fn=None):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(1, VOCAB, (N, MBS, SEQ), generator=g, dtype=torch.int32)
    x[0, 0, 5] = x[1, 1, 0] = x[2, 0, SEQ - 1] = EOD
    y = torch.roll(x, -1, dims=-1)
    d = {"input_ids": x, "labels": y}
    if with_mask:
        mask = x != EOD  # Megatron eod_mask_loss: no loss where the input token is EOD
        d["loss_mask"] = mask_fn(mask) if mask_fn else mask
    return d


@pytest.mark.parametrize("with_mask", [True, False])
def test_eod_positions_ignored(with_mask):
    d = _dump(with_mask)
    x, y, checked = prepare_replay(d, N, MBS, SEQ, eod=EOD, vocab=VOCAB)
    assert checked is with_mask
    assert x.dtype == y.dtype == torch.int64
    eod = d["input_ids"] == EOD
    assert torch.equal(y == -100, eod)
    assert torch.equal(y[~eod], d["labels"].long()[~eod])


def test_takes_first_n_micro_batches():
    x, y, _ = prepare_replay(_dump(), 2, MBS, SEQ, eod=EOD, vocab=VOCAB)
    assert x.shape == y.shape == (2, MBS, SEQ)


def test_loss_mask_disagreeing_with_eod_rule_rejected():
    def extra_masked(m):
        m = m.clone()
        m[1, 0, 3] = False  # e.g. a padding token Megatron masks but the EOD rule would train on
        return m

    with pytest.raises(ValueError, match="differs from the EOD rule.*1 positions.*micro-batch 1"):
        prepare_replay(_dump(mask_fn=extra_masked), N, MBS, SEQ, eod=EOD, vocab=VOCAB)


@pytest.mark.parametrize(
    "kw, d_fn, match",
    [
        ({}, lambda d: {**d, "labels": None}, "no labels"),
        ({"n_micro": N + 1}, lambda d: d, "need >= 4 micro-batches"),
        ({"seq": SEQ * 2}, lambda d: d, "micro-batches of"),
        ({}, lambda d: {**d, "loss_mask": d["loss_mask"][:, :1]}, "loss_mask shape"),
        ({"vocab": 10}, lambda d: d, "token id .* >= model vocab_size 10"),
    ],
)
def test_bad_dumps_rejected(kw, d_fn, match):
    args = {**dict(n_micro=N, mbs=MBS, seq=SEQ, eod=EOD, vocab=VOCAB), **kw}
    with pytest.raises(ValueError, match=match):
        prepare_replay(d_fn(_dump()), **args)
