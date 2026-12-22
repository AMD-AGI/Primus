###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""sft_loss_average (sft/forward_step.py: masked_loss, check_loss_average), on CPU: the objective
each mode gives once Megatron reduces the micro-batches (docs/04-technical-guides/native-sft-lora.md,
"Loss averaging"), and that "sample" does not change with the micro-batch size."""

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.sft.forward_step import check_loss_average, masked_loss

SEQ = 12


def _batch(seed=0, n=8):
    """n samples: per-token losses that depend on a parameter w (so gradients can be compared) and
    masks of different lengths (one sample without a supervised token)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, SEQ, generator=g)
    mask = torch.zeros(n, SEQ)
    for i, k in enumerate([1, 3, 5, 2, 7, 0, 4, 6][:n]):
        mask[i, SEQ - k :] = 1  # the answer at the end, as in SFT
    return x, mask


def _objective(average, mbs, x, mask, w):
    """What Megatron optimizes for one DP rank and a global batch split into micro-batches of `mbs`:
    calculate_per_token_loss false (micro_batch): each micro-batch's loss / its count / the number
    of micro-batches; true (token, sample): the summed loss / the summed count."""
    per_token = average != "micro_batch"
    n_mb = x.shape[0] // mbs
    total, count, report = 0.0, 0, torch.zeros(2)
    for k in range(n_mb):
        sl = slice(k * mbs, (k + 1) * mbs)
        losses = (w * x[sl]) ** 2
        loss, c, rep = masked_loss(losses, mask[sl], average)
        report += rep
        if per_token:
            total, count = total + loss, count + int(c)
        else:
            total = total + loss / max(int(c), 1) / n_mb
    return (total / max(count, 1) if per_token else total), report


def _value_and_grad(average, mbs, x, mask):
    w = torch.tensor(0.7, requires_grad=True)
    obj, report = _objective(average, mbs, x, mask, w)
    obj.backward()
    return float(obj), float(w.grad), report


def _per_sample_mean(x, mask, w=0.7):
    losses = (w * x) ** 2
    rows = [(losses[i] * mask[i]).sum() / mask[i].sum() for i in range(x.shape[0]) if mask[i].sum() > 0]
    return float(torch.stack(rows).mean())


@pytest.mark.parametrize("mbs", [1, 2, 4, 8])
def test_the_sample_mean_does_not_change_with_the_micro_batch_size(mbs):
    x, mask = _batch()
    v1, g1, _ = _value_and_grad("sample", 1, x, mask)
    v, g, _ = _value_and_grad("sample", mbs, x, mask)
    assert v == pytest.approx(v1, rel=1e-6) and g == pytest.approx(g1, rel=1e-6)
    assert v == pytest.approx(_per_sample_mean(x, mask), rel=1e-6)  # every sample weighs the same


def test_the_sample_mean_is_the_micro_batch_objective_at_micro_batch_size_1():
    # what the recipe trained with before the option (calculate_per_token_loss false, MBS 1),
    # less the sample without a supervised token, which micro_batch counts as a zero loss
    x, mask = _batch()
    keep = mask.sum(1) > 0
    x, mask = x[keep], mask[keep]
    v_mb, g_mb, _ = _value_and_grad("micro_batch", 1, x, mask)
    v_s, g_s, _ = _value_and_grad("sample", 1, x, mask)
    assert v_s == pytest.approx(v_mb, rel=1e-6) and g_s == pytest.approx(g_mb, rel=1e-6)


@pytest.mark.parametrize("mbs", [1, 2, 4])
def test_the_token_mean_does_not_change_with_the_micro_batch_size(mbs):
    x, mask = _batch()
    v, g, _ = _value_and_grad("token", mbs, x, mask)
    want = float((((0.7 * x) ** 2) * mask).sum() / mask.sum())
    assert v == pytest.approx(want, rel=1e-6)


def test_the_micro_batch_mean_changes_with_the_micro_batch_size():
    # why "sample" exists: at MBS 2 the micro_batch objective is no longer the per-sample mean
    x, mask = _batch()
    v1, _, _ = _value_and_grad("micro_batch", 1, x, mask)
    v2, _, _ = _value_and_grad("micro_batch", 2, x, mask)
    assert abs(v2 - v1) / v1 > 1e-3


@pytest.mark.parametrize("average", ["micro_batch", "token", "sample"])
def test_the_report_is_the_token_weighted_loss_in_every_mode(average):
    x, mask = _batch()
    _, report = _objective(average, 2, x, mask, torch.tensor(0.7))
    assert float(report[1]) == float(mask.sum())
    assert float(report[0]) == pytest.approx(float((((0.7 * x) ** 2) * mask).sum()), rel=1e-6)


def test_a_flat_micro_batch_of_one_sample():
    x, mask = _batch(n=1)
    loss, count, _ = masked_loss(((0.7 * x) ** 2).view(-1), mask.view(-1), "sample")
    assert int(count) == 1 and float(loss) == pytest.approx(_per_sample_mean(x, mask), rel=1e-6)


def _args(**kw):
    return SimpleNamespace(**{"calculate_per_token_loss": False, **kw})


def test_the_check_resolves_the_default_and_refuses_contradictions():
    assert check_loss_average(_args()) == "micro_batch"
    assert check_loss_average(_args(calculate_per_token_loss=True)) == "token"
    assert check_loss_average(_args(calculate_per_token_loss=True, sft_loss_average="sample")) == "sample"
    with pytest.raises(ValueError, match="needs calculate_per_token_loss: true"):
        check_loss_average(_args(sft_loss_average="sample"))
    with pytest.raises(ValueError, match="needs calculate_per_token_loss: false"):
        check_loss_average(_args(calculate_per_token_loss=True, sft_loss_average="micro_batch"))
    with pytest.raises(ValueError, match="expected one of"):
        check_loss_average(_args(sft_loss_average="mean"))


@pytest.mark.parametrize(
    "extra",
    [
        {"moe_aux_loss_coeff": 0.01},
        {"moe_z_loss_coeff": 1e-3},
        {"mtp_num_layers": 1},
        {"enable_packed_sequences": True},
    ],
)
def test_the_sample_mean_refuses_losses_megatron_scales_by_tokens(extra):
    with pytest.raises(ValueError, match="does not support"):
        check_loss_average(_args(calculate_per_token_loss=True, sft_loss_average="sample", **extra))
    ok = {k: (0 if not isinstance(v, bool) else False) for k, v in extra.items()}
    assert (
        check_loss_average(_args(calculate_per_token_loss=True, sft_loss_average="sample", **ok)) == "sample"
    )


def _cp_worker(rank, world, init_method, average, out):
    torch.distributed.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    try:
        x, mask = _batch()
        w = torch.tensor(0.7, requires_grad=True)
        shard = slice(rank * SEQ // world, (rank + 1) * SEQ // world)  # this rank's part of every sequence
        loss, count, report = masked_loss(
            (w * x[:, shard]) ** 2, mask[:, shard], average, torch.distributed.group.WORLD
        )
        loss.backward()
        # Megatron, calculate_per_token_loss true: DDP sums the gradients over the DP x CP group and
        # finalize_model_grads divides by the count summed over the same group
        grad, cnt = w.grad.clone(), count.float().clone()
        torch.distributed.all_reduce(grad)
        torch.distributed.all_reduce(cnt)
        out[rank] = (float(grad / cnt), [float(v) for v in report])
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("average", ["token", "sample"])
def test_context_parallel_gives_the_same_gradient(average, tmp_path):
    import torch.multiprocessing as mp

    # a file store, not a TCP port: a port picked here and released before the workers bind it can
    # be taken by another test's process meanwhile (EADDRINUSE in the distributed pass)
    init_method = (tmp_path / "store").as_uri()
    # a spawned manager: after other tests (Inductor's compile workers) the default start method can be
    # fork, with CUDA and threads up in this process, and a forked manager then hangs
    out = mp.get_context("spawn").Manager().dict()
    mp.spawn(_cp_worker, args=(2, init_method, average, out), nprocs=2, join=True)
    _, g_ref, _ = _value_and_grad(average, 8, *_batch())
    x, mask = _batch()
    for rank in range(2):
        grad, report = out[rank]
        assert grad == pytest.approx(g_ref, rel=1e-5)
        assert report[1] == float(mask.sum())  # every CP rank reports the whole sequence
