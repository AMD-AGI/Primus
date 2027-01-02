###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice load-balance metrics (``primus_diffusion_moe.metrics``) and the router under activation checkpointing: one process
(hand-computed statistics, the callback end to end, AC recompute side effects) and 4 gloo ranks (reduction group)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from torch.utils.checkpoint import checkpoint  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    moe_metrics_worker as worker,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_ep_token_choice import (  # noqa: E402
    _load,
    _moe,
)


def _x(n=30, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 16, generator=g)


# ---------------------------------------------------------------- the statistics, against hand-computed numbers


def test_balance_stats_are_the_hand_computed_values():
    loads = torch.tensor([[4.0, 0.0, 0.0, 4.0], [2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0]])
    bias = torch.tensor([[0.1, -0.3, 0.0, 0.2], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    st = tc.balance_stats(loads, torch.tensor([1.5, 1.0, 1.0]), bias)
    assert st["load_max_over_mean"].tolist() == [
        2.0,
        1.0,
        0.0,
    ]  # max 4 / mean 2; balanced; a layer without tokens: 0
    assert st["empty_expert_frac"].tolist() == [0.5, 0.0, 1.0]
    assert st["load_cv"].tolist() == pytest.approx([1.0, 0.0, 0.0])  # population std 2 / mean 2
    assert st["aux_loss"].tolist() == [1.5, 1.0, 1.0]
    assert st["bias_abs_max"].tolist() == pytest.approx([0.3, 0.0, 0.0])
    assert st["bias_std"][0].item() == pytest.approx(bias[0].std(unbiased=False).item())


def test_brief_vector_folds_the_worst_layer_for_imbalance_and_the_mean_for_the_rest():
    loads = torch.tensor([[4.0, 0.0, 0.0, 4.0], [2.0, 2.0, 2.0, 2.0]])
    names, vec = tc.metrics_vector(tc.balance_stats(loads, torch.tensor([1.5, 1.0]), None), loads, "brief")
    got = dict(zip(names, vec.tolist()))
    assert got == pytest.approx(
        {
            "moe/load_max_over_mean": 2.0,
            "moe/cv_mean": 0.5,
            "moe/dead_expert_frac_mean": 0.25,
            "moe/aux_loss": 1.25,
        }
    )


def test_detailed_names_follow_automodel_cv_and_dead_fraction_vocabulary():
    loads = torch.tensor([[4.0, 0.0], [2.0, 2.0]])
    names, vec = tc.metrics_vector(tc.balance_stats(loads, None, None), loads, "detailed")
    got = dict(zip(names, vec.tolist()))
    assert got["moe/layer_0/cv"] == pytest.approx(1.0) and got["moe/layer_1/cv"] == 0.0
    assert got["moe/layer_0/dead_expert_frac"] == 0.5 and got["moe/layer_1/dead_expert_frac"] == 0.0
    assert not [n for n in names if not n.startswith("moe/")]


def test_detailed_vector_adds_per_layer_values_and_the_busiest_and_least_busy_experts():
    loads = torch.tensor([[3.0, 1.0], [2.0, 2.0]])
    names, vec = tc.metrics_vector(tc.balance_stats(loads, None, None), loads, "detailed")
    got = dict(zip(names, vec.tolist()))
    assert (
        got["moe/layer_0/tokens"] == 4.0
        and got["moe/layer_0/top0_expert"] == 0.0
        and got["moe/layer_0/top0_tokens"] == 3.0
    )
    assert (
        got["moe/layer_0/bottom0_expert"] == 1.0
        and got["moe/layer_0/bottom0_tokens"] == 1.0
        and got["moe/layer_1/top1_tokens"] == 2.0
    )
    assert got["moe/layer_0/load_max_over_mean"] == 1.5 and got["moe/layer_1/load_max_over_mean"] == 1.0
    assert (
        got["moe/load_max_over_mean"] == 1.5 and "moe/aux_loss" not in got and "moe/bias_abs_max" not in got
    )


def test_the_detailed_key_count_does_not_grow_with_the_number_of_experts():
    counts = {}
    for experts in (8, 128, 256):
        loads = torch.arange(experts, dtype=torch.float32).repeat(24, 1)
        names, vec = tc.metrics_vector(tc.balance_stats(loads, loads[:, 0], loads), loads, "detailed")
        counts[experts] = len(names)
        assert len(names) == len(vec) == len(set(names))
        got = dict(zip(names, vec.tolist()))
        assert got["moe/layer_3/top0_expert"] == experts - 1 and got["moe/layer_3/bottom0_expert"] == 0
    assert (
        counts[8] == counts[128] == counts[256]
    )  # the old L * E table was 24 * 256 = 6144 keys at 256 experts
    assert counts[256] < 1000  # one MLflow batch call


# ---------------------------------------------------------------- the callback end to end (one process)


class _Net(torch.nn.Module):
    def __init__(self, n=2, **kw):
        super().__init__()
        self.layers = torch.nn.ModuleList([_moe(**kw) for _ in range(n)])
        for i, layer in enumerate(self.layers):
            torch.nn.init.normal_(layer.gate.weight, std=0.5, generator=torch.Generator().manual_seed(10 + i))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)[0]
        return x


def _trainer(net, accum=1):
    return SimpleNamespace(engine=SimpleNamespace(module=net), grad_accum=accum)


def _step(cb, trainer, net, step, micro=2, ac=False):
    cb.on_step_begin(trainer, step)
    for m in range(micro):
        x = _x(seed=100 * step + m).requires_grad_()
        y = checkpoint(net, x, use_reentrant=False) if ac else net(x)
        y.sum().backward()
    cb.on_optimizer_step(trainer, step)
    metrics = {}
    cb.on_step_end(trainer, step, metrics)
    return metrics


def test_metrics_off_adds_no_keys_counts_nothing_and_keeps_the_bias_path(fresh_options):
    _load(primus_diffusion_moe={"router": "token_choice"})
    net = _Net()
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    assert _step(cb, trainer, net, 1) == {}
    assert all(not m.gate.record_stats and m.gate._cumulative_load is None for m in net.layers)

    _load(primus_diffusion_moe={"router": "token_choice", "bias_update_factor": 0.1})
    net = _Net(bias_update_factor=0.1)
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    assert _step(cb, trainer, net, 1) == {}
    assert float(net.layers[0].gate.e_score_correction_bias.abs().sum()) > 0  # the bias still moved


def test_brief_metrics_equal_a_manual_count_of_the_routing(fresh_options):
    _load(
        primus_diffusion_moe={
            "router": "token_choice",
            "metrics": "brief",
            "aux_loss_coeff": 0.2,
            "bias_update_factor": 0.1,
        }
    )
    net = _Net(aux_loss_coeff=0.2, bias_update_factor=0.1)
    ref = _Net(aux_loss_coeff=0.2, bias_update_factor=0.1)
    ref.load_state_dict(net.state_dict())
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    metrics = _step(cb, trainer, net, 1)
    # the reference: route the same batches by hand and sum the counts over the two micro-batches
    loads = torch.zeros(2, 8)
    for m in range(2):
        x = _x(seed=100 + m)
        for i, layer in enumerate(ref.layers):
            _, idx, _ = layer.gate(x)
            loads[i] += torch.bincount(idx.flatten(), minlength=8).float()
            x = x + layer(x)[0]
    want = tc.balance_stats(loads, None, None)
    assert metrics["moe/load_max_over_mean"] == pytest.approx(float(want["load_max_over_mean"].max()))
    assert metrics["moe/cv_mean"] == pytest.approx(float(want["load_cv"].mean()))
    assert metrics["moe/dead_expert_frac_mean"] == pytest.approx(float(want["empty_expert_frac"].mean()))
    assert metrics["moe/aux_loss"] > 0 and "moe/bias_abs_max" in metrics
    assert metrics["moe/bias_abs_max"] == pytest.approx(0.1)  # one update of +-factor after the first step
    assert torch.equal(
        cb.last_loads.float(), loads
    )  # counts are the tokens x k over both micro-batches, not a mean
    assert loads.sum().item() == 2 * 30 * 2 * 2  # micro x tokens x top-k x layers


def test_the_report_interval_and_the_detailed_keys(fresh_options):
    _load(primus_diffusion_moe={"router": "token_choice", "metrics": "detailed", "metrics_interval": 2})
    net = _Net()
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    assert _step(cb, trainer, net, 1) == {}
    got = _step(cb, trainer, net, 2)
    assert "moe/layer_1/top0_tokens" in got and "moe/layer_0/load_max_over_mean" in got
    assert got["moe/layer_0/tokens"] == 2 * 30 * 2
    assert _step(cb, trainer, net, 3) == {}
    assert cb._pending is None  # nothing left to read between report steps


def test_a_slice_logs_the_global_index_of_the_layers_it_holds(fresh_options):
    """A rank that holds only some of the model's MoE layers (a slice of a pipeline) names them by their index in the whole model:
    ``meta_build.stamp_global_layers`` leaves it on each layer's experts, and a layer without it takes its position.
    """
    _load(primus_diffusion_moe={"router": "token_choice", "metrics": "detailed"})
    net = _Net(n=4)
    for i, layer in enumerate(net.layers):
        layer.experts._global_layer = i
    net.layers = torch.nn.ModuleList(list(net.layers)[2:])  # the second stage of a 2-stage slice
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    got = _step(cb, trainer, net, 1)
    assert sorted({n.split("/")[1] for n in got if n.startswith("moe/layer_")}) == [
        "layer_2",
        "layer_3",
    ], sorted(got)
    assert got["moe/layer_2/tokens"] == got["moe/layer_3/tokens"] == 2 * 30 * 2
    for layer in net.layers:  # no stamp: the position in the rank's own list
        del layer.experts._global_layer
    cb.on_train_begin(trainer)
    assert sorted({n.split("/")[1] for n in _step(cb, trainer, net, 2) if n.startswith("moe/layer_")}) == [
        "layer_0",
        "layer_1",
    ]


def test_metric_names_follow_the_given_layer_indices_and_a_wrong_count_is_refused():
    loads = torch.tensor([[4.0, 0.0], [2.0, 2.0]])
    stats = tc.balance_stats(loads, None, None)
    names, _ = tc.metrics_vector(stats, loads, "detailed", layer_ids=[5, 9])
    assert "moe/layer_5/cv" in names and "moe/layer_9/tokens" in names and "moe/layer_0/cv" not in names
    with pytest.raises(ValueError, match="3 layer indices for the loads of 2 layers"):
        tc.metrics_vector(stats, loads, "detailed", layer_ids=[1, 2, 3])


def test_the_callback_refuses_the_sync_free_loop(fresh_options):
    _load(primus_diffusion_moe={"router": "token_choice", "metrics": "brief"})
    net = _Net()
    trainer = _trainer(net)
    # the callback receives the TrainerLoop itself (loop.py fires on_train_begin with self)
    trainer.sync_free = True
    with pytest.raises(ValueError, match="sync-free"):
        tc.TokenChoiceCallback().on_train_begin(trainer)
    trainer.sync_free = False
    tc.TokenChoiceCallback().on_train_begin(trainer)


@pytest.mark.parametrize("mode, bias", [("off", 0.1), ("brief", 0.1), ("brief", 0.0)])
def test_one_all_reduce_per_step_whatever_the_layer_count(fresh_options, monkeypatch, mode, bias):
    import torch.distributed as dist

    cfg = {"router": "token_choice", "metrics": mode, "metrics_interval": 1}
    if bias:
        cfg["bias_update_factor"] = bias
    _load(primus_diffusion_moe=cfg)
    net = _Net(bias_update_factor=bias)  # two gates
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    calls = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: calls.append(t.numel()))
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(
        "primus.backends.diffusion.diffusers.distributed.state.get_parallel_mesh",
        lambda: SimpleNamespace(data_cp_group=object()),
    )
    _step(cb, trainer, net, 1)
    assert len(calls) == 1  # packed: the loads of both gates (and the aux values) in one tensor


def test_gates_that_disagree_on_the_bias_update_are_refused(fresh_options):
    _load(primus_diffusion_moe={"router": "token_choice", "bias_update_factor": 0.1})
    net = _Net(bias_update_factor=0.1)
    net.layers[0].gate.cfg = type(net.layers[0].gate.cfg)(
        **{**vars(net.layers[0].gate.cfg), "bias_update_factor": 0.0}
    )
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    with pytest.raises(ValueError, match="on every token-choice gate or on none"):
        _step(cb, trainer, net, 1)


def test_with_the_bias_off_the_reduction_runs_only_on_report_steps(fresh_options, monkeypatch):
    import torch.distributed as dist

    _load(primus_diffusion_moe={"router": "token_choice", "metrics": "brief", "metrics_interval": 3})
    net = _Net()
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    calls = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: calls.append(1))
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(
        "primus.backends.diffusion.diffusers.distributed.state.get_parallel_mesh",
        lambda: SimpleNamespace(data_cp_group=object()),
    )
    for step in (1, 2, 3):
        _step(cb, trainer, net, step)
    assert len(calls) == 1  # step 3 only


def test_a_torch_without_the_graph_task_id_is_an_error_not_a_silent_false(monkeypatch):
    monkeypatch.delattr(torch._C, "_current_graph_task_id")
    with pytest.raises(RuntimeError, match="_current_graph_task_id"):
        tc.in_backward()
    with pytest.raises(RuntimeError, match="_current_graph_task_id"):
        tc.require_backward_detection()
    net = _Net()
    with pytest.raises(RuntimeError, match="_current_graph_task_id"):
        tc.TokenChoiceCallback().on_train_begin(_trainer(net))


def test_a_step_without_an_optimizer_step_does_not_leak_its_counts_into_the_next(fresh_options):
    _load(primus_diffusion_moe={"router": "token_choice", "metrics": "brief"})
    net = _Net()
    cb, trainer = tc.TokenChoiceCallback(), _trainer(net)
    cb.on_train_begin(trainer)
    cb.on_step_begin(trainer, 1)
    net(_x())  # a skipped step: forward ran, no optimizer step
    metrics = _step(cb, trainer, net, 2, micro=1)
    assert cb.last_loads.sum().item() == 30 * 2 * 2  # step 2 alone


def test_the_metric_options_are_validated(fresh_options):
    from primus.backends.diffusion.diffusers.distributed.ep import EpConfig

    _load(primus_diffusion_moe={"router": "token_choice", "metrics": "detailed", "metrics_interval": 5})
    cfg = EpConfig.from_options()
    assert (cfg.metrics, cfg.metrics_interval) == ("detailed", 5)
    for bad, match in (
        ({"router": "token_choice", "metrics": "verbose"}, "metrics must be one of"),
        (
            {"router": "token_choice", "metrics": "brief", "metrics_interval": 0},
            "metrics_interval must be >= 1",
        ),
        ({"metrics": "brief"}, "needs primus_diffusion_moe.router: token_choice"),
    ):
        _load(primus_diffusion_moe=bad)
        with pytest.raises(ValueError, match=match):
            EpConfig.from_options()


# ---------------------------------------------------------------- activation checkpointing x router


def _ckpt(fn, x, replay=True):
    return tc.routed_checkpoint(fn, x) if replay else checkpoint(fn, x, use_reentrant=False)


def _grads(moe, x, ac, replay=True):
    for p in moe.parameters():
        p.grad = None
    x = x.clone().requires_grad_()
    y = _ckpt(lambda t: moe(t)[0], x, replay) if ac else moe(x)[0]
    y.sum().backward()
    return {n: p.grad.clone() for n, p in moe.named_parameters()}, x.grad.clone()


def test_the_recompute_does_not_count_the_loads_twice():
    moe = _moe(bias_update_factor=0.1)
    moe.gate.record_stats = True
    _grads(moe, _x(), ac=False)
    once = moe.gate._cumulative_load.clone()
    moe.gate._cumulative_load = None
    _grads(moe, _x(), ac=True)
    assert torch.equal(moe.gate._cumulative_load, once)
    assert int(once.sum()) == 30 * 2


def test_mutant_a_recompute_that_counts_doubles_the_loads(monkeypatch):
    """The check above is sensitive: with the in-backward guard removed, the same AC run counts every token twice."""
    monkeypatch.setattr(tc, "in_backward", lambda: False)
    moe = _moe(bias_update_factor=0.1)
    moe.gate._cumulative_load = torch.zeros(
        8, dtype=torch.int64
    )  # so the counting add exists in forward and in the recompute
    try:
        _grads(moe, _x(), ac=True)
    except (
        RuntimeError
    ):  # the selective-checkpoint op-sequence check also catches a recompute that does extra work
        return
    assert int(moe.gate._cumulative_load.sum()) == 2 * 30 * 2


def test_the_bias_update_after_ac_equals_the_update_without_ac():
    a, b = _moe(bias_update_factor=0.1), _moe(bias_update_factor=0.1)
    _grads(a, _x(), ac=False)
    _grads(b, _x(), ac=True)
    a.gate.update_bias()
    b.gate.update_bias()
    assert torch.equal(a.gate.e_score_correction_bias, b.gate.e_score_correction_bias)


def test_the_aux_loss_is_injected_once_and_logged_once_under_ac():
    tc.set_aux_loss_scale(0.5)
    try:
        a, b = _moe(aux_loss_coeff=0.3), _moe(aux_loss_coeff=0.3)
        a.gate.record_stats = b.gate.record_stats = True
        ga, xa = _grads(a, _x(), ac=False)
        gb, xb = _grads(b, _x(), ac=True)
        for n in ga:
            torch.testing.assert_close(ga[n], gb[n], rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(xa, xb, rtol=1e-5, atol=1e-7)
        assert (
            b.gate._aux_n == 1 and a.gate._aux_n == 1
        )  # the recompute neither adds nor re-logs the aux value
        assert torch.equal(a.gate.last_aux_loss, b.gate.last_aux_loss)
    finally:
        tc.set_aux_loss_scale(1.0)


def test_the_recompute_replays_the_routing_even_if_the_gate_would_route_differently():
    """Between the forward and its recompute the selection bias is changed (stands for a bf16 tie / any non-determinism): with the
    replay the recompute still uses the forward's routing and the gradients equal the undisturbed run; without it they do not.
    """

    def run(replay, disturb):
        moe = _moe(bias_update_factor=0.1, aux_loss_coeff=0.2)
        for p in moe.parameters():
            p.grad = None
        x = _x().requires_grad_()
        y = _ckpt(lambda t: moe(t)[0], x, replay)
        if disturb:
            with torch.no_grad():
                moe.gate.e_score_correction_bias.copy_(torch.linspace(-5, 5, 8))
        try:
            y.sum().backward()
        except (
            Exception
        ) as exc:  # noqa: BLE001  (a changed split / tensor metadata is the checkpoint's own error)
            return exc
        return {n: p.grad.clone() for n, p in moe.named_parameters()}

    clean = run(replay=True, disturb=False)
    replayed = run(replay=True, disturb=True)
    for n in clean:
        torch.testing.assert_close(clean[n], replayed[n], rtol=0, atol=0)
    unreplayed = run(replay=False, disturb=True)  # the mutant: no replay
    assert isinstance(unreplayed, Exception) or any(
        not torch.equal(clean[n], unreplayed[n]) for n in clean
    ), "without the replay the disturbed recompute should route differently"


def _two_forwards(order, replay, equal_counts=False):
    """two forwards of one checkpointed block before the first backward (PP 1F1B warm-up, a multi-forward objective)
    and a backward order that is not the reverse of the forward order. Returns the gradients of ``x1`` and ``x2`` and the parameters.
    """
    moe = _moe(bias_update_factor=0.1, aux_loss_coeff=0.2)
    xs = [_x(seed=7).requires_grad_(), _x(seed=8).requires_grad_()]
    ys = [_ckpt(lambda t: moe(t)[0], x, replay) for x in xs]
    for i in order:
        ys[i].sum().backward()
    return [x.grad.clone() for x in xs], {n: p.grad.clone() for n, p in moe.named_parameters()}


def _single_forward_reference():
    moe = _moe(bias_update_factor=0.1, aux_loss_coeff=0.2)
    out = []
    for seed in (7, 8):
        x = _x(seed=seed).requires_grad_()
        moe(x)[0].sum().backward()
        out.append(x.grad.clone())
    return out, {n: p.grad.clone() for n, p in moe.named_parameters()}


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_forwards_before_the_backward_in_any_order_give_the_uncheckpointed_gradients(order):
    ref_x, ref_p = _single_forward_reference()
    got_x, got_p = _two_forwards(order, replay=True)
    for a, b in zip(ref_x, got_x):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
    for n in ref_p:
        torch.testing.assert_close(ref_p[n], got_p[n], rtol=1e-5, atol=1e-7)


def test_mutant_without_the_saved_routing_two_forwards_break_or_differ():
    """The old failure: the recompute of forward 1 must not see forward 2's routing. With the saved routing a changed bias between the
    forwards and the backward does not matter; without it the recompute routes again and the checkpoint's metadata check fails.
    """
    moe = _moe(bias_update_factor=0.1)
    xs = [_x(seed=7).requires_grad_(), _x(seed=8).requires_grad_()]
    ys = [_ckpt(lambda t: moe(t)[0], x, True) for x in xs]
    with torch.no_grad():
        moe.gate.e_score_correction_bias.copy_(
            torch.linspace(-5, 5, 8)
        )  # forward 2's recompute would differ from its forward
    ref = _x(seed=7).requires_grad_()
    ys[0].sum().backward()
    ys[
        1
    ].sum().backward()  # with the saved routing both recomputes reproduce their forwards: no CheckpointError
    assert all(x.grad is not None for x in xs)
    # the mutant: no saved routing, same disturbance -> the recompute routes differently
    moe2 = _moe(bias_update_factor=0.1)
    ys2 = [_ckpt(lambda t: moe2(t)[0], _x(seed=s).requires_grad_(), False) for s in (7, 8)]
    with torch.no_grad():
        moe2.gate.e_score_correction_bias.copy_(torch.linspace(-5, 5, 8))
    with pytest.raises(Exception):  # noqa: B017,PT011  (CheckpointError: recomputed metadata differs)
        ys2[0].sum().backward()
        ys2[1].sum().backward()
    assert ref is not None


def test_apply_activation_checkpointing_saves_the_routing_of_token_choice_blocks(fresh_options):
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        apply_activation_checkpointing,
    )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_moe() for _ in range(3)])

        def activation_checkpoint_units(self):
            return list(self.blocks)

    _load(
        primus_diffusion_parallel={
            "activation_checkpointing": True,
            "activation_checkpointing_skip_last_blocks": 1,
        }
    )
    model = Model()
    apply_activation_checkpointing(model)
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )

    wrapped = [
        isinstance(b, CheckpointWrapper) and b.checkpoint_fn.func is tc.routed_checkpoint
        for b in model.blocks
    ]
    assert wrapped == [True, True, False]  # the unwrapped last block does not recompute: nothing to save


def token_blocks(model):
    return [m for m in model.modules() if isinstance(m, tc.TokenChoiceMoE)]


# ---------------------------------------------------------------- the reduction group (4 gloo ranks, dp2 x cp2)


def test_loads_sum_and_aux_averages_over_the_whole_group():
    out = worker.spawn("world")
    want_loads = sum(worker._rank_loads(r) for r in range(worker.WORLD)).double()
    for r in out:
        assert torch.equal(r["loads"][0], want_loads)  # [10, 8, 0, 6]
        assert r["aux"].tolist() == [2.5]  # mean of 1, 2, 3, 4 (an average: the sum would be 10)
        assert tc.balance_stats(r["loads"], r["aux"], None)["empty_expert_frac"].tolist() == [0.25]


def test_mutant_reducing_over_a_subgroup_gives_different_loads():
    out = worker.spawn("wrong_group")
    want_loads = sum(worker._rank_loads(r) for r in range(worker.WORLD)).double()
    assert not any(torch.equal(r["loads"][0], want_loads) for r in out)
