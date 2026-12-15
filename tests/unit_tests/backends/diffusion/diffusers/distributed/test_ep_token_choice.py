###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice MoE (``primus_diffusion_moe.router: token_choice``): router, aux loss, gate bias, options and refusals in one process;
the multi-process equivalence cases and mutants run ``ep_token_choice_worker.py`` on gloo / CPU / fp32."""

import json
import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice_worker as worker,
)


def _load(**sections):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(sections)
    options.validate()


def _moe(**kw):
    cfg = tc.TokenChoiceConfig(**{**dict(num_experts=8, top_k=2), **kw})
    torch.manual_seed(0)
    moe = tc.TokenChoiceMoE(16, 12, cfg)
    with torch.no_grad():
        moe.gate.weight.normal_(0, 0.5)
        moe.experts.gate_up_proj.normal_(0, 0.3)
        moe.experts.down_proj.normal_(0, 0.3)
    return moe


# ---------------------------------------------------------------- one process: the module against the naive reference


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(norm_topk_prob=True, route_scale=2.0),
        dict(score_func="sigmoid", norm_topk_prob=True),
        dict(top_k=1),
        dict(top_k=8),
    ],
)
def test_the_module_equals_the_naive_per_token_reference(kw):
    moe = _moe(**kw)
    x = torch.randn(24, 16, requires_grad=True)
    y, aux = moe(x)
    assert aux is None  # aux loss off
    want, _, idx = worker._naive_moe(moe, x, moe.gate.e_score_correction_bias)
    worker._close(y, want, "forward")
    g = torch.randn_like(y)
    (y * g).sum().backward()
    grads = {n: p.grad.clone() for n, p in moe.named_parameters()}
    x_grad = x.grad.clone()
    for p in moe.parameters():
        p.grad = None
    x.grad = None
    (want * g).sum().backward()
    worker._close(x_grad, x.grad, "input gradient")
    for n, p in moe.named_parameters():
        worker._close(grads[n], p.grad, f"gradient {n}")


def test_the_shared_expert_hook_adds_its_output():
    moe = _moe()
    shared = torch.nn.Linear(16, 16)
    moe_s = tc.TokenChoiceMoE(16, 12, moe.cfg, shared_expert=shared)
    moe_s.load_state_dict(moe.state_dict(), strict=False)
    x = torch.randn(10, 16)
    worker._close(moe_s(x)[0], moe(x)[0] + shared(x), "routed + shared")


def test_the_bias_only_selects_and_the_weights_are_unbiased():
    moe = _moe(bias_update_factor=0.1)
    x = torch.randn(20, 16)
    scores = moe.gate.scores(x)
    with torch.no_grad():
        moe.gate.e_score_correction_bias[:] = torch.tensor([0, 0, 0, 0, 0, 0, 9.0, 8.0])
    w, idx, _ = moe.gate(x)
    assert set(idx.flatten().tolist()) == {6, 7}
    worker._close(w, scores.gather(1, idx), "weights come from the unbiased scores")
    assert not moe.gate.e_score_correction_bias.requires_grad


def test_the_bias_is_a_persistent_fp32_buffer():
    moe = _moe(bias_update_factor=0.1)
    assert "gate.e_score_correction_bias" in moe.state_dict()
    assert moe.gate.e_score_correction_bias.dtype == torch.float32
    assert "gate.e_score_correction_bias" not in dict(moe.named_parameters())


def test_the_aux_loss_value_and_gradient_equal_the_explicit_sum():
    moe = _moe(aux_loss_coeff=0.3)
    x = torch.randn(24, 16)
    tc.set_aux_loss_scale(0.5)
    y, aux = moe(x)
    scores = moe.gate.scores(x)
    _, _, idx = worker._naive_moe(moe, x, moe.gate.e_score_correction_bias)
    load = torch.bincount(idx.flatten(), minlength=8).float()
    want = ((load * 8 / (2 * 24)) * scores.mean(0)).sum()
    worker._close(aux, want, "aux loss value")
    assert not aux.requires_grad
    (y.sum()).backward()
    got = moe.gate.weight.grad.clone()
    # the explicit objective: sum(y) + scale * coeff * aux (the injection carries the backward scale)
    moe.gate.weight.grad = None
    moe2 = _moe(aux_loss_coeff=0.0)
    moe2.load_state_dict(moe.state_dict())
    out, _ = moe2(x)
    scores2 = moe2.gate.scores(x)
    (out.sum() + 0.5 * 0.3 * ((load * 8 / (2 * 24)) * scores2.mean(0)).sum()).backward()
    worker._close(got, moe2.gate.weight.grad, "router gradient with the injected aux loss")
    tc.set_aux_loss_scale(1.0)


def test_aux_loss_is_off_in_eval_and_without_a_coefficient():
    moe = _moe(aux_loss_coeff=0.3)
    moe.eval()
    assert moe(torch.randn(8, 16))[1] is None
    assert _moe()(torch.randn(8, 16))[1] is None


def test_the_bias_update_rule_and_the_load_reset():
    moe = _moe(bias_update_factor=0.25)
    gate = moe.gate
    x = torch.randn(30, 16)
    _, idx, _ = (lambda r: (r[0], r[1], r[2]))(gate(x))
    _, idx2, _ = gate(x)  # two micro-batches accumulate
    load = 2 * torch.bincount(idx.flatten(), minlength=8).float()
    gate.update_bias()
    worker._close(gate.e_score_correction_bias, 0.25 * torch.sign(load.mean() - load), "bias")
    with pytest.raises(RuntimeError, match="before any training forward"):
        gate.update_bias()  # the counts were consumed


def test_the_bias_is_not_updated_by_forward_or_backward():
    moe = _moe(bias_update_factor=0.25)
    y, _ = moe(torch.randn(30, 16))
    y.sum().backward()
    assert float(moe.gate.e_score_correction_bias.abs().sum()) == 0.0


def test_expert_backend_seam_and_unknown_backend():
    assert "loop" in tc.EXPERT_COMPUTE and "grouped_mm" in tc.EXPERT_COMPUTE
    with pytest.raises(ValueError, match="expert compute backend"):
        tc.TokenChoiceExperts(8, 16, 12, backend="bogus")
    calls = []

    def spy(x, counts, w_up, w_down, lens=None):
        calls.append(list(counts))
        return tc.experts_loop(x, counts, w_up, w_down)

    tc.EXPERT_COMPUTE["spy"] = spy
    try:
        moe = tc.TokenChoiceMoE(16, 12, tc.TokenChoiceConfig(8, 2), backend="spy")
        moe(torch.randn(10, 16))
        assert len(calls) == 1 and sum(calls[0]) == 20 and len(calls[0]) == 8
    finally:
        del tc.EXPERT_COMPUTE["spy"]


def test_an_empty_expert_gets_a_zero_gradient_not_none():
    moe = _moe()
    with torch.no_grad():
        moe.gate.e_score_correction_bias[:] = torch.tensor([9.0, 8.0, 0, 0, 0, 0, 0, 0])
    moe.cfg  # noqa: B018
    moe.gate.cfg = tc.TokenChoiceConfig(8, 2, bias_update_factor=0.1)
    y, _ = moe(torch.randn(10, 16))
    y.sum().backward()
    assert moe.experts.gate_up_proj.grad is not None
    assert float(moe.experts.gate_up_proj.grad[5].abs().sum()) == 0.0


# ---------------------------------------------------------------- options, refusals, registry, trainer hook


def test_options_default_to_expert_choice_and_validate(fresh_options):
    _load()
    cfg = ep.EpConfig.from_options()
    assert (cfg.router, cfg.aux_loss_coeff, cfg.bias_update_factor, cfg.expert_backend) == (
        "expert_choice",
        0.0,
        0.0,
        "bmm",
    )
    _load(
        primus_diffusion_moe={"router": "token_choice", "aux_loss_coeff": 0.01, "bias_update_factor": 0.001}
    )
    cfg = ep.EpConfig.from_options()
    assert (cfg.router, cfg.aux_loss_coeff, cfg.bias_update_factor) == ("token_choice", 0.01, 0.001)
    for bad, match in (
        ({"router": "hash"}, "router must be one of"),
        ({"router": "token_choice", "aux_loss_coeff": -1}, ">= 0"),
        ({"router": "token_choice", "bias_update_factor": -1}, ">= 0"),
    ):
        _load(primus_diffusion_moe=bad)
        with pytest.raises(ValueError, match=match):
            ep.EpConfig.from_options()


@pytest.mark.parametrize(
    "moe",
    [{"aux_loss_coeff": 0.1}, {"bias_update_factor": 0.1}, {"expert_backend": "loop"}],
)
def test_token_choice_only_options_are_refused_with_expert_choice(fresh_options, moe):
    _load(primus_diffusion_moe=moe)
    with pytest.raises(ValueError, match="need primus_diffusion_moe.router: token_choice"):
        ep.EpConfig.from_options()


def test_an_unknown_expert_backend_is_refused(fresh_options):
    _load(primus_diffusion_moe={"router": "token_choice", "expert_backend": "bogus"})
    with pytest.raises(ValueError, match="expert_backend must be one of"):
        ep.EpConfig.from_options()


@pytest.mark.parametrize(
    "kw,match",
    [
        # cp=2 is no longer refused for token_choice (test_ep_cp.py); it stays refused for expert_choice (test_ep_unit.py)
        (dict(dp_replicate=2), "HSDP"),
        (dict(sharding="ddp"), "sharding: ddp"),
        (dict(sharding="zero1"), "sharding: zero1"),
        (dict(quantized=True), "low-precision"),
        (dict(lora=True), "LoRA"),
        (dict(objective="dpo"), "'dpo' objective"),
        (dict(optimizer_impl="fused"), "optimizer.impl: fused"),
    ],
)
def test_the_ep_refusal_list_is_unchanged_for_token_choice(fresh_options, kw, match):
    _load(
        primus_diffusion_parallel={"sharding": "zero3"},
        primus_diffusion_moe={"router": "token_choice", "expert_backend": "loop"},
    )
    base = dict(ep=2, sharding="zero3", dp_replicate=1, cp=1, lora=False, quantized=False)
    ep.validate_ep(**base)
    with pytest.raises(ValueError, match=match):
        ep.validate_ep(**{**base, **kw})


def test_an_expert_choice_only_model_refuses_token_choice(monkeypatch):
    """Accept/refuse pair: Nucleus-Image declares both routers (``to_token_choice``); a model that declares expert choice only is refused."""
    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.interface import Capabilities
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    assert M.capabilities.ep_routers == ("expert_choice", "token_choice")
    for degree in (1, 2):
        registry.validate_requests(M, {"ep": degree, "ep_router": "token_choice"})
    registry.validate_requests(M, {"ep": 2, "ep_router": "expert_choice"})

    monkeypatch.setattr(M, "capabilities", Capabilities(ep=True, ep_routers=("expert_choice",)))
    registry.validate_requests(M, {"ep": 2, "ep_router": "expert_choice"})
    for degree in (1, 2):
        with pytest.raises(registry.RegistryError, match="router: token_choice"):
            registry.validate_requests(M, {"ep": degree, "ep_router": "token_choice"})


def test_the_trainer_setup_refuses_token_choice_for_an_expert_choice_only_model(fresh_options, monkeypatch):
    from primus.backends.diffusion.diffusers import models, registry
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )
    from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker

    register_data_source("tiny_tc_unit", lambda model, config: CallableSource(lambda i: ep_worker._batch(i)))
    models.load_all()
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {
                "name": "nucleus_moe",
                "impl": "diffusers",
                "config": {"arch": dict(ep_worker.ARCH), "seed": 0},
            },
            "training": {
                "steps": 1,
                "gradient_accumulation_steps": 1,
                "output_dir": "x",
                "save_steps": 0,
                "seed": 1,
            },
            "data": {"source": "tiny_tc_unit"},
            "parallelism": {"ep_size": 1},
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
            "primus_diffusion_export": {},
            "primus_diffusion_moe": {"router": "token_choice", "expert_backend": "loop"},
        }
    )
    from primus.backends.diffusion.diffusers.interface import Capabilities
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    monkeypatch.setattr(M, "capabilities", Capabilities(ep=True, pp=True, ep_routers=("expert_choice",)))
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer.backend_args, trainer.loop, trainer.engine = builder.finalize(), None, None
    trainer.module_world_size = 1
    with pytest.raises(registry.RegistryError, match="router: token_choice"):
        trainer.setup()


def test_the_fp32_router_swap_leaves_a_token_choice_gate_alone():
    from types import SimpleNamespace

    layer = SimpleNamespace(gate=tc.TokenChoiceGate(16, tc.TokenChoiceConfig(8, 2)))
    ep.apply_fp32_router(SimpleNamespace(ep_plan=lambda: [layer]))
    assert type(layer.gate) is tc.TokenChoiceGate


def test_the_callback_sets_the_aux_scale_and_updates_the_bias_after_the_step():
    from types import SimpleNamespace

    moe = _moe(bias_update_factor=0.1, aux_loss_coeff=0.1)
    net = torch.nn.Sequential(moe)
    trainer = SimpleNamespace(engine=SimpleNamespace(module=net), grad_accum=4)
    cb = tc.TokenChoiceCallback()
    cb.on_train_begin(trainer)
    cb.on_step_begin(trainer, 1)
    assert tc.AuxLossAutoScaler.scale == 0.25
    moe.gate(torch.randn(30, 16))
    before = moe.gate.e_score_correction_bias.clone()
    cb.on_optimizer_step(trainer, 1)
    assert not torch.equal(moe.gate.e_score_correction_bias, before)
    tc.set_aux_loss_scale(1.0)
    empty = tc.TokenChoiceCallback()
    empty.on_train_begin(SimpleNamespace(engine=SimpleNamespace(module=torch.nn.Linear(2, 2))))
    empty.on_optimizer_step(trainer, 1)  # no token-choice block: a no-op


def test_the_loop_fires_on_optimizer_step_after_the_update_and_not_for_a_dropped_step():
    from primus.backends.diffusion.diffusers.protocols import (
        BaseStepCallback,
        ExtensionPoints,
    )
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_loop,
        params,
    )

    class Spy(BaseStepCallback):
        def __init__(self):
            self.log = []

        def on_step_begin(self, trainer, step):
            self.snap = {n: p.clone() for n, p in params(trainer.engine).items()}

        def on_optimizer_step(self, trainer, step):
            now = params(trainer.engine)
            self.log.append((step, any(not torch.equal(now[n], self.snap[n]) for n in now)))

    class StopAt:
        def check(self, trainer, step, loss):
            return "stop" if step == 3 else None

    ext = ExtensionPoints()
    spy = Spy()
    ext.add_step_callback(spy)
    ext.add_step_guard(StopAt())
    build_loop(10, ext=ext).run(resume=False)
    assert spy.log == [(1, True), (2, True)]  # after the weights moved; none for the stopped step 3


def _flag_trainer(moe, ok):
    from types import SimpleNamespace

    return SimpleNamespace(
        engine=SimpleNamespace(module=torch.nn.Sequential(moe), last_step_ok=ok), grad_accum=1
    )


@pytest.mark.parametrize("mode", ["off", "brief"])
def test_the_sync_free_device_flag_gates_the_bias_update_without_a_host_read(mode, fresh_options):
    """A sync-free step whose update was dropped (``last_step_ok`` False) leaves the bias alone; an applied one moves it."""
    _load(primus_diffusion_moe={"router": "token_choice", "bias_update_factor": 0.1, "metrics": mode})
    for ok, moves in ((torch.tensor(False), False), (torch.tensor(True), True), (None, True)):
        moe = _moe(bias_update_factor=0.1)
        trainer = _flag_trainer(moe, ok)
        cb = tc.TokenChoiceCallback()
        cb.on_train_begin(trainer)
        cb.on_step_begin(trainer, 1)
        moe.gate(torch.randn(30, 16))
        before = moe.gate.e_score_correction_bias.clone()
        cb.on_optimizer_step(trainer, 1)
        assert (not torch.equal(moe.gate.e_score_correction_bias, before)) == moves


def test_mutant_a_callback_that_ignores_the_device_flag_moves_the_bias_on_a_dropped_step(
    monkeypatch, fresh_options
):
    monkeypatch.setattr(
        tc.TokenChoiceGate,
        "apply_bias_update",
        lambda self, load, ok=None: self.e_score_correction_bias.add_(
            torch.sign(load.float().mean() - load.float()) * self.cfg.bias_update_factor
        ),
    )
    _load(primus_diffusion_moe={"router": "token_choice", "bias_update_factor": 0.1, "metrics": "brief"})
    moe = _moe(bias_update_factor=0.1)
    trainer = _flag_trainer(moe, torch.tensor(False))
    cb = tc.TokenChoiceCallback()
    cb.on_train_begin(trainer)
    cb.on_step_begin(trainer, 1)
    moe.gate(torch.randn(30, 16))
    before = moe.gate.e_score_correction_bias.clone()
    cb.on_optimizer_step(trainer, 1)
    assert not torch.equal(moe.gate.e_score_correction_bias, before)  # the bug the flag fixes


def _hook_probe(sync_free):
    from primus.backends.diffusion.diffusers.protocols import (
        BaseStepCallback,
        ExtensionPoints,
    )

    class Spy(BaseStepCallback):
        def __init__(self):
            self.fired, self.bias = [], torch.zeros(4)

        def on_optimizer_step(self, trainer, step):
            self.fired.append(step)
            ok = trainer.engine.last_step_ok  # device flag in the sync-free loop, None in the sync loop
            self.bias += 1.0 if ok is None else ok.float()

    ext = ExtensionPoints()
    spy = Spy()
    ext.add_step_callback(spy)
    return ext, spy


def test_the_sync_loop_does_not_fire_the_hook_for_a_skipped_step():
    from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (
        loop,
    )

    ext, spy = _hook_probe(False)
    lp = loop(6, False, ext=ext, poison=(2,))  # a non-finite gradient at step 3
    lp.run(resume=False)
    assert lp.engine.skipped_steps == 1 and spy.fired == [1, 2, 4, 5, 6]


def test_the_sync_free_loop_exposes_the_flag_at_the_hook_and_the_gated_update_skips_the_bad_step():
    from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (
        loop,
    )

    ext, spy = _hook_probe(True)
    lp = loop(6, True, ext=ext, poison=(2,), lag=True)
    lp.run(resume=False)
    assert spy.fired == [1, 2, 3, 4, 5, 6]  # the host cannot know: the hook fires every step
    assert float(spy.bias[0]) == 5.0  # and the device flag removed the dropped step from the update


# ---------------------------------------------------------------- multi-process (gloo)


def _spawn(case, root=None, timeout_s=300):
    worker.spawn_case(case, root, timeout_s)


@pytest.mark.parametrize(
    "case",
    ["ep2", "ep4", "ep2_shared_norm", "ep4_sigmoid", "ep4_top1_uneven"],
)
def test_token_choice_ep_equals_the_unsharded_reference(case):
    """Forward (loss), every gradient of step 0 and the final weights equal the single-process naive reference (rtol 1e-5)."""
    _spawn(case)


@pytest.mark.parametrize("case", ["ep2_aux", "ep4_aux_shared"])
def test_the_aux_loss_value_and_gradients_equal_the_reference_under_ep(case):
    _spawn(case)


@pytest.mark.parametrize("case", ["ep2_bias", "ep4_bias_aux"])
def test_the_bias_update_equals_the_reference_over_several_steps(case):
    _spawn(case)


@pytest.mark.parametrize("case", ["ep4_all_one", "ep2_zero_experts"])
def test_load_imbalance_all_tokens_to_one_rank_or_to_few_experts(case):
    """Every token to experts 0 and 1 (ranks 1-3 receive nothing); experts 0..5 empty (zero-size splits, zero gradients)."""
    _spawn(case)


def test_token_choice_ep2_x_ep_shard2_through_the_real_fsdp_path():
    """``apply_expert_fsdp`` (divide factor dp) + ``fully_shard``: expert and router gradients equal the reference."""
    _spawn("ep2_fsdp_shard2")


def test_the_gate_bias_survives_a_checkpoint_save_load_and_resume():
    with tempfile.TemporaryDirectory() as d:
        _spawn("ep2_ckpt_resume", d)


@pytest.mark.parametrize("case", ["ep8", "ep8_aux_bias_shared", "ep4_fsdp_shard2_w8"])
def test_token_choice_ep8_and_ep4_x_shard2_on_eight_ranks(case):
    """The world-8 cases of the GPU smoke, on gloo: one local expert per rank at ep 8; ep 4 x expert shard 2 through the real FSDP path."""
    _spawn(case, timeout_s=420)


def _counts(case):
    with tempfile.TemporaryDirectory() as d:
        _spawn(case, d)
        return json.load(open(os.path.join(d, f"counts_{case}_rank0.json")))


@pytest.mark.parametrize("case", ["count_ep2", "count_ep2_ac", "count_ep4", "count_ep4_ac"])
def test_collective_and_host_sync_counts_per_moe_layer(case):
    """Per MoE layer and micro-batch: forward 1 count all-to-all + 2 dispatch all-to-alls + 1 ``tolist``; backward 2 all-to-alls, and with
    the routed activation checkpoint 3 + 2 all-to-alls and one more ``tolist`` (the recompute re-issues the forward). The numbers the GPU
    run records for the report (``COUNTS_SUMMARY.json``)."""
    record = _counts(case)
    worker.check_counts(record)
    got = worker.per_layer(record)
    ac = record["ac"]
    assert got["fwd"]["all_to_all_single"] == 3 and got["bwd"]["all_to_all_single"] == (5 if ac else 2), got
    assert got["fwd"]["host:tolist"] == 1 and got["bwd"].get("host:tolist", 0) == (1 if ac else 0), got


def test_the_count_census_sees_host_reads_on_other_threads():
    """The recompute of an AC block on CUDA runs in the backward on the autograd device thread: the plain census (entering thread only)
    would miss its ``tolist`` (the count would be 0 instead of 1 per layer)."""
    import threading

    from primus.backends.diffusion.diffusers.sync_free.census import SyncCensus

    def read():
        t = threading.Thread(target=lambda: torch.ones(3).tolist())
        t.start()
        t.join()

    plain = SyncCensus(mode="count", count_cpu=True)
    with plain:
        read()
    mine = worker._all_threads_census()(mode="count", count_cpu=True)
    with mine:
        read()
    assert plain.violations.get("tolist", 0) == 0 and mine.violations["tolist"] == 1


def test_the_count_check_catches_a_changed_collective_count():
    record = _counts("count_ep2_ac")
    record["collectives_per_phase"]["bwd.all_to_all_single"] += record[
        "layers"
    ]  # one more all-to-all per layer
    with pytest.raises(AssertionError, match="all_to_all_single per layer is 6"):
        worker.check_counts(record)


def test_the_token_choice_checkpoint_reshards_from_ep4_to_ep2():
    """Gate bias, weights and Adam state saved under EP4 (4 ranks) load exactly under EP2 (2 ranks); one more uniform step agrees."""
    with tempfile.TemporaryDirectory() as d:
        for case in worker.RESUME_TC:
            _spawn(case, d)


def test_the_resume_case_fails_without_its_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(Exception):  # noqa: B017 - the loader rank raises (no checkpoint, no saved state)
            _spawn("ckpt_tc_b", d, timeout_s=120)


def test_the_cpu_launcher_runs_selected_cases_and_returns_zero(capsys):
    assert worker.main(["--device", "cpu", "--cases", "ep2,count_ep2"]) == 0
    out = capsys.readouterr().out
    assert "PASS ep2" in out and "PASS count_ep2" in out and "failed=[]" in out


@pytest.mark.parametrize(
    "case",
    [
        "mut_swapped_splits_fwd",
        "mut_swapped_splits_bwd",
        "mut_counts_not_exchanged",
        "mut_bias_before_step",
        "mut_aux_not_scaled",
    ],
)
def test_mutants_are_killed(case):
    from torch.multiprocessing.spawn import ProcessExitedException

    with tempfile.TemporaryDirectory() as d:
        try:
            _spawn(case, d, timeout_s=240)
        except ProcessExitedException as exc:
            # a wrong split size makes gloo abort the process ("collective mismatch"): that is the kill, nothing else may
            assert exc.signal_name == "SIGABRT" and case in (
                "mut_swapped_splits_fwd",
                "mut_swapped_splits_bwd",
                "mut_counts_not_exchanged",
            ), (case, exc)
            return
        names = os.listdir(d)
        assert not [n for n in names if n.startswith("survived_")], f"{case} was not detected"
        assert [n for n in names if n.startswith("killed_")], f"{case}: no rank reported"
